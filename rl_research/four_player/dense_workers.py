"""Synchronous CPU PPO with local rollouts and shared, sample-weighted gradients."""

import copy
import math
import multiprocessing as mp
import os
import time
import traceback
from multiprocessing.sharedctypes import RawArray

from . import game as f
from rl_research.bc_alpha_ppo.optimization import distribution, kl

np, torch = f.np, f.torch


def view(shared, shape):
    return np.frombuffer(shared, np.float32).reshape(shape)


def bind(model, flat):
    pos = 0
    for param in model.parameters():
        end = pos + param.numel()
        param.data = torch.from_numpy(flat[pos:end]).view_as(param)
        pos = end
    assert pos == len(flat)


def worker(pipe, weights, gradients, lane, lanes, train_split, trade_path):
    from . import dense_ppo as d

    try:
        d.init_worker(trade_path)
        training = train_split or d.TRAIN
        model = f.Model()
        flat = view(weights, -1)
        bind(model, flat)
        gradient = view(gradients, (lanes, -1))[lane]
        prior = d.frozen
        while True:
            cmd, *args = pipe.recv()
            if cmd == "stop":
                return
            if cmd == "roll":
                first, end, points = args
                rows = [
                    d.episode(
                        (training, i, i % 4, None, points),
                        acting_model=model,
                        train_split=training,
                    )[2]
                    for i in range(first, end)
                ]
                cols = zip(*(v["rows"] for r in rows for v in r["views"]))
                x, mask, act, old, val, target, adv = [
                    torch.from_numpy(np.concatenate(c)) for c in cols
                ]
                with torch.no_grad():
                    logits, value = model(x)
                    behavior = distribution(logits, mask)
                    ref = distribution(prior(x)[0], mask)
                    if (
                        max(
                            (behavior.gather(1, act[:, None]).flatten() - old)
                            .abs()
                            .max(),
                            (value - val).abs().max(),
                        )
                        > 2e-4
                    ):
                        raise RuntimeError("Behavior mismatch")
                result = (
                    len(x),
                    float(adv.double().sum()),
                    float(adv.double().square().sum()),
                    [r["fingerprint"] for r in rows],
                    sum(r["winner"] < 0 for r in rows),
                )
            elif cmd == "epoch":
                seed, batches, mean, std = args
                indices = np.array_split(
                    np.random.default_rng(seed + lane).permutation(len(x)), batches
                )
                normalized = (adv - mean) / std
                result = None
            elif cmd == "gradient":
                idx = indices[args[0]]
                logits, v = model(x[idx])
                lp = distribution(logits, mask[idx])
                ratio = (lp.gather(1, act[idx, None]).flatten() - old[idx]).exp()
                objective = torch.minimum(
                    ratio * normalized[idx], ratio.clamp(0.9, 1.1) * normalized[idx]
                )
                loss = (
                    -objective.sum()
                    + 0.25 * (v - target[idx]).square().sum()
                    + 0.02 * kl(lp, ref[idx]).sum()
                    + 0.005 * (lp.exp() * lp).sum()
                )
                grads = torch.autograd.grad(loss, tuple(model.parameters()))
                torch.cat([g.flatten() for g in grads], out=torch.from_numpy(gradient))
                result = len(idx)
            elif cmd == "kl":
                with torch.no_grad():
                    result = kl(behavior, distribution(model(x)[0], mask)).sum().item()
            elif cmd == "eval":
                result = [d.episode(job, acting_model=model)[2] for job in args[0]]
            elif cmd == "ready":
                result = os.getpid()
            else:
                raise ValueError(cmd)
            pipe.send((None, time.process_time(), result))
    except (KeyboardInterrupt, EOFError):
        return
    except Exception:
        pipe.send((traceback.format_exc(), time.process_time(), None))
    finally:
        pipe.close()


class Workers:
    def __init__(self, model, lanes, *, train_split=None, trade_path=None):
        ctx = mp.get_context("spawn")
        self.model = model
        self.lanes = lanes
        flat = torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy()
        self.weights = RawArray("f", len(flat))
        self.gradients = RawArray("f", lanes * len(flat))
        view(self.weights, -1)[:] = flat
        bind(model, view(self.weights, -1))
        self.gradient = view(self.gradients, (lanes, -1))
        self.pipes, self.children, self.clocks = [], [], []
        for lane in range(lanes):
            parent, child = ctx.Pipe()
            process = ctx.Process(
                target=worker,
                args=(
                    child,
                    self.weights,
                    self.gradients,
                    lane,
                    lanes,
                    train_split,
                    trade_path,
                ),
            )
            process.start()
            child.close()
            self.children.append(process)
            self.pipes.append(parent)
        self.all(("ready",))

    def dispatch(self, commands):
        for pipe, command in zip(self.pipes, commands, strict=True):
            pipe.send(command)
        responses = [pipe.recv() for pipe in self.pipes]
        for error, _, _ in responses:
            if error:
                raise RuntimeError(error)
        self.clocks = [c for _, c, _ in responses]
        return [r for _, _, r in responses]

    def all(self, command):
        return self.dispatch([command] * self.lanes)

    def cpu(self):
        return time.process_time() + sum(self.clocks)

    def update(self, opt, first, batch, points, iteration, heldout):
        parts = np.linspace(first, first + batch, self.lanes + 1, dtype=int)
        stats = self.dispatch(
            [("roll", int(a), int(b), points) for a, b in zip(parts, parts[1:])]
        )
        assert all(fp not in heldout for r in stats for fp in r[3])
        n = sum(r[0] for r in stats)
        mean = sum(r[1] for r in stats) / n
        std = math.sqrt(max(1e-16, sum(r[2] for r in stats) / n - mean * mean))
        batches = math.ceil(n / 2048)
        steps = 0
        for epoch in range(3):
            saved = (
                copy.deepcopy(self.model.state_dict()),
                copy.deepcopy(opt.state_dict()),
            )
            self.all(
                ("epoch", f.seed("dense-ppo", iteration, epoch), batches, mean, std)
            )
            for j in range(batches):
                count = sum(self.all(("gradient", j)))
                if torch.get_num_threads() > 1:
                    grad = torch.from_numpy(self.gradient).sum(dim=0).div_(count)
                else:
                    grad = torch.from_numpy(self.gradient.sum(0) / count)
                pos = 0
                for param in self.model.parameters():
                    param.grad = grad[pos : pos + param.numel()].view_as(param)
                    pos += param.numel()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 0.5, error_if_nonfinite=True
                )
                opt.step()
            shift = sum(self.all(("kl",))) / n
            if not math.isfinite(shift) or shift > 0.03:
                self.model.load_state_dict(saved[0])
                opt.load_state_dict(saved[1])
                for group in opt.param_groups:
                    group["lr"] = max(3e-6, group["lr"] / 2)
                break
            steps += batches
            if shift > 0.012:
                break
        return steps, n, sum(r[4] for r in stats)

    def evaluate(self, jobs):
        packets = [jobs[i :: self.lanes] for i in range(self.lanes)]
        rows = [
            r
            for part in self.dispatch([("eval", packet) for packet in packets])
            for r in part
        ]
        return sorted(rows, key=lambda row: (row["index"], row["seat"]))

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(("stop",))
            except (EOFError, BrokenPipeError):
                pass
            pipe.close()
        for process in self.children:
            process.join()
