"""Synchronous, sample-weighted minibatch gradients for one shared CPU PPO model."""

import copy
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
from rl_research.bc_alpha_ppo import optimization as ppo


class ParallelPPO:
    def __init__(self, lanes, per_lane=256):
        self.lanes = lanes
        self.minibatch = lanes * per_lane
        self.pool = ThreadPoolExecutor(max_workers=lanes)

    def close(self):
        self.pool.shutdown()

    def update(self, model, reference, opt, games, seed):
        start = time.monotonic()
        x, mask, actions, behavior, values, y, adv = ppo.prepare(games, "cpu", False)
        columns = torch.arange(len(x))
        pieces = [a for a in columns.tensor_split(self.lanes) if len(a)]

        @torch.no_grad()
        def cache(idx):
            logits, v = model(x[idx])
            lp = ppo.distribution(logits, mask[idx])
            ref = ppo.distribution(reference(x[idx])[0], mask[idx])
            e = (
                (lp.gather(1, actions[idx, None]).squeeze(1) - behavior[idx])
                .abs()
                .max()
                .item()
            )
            ev = (2 * v.sigmoid() - 1 - values[idx]).abs().max().item()
            return lp, ref, e, ev

        caches = list(self.pool.map(cache, pieces))
        old = torch.cat([c[0] for c in caches])
        ref = torch.cat([c[1] for c in caches])
        error = max(c[2] for c in caches)
        verror = max(c[3] for c in caches)
        if max(error, verror) > 2e-4:
            raise ValueError(f"self-play behavior mismatch {error} {verror}")
        params = tuple(model.parameters())

        def gradient(idx):
            logits, v = model(x[idx])
            lp = ppo.distribution(logits, mask[idx])
            ratio = (lp.gather(1, actions[idx, None]).squeeze(1) - behavior[idx]).exp()
            objective = torch.minimum(
                ratio * adv[idx], ratio.clamp(0.9, 1.1) * adv[idx]
            )
            entropy = -(lp.exp() * lp).sum(-1)
            loss = (
                -objective.sum()
                + 0.25 * F.binary_cross_entropy_with_logits(v, y[idx], reduction="sum")
                + 0.02 * ppo.kl(lp, ref[idx]).sum()
                - 0.005 * entropy.sum()
            )
            return torch.autograd.grad(loss, params)

        @torch.no_grad()
        def scores(idx):
            lp = ppo.distribution(model(x[idx])[0], mask[idx])
            return (
                ppo.kl(old[idx], lp).sum().item(),
                ppo.kl(lp, ref[idx]).sum().item(),
                (-(lp.exp() * lp).sum()).item(),
            )

        rng = np.random.default_rng(seed)
        accepted = attempted = steps = 0
        rollback = 0
        for _ in range(3):
            saved_model = copy.deepcopy(model.state_dict())
            saved_opt = copy.deepcopy(opt.state_dict())
            order = torch.from_numpy(rng.permutation(len(x)))
            for batch in order.split(self.minibatch):
                shards = [a for a in batch.tensor_split(self.lanes) if len(a)]
                results = iter(self.pool.map(gradient, shards))
                total = list(next(results))
                for grads in results:
                    torch._foreach_add_(total, grads)
                torch._foreach_div_(total, len(batch))
                for par, g in zip(params, total, strict=True):
                    par.grad = g
                torch.nn.utils.clip_grad_norm_(params, 0.5, error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
                attempted += 1
            metrics = np.sum(list(self.pool.map(scores, pieces)), axis=0) / len(x)
            if not np.all(np.isfinite(metrics)) or metrics[0] > 0.03:
                model.load_state_dict(saved_model)
                opt.load_state_dict(saved_opt)
                for group in opt.param_groups:
                    group["lr"] = max(3e-6, group["lr"] * 0.5)
                rollback = 1
                metrics = np.sum(list(self.pool.map(scores, pieces)), axis=0) / len(x)
                break
            steps = attempted
            accepted += 1
            if metrics[0] > 0.012:
                break
        return dict(
            optimizer_steps=steps,
            optimizer_steps_attempted=attempted,
            epochs_accepted=accepted,
            rollback=rollback,
            kl_old_new=float(metrics[0]),
            kl_policy_parent=float(metrics[1]),
            entropy=float(metrics[2]),
            behavior_logp_max_error=error,
            behavior_value_max_error=verror,
            learning_rate=opt.param_groups[0]["lr"],
            update_seconds=time.monotonic() - start,
        )
