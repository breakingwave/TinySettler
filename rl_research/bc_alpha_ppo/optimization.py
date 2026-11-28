import copy
import time

import numpy as np
import torch
from torch.nn import functional as F


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def reset_value(model):
    with torch.no_grad():
        model.value.weight.zero_()
        model.value.bias.zero_()


def prepare(games, device, warmup):
    # Held-out critic benchmark roots and all descendant RNG streams own these 64-bit prefixes.
    for game in games:
        entry = game.get("entry", {})
        if game.get("evaluation_only") or any(
            0x4350 <= (int(entry.get(key, 0)) >> 48) <= 0x4353
            for key in ("episode_seed", "planning_seed")
        ):
            raise ValueError("Held-out critic benchmark game cannot be used for PPO")
    columns = [torch.as_tensor(np.concatenate(c), device=device)
               for c in zip(*(g["rows"] for g in games))]
    targets, advantages = [], []
    for game in games:
        v = game["rows"][4]
        reward = 1.0 if game["win"] else -1.0
        targets.extend([float(game["win"])] * len(v))
        if warmup:
            advantages.extend([reward] * len(v))
            continue
        gae = 0.0
        adv = np.empty_like(v)
        for i in reversed(range(len(v))):
            bootstrap = reward if i == len(v)-1 else float(v[i+1])
            gae = bootstrap - float(v[i]) + .95 * gae
            adv[i] = gae
        advantages.extend(adv)
    a = torch.tensor(advantages, device=device, dtype=torch.float32)
    y = torch.tensor(targets, device=device, dtype=torch.float32)
    return (*columns, y, (a - a.mean()) / a.std(unbiased=False).clamp_min(1e-8))


def distribution(logits, mask):
    return logits.masked_fill(~mask, -1e9).log_softmax(-1)


def kl(log_p, log_q):
    return (log_p.exp() * (log_p - log_q)).sum(-1)


def update(model, reference, optimizer, games, *, device, seed, warmup, epochs=3, minibatch=256):
    sync(device)
    start = time.perf_counter()
    x, mask, actions, saved_lp, saved_value, y, adv = prepare(games, device, warmup)
    with torch.no_grad():
        old_logits, old_v = model(x)
        old = distribution(old_logits, mask)
        bc = distribution(reference(x)[0], mask)
        error = (old.gather(1, actions[:, None]).squeeze(1) - saved_lp).abs().max().item()
        value_error = ((2 * old_v.sigmoid() - 1) - saved_value).abs().max().item()
        if error > 2e-4 or value_error > 2e-4:
            raise RuntimeError(f"Behavior mismatch before PPO (logp {error}, value {value_error})")
        old_brier = ((old_v.sigmoid() - y)**2).mean().item()
        value_bce = F.binary_cross_entropy_with_logits(old_v, y).item()
    rng = np.random.default_rng(seed)
    steps = accepted = attempted = 0
    rejected = False
    grad_norm = 0.
    for _ in range(epochs):
        saved_model, saved_opt = copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict())
        indices = rng.permutation(len(x))
        for offset in range(0, len(indices), minibatch):
            idx = torch.as_tensor(indices[offset:offset+minibatch], device=device)
            h = model.body(x[idx])
            log_p = distribution(model.policy(h), mask[idx])
            value = model.value(h.detach() if warmup else h).squeeze(-1)
            new_lp = log_p.gather(1, actions[idx, None]).squeeze(1)
            ratio = (new_lp - saved_lp[idx]).exp()
            objective = torch.minimum(ratio * adv[idx], ratio.clamp(.9, 1.1) * adv[idx])
            entropy = -(log_p.exp() * log_p).sum(-1)
            loss = (-objective.mean() + .25 * F.binary_cross_entropy_with_logits(value, y[idx])
                    + .02 * kl(log_p, bc[idx]).mean() - .005 * entropy.mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True))
            optimizer.step()
            attempted += 1
        with torch.no_grad():
            after = distribution(model(x)[0], mask)
            shift = float(kl(old, after).mean())
        if not np.isfinite(shift) or shift > .03:
            model.load_state_dict(saved_model)
            optimizer.load_state_dict(saved_opt)
            for group in optimizer.param_groups:
                group["lr"] = max(3e-6, group["lr"] * .5)
            rejected = True
            break
        steps = attempted
        accepted += 1
        if shift > .012:
            break
    with torch.no_grad():
        after = distribution(model(x)[0], mask)
        ratios = (after.gather(1, actions[:, None]).squeeze(1) - saved_lp).exp()
        metrics = dict(kl_old_new=float(kl(old, after).mean()), kl_policy_bc=float(kl(after, bc).mean()),
                       entropy=float(-(after.exp() * after).sum(-1).mean()),
                       clip_fraction=float(((ratios-1).abs() > .1).float().mean()),
                       brier_before=old_brier, value_bce_before=value_bce,
                       critic_warmup=int(warmup), epochs_accepted=accepted, optimizer_steps=steps,
                       optimizer_steps_attempted=attempted, rollback=int(rejected),
                       learning_rate=optimizer.param_groups[0]["lr"], grad_norm_last=grad_norm,
                       behavior_logp_max_error=error, behavior_value_max_error=value_error)
    sync(device)
    metrics["update_seconds"] = time.perf_counter() - start
    return metrics
