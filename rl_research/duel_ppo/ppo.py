"""Clipped token PPO with dense, decision-level GAE and a separate board critic."""
import random
from collections import defaultdict

import numpy as np
import torch

CLIP = 0.2


def sampled_logps(logits, ids, allowed=None):
    """Replay temperature and top-k/top-p on the current policy's legal logits."""
    if allowed is None:
        values, vocab = logits.topk(min(20, logits.size(-1)), dim=-1)
    else:
        legal = torch.as_tensor(allowed, device=logits.device)
        values, ix = logits.index_select(-1, legal).topk(min(20, len(allowed)), dim=-1)
        vocab = legal[ix]
    values = values.float() / 0.6
    probs = values.softmax(-1)
    keep = (probs.cumsum(-1) - probs) < 0.95
    logps = values.masked_fill(~keep, -torch.inf).log_softmax(-1)
    return logps.masked_fill(vocab != ids.unsqueeze(-1), -torch.inf).amax(-1)


@torch.no_grad()
def targets(episodes, critic):
    features, targets_, advantages, spans = [], [], [], []
    for summary, rows in episodes:
        if summary["truncated"] or not rows:
            raise ValueError("PPO needs a complete cohort of terminal games with decisions")
        x = torch.stack([r["features"] for r in rows])
        vals = critic(x).flatten().tolist()
        adv = np.zeros(len(rows), dtype=np.float32)
        next_v = carry = 0.0
        for i in reversed(range(len(rows))):
            carry = rows[i]["reward"] + next_v - vals[i] + .95 * carry
            adv[i], next_v = carry, vals[i]
        for i, row in enumerate(rows):
            decision = len(advantages) + i
            for seg in row["segments"]:
                for start in range(0, len(seg["ids"]), 384):
                    stop = min(start + 384, len(seg["ids"]))
                    count = sum(seg["mask"][start:stop])
                    if count:
                        spans.append((seg, start, stop, decision, count))
        features.append(x)
        advantages.extend(adv)
        targets_.extend(adv + np.asarray(vals))
    a = np.asarray(advantages)
    return (torch.cat(features), torch.as_tensor(targets_, dtype=torch.float32),
            ((a - a.mean()) / max(float(a.std()), 1e-8)).tolist(), spans)


def probabilities(model, pieces):
    device = next(model.parameters()).device
    prefix_len = max(len(s["prompt"]) + a for s, a, _, _, _ in pieces)
    n = max(b-a for _, a, b, _, _ in pieces)
    ids = torch.zeros((len(pieces), prefix_len+n), dtype=torch.long, device=device)
    attn = torch.zeros_like(ids)
    for i, (seg, a, b, _, _) in enumerate(pieces):
        seq = seg["prompt"] + seg["ids"][:b]
        lo = prefix_len - len(seg["prompt"]) - a
        ids[i, lo:lo+len(seq)] = torch.as_tensor(seq, device=device)
        attn[i, lo:lo+len(seq)] = 1
    out = model(input_ids=ids, attention_mask=attn, position_ids=(attn.cumsum(1)-1).clamp_min(0),
                use_cache=False, logits_to_keep=n+1)
    logits = out.logits[:, :-1]
    results = []
    for i, (seg, a, b, _, _) in enumerate(pieces):
        mask = torch.as_tensor(seg["mask"][a:b], dtype=torch.bool, device=device)
        new = sampled_logps(logits[i, :b-a][mask], ids[i, prefix_len:prefix_len+b-a][mask], seg["allowed"])
        old = torch.as_tensor(seg["old"][a:b], dtype=torch.float32, device=device)[mask]
        results.append((new, old))
    return results


def microbatches(pieces):
    batch, max_prefix, max_reply = [], 0, 0
    for p in sorted(pieces, key=lambda row: len(row[0]["prompt"]) + row[1]):
        seg, lo, hi, _, _ = p
        prefix, reply = len(seg["prompt"])+lo, hi-lo
        size = (max(prefix, max_prefix) + max(reply, max_reply)) * (len(batch)+1)
        if batch and (size > 10000 or len(batch) == 4):
            yield batch
            batch, max_prefix, max_reply = [], 0, 0
        batch.append(p)
        max_prefix, max_reply = max(prefix, max_prefix), max(reply, max_reply)
    if batch:
        yield batch


@torch.no_grad()
def check_parity(model, spans):
    kinds = defaultdict(list)
    for p in spans:
        kinds[p[0]["kind"]].append(p)
    diagnostics = {}
    for kind, choices in kinds.items():
        errors = []
        for idx in sorted(set(np.linspace(0, len(choices)-1, min(6, len(choices)), dtype=int))):
            (new, old), = probabilities(model, [choices[idx]])
            errors.extend((new-old).abs().cpu().tolist())
        finite = [x for x in errors if np.isfinite(x)]
        dropped = 1 - len(finite)/len(errors)
        mae = float(np.mean(finite)) if finite else float("inf")
        if dropped > .01 or mae > .05:
            raise ValueError(f"Pre-update {kind} probability mismatch: MAE={mae}, removed={dropped}")
        diagnostics[kind] = dict(tokens=len(errors), mae=mae, removed=dropped)
    return diagnostics


def update(episodes, model, critic, actor_opt, critic_opt, seed, *, check_time=None):
    x, returns, adv, spans = targets(episodes, critic)
    if not spans:
        raise ValueError("Cohort has no stochastic assistant tokens")
    parity = check_parity(model, spans)
    rng = random.Random(seed)
    norm_sum = clipped = dropped = sampled = steps = 0
    for _ in range(2):
        rng.shuffle(spans)
        batches = [[] for _ in range(min(4, len(spans)))]
        counts = [0] * len(batches)
        for piece in spans:
            k = min(range(len(batches)), key=counts.__getitem__)
            batches[k].append(piece)
            counts[k] += piece[-1]
        for batch, count in zip(batches, counts, strict=True):
            actor_opt.zero_grad(set_to_none=True)
            for micro in microbatches(batch):
                if check_time is not None:
                    check_time()
                loss = 0
                for (new, old), (_, _, _, decision, _) in zip(probabilities(model, micro), micro, strict=True):
                    ratio = (new-old).exp()
                    a = adv[decision]
                    loss -= torch.minimum(ratio*a, ratio.clamp(1-CLIP, 1+CLIP)*a).sum() / count
                    clipped += int(((ratio.detach()-1).abs() > CLIP).sum())
                    dropped += int((ratio.detach() == 0).sum())
                    sampled += len(ratio)
                loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            norm_sum += float(norm)
            actor_opt.step()
            steps += 1
        critic_opt.zero_grad(set_to_none=True)
        error = (critic(x).flatten() - returns).square().mean()
        error.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
        critic_opt.step()
    if norm_sum == 0:
        raise ValueError("No actor gradient in entire cohort")
    return dict(optimizer_steps=steps, decisions=len(x), policy_tokens=sampled//2,
                clip_fraction=clipped/sampled, removed_fraction=dropped/sampled, mean_grad_norm=norm_sum/steps,
                critic_mse=float(error.detach()), parity=parity)
