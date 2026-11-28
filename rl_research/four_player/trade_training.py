"""Fit only the candidate scorer. Board embeddings come from the frozen policy."""

from .game import np, torch, nn
from .trading import FEATURES, MAX_MENU


def update(model, optimizer, games, mode, baseline, key):
    rows = [(r, int(r[4] == g["winner"])) for g in games for r in g["rows"]]
    n = len(rows)
    if n == 0:
        raise ValueError("No genuine terminal trade decisions in batch")
    x = np.zeros((n, MAX_MENU, FEATURES), np.float32)
    mask = np.zeros((n, MAX_MENU), bool)
    for i, ((_, options, action, *_), _) in enumerate(rows):
        length = len(options)
        if not 0 <= action < length <= MAX_MENU:
            raise ValueError("Corrupt recorded trade menu")
        x[i, :length] = options
        mask[i, :length] = True
    emb = torch.from_numpy(np.stack([r[0] for r, _ in rows]))
    x, mask = torch.from_numpy(x), torch.from_numpy(mask)
    actions = torch.tensor([r[2] for r, _ in rows])
    old = torch.tensor([r[3] for r, _ in rows], dtype=torch.float32)
    groups = np.array([r[5] * 2 + r[6] for r, _ in rows])
    outcome = np.array([win for _, win in rows], dtype=np.float32)
    levels = np.array(baseline, dtype=np.float32)
    adv = torch.from_numpy(outcome - levels[groups])
    rng = np.random.default_rng(key)
    roles = groups // 2
    strata = [np.flatnonzero(roles == role) for role in np.unique(roles)]
    steps = 0
    total_loss = 0.0
    max_drift = 0.0
    if mode == "ppo":
        with torch.no_grad():
            for start in range(0, n, 512):
                sl = slice(start, start + 512)
                lp = model(emb[sl], x[sl], mask[sl]).log_softmax(-1)
                drift = (
                    (lp.gather(1, actions[sl, None]).squeeze(1) - old[sl]).abs().max()
                )
                max_drift = max(max_drift, drift.item())
        if max_drift > 2e-4:
            raise ValueError(f"Stale PPO behavior probabilities: {max_drift}")
    for _ in range(2):
        if mode == "bc":
            order = np.concatenate(
                [
                    rng.choice(group, size=(n + len(strata) - 1) // len(strata))
                    for group in strata
                ]
            )
            rng.shuffle(order)
        else:
            order = rng.permutation(n)
        for start in range(0, len(order), 256):
            idx = order[start : start + 256]
            logits = model(emb[idx], x[idx], mask[idx])
            if mode == "bc":
                loss = nn.functional.cross_entropy(logits, actions[idx])
            else:
                lp = logits.log_softmax(-1)
                ratio = (lp.gather(1, actions[idx, None]).squeeze(1) - old[idx]).exp()
                gain = torch.minimum(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx])
                entropy = -(lp.exp() * lp.masked_fill(~mask[idx], 0)).sum(-1)
                loss = -(gain + 0.01 * entropy).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            total_loss += loss.item()
    if mode == "ppo":
        for group in np.unique(groups):
            levels[group] = 0.8 * levels[group] + 0.2 * outcome[groups == group].mean()
    return dict(
        decisions=n,
        optimizer_steps=steps,
        loss=total_loss / steps,
        max_behavior_logp_error=max_drift,
        roles=np.bincount(roles, minlength=3).tolist(),
        baseline=levels.tolist(),
    )
