"""Keep independent decisions, tree forks and paired CPU reward jobs in flight."""

from collections import deque
from concurrent.futures import wait, FIRST_COMPLETED
from .positions import game, terminal_scores
from .sampling import key


def batch_rollout(engine, pool, batch, tree, step, worlds, domain, development=False):
    trunks = 1 if development else (2 if tree else 4)
    branching = tree and not development
    groups = [[None] * (4 if branching else trunks) for _ in batch]
    # Fixed leaf indices preserve the seed, ancestor and credit assignment even
    # when a later root or a fork finishes first.
    ready = deque((r, i, None, None) for r in range(len(batch)) for i in range(trunks))
    active = {}
    scoring = [{} for _ in batch]
    while ready or active:
        while ready and len(active) < engine.workflow_limit:
            r, i, ancestor, fork = ready.popleft()
            row = batch[r]
            seed = game.seed(domain, step, row[1]["prompt_hash"], i)
            task = engine.workers.submit(engine.sample, row, seed, ancestor, fork)
            active[task] = (r, i)
        completed, _ = wait(active, return_when=FIRST_COMPLETED)
        for task in completed:
            r, i = active.pop(task)
            decision = task.result()
            groups[r][i] = decision
            move_key = key(decision.move)
            if move_key not in scoring[r]:
                scoring[r][move_key] = pool.submit(
                    terminal_scores,
                    batch[r],
                    {move_key: decision.move},
                    worlds,
                    domain,
                    True,
                )
            if branching and i < trunks:
                options = decision.candidates()
                fork = max(options)[1] if options else None
                ready.appendleft((r, i + trunks, decision, fork))
    results = []
    for row, group, jobs in zip(batch, groups, scoring, strict=True):
        scores = {}
        successors = {}
        for move in dict.fromkeys(key(d.move) for d in group):
            rewards, hashes = jobs[move].result()
            scores.update(rewards)
            successors.update(hashes)
        results.append((row, group, scores, successors))
    return results
