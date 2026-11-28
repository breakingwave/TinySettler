"""Run 64 interleaved complete games. Every chance draw uses its episode RNG."""
from collections import Counter
import time

import numpy as np
import torch
from rl_research.bc_dagger_stage1 import core
from rl_research.bc_alpha_ppo import optimization
from .backend import Batch
from .layout import board_array, state_array, ROBBER, KNIGHT, ROLL, BUY

clock = time.perf_counter


def live_outcome(s, board, action, rng):
    if action==ROLL:
        return rng.randint(1,6)+rng.randint(1,6)
    if action==BUY:
        return int(s['deck'][s['deck_n']-1])
    if ROBBER<=action<KNIGHT and board['args'][action,1]==1:
        counts = s['hand'][1-s['actor']]
        index = rng.randrange(int(counts.sum()))
        return int(np.searchsorted(counts.cumsum(),index,side='right'))
    return -1


@torch.inference_mode()
def collect(backend, layouts, entries, model, greedy=False, record=None):
    if record is None:
        record = not greedy
    start = clock()
    transfer_start = backend.transfer_seconds
    stages = Counter()
    boards, initial, dice, policy = [], [], [], []
    records = [[] for _ in entries]
    values = [[] for _ in entries]
    n = len(entries)
    seats = np.array([e['seat'] for e in entries],np.int32)
    for entry in entries:
        g = core.make_game(layouts[entry['board_id']],entry['episode_seed'])
        boards.append(board_array(g))
        initial.append(state_array(g))
        dice.append(g.random)
        policy.append(np.random.default_rng(core.stable_seed(entry['episode_seed'],'learner-policy')))
    batch = Batch(backend,boards,initial)
    stages['simulator'] += clock()-start
    steps = np.zeros(n,np.int32)
    queries = np.zeros(n,np.int32)
    while True:
        tick = clock()
        states = batch.snapshot()
        wins = states['vp']+states['dev'][:,:,4]>=10
        active = np.flatnonzero(~wins.any(axis=1))
        if not len(active):
            break
        if (steps[active]>=20000).any() or (states['turns'][active]>=1000).any():
            raise RuntimeError("Game exceeded campaign action/turn limit")
        masks = batch.masks()
        ids = np.full(n,-1,np.int32)
        forced = masks.sum(axis=1)==1
        ids[active[forced[active]]] = masks[active[forced[active]]].argmax(axis=1)
        choice = active[~forced[active]]
        learners = choice[states['actor'][choice]==seats[choice]]
        opponents = choice[states['actor'][choice]!=seats[choice]]
        stages['simulator'] += clock()-tick
        if len(opponents):
            tick = clock()
            legal = [np.flatnonzero(masks[i]) for i in opponents]
            seeds = [core.stable_seed(entries[i]['planning_seed'],int(steps[i])) for i in opponents]
            scores, _ = batch.score(opponents,legal,seeds)
            for i, options, score in zip(opponents,legal,scores):
                ids[i] = options[np.argmax(score)]
            queries[opponents] += 1
            stages['search'] += clock()-tick
        if len(learners):
            tick = clock()
            obs = batch.obs(learners,seats[learners])
            x = torch.from_numpy(obs) if backend.device=='cpu' else torch.from_dlpack(obs)
            if backend.device=='cuda':
                mask = torch.from_dlpack(backend.upload(masks[learners].view(np.uint8))).bool()
            else:
                mask = torch.from_numpy(masks[learners])
            stages['simulator'] += clock()-tick
            tick = clock()
            logits, v = model(x)
            lp = optimization.distribution(logits,mask)
            prob_value = v.sigmoid()
            optimization.sync(backend.device)
            stages['inference'] += clock()-tick
            tick = clock()
            logp, v = lp.cpu().numpy(), prob_value.cpu().numpy()
            host_x = x.cpu().numpy() if record else None
            if backend.device=='cuda':
                backend.transfer_seconds += clock()-tick
            tick = clock()
            for j,i in enumerate(learners):
                options = np.flatnonzero(masks[i])
                legal_lp = logp[j,options]
                if greedy:
                    ids[i] = options[legal_lp.argmax()]
                else:
                    probs = np.exp(legal_lp.astype(np.float64))
                    ids[i] = policy[i].choice(options,p=probs/probs.sum())
                if record:
                    records[i].append((host_x[j].copy(),masks[i].copy(),int(ids[i]),
                                       logp[j,ids[i]],np.float32(2*float(v[j])-1)))
                values[i].append(float(v[j]))
            stages['policy_sampling'] += clock()-tick
        tick = clock()
        outcomes = np.full(n,-1,np.int32)
        for i in active:
            outcomes[i] = live_outcome(states[i],boards[i],ids[i],dice[i])
        batch.step(ids,outcomes)
        steps[active]+=1
        stages['simulator'] += clock()-tick
    games = []
    for i,entry in enumerate(entries):
        win = bool(wins[i,seats[i]])
        p = np.clip(values[i],1e-7,1-1e-7)
        rows = None if not record else tuple(np.stack(column) for column in zip(*records[i]))
        games.append(dict(entry=entry,win=win,choices=len(p),rows=rows,actions=int(steps[i]),queries=int(queries[i]),
                          calibration=dict(n=len(p),squared=float(np.square(p-win).sum()),
                                           log_loss=float(-(win*np.log(p)+(1-int(win))*np.log1p(-p)).sum()))))
    return games, dict(stages,transfer_seconds=backend.transfer_seconds-transfer_start,
                       roots=int(queries.sum()),wall=clock()-start)
