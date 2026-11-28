"""Pilot checks against the independently implemented pinned Python game and teacher."""
import random
import numpy as np
import torch
import benchmark as b
from rl_research.t4_backend.layout import R, D, ROLL, BUY, ROBBER, KNIGHT


def result_code(action, result):
    if action == ROLL:
        return sum(result)
    if action == BUY:
        return D.index(result)
    if ROBBER <= action < KNIGHT and result is not None:
        return R.index(result)
    return -1


def reference_branch(game, seat, action, seeds, cutoff):
    color = game.state.colors[seat]
    world = next(b.teacher.sample_worlds(game,color,seeds[0],count=1))[0]
    world.random = random.Random(seeds[1])
    world.state.random = world.random
    for ply in range(20000):
        winner = world.winning_color()
        if winner is not None:
            return float(winner==color),True
        mapping = b.core.legal_actions(world)
        options = sorted(mapping)
        if ply == 0:
            chosen = action
        elif len(options) == 1:
            chosen = options[0]
        elif world.state.current_color() == color:
            x = torch.from_numpy(b.core.encode(world,color))[None]
            logits,v = b.MODEL(x)
            if cutoff:
                return v.sigmoid().item(),False
            chosen = options[int(logits[0,options].argmax())]
        else:
            result = b.teacher.score(world,b.step_seed(seeds[2],ply))
            assert result["complete"]
            chosen = result["selected"]
        world.execute(mapping[chosen])
    raise RuntimeError("Python reference reached action cap")


@torch.inference_mode()
def audit(job, result):
    root = result["root"]
    game = b.core.make_game(b.LAYOUTS[root["board"]],root["episode_seed"])
    for action, outcome in root["prefix"]:
        actual = game.execute(b.core.legal_actions(game)[action])
        assert result_code(action,actual.result)==outcome
    color = game.state.colors[job["seat"]]
    assert game.winning_color() is None and game.state.current_color()==color
    assert sorted(b.core.legal_actions(game))==result["selection"]["legal"]
    board, physical = b.replay(root)
    safe = b.public_state(physical,job["seat"])
    native = b.Batch(b.BACKEND,[board],[safe])
    assert np.array_equal(native.obs([0],[job["seat"]])[0],b.core.encode(game,color))
    if job["index"] < 6:
        choice = result["selection"]
        exact = b.teacher.score(game,job["heuristic"])
        assert exact["complete"]
        scores = dict(zip(exact["ids"],exact["scores"],strict=True))
        assert np.array_equal([scores[a] for a in choice["candidates"]],choice["heuristic_scores"])
        for idx,act in enumerate(choice["candidates"]):
            v,terminal = reference_branch(game,job["seat"],act,job["critic"][0],True)
            assert terminal==bool(choice["critic_terminal"][idx][0])
            assert abs(v-choice["critic_samples"][idx][0]) < 2e-5, (job["board"],v,choice)
        act = choice["choices"]["A"]
        v,terminal = reference_branch(game,job["seat"],act,job["evaluation"][0],False)
        assert terminal and v==result["outcomes"][str(act)][0]
    return True


@torch.inference_mode()
def terminal_fixture(job,result):
    # Controlled, excluded tests: buying the last (known) VP card ends the game before another move.
    board, s = b.replay(result["root"])
    for p in (0,1):
        s = s.copy()
        s["prompt"],s["actor"],s["turn"] = 2,p,p
        s["rolled"][p] = 1
        s["hand"][p] = [0,0,2,2,2]
        s["vp"] = [3,3]
        s["vp"][p] = 9
        s["dev"].fill(0)
        s["played"].fill(0)
        s["played"][p] = [14,2,2,2,0]
        s["buys"] = s["played"].sum(axis=1)
        s["newcards"].fill(0)
        s["deck_n"] = 5
        s["deck"][:5] = 4
        s["old"].fill(0)
        s["cap"].fill(0)
        raw = b.pack(b.public_state(s,p))
        for cutoff in (True,False):
            v,term = b.simulate(board,raw,p,[180],job["critic"][:1],cutoff=cutoff)
            assert v.item()==1 and term.item()
        batch = b.Batch(b.BACKEND,[board],[s])
        batch.step([180],[4])
        w = b.winner_rows(batch.snapshot())[0]
        assert w==p and float(w==1-p)==0.
        # After END, the opponent can buy a guaranteed winning VP from the same deck.
        s["vp"][p],s["vp"][1-p] = 3,9
        s["hand"][1-p] = [0,0,1,1,1]
        s["rolled"][1-p] = 0
        s["used"].fill(0)
        raw = b.pack(b.public_state(s,p))
        for cutoff in (True,False):
            v,term = b.simulate(board,raw,p,[186],job["critic"][:1],cutoff=cutoff)
            assert v.item()==0 and term.item()
