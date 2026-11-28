"""Compare deployed offer rankings on the 96 saved, held-out validation roots."""

import json
import random
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

from rl_research.procedural.protocol import atomic
from . import evaluate_trade as et
from . import trade_game as g
from . import validate_evaluate_trade as val
from .game import np, seed, torch

OUT = g.PARENT.parent / "four-player-offer-ranking-v1"
REFERENCE_WORLDS = 128
METHODS = ("search_known", "evaluate_trade", "search_mixture")


def file_for(panel, index):
    return OUT / f"{panel}-{index:04}.json"


@torch.inference_mode()
def compare(job):
    panel, index = job
    source = (
        val.DEFAULT_OUT
        if panel == "mixed"
        else val.DEFAULT_OUT.with_name(val.SPLIT + "-mutual")
    )
    saved = json.loads((source / f"board-{index:04}.json").read_text())
    t, menu, exact, styles, rep = val.validation_root(index, panel)
    seat = t.window.owner
    assert (
        t.fp,
        t.episode,
        rep,
        t.decisions,
        int(t.state["turns"]),
        seat + 1,
        list(exact.delta),
    ) == (
        saved["fingerprint"],
        saved["episode"],
        saved["repetition"],
        saved["decision"],
        saved["turn"],
        saved["seat"],
        saved["delta"],
    )
    actions = list(menu)
    if exact not in actions:
        actions.append(exact)
    assert actions[0].kind == "pass" and len(set(actions)) == len(actions)
    mixture = []
    for i in range(4):
        key = seed(t.plan_seed, "estimate", t.ply, t.decisions, i)
        rng = random.Random(seed(key, "styles"))
        mixture.append([rng.choice(et.STYLES) for _ in range(4)])
    scores = {}
    for name, lineups in (("search_known", [styles] * 4), ("search_mixture", mixture)):
        values = g.search_scores(t, actions, lineups)
        if values is None:
            raise RuntimeError(f"Search hit its rollout cap on {panel} {index}")
        scores[name] = values.tolist()
    cache = {}
    estimates = []
    for action in actions[1:]:
        result = et.evaluate(t, action, cache)
        assert result["completed_pairs"] == et.WORLDS
        if action == exact:
            assert result == saved["prediction"]
        estimates.append(result["seats"][seat])
    scores["evaluate_trade"] = [estimates[0]["pass_win"]] + [
        s["offer_win"] for s in estimates
    ]
    choices = {k: int(np.argmax(v)) for k, v in scores.items()}
    winners = []
    for i in range(REFERENCE_WORLDS):
        key = seed(t.plan_seed, "independent-offer-ranking-v1", t.ply, t.decisions, i)
        row = [
            et.branch(val.reference_world(t, key), action, styles)[0]
            for action in actions
        ]
        if min(row) < 0:
            raise RuntimeError("A reference branch failed to reach terminal")
        winners.append(row)
    result = dict(
        panel=panel,
        index=index,
        fingerprint=t.fp,
        episode=t.episode,
        root_seat=seat,
        repetition=rep,
        decision=t.decisions,
        styles=styles,
        actions=[et.describe(a) for a in actions],
        deltas=[a.delta for a in actions],
        exact_id=actions.index(exact),
        scores=scores,
        choices=choices,
        reference_winners=winners,
    )
    atomic(file_for(panel, index), result)
    return result


def comparisons(row, offer_only):
    reference = (np.array(row["reference_winners"]) == row["root_seat"]).mean(axis=0)
    tally = {m: 0.0 for m in METHODS}
    pairs = list(combinations(range(int(offer_only), len(reference)), 2))
    informative = 0
    for i, j in pairs:
        sign = np.sign(reference[i] - reference[j])
        if not sign:
            continue
        informative += 1
        for m in METHODS:
            predicted = np.sign(row["scores"][m][i] - row["scores"][m][j])
            tally[m] += 1.0 if predicted == sign else 0.5 if predicted == 0 else 0.0
    return [len(pairs), informative, *[tally[m] for m in METHODS]]


def summarize(rows):
    n = len(rows)
    boots = np.random.default_rng(20261124).integers(n, size=(10000, n))

    def ci(samples):
        return np.quantile(samples, [0.025, 0.975]).tolist()

    output = dict(
        boards=n,
        candidates=sum(len(r["actions"]) for r in rows),
        reference_continuations=sum(np.size(r["reference_winners"]) for r in rows),
    )
    for label, offers_only in [("all_pairs", False), ("offer_pairs", True)]:
        values = np.array([comparisons(r, offers_only) for r in rows])
        count = values.sum(axis=0)
        resampled = values[boots].sum(axis=1)
        # A panel can have no unequal offer pairs on a bootstrap draw.
        nonempty = resampled[resampled[:, 1] > 0]
        rates = nonempty[:, 2:] / nonempty[:, 1, None]
        output[label] = dict(
            pairs=int(count[0]),
            usable_bootstrap_draws=len(nonempty),
            boards_with_unequal_pairs=int((values[:, 1] > 0).sum()),
            resolved_by_reference=int(count[1]),
            concordance=dict(zip(METHODS, (count[2:] / count[1]).tolist())),
            known_minus_tool_interval=ci(rates[:, 0] - rates[:, 1]),
            mixture_minus_tool_interval=ci(rates[:, 2] - rates[:, 1]),
        )
    gains, choices = [], []
    for r in rows:
        values = (np.array(r["reference_winners"]) == r["root_seat"]).mean(axis=0)
        selected = [r["choices"][m] for m in METHODS]
        gains.append(values[selected] - values[0])
        choices.append(selected)
    gains, choices = np.array(gains), np.array(choices)
    boot_gain = gains[boots].mean(axis=1)
    output["selected"] = {
        m: dict(
            gain_over_pass=gains[:, i].mean(),
            interval=ci(boot_gain[:, i]),
            passes=int(np.count_nonzero(choices[:, i] == 0)),
        )
        for i, m in enumerate(METHODS)
    }
    for i in (0, 2):
        disagreement = choices[:, i] != choices[:, 1]
        delta = gains[:, i] - gains[:, 1]
        output[METHODS[i] + "_minus_tool"] = dict(
            gain=float(delta.mean()),
            interval=ci(boot_gain[:, i] - boot_gain[:, 1]),
            disagreements=int(disagreement.sum()),
            gain_on_disagreements=float(delta[disagreement].mean())
            if disagreement.any()
            else None,
        )
    return output


def main():
    OUT.mkdir(exist_ok=True)
    jobs = [(p, i) for p, n in (("mixed", 64), ("mutual", 32)) for i in range(n)]
    protocol = dict(
        roots=jobs,
        checkpoint=g.BOARD_HASH,
        reference_worlds=REFERENCE_WORLDS,
        search_worlds=4,
        terminal_tool_worlds=et.WORLDS,
        workers=8,
        candidates="pass, original three suggestions, saved exact offer if distinct",
        ranking="proposer win probability; same candidate order, first maximum wins (pass first)",
        primary="pairwise order among offers, excluding reference ties; predicted ties earn half",
        secondary="paired gain of chosen move versus pass and versus the other selector",
        reference="actual dealt hands and fixed trade styles; shared independent deck, dice and theft per root/world",
    )
    atomic(OUT / "protocol.json", protocol)
    with ProcessPoolExecutor(8, initializer=g.initialize) as pool:
        rows = list(pool.map(compare, jobs))
    save_summary(rows)


def save_summary(rows):
    assert len({r["fingerprint"] for r in rows}) == 96
    result = {
        label: summarize([r for r in rows if label == "all" or r["panel"] == label])
        for label in ("all", "mixed", "mutual")
    }
    atomic(OUT / "summary.json", result)
    print(json.dumps(result["all"], indent=2))


if __name__ == "__main__":
    main()
