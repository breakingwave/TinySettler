"""Ablate search after an offer on every fourth original final-evaluation board."""

from concurrent.futures import ProcessPoolExecutor
import gzip
import json

from rl_research.procedural.protocol import atomic
from . import trade_game as g
from .game import np
from .validate_evaluate_trade import TRADE_RUN

OUT = g.PARENT.parent / "four-player-offer-ranking-v1" / "roles"


def saved_games(arm, index):
    path = TRADE_RUN / "panels/final" / arm / f"{index:04}.jsonl.gz"
    with gzip.open(path, "rt") as file:
        return {(r["seat"], r["rep"]): r for r in map(json.loads, file)}


def run(index):
    saved = {arm: saved_games(arm, index) for arm in ("heuristic", "search")}
    rows = []
    for (seat, rep), baseline in sorted(saved["heuristic"].items()):
        job = g.Job(baseline["split"], index, seat, rep, "eval", "search")
        result = g.play(job, search_roles=("offer",))
        original = saved["search"][seat, rep]
        assert result["winner"] >= 0
        for field in ("fingerprint", "episode", "index", "seat", "rep", "split"):
            assert result[field] == original[field] == baseline[field]
        if (index, seat, rep) == (0, 0, 0):
            assert g.play(job)["winner"] == original["winner"]
        rows.append(
            dict(
                seat=seat,
                rep=rep,
                fingerprint=result["fingerprint"],
                episode=result["episode"],
                heuristic=baseline["winner"],
                search_offers=result["winner"],
                search_all=original["winner"],
            )
        )
    atomic(OUT / f"board-{index:04}.json", rows)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    indices = list(range(0, 128, 4))
    atomic(
        OUT / "protocol.json",
        dict(
            boards=indices,
            seats=list(range(4)),
            reps=[0, 1],
            active_search_roles=["offer"],
            remaining_roles="heuristic",
            workers=8,
        ),
    )
    with ProcessPoolExecutor(8, initializer=g.initialize) as pool:
        boards = list(pool.map(run, indices))
    methods = ["heuristic", "search_offers", "search_all"]
    data = np.array(
        [[[r[m] == r["seat"] for m in methods] for r in board] for board in boards],
        dtype=float,
    )
    means = data.mean(axis=1)
    idx = np.random.default_rng(322).integers(len(boards), size=(10000, len(boards)))
    boot = means[idx].mean(axis=1)
    summary = dict(
        boards=len(boards),
        games=int(data.shape[0] * data.shape[1]),
        wins=dict(zip(methods, data.sum(axis=(0, 1)).astype(int).tolist())),
    )
    for left, right in [(1, 0), (2, 1), (2, 0)]:
        summary[f"{methods[left]}_minus_{methods[right]}"] = dict(
            gain=(means[:, left] - means[:, right]).mean(),
            interval=np.quantile(
                boot[:, left] - boot[:, right], [0.025, 0.975]
            ).tolist(),
        )
    atomic(OUT / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
