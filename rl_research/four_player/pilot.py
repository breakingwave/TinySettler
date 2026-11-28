from .common import *
from .audit import run as audit
from rl_research.procedural.selfplay_ppo import ParallelPPO
import copy


def main():
    from rl_research.procedural.protocol import writer

    lock = writer(OUT / "pilot.lock")
    atomic(OUT / "parity.json", audit())
    f.torch.manual_seed(723)
    f.torch.set_num_threads(1)
    net = f.Model()
    path = save_model(net, "pilot.pt")
    ref = copy.deepcopy(net).requires_grad_(False)
    opt = f.torch.optim.Adam(net.parameters(), lr=3e-5)
    trainer = ParallelPPO(4, 128)
    fleet = Fleet()
    rates = {}
    for mode, depth in [
        ("bc", 2),
        ("benchmark", 2),
        ("benchmark", 3),
        ("eval", 2),
        ("eval", 3),
        ("ppo", 2),
        ("ppo", 3),
        ("self", 0),
    ]:
        t = time.monotonic()
        key = f"{mode}-{depth}"
        n = 32
        modelpath = save_model(net, f"pilot-{key}.pt")
        group = fleet.run(
            [(f"pilot-{key}", i, i % 4, depth, mode, modelpath) for i in range(n)]
        )
        ntrans = 0
        if mode == "bc":
            ntrans = pack(group, OUT / "pilot-bc.npz")
        if mode in ("ppo", "self"):
            views = [v for r in group for v in r["views"]]
            ntrans = sum(len(v["rows"][0]) for v in views)
            stats = trainer.update(net, ref, opt, views, 23)
        assert all(r["winner"] >= 0 for r in group)
        dt = time.monotonic() - t
        rates[key] = dict(
            games=n,
            seconds=dt,
            games_s=n / dt,
            transitions_s=ntrans / dt,
            queries=sum(r["queries"] for r in group),
        )
        if mode == "benchmark":
            rates[key]["teacher_wins"] = sum(r["winner"] == r["seat"] for r in group)
        log("pilot", arm=key, **rates[key])
    trainer.close()
    fleet.pool.close()
    fleet.pool.join()
    # Lock the production scope from costs, independent of win rates.
    bcgames = (
        10000
        if 10000 / rates["bc-2"]["games_s"] < 7200
        and (OUT / "pilot-bc.npz").stat().st_size * 10000 / 32 < 2e9
        else 1000
    )
    boards = 128
    eval_sec = sum(boards * 4 * 3 / rates[f"eval-{d}"]["games_s"] for d in (2, 3))
    total = 21600 + 1.35 * (bcgames / rates["bc-2"]["games_s"] + eval_sec) + 1800
    atomic(
        OUT / "pilot.json",
        dict(
            rates=rates,
            bc_games=bcgames,
            final_boards=boards,
            estimated_seconds=total,
            cpu_percent=fleet.stats(),
            source_sha256=f.hashlib.sha256(f.SOURCE.encode()).hexdigest(),
        ),
    )


if __name__ == "__main__":
    main()
