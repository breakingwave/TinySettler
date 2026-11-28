"""Resumable four-player policy training followed by locked, seat-paired evaluation."""

from .common import *
from . import monitor
import copy
import gzip
import sys
import subprocess
from rl_research.procedural.selfplay_ppo import ParallelPPO
from rl_research.procedural.protocol import writer


def frozen(receipt):
    d = read(OUT / receipt)
    assert sha(d["path"]) == d["sha256"]
    return d


def panel(fleet, split, boards, path, tag):
    dest = OUT / "panels" / split / tag
    dest.mkdir(parents=True, exist_ok=True)
    checks = []
    for depth in (2, 3):
        file = dest / f"d{depth}.json"
        model_hash = sha(path)
        if not file.exists():
            rows = []
            for start in range(0, boards, 16):
                jobs = [
                    (split, i, p, depth, "eval", path)
                    for i in range(start, min(start + 16, boards))
                    for p in range(4)
                ]
                for r in fleet.run(jobs):
                    r.pop("views")
                    rows.append(r)
            atomic(file, dict(sha256=model_hash, rows=rows))
        data = read(file)
        assert data["sha256"] == model_hash
        rows = data["rows"]
        assert [(r["index"], r["seat"]) for r in rows] == [
            (i, p) for i in range(boards) for p in range(4)
        ]
        checks.append(rows)
    return checks


def winrate(groups):
    return float(np.mean([r["winner"] == r["seat"] for rows in groups for r in rows]))


def training(fleet, stage, parent, duration):
    receipt = OUT / f"{stage}.json"
    if receipt.exists():
        return frozen(receipt.name)
    selfplay = stage == "self"
    f.torch.set_num_threads(1)
    f.torch.manual_seed(726 + int(selfplay))
    model = f.Model()
    model.load_state_dict(f.torch.load(parent["path"], weights_only=True))
    opt = f.torch.optim.Adam(model.parameters(), lr=3e-5)
    ref = copy.deepcopy(model).eval().requires_grad_(False)
    trainer = ParallelPPO(8, 128)
    resume = OUT / f"{stage}-resume.pt"
    st = dict(
        seconds=0.0,
        games=0,
        index=0,
        transitions=0,
        iterations=0,
        truncations=0,
        steps=0,
        rollbacks=0,
        cpu_seconds=0.0,
    )
    if resume.exists():
        ck = f.torch.load(resume, weights_only=True)
        assert ck["parent"] == parent["sha256"]
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        st = ck["state"]

    monitor.protocol()
    if not selfplay:
        bc_meta = dict(
            stage="bc",
            minute=0,
            seconds=0,
            transitions=0,
            path=parent["path"],
            sha256=parent["sha256"],
        )
        monitor.evaluate(fleet, bc_meta)
        hourly = read(OUT / "dev-1.json")
        monitor.evaluate(
            fleet,
            dict(
                stage="ppo",
                minute=60,
                seconds=3600,
                transitions=hourly["transitions"],
                path=hourly["path"],
                sha256=hourly["sha256"],
            ),
        )
    else:
        monitor.evaluate(
            fleet,
            dict(
                stage="self",
                minute=0,
                seconds=0,
                transitions=0,
                path=parent["path"],
                sha256=parent["sha256"],
            ),
        )

    def check_panel():
        minute = int(st["seconds"] // 1200) * 20
        if minute and (selfplay or minute >= 100):
            monitor.snapshot(fleet, stage, minute, model, st)
        return monitor.decision(monitor.scores(stage))

    verdict = check_panel()
    while st["seconds"] < duration and not verdict["flat"]:
        t = time.monotonic()
        cpu = fleet.cpu()
        path = save_model(model, f"{stage}-acting.pt")
        size = 48 if selfplay else 128

        def workload(i):
            return (stage, i, i % 4, 0 if selfplay else 2 + i // 4 % 2, stage, path)

        rows = fleet.run(
            [workload(i) for i in range(st["index"], st["index"] + size)], pace=False
        )
        completed = [r for r in rows if r["winner"] >= 0]
        views = [v for r in completed for v in r["views"]]
        if selfplay:
            assert all(
                len(r["views"]) == 4 and sum(v["win"] for v in r["views"]) == 1
                for r in completed
            )
        assert views
        metrics = trainer.update(
            model, ref, opt, views, f.seed(stage, "update", st["iterations"])
        )
        consumed = fleet.cpu() - cpu
        time.sleep(max(0, consumed / (0.7 * os.cpu_count()) - (time.monotonic() - t)))
        st["seconds"] += time.monotonic() - t
        st["cpu_seconds"] += consumed
        st["index"] += size
        st["games"] += len(completed)
        st["truncations"] += size - len(completed)
        st["iterations"] += 1
        st["steps"] += metrics["optimizer_steps"]
        st["rollbacks"] += metrics["rollback"]
        st["transitions"] += sum(len(v["rows"][0]) for v in views)
        checkpoint(
            resume,
            dict(
                state=st,
                parent=parent["sha256"],
                model=model.state_dict(),
                optimizer=opt.state_dict(),
            ),
        )
        if st["iterations"] % 10 == 0 or st["seconds"] >= duration:
            log(
                stage,
                **st,
                cpu=100 * st["cpu_seconds"] / os.cpu_count() / st["seconds"],
                update_kl=metrics["kl_old_new"],
            )
        if int(st["seconds"] // 1200) > int(
            (st["seconds"] - (time.monotonic() - t)) // 1200
        ):
            verdict = check_panel()
    trainer.close()
    dest = save_model(model, f"{stage}-last.pt")
    selected = max(
        (r for r in monitor.scores(stage) if r["minute"] > 0), key=lambda r: r["win"]
    )
    info = {
        k: selected[k]
        for k in ("minute", "path", "sha256", "transitions", "win", "d2", "d3")
    }
    info.update(
        training=st,
        parent=parent["sha256"],
        stop_reason="plateau" if verdict["flat"] else "time limit",
        decision=verdict,
    )
    log(
        "stage-finished",
        policy=stage,
        selected_minute=info["minute"],
        reason=info["stop_reason"],
        elapsed=st["seconds"],
    )
    atomic(receipt, info)
    return info


def analyze(data, cal):
    reports = {}
    for j, d in enumerate((2, 3)):
        cr = cal[j]
        cl = np.array([r["luck"] for r in cr])
        cy = np.array([r["winner"] == r["seat"] for r in cr], float)
        beta = (
            float(np.mean((cy - cy.mean()) * (cl - cl.mean())) / cl.var())
            if cl.var() > 0
            else 0.0
        )
        arrays = []
        counts = {}
        for name in ("bc", "ppo", "self"):
            rows = data[name][j]
            assert [(r["fingerprint"], r["seat"]) for r in rows] == [
                (r["fingerprint"], r["seat"]) for r in data["bc"][j]
            ]
            y = np.array([r["winner"] == r["seat"] for r in rows], float)
            counts[name] = dict(
                wins=int(y.sum()),
                games=len(y),
                truncated=sum(r["winner"] < 0 for r in rows),
            )
            adj = y - beta * np.array([r["luck"] for r in rows])
            arrays.append(np.stack([y, adj], 1).reshape(-1, 4, 2).mean(1))
        mats = np.concatenate(
            [*arrays, arrays[1] - arrays[0], arrays[2] - arrays[1], arrays[2] - 0.25], 1
        )
        idx = np.random.default_rng(527).integers(len(mats), size=(5000, len(mats)))
        bs = mats[idx].mean(1)
        stats = {}
        for i, label in enumerate(
            (
                "bc",
                "ppo",
                "self",
                "ppo_minus_bc",
                "self_minus_ppo",
                "self_minus_quarter",
            )
        ):
            stats[label] = {}
            for k, kind in enumerate(("raw", "adjusted")):
                col = i * 2 + k
                stats[label][kind] = dict(
                    rate=float(mats[:, col].mean()),
                    ci95=np.quantile(bs[:, col], [0.025, 0.975]).tolist(),
                )
        reports[str(d)] = dict(counts=counts, beta=beta, stats=stats)
    return reports


def main():
    lock = writer(OUT / "production.lock")
    plan = read(OUT / "pilot.json")
    assert plan["source_sha256"] == f.hashlib.sha256(f.SOURCE.encode()).hexdigest()
    bc = frozen("bc.json")
    fleet = Fleet(workers=min(12, os.cpu_count()))
    for split, n in [("final", 128), ("development", 32), ("luck", 64)]:
        register(
            [
                dict(
                    split=split,
                    index=i,
                    fingerprint=f.l.core.fingerprint(
                        f.fresh(split, i, 0)[0].state.board.map
                    ),
                )
                for i in range(n)
            ]
        )
    ppo = training(fleet, "ppo", bc, 4 * 3600)
    sp = training(fleet, "self", ppo, 2 * 3600)
    policies = dict(bc=bc, ppo=ppo, self=sp)
    cal = panel(fleet, "luck", 64, bc["path"], "bc")
    atomic(OUT / "frozen.json", {k: v["sha256"] for k, v in policies.items()})
    data = {}
    for name, v in policies.items():
        log("final-evaluation", policy=name)
        data[name] = panel(fleet, "final", plan["final_boards"], v["path"], name)
    reports = analyze(data, cal)
    with sqlite3.connect(OUT / "boards.sqlite") as db:
        counts = dict(db.execute("select split,count(*) from boards group by split"))
        assert (
            db.execute("select count(*)=count(distinct fp) from boards").fetchone()[0]
            and counts["final"] == 128
        )
    atomic(
        OUT / "results.json",
        dict(
            depths=reports,
            boards=counts,
            overlap=0,
            checkpoints=policies,
            games=sum(
                n["games"] for r in reports.values() for n in r["counts"].values()
            ),
        ),
    )
    fleet.pool.close()
    fleet.pool.join()
    subprocess.run(
        [
            "/opt/homebrew/bin/python3.11",
            "-m",
            "rl_research.four_player.plot",
            str(OUT),
        ],
        check=True,
    )
    log("complete", games=3072)


if __name__ == "__main__":
    main()
