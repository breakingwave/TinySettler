"""Independently reconcile published win rates, board identities and frozen checkpoints."""

from .common import *
import math


def main():
    result = read(OUT / "results.json")
    reports = result["depths"]
    models = result["checkpoints"]
    assert (
        sha(models["bc"]["path"]) == models["ppo"]["parent"]
        and sha(models["ppo"]["path"]) == models["self"]["parent"]
    )
    from . import monitor

    for stage, limit in (("ppo", 14400), ("self", 7200)):
        m = models[stage]
        history = monitor.scores(stage)
        assert all(r["games"] == 8000 for r in history)
        assert (
            m["sha256"]
            == max((r for r in history if r["minute"] > 0), key=lambda r: r["win"])[
                "sha256"
            ]
        )
        assert monitor.decision(history) == m["decision"]
        assert (m["stop_reason"] == "plateau" and m["decision"]["flat"]) or m[
            "training"
        ]["seconds"] >= limit
    for m in models.values():
        assert sha(m["path"]) == m["sha256"]
        f.Model().load_state_dict(f.torch.load(m["path"], weights_only=True))
    total = 0
    identities = None
    fingerprints = set()
    for d in ("2", "3"):
        for arm in ("bc", "ppo", "self"):
            pane = read(OUT / "panels" / "final" / arm / f"d{d}.json")
            assert pane["sha256"] == models[arm]["sha256"]
            rows = pane["rows"]
            new = [(r["index"], r["seat"], r["fingerprint"]) for r in rows]
            if identities is None:
                identities = new
            assert identities == new and len(set(new)) == len(new) == 512
            wins = sum(r["winner"] == r["seat"] for r in rows)
            assert wins == reports[d]["counts"][arm]["wins"] and all(
                r["depth"] == int(d) for r in rows
            )
            assert math.isclose(wins / 512, reports[d]["stats"][arm]["raw"]["rate"])
            adjusted = np.mean(
                [
                    int(r["winner"] == r["seat"]) - reports[d]["beta"] * r["luck"]
                    for r in rows
                ]
            )
            assert math.isclose(
                adjusted, reports[d]["stats"][arm]["adjusted"]["rate"], abs_tol=1e-12
            )
            fingerprints.update(r["fingerprint"] for r in rows)
            total += len(rows)
    assert len(fingerprints) == 128 and total == result["games"] == 3072
    with sqlite3.connect(OUT / "boards.sqlite") as db:
        assert (
            set(v[0] for v in db.execute("select fp from boards where split='final'"))
            == fingerprints
        )
        assert db.execute("select count(*)=count(distinct fp) from boards").fetchone()[
            0
        ]
    assert (OUT / "win-rates.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    atomic(
        OUT / "verified.json",
        dict(
            games=total,
            boards=len(fingerprints),
            training_overlap=0,
            sources={p.name: sha(p) for p in sorted(f.HERE.glob("*.py"))},
            raw_and_adjusted_agree=True,
            checkpoint_hashes=read(OUT / "frozen.json"),
            chart_sha256=sha(OUT / "win-rates.png"),
        ),
    )


if __name__ == "__main__":
    main()
