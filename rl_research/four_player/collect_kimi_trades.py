"""Resumable Kimi collection with open resources and three frozen trade-enabled PPO seats.

From the repository root, run with the Mac collection environment:
  python -m rl_research.four_player.collect_kimi_trades controls
  python -m rl_research.four_player.collect_kimi_trades kimi
  python -m rl_research.four_player.export_kimi_trades

Defaults to the four-board pilot. For a separate 240-board corpus use --panel corpus.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from rl_research.procedural.protocol import atomic, read, sha, writer
from . import llm_panel as panel
from . import trade_game as g

PREFIX = "kimi-4p-open-trade-v1-"
PAIRS = ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2))
PARENT_ADAPTER = (
    panel.RESULTS
    / "qwen-sft-300-one-epoch-20261123/qwen3/adapter/adapter_model.safetensors"
)


def default_out(name):
    return panel.RESULTS / ("kimi-4p-open-trade-v2-" + name)


def fixtures(name):
    if name == "trade-aware-100":
        checkpoint, m = fixtures("ppo-opening")
        selection = read(default_out("ppo-opening") / "selected-boards.json")
        m["boards"] = [b for b in m["boards"] if b["index"] in selection]
        assert len(m["boards"]) == len(set(selection)) == 50
        m.update(collection_panel=name, board_preview=panel.trade_board_planner.VERSION,
                 guide_sha256=panel.digest(panel.trade_board_planner.GUIDE))
        m["evaluator"]["tools"] = panel.trade_board_planner.BOARD_TOOLS
        m["evaluator"]["board_continuation"] = "Frozen PPO board and trade policies, including replies and confirmations in every seat"
        m["harness_sha256"]["trade_board_planner.py"] = sha(Path(__file__).with_name("trade_board_planner.py"))
        return checkpoint, m
    count = {"pilot": 4, "corpus": 240, "ppo-opening": 220}[name]
    checkpoint, m = panel.panel(True, split=PREFIX + name, board_count=count)
    m["llms"]["qwen"]["adapter_sha256"] = sha(PARENT_ADAPTER)
    m["llms"]["qwen"]["adapter"] = str(PARENT_ADAPTER.relative_to(panel.RESULTS))
    m["protocol"] = "two distinct focal seats per board; one Kimi seat per teacher game"
    m["collection_panel"] = name
    m["harness_sha256"]["collect_kimi_trades.py"] = sha(Path(__file__))
    m["harness_sha256"].update(
        {n: sha(Path(__file__).with_name(n)) for n in ("game.py", "layout.py")}
    )
    excluded = set()
    if name != "pilot":
        for idx in range(1, 5):
            initial, _ = g.native.fresh(PREFIX + "pilot", idx, 0)
            excluded.add(g.l.core.fingerprint(initial.state.board.map))
    if name == "ppo-opening":
        m.update(opening_controller="ppo", setup="Frozen PPO chooses both opening settlements and roads in every seat. Kimi takes over after setup.")
        excluded.update(b["sha256"] for b in read(default_out("corpus") / "manifest.json")["boards"])
    # Keep prior LLM transfer and trade-tool validation layouts out of both splits.
    previous = panel.RESULTS / "four-player-llm-transfer-20261123/manifest.json"
    if previous.exists():
        excluded.update(b["sha256"] for b in read(previous)["boards"])
    for path in panel.RESULTS.glob("llm-exact-trade-validation-*/board-*.json"):
        excluded.add(read(path)["fingerprint"])
    with closing(
        sqlite3.connect(
            (panel.HEAD_RUN / "boards.sqlite").as_uri() + "?mode=ro", uri=True
        )
    ) as db:
        for i, b in enumerate(m["boards"]):
            if (
                b["sha256"] in excluded
                or db.execute(
                    "select 1 from boards where fp=?", (b["sha256"],)
                ).fetchone()
            ):
                raise ValueError(f"Layout overlap at board {b['index']}")
            excluded.add(b["sha256"])
            b["seats"] = list(PAIRS[i % len(PAIRS)])
            b["partition"] = (
                "pilot"
                if name == "pilot"
                else ("train" if i < count * 7 // 10 else "validation" if i < count * 8 // 10 else "test")
            )
    baseline = panel.RESULTS / (PREFIX + name) / "manifest.json"
    if baseline.is_file():
        old = read(baseline)
        matched = (
            "boards",
            "split",
            "engine_sha256",
            "checkpoint_sha256",
            "trade_head_sha256",
            "llms",
            "open_resources",
        )
        if any(m[k] != old[k] for k in matched):
            raise ValueError(
                "Board, seat, stream, model or visibility differs from original collection."
            )
        m["matched_manifest_sha256"] = sha(baseline)
        m["matched_manifest"] = str(baseline.relative_to(panel.RESULTS))
    return checkpoint, m


def run_game(board, seat, arm, manifest, out):
    return panel.play(board, seat, arm, manifest, g.BOARD_NET, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("prepare", "controls", "kimi"))
    ap.add_argument("--panel", choices=("pilot", "corpus", "ppo-opening", "trade-aware-100"), default="pilot")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=8, choices=range(1, 9))
    args = ap.parse_args()
    out = (args.out or default_out(args.panel)).resolve()
    out.mkdir(exist_ok=True, parents=True)
    _, manifest = fixtures(args.panel)
    with writer(out / ".manifest.lock"):
        path = out / "manifest.json"
        if path.exists() and read(path) != manifest:
            raise ValueError("Existing run has a different manifest")
        atomic(path, manifest)
    if args.command == "prepare":
        return
    arm = "ppo" if args.command == "controls" else "kimi"
    with writer(out / f".{arm}.lock"):
        if arm == "kimi" and not (out / "pricing.json").exists():
            match = next(
                m
                for m in panel.sail.request("/models")["data"]
                if m["id"] == panel.KIMI
            )
            tier = panel.sail.CONFIG["service_tier"]
            atomic(
                out / "pricing.json",
                dict(
                    model=panel.KIMI,
                    tier=tier,
                    source=panel.sail.BASE + "/models",
                    utc=datetime.now(timezone.utc).isoformat(),
                    usd_per_million=match["pricing_usd_per_million_tokens"][tier],
                ),
            )
        with ProcessPoolExecutor(args.workers, initializer=g.initialize) as pool:
            jobs = [
                pool.submit(run_game, b, s, arm, manifest, out)
                for b in manifest["boards"]
                for s in b["seats"]
            ]
            for job in as_completed(jobs):
                print(json.dumps(job.result()), flush=True)


if __name__ == "__main__":
    main()
