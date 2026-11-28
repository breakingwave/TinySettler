"""Resumable four-hour, CPU-capped four-player trade-head campaign."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import time

from . import game as native
from .game import np, torch, seed
from .trade_game import BOARD_CHECKPOINT, BOARD_HASH, PARENT, Job, initialize, play
from .trade_training import update
from .trading import TradeHead
from rl_research.procedural.protocol import atomic, checkpoint, read, sha, writer

ARMS = ("pass", "heuristic", "search", "bc", "ppo")


class StageTimeout(Exception):
    pass


def evaluation_schedule(out):
    path = out / "evaluation-schedule.json"
    schedule = read(path) if path.exists() else {}
    minutes = schedule.get("interval_training_minutes", 20)
    if type(minutes) is not int or minutes < 1:
        raise ValueError(
            "Evaluation interval must be a positive number of training minutes"
        )
    return 60 * minutes, schedule.get("evaluate_now_id")


def alarm(signum, frame):
    raise StageTimeout()


def worker(task):
    job, deadline = task
    remaining = deadline - time.time()
    if remaining <= 0:
        return None, time.process_time(), os.getpid()
    signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        result = play(job)
    except StageTimeout:
        result = None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
    return result, time.process_time(), os.getpid()


def save_rows(path, rows):
    temp = path.with_suffix(".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(temp, "wt", compresslevel=3) as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    os.replace(temp, path)


def load_rows(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def slim(row):
    return {k: v for k, v in row.items() if k not in ("rows", "audit")}


class Campaign:
    def __init__(self, out, workers, smoke):
        self.out, self.smoke = out, smoke
        self.workers = workers
        self.out.mkdir(parents=True, exist_ok=True)
        self.lock = writer(out / "campaign.lock")
        self.workload = "trade-v1-" + out.name
        self.config = dict(
            smoke=smoke,
            workers=workers,
            cpu_fraction=0.70,
            board_hash=BOARD_HASH,
            board_checkpoint=str(BOARD_CHECKPOINT),
            namespace=self.workload,
            native_source=native.hashlib.sha256(native.SOURCE.encode()).hexdigest(),
            source={
                f: sha(Path(__file__).with_name(f))
                for f in (
                    "trade_game.py",
                    "trading.py",
                    "trade_training.py",
                    "trade_campaign.py",
                    "trade_report.py",
                    "llm_game.py",
                    "game.py",
                )
            },
            candidate_offers=3,
            belief_samples=2,
            search_worlds=4,
            search_turns=4,
            roles=["offer", "reply", "confirm"],
            clock_minutes=4 if smoke else 240,
            cpu_count=os.cpu_count(),
            lineup=["heuristic", "immediate"],
            split_seed_definition="native.fresh(namespace-split, index, focal_seat, repetition)",
        )
        if (out / "config.json").exists() and read(out / "config.json") != self.config:
            raise ValueError("Run configuration or sources changed")
        atomic(out / "config.json", self.config)
        clock_path = out / "clock.json"
        if not clock_path.exists():
            now = time.time()
            atomic(
                clock_path,
                dict(start=now, deadline=now + 60 * self.config["clock_minutes"]),
            )
        self.start_time = read(clock_path)["start"]
        self.deadline = read(clock_path)["deadline"]
        self.db = sqlite3.connect(out / "boards.sqlite")
        self.db.execute(
            "create table if not exists boards(split text, idx integer, fp text unique, primary key(split,idx))"
        )
        self.prior = sqlite3.connect(
            (PARENT / "boards.sqlite").as_uri() + "?mode=ro", uri=True
        )
        self.worker_clocks = {}
        self.cpu0 = time.process_time()
        self.wall0 = time.monotonic()
        self.last_wall = self.wall0
        self.last_cpu = 0.0
        self.latest_cpu = 0.0
        self.pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=initialize,
        )
        torch.manual_seed(84721)
        torch.set_num_threads(1)
        self.head = TradeHead()
        self.init_head = out / "initial-head.pt"
        if not self.init_head.exists():
            checkpoint(self.init_head, self.head.state_dict())

    def when(self, minute):
        return self.start_time + (1 if self.smoke else 60) * minute

    def split(self, name):
        return self.workload + "-" + name

    def log(self, stage, **info):
        row = dict(
            stage=stage,
            utc=time.time(),
            elapsed_seconds=time.time() - self.start_time,
            deadline=self.deadline,
            pid=os.getpid(),
            workers=self.workers,
            mean_cpu_percent=round(self.latest_cpu, 2),
            **info,
        )
        with (self.out / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        atomic(self.out / "progress.json", row)
        print(json.dumps(row), flush=True)

    def register(self, rows):
        with self.db:
            for row in rows:
                ident = (row["split"], row["index"])
                prev = self.db.execute(
                    "select fp from boards where split=? and idx=?", ident
                ).fetchone()
                if prev:
                    if prev[0] != row["fingerprint"]:
                        raise ValueError("Layout changed on replay")
                else:
                    if self.prior.execute(
                        "select 1 from boards where fp=?", (row["fingerprint"],)
                    ).fetchone():
                        raise ValueError(
                            "Layout overlaps previous four-player experiment"
                        )
                    self.db.execute(
                        "insert into boards values(?,?,?)", (*ident, row["fingerprint"])
                    )

    def run_jobs(self, jobs, deadline):
        deadline = min(deadline, self.deadline)
        if time.time() >= deadline:
            raise StageTimeout()
        result = []
        timed_out = False
        for row, cpu, pid in self.pool.map(
            worker, ((j, deadline) for j in jobs), chunksize=1
        ):
            self.worker_clocks[pid] = max(cpu, self.worker_clocks.get(pid, 0.0))
            if row is None:
                timed_out = True
            else:
                result.append(row)
        self.register(result)
        used = sum(self.worker_clocks.values()) + time.process_time() - self.cpu0
        wall = time.monotonic() - self.last_wall
        delay = max(0.0, (used - self.last_cpu) / (0.7 * os.cpu_count()) - wall)
        if delay:
            time.sleep(min(delay, max(0, deadline - time.time())))
        self.latest_cpu = (
            100 * used / ((time.monotonic() - self.wall0) * os.cpu_count())
        )
        self.last_cpu, self.last_wall = used, time.monotonic()
        if timed_out:
            raise StageTimeout()
        return result

    def cases(self, split, board, arm, path="", record=False, mode="eval"):
        actual = "head" if arm in ("bc", "ppo") else arm
        return [
            Job(
                self.split(split),
                board,
                seat,
                rep,
                mode,
                actual,
                str(path),
                record=record,
            )
            for seat in range(4)
            for rep in range(2)
        ]

    def pilot(self):
        path = self.out / "pilot.json"
        if path.exists():
            return read(path)
        self.log("timing-pilot")
        rates = {}
        deadline = self.when(20) if not self.smoke else self.when(100)
        self.run_jobs(self.cases("warmup", 0, "bc", self.init_head), deadline)
        for arm in ("pass", "heuristic", "bc", "ppo", "search"):
            if arm == "ppo":
                rates[arm] = rates["bc"]  # identical head inference and menu
                continue
            jobs = self.cases("timing", 0, arm, self.init_head)
            if not self.smoke:
                jobs += self.cases("timing", 1, arm, self.init_head)
            start = time.monotonic()
            try:
                rows = self.run_jobs(jobs, deadline)
            except StageTimeout:
                if arm != "search":
                    raise
                rates[arm] = 0.0
                continue
            rates[arm] = len(rows) / (time.monotonic() - start)
            self.log("timing-pilot", method=arm, games=len(rows), games_s=rates[arm])
        final_arms = list(ARMS)
        count_choices = [32, 64, 128, 256, 512, 1000]

        def size(methods, seconds):
            costs = [8 / rates[a] if rates[a] else float("inf") for a in methods]
            return max(
                (b for b in count_choices if b * sum(costs) <= 0.8 * seconds), default=0
            )

        final_n = size(final_arms, 2700)
        if not final_n:
            final_arms.remove("search")
            final_n = size(final_arms, 2700)
        if not final_n:
            final_n = max(1, int(2160 / sum(8 / rates[a] for a in final_arms)))
        dev_n = size(["ppo"], 240) or max(1, int(0.8 * 240 * rates["ppo"] / 8))
        info = dict(
            games_s=rates,
            final_boards=1 if self.smoke else final_n,
            dev_boards=1 if self.smoke else dev_n,
            arms=final_arms,
            seats=list(range(4)),
            reps=[0, 1],
            timing_only=True,
        )
        from rl_research.procedural.protocol import digest

        info["seed_hash"] = digest(
            [
                (self.split("final"), i, p, r, seed("4p", self.split("final"), i, p, r))
                for i in range(info["final_boards"])
                for p in range(4)
                for r in range(2)
            ]
        )
        atomic(path, info)
        self.log("coverage-locked", **info)
        return info

    def ranking(self):
        path = self.out / "ranking.json"
        if path.exists():
            return read(path)
        roots = []
        limit = 3 if self.smoke else 64
        # Reserve time for imitation even after a slow timing pilot.
        until = min(
            self.when(145) if self.smoke else self.when(35),
            time.time() + (30 if self.smoke else 480),
        )
        for start in range(0, limit, self.workers):
            jobs = [
                Job(self.split("ranking"), i, i % 4, 0, "audit", "heuristic")
                for i in range(start, min(limit, start + self.workers))
            ]
            try:
                rows = self.run_jobs(jobs, until)
            except StageTimeout:
                break
            for row in rows:
                if row["audit"]:
                    roots.append(
                        dict(index=row["index"], fp=row["fingerprint"], **row["audit"])
                    )
        gains = []
        for r in roots:
            y = r["winners"]
            if -1 not in y[r["search"]] + y[r["heuristic"]] and not r["fallback"]:
                search_wins = np.mean(np.array(y[r["search"]]) == r["root"])
                teacher_wins = np.mean(np.array(y[r["heuristic"]]) == r["root"])
                gains.append(float(search_wins - teacher_wins))
        diff = float(np.mean(gains)) if gains else None
        info = dict(
            roots=len(roots),
            scored=len(gains),
            mean_gain=diff,
            use_search_labels=len(gains) >= 16 and diff > 0,
            disagreements=sum(r["heuristic"] != r["search"] for r in roots),
        )
        save_rows(self.out / "ranking-roots.jsonl.gz", roots)
        atomic(path, info)
        self.log("search-ranking", **info)
        return info

    def panel(self, stage, arm, file, boards, deadline, mode="eval"):
        tag = self.out / "panels" / stage / arm
        meta = tag / "policy.json"
        identity = dict(sha256=sha(file) if file else arm, boards=boards)
        if meta.exists() and read(meta) != identity:
            raise ValueError("Conflicting evaluation checkpoint")
        atomic(meta, identity)
        for i in range(boards):
            path = tag / f"{i:04}.jsonl.gz"
            if path.exists():
                continue
            jobs = self.cases(
                "development" if mode == "dev" else "final",
                i,
                arm,
                file,
                mode != "dev",
                mode,
            )
            rows = self.run_jobs(jobs, deadline)
            save_rows(path, [slim(r) for r in rows])
        return tag

    def development(self, st, info, deadline):
        completed = st["decisions"]
        tag = f"dev-{completed:010}"
        snapshot = self.out / "checkpoints" / f"{tag}.pt"
        snapshot.parent.mkdir(exist_ok=True)
        if not snapshot.exists():
            checkpoint(snapshot, self.head.state_dict())
        self.log(
            "development-evaluating",
            decisions=completed,
            boards=info["dev_boards"],
            training_seconds=st["training_seconds"],
            checkpoint=str(snapshot),
        )
        directory = self.panel(
            tag, "ppo", snapshot, info["dev_boards"], deadline, "dev"
        )
        values = [
            (r["winner"] == r["seat"])
            for f in sorted(directory.glob("*.jsonl.gz"))
            for r in load_rows(f)
        ]
        record = dict(
            path=str(snapshot),
            sha256=sha(snapshot),
            win_rate=float(np.mean(values)),
            wins=sum(values),
            decisions=completed,
            training_seconds=st["training_seconds"],
            games=len(values),
        )
        atomic(directory / "score.json", record)
        if record not in st["dev"]:
            st["dev"].append(record)
        st["last_dev_seconds"] = st["training_seconds"]
        self.log("development", **record)
        return record

    def train(self, mode, info, ranking):
        dest = self.out / f"{mode}.json"
        if dest.exists():
            return read(dest)
        if mode == "ppo":
            self.head.load_state_dict(torch.load(self.out / "bc.pt", weights_only=True))
        optimizer = torch.optim.Adam(
            self.head.parameters(), lr=3e-4 if mode == "bc" else 1e-4
        )
        resume = self.out / f"{mode}-resume.pt"
        if resume.exists():
            saved = torch.load(resume, weights_only=True)
            self.head.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            st = saved["state"]
        else:
            st = dict(
                index=0,
                decisions=0,
                updates=0,
                optimizer_steps=0,
                baseline=[0.25] * 6,
                dev=[],
                training_seconds=0.0,
                last_dev_seconds=0.0,
                started=time.time(),
                roles=[0, 0, 0],
                terminal=0,
                truncated=0,
            )
        limit = self.when(55 if mode == "bc" else 175)
        if self.smoke:
            limit = self.when(195)
        stage_start = time.monotonic()
        self.log(
            mode + "-training", **{k: st[k] for k in ("updates", "index", "decisions")}
        )
        while time.time() < limit and (not self.smoke or st["updates"] < 1):
            tic = time.monotonic()
            path = self.out / f"{mode}-acting.pt"
            checkpoint(path, self.head.state_dict())
            snaps = [str(self.out / "bc.pt")] + [d["path"] for d in st["dev"]]
            games = []
            total = 0
            labels = (
                mode == "bc"
                and ranking["use_search_labels"]
                and time.time() - st["started"] < 900
            )
            try:
                while total < (128 if self.smoke else 4096):
                    batch = min(self.workers * 2, 32)
                    first = st["index"] + len(games)
                    jobs = [
                        Job(
                            self.split(mode),
                            i,
                            (i // 4) % 4,
                            0,
                            mode,
                            "",
                            str(path),
                            snaps[seed("snapshot", i) % len(snaps)],
                            labels,
                        )
                        for i in range(first, first + batch)
                    ]
                    chunk = self.run_jobs(jobs, limit)
                    games.extend(chunk)
                    total += sum(len(r["rows"]) for r in chunk)
            except StageTimeout:
                if not games:
                    break
            if not total:
                raise ValueError("Training batch has no terminal decisions")
            metrics = update(
                self.head,
                optimizer,
                games,
                mode,
                st["baseline"],
                seed(mode, st["updates"]),
            )
            if st["updates"] == 0:
                example = next(r for r in games if r["rows"])
                atomic(
                    self.out / f"{mode}-first-trajectory.json",
                    dict(
                        episode=example["episode"],
                        index=example["index"],
                        fp=example["fingerprint"],
                        winner=example["winner"],
                        decisions=[
                            dict(
                                menu_ids=r[7],
                                choice=r[2],
                                old_logp=r[3],
                                seat=r[4],
                                role=r[5],
                            )
                            for r in example["rows"]
                        ],
                    ),
                )
            st["updates"] += 1
            st["decisions"] += total
            st["index"] += len(games)
            st["optimizer_steps"] += metrics["optimizer_steps"]
            st["baseline"] = metrics["baseline"]
            st["roles"] = [
                a + b for a, b in zip(st["roles"], metrics["roles"], strict=True)
            ]
            st["terminal"] += sum(r["winner"] >= 0 for r in games)
            st["truncated"] += sum(r["winner"] < 0 for r in games)
            st["training_seconds"] += time.monotonic() - tic

            def persist():
                checkpoint(
                    resume,
                    dict(
                        model=self.head.state_dict(),
                        optimizer=optimizer.state_dict(),
                        state=st,
                    ),
                )

            persist()
            if st["updates"] == 1 or st["updates"] % 5 == 0:
                self.log(
                    mode + "-training",
                    games=st["index"],
                    decisions=st["decisions"],
                    updates=st["updates"],
                    optimizer_steps=st["optimizer_steps"],
                    decisions_s=st["decisions"] / st["training_seconds"],
                    roles=st["roles"],
                    loss=metrics["loss"],
                    max_logp_error=metrics["max_behavior_logp_error"],
                )
            if mode == "ppo":
                interval, request_id = evaluation_schedule(self.out)
                requested = request_id is not None and request_id != st.get(
                    "evaluated_request_id"
                )
                if not (
                    requested
                    or self.smoke
                    or st["training_seconds"] - st["last_dev_seconds"] >= interval
                ):
                    continue
                if time.time() < limit:
                    try:
                        self.development(st, info, limit)
                        st["evaluated_request_id"] = request_id
                        persist()
                    except StageTimeout:
                        break
        if not st["updates"]:
            raise RuntimeError(f"No completed {mode} update within budget")
        final_file = self.out / f"{mode}.pt"
        if mode == "ppo":
            # Also give the last checkpoint a matched development score.
            if not st["dev"] or st["dev"][-1]["decisions"] != st["decisions"]:
                try:
                    self.development(st, info, self.when(209 if self.smoke else 185))
                except StageTimeout:
                    if not st["dev"]:
                        raise
            best = max(st["dev"], key=lambda d: d["win_rate"])
            temporary = final_file.with_suffix(".tmp")
            shutil.copyfile(best["path"], temporary)
            os.replace(temporary, final_file)
        else:
            best = None
            checkpoint(final_file, self.head.state_dict())
        record = dict(
            file=str(final_file), sha256=sha(final_file), state=st, selected=best
        )
        atomic(dest, record)
        self.log(
            mode + "-finished",
            games=st["index"],
            decisions=st["decisions"],
            sha256=record["sha256"],
            selected=best,
            wall_seconds=time.monotonic() - stage_start,
        )
        return record

    def final(self, info):
        self.log("final-evaluation", boards=info["final_boards"], arms=info["arms"])
        limit = self.when(235 if self.smoke else 230)
        complete = 0
        for i in range(info["final_boards"]):
            try:
                # Complete a matched board across every arm before starting the next.
                for arm in info["arms"]:
                    path = self.out / f"{arm}.pt" if arm in ("bc", "ppo") else ""
                    dest = self.out / "panels" / "final" / arm / f"{i:04}.jsonl.gz"
                    if not dest.exists():
                        jobs = self.cases("final", i, arm, path, True)
                        save_rows(dest, [slim(r) for r in self.run_jobs(jobs, limit)])
                complete += 1
            except StageTimeout:
                break
            if complete % 16 == 0:
                self.log(
                    "final-evaluation",
                    completed_boards=complete,
                    planned_boards=info["final_boards"],
                )
        if complete == 0:
            raise RuntimeError("No complete matched final board")
        return complete


def run(out, workers=8, smoke=False):
    cap = max(1, int(os.cpu_count() * 0.70))
    if workers < 1 or workers > cap:
        raise ValueError(f"Choose 1 through {cap} workers to respect the CPU budget")
    c = Campaign(out.resolve(), workers, smoke)
    try:
        if (c.out / "completed.json").exists():
            return
        info = c.pilot()
        ranking = c.ranking()
        bc = c.train("bc", info, ranking)
        ppo = c.train("ppo", info, ranking)
        boards = c.final(info)
        from .trade_report import report

        results = report(c.out, boards, info["arms"])
        if sha(BOARD_CHECKPOINT) != BOARD_HASH:
            raise ValueError("Frozen board checkpoint changed")
        # Replay one final game for each arm from its saved seed and policy.
        for arm in info["arms"]:
            known = load_rows(c.out / "panels" / "final" / arm / "0000.jsonl.gz")[0]
            f = c.out / f"{arm}.pt" if arm in ("bc", "ppo") else ""
            replay = c.run_jobs(c.cases("final", 0, arm, f, True)[:1], c.deadline)[0]
            if (
                replay["winner"] != known["winner"]
                or json.loads(json.dumps(replay["trace"])) != known["trace"]
            ):
                raise ValueError("Final trade trace failed deterministic replay")
        done = dict(
            boards=boards,
            planned_boards=info["final_boards"],
            games=results["games"],
            parent=BOARD_HASH,
            bc=bc["sha256"],
            ppo=ppo["sha256"],
            arms=info["arms"],
            split_counts=dict(
                c.db.execute("select split,count(*) from boards group by split")
            ),
            layout_overlap=0,
            final_replays=len(info["arms"]),
        )
        atomic(c.out / "completed.json", done)
        c.log("complete", **done)
    except BaseException as e:
        c.log("interrupted", error=repr(e))
        raise
    finally:
        c.pool.shutdown(cancel_futures=True)
        c.prior.close()
        c.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.output, args.workers, args.smoke)
