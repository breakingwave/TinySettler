"""Detached, restartable Mac BC collection using the frozen benchmark teacher."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import selectors
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid

STAGE = 'mac-bc-10000-v1'
MASTER_SEED = 20261116
TEACHER = 'bd4cfd1870099647836d521a0f43eea634faf79b7d6a4ec7890f2a70ee51156c'
BOARD_COUNT = 1000
GAME_COUNT = BOARD_COUNT * 10
WORKERS = 6
GAME_CONFIG = dict(mode='bc', teacher_deadline=30, max_actions=20000,
                   max_turns=1000, max_seconds=180)
ENVIRONMENT = dict(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   VECLIB_MAXIMUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                   BLIS_NUM_THREADS='1', PYTHONHASHSEED='0', PYTHONUNBUFFERED='1',
                   PYTHONDONTWRITEBYTECODE='1')
BENCHMARK = 'mac-collection-benchmark-20261116T214406Z'
FROZEN = ('boards.json', 'reference-teacher.json', 'source-hashes.json',
          'requirements-lock.txt', 'offline-install.json', 'cross-platform-check.json',
          'summary.json', 'tests.txt')


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def read_json(path):
    return json.loads(path.read_text())


def read_lines(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def json_line(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w') as stream:
        stream.write(json_line(value) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def log(event, **details):
    print(json_line(dict(event=event, utc=now(), **details)), flush=True)


def frozen_modules(run, *, check_files=False):
    if check_files:
        for rel, expected in read_json(run / 'source-hashes.json').items():
            if sha(run / 'source' / rel) != expected:
                raise ValueError(f'Frozen source hash mismatch: {rel}')
    sys.path.insert(0, str(run / 'source'))
    from rl_research.bc_dagger_stage1 import collection, core, teacher
    if teacher.TEACHER_HASH != TEACHER or read_json(run / 'reference-teacher.json')['sha256'] != TEACHER:
        raise ValueError('Pinned teacher hash mismatch')
    return collection, core


def make_jobs(boards, stable_seed):
    if sorted(boards) != list(range(BOARD_COUNT)):
        raise ValueError('Expected the fixed board IDs 0 through 999')
    for index in range(5):
        for board_id, board in sorted(boards.items()):
            for seat in range(2):
                seed = stable_seed(MASTER_SEED, STAGE, board_id, index, seat, 'gameplay')
                episode_id = hashlib.sha256(
                    json.dumps([STAGE, board_id, index, seat, seed]).encode()
                ).hexdigest()[:24]
                development = (index, seat) == (board_id % 5, board_id % 2)
                yield dict(board_id=board_id, board_hash=board['sha256'], episode_index=index,
                           episode_id=episode_id, episode_seed=seed, seat=seat,
                           split='development' if development else 'train')


def get_boards(run):
    entries = read_json(run / 'boards.json')['boards']
    boards = {board['id']: board for board in entries}
    if len(entries) != BOARD_COUNT or len({board['sha256'] for board in entries}) != BOARD_COUNT:
        raise ValueError('Expected 1,000 unique fixed boards')
    return boards


def installed_dependencies():
    return dict(sorted((item.metadata['Name'], item.version)
                       for item in importlib.metadata.distributions()))


def initialize():
    repo = Path(__file__).resolve().parents[1]
    if sys.platform != 'darwin' or platform.machine() != 'arm64':
        raise RuntimeError('This benchmark and run require an Apple Silicon Mac')
    benchmark = repo / 'rl_research/results' / BENCHMARK
    run = benchmark.with_name('mac-bc-10000-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    run.mkdir()
    (run / 'logs').mkdir()
    (run / 'games').mkdir()
    for filename in FROZEN:
        name = 'benchmark-summary.json' if filename == 'summary.json' else filename
        shutil.copyfile(benchmark / filename, run / name)
        if sha(benchmark / filename) != sha(run / name):
            raise ValueError(f'Benchmark input changed during copy: {filename}')
    shutil.copytree(benchmark / 'source', run / 'source',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copyfile(__file__, run / 'controller.py')
    _, core = frozen_modules(run, check_files=True)
    with (run / 'jobs.jsonl').open('x') as stream:
        for job in make_jobs(get_boards(run), core.stable_seed):
            stream.write(json_line(job) + '\n')
    inputs = [p for p in run.iterdir() if p.is_file()]
    write_json(run / 'config.json', dict(
        benchmark=str(benchmark), created_utc=now(), stage=STAGE, master_seed=MASTER_SEED,
        teacher_hash=TEACHER, contract=core.CONTRACT, workers=WORKERS, games=GAME_COUNT,
        game_config=GAME_CONFIG, python=sys.executable, python_version=sys.version,
        platform=platform.platform(), dependencies=installed_dependencies(), environment=ENVIRONMENT,
        input_hashes={p.name: sha(p) for p in inputs},
        evaluation_seed_rule='Use a distinct stage namespace and exclude all gameplay seeds in jobs.jsonl.',
        development_rule='Episode index = board ID modulo 5; seat = board ID modulo 2.',
    ))
    for path in inputs + [run / 'config.json'] + list((run / 'source').rglob('*')):
        if path.is_file() and path.suffix != '.pyc':
            path.chmod(0o444)
    print(run, flush=True)


def job_dir(run, job):
    return run / 'games' / job['episode_id']


def verify(run, job, receipt, collection, contract):
    relative = Path(receipt['shard'])
    expected = Path('games') / job['episode_id'] / 'attempts' / receipt['attempt']
    if relative != expected / 'episodes' / (job['episode_id'] + '.json.gz'):
        raise ValueError('Unexpected episode shard path')
    path = run / relative
    if sha(path) != receipt['sha256']:
        raise ValueError(f'Shard hash mismatch: {relative}')
    episode = collection.read_episode(path)
    expected_config = dict(GAME_CONFIG, beta=1.0, policy_hash=None)
    if episode['config'] != expected_config or receipt['contract'] != contract:
        raise ValueError('Episode configuration/contract mismatch')
    if receipt['teacher_hash'] != TEACHER or receipt['job'] != job:
        raise ValueError('Receipt teacher/job mismatch')
    summary = episode['summary']
    identity = {k: job[k] for k in ('episode_id', 'board_id', 'episode_seed', 'seat', 'split')}
    if summary != receipt['summary'] or any(summary[k] != v for k, v in identity.items()):
        raise ValueError('Episode summary/job mismatch')
    rows = episode['rows']
    if (summary['stage'] != STAGE or summary['mode'] != 'bc' or summary['beta'] != 1
            or not summary['terminal'] or summary['reason'] != 'winner' or summary['truncated']
            or summary['error'] is not None or not summary['pure_teacher']
            or summary['counts'].get('fallbacks', 0) or summary['counts'].get('fallback_queries', 0)
            or not rows or len(rows) != summary['actions']
            or summary['terminal_value_views'] != 2 * len(rows)):
        raise ValueError('Episode lacks a clean terminal outcome')
    labels = 0
    for i, row in enumerate(rows):
        if (row['event_id'] != f"{job['episode_id']}:{i}" or not row['terminal']
                or row['episode_id'] != job['episode_id'] or row['board_id'] != job['board_id']
                or row['board_hash'] != job['board_hash'] or row['seat'] != job['seat']
                or row['split'] != job['split'] or row['schema'] != collection.DATASET_SCHEMA):
            raise ValueError('Episode row identity/contract mismatch')
        views = row['value_views']
        if (len(views) != 2 or sum(v['is_actor'] for v in views) != 1
                or sum(v['color'] == summary['winner'] for v in views) != 1
                or {v['color'] for v in views} != {'RED', 'BLUE'}
                or any(v['is_actor'] != (v['color'] == row['actor'])
                       or v['z'] != int(v['color'] == summary['winner']) for v in views)):
            raise ValueError('Invalid player-relative value targets')
        if len(row['legal_ids']) == 1:
            if row['target'] is not None or row['behavior_source'] != 'forced':
                raise ValueError('Invalid forced action')
            continue
        best = set(row['best'])
        target = row['target']
        if (row['behavior_source'] != 'teacher' or not row['teacher_complete']
                or row['teacher_hash'] != TEACHER or row['teacher_depth'] != 2
                or not best or not best.issubset(row['legal_ids']) or row['executed'] not in best
                or row['executed'] != row['teacher_selected'] or target is None or len(target) != 332
                or any(value != (1 / len(best) if lid in best else 0)
                       for lid, value in enumerate(target))):
            raise ValueError('Invalid depth-two teacher policy targets')
        labels += 1
    if labels != summary['labels'] or labels != summary['counts'].get('teacher_complete', 0):
        raise ValueError('Label count mismatch')


def worker(run):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    collection, core = frozen_modules(run)
    boards = get_boards(run)
    log('ready', pid=os.getpid(), teacher_hash=TEACHER, contract=core.CONTRACT,
        torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads())
    for line in sys.stdin:
        payload = json.loads(line)
        job, attempt = payload['job'], payload['attempt']
        directory = job_dir(run, job)
        out = directory / 'attempts' / attempt
        out.mkdir(parents=True, exist_ok=False)
        summary = None
        try:
            if (directory / 'accepted.json').exists():
                raise RuntimeError('Coordinator assigned a previously accepted episode')
            summary = collection.run_episode(
                boards[job['board_id']], out, master_seed=MASTER_SEED, stage=STAGE,
                episode_index=job['episode_index'], seat=job['seat'], split=job['split'],
                **GAME_CONFIG,
            )
            shard = Path(summary['shard'])
            receipt = dict(job=job, sha256=summary['sha256'], attempt=attempt,
                           shard=str(shard.relative_to(run)), contract=core.CONTRACT,
                           teacher_hash=TEACHER, pid=os.getpid(), accepted_utc=now(),
                           summary={k: v for k, v in summary.items()
                                    if k not in ('shard', 'sha256', 'reused')})
            verify(run, job, receipt, collection, core.CONTRACT)
        except Exception as exc:
            traceback.print_exc()
            failure = dict(error=str(exc), utc=now(), pid=os.getpid(), job=job,
                           attempt=attempt, summary=summary)
            write_json(out / 'rejected.json', failure)
            log('rejected', **failure)
        else:
            with shard.open('rb') as stream:
                os.fsync(stream.fileno())
            # Publish only after verification, and fail if this job already has a receipt.
            temporary = out / 'validated.json'
            write_json(temporary, receipt)
            os.link(temporary, directory / 'accepted.json')
            log('accepted', episode_id=job['episode_id'], attempt=attempt, pid=os.getpid())


def inspect_run(run, jobs, collection, contract):
    accepted = {}
    rejected = []
    interrupted = 0
    for job in jobs:
        directory = job_dir(run, job)
        receipt_path = directory / 'accepted.json'
        if receipt_path.exists():
            receipt = read_json(receipt_path)
            verify(run, job, receipt, collection, contract)
            accepted[job['episode_id']] = receipt
        for attempt in (directory / 'attempts').glob('*'):
            rejected_path = attempt / 'rejected.json'
            if rejected_path.exists():
                rejected.append(read_json(rejected_path))
            elif job['episode_id'] not in accepted or attempt.name != receipt['attempt']:
                interrupted += 1
        if len(accepted) and len(accepted) % 500 == 0 and receipt_path.exists():
            log('resume_validation', verified=len(accepted))
    return accepted, rejected, interrupted


def counts_for(receipts):
    return Counter((r['job']['board_id'], r['job']['seat']) for r in receipts)


def finalize(run, jobs, accepted, metrics, config, schema):
    coverage = counts_for(accepted.values())
    splits = Counter((r['job']['board_id'], r['job']['split']) for r in accepted.values())
    if (len(accepted) != GAME_COUNT or len({r['summary']['episode_id'] for r in accepted.values()}) != GAME_COUNT
            or any(coverage[board, seat] != 5 for board in range(BOARD_COUNT) for seat in range(2))
            or any(splits[board, 'train'] != 9 or splits[board, 'development'] != 1
                   for board in range(BOARD_COUNT))):
        raise ValueError('Final board, seat, episode or split coverage mismatch')
    descriptor = run / 'collection-manifest.jsonl'
    temporary = descriptor.with_suffix('.tmp')
    with temporary.open('w') as stream:
        for job in jobs:
            stream.write(json_line(accepted[job['episode_id']]) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(descriptor)
    write_json(run / 'summary.json', dict(
        metrics, status='complete', completed_utc=now(), schema=schema,
        collection_manifest=descriptor.name, collection_manifest_sha256=sha(descriptor),
        job_manifest_sha256=config['input_hashes']['jobs.jsonl'],
        teacher_hash=TEACHER, contract=config['contract'],
        games_per_board=10, games_per_seat_per_board=5,
    ))


def collect(run, lock, caffeinate, smoke=False):
    config = read_json(run / 'config.json')
    for rel, expected in config['input_hashes'].items():
        if sha(run / rel) != expected:
            raise ValueError(f'Run input hash mismatch: {rel}')
    if (sys.executable != config['python'] or sys.version != config['python_version']
            or installed_dependencies() != config['dependencies']):
        raise ValueError('Run dependencies no longer match the frozen environment')
    collection, core = frozen_modules(run, check_files=True)
    if core.CONTRACT != config['contract'] or config['game_config'] != GAME_CONFIG:
        raise ValueError('Run configuration/contract changed')
    jobs = list(read_lines(run / 'jobs.jsonl'))
    expected = list(make_jobs(get_boards(run), core.stable_seed))
    if (jobs != expected or len(jobs) != GAME_COUNT
            or len({j['episode_id'] for j in jobs}) != GAME_COUNT
            or len({j['episode_seed'] for j in jobs}) != GAME_COUNT):
        raise ValueError('Job manifest differs from the unique fixed schedule')

    session = uuid.uuid4().hex[:12]
    phase = 'smoke' if smoke else 'production'
    processes, busy, ready = [], {}, set()
    workers = Counter()
    failures = Counter()
    log('coordinator', pid=os.getpid(), caffeinate_pid=caffeinate.pid, phase=phase, session=session)
    write_json(run / 'pids.json', dict(coordinator=os.getpid(), caffeinate=caffeinate.pid,
                                      workers=[], phase=phase, session=session, started_utc=now()))
    accepted, rejected, interrupted = inspect_run(run, jobs, collection, core.CONTRACT)
    resumed = len(accepted)
    log('resume_verified', accepted=resumed, rejected=len(rejected), interrupted=interrupted)
    labels = sum(r['summary']['labels'] for r in accepted.values())
    views = sum(r['summary']['terminal_value_views'] for r in accepted.values())
    coverage = counts_for(accepted.values())
    splits = Counter(r['job']['split'] for r in accepted.values())
    seat_totals = Counter(r['job']['seat'] for r in accepted.values())
    target = jobs[:WORKERS] if smoke else jobs
    pending = iter(j for j in target if j['episode_id'] not in accepted)
    benchmark_rate = read_json(run / 'benchmark-summary.json')['measurements'][2]['games_per_second']
    started = time.monotonic()

    def progress(status):
        elapsed = time.monotonic() - started
        rate = (len(accepted) - resumed) / elapsed
        estimate_rate = rate if elapsed >= 60 and len(accepted) - resumed >= 24 else benchmark_rate
        return dict(
            status=status, phase=phase, updated_utc=now(), scheduled_games=GAME_COUNT,
            completed_games=len(accepted), resumed_games=resumed, boards_seen=len({b for b, _ in coverage}),
            boards_complete=sum(coverage[b, 0] == coverage[b, 1] == 5 for b in range(BOARD_COUNT)),
            boards_seen_by_seat={seat: sum(s == seat for _, s in coverage) for seat in range(2)},
            games_by_seat=dict(seat_totals), games_by_split=dict(splits), policy_labels=labels,
            terminal_value_views=views, accepted_fallbacks=0, rejected_attempts=len(rejected),
            failed_errors=sum(bool((f['summary'] or {}).get('error') or f['summary'] is None) for f in rejected),
            failed_fallbacks=sum((f['summary'] or {}).get('counts', {}).get('fallbacks', 0) for f in rejected),
            failed_truncations=sum(bool((f['summary'] or {}).get('truncated')) for f in rejected),
            prior_interrupted_attempts=interrupted, games_per_hour=round(rate * 3600),
            eta_seconds=round((GAME_COUNT - len(accepted)) / estimate_rate),
            eta_basis='live' if estimate_rate == rate else 'six-worker benchmark',
            coordinator_pid=os.getpid(), worker_games={p.pid: workers[p.pid] for p in processes},
        )

    def publish(status):
        metrics = progress(status)
        write_json(run / 'progress.json', metrics)
        return metrics

    def dispatch(process, job=None):
        job = job or next(pending, None)
        if job is not None:
            attempt = uuid.uuid4().hex
            busy[process.pid] = (job, attempt, time.monotonic())
            process.stdin.write(json_line(dict(job=job, attempt=attempt)) + '\n')
            process.stdin.flush()
            log('assigned', pid=process.pid, episode_id=job['episode_id'], attempt=attempt)

    with selectors.DefaultSelector() as selector:
        try:
            publish('starting')
            remaining = sum(j['episode_id'] not in accepted for j in target)
            if remaining:
                environment = dict(os.environ, **ENVIRONMENT, PYTHONPATH=str(run / 'source'))
                for i in range(WORKERS):
                    with (run / 'logs' / f'{session}-worker-{i}.stderr.log').open('a') as errors:
                        # The inherited lock stays held while orphaned workers finish their
                        # current attempt and observe EOF after a coordinator crash.
                        process = subprocess.Popen(
                            [sys.executable, str(run / 'controller.py'), '_worker', str(run)],
                            cwd=run / 'source', env=environment, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=errors, text=True, bufsize=1,
                            pass_fds=(lock.fileno(),),
                        )
                    processes.append(process)
                    selector.register(process.stdout, selectors.EVENT_READ, process)
                write_json(run / 'pids.json', dict(
                    coordinator=os.getpid(), caffeinate=caffeinate.pid, workers=[p.pid for p in processes],
                    phase=phase, session=session, started_utc=now(),
                ))

            while remaining:
                if caffeinate.poll() is not None:
                    raise RuntimeError('caffeinate exited during collection')
                if len(ready) < WORKERS and time.monotonic() - started > 120:
                    raise TimeoutError('Workers did not all become ready')
                for pid, (job, _, dispatched_at) in busy.items():
                    if time.monotonic() - dispatched_at > GAME_CONFIG['max_seconds'] + 60:
                        raise TimeoutError(f"Worker {pid} stalled on {job['episode_id']}")
                for key, _ in selector.select(timeout=1):
                    process = key.data
                    line = process.stdout.readline()
                    if not line:
                        raise RuntimeError(f'Worker {process.pid} exited; see logs/{session}-worker-*.stderr.log')
                    message = json.loads(line)
                    if message['pid'] != process.pid:
                        raise ValueError('Wrong worker PID in protocol')
                    if message['event'] == 'ready':
                        if (process.pid in ready or message['teacher_hash'] != TEACHER
                                or message['contract'] != core.CONTRACT or message['torch_threads'] != 1
                                or message['torch_interop_threads'] != 1):
                            raise ValueError('Worker environment mismatch')
                        ready.add(process.pid)
                        log('worker_ready', pid=process.pid)
                        if len(ready) == WORKERS:
                            for p in processes:
                                dispatch(p)
                        continue

                    job, attempt, _ = busy.pop(process.pid)
                    eid = job['episode_id']
                    if message['attempt'] != attempt or eid in accepted:
                        raise ValueError('Duplicate or mismatched worker response')
                    if message['event'] == 'rejected':
                        failure = read_json(job_dir(run, job) / 'attempts' / attempt / 'rejected.json')
                        rejected.append(failure)
                        failures[eid] += 1
                        log('rejected_attempt', episode_id=eid, attempt=attempt,
                            error=failure['error'], summary=failure['summary'])
                        if failures[eid] >= 2:
                            raise RuntimeError(f'Episode {eid} rejected twice; inspect the preserved attempts')
                        dispatch(process, job)
                        publish('running')
                        continue
                    if message['event'] != 'accepted' or message['episode_id'] != eid:
                        raise ValueError('Unknown or mismatched worker response')
                    receipt = read_json(job_dir(run, job) / 'accepted.json')
                    if receipt['attempt'] != attempt or receipt['job'] != job or receipt['pid'] != process.pid:
                        raise ValueError('Published receipt differs from dispatch')
                    accepted[eid] = receipt
                    labels += receipt['summary']['labels']
                    views += receipt['summary']['terminal_value_views']
                    coverage[job['board_id'], job['seat']] += 1
                    splits[job['split']] += 1
                    seat_totals[job['seat']] += 1
                    workers[process.pid] += 1
                    remaining -= 1
                    metrics = publish('running')
                    log('accepted_game', pid=process.pid, episode_id=eid, completed=metrics['completed_games'],
                        labels=labels, eta_seconds=metrics['eta_seconds'])
                    dispatch(process)

            if smoke:
                write_json(run / 'smoke.json', publish('smoke_complete'))
            else:
                finalize(run, jobs, accepted, progress('finalizing'), config, collection.DATASET_SCHEMA)
                publish('complete')
        except BaseException:
            publish('stopped')
            raise
        finally:
            for process in processes:
                process.stdin.close()
            for process in processes:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                process.stdout.close()


def run_locked(run, smoke):
    with (run / 'coordinator.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Run already locked by its coordinator or draining workers.', file=sys.stderr)
            return 75
        def request_stop(signum, _frame):
            raise KeyboardInterrupt(f'Stopped by signal {signum}')

        signal.signal(signal.SIGTERM, request_stop)
        caffeinate = subprocess.Popen(['/usr/bin/caffeinate', '-i', '-w', str(os.getpid())],
                                     stdin=subprocess.DEVNULL)
        # Close descriptors on exit. An explicit LOCK_UN would release worker copies as well.
        try:
            collect(run, lock, caffeinate, smoke)
        finally:
            if caffeinate.poll() is None:
                caffeinate.terminate()
                caffeinate.wait()
    return 0


def launch(run, smoke):
    config = read_json(run / 'config.json')
    command = [config['python'], '-B', str(run / 'controller.py'), '_run', str(run)]
    if smoke:
        command.append('--smoke')
    with (run / 'logs' / 'coordinator.log').open('a') as output:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True,
                                   cwd=run / 'source',
                                   env=dict(os.environ, **ENVIRONMENT, PYTHONPATH=str(run / 'source')))
    print(json_line(dict(coordinator_pid=process.pid, phase='smoke' if smoke else 'production',
                         log=str(run / 'logs/coordinator.log'))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('init')
    for name in ('launch', 'status', '_run', '_worker'):
        command = commands.add_parser(name)
        command.add_argument('run', type=Path)
        if name in ('launch', '_run'):
            command.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.command == 'init':
        initialize()
        return 0
    run = args.run.resolve()
    if args.command == 'launch':
        launch(run, args.smoke)
    elif args.command == 'status':
        for filename in ('pids.json', 'progress.json'):
            print(json.dumps(read_json(run / filename), indent=2, sort_keys=True))
    elif args.command == '_run':
        return run_locked(run, args.smoke)
    else:
        worker(run)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
