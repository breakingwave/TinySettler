# Fixed-board BC / DAgger campaign

The executable scope is `vps-bc-dagger-run-prompt.md`. Imports start no jobs.
The audited simulator, encoder, model, teacher and original production sampler
remain unchanged. New collection uses greedy legal-masked learner actions,
labels every genuine learner choice even at beta zero, and keeps both terminal
value perspectives. Rejected attempts remain diagnostic; their seeds are never
replaced to improve outcomes.

`campaign.py` drives five BC screens followed by fixed 1,000-attempt DAgger rounds
at beta .25 and zero, paired 5,000-update A/B continuations and post-refit panels.
`control.py` allocates only recorded task sessions, accounts for cumulative T4
time/units, supervises detached GPU jobs and mirrors committed recovery sets.
`resources.py` records disk/RAM every minute and removes only unlocked caches
belonging to completed, server-confirmed campaign observers when disk is low.
Original games, base packs and unrelated results are never cleanup targets.

`data.py` packs immutable deltas and creates lazy composite indexes. Original
observations are not duplicated or materialized as a resident corpus; sampler
metadata/weights still require O(rows) memory. `continuation.py` preserves model
and Adam while explicitly initializing deterministic new sampler streams.
Within-round resume remains strict. `refit.py` keeps latest optimizer state
separate from selected candidates and includes inherited candidates symmetrically.

An explicit user stop can replace the collection target with a frozen current-data
prefix. `partial_collection.py` verifies authorization, the original schedule,
every retained receipt/shard/query and every accepted label before publishing
stopped metadata. A stop request blocks further rollouts even before that prefix
is finalized. `prepare-dagger --current-data-stop PATH` packs the retained data;
it never launches collection. Original scheduled, observed, accepted, rejected
and unattempted counts remain separate. In this campaign the user stopped round
two at **514 accepted games**, leaving **486 unattempted**; branch B therefore
uses 10,514 training games and the original 1,000 development games.

Each scheduled checkpoint waits for W&B COMMITTED. Its immutable compact set
contains latest and selected full state, CPU export, config/subset, selection,
progress, metrics and stable run identity. VPS restoration verifies SHA256 and
reconstructs compatible filenames; it does not fetch every historical model.
Raw observations/game shards are not sent to W&B. The CPU observer runs separately
from gameplay and confirms receipt-event indices in server history after upload.

Use the campaign's generated `commands.sh`, frozen source and stage bundles.
The delivered campaign report is `results/bc-dagger-campaign-20261117T052359Z`.

```sh
PY=/tmp/tinysettler-rl-venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY -m unittest discover -s rl_research/bc_campaign -p 'tests_*.py' -t . -v
$PY -m unittest rl_research.bc_production_training.test_training rl_research.bc_production_training.test_tracking -v
$PY -m unittest discover -s rl_research/bc_dagger_stage1/tests -t . -v
```

Offline SDK tests require a local IPC socket. Synthetic fixture counters that
cross 1,000-update boundaries do not claim 5,000 physical fitting updates.
New aggregate CUDA recovery/export checks run inside each admitted refit session;
those diagnostic steps are separate from the scientific branch updates.
`server_recovery_probe.py` downloads the actual completed artifacts after runtime
shutdown and checks strict CPU restoration, selected-export parity and repeated
CPU next-step determinism. It uses fresh diagnostic directories and leaves
scientific branch checkpoints untouched; it makes no cross-device bitwise claim.

`cache_import.py` can reuse a complete fixed panel only when the final selected
export is byte-identical to the prior export and all panel/reference/source
identities match. It copies immutable receipts to a fresh stage and invokes the
ordinary all-cached resume path with zero workers or teacher queries. Its proof
and initial resume snapshot let offline analysis charge the original game cost
once. Reused outcomes add zero independent games; comparisons still use 256
outcomes. It refuses existing destinations and changed final-policy identities.

For this existing campaign, use its frozen source and generated commands:

```sh
REPORT=/workspace/TinySettler/rl_research/results/bc-dagger-campaign-20261117T052359Z
bash "$REPORT/commands.sh" status
# Recover unfinished fitting/evaluation; the explicit collection stop is retained.
bash "$REPORT/commands.sh" resume
# Optional diagnostic recovery check, with a new temporary output directory:
bash "$REPORT/server-recovery-commands.sh" 2 /tmp/tinysettler-fresh-server-check
```

Second-seed replication and 1,000-game independent confirmation are prepared
separately and left unstarted. The original second-seed recipe schedules 1,000
games in each round; it needs a matching fixed-prefix cap before it can be called
a data-volume-matched replication of the user-stopped 514-game second round.
This package launches no PPO, search/self-play,
new expert-only collection, simulator rewrite or final 10,000-game benchmark.
