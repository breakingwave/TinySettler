# Production BC preparation

This package verifies the completed Mac dataset and prepares five fresh BC fits.
Importing it starts no jobs. It does not invoke a historical experiment controller.
`verify-pack` imports only portable verification definitions from the dataset's
frozen controller; it never calls its Mac process-management functions.

The delivered report is `rl_research/results/bc-training-prep-20261117T024159Z`.
Its `dataset-verification.json`, `READY.json`, timing receipts and `findings.md`
contain measured status. Full ablation and screening are separate explicit commands.

## Storage and sampling

`obs.zlib` is a disk-backed array of independent, losslessly compressed little-endian
FP32 rows, indexed by `offsets.u64`. One row is exactly 884 FP32 values. The loader
uses `pread` and a bounded decoded-row LRU (32 MiB of array payload by default),
then materializes only requested batches. This avoids both the 15.1 GB raw
observation array and decompressing an entire episode for each random draw.
It uses no loader worker processes or pinned-memory queue by default.

`value.bin` stores packed typed episode/event/phase/color/actor/outcome/public-VP
metadata. `policy.bin` points into the actor's exactly identical value observation,
with a 42-byte bit mask, sparse-best slice, phase, canonical target action family
and executed teacher action. `best.u16` contains exact tied-best semantic IDs;
uniform dense targets and legal masks exist only in batches. Source float64 root
scores remain in immutable raw shards. Every file has a SHA256 and byte count.

The packed episode manifest maps each source shard/hash/episode to contiguous policy
and value ranges. Each event has exactly two consecutive value views in its original
color order; metadata identifies their color and actor. Forced states retain both
value views. All behavior is verified pure expert BC. Splits remain episode-level:
nine training and one development game per board. Neither conversion nor fitting
uses a random step split. Value phases use each view's own actual VP and setup
flag; policy phases and action families retain the original actor convention.

The versioned PCG64/CDF sampler precomputes weights once. Policy draws are 75%
board → episode → row natural sampling and 25% phase/canonical-best-action-family
balancing, capped at four times the natural row weight before normalization.
Value draws are episode → view natural sampling. Policy and value RNG streams
are independent. Setup is O(rows), batch draws O(batch log rows); no dataset-wide
weights are rebuilt for individual draws. Effective source/phase/action/episode
counts and both RNG states are checkpointed.

## Reproduce bounded preparation

Run from the checkout. Bulk data belong outside automatic repository sync.
Use new output directories for conversion and smoke artifacts.

```sh
cd /workspace/TinySettler
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/tmp/tinysettler-rl-venv/bin/python
R=rl_research/results/bc-training-prep-20261117T024159Z
DATA=/workspace/TinySettler/rl_research/results/mac-bc-10000-20261116T220157Z
PACK=/root/tinysettler-artifacts/bc-training-prep-20261117T024159Z/packed

$PY -m unittest rl_research.bc_production_training.test_training -v
$PY -m unittest discover -s rl_research/bc_dagger_stage1/tests -t . -v
# Full hash/semantic verification and lossless conversion, into a new directory:
$PY -m rl_research.bc_production_training verify-pack --dataset "$DATA" --out NEW_DURABLE_PACK --report NEW_REPORT
# Delivered smoke configuration is frozen separately from the admitted full fits:
$PY -m rl_research.bc_production_training smoke --config "$R/smoke-configs/bc-9k.json" --out NEW_CPU_SMOKE --updates 12
$PY -m rl_research.bc_production_training.benchmark --config "$R/smoke-configs/bc-9k.json" --out NEW_LOADER_REPORT.json --batches 30
$PY -m rl_research.bc_production_training.history_diagnostic --dataset "$DATA" --out NEW_HISTORY_REPORT.json --games 12
```

## Full ablation commands — preparation does not execute these

Delivered `configs/ablation.json` freezes the admitted common budget (ceiling
20,000). Five fits use 1,000/3,000/9,000 nested train games, seed 17, plus a 9,000
seed-29 repeat and seed-17 policy-only control. Each has exactly the same 1,000
development games. Subsets are stable-hash selected within board, independently
of outcomes. Seed-17 full-data joint/control initialization and policy draws match.

All fits are FP32, batch 1,024, Adam 0.0003, clip one. Joint value coefficient is
one; the diagnostic policy-only coefficient is zero. Its untrained value head is
explicitly flagged in exports. Every 1,000 updates saves development metrics,
checkpoint, latest state, effective sampling counts, and timings. Best exports
are selected strictly by minimum development excess CE. Training-gap metrics
use a frozen outcome-independent 100-episode panel from each training subset.

```sh
# START all five fresh fits on this VPS; intentionally unexecuted:
$PY -m rl_research.bc_production_training.ablation --configs "$R/configs" --out /root/tinysettler-artifacts/bc-training-prep-20261117T024159Z/fits --packed "$PACK" --device cpu
# RESUME the same schedule; completed fits perform no further updates:
$PY -m rl_research.bc_production_training.ablation --configs "$R/configs" --out /root/tinysettler-artifacts/bc-training-prep-20261117T024159Z/fits --packed "$PACK" --device cpu --resume
# A single arm, or its exact resume:
$PY -m rl_research.bc_production_training fit --config "$R/configs/bc-9k.json" --out /root/tinysettler-artifacts/bc-training-prep-20261117T024159Z/fits/bc-9k --device cpu
$PY -m rl_research.bc_production_training fit --config "$R/configs/bc-9k.json" --out /root/tinysettler-artifacts/bc-training-prep-20261117T024159Z/fits/bc-9k --device cpu --resume /root/tinysettler-artifacts/bc-training-prep-20261117T024159Z/fits/bc-9k/latest.pt
```

Checkpoints include model, Adam, sampler, global RNGs, update count, code hash,
immutable packed manifest identity, complete config/subset and fitted training-only
VP baseline. Resume rejects a change to these contracts. `--packed PATH` transports
the same content to another filesystem without changing the frozen config.
Exact recovery is required only on the same runtime. CPU/GPU export tolerance is
2e-5 for probabilities and sigmoid values; greedy actions must agree, including
the declared lowest-semantic-ID tie rule. Cross-device bitwise equality is not required.

## Held-out and live evaluation

Development metrics include excess CE, exact teacher-best-set agreement, support
and errors by phase and canonical target action family, and a family confusion
matrix. Value metrics report BCE, Brier and ten-bin calibration/ECE by own phase,
episode/board macro BCE, constant-0.5 and training-fitted public-VP logistic baselines.
These are outcomes under teacher continuation; they do not establish calibration
against a learner's future opponent or planning strength.

The frozen screening panel uses 128 fixed layouts × both seats and a fresh
`bc-development-play-128-v1` seed namespace, checked against all fitting gameplay
seeds and separate from final testing. Primary execution is greedy masked actor-only
play. The audited teacher is queried only on opponent genuine choices. There is no
silent teacher fallback. Errors/caps are explicit. Evaluation is resumable by game,
with checkpoint/panel/reference identity checks. It does not launch final testing.

```sh
# One selected checkpoint versus depth two (256 games):
$PY -m rl_research.bc_production_training evaluate --checkpoint /root/tinysettler-artifacts/bc-training-prep-20261117T024159Z/fits/bc-9k/best-export.pt --panel "$R/configs/play-panel.json" --dataset "$DATA" --out NEW_SCREEN/bc-9k/depth-2 --depth 2
# Full prepared screen: all five versus D2, best two versus D1:
$PY -m rl_research.bc_production_training.screen --configs "$R/configs" --fits /root/tinysettler-artifacts/bc-training-prep-20261117T024159Z/fits --dataset "$DATA" --out NEW_SCREEN
```

The depth-one shortlist rule is frozen: depth-two screening wins, then development
excess CE, then fit name. Report paired board-bootstrap differences; this panel
screens candidates and cannot resolve small differences near parity. The previous
teacher comparison was 98–102 versus depth one and remains inconclusive.

## Colab transport

`transport/bundle.json` is a content-hashed logical code/config/data bundle. The
small code archive includes exact engine source and the CPU receipt; bulk arrays
are referenced by checksums and uploaded in 16 MiB pieces. No second full local
copy of the packed data is needed. CLI syntax comes from installed version 0.7.5
help. The Mac lock is provenance; CUDA keeps the runtime's Torch and installs only
required simulator/loader dependencies, then overlays the exact engine archive.

```sh
# Optional bounded smoke, one T4, automatic retrieval and task-owned shutdown:
bash "$R/commands.sh" gpu-smoke
```

The wrapper inspects owned sessions/usage, refuses a pre-existing session name,
allocates at most one T4, enforces the earlier of 45 minutes/two units with shutdown
reserve, and stops its session in `finally`. The report records actual outcome;
prepared transport commands alone do not establish CUDA readiness. Full training
requires its own later allocation. Exact manual upload/run/download commands are
also saved in the delivered `commands.sh`; no full fitting is called by the smoke.

Keep the 884-feature schema. Public-history summaries used by the teacher are not
silently added to observations. The bounded history diagnostic reports frequencies
and limitations, not a causal explanation for imitation errors.

The final real-data T4 smoke passed with the full 9,000-game training sampling
population, batch 1,024, 31 optimizer updates, exact same-runtime recovery and a
verified export on the VPS CPU. Earlier failed/lost sessions are preserved in the
report. The final verified transport streams over the installed CLI's native SSH
proxy with a persistent control connection and heartbeat. It transferred the
1.765 GB packed directory in 181.6 seconds. The full ablation remains unstarted.

The board manifest is bundled and passed explicitly to the transported smoke;
the original VPS dataset path is provenance and is not dereferenced on Colab.
CLI exec can return zero for a remote exception, so legacy HTTP smoke helpers
check explicit completion markers and always package failed-child logs. Primary
full-training commands now use SSH exit codes and streaming I/O. The SSH master
starts with file-backed output, avoiding a background process retaining PIPE
descriptors. A CPU regression test covers that failure and existing-session safety.

Validated CUDA runtime: Python 3.13.16, Torch 2.14.1+cu130, NumPy 2.4.6, Tesla T4.
The exact observed dependency inventory is in the retrieved CUDA artifacts.

```sh
# Prepare a later full-training T4 and stream the verified bundle (unexecuted):
SESSION=tinysettler-bc-training-NEW bash "$R/commands.sh" gpu-setup
# Launch all five fresh fits, keeping an attached SSH channel (unexecuted):
bash "$R/commands.sh" launch-gpu
# Resume after an interruption on that runtime:
bash "$R/commands.sh" resume-gpu
# Retrieve checkpoint archives during/after that future run:
bash "$R/commands.sh" gpu-download
# Stop that future task-owned session and remove its temporary key:
bash "$R/commands.sh" gpu-stop
# To resume on a newly prepared runtime: gpu-setup, gpu-restore, resume-gpu.
```

These production actions require an explicit later invocation. Setup starts its
own allocation watchdog; it does not start fitting. The runtime must match the
recorded stack for the same-runtime exact-resume guarantee. Retrieve checkpoints
before releasing a runtime; Colab's local filesystem does not survive release.

## W&B progress and checkpoints

The official `fit` and `ablation` commands now enable W&B by default. Project:
`tinysettler-bc`; entity: your authenticated default team. Each fit has a separate
stable run ID, with all arms grouped under their output directory. Authentication
is `python -m wandb login --verify`; never put a key in a config or shell argument.
`requirements-tracking.txt` pins the SDK; Colab bootstrap installs that same version.

A spawned telemetry process logs averaged training loss/CE/BCE/gradient norm,
loader/update timings and completion every ten updates. Each validation logs
held-out and training-panel metrics, phase/action-family breakdowns and sampling
counts. Every checkpoint becomes a versioned model artifact with `latest`,
`update-NNNNNN`, and, when improved, `best` aliases. Artifacts include optimizer,
sampler/global RNG state, run identity, validation metrics, the best checkpoint
and its selection metadata. Raw observations and episode shards are not uploaded.

Tracking lives in `runner.py` and `tracking.py`; `training.py` and its checkpoint
code identity remain unchanged. Offline tests compare complete tracked/untracked
checkpoint states exactly. Online resume reuses `wandb-run.json` and the same run
ID. Offline segments keep that ID but require a later `wandb sync`.

```sh
# Run locally with tracking, or disable it explicitly:
$PY -m rl_research.bc_production_training fit --config "$R/configs/bc-9k.json" --out NEW_FIT --wandb-project tinysettler-bc
$PY -m rl_research.bc_production_training fit --config "$R/configs/bc-9k.json" --out NEW_FIT --wandb-mode offline
# Resume local checkpoints; the run directory includes wandb-run.json:
$PY -m rl_research.bc_production_training fit --config "$R/configs/bc-9k.json" --out NEW_FIT --resume NEW_FIT/latest.pt
# Download a W&B artifact into a fresh directory, then resume its latest.pt:
$PY -m rl_research.bc_production_training.tracking --artifact ENTITY/tinysettler-bc/ARTIFACT:latest --out RESTORED_FIT
```

`--wandb-mode disabled` preserves a fully local run. Project, entity, group and
logging interval have `--wandb-*` flags; standard `WANDB_PROJECT`, `WANDB_ENTITY`,
`WANDB_RUN_GROUP` and `WANDB_MODE` environment defaults are supported. The Colab
launcher forwards the locally authenticated API key only through encrypted SSH
stdin into the remote child environment; it is absent from command lines,
source/config/data bundles and artifacts. Checkpoint downloads omit rebuildable
W&B artifact caches while retaining original PT checkpoints and run records.
GPU tracking overhead has not been benchmarked; the existing CUDA math/loader
verification remains valid and the full ablation remains unstarted.
