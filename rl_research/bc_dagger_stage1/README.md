# Open-resource BC/DAgger preparation

This import-safe package implements the November 16 VPS handoff. No historical controller or weights are imported. Catanatron3.3.0 commit `ecf931181b9a65bb4116a2153fb78c16f1438e00`, Python3.12.16, Torch2.9.1 are the inspected stack; `requirements-lock.txt` records every installed dependency. Commands below use the existing VPS environment. Use a fresh environment and that lock to reproduce elsewhere.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/tmp/tinysettler-rl-venv/bin/python
CFG=rl_research/bc_dagger_stage1/pilot.json
DELIVERED=rl_research/results/bc-dagger-stage1-preflight-20261116T204000Z-v3
RUN=rl_research/results/bc-dagger-stage1-reproduce-NEW
mkdir -p "$RUN"
cp "$DELIVERED/boards.json" "$RUN/boards.json"
cp "$DELIVERED/fit-subset.json" "$RUN/fit-subset.json"
$PY -m rl_research.bc_dagger_stage1 boards --config "$CFG" --out "$RUN"
$PY -m rl_research.bc_dagger_stage1 validate --config "$CFG" --out "$RUN"
$PY -m rl_research.bc_dagger_stage1 collect-pilot --config "$CFG" --out "$RUN"
$PY -m rl_research.bc_dagger_stage1 fit-smoke --config "$CFG" --out "$RUN" --dataset "$RUN/bc"
$PY -m rl_research.bc_dagger_stage1 cost-probe --config "$CFG" --out "$RUN"
$PY -m rl_research.bc_dagger_stage1 teacher-benchmark --config "$CFG" --out "$RUN"
$PY -m rl_research.bc_dagger_stage1 dagger-smoke --config "$CFG" --out "$RUN" --dataset "$RUN/bc" --checkpoint "$RUN/fit/checkpoint.pt"
$PY -m rl_research.bc_dagger_stage1 report --config "$CFG" --out "$RUN"
```

Keep the delivered directory immutable. The example uses a new destination and copies the recorded512-example subset for comparable fitting; recollection timing and dataset hashes can differ. Exact checkpoint recovery uses the supplied immutable dataset.

For a fresh destination, the single command `preflight --config "$CFG" --out NEW_RUN` runs the stages with explicit dependencies and resumes completed stage markers. Run one orchestrator at a time. Pilot collection has a cumulative7200-second wall ceiling with2400seconds each for benchmark, BC and DAgger. DAgger reserves half its allocation for each round and up to60seconds per round for refitting; four additional final-teacher calibration games have a180second ceiling. All stages share the7200second cumulative ceiling. Complete-game attempts are kept, including the final wall-limited attempt; no label quota stops a game. Production collection requires the separate `collect --mode production --games 10000` command and is never started by preflight.

`boards.json` contains1000 full layout descriptions and deterministic generation seeds; reconstruction against the pinned engine checks the complete fingerprint before Game construction. Resource append order: BRICK, WOOD, SHEEP, WHEAT, ORE divided by19. Both views retain actual actor/turn flags. The first879 fields copy the audited compact encoder definition and divisors. Legal IDs use the engine table with color-relative robber victims. No policy, episode or planning seed enters features.

Teacher: two sampled hidden-development worlds per root, exhaustive depth2 primitive-action expectiminimax, complete float64 score vectors, uniform exact-best-tie targets, corrected explicit dice/draw/theft branching. Terminal wins/losses use ±1e18, with a conservative heuristic bound1e17 asserted at leaves. Hidden old/new development allocation is approximated using public purchase/turn history. Hidden VP holdings also obey every earlier public nonterminal bound; public geometry and awards are replayed with pinned Board/award functions. Award losses do not relax this cap. This is a named derivative, not a claim of byte-identical historical AlphaBeta. Unfinished roots supply no policy targets. Fallbacks and all queries are logged separately.

Each episode is an atomic gzip JSON shard; append-only started/finished and teacher-call logs preserve failed attempts. Event deduplication and episode-level splits are enforced. Terminal winner perspective alone supplies BCE targets. Truncated policy targets are explicitly imitation-only. The fitter uses both policy and value heads with FP32 Adam3e-4, clipping1.0, board/episode-natural policy sampling75% plus capped phase/action balancing25%; value sampling is episode natural. Checkpoints save model, optimizer, sampler, global RNGs, dataset/event manifests and contracts. Exact recovery requires the same dataset; DAgger explicitly continues model/optimizer on the changed aggregate with a fresh recorded sampler. Development episodes never enter fitting.

`fit-subset.json` records up to512 train actor examples. `fit/curve.csv` reports tied-target entropy and excess CE, agreement and terminal BCE. `recovery.json` checks an exact next CPU update and exported masked probabilities/values/actions. DAgger refits after .25 and0, preserves BC in both manifests, and reloads its last checkpoint for legal gameplay.

The optional CUDA step is not automatically provisioned: no session exists for this task. CUDA readiness remains pending until bounded T4 fitting/recovery/export evidence is actually retrieved. No production deadline or monetary VPS rate is assumed.

The delivered run additionally certifies earlier BC raw labels against the final teacher before aggregation. This is an engineering recovery step, not needed for a fresh preflight. It replays every action/observation, verifies historical caps and complete sampled worlds, then rescores every root with exact semantic-ID score-map/tie/selected parity. Action-array ordering alone can differ across Python hash seeds because upstream maritime actions are a set. Raw originals remain immutable.

```sh
$PY -m rl_research.bc_dagger_stage1.audit_v2 --dataset rl_research/results/bc-dagger-stage1-preflight-20261116T204000Z-v2/bc --boards rl_research/results/bc-dagger-stage1-preflight-20261116T204000Z-v2/boards.json --out NEW_AUDIT_DIR --migrate-out NEW_BC_DIR --expected-games 60 --verify-score-stride 1 --max-seconds 1800
$PY -m rl_research.bc_dagger_stage1.capacity_probe --dataset "$RUN/bc" --subset "$RUN/fit-subset.json" --out NEW_CAPACITY_PROBE --batch-size 1024 --updates 20
```

The capacity probe uses a disposable resident subset and retains no model. Current fitting materializes rows; production data larger than RAM need a streaming/memory-mapped loader or more RAM. CPU capacity and CUDA readiness must be reported separately.

The delivered run includes `engine-source.tar.gz` and `engine-source.json`: the exact installed Catanatron source, its combined source hash, individual file hashes, and reported VCS origin. This pins actual bytes independently of package metadata. To reproduce that engine without changing an installed package, extract into a fresh directory and put it first on `PYTHONPATH` after installing the locked dependencies:

```sh
mkdir -p "$RUN/pinned-engine"
tar -xzf "$DELIVERED/engine-source.tar.gz" -C "$RUN/pinned-engine"
export PYTHONPATH="$RUN/pinned-engine${PYTHONPATH:+:$PYTHONPATH}"
```

Formal production BC should use terminal episodes whose `pure_teacher` flag is true; fallback and truncated attempts remain explicitly recorded. Collection counts attempts and does not silently replace failures. The provided production command starts collection only; it does not train or launch a benchmark.
