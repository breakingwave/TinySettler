# Two-player native and CUDA backends

Use `--backend native --device cpu` or `--backend cuda --device cuda` with `rl_research.bc_alpha_ppo.train`. The default remains the pinned Python rollout. Training, evaluation, the 884-input actor/critic, the 332 action IDs, and the campaign checkpoint format use the existing PPO modules. The benchmark starts with the SHA-verified BC export and resets its value projection, as the campaign does.

## Measured qualification on the VPS

The native CPU backend matched all 5,521 archived depth-two calls in the 60-game audit. Every comparison used semantic action IDs, exact FP64 scores, all exact ties and the lowest-ID selected move. All 11,042 world hashes and sampled physical states matched, including deck order and development-card eligibility. The replay checked 12,794 transitions with the recorded actions and the reference engine's seeded chance outcomes. Both seats' observations, legal masks, public purchase and eligibility history, awards, and all 60 terminal winners matched. The archived episode rows record the actions and episode seed. The harness obtains the realized dice, theft and draw from the reference and applies the same outcome to the native transition. Full audit

The replay included 180 out-of-turn discards, 724 thefts, 88 development purchases, 43 development plays and 89 road-award changes. Directed tests also changed private holdings and deck contents under identical public evidence, checked newly purchased and mature knights, and split a six-edge road with a settlement to transfer the award. The first staged mismatch was observation index 145 on the first robber prompt in episode `013c2ac3ce99140e3d3db59e`. The fixture retains the board, seed, action/chance prefix and expected root call. The fix derives the robber and discard indicators from the active prompt. Directed cases · First divergence

## Modal T4 qualification

The synchronized FP64 sum of squares returned exactly 11,440 on a Tesla T4 with driver 620.70.06, nvcc 12.8.93, Python 3.12.1 and Modal 1.6.3. The driver varied by allocation. The 100-root subset and rare cases ran on 610.57.04, and the full audit ran on 620.70.06. The backend used PyTorch 2.9.1+cu128 and CuPy 13.6.0. The dependency image took 275.20 s to build once. Smoke output · Directed tests

The CUDA audit took 76.58 s after initialization and matched all 5,521 FP64 action-score vectors by ID, exact best-action ties, lowest-ID selections, and all 11,042 sampled-world hashes and physical states. Both seats' observations, legal masks, awards and all 60 winners matched over 12,794 transitions. No CUDA divergence fixture was triggered. CUDA audit · Shared kernel compiler output

The uninterrupted campaign trainer used seed 171119 and the same pinned BC parent, 64-game updates and 32-game evaluation at iteration six as the CPU benchmark. Each entry below spans ten updates, from the initial committed event through the final stop receipt. The CPU and CUDA runs executed sequentially in one Modal container with two physical CPU cores, 8 GiB RAM and one T4. Hardware-specific policy numerics produced slightly different sampled trajectories.

| Metric | CUDA rollouts and PPO | Native CPU rollouts and PPO |
|---|---:|---:|
| Learner decisions | 32,431 | 32,436 |
| End-to-end decisions/s | 525.3 | 967.4 |
| Rollout decisions/s | 592.0 | 1,755.1 |
| Complete PPO iterations/hour | 583.1 | 1,073.7 |
| Search roots/s during search | 811.3 | 3,656.5 |
| Elapsed seconds | 61.74 | 33.53 |
| Search seconds | 40.55 | 9.00 |
| Simulator and observation seconds | 9.51 | 5.21 |
| Inference seconds | 2.45 | 2.37 |
| Policy sampling seconds | 1.62 | 1.53 |
| PPO and behavior replay seconds | 2.36 | 13.13 |
| Scheduled evaluation seconds | 3.55 | 0.94 |
| Rollout transfer seconds, component of stage times | 2.63 | 0.00 |
| Initial frozen-parent evaluation seconds, excluded from steady state | 19.91 | 6.25 |

CUDA search used 65.7% of end-to-end time. This includes host-side hidden-world sampling, transfers and device expansion. The sampled peak was 406 MiB of device memory at 50 ms resolution. At the workspace rate of $0.7486/hour for the T4, CPU and memory allocation, the steady-state compute estimate was $0.396 per million learner decisions. CUDA campaign · Same-allocation CPU campaign · Workspace rates

The separate checkpoint/resume benchmark reached 507.7 end-to-end decisions/s. At iteration two, every model and Adam field matched an uninterrupted run, including all 32 tensors. The largest absolute behavior log-probability and value replay errors over ten iterations were 2.003e-5 and 2.384e-7. In an empty compiler cache and a fresh process, CUDA initialization, imports and BC loading took 24.17 s wall time, including 20.69 s of backend initialization. Recovery · Bounded benchmark · Cold start

A second allocation measured native CPU rollouts with CUDA PPO updates using the existing trainer flags `--backend native --device cuda`. It reached **1,515.2 end-to-end decisions/s**, 1,920.2 rollout decisions/s and 1,681.6 iterations/hour. Its paired CPU-only execution on the same reserved hardware reached 1,098.0 end-to-end decisions/s. Both completed 32,436 learner decisions, 640 games, ten updates and the scheduled 32-game evaluation at iteration six. Moving PPO to CUDA reduced update time from 10.96 s to 2.66 s. The native-rollout/CUDA-update run took 21.41 s, used a sampled peak of 377 MiB on the GPU and had a maximum log-probability replay error of 1.955e-5. Its estimated steady-state cost at the T4 allocation rate is $0.137 per million decisions. Startup, build and qualification expenses are included in the task ledger separately. Native rollouts with CUDA updates · Paired CPU control

Modal reported $0.12257140 in total metered usage for the six qualification apps, including the dependency build, tests and control runs. The earlier attempt blocked before network access has a separate estimate of $0. All six apps stopped and reported zero tasks. Provider resource charges · Cost summary · Per-run ledger · Shutdown verification

## CPU benchmark

The primary measurement was an uninterrupted run of the campaign trainer from the pinned BC checkpoint, with independent verification jobs finished. It completed 640 games, 32,428 learner decisions, ten PPO updates and the scheduled 32-game evaluation at iteration six. The interval from publication of the initial checkpoint event through the final stop receipt took 122.23 s. It includes final checkpoint and archive I/O.

| Metric | Native CPU, campaign trainer | M2 Pro reference |
|---|---:|---:|
| Rollout learner decisions/s | 462.5 | 92.6 |
| End-to-end learner decisions/s | 265.3 | 87.5 |
| Complete PPO iterations/hour | 294.5 | — |
| Opponent roots/s during search | 1,094.7 | — |

PPO optimization and behavior replay took 47.08 s. Opponent search took 30.05 s for 32,896 roots, simulation and encoding 20.70 s, policy inference 11.38 s, sampling 6.47 s and evaluation 3.20 s. The remaining 3.35 s covers orchestration, row assembly and storage. Device transfers were zero. Frozen-parent evaluation at startup took an additional 21.02 s. This native CPU run reached the approximate 260 decisions/s adoption target. Timings varied under load on the shared VPS. Campaign measurements · Per-iteration events

The separate bounded benchmark harness ran ten 64-game iterations with campaign seed 171119. It used the same board, seat and planning-seed schedule as the Mac run and evaluated both seats on the 16-board development panel at iteration six. The benchmark fixes that evaluation point for hardware comparisons. The campaign entry point uses its original decision-count and wall-clock triggers. The native run accumulated 32,428 learner decisions. Batched floating-point policy inference and PPO updates allow sampled trajectories to differ across hardware.

| Metric | Native CPU, bounded benchmark | M2 Pro reference |
|---|---:|---:|
| Rollout learner decisions/s | 332.1 | 92.6 |
| End-to-end learner decisions/s | 171.7 | 87.5 |
| Complete PPO iterations/hour | 190.6 | — |
| Search roots/s during opponent search | 813.4 | — |
| Search roots/s over rollout wall time | 336.9 | — |

The bounded run took 188.90 s, including checkpoint writes. Its rollout took 97.64 s, including 27.75 s in simulation and observation generation, 40.45 s searching 32,896 opponent roots, 17.45 s in inference and 10.02 s in policy sampling. PPO updates and replay checks took 87.26 s, the scheduled evaluation took 2.31 s, and host/device transfers were zero on CPU. Stage timers can include transfers on CUDA. The benchmark reports transfer time separately as a component of the corresponding stages. GPU memory sampling includes both frameworks and the CUDA context at 50 ms resolution. The T4 compute-cost formula uses the measured end-to-end rate and the requested Modal resources. The VPS benchmark used one Torch thread on an AMD EPYC 9354P host with a shared 1.75-core cgroup quota. A VPS dollar rate was not supplied. Per-iteration results and summary

Maximum behavior log-probability replay error was `5.603e-6` and maximum value replay error was `1.789e-7`. At iteration two, the split benchmark matched the uninterrupted campaign trainer on every model and Adam tensor and optimizer setting. At iteration ten, two different resume schedules again matched all 32 tensors and optimizer settings. The campaign integration check completed 640 training games and the scheduled 32-game evaluation. It measured 128.7 end-to-end decisions/s during overlapping verification work on the shared VPS. Iteration two · Iteration ten · Campaign integration

Cold initialization in a fresh process and empty native compiler cache took 43.49 s wall time, including 20.00 s for imports and 17.78 s to build and load the shared library. The training integration separately measured 22.69 s to populate its initial 256-game frozen-parent evaluation. These setup costs are excluded from steady-state rates. Cold-start measurements

## Implementation

A live game uses a 280-byte state and an 8,208-byte immutable board descriptor. The C++ translation unit is shared by g++ and CUDA NVRTC. One transition function handles live play, recorded outcomes and hypothetical moves. The descriptors derive coordinates, ports, edge IDs, features and scales from the pinned contract. Search expands a batch of root-action jobs across active games. Within each job it preserves world and chance order, evaluates all legal replies including forced moves, and minimizes or maximizes from the root player's perspective. Both compilers disable fused multiply-add contraction.

Host code samples the two worlds using CPython's seeded shuffle. It uses public purchases, public played types, own cards and historical public VP caps. Live chance uses a separate episode RNG. On CUDA the rules, masks, observation encoding and score kernels run on the GPU. The controller moves compact state and legal masks to the host for world sampling, chance draws and move selection. CuPy hands observations to the Torch policy through DLPack. Rollout rows go to the original PPO update and its behavior replay check. [Shared rules](rules.cpp) · [State layout](layout.py) · [Batch and belief code](backend.py) · [Rollout controller](rollout.py)

## VPS reproduction

Run from the TinySettler repository. Use a fresh output directory for each independent benchmark. These examples create only bounded test runs.

```sh
cd /workspace/TinySettler
PY=/tmp/tinysettler-rl-venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
OUT=$(mktemp -d)
"$PY" -m rl_research.t4_backend.parity --device cpu --limit 100 --out "$OUT/subset"
"$PY" -m rl_research.t4_backend.rare --device cpu --out "$OUT/rare"
"$PY" -m rl_research.t4_backend.parity --device cpu --out "$OUT/full"
"$PY" -m rl_research.t4_backend.offline_compile
"$PY" -m rl_research.t4_backend.cold --device cpu
"$PY" -m rl_research.t4_backend.benchmark --device cpu --out "$OUT/bench" --until 1
"$PY" -m rl_research.t4_backend.benchmark --device cpu --out "$OUT/bench" --resume --until 2
"$PY" -m rl_research.t4_backend.benchmark --device cpu --out "$OUT/control" --until 2
"$PY" -m rl_research.t4_backend.recovery "$OUT/bench/bench-latest.pt" "$OUT/control/bench-latest.pt"
"$PY" -m rl_research.t4_backend.benchmark --device cpu --out "$OUT/bench" --resume --until 10
"$PY" -m rl_research.bc_alpha_ppo.train --backend native --device cpu \
  --parent bc-9k-seed17-20k.pt.gz --out "$OUT/campaign-test" --max-iterations 10
"$PY" -m rl_research.t4_backend.trainer_metrics "$OUT/campaign-test"
```

## Modal

From a network-enabled VPS shell, run the following in order. The smoke requests one T4 container, 300 seconds and zero retries. It copies runtime inputs to the device, computes the FP64 sum of squares from 1 through 32, synchronizes, and checks for exactly 11,440. The later functions each request one T4, two physical CPU cores, 8 GiB, zero retries and a 3,600-second execution timeout. Their dependency installation has a separate 1,800-second command bound. The client bounds include image preparation and teardown. No Modal volume is created.

```sh
set -e
cd /workspace/TinySettler
timeout 30 modal token info
python -m rl_research.t4_backend.modal_run smoke
export TINYSETTLER_T4_BUNDLE=/tmp/tinysettler-t4.tar.gz
/tmp/tinysettler-rl-venv/bin/python -m rl_research.t4_backend.bundle "$TINYSETTLER_T4_BUNDLE"
python -m rl_research.t4_backend.modal_run subset
python -m rl_research.t4_backend.modal_run audit
python -m rl_research.t4_backend.modal_run benchmark
python -m rl_research.t4_backend.modal_run trainer
python -m rl_research.t4_backend.modal_run hybrid
modal app list --json
python -m rl_research.t4_backend.reconcile
```

Each invocation reserves its projected budget in the VPS ledger before starting, including a build allowance, and writes logs to a unique run directory. The runner checks the returned app IDs for a stopped state and zero tasks. The billing command records matched resource charges. Reservations persist while billing or attribution is incomplete. The cumulative $20 check includes outstanding reservations for failed or interrupted runs. Rates checked on 2026-11-17 were $0.000164/T4-second, $0.0000131/core-second, $0.00000222/GiB-second for memory, $0.09/GiB-month for volumes before allowances and $0.04/GiB for applicable egress. [Modal pricing](https://modal.com/pricing)

## Colab T4

Select a T4 runtime and upload the portable bundle as `/content/tinysettler-t4.tar.gz`. It contains the audited Python engine and original distribution metadata, BC export, fixed boards, audit calls and game shards. In a Colab `%%bash` cell run the following. Installing the dependencies in a Python 3.12 virtual environment preserves the reference's Python arithmetic and leaves the notebook kernel independent of the benchmark.

```bash
set -eu
python -m pip install -q uv
python -m uv venv --python 3.12 /content/ab2-venv
PY=/content/ab2-venv/bin/python
python -m uv pip install --python "$PY" torch==2.9.1 numpy==2.3.5 networkx==3.7 \
  gymnasium==1.2.2 cupy-cuda12x==13.6.0 rich click
mkdir -p /content/ab2
tar xzf /content/tinysettler-t4.tar.gz -C /content/ab2
cd /content/ab2
nvidia-smi --query-gpu=name,driver_version --format=csv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
"$PY" -m rl_research.t4_backend.parity --device cuda --limit 100 --out /content/ab2-subset
"$PY" -m rl_research.t4_backend.rare --device cuda --out /content/ab2-rare
"$PY" -m rl_research.t4_backend.parity --device cuda --out /content/ab2-full
"$PY" -m rl_research.t4_backend.benchmark --device cuda --out /content/ab2-bench --until 1
"$PY" -m rl_research.t4_backend.benchmark --device cuda --out /content/ab2-bench --resume --until 10
```

On a Modal T4, use native CPU rollouts and CUDA PPO updates for the next training run. On the CPU-only VPS, use native rollouts and CPU PPO. The Modal qualification ran only in disposable output directories.
