# Catan agent research

Run the Python commands from the repository root. For CPU experiments, create a Python 3.12 environment with the [locked dependencies](mac-collection-requirements-lock.txt). The native simulators also need a C++17 compiler. Model training and inference commands use the providers and environments described in their source or run guides.

```sh
uv venv --python 3.12 .venv-mac-collection
uv pip install --python .venv-mac-collection/bin/python -r rl_research/mac-collection-requirements-lock.txt
```

## Two-player agents

| Code | Purpose |
| --- | --- |
| [t4_backend](t4_backend/) | Native Catan simulator and observation/action encoding |
| [bc_dagger_stage1](bc_dagger_stage1/), [procedural](procedural/) | AlphaBeta demonstrations, policy initialization, and PPO training and evaluation |
| [astra_duel](astra_duel/) | Tool-using headless matches, planning tools, and matched-board benchmarks |
| [catan_sft](catan_sft/) | Demonstration export, [Qwen3 SFT](catan_sft/QWEN3_RUN.md), and held-out evaluation |
| [duel_ppo](duel_ppo/) | Dense-reward experiments and token-level PPO for Qwen |

```sh
.venv-mac-collection/bin/python -m rl_research.astra_duel.kimi_fresh_panel --help
.venv-mac-collection/bin/python rl_research/procedural/evaluate_selfplay.py --help
.venv-mac-collection/bin/python -m rl_research.catan_sft.export --help
```

The planning harness scores immediate action effects with `evaluate_action` and uses PPO rollouts for first-move and build-plan comparisons with `evaluate_position`. To reproduce the student panels, supply the locally retained `selfplay-final.pt` from the checkpoint-1900 run, the corresponding Qwen adapters, and the original panel fixtures. The [self-play training receipt](results/selfplay-mac-60pct-20261119T1435Z/training-complete.json) records the artifact digest.

The [Mac collection driver](mac_bc_collection.py) can resume the historical 10,000-game BC collection using its original frozen benchmark source and board manifest. Its input directories are under local `rl_research/results/`.

## Four-player agents

| Code | Purpose |
| --- | --- |
| [four_player](four_player/) | Native four-player rules, PPO policies, legal trade menus, and LLM matches |
| [Kimi collection protocol](four_player/KIMI_TRADE_COLLECTION.md) | Teacher games with direct offers, counteroffers, confirmations, and paired PPO trade previews |
| [qwen_trade_rl](qwen_trade_rl/) | Qwen rollout generation, GRPO, matched evaluation, and reporting |
| [four_player_improvement](four_player_improvement/) | Position collection, teacher supervision, and matched play for follow-up experiments |

```sh
.venv-mac-collection/bin/python -m rl_research.four_player.llm_panel --help
```

For trade-harness tests and experiments, place the original frozen board policy at `results/four-player-mac-20261123/monitor/self-060.pt` relative to this directory. The harness verifies its digest. Archived panels also use the original training receipt, board database, and run manifests at the paths defined in each harness. Tests for the newer dense PPO opponent also require `results/four-player-grpo-opponent-arm1-20261127/plus-180min/turn-points-win/final.pt`.

Use the same layouts, seats, opening policy, and observation visibility across evaluation arms. Keep board splits intact through tokenization, tool replies, and evaluation. See the [experiment index](results/README.md) for the recorded panels and their limits.
