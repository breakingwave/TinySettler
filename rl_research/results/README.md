# Experiment results

## Two-player

| Experiment | Result |
| --- | --- |
| [Behavior cloning and DAgger](bc-dagger-campaign-20261117T052359Z/findings.md) | The teacher collection produced 969,199 labels across 10,000 games. Increasing BC data from 1,000 to 9,000 games improved the depth-two result from 75 to 110 wins on the same 256-game panel. The initial DAgger comparison did not establish an advantage over continued cloning. |
| [Procedural PPO](procedural-20261119T0448Z/report.md) and [self-play PPO](selfplay-mac-60pct-20261119T1435Z/evaluation.json) | Procedural BC plus PPO won 59.76% and 58.07% against depth-two and depth-three AlphaBeta. Checkpoint 1900 won 69.33% and 67.47% on its own held-out panel after 243,200 self-play games. Both evaluations used 5,000 boards and both seats. [Training progression](selfplay-mac-60pct-20261119T1435Z/checkpoint-progression/bc-ppo-selfplay.png) |
| [Action critic](critic8-20261118T045030Z/report.md) and [value calibration](value-mc-20261127/README.md) | Replacing checkpoint 9962's action selection with the fitted critic cut depth-two wins from 64.80% to 29.51% on matched games. The later value study compares frozen heads to realized returns by matchup and phase. |
| [Teacher protocol](qwen-catan-sft-100-boards/README.md) and [Qwen3 training](qwen3-modal-full-20261122/summary.json) | One rank-16 LoRA epoch supervised 9,883 Qwen3-1.7B replies. The training job cost $4.57. The teacher collection and evaluator had separate costs. |
| [Ten-game panel](qwen3-heldout-20261122/summary.json) and [speed panel](qwen3-speed-panel-20261122/summary.json) | Tuned Qwen won 6/10 against PPO 1900, Kimi won 4/10, and the evaluator-only controller won 5/10. On a separate 40-game panel with the fast preset, tuned Qwen won 19/40 and stock Qwen won 3/40 with the same tools. Longer-budget tuned Qwen won 22/40 at 10.25 s median decision latency, versus 4.67 s under the fast preset. [Stock and tuned comparison](qwen3-speed-panel-20261122/fast512/stock-vs-tuned/summary.json) |
| [300-board SFT evaluation](qwen-sft-300-heldout-20261124/summary.json) | Qwen3 and Kimi each won 68/120, and Qwen3.5 won 61/120 against PPO 1900. The evaluation used 60 validation/test boards in both seats, PPO opening settlements, and a shared evaluator. |

A matched tuned-Qwen tools-on/tools-off arm remains open. The 10-, 40-, and 120-game results use different panels or settings.

## Four-player

| Experiment | Result |
| --- | --- |
| [Browser reasoning budget](../../catan-results/MATCHED-REASONING-160.md) | At the 384-token preset, stock Qwen3-1.7B won 2/3 and Qwen3.5-2B won 1/3 against weighted-random opponents. The browser lab uses bank and port trades. |
| [LLM transfer panel](four-player-llm-transfer-20261123/summary.json) | Kimi won 5/20, Qwen won 0/20, and focal PPO won 6/20 in the native simulator with PPO opponents. All arms finished 20 games. |
| [Qwen trade GRPO](qwen4p-trl-8h-v1/evaluation/results.json) | Flat GRPO won 1/14 and tree GRPO won 0/14. The incoming adapted model won 1/14. Each arm completed 14 games. [Learning and gameplay chart](qwen4p-trl-8h-v1/evaluation/learning-and-gameplay.png) |
| [Four-turn GRPO](qwen4p-grpo-four-turn-v1/production/analysis/report.md) | After 20 updates and $72.97 in Modal costs, the evaluated checkpoint 18 won 3/50 versus SFT’s 2/50. The paired 95% interval for the gain was −6 to +12 percentage points. |
| [PPO opponent improvement](four-player-grpo-opponent-arm1-20261127/results.json) | In the 4,000-game confirmation, the selected added-training policy improved from 984 to 1,179 wins. The paired gain was 4.88 percentage points with a 95% interval of 3.25 to 6.48 points. [Win-rate chart](four-player-grpo-opponent-arm1-20261127/four-player-ppo-win-rate.png) |

The [November 14 report](https://github.com/breakingwave/TinySettler/blob/1a968087d14e8d03bbde9e214476ae036b2da566/rl_research/progress-report-20261114.md) covers the early PPO scaling and reliability experiments.
