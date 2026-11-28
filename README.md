# TinySettler

TinySettler tests whether a small Catan-playing language model can use a learned PPO evaluator to choose moves, plan builds, and negotiate trades. The 1v1 experiments compare Qwen and Kimi against a frozen PPO policy. The four-player harness adds domestic trades, with open resource hands and hidden opponent development cards.

| Entry point | What it runs |
| --- | --- |
| [1v1 research harness](rl_research/README.md#two-player-agents) | A native simulator, standalone PPO, and tool-using Qwen/Kimi agents |
| [Four-player research harness](rl_research/README.md#four-player-agents) | PPO opponents, LLM trade negotiation, SFT and GRPO |
| [Browser Qwen lab](CATAN.md) | Stock quantized Qwen against three weighted-random opponents through WebLLM |
| [Browser PPO duel](sites/settler-duel/README.md) | Human play against PPO checkpoint 1900 after exporting local model assets |

[Experiment results](rl_research/results/README.md) records evaluation panels, wins, compute, and limitations. The repository includes source, aggregate metrics, and selected charts. Keep datasets, raw traces, checkpoints, and generated model exports in local run directories. The research harnesses document the artifacts they expect.

For the browser Qwen lab, install the [rules bridge](CATAN.md) and run `npm run catan`. For development checks, run `npm ci`, `npm test`, and `npm run build`. Run `.venv/bin/python -m unittest backend.test_catan_server -v` after rules-bridge changes.
