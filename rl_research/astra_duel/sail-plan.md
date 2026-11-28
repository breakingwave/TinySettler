# Sail Catan comparison

The current run comprises ten GLM-5.3 games at low reasoning against greedy PPO update \(1{,}900\). The five saved boards are played from both seats with the original deck, dice and theft seeds. The configuration also supports Kimi and high reasoning for separate runs. [Final configuration](sail-panel.json) · Archived panel · Cost assessment

The runner uses Sail’s ASAP Responses API and ordinary prompt caching. All requests for a board share a routing key. The prompt puts the rules, board and slowly changing state before turn-specific details and groups consecutive legal actions that share a verb. Every menu retains its original IDs and schema constraints. Each model gets one stateless request per non-forced decision, with an output allowance of \(131{,}072\) tokens for GLM low and \(16{,}384\) for the other settings, including reasoning. Completed decisions and their usage are saved before the next model call. A stopped run can resume from its saved games. [Sail API](https://docs.sailresearch.com/support)

From the repository root, the command for the GLM low run is

```sh
PYTHONHASHSEED=0 .venv-mac-collection/bin/python -m rl_research.astra_duel.sail run glm --effort low --workers 5
```

The `access` command checks the model list without inference. The runner reads `SAIL_API_KEY` from the environment or the repository’s `.env` file and saves games under `rl_research/results/sail-procedural-ppo/` by model and effort.

The Kimi Low planning rematch runs board 2 from the first seat. Its prompt includes the local [Catan strategy notes](catan-strategy.md) on each decision. To have the frozen PPO policy place Kimi's two initial settlements, run the following from the repository root. Kimi still chooses its opening roads and subsequent moves.

```sh
PYTHONHASHSEED=0 .venv-mac-collection/bin/python -m rl_research.astra_duel.kimi_scenarios --initial-settlements ppo
```

Use `--initial-settlements kimi` (the default) for model-selected sites. Each mode saves to a separate directory, and the replay identifies delegated placements as `ppo_setup`.

Select a specific fixture with `--board` and `--seat` (1 for first, 2 for second). For example, add `--board 5 --seat 2` to the Kimi command above. The evaluator flags blocked settlement targets and blocked road endpoints, identifies the blocking building, and reports each requested goal reached in zero simulated worlds. An empty goal list asks only for a board evaluation.

The current Kimi evaluator tries each legal bank and port trade on a copy of the position before Kimi chooses a move. Its opening prompt and tool replies list the trade's current menu ID and every site where Kimi could then build a settlement or city. Each option indicates whether that build was already available before the exchange. Game logs retain these options under `immediate_build_trades`.

On a menu containing a legal trade, road, settlement, city, or development-card purchase, both Kimi tools now return `all_legal_action_rollouts`. The table ranks every legal menu ID, including ending the turn, using the same 16 sampled worlds, a 12-turn horizon, and unrestricted PPO play after the first action. The table is computed once per consulted position. The requested action or plan retains its own evaluation and warnings alongside the table.
