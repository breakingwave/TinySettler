# Four-player Kimi trade collection

Each game has one Kimi K3.1 Pro seat and three frozen four-player PPO opponents. Kimi chooses its opening placements, board moves, offers, replies and confirmations. All seats and evaluators see the exact resource cards held by every player. Only the owner sees their unplayed development-card types. The v2 pilot reuses the v1 layouts, seats and random streams. Both pilots use the same frozen PPO checkpoints and opponent menus.

During its offer window the model can send `{"action":"offer","give":["wood","wood"],"receive":["wheat"]}` directly or pass. A responder can send `{"action":"counter","give":["sheep"],"receive":["brick"]}`, accept affordable original terms, or decline. Card lists always use the acting player's perspective. An offer is broadcast. A counter goes to the original proposer. Confirmation selects a responding seat and transfers the cards. The visible suggestions are optional. The collector filters for two payable hands before ranking suggestions and also validates both sides of every direct action.

The optional `evaluate_trade` tool takes `partner` (seat 1–4), `give` and `receive`. It closes the current negotiation in two copies of the position, transferring the specified cards with the named partner in one copy. It returns newly affordable and lost builds for both participants and each seat's terminal win counts and changes across 32 paired PPO continuations. Both arms share their sampled hidden cards and future chance streams. The tool can be used for offers, replies and available confirmations. A preview leaves the real game and action choices intact.

Run these commands from the TinySettler root on the Mac. Only the `kimi` command sends paid requests to Sail. Repeating it with the same panel resumes from the saved moves and response receipts.

```sh
.venv-mac-collection/bin/python -m rl_research.four_player.collect_kimi_trades controls --panel pilot
.venv-mac-collection/bin/python -m rl_research.four_player.collect_kimi_trades kimi --panel pilot
.venv-mac-collection/bin/python -m rl_research.four_player.export_kimi_trades --local-tokenizers /private/tmp/catan-qwen-tokenizers
.venv-qwen-duel/bin/python -m rl_research.four_player.verify_trade_export --run rl_research/results/kimi-4p-open-trade-v2-pilot --local-tokenizers /private/tmp/catan-qwen-tokenizers
.venv-mac-collection/bin/python -m rl_research.four_player.compare_kimi_trades
```

The pilot uses four boards, two games per board and two appearances in each seat. Use `--panel corpus` for the separate 480-game collection. Its 240 boards are divided into 168 training, 24 validation and 48 test boards before play. Both seats on each board belong to its assigned split. The pilot boards stay separate. To export the corpus, pass `--run rl_research/results/kimi-4p-open-trade-v2-corpus` to the exporter. Matched all-PPO controls are optional for export and required for the matched pilot comparison.

Each run saves a fixture and checkpoint manifest, raw moves, exact model requests, provider receipts and the price schedule. The exporter replays each game, regenerates tool results and paired winners, and checks the final winner. The `qwen3-export/conversations/` files contain one record per genuine Kimi decision. During negotiation the assistant's training target contains its direct JSON action, including the exact cards it sent. Board moves and final confirmations use the local action ID. The `Qwen3-1.7B/` files contain one assistant target per valid reply or tool-call batch. Only assistant target tokens contribute to the loss. Game results and private simulator diagnostics stay outside the model inputs. The pilot has its own split for inspection.

### Trade-aware collection with PPO openings

The `trade-aware-100` panel uses 50 fixed boards and two assigned seats per board. Frozen four-player PPO makes all 16 setup placements. Kimi starts with its first genuine post-setup decision. Every post-setup board preview uses the live trading rules and the frozen opponents' original board and trade policies. `evaluate_action` scores at the next focal board decision and `evaluate_position` scores at or after 12 total turns. Both report simulated offers and completed deals across 16 paired hidden worlds. The frozen board critic scores nonterminal leaves. The exact-partner trade preview retains its 32 paired terminal continuations.

The selection is saved in the prior PPO-opening run's `selected-boards.json`. Reproduce with `collect_kimi_trades prepare --panel trade-aware-100`, then the budgeted collector with that panel and a credit cap. The exporter and independent verifier take the resulting run directory. The run contains all-PPO controls with matched openings, seats, layouts, and random streams. The unchanged archive of earlier Kimi-opening games supplies the independent before-and-after tool ranking comparison.
