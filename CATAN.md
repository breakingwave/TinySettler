# Browser Catan agents

Catanatron runs the rules in a local Python process. Qwen3-1.7B and Qwen3.5-2B run in browser workers through WebLLM/WebGPU; on this Mac the adapter reports `apple / metal-3`. No model server, fine-tuning, search, or additional trained game policy is used.

## Run

```sh
npm ci
uv venv --python python3 .venv
uv pip install --python .venv/bin/python -r backend/requirements-lock.txt
npm run catan
```

Open http://127.0.0.1:5173/catan.html. **Compare both models** runs both models using the selected seed; the Seeds per model control optionally adds its successor. **Play one game** runs only the selected model after loading it. The board, resources, decisions, timings and scores update live. **Stop & unload** stops inference immediately. The local service holds one game, so do not run multiple game tabs concurrently. The launcher stops both child processes on Ctrl-C.

The root URL opens the same Catan lab. Catan play requires the local Python bridge and the Vite proxy.

## Agent interface

Every decision starts with a fixed rules and board prefix. It contains the terrain, dice numbers, node graph, and ports. The suffix contains RED's resource and development cards, public scores and card counts, the robber, all placed buildings and roads, the last four public actions, and every currently legal action. Opponents' exact hands and hidden development cards stay private. The rules engine supplies legality.

For example, a legal action menu might contain:

```text
0: end_turn
1: build_road N0–N20
2: build_settlement N8 (wood10/sheep5/ore8)
```

The model selects one action using `{"actionId":2}`. Constrained decoding restricts the ID to the current legal list, and the server checks the game version and ID before execution. If thinking hits a deadline before the model gives a legal action, the same model makes a separate constrained choice using its draft and the current position.

A short system prompt gives costs, point values and basic strategy reminders. This is prompt scaffolding, not fine-tuning. The original runs used greedy decoding, thinking off, up to 32 output tokens, an 8,192-token context, and a fresh complete observation each decision. The current bounded-thinking mode is described below. The tested models are `Qwen3-1.7B-q4f16_1-MLC` and `Qwen3.5-2B-q4f16_1-MLC`: 4-bit grouped weights with FP16 model dtype.

RED faces three Catanatron `WeightedRandomPlayer` bots. These prefer cities, settlements and development purchases, then otherwise choose randomly. Forced single legal moves are automatic and counted separately; the model chooses every non-forced RED action. Banking/ports, robber movement, resource discards, development cards, roads, settlements and cities are supported. Player-to-player trade negotiation is not exposed. See [backend details](backend/README.md).

## Evaluation

The initial comparison uses seeds 42 and 43, a cap of 160 completed player-turns (not 160 rounds), and 240 model decisions. A cap is truncation, never a win. Assess points, construction, resource use and outcomes separately from legal-action rate, because constrained decoding guarantees much of the latter. These are four feasibility episodes, not a statistically reliable strength comparison.

The first comparison used observation v1. A review found that its robber tile ID was not explicitly mapped to graph nodes, and generic harbors were grouped in rendering metadata. Current backend v2 adds the robber's terrain/dice/node IDs, explicit harbor ratios and development-card effects; the renderer also handles old grouped harbor snapshots. Original reports preserve the tested prompts. Model tests did not silently switch protocols partway through.

Live reports save to `catan-results/latest.json`; finished reports are also archived by game ID. Reports retain complete model observations, legal choices, raw output, token usage, latency and final public state. Startup/model loading is timed separately. Run:

```sh
node scripts/summarize-catan.js --write
npm test
.venv/bin/python -m unittest backend.test_catan_server -v
```

The summary distinguishes truncation from wins and reports action counts, median/p95 decision latency, first-chunk latency and token volume. First-chunk time includes prompt prefill and runtime/grammar overhead.

Model files are fetched from upstream `main`; package versions and the Catanatron commit are pinned. Initial live games ran in one server process without a fixed Python hash seed. The launcher now sets `PYTHONHASHSEED=0`; exact action ordering may differ from the initial traces. Seeds fix initial randomness within a process, but policies consume RNG differently, so later dice sequences need not remain matched.

## Fixed prefix cache and bounded thinking

The app defaults to thinking on, a 320-player-turn cap, and one seed per model. Each request starts with a fresh conversation. The adapter for the pinned WebLLM version saves a GPU copy of the fixed system prefix and forks it for each request. For Qwen3.5 it forks recurrent state as well as attention KV. The cache matches the rendered system prefix exactly, so a changed map or rules produces a miss. The cache stays in the loaded model worker. If the runtime cannot fork, the request uses a full prefill. Reports record hits, misses, cached token counts, and suffix token counts.

Thinking uses a single generation with a grammar for reasoning text, a closing thinking tag, and one legal action ID. The default request allows up to 288 output tokens including the action, 12 seconds of decoding, and an 18-second cooperative deadline including prefill. If the request ends before a valid action is available, the fallback reuses the fixed prefix and appends the current position and that decision's partial draft. It selects an action with a JSON schema and has its own cooperative deadline. Previous assistant replies and drafts are absent from the next decision. The controller reduces the output budget if the latest five-decision median exceeds 27 seconds.

The 384-token option allows up to 416 output tokens including the action, with a 22-second decode deadline and a 27-second first-pass deadline. It asks the model to compare two distinct legal IDs, give one concrete consequence of each, and choose one of the pair. The game validates the final legal ID. The comparison itself is a prompt instruction.

Open `/catan.html?budget-benchmark` and select **Compare 256 vs 384** to run both presets on the same selected seeds. The runner plays one game at a time and alternates the first preset by seed. Saved reports mark each game with its benchmark ID and position in the batch.

The historical thinking runs used two passes with a complete observation in each. The later [rolling KV benchmark](catan-results/KV-CACHE-BENCHMARK.md) accumulated game history in one conversation. Both are separate protocols from the fixed prefix cache.
