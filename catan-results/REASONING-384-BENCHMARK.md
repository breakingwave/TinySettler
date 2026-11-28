# Catan 384-token reasoning comparison

Both models used WebLLM with the fixed prefix cache on Apple Metal, seed 42, and the same Catanatron opponents and 20-player-turn cap as the saved 256-token runs. The 384-token preset requests two distinct currently legal moves, one concrete consequence of each, and a final choice from the pair. It allows 416 output tokens including the action JSON, up to 22 seconds of decoding and 27 seconds for the first pass. The previous preset used 12 and 18 seconds, respectively. Neither run needed an adaptive budget reduction.

| Model | Budget | Decisions | Median / P95 decision | Median / P95 generated tokens | Fallbacks | RED VP at cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-1.7B | 256 | 6 | 7.31 / 16.11 s | 97 / 295 | 2 | 2 |
| Qwen3-1.7B | 384 | 10 | 7.95 / 22.50 s | 201.5 / 423 | 1 | 2 |
| Qwen3.5-2B | 256 | 6 | 8.29 / 22.67 s | 156 / 259 | 2 | 2 |
| Qwen3.5-2B | 384 | 8 | 21.36 / 32.53 s | 347 / 423 | 4 | 2 |

Decision time includes prefill and any fallback, and excludes model loading and game engine work. Token counts include generated thinking, action JSON, and any fallback output. The 423-token maximum includes a 416-token first pass and 7 fallback tokens. P95 is the slowest measurement at these sample sizes. All 18 new moves were accepted by the rules engine. Two Qwen3.5 moves exceeded 30 seconds, both on settlement choices that used a fallback.

| Model | Opening sites, 256 → 384 | Production pips, 256 → 384 | Resource coverage, 256 → 384 |
| --- | --- | ---: | --- |
| Qwen3-1.7B | N2, N12 → N22, N17 | 16 → 19 | brick, wheat, wood → brick, ore, sheep, wood |
| Qwen3.5-2B | N0, N2 → N8, N0 | 16 → 21 | brick, ore, wheat, wood → brick, ore, sheep, wood |

Opening pips sum dice outcome weights across tiles adjacent to both starting settlements. This estimates expected production before robber blocks. Both new openings increased production and gave up access to wheat. Qwen3 bought a development card and used Road Building. Neither model added a settlement or city beyond its starting pieces.

The prompt elicited concrete comparisons on some choices, but the models still misread rules and options. Qwen3's second decision said roads create production pips, and its seventh compared the same ID twice. Qwen3.5 sometimes copied the legal menu and exhausted a deadline. The rules engine checks legality of the final move but does not check the accuracy of the draft or whether the model chose one of the two moves it discussed.

Both models met the median latency target. This single opening benchmark shows a change in opening tradeoffs and a rise in generated tokens. The budget, deadlines, and prompt changed together, and the games followed different paths after their opening moves.

The browser reports record the full per-decision traces.
