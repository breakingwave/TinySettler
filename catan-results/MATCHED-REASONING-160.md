# Catan matched reasoning benchmark

Two models, two thinking presets, three matched starting boards. Both presets used WebLLM 0.2.87 and the fixed prefix cache on Apple Metal. Seeds 42, 43 and 44 each used a 160-player-turn cap and three Catanatron weighted-random opponents. The board layout matched across every arm for each seed. Actions change how the engine consumes randomness, so later dice and opponent trajectories can diverge.

The 256 preset allowed 288 total output tokens with 12 seconds to decode and an 18-second first-pass deadline. The 384 preset allowed 416 total output tokens with 22 seconds to decode and a 27-second first-pass deadline. It also explicitly requested a comparison of exactly two legal IDs. Both presets used the existing adaptive latency controller. These are comparisons of bundled presets.

| Model | Budget | Mean terminal VP | RED wins | Decisions | Pooled median | Pooled P95 | Game medians under 30 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-1.7B | 256 | 4.33 | 0/3 | 148 | 3.94 s | 16.77 s | 3/3 |
| Qwen3-1.7B | 384 | 9.00 | 2/3 | 148 | 6.58 s | 14.89 s | 3/3 |
| Qwen3.5-2B | 256 | 5.00 | 0/3 | 127 | 15.95 s | 17.76 s | 3/3 |
| Qwen3.5-2B | 384 | 6.67 | 1/3 | 254 | 14.44 s | 26.45 s | 3/3 |

Terminal VP means RED points when the game reached the cap or a player won. An opponent win and a cap both count as zero RED wins. The pooled latency statistics weight each completed model decision equally, and include any fallback and prefix prefill. Model load time and forced engine actions are excluded. P95 uses the nearest-rank definition.

| Model | Seed | RED VP, 256 → 384 | Outcome, 256 → 384 | Median decision, 256 → 384 | Fallbacks, 256 → 384 | Budget adjustments, 256 → 384 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Qwen3-1.7B | 42 | 6 → 10 | turn cap → RED won at 86 | 4.37 → 6.22 s | 5 → 2 | 0 → 0 |
| Qwen3-1.7B | 43 | 4 → 7 | turn cap → turn cap | 4.06 → 6.55 s | 7 → 1 | 0 → 0 |
| Qwen3-1.7B | 44 | 3 → 10 | turn cap → RED won at 144 | 3.40 → 6.76 s | 7 → 3 | 0 → 0 |
| Qwen3.5-2B | 42 | 5 → 6 | turn cap → turn cap | 15.80 → 15.31 s | 27 → 47 | 0 → 0 |
| Qwen3.5-2B | 43 | 8 → 10 | turn cap → RED won at 118 | 16.14 → 16.02 s | 44 → 31 | 0 → 0 |
| Qwen3.5-2B | 44 | 2 → 4 | ORANGE won at 82 → ORANGE won at 138 | 15.77 → 8.59 s | 6 → 15 | 0 → 0 |

Terminal VP rose in all six model and seed pairs. Qwen3-1.7B's median generated output rose from 71 to 145.5 tokens per decision. Qwen3.5-2B's rose from 240 to 264.5. These counts include action JSON and any fallback. No games reduced their initial budget. One decision exceeded 30 seconds, in the Qwen3.5 384-token group.

Qwen3.5-2B's 384-token games used twice as many model decisions and took 65.0 minutes in total, up from 27.7 minutes. Discard decisions rose from 35 to 103. The lower pooled median describes time per decision. Total game time reflects how many decisions the policy generated and when the game ended.

Three seed pairs per model give descriptive results and leave substantial uncertainty about general playing strength.
