# Catan KV cache benchmark

Both models played seed 42 on Apple Metal through WebLLM 0.2.87, with thinking enabled and the same Catanatron opponents. The new runs stopped at the 60-player-turn cap. The historical comparison uses completed decisions with an input turn below 60 from the earlier two-pass runs. Times cover model inference, including any fallback, and exclude model loading.

| Model | Protocol | Decisions | Median decision | P95 | Total inference | Median processed input tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-1.7B | Historical two-pass | 16 | 14.81 s | 24.43 s | 263.2 s | 4,493 |
| Qwen3-1.7B | Rolling KV | 25 | 4.87 s | 21.45 s | 234.8 s | 275 |
| Qwen3.5-2B | Historical two-pass | 28 | 24.55 s | 25.88 s | 641.9 s | 4,641 |
| Qwen3.5-2B | Rolling KV | 25 | 8.43 s | 22.19 s | 259.4 s | 254 |

Qwen3-1.7B processed 2,520 input tokens at the first decision and a median of 274 on the 24 continuation requests. Qwen3.5-2B processed 2,584 input tokens at the first decision and a median of 254 on the 23 continuation requests. Qwen3.5 also rebuilt from one full snapshot near the context limit, and then continued from that checkpoint. The continued-request input counts are for the initial generation only. The table includes any separate fallback input.

The same model made a separate constrained choice after 8 cutoffs for Qwen3-1.7B and 4 for Qwen3.5-2B. Those decisions took a median of 19.70 s and 20.83 s, respectively. All 50 final actions were accepted by Catanatron. Qwen3-1.7B reached 2 VP and Qwen3.5 reached 3 VP at the cap.

The benchmark measures the combined effect of cache reuse, the compact state updates, and generating the reasoning and action in one response. The shorter protocol also generated fewer output tokens. The games diverged in their actions and decision counts, and the Chromium version changed from 156 to 158 between runs. The timing comparison cannot attribute the full improvement to caching alone or establish a change in playing strength.

Run IDs are recorded in the original local browser reports.
