# Four-turn GRPO evening results

Training stopped at **checkpoint-00020** at 8:36 PM Eastern on November 26. Its adapter and optimizer are saved. The 7 p.m. evaluation used the immutable **checkpoint-00018** and finished at 8:06 PM while training continued. The total posted Modal cost was **$72.97** of the $100 budget.

## Held-out play

| Policy | Terminal wins | Mean victory points | Completed trades |
| --- | ---: | ---: | ---: |
| SFT parent | 2/50 (4%) | 5.88 | 606 |
| GRPO checkpoint 18 | 3/50 (6%) | 6.08 | 572 |

The paired gain was **+2 percentage points**, with a 95% board-bootstrap interval of **-6 to +12 points**. GRPO alone won on 3 boards and SFT alone won on 2. The exact two-sided paired test gives \(p=1.00\). All 100 games reached terminal and passed replay verification. Both policies faced three frozen PPO traders on each of the same 50 unseen boards, with identical learner seat, PPO opening and seed. The four learner seats appeared 13, 12, 12 and 13 times. Both policies saw all resource hands.

GRPO finished with more victory points than SFT on 22 boards, fewer on 16, and the same on 12. Across held-out decisions, median total generated tokens were 260 for GRPO and 235 for SFT, including reasoning, tool requests and final actions. They used 1.33 and 1.17 tools per decision, respectively.

## How much the policy learned

The trainer made **20 optimizer updates** on 160 unique decision roots from 121 board layouts. It generated 640 four-turn branches, 12,469 Qwen decisions and 4,071,879 training tokens. It played 15,456 PPO endings. Another 157 branches reached terminal before a PPO ending was needed.

Frozen PPO was separately replayed from each training root on the same sampled hidden world, dice stream and 32 ending seeds. Across the last five updates (16–20), Qwen averaged **24.1%** win reward versus PPO’s **29.9%**. The slope of that gap was **+3.14 points per update** (95% layout-bootstrap interval +0.01 to +6.36). Over all 20 updates the slope was **-0.16 points per update** (95% interval -0.82 to +0.46). These rewards describe the policy generating each update. Each update used new positions. The held-out games are the direct SFT comparison.

Search-selected roots gave different rewards across branches on **74/80** positions, versus **52/80** ordinary positions. Their mean best-to-worst branch reward spreads were **40.7** and **21.0** percentage points. These spreads include rollout noise. The two sets also differed in difficulty. Frozen PPO’s mean win reward was 44.9% on search-selected roots and 27.0% on ordinary roots. Across both sets, 34 roots gave all four branches identical rewards and therefore zero reward advantage. Of those, 26 were all losses and 8 were all wins.

## Training profile

| Phase | Hours | Share of measured update time | Mean A100 busy | Mean GPU power |
| --- | ---: | ---: | ---: | ---: |
| Generate four Qwen turns and score PPO endings | 15.27 | 78.5% | 18.1% | 86 W |
| Fit the adapter | 4.10 | 21.1% | 93.8% | 359 W |
| Save and other update overhead | 0.07 | 0.4% | 0.0% | 79 W |

The 20 updates took 19.45 hours. Mean duration was 58.3 minutes, with a range of 42.0–87.7. End-to-end throughput was 58.2 training tokens per second and 641 learner decisions per hour. Training cost averaged $3.06 per committed update.

Inference averaged **3.86 pending requests** for 24 vLLM sequence slots. The queue was empty for 10.1% of rollout time and reached capacity for 0.8%. Across 4,666 W&B device samples at a median 15-second interval, the A100 was busy 33.9% overall. Peak GPU memory allocation was 40.7 GiB. The phase boundaries use commit timestamps and the trainer’s phase durations.

After the last Qwen branch finished, the remaining PPO endings and bookkeeping took a median 6.5 seconds across 20 fully timestamped updates. The scheduler submitted endings as each branch finished, allowing them to run alongside generation. This tail measures only unoverlapped work. CPU planning inside the rollout and individual decoding kernels were not timed separately.

## GRPO stability

| Metric | First | Last | Observed range |
| --- | ---: | ---: | ---: |
| Sampled KL to frozen SFT, nats | 0.00125 | 0.00230 | 0.00125–0.00230 |
| Gradient norm before clipping | 0.0333 | 0.0139 | 0.0080–0.0456 |
| Mean absolute behavior log-probability error, checked segment | 0.0147 | 0.0222 | 0.0105–0.0429 |

All committed losses and gradient norms were finite. No update reached the gradient clipping threshold of 1.0. The behavior log-probability check covered the first packed segment per update, with an acceptance threshold of 0.08. KL was measured on the sampler’s recorded token support before the optimizer step. The token-level PPO ratio clipping fraction was not saved. Per-update median reasoning length ranged from 192 to 239 tokens, and the per-update 95th percentile ranged from 522 to 566.

Direct comparison of the saved weights confirmed that 392 of 392 adapter tensors changed from SFT. The relative L2 change was 0.147% from SFT to the final checkpoint and 0.013% from the evaluated checkpoint to the final checkpoint.

The 20 saved rollout archives matched the optimizer’s token and decision counts. Across all decisions, median reasoning was 212 tokens and the 95th percentile was 542. At 117/160 roots, the four branches sampled at least two different first moves. Token-weighted entropy on non-final response rounds was 0.584 nats in the first five updates and 0.565 in the last five. These windows used different roots.

The setup used synchronous flat GRPO, a learning rate of \(3 \times 10^{-6}\), a reference KL coefficient of 0.02 and a clipping ratio parameter of 0.2. Four branches shared one starting position. Credit was centered within each group and spread across the sampled tokens of the four-turn trajectory. The run provides 160 group comparisons for about 4.07 million trained tokens.

## Cost and artifacts

| Modal work | Posted cost |
| --- | ---: |
| Original GPU pilots | $5.73 |
| Production training | $61.12 |
| Paused SFT evaluation | $0.54 |
| Evening paired evaluation services | $5.58 |
| Total | **$72.97** |

[W&B run](https://forge.coreweave.com/wandb/aarche-carnegie-mellon-university/tinysettler-llm/runs/four-turn-grpo-a100-20261126) · [Training figure](run-profile.png) · [Profile measurements](profile.json)
