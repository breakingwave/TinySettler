# Mac planning critic

Frozen greedy PPO actor 9962. Native CPU search used two conditional hidden worlds at each opponent decision. The eight-hour budget included all setup, pilots, labeling, fitting and final evaluation. Timed wall time was 5.11 hours through computation of the results. Pre-clock setup was 0 seconds. Final evaluation took 29.5 minutes.

W&B run [2410194c0ef04769](https://forge.coreweave.com/wandb/aarche-carnegie-mellon-university/tinysettler-bc/runs/2410194c0ef04769). The original run directory contains per-game outcomes, per-root continuations, and the selected checkpoint.

## Full games

Rates are percentages. Paired gains are percentage points. Brackets give 95% whole-board bootstrap intervals.

| Opponent | Matched scenarios | Greedy raw | Selected raw | Greedy adjusted | Selected adjusted | Raw gain | Adjusted gain | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | 10000 | 64.80 [63.69, 65.90] | 29.51 [28.32, 30.69] | 64.75 [63.69, 65.81] | 29.36 [28.24, 30.52] | -35.29 [-36.54, -34.06] | -35.39 [-36.61, -34.19] | board value only |
| 3 | 10000 | 60.43 [59.29, 61.57] | 29.90 [28.76, 31.06] | 60.41 [59.32, 61.50] | 29.88 [28.79, 30.97] | -30.53 [-31.93, -29.07] | -30.53 [-31.88, -29.18] | board value only |
| 5 | 256 | 55.08 [48.44, 61.72] | 15.23 [10.94, 19.53] | 52.39 [46.67, 58.06] | 14.81 [10.74, 18.94] | -39.84 [-47.27, -32.80] | -37.57 [-44.14, -31.08] | greedy actor |
| Equal depths 2 and 3 | — | 62.62 [61.75, 63.50] | 29.71 [28.81, 30.60] | 62.58 [61.74, 63.42] | 29.62 [28.75, 30.50] | -32.91 [-33.88, -31.92] | -32.96 [-33.92, -32.01] | — |
| Depth 5 using depth-3 head | 256 | 55.08 [48.44, 61.72] | 28.52 [23.44, 33.98] | 52.39 [46.67, 58.06] | 27.65 [22.50, 32.94] | -26.56 [-33.59, -19.92] | -24.74 [-31.33, -18.33] | Exploratory transfer |

## Value prediction

Brier and log loss use raw binary terminal wins after the greedy move. The phase baseline uses rates fitted on separate development roots. Calibration bins and paired improvement intervals are in the full metrics file.

| Depth | Phase | Roots | Brier, new / old / phase | Log loss, new / old / phase | New mean prediction / observed | New calibration error |
|---|---|---:|---|---|---|---:|
| 2 | all | 1000 | 0.1714 / 0.1906 / 0.2224 | 0.5091 / 0.5525 / 0.6370 | 67.07 / 66.58 | 3.57 |
| 2 | opening | 334 | 0.2234 / 0.2419 / 0.2275 | 0.6396 / 0.6768 / 0.6475 | 67.13 / 65.08 | 4.96 |
| 2 | early | 333 | 0.1854 / 0.2199 / 0.2177 | 0.5516 / 0.6296 / 0.6270 | 66.90 / 67.98 | 3.26 |
| 2 | late | 333 | 0.1051 / 0.1098 / 0.2222 | 0.3358 / 0.3508 / 0.6364 | 67.18 / 66.69 | 2.98 |
| 3 | all | 1000 | 0.1844 / 0.1972 / 0.2354 | 0.5395 / 0.5669 / 0.6636 | 61.07 / 62.07 | 3.57 |
| 3 | opening | 334 | 0.2355 / 0.2471 / 0.2387 | 0.6641 / 0.6875 / 0.6703 | 59.64 / 60.64 | 4.50 |
| 3 | early | 333 | 0.2077 / 0.2303 / 0.2292 | 0.6044 / 0.6532 / 0.6510 | 62.88 / 64.53 | 4.69 |
| 3 | late | 333 | 0.1098 / 0.1140 / 0.2383 | 0.3496 / 0.3597 / 0.6695 | 60.69 / 61.04 | 3.29 |
| 5 | all | 90 | 0.2065 / 0.2059 / 0.2393 | 0.5882 / 0.5869 / 0.6715 | 54.07 / 62.22 | 9.44 |
| 5 | opening | 30 | 0.2690 / 0.2533 / 0.2446 | 0.7369 / 0.7018 / 0.6824 | 47.09 / 57.50 | 13.87 |
| 5 | early | 30 | 0.2257 / 0.2423 / 0.2404 | 0.6413 / 0.6819 / 0.6739 | 53.66 / 65.00 | 12.50 |
| 5 | late | 30 | 0.1248 / 0.1220 / 0.2328 | 0.3863 / 0.3770 / 0.6584 | 61.45 / 64.17 | 6.32 |

## Single-decision ranking

Each distinct recommendation received 32 matched terminal continuations. Depth 2 reused the previously reported archived decision panel and its independent outcome seeds. Depths 3 and 5 used fresh source games. Depth-2 lookahead latency is the archived measurement. New action-score times include candidate ranking and the value pass. The complete root files include candidate scores, actions, seeds by manifest reference, and every terminal outcome.

| Depth | Phase | Selector | Gain, pp [95% interval] | Override, % | Gain on overrides, pp | Median / p95 decision time, ms |
|---|---|---|---:|---:|---:|---:|
| 2 | all | actor | 0.00 [0.00, 0.00] | 0.00 | — | 0.2699 / 0.4525 |
| 2 | all | lookahead | -1.26 [-1.84, -0.70] | 55.10 | -2.28 | 6.4771 / 27.2867 |
| 2 | all | critic | -0.20 [-0.60, 0.19] | 38.10 | -0.53 | 0.4422 / 0.7239 |
| 2 | opening | actor | 0.00 [0.00, 0.00] | 0.00 | — | 0.2687 / 0.4166 |
| 2 | opening | lookahead | -2.94 [-4.40, -1.54] | 50.30 | -5.84 | 2.5566 / 21.7385 |
| 2 | opening | critic | 0.18 [-0.68, 1.05] | 35.63 | 0.50 | 0.4367 / 0.6939 |
| 2 | early | actor | 0.00 [0.00, 0.00] | 0.00 | — | 0.2714 / 0.4614 |
| 2 | early | lookahead | -0.73 [-1.45, -0.02] | 55.86 | -1.31 | 9.4808 / 28.7030 |
| 2 | early | critic | -0.80 [-1.51, -0.12] | 45.05 | -1.77 | 0.4477 / 0.7270 |
| 2 | late | actor | 0.00 [0.00, 0.00] | 0.00 | — | 0.2713 / 0.4733 |
| 2 | late | lookahead | -0.09 [-0.60, 0.42] | 59.16 | -0.16 | 6.5422 / 30.7463 |
| 2 | late | critic | 0.01 [-0.38, 0.40] | 33.63 | 0.03 | 0.4424 / 0.7431 |
| 3 | all | actor | 0.00 [0.00, 0.00] | 0.00 | — | 0.1362 / 0.2670 |
| 3 | all | lookahead | -1.13 [-1.73, -0.57] | 57.50 | -1.97 | 8.2600 / 82.4461 |
| 3 | all | critic | -0.70 [-1.22, -0.19] | 47.00 | -1.50 | 0.2965 / 0.4835 |
| 3 | opening | actor | 0.00 [0.00, 0.00] | 0.00 | — | 0.1492 / 0.2992 |
| 3 | opening | lookahead | -3.29 [-4.71, -1.94] | 52.69 | -6.25 | 2.1858 / 73.1143 |
| 3 | opening | critic | -1.22 [-2.31, -0.11] | 44.91 | -2.71 | 0.3099 / 0.5115 |
| 3 | early | actor | 0.00 [0.00, 0.00] | 0.00 | — | 0.1303 / 0.1934 |
| 3 | early | lookahead | -0.20 [-1.03, 0.63] | 59.76 | -0.33 | 11.2193 / 46.9579 |
| 3 | early | critic | -0.65 [-1.49, 0.19] | 57.66 | -1.12 | 0.2875 / 0.4111 |
| 3 | late | actor | 0.00 [0.00, 0.00] | 0.00 | — | 0.1331 / 0.2371 |
| 3 | late | lookahead | 0.10 [-0.51, 0.71] | 60.06 | 0.17 | 14.2206 / 154.5009 |
| 3 | late | critic | -0.24 [-0.92, 0.41] | 38.44 | -0.63 | 0.2913 / 0.4625 |
| 5 | all | actor | 0.00 [0.00, 0.00] | 0.00 | — | 0.1690 / 0.3564 |
| 5 | all | lookahead | -0.94 [-2.60, 0.56] | 51.11 | -1.83 | 77.6504 / 3260.2155 |
| 5 | all | critic | -3.33 [-5.38, -1.53] | 53.33 | -6.25 | 1.0148 / 1.4862 |
| 5 | opening | actor | 0.00 [0.00, 0.00] | 0.00 | — | 0.1860 / 0.5384 |
| 5 | opening | lookahead | -2.71 [-6.88, 0.42] | 46.67 | -5.80 | 2.4617 / 2703.1459 |
| 5 | opening | critic | -5.21 [-10.31, -0.94] | 63.33 | -8.22 | 1.0359 / 1.5358 |
| 5 | early | actor | 0.00 [0.00, 0.00] | 0.00 | — | 0.1540 / 0.2546 |
| 5 | early | lookahead | 0.52 [-1.67, 2.92] | 60.00 | 0.87 | 206.2100 / 760.9977 |
| 5 | early | critic | -3.02 [-6.04, -0.21] | 60.00 | -5.03 | 0.9870 / 1.3076 |
| 5 | late | actor | 0.00 [0.00, 0.00] | 0.00 | — | 0.1783 / 0.3325 |
| 5 | late | lookahead | -0.62 [-1.98, 0.62] | 46.67 | -1.34 | 45.1314 / 4168.9706 |
| 5 | late | critic | -1.77 [-3.33, -0.31] | 36.67 | -4.83 | 0.9911 / 1.3741 |

## Production luck

Coefficients came from separate greedy development games. Expected production and realized-minus-expected residuals remain available for both seats and all five resources on every game row. The adjustment is unclipped.

| Depth | Development games | Coefficient | Mean luck, greedy / selected | Expected production advantage, greedy / selected | Adjusted/raw SE, greedy / selected / gain |
|---|---:|---:|---:|---:|---:|
| 2 | 1000 | 0.014511 | 0.034 / 0.104 | 6.423 / -12.134 | 0.955 / 0.962 / 0.974 |
| 3 | 1000 | 0.014473 | 0.011 / 0.013 | 13.420 / -4.704 | 0.943 / 0.964 / 0.958 |
| 5 | 256 | 0.017557 | 1.533 / 0.240 | 5.225 / -15.986 | 0.875 / 0.956 / 0.900 |

## Collection and selection

Selected head with override margin 0.02 after 5,636 primary updates. Both variants received the same raw labels and minibatches after the fork. Primary SHA-256 is `062aa5a2b7c26a1e8c830a2c77689a616827d1e61f066e697011307cfe92528f`. The depth-5 arm is exploratory. Each deployment verdict uses the predeclared raw paired interval and, where applicable, held-out value comparisons.

| Depth | Train roots | Train continuations | Dev roots | Test roots | Newly simulated / total scored test continuations | Fewer than four candidates | Scheduled / completed / failed pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 80,040 | 2,427,976 | 1500 | 1000 | 7,744 / 58,208 | 366 | 10000 / 10000 / 0 |
| 3 | 80,040 | 2,433,328 | 1500 | 1000 | 60,320 / 60,320 | 363 | 10000 / 10000 / 0 |
| 5 | 1,000 | 27,768 | 180 | 90 | 6,336 / 6,336 | 30 | 256 / 256 / 0 |

The pilot used ten workers. The production pool changed to 8 single-threaded workers at minute 24.4 at the user's request. The original coverage and seed lock remained in force.

Outside-top-four training support spanned 11,836 depth-2 roots and 12,022 depth-3 roots. The evaluation candidates always used the actor-ranked top four or all legal actions when fewer were available.

## Timing and replay

The timing pilot projected 38.1 minutes for final evaluation including a 25% margin. Its matched-scenario rates were 9,552/min at depth 2, 6,312/min at depth 3, 100/min at depth 5. The pilot files contain completion counts, phase-specific throughput and search latencies. The board-level bootstrap used 5,000 resamples shared across arms and primary depths.

The reproduction commands use the original clock and run ID for resumption. The scoring example returns the learner's greedy value and deltas for each candidate. For unknown opponent depth, call the scorer separately for each supported depth.
