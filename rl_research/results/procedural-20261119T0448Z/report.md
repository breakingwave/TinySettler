# Fresh-layout BC and PPO

Native CPU on this Mac, 10 single-threaded simulation workers, training seed 2026111901. Both exact opponents sampled two hidden worlds per search. The greedy actor selected all evaluation moves.

[W&B run](https://forge.coreweave.com/wandb/aarche-carnegie-mellon-university/tinysettler-bc/runs/c9f6f9f986524344)

## Final gameplay

Percentages and percentage-point differences include 95% whole-board bootstrap intervals over 5,000 resamples. Each row compares the three policies on identical layout, seat, deck, dice, theft and opponent-planning streams.

|Depth|Measure|BC|PPO|9962|PPO minus BC|PPO minus 9962|
|---:|---|---:|---:|---:|---:|---:|
|2|raw|35.74 [34.79, 36.67]|59.76 [58.75, 60.75]|52.91 [51.90, 53.93]|24.02 [22.86, 25.18]|6.85 [5.66, 8.00]|
|2|adjusted|35.81 [34.91, 36.70]|59.60 [58.70, 60.51]|53.06 [52.12, 54.01]|23.78 [22.70, 24.89]|6.54 [5.39, 7.64]|
|3|raw|34.54 [33.60, 35.47]|58.07 [57.12, 59.07]|50.65 [49.64, 51.67]|23.53 [22.41, 24.70]|7.42 [6.25, 8.60]|
|3|adjusted|34.71 [33.80, 35.62]|57.97 [57.05, 58.91]|51.15 [50.23, 52.11]|23.25 [22.18, 24.37]|6.81 [5.69, 7.94]|

The adjusted mean uses the fixed development coefficient for each opponent and the gross production residual from the learner's perspective. The estimator preserves the observed win labels. Ratios below one indicate a smaller bootstrap standard error.

|Depth|Luck coefficient|BC SE ratio|PPO SE ratio|9962 SE ratio|PPO minus BC SE ratio|PPO minus 9962 SE ratio|
|---:|---:|---:|---:|---:|---:|---:|
|2|0.014900|0.950|0.928|0.935|0.946|0.954|
|3|0.015872|0.956|0.944|0.930|0.955|0.956|

|Depth|PPO beat heuristic|PPO improved over BC|PPO beat 9962|Complete paired boards|Failed matched scenarios|
|---:|---|---|---|---:|---:|
|2|yes|yes|yes|5,000|0|
|3|yes|yes|yes|5,000|0|

The heuristic decision requires the raw PPO lower bound to exceed 50%. Each improvement requires the raw paired lower bound to exceed zero. The intervals describe evaluation uncertainty for these checkpoints from one training seed.

## Checkpoints and compute

BC selected update 20,000 of 20,000 using teacher validation. It trained on 10,000 terminal games and 963,972 genuine choice labels, with 0 failed games. The separate 256-game teacher panel had 24,846 labels. Held-out excess CE was 0.5059, tied-best agreement was 84.32%, and value Brier was 0.2834.

BC used uniform shuffled rows from complete verified teacher shards, exact uniform tied-best targets and terminal labels from the acting seat. Adam used a learning rate of 0.0003, 1,024 examples per step, unit value weight and unit gradient clipping.

PPO initialized from the selected BC, retained its frozen KL reference, reset the value head and used the four-iteration value warmup. Each complete batch had 48 depth-2 and 16 depth-3 games, balanced by seat. The selected iteration was 29,210 of 29,210. Its large development win rates were 64.06% at depth 2 and 59.38% at depth 3. Across training it completed 1,869,440 games, 96,528,602 learner decisions and 1,174,848 accepted optimizer steps. It attempted 1,174,848 steps and rolled back 0 epochs. There were 0 failed PPO games.

|Policy|Checkpoint|SHA-256|
|---|---|---|
|BC|selected-bc.pt|`e9322b57fee793bb5399c4c7127b3954d150905f033dda73c6c1c0c9761cee15`|
|PPO|selected-ppo.pt|`b6f45034be5c29d8b0cf2fe775cf8b373284f3f952acb3fa66614b1f0e49c641`|
|PPO final iterate|ppo-029210.pt|`b6f45034be5c29d8b0cf2fe775cf8b373284f3f952acb3fa66614b1f0e49c641`|
|Frozen 9962|ppo-000009962.pt.gz|`f48681120ef4af36267b6a960b3220b3177ec8775b3d3f06d1f572b13406ccb3`|

## Layouts and timing

|Split|Unique layouts|
|---|---:|
|bc|10,000|
|final|5,000|
|historical|1,000|
|legacy-pilot|128|
|luck|500|
|monitor|64|
|parity|2|
|pilot-bc|96|
|pilot-eval|64|
|pilot-ppo|192|
|ppo|1,869,440|
|restart|1,088|
|selection|256|
|teacher-dev|256|

Every pairwise fingerprint overlap was zero. The code rebuilt 1,088 layouts across disjoint worker pools. PPO had 0 gaps in its committed episode indices. All three final policies faced the same unseen layouts.

Preparation took 5.4 minutes. From pilot start to analysis the experiment took 6.812 hours. Final evaluation and aggregation took 4.20 minutes for 60,000 terminal games. The pilot locked 5,000 boards, both seats and both depths, reserving 10.74 minutes with a 25% timing margin and five minutes for reporting.

The pilot measured 9,848 map fingerprints/s, 26,019 teacher labels/s and 3,878 mixed PPO learner decisions/s including optimization. Three-arm matched scenarios/minute were 4,789 and 3,995 at depths 2 and 3. Production PPO averaged 4,361 learner decisions/s over 6.15 hours, including development checks. Per-arm attempted, completed and failed game counts are in results.json.

## Greedy-policy value prediction

Each model predicts the eventual outcome on its own greedy trajectories. Each reached phase contributes its first genuine learner observation. The phase/depth baselines were fitted per policy on disjoint development games before opening final outcomes. ECE uses ten equal-width probability bins. Full calibration bin counts, mean predictions and observed frequencies are in results.json.

|Depth|Policy|Phase|Games|Brier|Baseline Brier|Log loss|Baseline log loss|ECE|
|---:|---|---|---:|---:|---:|---:|---:|---:|
|2|bc|opening|10,000|0.3231|0.2310|1.0039|0.6548|0.2574|
|2|bc|early|10,000|0.3653|0.2310|1.5677|0.6548|0.3348|
|2|bc|late|9,870|0.1723|0.2323|0.9811|0.6574|0.1570|
|2|ppo|opening|10,000|0.2443|0.2423|0.6816|0.6779|0.0569|
|2|ppo|early|10,000|0.2315|0.2423|0.6551|0.6779|0.0510|
|2|ppo|late|9,898|0.0966|0.2421|0.3115|0.6775|0.0184|
|2|9962|opening|10,000|0.2561|0.2498|0.7060|0.6928|0.0659|
|2|9962|early|10,000|0.2548|0.2498|0.7058|0.6928|0.1004|
|2|9962|late|9,887|0.1080|0.2497|0.3426|0.6926|0.0642|
|3|bc|opening|10,000|0.3202|0.2280|0.9998|0.6486|0.2585|
|3|bc|early|9,999|0.3602|0.2280|1.5524|0.6486|0.3310|
|3|bc|late|9,333|0.1965|0.2344|1.1937|0.6616|0.1851|
|3|ppo|opening|10,000|0.2454|0.2437|0.6839|0.6804|0.0388|
|3|ppo|early|9,998|0.2341|0.2436|0.6605|0.6804|0.0417|
|3|ppo|late|9,548|0.0968|0.2395|0.3131|0.6720|0.0133|
|3|9962|opening|10,000|0.2557|0.2511|0.7052|0.6955|0.0598|
|3|9962|early|9,999|0.2544|0.2511|0.7050|0.6954|0.0867|
|3|9962|late|9,446|0.1041|0.2503|0.3366|0.6938|0.0297|

## CPU utilization

Across 727 sampled PPO intervals, the experiment averaged 3.64 CPU cores and 30.3% of host CPU capacity. Total system utilization averaged 47.5%.

BC reached its 10,000-game and 20,000-update targets early. PPO began after the selected BC parent and luck coefficients were frozen and used the remaining time until the original selection cutoff.

Fresh workers replayed all 10,000 BC training games and 256 teacher-validation games from their procedural seeds. Observations, legal actions, complete score vectors, selected moves and winners agreed throughout.
