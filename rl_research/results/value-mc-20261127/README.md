# Value predictions versus Monte Carlo returns

![Held-out predictions and Monte Carlo returns](value-vs-mc.png)

## Held-out performance

We chose each checkpoint by minimizing mean squared error on separate selection boards. The Brier score measures squared error against each binary terminal outcome. MC RMSE and Pearson correlation compare the prediction with the mean of 16 independently seeded continuations of the same position.

| Continuation policy | Prediction target | Selection winner | Test positions | MC RMSE | Pearson r | Brier |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Greedy 1900 in both seats | Win probability | Procedural PPO 16240 | 469 | 0.176 | 0.861 | 0.1624 |
| Greedy self-060 in all four seats | Win probability | Self-play 120 min | 466 | 0.172 | 0.766 | 0.1557 |
| Sampled dense 180-min PPO in all four seats | Remaining dense return | Dense PPO 180 min | 467 | 1.424 reward units | 0.947 | — |
| Greedy self-060 in all four seats | Remaining dense return | Dense PPO 150 min | 466 | 1.517 reward units | 0.947 | — |

The constant 50% and 25% win forecasts scored 0.2500 and 0.1967 Brier on the two test panels. The deployed 1v1 PPO 1900 scored 0.1612, and four-player self-060 scored 0.1566. The paired 95% board-bootstrap intervals for the selection winner’s Brier minus the deployed head’s Brier were [−0.0010, +0.0035] and [−0.0029, +0.0011], respectively. Both comparisons leave the relative ordering uncertain.

The win heads discriminate most strongly within late positions. Setup, middle and late correlations were 0.05, 0.90 and 0.95 in 1v1, and 0.12, 0.81 and 0.84 in four-player. These are correlations across board states before the focal player's action. Opening move selection requires comparing candidate actions from the same position.

The dense 180-min head predicted a mean of −6.26 reward units against an observed −6.36 on its own policy. Across those positions, a constant estimate fitted on selection boards had RMSE 4.43 against the 16-rollout means. The 180-min head transferred to greedy self-060 with MC RMSE 1.54, close to the 150-min selection winner's 1.52.

## Protocol

- The candidate set contains 365 two-player win-probability checkpoints from the fixed-board PPO, procedural BC/PPO and self-play runs, 17 four-player win-probability checkpoints, and nine four-player turn/point/win checkpoints. Policies stayed fixed while all candidate heads scored the same observations.
- Each behavior policy received 240 selection and 480 test layouts from new seed namespaces. All 2,160 layout fingerprints were distinct. We checked the duel layouts against the procedural and self-play registries, and four-player layouts against the four-player board and trade registries.
- One position per layout. The focal seat rotates within each phase. The target is the first genuine focal choice in setup, or after the public leader reaches a board-assigned threshold of 3–5 VP or 6–8 VP. Games that finished before that choice produced no root. Selection/test exclusions were 5/11 for duel, 6/14 for greedy four-player, and 5/13 for dense four-player.
- Each branch starts from the focal observation, samples compatible hidden development cards and deck order using the repo's belief sampler, and draws fresh dice and thefts. Four-player games expose resource hands and use the frozen PPO trade head at every seat. The sampled dense policy also uses an independent action stream per branch. All 33,696 continuations reached a winner. The two greedy four-player metrics reuse the same outcomes.
- Win heads use the sigmoid of the scalar logit. Dense heads use 20 times the raw scalar. Their target sums the focal player's remaining turn charges, half the net change in total VP, and five for winning, with no discount. Turn-charge timing matches the training loop, including the current turn when its charge is still pending.
- The setup samples precede the focal player's first placement. These panels measure the value of continuing with the stated policies. LLM-controlled continuations and action ranking would require separate measurements.

## Earlier 1v1 critic against AlphaBeta

The depth-conditioned action critic was trained for a different matchup. For PPO 9962's greedy action, its archived Brier scores were 0.1714 against depth two and 0.1844 against depth three, versus 0.1906 and 0.1972 for 9962’s original state-value head. Each depth used 1,000 roots and 32 terminal continuations for the actor's action. Using the fitted critic to select moves dropped the equal-depth full-game win rate from 62.62% to 29.71%. [Original benchmark](../critic8-20261118T045030Z/report.md)

## Reproduction and data

Run the commands from the repository root. The plotting script requires NumPy and Matplotlib. The rollout script uses the project’s training environment.

```sh
.venv-mac-collection/bin/python -m rl_research.value_mc duel --workers 4
.venv-mac-collection/bin/python -m rl_research.value_mc four --workers 4
.venv-mac-collection/bin/python -m rl_research.value_mc dense --workers 4
python -m rl_research.plot_value_mc
```

[Metrics, checkpoint hashes, selection rankings and phase breakdowns](metrics.json)
