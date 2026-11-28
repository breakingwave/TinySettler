# Catan Duel

A browser-only, two-player Catan game against the final procedural self-play PPO checkpoint (update 1,900). Play the [hosted demo](https://tinysettler-duel.aarchebasov.chatgpt.site/) or follow the local export instructions below. After exporting, serve the site and open http://127.0.0.1:4197/.

```sh
npm run duel
```

Each new game shuffles the standard terrain and harbor bags and places number tokens in the official BASE spiral, skipping the desert. The browser stores the generated island and action history so reloading resumes the match. Earlier saves recover their original island when the optional local `dist/game/legacy-layouts.bin` from the initial demo is available. Resource hands are open. Opponent development cards stay hidden until relevant to play.

Dice roll automatically by default. When ending the turn is the only post-roll move, the game passes. Players can enable a pause before rolling when they hold a playable development card. On a seven, the human selects quantities for each resource and confirms the whole discard at once.

The final actor trained on 243,200 distinct self-play boards. On 5,000 held-out boards, it won 6,933 of 10,000 games against depth-two AlphaBeta and 6,747 of 10,000 against depth-three AlphaBeta.

All legal actions, transitions and the normalized observation come from the evaluated native simulator, compiled to WebAssembly. The actor uses the original float32 weights and selects the highest-scoring legal action. The exported site works without Python or a model service when hosted. Match progress is stored in this browser.

## Reproduce from the training workspace

Install the [research environment](../../rl_research/README.md), Node.js, and Zig 0.14.1. Put the original `selfplay-final.pt` beside its [training receipt](../../rl_research/results/selfplay-mac-60pct-20261119T1435Z/training-complete.json), then run the exporter from the repository root. The browser loads the generated files from `dist/game/`. The exporter uses the native board schema and checks the final checkpoint digest before exporting.

```sh
.venv-mac-collection/bin/python sites/settler-duel/build-tools/export.py --zig /path/to/zig
.venv-mac-collection/bin/python sites/settler-duel/build-tools/verify.py
```

The comparison generates 1,200 distinct layouts and reconstructs eight of them independently with Catanatron. Across complete games it checks board bytes, observations, legal actions, the original PyTorch actor’s greedy choices and the winner. The training receipt, evaluation results and weights are under `rl_research/results/selfplay-mac-60pct-20261119T1435Z/`.
