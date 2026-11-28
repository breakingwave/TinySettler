# Qwen3-1.7B Catan SFT

Both stages use the 100-board release, pinned Qwen3-1.7B weights, BF16, rank-16 LoRA, and the existing assistant-only loss masks. They log to [tinysettler-llm](https://forge.coreweave.com/wandb/aarche-carnegie-mellon-university/tinysettler-llm/workspace). Only the training and validation files are packaged.

## 1. Modal pilot

Run the bounded pilot on the same GPU and training image as the full epoch.

```sh
modal run rl_research/catan_sft/qwen3_modal.py --pilot
```

The launcher prints its run ID. Retrieve the result with `modal volume get tinysettler-qwen3-sft-checkpoints RUN_ID/result.json ./qwen3-modal-pilot.json`. The pilot trains on 256 replies and evaluates 32. W&B records loss, throughput and peak memory. The returned report also gives the evaluation time and token count.

### Alternative Colab pilot

Open the [Qwen3 pilot notebook](qwen3_colab.ipynb) in Colab, select an A100, and grant the notebook access to the Colab secret `WANDB_API_KEY`. Run the cells and select `rl_research/results/qwen3-sft-prep/qwen3-colab-input.zip` at the upload prompt. The pilot uses 256 training replies and 32 validation replies, including the longest in each split. Download `qwen3-colab-pilot.json`, then disconnect and delete the runtime.

The report includes validation loss, non-padding training tokens per second, peak allocated GPU memory, and the W&B run URL. Dividing 32,257,762 by the measured tokens per second gives a training-only estimate in seconds on the pilot hardware. Modal validation, checkpointing and startup add time.

## 2. Modal training

From the repository root, pass the downloaded report to the launcher.

```sh
modal run --detach rl_research/catan_sft/qwen3_modal.py --pilot-report ./qwen3-modal-pilot.json
```

The launcher checks the pilot result, reads your W&B credential from the environment or local W&B login, and injects it as a per-run Modal secret. It starts from the original model weights and trains for one epoch on all 9,883 training replies. Both stages use the same training seed and hyperparameters. The Modal job requests one A100 80 GB, two CPU cores, and 32 GiB of host RAM. It logs training loss and learning rate every 10 optimizer steps, evaluates every 300 steps and at completion, and saves resumable checkpoints every 100 steps. The final adapter and report persist on the named Modal Volume. To resume an interrupted job, use the same pilot report after the original job has stopped.

The launcher prints the run ID. Use it to retrieve the final adapter and report.

```sh
modal volume get tinysettler-qwen3-sft-checkpoints RUN_ID/adapter ./qwen3-catan-adapter
modal volume get tinysettler-qwen3-sft-checkpoints RUN_ID/result.json ./qwen3-catan-result.json
```
