"""Collect complete 1v1 games under one version and commit one plain PPO update."""
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from rl_research.procedural.protocol import digest
from rl_research.qwen_trade_rl.sampling import Engine
from rl_research.t4_backend.backend import source
from . import dense as d, ppo, rollout

HOURLY_USD = 3.131424
STAGE_LIMIT = {"calibration": 6, "training": 64}


def recipe(setup):
    return dict(model=d.MODEL, revision=d.REVISION, parent=d.PARENT_SHA, opponent=d.duel.ACTOR_SHA,
                dense_head=setup["dense_head"], reward=d.REWARD_ID, native=setup["native"],
                panels=digest(setup["panels"]), rules=d.duel.digest(setup["rules"]),
                tools=digest(d.TOOLS), guide=d.duel.digest(d.GUIDE), critic="trainable copy of frozen dense head",
                actor_lr=3e-6, critic_lr=1e-3, gamma=1, gae_lambda=.95, clip=.2, epochs=2,
                minibatches=4, temperature=.6, top_k=20, top_p=.95, thinking_budget=512)


def latest(folder, contract):
    entries = sorted(Path(folder).glob("checkpoint-[0-9][0-9][0-9][0-9]"))
    for n, path in enumerate(entries, 1):
        rec = d.duel.read(path/"receipt.json")
        if (rec["version"], rec["contract"]) != (n, contract):
            raise ValueError("Policy checkpoint chain differs from current run")
    if entries and d.sha(entries[-1]/"adapter/adapter_model.safetensors") != rec["adapter"]:
        raise ValueError("Saved policy checkpoint failed digest verification")
    return entries[-1] if entries else None


def run_cohort(folder, stage, size, deadline, volume):
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.time()
    if stage not in STAGE_LIMIT or size not in ((8,) if stage == "calibration" else (16,32)):
        raise ValueError("Use 8 calibration games or 16/32 training games")
    if os.environ.get("PYTHONHASHSEED") != "0" or not __debug__:
        raise ValueError("The native duel requires PYTHONHASHSEED=0 and enabled assertions")
    torch.set_num_threads(1)
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    layout = d.duel.read(d.ASSETS/"setup.json")
    spec = recipe(layout)
    contract = digest(spec)
    frozen, head = d.opponent(), d.load_head()
    if (d.sha(d.PARENT/"adapter_model.safetensors") != spec["parent"] or
            d.sha(d.PARENT/"adapter_config.json") != "7bfdeba08379b7b24e0250e9f8ba66db36536a738841bf33c5c5be6c7c961830" or
            d.sha(d.ASSETS/"dense-head.pt") != spec["dense_head"] or layout["reward"] != d.REWARD_ID or
            d.duel.digest(source()) != spec["native"]):
        raise ValueError("Packaged model, simulator or reward differs from the locked setup")
    prior = latest(folder, contract)
    rec = d.duel.read(prior/"receipt.json") if prior else {}
    if stage == "calibration" and prior:
        return {"status":"already calibrated", "latest_version":rec["version"]}
    if stage == "training" and not prior:
        raise ValueError("First run the eight-game calibration update")
    version = rec.get("version",0) + 1
    used = rec.get("training_boards",0) if stage == "training" else 0
    panel = layout["panels"][stage]
    ids = range(used+1, used+size+1)
    if ids[-1] > len(panel["boards"]):
        raise ValueError("Not enough fresh boards remaining")
    jobs = [(i, (i-1)%2) for i in ids]
    # Reserve the complete invocation before GPU work. A killed worker's full
    # reservation counts on resume. A normal exit reconciles elapsed seconds.
    ledger_path = folder/"budget.json"
    ledger = d.duel.read(ledger_path) if ledger_path.exists() else []
    remaining = STAGE_LIMIT[stage] - sum(e["usd"] for e in ledger if e["stage"] == stage)
    window = min(deadline-started, remaining*3600/HOURLY_USD-30)
    if window < 60:
        raise TimeoutError("No allocated budget left for this stage")
    previous_costs = [e["usd"]/e["size"] for e in ledger if e["committed"] and e["stage"] == stage]
    if previous_costs and 1.10 * max(previous_costs[-2:])*size > window*HOURLY_USD/3600:
        raise TimeoutError("Another complete cohort exceeds the available allocation")
    deadline = started+window
    ledger.append(dict(stage=stage, version=version, size=size, usd=(window+30)*HOURLY_USD/3600, committed=False))
    d.duel.save(ledger_path, ledger)
    volume.commit()

    def check_time():
        if time.time() > deadline-15:
            raise TimeoutError("Ended at the last committed checkpoint")

    # Modal runs synchronous functions on the container main thread. This
    # also bounds model downloads and initialization on a resumed allocation.
    import signal
    def timeout(signum, frame):
        raise TimeoutError("PPO cohort reached its reserved allocation")

    old_handler = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, window)
    try:
        parent = prior/"adapter" if prior else d.PARENT
        base = snapshot_download(d.MODEL, revision=d.REVISION)
        tok = AutoTokenizer.from_pretrained(base)
        engine = Engine(tok, base, max_model_len=40960)
        engine.use(parent, version)
        policy = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(
            base, dtype=torch.bfloat16, attn_implementation="sdpa"), str(parent), is_trainable=True).cuda()
        policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        policy.train()
        for layer in policy.modules():
            if isinstance(layer, torch.nn.Dropout):
                layer.p = 0.0
        critic = torch.nn.Linear(512,1)
        critic.load_state_dict(head.state_dict())
        actor_opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=spec["actor_lr"], weight_decay=0)
        critic_opt = torch.optim.AdamW(critic.parameters(), lr=spec["critic_lr"], weight_decay=0)
        if prior:
            saved = torch.load(prior/"training.pt", map_location="cpu", weights_only=True)
            critic.load_state_dict(saved["critic"])
            actor_opt.load_state_dict(saved["actor_optimizer"])
            critic_opt.load_state_dict(saved["critic_optimizer"])
            torch.set_rng_state(saved["cpu_rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"])
        else:
            torch.manual_seed(20261127)
        check_time()
        import asyncio
        started_rollouts = time.time()
        episodes = engine.wait(asyncio.wait_for(rollout.collect(panel, jobs, layout["rules"], frozen, head,
                                      rollout.Decoder(engine,tok)), deadline-time.time()-20))
        rolled = time.time()
        stats = ppo.update(episodes, policy, critic, actor_opt, critic_opt, 20261127+version, check_time=check_time)
        check_time()
        dest = folder/f"checkpoint-{version:04d}"
        with tempfile.TemporaryDirectory(dir=folder, prefix="pending-") as tmp:
            checkpoint = Path(tmp)/"save"
            checkpoint.mkdir()
            policy.save_pretrained(checkpoint/"adapter", safe_serialization=True, save_embedding_layers=False)
            weight = checkpoint/"adapter/adapter_model.safetensors"
            new_sha = d.sha(weight)
            if new_sha == d.sha(parent/"adapter_model.safetensors"):
                raise ValueError("Actor weights did not change")
            # Reload the saved tensors and compare them directly to the in-memory LoRA.
            from safetensors.torch import load_file
            from peft import get_peft_model_state_dict
            live_weights = get_peft_model_state_dict(policy, save_embedding_layers=False)
            disk = load_file(str(weight))
            if disk.keys() != live_weights.keys() or any(not torch.equal(disk[k], v.detach().cpu()) for k,v in live_weights.items()):
                raise ValueError("Adapter round-trip failed")
            torch.save(dict(critic=critic.state_dict(), actor_optimizer=actor_opt.state_dict(),
                            critic_optimizer=critic_opt.state_dict(), cpu_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state()), checkpoint/"training.pt")
            summary = dict(version=version, stage=stage, contract=contract, recipe=spec, adapter=new_sha,
                           sampled_from=d.sha(parent/"adapter_model.safetensors"), training_boards=used+size if stage=="training" else 0,
                           games=[s for s,_ in episodes], ppo=stats, mean_reward=float(np.mean([s["reward"] for s,_ in episodes])),
                           wins=sum(s["win"] for s,_ in episodes), rollout_seconds=rolled-started_rollouts,
                           fitting_seconds=time.time()-rolled)
            d.duel.save(checkpoint/"receipt.json", summary)
            checkpoint.rename(dest)
        ledger[-1]["committed"] = True
        return dict(status="committed", path=str(dest), version=version, wins=summary["wins"], games=size, ppo=stats)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
        ledger[-1]["usd"] = min(window+30, time.time()-started+30)*HOURLY_USD/3600
        d.duel.save(ledger_path, ledger)
        volume.commit()
