from common import *
import wandb
project="aarche-carnegie-mellon-university/tinysettler-bc"
run=wandb.Api(timeout=45).run(project+"/"+run_clock()["run_id"])
final=json.loads((OUT/"final.json").read_text());selected=json.loads((OUT/"selection.json").read_text())
for d in final["verdict"]:
    for key in ("raw_gain","adjusted_gain","actor_raw","critic_raw","actor_adj","critic_adj"):
        logged=run.summary[f"final/depth{d}/fullgame/{key}/mean"]
        assert abs(logged-final["games"][d][key]["mean"])<1e-7
    assert run.summary[f"final/depth{d}/counts/completed_roots"]==final["counts"][d]["completed_roots"]
    assert run.summary[f"final/depth{d}/verdict"]==final["verdict"][d]
assert run.summary["final/checkpoint_sha256"]==selected["sha256"]
atomic(OUT/"wandb-verified.json",dict(url=run.url,run_id=run.id,state=run.state,depths=list(final["verdict"]),verified=True))
print(run.url,run.state,flush=True)
