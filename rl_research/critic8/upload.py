from common import *
import argparse,wandb

def main():
    arg=argparse.ArgumentParser();arg.add_argument("stage",choices=["lock","final"]);stage=arg.parse_args().stage
    names=["coverage-lock.json","final-game-seeds.jsonl.gz","final-root-seeds.jsonl.gz","receipts/correctness.json"] if stage=="lock" else ["report.md","final.json","deployment.json","commands.md","scoring-example.json","checkpoints/selected-primary.pt"]
    if stage=="final" and (OUT/"checkpoints/selected-depth5.pt").exists():names.append("checkpoints/selected-depth5.pt")
    run=wandb.Api(timeout=60).run("aarche-carnegie-mellon-university/tinysettler-bc/"+run_clock()["run_id"])
    sent=[]
    for name in names:
        f=run.upload_file(str(OUT/name),root=str(OUT))
        assert f.name==name
        sent.append(dict(name=name,bytes=(OUT/name).stat().st_size))
    atomic(OUT/"receipts"/f"wandb-{stage}-files.json",dict(run=run.id,files=sent))
    print(stage,run.id,len(sent),flush=True)
if __name__=="__main__":main()
