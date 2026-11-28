"""Replay an exported public decision root and independently regenerate its paired outcomes."""
import argparse
import base64
import gzip
import json
import os
from pathlib import Path
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[name]="1"
import benchmark as b
from run import DEFAULT


@b.torch.inference_mode()
def main(out,board_id):
    b.initialize()
    with gzip.open(out/"roots.jsonl.gz","rt") as f:
        root=next(r for r in map(json.loads,f) if r["board"]==board_id)
    with gzip.open(out/"seed-plan.jsonl.gz","rt") as f:
        job=next(r for r in map(json.loads,f) if r["board"]==board_id)
    with gzip.open(out/"records"/f"{root['index']:04d}.json.gz","rt") as f:
        expected=json.load(f)
    board,_=b.replay(root)
    public=base64.b64decode(root["public_state_b64"])
    selected=b.select(board,public,root["seat"],job["critic"],job["heuristic"])
    for k in selected:
        if k!="latency_ms":
            assert selected[k]==expected["selection"][k],k
    actions=list(dict.fromkeys(selected["choices"].values()))
    outcome,terminal=b.simulate(board,public,root["seat"],actions,job["evaluation"],cutoff=False)
    assert terminal.all()
    assert {str(a):v.astype(int).tolist() for a,v in zip(actions,outcome,strict=True)}==expected["outcomes"]
    print(f"Board {board_id}: root, scores, choices and {outcome.size} terminal outcomes reproduced.")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--board",type=int,required=True)
    ap.add_argument("--out",type=Path,default=DEFAULT)
    args=ap.parse_args()
    main(args.out.resolve(),args.board)
