from protocol import *
import argparse
from games import initialize,play
from panels import read_rows
p=argparse.ArgumentParser()
p.add_argument("output",type=Path);p.add_argument("--depth",choices=(2,3),type=int,required=True);p.add_argument("--arm",choices=("bc","ppo","9962"),required=True);p.add_argument("--board",type=int,required=True);p.add_argument("--seat",choices=(0,1),type=int,required=True)
args=p.parse_args();out=args.output.resolve();s=read(out/"selection.json")
path,v=("9962",9962) if args.arm=="9962" else (str(out/s[args.arm]["file"]),s[args.arm]["version"])
block=out/"evaluations/final"/args.arm/f"d{args.depth}"/f"{args.board//100*100:05d}.jsonl.gz"
rows=read_rows(block)
target=next(r for r in rows if r["entry"]["index"]==args.board and r["entry"]["seat"]==args.seat)
initialize()
# Use the original inference partition so BLAS uses the identical batch shapes.
idx=rows.index(target);group=rows[idx//10*10:idx//10*10+10]
got=play(("eval",[r["entry"] for r in group],path,v))
assert got==group
print(json.dumps(dict(replayed=len(group),arm=args.arm,depth=args.depth,board=args.board,seat=args.seat,win=target["win"],luck=target["luck"])))
