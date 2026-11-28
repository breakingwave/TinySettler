"""Replay a committed final root or matched scenario without writing new evaluation data."""
from common import *
import argparse
import native as n
from sim import root_task,game_task
from storage import rows,files,read
from metrics import full_records

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--kind",choices=["root","game"],required=True);arg.add_argument("--depth",choices=[2,3,5],type=int,required=True)
    arg.add_argument("--index",type=int,default=0);arg.add_argument("--board",type=int,default=0);arg.add_argument("--seat",type=int,choices=[0,1],default=0);arg.add_argument("--rep",type=int,default=0)
    args=arg.parse_args();d=args.depth;n.initialize()
    sel=json.loads((OUT/"selection.json").read_text());selected=sel["depth5"] if d==5 else sel;kwargs=dict(path=selected["path"],margin=selected["margin"])
    if args.kind=="game":
        key=(args.board,args.seat,args.rep)
        for source in files("finalgame",d):
            block=next(read(source))["games"]
            scenes=list(dict.fromkeys((r["board"],r["seat"],r["rep"]) for r in block))
            if key in scenes:break
        else:raise ValueError("Scenario outside the locked panel")
        replay=game_task(dict(split="finalgame",depth=d,scenarios=scenes,**kwargs))["games"]
        # Reconstruct the original batch shape as well as the scenario's streams.
        if replay!=block:raise AssertionError("Full-game replay differs")
    else:
        saved=next(r for r in rows("finalroot",d) if r["index"]==args.index)
        job=dict(split="finalroot",depth=d,index=args.index,reps=32,compare=True,selected_only=True,archived=d==2,**kwargs)
        if d==5 and selected["variant"]=="separate_head":job.update(transfer=sel["path"],transfer_margin=sel["margin"])
        replay=root_task(job)
        for key in ["phase","seat","board","public","actions","actor","old_rec","q_rec","outcomes"]:assert replay[key]==saved[key],key
    print("verified",args.kind,d,flush=True)
if __name__=="__main__":main()
