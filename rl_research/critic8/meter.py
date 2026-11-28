"""Publish counters for the interleaved depth-5 label collector on the same run."""
from common import *
import gzip
def main():
    seen=set();counts={"d5train":0,"d5dev":0};labels=dict.fromkeys(counts,0);calls=0;seconds=0.;last=elapsed();old=0
    while time.monotonic()<run_clock()["deadline"]:
        changed=False
        for split in counts:
            for p in sorted((OUT/"batches"/split/"5").glob("*.gz")):
                if p in seen:continue
                with gzip.open(p,"rt") as f:
                    for line in f:
                        r=json.loads(line);counts[split]+=1;labels[split]+=r["new_continuations"];calls+=r["search_calls"];seconds+=r["search_seconds"]
                seen.add(p);changed=True
        now=elapsed()
        if old==0 and changed:
            forks=[json.loads(f.read_text()) for f in sorted((OUT/"events").glob("*.json"))]
            last=next(r["elapsed_minutes"]*60 for r in forks if r["phase"]=="forked")
        done=(OUT/"selection.json").exists() or (counts["d5train"]==1000 and counts["d5dev"]==180)
        if changed:
            progress=json.loads((OUT/"progress.json").read_text())
            event(progress["phase"],**{"collection/depth5/train_roots":counts["d5train"],"collection/depth5/dev_roots":counts["d5dev"],
                "collection/depth5/train_continuations":labels["d5train"],"collection/depth5/dev_continuations":labels["d5dev"],
                "collection/depth5/recent_terminal_labels_per_s":(sum(labels.values())-old)/max(now-last,1),
                "collection/depth5/searches_per_worker_search_second":calls/max(.01,seconds)})
            old=sum(labels.values());last=now
        if done:return
        time.sleep(300)
if __name__=="__main__":main()
