"""Replay complete, actually fitted teacher games and verify pack/registry membership."""
from protocol import *
import numpy as np
from games import initialize,play
import sqlite3

def verify(out):
    db=sqlite3.connect(f"file:{out/'layouts.sqlite'}?mode=ro",uri=True)
    receipt={}
    for split in ("bc","teacher-dev"):
        folder=out/"raw"/split
        manifest=read(out/"packs"/split/"manifest.json");seen=set();replays=[]
        names=sorted(manifest["shards"])
        for key in names:
            src=folder/key
            assert sha(src)==manifest["shards"][key]["sha256"]
            with np.load(src,allow_pickle=False) as z:
                games=json.loads(str(z["games"]))
                for g in games:
                    e=g["entry"];assert e["split"]==split and e["index"] not in seen;seen.add(e["index"])
                    saved=db.execute("select layout_seed,fingerprint,retry from layouts where split=? and idx=?",(split,e["index"])).fetchone()
                    assert saved==(e["layout_seed"],e["fingerprint"],e["retry"])
                    assert e==entry({k:e[k] for k in ("split","index","retry","layout_seed","fingerprint")},e["index"]%2,2)
                if key in (names[0],names[-1]):
                    first=games[0];restored=play(("teacher",[first["entry"]],None,0))[0]
                    assert restored["winner"]==first["winner"]
                    n=first["labels"];sizes=z["sizes"][:n];end=int(sizes.sum())
                    x,legal,v,p,a=zip(*restored["rows"],strict=True)
                    assert np.array_equal(x,z["x"][:n]) and np.array_equal(np.concatenate(legal),z["legal"][:end]) and np.array_equal(np.concatenate(v),z["score"][:end])
                    assert np.array_equal(p,z["players"][:n]) and np.array_equal(a,z["selected"][:n])
                    replays.append(dict(index=first["entry"]["index"],labels=n,winner=first["winner"],exact_scores=True,both_seats=set(p)=={0,1}))
        assert len(seen)==manifest["games"]+manifest["failed"]
        receipt[split]=dict(checked_games=len(seen),shards=len(names),labels=manifest["rows"],replays=replays)
    atomic(out/"teacher-replay-verification.json",receipt)
if __name__=="__main__":
    initialize()
    verify(Path(sys.argv[1]))
