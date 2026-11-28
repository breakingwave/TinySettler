"""Verify every retained teacher trajectory after restarting simulation workers."""
from protocol import *
import multiprocessing as mp
import numpy as np
from games import initialize,play
def replay(path):
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z["games"]))
        results=play(("teacher",[g["entry"] for g in meta],None,0))
        rows=[];count=0
        for got,expected in zip(results,meta,strict=True):
            records=got.pop("rows",[])
            assert dict(got,labels=len(records))==expected
            rows.extend(records);count+=not got["failed"]
        x,o,v,p,a=zip(*rows,strict=True)
        assert np.array_equal(np.stack(x),z["x"]) and np.array_equal(np.concatenate(o),z["legal"]) and np.array_equal(np.concatenate(v),z["score"])
        assert np.array_equal([len(opts) for opts in o],z["sizes"]) and np.array_equal(p,z["players"]) and np.array_equal(a,z["selected"])
        return (count,len(rows),os.getpid())
if __name__=="__main__":
    out=Path(sys.argv[1]);start=time.monotonic();record={}
    with mp.get_context("spawn").Pool(4,initializer=initialize) as pool:
        for split in ("bc","teacher-dev"):
            files=sorted((out/"raw"/split).glob("*.npz"))
            results=pool.map(replay,files,chunksize=1)
            record[split]=dict(shards=len(files),terminal_games=sum(r[0] for r in results),identical_choices=sum(r[1] for r in results),fresh_worker_pids=sorted({r[2] for r in results}))
            m=read(out/"packs"/split/"manifest.json")
            assert record[split]["terminal_games"]==m["games"] and record[split]["identical_choices"]==m["rows"]
    atomic(out/"whole-teacher-replay.json",dict(splits=record,seconds=time.monotonic()-start,verified=["layout fingerprint regenerated from seed","terminal winner","complete observations","legal masks","all exact root scores","tied-best selected move","encoded seat"]))
