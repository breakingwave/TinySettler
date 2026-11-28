from protocol import *
import shutil
import uuid
if __name__=="__main__":
    original=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve()
    out.mkdir(parents=True,exist_ok=False)
    selection=read(original/"selection.json");lock=read(original/"coverage-lock.json")
    start=time.time()
    atomic(out/"identity.json",dict(protocol=PROTOCOL,master=MASTER,id=uuid.uuid4().hex[:16],workers=lock["workers"],preparation_start=start))
    atomic(out/"clock.json",dict(start=start,monotonic=time.monotonic(),deadline=start+28800,preparation_seconds=0))
    for name in ("split-lock.json","pilot-receipt.json","coverage-lock.json","teacher-dev-layouts.json","monitor-layouts.json","selection-layouts.json","luck-layouts.json","final-layouts.json"):
        shutil.copyfile(original/name,out/name)
    b=selection["bc"];p=selection["ppo"]
    atomic(out/"reproduce-schedule.json",dict(bc_game_attempts=b["games"]+b["failed"],bc_updates=b["last_version"],final_iteration=p["iteration_last"],monitor_iterations=[r["version"] for r in p["all_monitors"]]))
    from run import main,pool_new
    # Reserve all original holdouts before fitting in the fresh output directory.
    reg=Registry(out)
    with pool_new(lock["workers"]) as pool:
        for extra,n in (("restart",1088),("parity",2),("pilot-bc",96),("pilot-ppo",192),("pilot-eval",64)):
            reg.reserve(pool,extra,0,n)
        for split,meta in lock["splits"].items():
            rows=reg.reserve(pool,split,0,meta["layouts"])
            assert digest(rows)==meta["manifest_sha256"]
    main(out)
    import gzip
    import torch
    new=read(out/"selection.json")
    for arm in ("bc","ppo"):
        assert selection[arm]["version"]==new[arm]["version"]
        expected=torch.load(original/selection[arm]["file"],map_location="cpu",weights_only=True)["model"]
        actual=torch.load(out/new[arm]["file"],map_location="cpu",weights_only=True)["model"]
        assert all(torch.equal(v,actual[k]) for k,v in expected.items()),arm
    with gzip.open(original/"per-game.jsonl.gz","rb") as a,gzip.open(out/"per-game.jsonl.gz","rb") as b:
        for left,right in zip(a,b,strict=True):
            x=json.loads(left);y=json.loads(right)
            x.pop("model_sha256");y.pop("model_sha256");assert x==y
    atomic(out/"reproduction-verified.json",dict(original=str(original),same_selected_tensors=True,same_per_game_records=True))
