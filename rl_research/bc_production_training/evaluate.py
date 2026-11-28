"""Actor-only greedy play: no expert query on genuine learner decisions."""
import json,time
from pathlib import Path
import numpy as np
import torch
from .data import save,sha,lines
from rl_research.bc_dagger_stage1 import core,teacher
from rl_research.bc_dagger_stage1.fit import load_model

def play(checkpoint,panel,dataset,out,depth=2,max_games=None):
    torch.set_num_threads(1);model=load_model(checkpoint);dataset=Path(dataset);out=Path(out);out.mkdir(parents=True,exist_ok=True);panel_data=json.loads(Path(panel).read_text());games=panel_data['games'];source_seeds={r['episode_seed'] for r in lines(dataset/'jobs.jsonl')}
    reference=json.loads((dataset/'reference-teacher.json').read_text())
    if teacher.TEACHER_HASH!=reference['sha256']:raise ValueError('audited teacher runtime mismatch')
    boards={b['id']:b for b in json.loads((dataset/'boards.json').read_text())['boards']};identity=dict(checkpoint_sha256=sha(checkpoint),panel_sha256=sha(panel),depth=depth,teacher_hash=teacher.TEACHER_HASH,actor='greedy masked')
    if (out/'identity.json').exists() and json.loads((out/'identity.json').read_text())!=identity:raise ValueError('evaluation resume identity')
    save(out/'identity.json',identity);results=[]
    for i,entry in enumerate(games[:max_games] if max_games else games):
        if entry['episode_seed'] in source_seeds:raise ValueError('fitting gameplay seed reused')
        path=out/f'game-{i:03d}.json'
        if path.exists():results.append(json.loads(path.read_text()));continue
        start=time.monotonic();game=core.make_game(boards[entry['board_id']],entry['episode_seed']);learner=game.state.colors[entry['seat']];actions=0;queries=0;learner_choices=0;error=None
        try:
            while game.winning_color() is None:
                if actions>=20000 or game.state.num_turns>=1000 or time.monotonic()-start>180:raise RuntimeError('game cap; explicitly truncated')
                mapping=core.legal_actions(game);ids=sorted(mapping);actor=game.state.current_color()
                if len(ids)==1:selected=ids[0]
                elif actor==learner:
                    with torch.no_grad():q,_=model(torch.from_numpy(core.encode(game,actor))[None]);selected=ids[int(q[0,ids].argmax())]
                    learner_choices+=1
                else:
                    result=teacher.score(game,core.stable_seed(entry['planning_seed'],actions),depth=depth,deadline_seconds=min(30,180-(time.monotonic()-start)));queries+=1
                    if not result['complete']:raise RuntimeError('incomplete opponent teacher; no silent fallback')
                    selected=result['selected']
                game.execute(mapping[selected]);actions+=1
        except Exception as exc:error=repr(exc)
        winner=game.winning_color();result=dict(**entry,terminal=winner is not None,winner=getattr(winner,'value',None),win=winner==learner if winner else None,error=error,actions=actions,teacher_queries=queries,learner_choices=learner_choices,teacher_queries_on_learner_turns=0,seconds=time.monotonic()-start);save(path,result);results.append(result)
    save(out/'summary.json',dict(identity=identity,games=len(results),terminal=sum(r['terminal'] for r in results),wins=sum(r['win'] is True for r in results),errors=sum(r['error'] is not None for r in results),results=results))
