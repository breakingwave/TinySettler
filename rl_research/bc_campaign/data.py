"""Immutable DAgger delta packs and lazy BC+delta access; no base copies.

The observation API is the production Packed API. Composite p/v metadata is
indexed virtually; only requested metadata/batches materialize. Delta conversion
holds one episode at a time. This is not a full streaming trainer claim.
"""
from pathlib import Path
from collections import Counter
import gzip
import hashlib
import json
import os
import shutil
import zlib
import numpy as np
from rl_research.bc_production_training.data import Packed, VERSION, VALUE, POLICY, PHASES, save, sha
from rl_research.bc_dagger_stage1.core import CONTRACT, TABLE, validate_contract

COMPOSITE_VERSION='bc-dagger-composite-v1'
DELTA_VERSION='bc-dagger-delta-v1'


def require(condition,message):
    if not condition: raise ValueError(message)


def pack_delta(shard_paths,out,*,base_packed,round_index,incoming_policy_sha256,expected_jobs=None):
    """Validate and pack accepted terminal episodes once; reject bad input.

    shard_paths accepts paths or {shard,sha256} receipts. Rejected collection
    diagnostics remain outside this accepted-input list; passing one fails.
    """
    base=Packed(base_packed,cache_mb=0,verify=True)
    try:
        return _pack_delta(shard_paths,Path(out),base,round_index,incoming_policy_sha256,expected_jobs)
    finally: base.close()


def _pack_delta(shard_paths,out,base,round_index,policy_hash,expected_jobs):
    require(round_index in (1,2),'round must be 1 or 2')
    require(isinstance(policy_hash,str) and len(policy_hash)==64,'incoming policy SHA256 required')
    require(not out.exists(),'immutable delta output already exists')
    out.parent.mkdir(parents=True,exist_ok=True)
    staging=out.with_name(out.name+'.partial')
    require(not staging.exists(),'partial delta exists; inspect before retry')
    staging.mkdir()
    families=base.manifest['families'];family_index={n:i for i,n in enumerate(families)}
    streams={n:(staging/n).open('wb') for n in ('obs.zlib','offsets.u64','value.bin','policy.bin','best.u16','events.jsonl')}
    episodes=[];seen=set();seen_jobs=set();seen_boards=set();pr=vr=best_offset=byte_offset=0
    streams['offsets.u64'].write(np.asarray([0],'<u8').tobytes())
    sources=Counter();receipt_identities=[]
    try:
        for entry in shard_paths:
            receipt=entry if isinstance(entry,dict) else {'shard':str(entry)}
            path=Path(receipt['shard']);content_hash=sha(path)
            require(receipt.get('accepted',True) is True,'rejected receipt')
            if receipt.get('teacher_calls'):
                require(sha(receipt['teacher_calls'])==receipt['teacher_calls_sha256'],'teacher-call log checksum mismatch')
            require(receipt.get('sha256',receipt.get('shard_sha256',content_hash))==content_hash,'shard checksum mismatch')
            raw=path.read_bytes();episode=json.loads(gzip.decompress(raw) if path.suffix=='.gz' else raw)
            s=episode['summary'];eid=s['episode_id'];board=s['board_id']
            require(eid not in seen,'duplicate episode ID');seen.add(eid)
            require(str(board) not in seen_boards,'duplicate board within round');seen_boards.add(str(board))
            require(s.get('terminal') is True and not s.get('error') and not s.get('truncated',False),'nonterminal/error episode')
            require(s.get('accepted',episode.get('accepted',False)) is True,'unaccepted episode')
            require(s.get('split')=='train','development contamination in delta')
            require(episode.get('round')==round_index,'round mismatch')
            require(episode.get('incoming_policy_hash')==policy_hash,'incoming policy mismatch')
            require(episode.get('teacher_hash')==base.manifest['teacher_hash'],'teacher mismatch')
            validate_contract(episode['contract'])
            require(episode.get('source')=='dagger','delta must be DAgger')
            job_key=(str(board),int(s.get('seat',0)))
            require(job_key not in seen_jobs,'duplicate board/seat job');seen_jobs.add(job_key)
            if expected_jobs is not None: require(job_key in {(str(j['board_id']),int(j['seat'])) for j in expected_jobs},'unexpected job')
            winner=s['winner'];require(winner in ('RED','BLUE'),'unknown terminal winner')
            estartp,estartv=pr,vr;ei=len(episodes)
            require(ei<65536,'delta episode index overflow')
            counts=Counter();learner_color=None
            for ri,row in enumerate(episode['rows']):
                require(row['event_id']==f'{eid}:{ri}' and row['episode_id']==eid,'event identity/order mismatch')
                require(row['board_id']==board and row['terminal'] is True,'row board/terminal mismatch')
                require(row.get('split','train')=='train','row development contamination')
                learner=row['learner_color'];actor=row['actor'];require(actor in ('RED','BLUE') and learner in ('RED','BLUE'),'actor color')
                if learner_color is None:learner_color=learner
                require(learner==learner_color,'learner color changed')
                require(np.isin(np.asarray(row['mask']),[0,1]).all(),'nonbinary legal mask')
                mask=np.asarray(row['mask'],bool);x=np.asarray(row['x'],dtype='<f4')
                require(mask.shape==(332,) and x.shape==(884,) and np.isfinite(x).all(),'observation/mask schema')
                legal=np.flatnonzero(mask).tolist();require(legal and legal==sorted(row['legal_ids']),'mask/IDs mismatch')
                executed=int(row['executed']);require(executed in legal,'illegal executed action')
                if 'beta' in row:require(row['beta']==(.25 if round_index==1 else 0.),'round beta mismatch')
                source=row['behavior_source'];require(source in ('forced','teacher','learner'),'fallback/unknown behavior')
                require((len(legal)==1)==(source=='forced'),'forced choice accounting')
                if len(legal)>1:
                    require(row.get('teacher_complete') is True,'incomplete teacher query')
                    require(row.get('teacher_depth',2)==2,'wrong teacher depth')
                    require(row.get('teacher_hash',episode['teacher_hash'])==episode['teacher_hash'],'row teacher mismatch')
                    ids=list(map(int,row['score_ids']));scores=np.asarray(row['scores'],np.float64)
                    require(sorted(ids)==legal and len(ids)==len(set(ids)) and scores.shape==(len(ids),) and np.isfinite(scores).all(),'incomplete/nonfinite root scores')
                    best=sorted(ids[i] for i in np.flatnonzero(scores==scores.max()))
                    require(best==sorted(row['best']),'root exact best mismatch')
                    if source=='learner':require(actor==learner,'opponent learner behavior')
                    if row.get('teacher_selected') is not None:require(row['teacher_selected']==min(best),'teacher tie rule')
                    if source=='teacher':require(executed==min(best),'teacher execution differs from tied-best')
                    if actor==learner and row.get('beta')==0:require(source=='learner','beta zero teacher execution')
                    if actor==learner and row.get('beta')==1:require(source=='teacher','beta one learner execution')
                else:
                    require(row.get('teacher_complete') is None,'forced action must not have a teacher query')
                    best=[]
                views=row['value_views'];require(len(views)==2 and {v['color'] for v in views}=={'RED','BLUE'},'both value perspectives required')
                phase=PHASES.index(row['phase']);actor_index=None
                for vi,view in enumerate(views):
                    obs=np.asarray(view['x'],dtype='<f4');require(obs.shape==(884,) and np.isfinite(obs).all(),'value observation')
                    require(view['z']==int(view['color']==winner),'terminal perspective mismatch')
                    require(view['is_actor']==(view['color']==actor),'actor view flag')
                    if view['is_actor']:
                        actor_index=vi;require(np.array_equal(x,obs),'actor observation parity')
                    packed=zlib.compress(obs.tobytes(),level=6);streams['obs.zlib'].write(packed);byte_offset+=len(packed);streams['offsets.u64'].write(np.asarray([byte_offset],'<u8').tobytes())
                    value_phase=0 if obs[864] else 1 if obs[362]<.4 else 2 if obs[362]<.7 else 3
                    value=np.zeros(1,VALUE);value[0]=(ei,ri,value_phase,view['color']=='BLUE',view['is_actor'],view['z'],(obs[377]-obs[397])*10);streams['value.bin'].write(value.tobytes())
                target=row.get('target');genuine_learner=(len(legal)>1 and actor==learner)
                require((target is not None)==genuine_learner,'learner-only policy target membership')
                if genuine_learner:
                    target=np.asarray(target,np.float32);wanted=np.zeros(332,np.float32);wanted[best]=1/len(best)
                    require(target.shape==(332,) and np.array_equal(target,wanted),'uniform exact tie target mismatch')
                    require(actor_index is not None,'missing actor view')
                    family=family_index[TABLE[min(best)][0].value]
                    p=np.zeros(1,POLICY);p[0]=(vr+actor_index,ei,ri,np.packbits(mask.astype(np.uint8),bitorder='little'),best_offset,len(best),phase,family,executed)
                    streams['policy.bin'].write(p.tobytes());streams['best.u16'].write(np.asarray(best,'<u2').tobytes());best_offset+=len(best);pr+=1
                metadata=dict(event_id=row['event_id'],episode_id=eid,board_id=board,round=round_index,source='dagger',incoming_policy_hash=policy_hash,actor=actor,learner_color=learner,behavior_source=source,executed=executed,phase=row['phase'],board_hash=row.get('board_hash'),beta=row.get('beta'),behavior_seed=row.get('behavior_seed'),planning_seed=row.get('planning_seed'),teacher_selected=row.get('teacher_selected'),policy_label=genuine_learner,value_start=vr,value_count=2)
                streams['events.jsonl'].write((json.dumps(metadata,sort_keys=True)+'\n').encode());counts[source]+=1;vr+=2
            require(pr>estartp and vr>estartv,'empty accepted episode')
            require(s.get('actions',len(episode['rows']))==len(episode['rows']),'action count mismatch')
            episodes.append(dict(episode_id=eid,board_id=board,split='train',policy_start=estartp,policy_count=pr-estartp,value_start=estartv,value_count=vr-estartv,source='dagger',round=round_index,incoming_policy_hash=policy_hash,learner_color=learner_color,seat=s.get('seat'),winner=winner,source_shard_sha256=content_hash,episode_seed=s.get('episode_seed'),board_hash=episode.get('job',{}).get('board_hash'),beta=episode.get('job',{}).get('beta'),collection_identity=episode.get('identity'),behavior_counts=dict(counts)))
            sources.update(counts);receipt_identities.append(dict(episode_id=eid,sha256=content_hash))
        require(episodes,'empty delta')
        if expected_jobs is not None:require(seen_jobs=={(str(j['board_id']),int(j['seat'])) for j in expected_jobs},'missing scheduled jobs')
        for f in streams.values():f.flush();os.fsync(f.fileno());f.close()
        files={n:dict(bytes=(staging/n).stat().st_size,sha256=sha(staging/n)) for n in streams}
        manifest=dict(format=VERSION,delta_format=DELTA_VERSION,contract=CONTRACT,teacher_hash=base.manifest['teacher_hash'],families=families,phases=PHASES,episodes=episodes,policy_labels=pr,value_views=vr,files=files,dataset='immutable accepted DAgger terminal episodes',source='dagger',round=round_index,incoming_policy_hash=policy_hash,base_manifest_sha256=base.identity,source_shards=receipt_identities,behavior_counts=dict(sources),packing='Lossless FP32 independent frames; original BC pack unchanged; only learner decisions have policy labels; both perspectives including forced states have terminal values.')
        save(staging/'manifest.json',manifest);os.replace(staging,out);return manifest
    except BaseException:
        for f in streams.values():
            if not f.closed:f.close()
        # Failed partial data remain explicit; never publish a manifest as complete.
        raise


class IndexedUnion:
    """Virtual concatenated metadata with global episode/observation offsets."""
    def __init__(self,arrays,episode_offsets=None,observation_offsets=None,best_offsets=None):
        self.arrays=arrays;self.ends=np.cumsum([len(a) for a in arrays],dtype=np.int64);self.starts=np.r_[0,self.ends[:-1]];self.dtype=arrays[0].dtype;self.shape=(int(self.ends[-1]),);self.episode_offsets=episode_offsets;self.observation_offsets=observation_offsets;self.best_offsets=best_offsets
    def __len__(self):return self.shape[0]
    def __getitem__(self,key):
        if isinstance(key,str):return np.concatenate([self._get_component(i,slice(None))[key] for i in range(len(self.arrays))])
        if isinstance(key,slice):ids=np.arange(*key.indices(len(self)),dtype=np.int64);scalar=False
        else:
            scalar=np.isscalar(key);ids=np.atleast_1d(key).astype(np.int64)
            ids=np.where(ids<0,ids+len(self),ids)
        if np.any(ids<0) or np.any(ids>=len(self)):raise IndexError('composite metadata index')
        result=np.empty(ids.shape,dtype=self.dtype);which=np.searchsorted(self.ends,ids,side='right')
        for i in np.unique(which):
            sel=which==i;result[sel]=self._get_component(int(i),ids[sel]-self.starts[i])
        return result[0] if scalar else result
    def _get_component(self,i,key):
        r=self.arrays[i][key].copy()
        for name,offsets in [('episode',self.episode_offsets),('observation',self.observation_offsets),('best_start',self.best_offsets)]:
            if offsets is not None and name in self.dtype.names:r[name]=r[name]+int(offsets[i])
        return r


def create_composite(base_packed,delta_packs,out):
    """Publish only a small immutable manifest; reference all base/development data."""
    out=Path(out);require(not out.exists(),'immutable composite exists');out.mkdir(parents=True)
    opened=[]
    try:
        roots=[Path(base_packed),*map(Path,delta_packs)]
        for root in roots:opened.append(Packed(root,cache_mb=0,verify=True))
        base=opened[0];validate_contract(base.manifest['contract']);seen=set();episodes=[];parts=[];p=v=0
        for i,d in enumerate(opened):
            require(d.manifest['contract']==base.manifest['contract'] and d.manifest['teacher_hash']==base.manifest['teacher_hash'] and d.manifest['families']==base.manifest['families'],'component contract/teacher/family mismatch')
            if i:require(d.manifest.get('delta_format')==DELTA_VERSION and d.manifest['base_manifest_sha256']==base.identity,'invalid delta parent')
            parts.append(dict(path=os.path.relpath(roots[i].resolve(),out.resolve()),manifest_sha256=d.identity,source='expert_bc' if i==0 else 'dagger',round=0 if i==0 else d.manifest['round'],policy_start=p,value_start=v))
            for ep in d.episodes:
                require(ep['episode_id'] not in seen,'cross-pack duplicate episode');seen.add(ep['episode_id'])
                e=dict(ep);e['policy_start']+=p;e['value_start']+=v;e['source']='expert_bc' if i==0 else 'dagger';e['round']=0 if i==0 else d.manifest['round'];e['component']=i
                if i:require(e['split']=='train','delta development contamination')
                episodes.append(e)
            p+=len(d.p);v+=len(d.v)
        require(len(episodes)<=65536,'composite episode dtype overflow')
        require([d.manifest['round'] for d in opened[1:]]==list(range(1,len(opened))),'DAgger rounds must be ordered, complete and cumulative')
        require(p<2**32 and v<2**32,'composite row dtype overflow')
        counts=Counter();policy_counts=Counter();value_counts=Counter()
        for e in episodes:
            key=e['source']+'/'+e['split'];counts[key]+=1;policy_counts[key]+=e['policy_count'];value_counts[key]+=e['value_count']
        manifest=dict(format=COMPOSITE_VERSION,contract=base.manifest['contract'],teacher_hash=base.manifest['teacher_hash'],families=base.manifest['families'],phases=PHASES,components=parts,episodes=episodes,policy_labels=p,value_views=v,source_episode_counts=dict(counts),source_policy_counts=dict(policy_counts),source_value_counts=dict(value_counts),source_weighting='Existing board/episode-uniform natural policy +25% capped4 phase/family; episode-uniform value; no source multiplier',base_manifest_sha256=base.identity)
        save(out/'manifest.json',manifest);return manifest
    finally:
        for d in opened:d.close()


class Composite:
    def __init__(self,root,cache_mb=32,verify=True,component_roots=None):
        self.root=Path(root);self.manifest=json.loads((self.root/'manifest.json').read_text());require(self.manifest['format']==COMPOSITE_VERSION,'composite format');validate_contract(self.manifest['contract']);self.identity=sha(self.root/'manifest.json');self.episodes=self.manifest['episodes'];self.parts=[]
        try:
            for i,c in enumerate(self.manifest['components']):
                path=component_roots[i] if component_roots else self.root/c['path']
                d=Packed(path,cache_mb=cache_mb/max(1,len(self.manifest['components'])),verify=verify);self.parts.append(d);require(d.identity==c['manifest_sha256'],'component manifest identity changed')
                require(d.manifest['contract']==self.manifest['contract'] and d.manifest['teacher_hash']==self.manifest['teacher_hash'] and d.manifest['families']==self.manifest['families'],'component contract changed')
            eo=np.r_[0,np.cumsum([len(d.episodes) for d in self.parts])[:-1]];po=np.r_[0,np.cumsum([len(d.p) for d in self.parts])[:-1]];vo=np.r_[0,np.cumsum([len(d.v) for d in self.parts])[:-1]];bo=np.r_[0,np.cumsum([len(d.best) for d in self.parts])[:-1]]
            require(sum(len(d.episodes) for d in self.parts)==len(self.episodes),'composite episode count changed')
            cursor=0
            for i,d in enumerate(self.parts):
                for original in d.episodes:
                    expected=dict(original);expected['policy_start']+=int(po[i]);expected['value_start']+=int(vo[i]);expected['source']='expert_bc' if i==0 else 'dagger';expected['round']=0 if i==0 else d.manifest['round'];expected['component']=i
                    require(self.episodes[cursor]==expected,'composite episode membership/offset changed');cursor+=1
            self.p=IndexedUnion([d.p for d in self.parts],eo,vo,bo);self.v=IndexedUnion([d.v for d in self.parts],eo);self.best=IndexedUnion([d.best for d in self.parts]);self._pends=np.cumsum([len(d.p) for d in self.parts]);self._vends=np.cumsum([len(d.v) for d in self.parts]);self._pstarts=po;self._vstarts=vo
            require(len(self.p)==self.manifest['policy_labels'] and len(self.v)==self.manifest['value_views'],'composite counts changed')
        except BaseException:self.close();raise
    def close(self):
        for d in self.parts:d.close()
    @property
    def cache_limit(self):return sum(d.cache_limit for d in self.parts)
    @property
    def read_rows(self):return sum(d.read_rows for d in self.parts)
    @property
    def cache_hits(self):return sum(d.cache_hits for d in self.parts)
    def _groups(self,ids,mode):
        ids=np.asarray(ids,dtype=np.int64);ends=self._pends if mode=='policy' else self._vends;starts=self._pstarts if mode=='policy' else self._vstarts
        require(ids.ndim==1 and not np.any(ids<0) and not np.any(ids>=ends[-1]),'composite batch IDs')
        which=np.searchsorted(ends,ids,side='right')
        for i in np.unique(which):
            sel=np.flatnonzero(which==i);yield self.parts[int(i)],sel,ids[sel]-starts[i]
    def observations(self,ids):
        x=np.empty((len(ids),884),np.float32)
        for d,sel,local in self._groups(ids,'value'):x[sel]=d.observations(local)
        return x
    def policy(self,ids):
        x=np.empty((len(ids),884),np.float32);mask=np.empty((len(ids),332),bool);target=np.empty((len(ids),332),np.float32)
        for d,sel,local in self._groups(ids,'policy'):x[sel],mask[sel],target[sel]=d.policy(local)
        return x,mask,target
    def values(self,ids):
        x=np.empty((len(ids),884),np.float32);z=np.empty(len(ids),np.float32)
        for d,sel,local in self._groups(ids,'value'):x[sel],z[sel]=d.values(local)
        return x,z


def training_subset(data):
    train=[i for i,e in enumerate(data.episodes) if e['split']=='train'];dev=[i for i,e in enumerate(data.episodes) if e['split']=='development']
    require(len(train)+len(dev)==len(data.episodes),'unexpected split')
    return dict(episode_indices=train,development_indices=dev,episode_ids=[data.episodes[i]['episode_id'] for i in train],packed_manifest_sha256=data.identity,training_games=len(train),development_games=len(dev),training_policy_rows=sum(data.episodes[i]['policy_count'] for i in train),training_value_views=sum(data.episodes[i]['value_count'] for i in train),source_episode_counts=data.manifest['source_episode_counts'],selection='all original BC training episodes plus all accepted learner trajectories; original development read-only')
