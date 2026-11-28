"""Versioned O(N) setup, O(batch log N) vectorized draws, independent streams."""
import copy
from collections import Counter
import numpy as np
VERSION='board-episode-75-natural-25-capped4-cdf-pcg64-v1'
class Sampler:
    def __init__(self,data,episode_ids,seed):
        self.data=data;self.episode_ids=list(map(int,episode_ids));self.rng=np.random.default_rng(seed);self.vrng=np.random.default_rng(seed+1000003);self.counts=Counter()
        episodes=[data.episodes[i] for i in self.episode_ids]
        if not episodes or any(e['split']!='train' for e in episodes):raise ValueError('sampler accepts train episodes only')
        board_counts=Counter(e['board_id'] for e in episodes)
        self.pids=np.concatenate([np.arange(e['policy_start'],e['policy_start']+e['policy_count'],dtype=np.uint32) for e in episodes]);self.vids=np.concatenate([np.arange(e['value_start'],e['value_start']+e['value_count'],dtype=np.uint32) for e in episodes])
        if any(e['policy_count']==0 for e in episodes):raise ValueError('empty policy episode')
        natural=np.concatenate([np.full(e['policy_count'],1/len(board_counts)/board_counts[e['board_id']]/e['policy_count']) for e in episodes])
        rows=data.p[self.pids];groups=rows['phase'].astype(np.int32)*len(data.manifest['families'])+rows['family'];_,inverse,n=np.unique(groups,return_inverse=True,return_counts=True)
        balanced=1/len(n)/n[inverse];balanced=np.minimum(balanced,4*natural)
        self.natural=natural/natural.sum();self.balanced=balanced/balanced.sum();self.ncdf=np.cumsum(self.natural);self.bcdf=np.cumsum(self.balanced);self.ncdf[-1]=self.bcdf[-1]=1
        vw=np.concatenate([np.full(e['value_count'],1/len(episodes)/e['value_count']) for e in episodes]);self.vcdf=np.cumsum(vw);self.vcdf[-1]=1
    def draw(self,n):
        natural=self.rng.random(n)<.75;u=self.rng.random(n);local=np.empty(n,np.int64)
        local[natural]=np.searchsorted(self.ncdf,u[natural],side='right');local[~natural]=np.searchsorted(self.bcdf,u[~natural],side='right');pi=self.pids[local];vi=self.vids[np.searchsorted(self.vcdf,self.vrng.random(n),side='right')]
        self.counts['policy_natural']+=int(natural.sum());self.counts['policy_balanced_capped4']+=int((~natural).sum());self.counts['value_episode_natural']+=n;self.counts['source:expert_bc']+=n
        rows=self.data.p[pi]
        for field in ('phase','family','episode'):
            keys,counts=np.unique(rows[field],return_counts=True)
            self.counts.update({f'{field}:{int(k)}':int(v) for k,v in zip(keys,counts)})
        return pi,vi
    def state(self):return dict(version=VERSION,policy_rng=copy.deepcopy(self.rng.bit_generator.state),value_rng=copy.deepcopy(self.vrng.bit_generator.state),counts=dict(self.counts))
    def restore(self,state):
        if state['version']!=VERSION:raise ValueError('sampler version')
        self.rng.bit_generator.state=state['policy_rng'];self.vrng.bit_generator.state=state['value_rng'];self.counts=Counter(state['counts'])
