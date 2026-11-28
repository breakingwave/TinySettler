// Built as C++17 or NVRTC device code. Board and State declarations are generated
// from layout.py. Seats are turn-order indices. Zero denotes empty on the map.
#ifdef __CUDACC__
#define FN __device__ inline
#define ENTRY extern "C" __global__
#define EACH(job, count) int job = blockIdx.x*blockDim.x+threadIdx.x; if (job >= count) return;
#else
#define FN inline
#define ENTRY extern "C"
#define EACH(job, count) for(int job=0; job<count; ++job)
#endif
using Bits = unsigned long long;
FN Bits bit(int n) { return 1ULL << n; }
FN int next_node(Bits &nodes) {
#ifdef __CUDACC__
    int n = __ffsll(nodes)-1;
#else
    int n = __builtin_ctzll(nodes);
#endif
    nodes &= nodes-1;
    return n;
}
FN int total(const signed char *hand) {
    return hand[0]+hand[1]+hand[2]+hand[3]+hand[4];
}
FN int owner(int building) { return building ? (building-1)%2 : -1; }
FN int winner(const State &s) {
    for (int p=1;p>=0;--p) if (s.vp[p]+s.dev[p][4]>=10) return p;
    return -1;
}
FN bool can_play(const State &s,int p,int d) {
    return !s.used[p] && s.dev[p][d] && s.old[p][d];
}
struct Actions {
    short ids[332];
    int n;
    FN void add(int id) { ids[n++]=id; }
};
FN bool road_site(const Board &b,const State &s,int e,int p) {
    return !s.road[e] && (s.connected[p] & (bit(b.edge[e][0])|bit(b.edge[e][1])));
}
FN bool has_road_site(const Board &b,const State &s,int p) {
    if (s.nr[p]>=15) return false;
    for(int e=0;e<72;e++) if(road_site(b,s,e,p)) return true;
    return false;
}
FN void legal(const Board &b,const State &s,Actions &a) {
    a.n=0;
    int p=s.actor,q=1-p;
    const auto *h=s.hand[p];
    if(s.prompt==0) {
        Bits sites=s.vacant;
        while(sites) a.add(b.node_id[1][next_node(sites)]);
    } else if(s.prompt==1 || s.free) {
        int last=s.prompt==1?s.houses[p][s.nh[p]-1]:-1;
        for(int e=0;e<72;e++) if(road_site(b,s,e,p) &&
            (s.prompt!=1 || b.edge[e][0]==last || b.edge[e][1]==last)) a.add(54+e);
    } else if(s.prompt==3) {
        for(int i=181;i<186;i++) if(h[b.args[i][0]]) a.add(i);
    } else if(s.prompt==4) {
        Bits enemy=0;
        if(total(s.hand[q])) {
            for(int j=0;j<s.nh[q];j++) enemy |= bit(s.houses[q][j]);
            for(int j=0;j<s.nc[q];j++) enemy |= bit(s.cities[q][j]);
        }
        for(int i=247;i<304;i++) {
            int tile=b.args[i][0], victim=b.args[i][1];
            if(tile!=s.robber && victim==((b.around[tile]&enemy)?1:-1)) a.add(i);
        }
    } else {
        if(can_play(s,p,0)) a.add(304);
        if(can_play(s,p,2)) for(int i=305;i<310;i++) a.add(i);
        if(can_play(s,p,3) && has_road_site(b,s,p)) a.add(310);
        if(can_play(s,p,1)) {
            bool empty=false;
            for(int j=0;j<5;j++) empty |= s.bank[j]==0;
            for(int i=311;i<331;i++) {
                int r=b.args[i][0],t=b.args[i][1];
                if(t<0 ? (s.bank[r] && (empty || s.bank[r]==1)) :
                   (s.bank[r]>0 && s.bank[t]>(r==t))) a.add(i);
            }
        }
        if(!s.rolled[p]) { a.add(331); return; }
        a.add(186);
        if(h[0] && h[1]) {
            if(s.nr[p]<15) for(int e=0;e<72;e++) if(road_site(b,s,e,p)) a.add(54+e);
            if(h[2] && h[3] && s.nh[p]<5) {
                Bits sites=s.vacant & s.connected[p];
                while(sites) a.add(b.node_id[1][next_node(sites)]);
            }
        }
        if(h[3]>=2 && h[4]>=3 && s.nc[p]<4)
            for(int j=0;j<s.nh[p];j++) a.add(b.node_id[0][s.houses[p][j]]);
        if(h[2] && h[3] && h[4] && s.deck_n) a.add(180);
        if(total(h)>=2) {
            int ports=0;
            for(int kind=0;kind<2;kind++) {
                int n=kind?s.nc[p]:s.nh[p];
                for(int j=0;j<n;j++) {
                    int port=b.port[kind?s.cities[p][j]:s.houses[p][j]];
                    if(port>=0) ports |= 1<<port;
                }
            }
            for(int i=187;i<247;i++) {
                auto args=b.args[i];
                int rate=(ports&(1<<args[0]))?2:(ports&32)?3:4;
                if(rate==args[2] && h[args[0]]>=rate && s.bank[args[1]]) a.add(i);
            }
        }
    }
}
// The pinned Board tracks edge-simple paths and excludes entry into an enemy
// node. The explicit stack is bounded by the 15 physical roads per seat.
FN int longest(const Board &b,const State &s,int p) {
    int best=0;
    Bits starts=s.connected[p];
    while(starts) {
        int nodes[16], cursor[16]={}, path[16], depth=0;
        nodes[0]=next_node(starts);
        while(depth>=0) {
            if(cursor[depth]==3) { --depth; continue; }
            int n=nodes[depth], e=b.incident[n][cursor[depth]++];
            if(e<0 || s.road[e]!=p+1) continue;
            int to=b.edge[e][0]^b.edge[e][1]^n;
            if(owner(s.building[to])==1-p) continue;
            bool seen=false;
            for(int k=0;k<depth;k++) seen |= path[k]==e;
            if(seen) continue;
            path[depth++]=e;
            cursor[depth]=0;
            nodes[depth]=to;
            if(depth>best) best=depth;
        }
    }
    return best;
}
FN void pay(State &s,int p,int r,int n) {
    s.bank[r]+=n;
    s.hand[p][r]-=n;
}
FN void road_award(State &s,int old) {
    for(int p=0;p<2;p++) s.length[p]=s.board_length[p];
    if(s.award!=old) {
        s.vp[s.award]+=2;
        if(old>=0) s.vp[old]-=2;
    }
}
FN void advance(State &s) { s.actor=s.turn=1-s.actor; ++s.turns; }
FN void step(const Board &b,State &s,int id,int outcome) {
    int p=s.actor,q=1-p, old=s.award;
    auto a=b.args[id];
    if(id<54) {
        int node=a[0], j=0;
        while(s.houses[p][j]!=node) ++j;
        for(;j+1<s.nh[p];j++) s.houses[p][j]=s.houses[p][j+1];
        s.houses[p][--s.nh[p]]=0;
        s.cities[p][s.nc[p]++]=node;
        s.building[node]=p+3;
        s.vp[p]++;
        pay(s,p,3,2); pay(s,p,4,3);
    } else if(id<126) {
        int e=id-54;
        s.road[e]=p+1; s.nr[p]++;
        for(int k=0;k<2;k++) {
            int n=b.edge[e][k];
            if(owner(s.building[n])!=q) s.connected[p] |= bit(n);
        }
        int len=longest(b,s,p);
        if(len>s.board_length[p]) s.board_length[p]=len;
        if(len>=5 && len>s.threshold) { s.award=p; s.threshold=len; }
        if(s.prompt==1) {
            int houses=s.nh[0]+s.nh[1];
            if(houses==1 || houses==3) advance(s);
            s.prompt=houses==4?2:0;
        } else {
            road_award(s,old);
            if(s.free) {
                if(--s.free && !has_road_site(b,s,p)) s.free=0;
            } else { pay(s,p,0,1); pay(s,p,1,1); }
        }
    } else if(id<180) {
        int n=a[0];
        s.houses[p][s.nh[p]++]=n;
        s.building[n]=p+1; s.vp[p]++;
        s.connected[p] |= bit(n);
        s.vacant &= ~(bit(n)|b.adj[n]);
        if(s.prompt==0) {
            if(s.nh[p]==2) for(int j=0;j<3;j++) {
                int t=b.tile[n][j];
                if(t>=0 && b.res[t]>=0) pay(s,p,b.res[t],-1);
            }
            s.prompt=1;
        } else {
            for(int j=0;j<4;j++) pay(s,p,j,1);
            int count=0;
            for(int j=0;j<3;j++) {
                int e=b.incident[n][j];
                if(e>=0 && s.road[e]==q+1) count++;
            }
            if(count==1) s.connected[q] &= ~bit(n);
            if(count==2) {
                // dfs_walk retains the cut vertex at the endpoint of each component.
                s.board_length[q]=longest(b,s,q);
                s.award=s.board_length[0]>=s.board_length[1]?0:1;
                s.threshold=s.board_length[s.award];
            }
            road_award(s,old);
        }
    } else if(id==180) {
        for(int r=2;r<5;r++) pay(s,p,r,1);
        int j=s.deck_n-1;
        if(s.deck[j]!=outcome) {
            j=0; while(s.deck[j]!=outcome) ++j;
        }
        for(;j+1<s.deck_n;j++) s.deck[j]=s.deck[j+1];
        s.deck[--s.deck_n]=0;
        ++s.dev[p][outcome]; ++s.buys[p]; ++s.newcards[p]; ++s.cap[p];
    } else if(id<186) {
        pay(s,p,a[0],1);
        if(--s.discard[p]==0) {
            if(p==0 && s.discard[1]) s.actor=1;
            else { s.actor=s.turn; s.prompt=4; s.moving=1; }
        }
    } else if(id==186) {
        s.rolled[p]=s.used[p]=s.newcards[p]=0;
        for(int j=0;j<4;j++) s.old[p][j]=s.dev[p][j]>0;
        advance(s);
    } else if(id<247) {
        pay(s,p,a[0],a[2]); pay(s,p,a[1],-1);
    } else if(id<304) {
        s.robber=a[0]; s.prompt=2;
        if(a[1]==1) { s.hand[q][outcome]--; s.hand[p][outcome]++; }
    } else if(id<331) {
        int d=id==304?0:id<310?2:id==310?3:1;
        s.dev[p][d]--; s.played[p][d]++; s.used[p]=1;
        if(d==0) {
            s.prompt=4;
            if(s.played[p][0]>=3 && s.army!=p && (s.army<0 || s.played[p][0]>s.played[q][0])) {
                if(s.army>=0) s.vp[q]-=2;
                s.army=p; s.vp[p]+=2;
            }
        } else if(d==2) {
            s.hand[p][a[0]]+=s.hand[q][a[0]]; s.hand[q][a[0]]=0;
        } else if(d==3) s.free=2;
        else { pay(s,p,a[0],-1); if(a[1]>=0) pay(s,p,a[1],-1); }
    } else {
        s.rolled[p]=1;
        if(outcome==7) {
            for(int k=0;k<2;k++) {
                int n=total(s.hand[k]); s.discard[k]=n>7?n/2:0;
            }
            if(s.discard[0] || s.discard[1]) { s.prompt=3; s.actor=s.discard[0]?0:1; }
            else { s.prompt=4; s.moving=1; }
        } else {
            int payout[2][5]={};
            for(int t=0;t<19;t++) if(t!=s.robber && b.number[t]==outcome) {
                Bits ns=b.around[t];
                while(ns) {
                    int house=s.building[next_node(ns)];
                    if(house) payout[owner(house)][b.res[t]]+=1+(house>2);
                }
            }
            for(int r=0;r<5;r++) if(payout[0][r]+payout[1][r]<=s.bank[r])
                for(int k=0;k<2;k++) pay(s,k,r,-payout[k][r]);
        }
    }
    for(int k=0;k<2;k++) {
        if(s.cap[k]>5) s.cap[k]=5;
        if(s.cap[k]>9-s.vp[k]) s.cap[k]=9-s.vp[k];
    }
}
// CPython 3.12 sum() compensates built-in floats. The expectation loops use
// numpy.float64 scalars, whose multiply and addition are separate operations.
struct FloatSum {
    double hi=0, lo=0;
    FN void add(double v) {
        double t=hi+v;
        lo += (hi>=v)?(hi-t)+v:(v-t)+hi; // nonnegative production inputs
        hi=t;
    }
    FN double value() const { return hi+lo; }
};
FN double production(const Board &b,const State &s,int p,bool variety) {
    double rprod[5]={};
    for(int k=0;k<2;k++) {
        int count=k?s.nc[p]:s.nh[p];
        for(int j=0;j<count;j++) {
            int n=k?s.cities[p][j]:s.houses[p][j];
            FloatSum per[5]={};
            for(int v=0;v<3;v++) {
                int t=b.tile[n][v];
                if(t>=0 && t!=s.robber && b.res[t]>=0) per[b.res[t]].add(b.prob[t]);
            }
            for(int r=0;r<5;r++) rprod[r]+=(k+1)*per[r].value();
        }
    }
    int order[]={3,4,2,0,1}, distinct=0;
    FloatSum sum;
    for(int j=0;j<5;j++) { sum.add(rprod[order[j]]); distinct+=rprod[j]!=0; }
    return sum.value()+(variety?distinct*4*(2.778/100):0);
}
FN double leaf(const Board &b,const State &s,int p) {
    int w=winner(s);
    if(w>=0) return w==p?1e18:-1e18;
    int q=1-p;
    Bits layer=s.connected[p], ns=layer, owned=0, tiles=0;
    while(ns) {
        int n=next_node(ns);
        if(owner(s.building[n])==q) continue;
        for(int j=0;j<3;j++) {
            int e=b.incident[n][j];
            if(e>=0 && s.road[e]!=q+1) layer |= bit(b.edge[e][0]^b.edge[e][1]^n);
        }
    }
    for(int k=0;k<2;k++) {
        int count=k?s.nc[p]:s.nh[p];
        for(int j=0;j<count;j++) {
            int n=k?s.cities[p][j]:s.houses[p][j];
            owned |= bit(n);
            for(int h=0;h<3;h++) if(b.tile[n][h]>=0) tiles |= bit(b.tile[n][h]);
        }
    }
    double reach[5]={};
    ns=layer & (owned|s.vacant);
    while(ns) {
        int n=next_node(ns);
        for(int r=0;r<5;r++) reach[r]+=b.base_prod[n][r];
    }
    FloatSum reachable;
    for(int r=0;r<5;r++) reachable.add(reach[r]);
    auto h=s.hand[p];
    double city=((h[3]<2?2-h[3]:0)+(h[4]<3?3-h[4]:0))/5.;
    double house=((!h[3])+(!h[2])+(!h[1])+(!h[0]))/4.;
    int sites=0,ntiles=0;
    ns=s.vacant&s.connected[p];
    while(ns) { ns &= ns-1; ++sites; }
    while(tiles) { tiles &= tiles-1; ++ntiles; }
    return s.vp[p]*3e14+production(b,s,p,true)*1e8-production(b,s,q,false)*1e8
        +reachable.value()*1e4+(2-city-house)/2*100.+sites*1e3+ntiles+total(h)
        +(total(h)>7?-5:0)+s.length[p]*(sites?0.1:10.)+total(s.dev[p])*10.+s.played[p][0]*10.1;
}
struct Chance {
    int n=0, out[11];
    double prob[11];
    FN void add(int v,int count,int denominator) {
        if(count) { out[n]=v; prob[n++]=double(count)/denominator; }
    }
};
FN void chance(const Board &b,const State &s,int id,Chance &c) {
    if(id==331) for(int i=2;i<=12;i++) c.add(i,i<=7?i-1:13-i,36);
    else if(id==180) {
        int count[5]={};
        for(int j=0;j<s.deck_n;j++) count[s.deck[j]]++;
        for(int j=0;j<5;j++) c.add(j,count[j],s.deck_n);
    } else if(id>=247 && id<304 && b.args[id][1]==1) {
        auto h=s.hand[1-s.actor];
        for(int j=0;j<5;j++) c.add(j,h[j],total(h));
    } else c.add(-1,1,1);
}
FN double reply(const Board &b,const State &s,int root) {
    if(winner(s)>=0) return leaf(b,s,root);
    Actions moves;
    legal(b,s,moves);
    bool maximize=s.actor==root;
    double best=maximize?-1e99:1e99;
    for(int j=0;j<moves.n;j++) {
        int id=moves.ids[j];
        Chance c;
        chance(b,s,id,c);
        double value=0;
        for(int k=0;k<c.n;k++) {
            State child=s;
            step(b,child,id,c.out[k]);
            value+=c.prob[k]*leaf(b,child,root);
        }
        if(maximize?value>best:value<best) best=value;
    }
    return best;
}
ENTRY void scores(int n,const Board *boards,const State *worlds,const int *jobs,double *out) {
    EACH(i,n) {
        int board=jobs[3*i], pair=jobs[3*i+1], id=jobs[3*i+2];
        const Board &b=boards[board];
        double value=0;
        for(int w=0;w<2;w++) {
            const State &s=worlds[2*pair+w];
            Chance c;
            chance(b,s,id,c);
            for(int k=0;k<c.n;k++) {
                State child=s;
                step(b,child,id,c.out[k]);
                value+=(c.prob[k]/2.)*reply(b,child,s.actor);
            }
        }
        out[i]=value;
    }
}
ENTRY void transitions(int n,const Board *boards,State *states,const int *ids,const int *outcomes) {
    EACH(i,n) if(ids[i]>=0) step(boards[i],states[i],ids[i],outcomes[i]);
}
ENTRY void masks(int n,const Board *boards,const State *states,unsigned char *mask) {
    EACH(i,n) {
        Actions a;
        legal(boards[i],states[i],a);
        for(int j=0;j<332;j++) mask[332*i+j]=0;
        for(int j=0;j<a.n;j++) mask[332*i+a.ids[j]]=1;
    }
}
ENTRY void observations(int n,const Board *boards,const State *states,const int *indices,const int *seats,float *output) {
    EACH(i,n) {
        int g=indices[i], p=seats[i], q=1-p;
        const State &s=states[g];
        float *x=output+884*i;
        for(int j=0;j<884;j++) x[j]=boards[g].baseline[j];
        // GENERATED_OBSERVATION
    }
}
