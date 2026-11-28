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
FN int owner(int building) { return building ? (building-1)%4 : -1; }
FN int winner(const State &s) {
    for (int p=3;p>=0;--p) if (s.vp[p]+s.dev[p][4]>=10) return p;
    return -1;
}
FN bool can_play(const State &s,int p,int d) {
    return !s.used[p] && s.dev[p][d] && s.old[p][d];
}
struct Actions {
    short ids[370];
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
    int p=s.actor;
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
        Bits enemy[4]={};
        for(int r=1;r<4;r++) {
            int v=(p+r)%4;
            if(!total(s.hand[v])) continue;
            for(int j=0;j<s.nh[v];j++) enemy[r] |= bit(s.houses[v][j]);
            for(int j=0;j<s.nc[v];j++) enemy[r] |= bit(s.cities[v][j]);
        }
        for(int i=247;i<342;i++) {
            int tile=b.args[i][0], v=b.args[i][1];
            Bits around=b.around[tile];
            if(tile!=s.robber && (v<0 ? !(around&(enemy[1]|enemy[2]|enemy[3])) : bool(around&enemy[v]))) a.add(i);
        }
    } else {
        if(can_play(s,p,0)) a.add(342);
        if(can_play(s,p,2)) for(int i=343;i<348;i++) a.add(i);
        if(can_play(s,p,3) && has_road_site(b,s,p)) a.add(348);
        if(can_play(s,p,1)) {
            bool empty=false;
            for(int j=0;j<5;j++) empty |= s.bank[j]==0;
            for(int i=349;i<369;i++) {
                int r=b.args[i][0],t=b.args[i][1];
                if(t<0 ? (s.bank[r] && (empty || s.bank[r]==1)) :
                   (s.bank[r]>0 && s.bank[t]>(r==t))) a.add(i);
            }
        }
        if(!s.rolled[p]) { a.add(369); return; }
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
            if(s.building[to] && owner(s.building[to])!=p) continue;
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
    for(int p=0;p<4;p++) s.length[p]=s.board_length[p];
    if(s.award!=old) {
        s.vp[s.award]+=2;
        if(old>=0) s.vp[old]-=2;
    }
}
FN void advance(State &s) { s.actor=s.turn=(s.actor+1)%4; ++s.turns; }
FN void step(const Board &b,State &s,int id,int outcome) {
    int p=s.actor, old=s.award;
    auto a=b.args[id];
    if(id<54) {
        int node=a[0], j=0;
        while(s.houses[p][j]!=node) ++j;
        for(;j+1<s.nh[p];j++) s.houses[p][j]=s.houses[p][j+1];
        s.houses[p][--s.nh[p]]=0;
        s.cities[p][s.nc[p]++]=node;
        s.building[node]=p+5;
        s.vp[p]++;
        pay(s,p,3,2); pay(s,p,4,3);
    } else if(id<126) {
        int e=id-54;
        s.road[e]=p+1; s.nr[p]++;
        for(int k=0;k<2;k++) {
            int n=b.edge[e][k];
            if(!s.building[n] || owner(s.building[n])==p) s.connected[p] |= bit(n);
        }
        int len=longest(b,s,p);
        if(len>s.board_length[p]) s.board_length[p]=len;
        if(len>=5 && len>s.threshold) { s.award=p; s.threshold=len; }
        if(s.prompt==1) {
            int houses=s.nh[0]+s.nh[1]+s.nh[2]+s.nh[3];
            if(houses<4) advance(s);
            if(houses>4 && houses<8) {s.actor=s.turn=(p+3)%4; ++s.turns;}
            s.prompt=houses==8?2:0;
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
            for(int q=0;q<4;q++) if(q!=p){
            int count=0;
            for(int j=0;j<3;j++) {
                int e=b.incident[n][j];
                if(e>=0 && s.road[e]==q+1) count++;
            }
            if(count==1) s.connected[q] &= ~bit(n);
            if(count==2) {
                // dfs_walk retains the cut vertex at the endpoint of each component.
                s.board_length[q]=longest(b,s,q);
                s.award=0; for(int z=1;z<4;z++) if(s.board_length[z]>s.board_length[s.award]) s.award=z;
                s.threshold=s.board_length[s.award];
            }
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
            int next=p+1; while(next<4 && !s.discard[next]) ++next;
            if(next<4) s.actor=next;
            else { s.actor=s.turn; s.prompt=4; s.moving=1; }
        }
    } else if(id==186) {
        s.rolled[p]=s.used[p]=s.newcards[p]=0;
        for(int j=0;j<4;j++) s.old[p][j]=s.dev[p][j]>0;
        advance(s);
    } else if(id<247) {
        pay(s,p,a[0],a[2]); pay(s,p,a[1],-1);
    } else if(id<342) {
        s.robber=a[0]; s.prompt=2;
        if(a[1]>0) { int q=(p+a[1])%4; s.hand[q][outcome]--; s.hand[p][outcome]++; }
    } else if(id<369) {
        int d=id==342?0:id<348?2:id==348?3:1;
        s.dev[p][d]--; s.played[p][d]++; s.used[p]=1;
        if(d==0) {
            s.prompt=4;
            if(s.played[p][0]>=3 && s.army!=p && (s.army<0 || s.played[p][0]>s.played[s.army][0])) {
                if(s.army>=0) s.vp[s.army]-=2;
                s.army=p; s.vp[p]+=2;
            }
        } else if(d==2) {
            for(int q=0;q<4;q++) if(q!=p){s.hand[p][a[0]]+=s.hand[q][a[0]]; s.hand[q][a[0]]=0;}
        } else if(d==3) s.free=2;
        else { pay(s,p,a[0],-1); if(a[1]>=0) pay(s,p,a[1],-1); }
    } else {
        s.rolled[p]=1;
        if(outcome==7) {
            for(int k=0;k<4;k++) {
                int n=total(s.hand[k]); s.discard[k]=n>7?n/2:0;
            }
            int k=0; while(k<4 && !s.discard[k]) ++k;
            if(k<4) {s.prompt=3; s.actor=k;}
            else { s.prompt=4; s.moving=1; }
        } else {
            int payout[4][5]={};
            for(int t=0;t<19;t++) if(t!=s.robber && b.number[t]==outcome) {
                Bits ns=b.around[t];
                while(ns) {
                    int house=s.building[next_node(ns)];
                    if(house) payout[owner(house)][b.res[t]]+=1+(house>4);
                }
            }
            for(int r=0;r<5;r++) if(payout[0][r]+payout[1][r]+payout[2][r]+payout[3][r]<=s.bank[r])
                for(int k=0;k<4;k++) pay(s,k,r,-payout[k][r]);
        }
    }
    for(int k=0;k<4;k++) {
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
    Bits layer=s.connected[p], ns=layer, owned=0, tiles=0;
    while(ns) {
        int n=next_node(ns);
        if(s.building[n] && owner(s.building[n])!=p) continue;
        for(int j=0;j<3;j++) {
            int e=b.incident[n][j];
            if(e>=0 && (!s.road[e] || s.road[e]==p+1)) layer |= bit(b.edge[e][0]^b.edge[e][1]^n);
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
    return s.vp[p]*3e14+production(b,s,p,true)*1e8-(production(b,s,(p+1)%4,false)+production(b,s,(p+2)%4,false)+production(b,s,(p+3)%4,false))*(1e8/3.)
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
    if(id==369) for(int i=2;i<=12;i++) c.add(i,i<=7?i-1:13-i,36);
    else if(id==180) {
        int count[5]={};
        for(int j=0;j<s.deck_n;j++) count[s.deck[j]]++;
        for(int j=0;j<5;j++) c.add(j,count[j],s.deck_n);
    } else if(id>=247 && id<342 && b.args[id][1]>0) {
        auto h=s.hand[(s.actor+b.args[id][1])%4];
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
        for(int j=0;j<370;j++) mask[370*i+j]=0;
        for(int j=0;j<a.n;j++) mask[370*i+a.ids[j]]=1;
    }
}
// Extra CPU entry points compiled alongside the frozen rules and generated ABI.
template<int D> inline double exact_value(const Board &b,const State &s,int root) {
    if constexpr(D==0) return leaf(b,s,root);
    else if constexpr(D==1) return reply(b,s,root);
    else {
        if(winner(s)>=0) return leaf(b,s,root);
        Actions moves; legal(b,s,moves);
        bool maximize=s.actor==root;
        double best=maximize?-1e99:1e99;
        for(int j=0;j<moves.n;++j){
            int a=moves.ids[j]; Chance c; chance(b,s,a,c);
            double v=0;
            for(int k=0;k<c.n;++k){
                State child=s; step(b,child,a,c.out[k]);
                v+=c.prob[k]*exact_value<D-1>(b,child,root);
            }
            if(maximize?v>best:v<best) best=v;
        }
        return best;
    }
}
template<int D> void exact_scores(int n,const Board *boards,const State *worlds,const int *jobs,double *out) {
    for(int i=0;i<n;++i){
        int board=jobs[3*i], pair=jobs[3*i+1], a=jobs[3*i+2];
        const Board &b=boards[board]; double v=0;
        for(int w=0;w<2;++w){
            const State &s=worlds[2*pair+w]; Chance c; chance(b,s,a,c);
            for(int k=0;k<c.n;++k){
                State child=s; step(b,child,a,c.out[k]);
                v+=(c.prob[k]/2.)*exact_value<D-1>(b,child,s.actor);
            }
        }
        out[i]=v;
    }
}
ENTRY void scores3(int n,const Board*b,const State*s,const int*j,double*out){exact_scores<3>(n,b,s,j,out);}

ENTRY void observations(int,const Board*,const State*,const int*,const int*,float*){}
// SplitMix64 and unbiased integer sampling for determinization shuffles.
struct Stream {
    unsigned long long state;
    unsigned long long draw() {
        auto z=(state+=0x9e3779b97f4a7c15ULL);
        z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL;
        return z^(z>>31);
    }
    int below(unsigned long long n) {
        auto lo=(0ULL-n)%n, v=draw();while(v<lo)v=draw();return v%n;
    }
};
ENTRY void features(const Board &b,const State &s,float *x) {
    int p=s.actor;
    for(int t=0;t<19;t++) {
        for(int r=-1;r<5;r++) *x++=b.res[t]==r;
        for(int n=2;n<=12;n++) *x++=b.number[t]==n;
        *x++=s.robber==t;
    }
    for(int n=0;n<54;n++) {
        for(int r=0;r<6;r++) *x++=b.port[n]==r;
        for(int i=0;i<4;i++) for(int k=0;k<2;k++) *x++=s.building[n]==1+(p+i)%4+4*k;
    }
    for(int e=0;e<72;e++) for(int i=0;i<4;i++) *x++=s.road[e]==1+(p+i)%4;
    for(int i=0;i<4;i++) {
        int q=(p+i)%4;
        for(int r=0;r<5;r++) *x++=s.hand[q][r]/19.f;
        for(int d=0;d<5;d++) *x++=s.played[q][d]/14.f;
        *x++=s.vp[q]/10.f; *x++=s.buys[q]/25.f; *x++=s.newcards[q]/5.f;
        *x++=s.award==q; *x++=s.army==q; *x++=s.turn==q;
        *x++=s.discard[q]/20.f; *x++=s.length[q]/15.f;
    }
    for(int d=0;d<5;d++) {*x++=s.dev[p][d]/14.f; *x++=s.old[p][d]; *x++=s.bank[d]/19.f;}
    for(int j=0;j<5;j++) *x++=s.prompt==j;
    *x++=s.rolled[p]; *x++=s.used[p]; *x++=s.free/2.f; *x++=s.turns/1000.f;
}
ENTRY int decide4(const Board &b,const State &s,unsigned long long seed,int depth,double *scores_out) {
    int p=s.actor;
    int stock[]={14,2,2,2,5},cards[25],n=0;
    for(int d=0;d<5;d++){
        stock[d]-=s.dev[p][d];
        for(int q=0;q<4;q++)stock[d]-=s.played[q][d];
        if(stock[d]<0)return -2;
        for(int i=0;i<stock[d];i++)cards[n++]=d;
    }
    Actions legal_ids;legal(b,s,legal_ids);
    State worlds[2];
    Stream rng{seed};
    for(auto &w:worlds){
        bool ok=false;
        for(int attempt=0;attempt<10000 && !ok;attempt++){
            w=s;int pos=0;ok=true;for(int k=n-1;k>0;k--){int j=rng.below(k+1),v=cards[j];cards[j]=cards[k];cards[k]=v;}
            for(int offset=1;offset<=3;offset++){
                int q=(p+offset)%4, count=s.buys[q]-total(s.played[q]);
                for(int d=0;d<5;d++)w.dev[q][d]=w.old[q][d]=0;
                if(count<0||pos+count>n||s.newcards[q]>count)return -2;
                for(int i=0;i<count;i++){
                    int d=cards[pos++];w.dev[q][d]++;
                    if(d<4 && i<count-s.newcards[q]) w.old[q][d]=1;
                }
                if(w.dev[q][4]>s.cap[q]||s.vp[q]+w.dev[q][4]>=10)ok=false;
            }
            w.deck_n=n-pos;for(int i=0;i<25;i++)w.deck[i]=i<w.deck_n?cards[pos+i]:0;
        }
        if(!ok)return -2;
    }
    double best=-1e99;int choice=-1;
    for(int j=0;j<legal_ids.n;j++){
        int id=legal_ids.ids[j],job[]={0,0,id};double v;
        if(depth==2)exact_scores<2>(1,&b,worlds,job,&v);
        else exact_scores<3>(1,&b,worlds,job,&v);
        scores_out[id]=v;
        if(v>best || (v==best && id<choice)){best=v;choice=id;}
    }
    return choice;
}
ENTRY void luck4(const Board &b,const State &s,int rolled,double *balance){
    int demand[13][4][5]={};
    for(int t=0;t<19;t++)if(t!=s.robber && b.res[t]>=0){
        auto ns=b.around[t];
        while(ns){int h=s.building[next_node(ns)];if(h)demand[b.number[t]][owner(h)][b.res[t]]+=1+(h>4);}
    }
    for(int d=2;d<=12;d++)for(int r=0;r<5;r++){
        int sum=0;for(int p=0;p<4;p++)sum+=demand[d][p][r];
        if(sum>s.bank[r])continue;
        for(int p=0;p<4;p++)balance[p]+=((d==rolled)-(6-(d<7?7-d:d-7))/36.)*demand[d][p][r];
    }
}
ENTRY double leaf4(const Board &b,const State &s,int root){return leaf(b,s,root);}
