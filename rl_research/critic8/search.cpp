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
ENTRY void scores5(int n,const Board*b,const State*s,const int*j,double*out){exact_scores<5>(n,b,s,j,out);}
ENTRY void production(int n,const Board *boards,const State *states,const int *rolled,double *out){
    for(int i=0;i<n;++i){
        double *v=out+i*20;
        for(int j=0;j<20;j++) v[j]=0;
        if(rolled[i]<2) continue;
        const Board &b=boards[i]; const State &s=states[i]; int demand[13][2][5]={};
        for(int t=0;t<19;t++){
            int r=b.res[t],d=b.number[t]; if(t==s.robber || r<0 || d==7) continue;
            Bits ns=b.around[t];
            while(ns){int h=s.building[next_node(ns)]; if(h) demand[d][owner(h)][r]+=1+(h>2);}
        }
        for(int d=2;d<=12;d++) for(int r=0;r<5;r++){
            if(demand[d][0][r]+demand[d][1][r]>s.bank[r]) continue;
            for(int p=0;p<2;p++){
                int k=p*5+r;
                int q=demand[d][p][r];
                v[k]+=q*(d<=7?d-1:13-d)/36.;
                if(d==rolled[i]) v[10+k]=q;
            }
        }
    }
}
