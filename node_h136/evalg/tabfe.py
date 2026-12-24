# per start group of the 53-member takes 10-15 family: held, success, end error p50 (mm); new in-fist starts also by start time
import sys,json,numpy as np
R=np.load('/data/jren313/eval_fam/fe/fam_ref.npz',allow_pickle=True); lab=[str(x) for x in R['labels']]
def k0(l): return int(l.split('@')[1]) if '@' in l else 25
G={'from the start (0 s)':range(0,6),'old: fist middle':range(6,24,3),'old: before palm leaves':range(7,24,3),'old: after palm left':range(8,24,3),'NEW in-fist starts (all 27)':range(24,51),
   '  new 0.25 s':[i for i in range(24,51) if k0(lab[i])==38],'  new 0.5 s':[i for i in range(24,51) if k0(lab[i])==50],'  new 0.75 s':[i for i in range(24,51) if k0(lab[i])==63],
   '  new 1.0-1.75 s':[i for i in range(24,51) if k0(lab[i])>=75],'take 18 control':range(51,53)}
for f in sys.argv[1:]:
    Z=np.load(f);p,ok,h=Z['pick'],Z['ok'].astype(bool),Z['held']>0;T=len(Z['rel_mm']);i=np.clip(np.minimum(Z['first'].astype(int),T)-1,0,None);e=Z['rel_mm'][i,np.arange(len(p))]
    print(f.split('/')[-1],'worlds',len(p))
    for nm,g in G.items():
        q=np.isin(p,list(g)); print('   %-28s members %2d | held %3.0f%% | success %5.1f%% | end error p50 %3.0f mm, p10 %3.0f mm'%(nm,len(list(g)),100*h[q].mean(),100*ok[q].mean(),np.median(e[q]),np.percentile(e[q],10)))
    print('   per take, new starts success %:',' '.join('t%d %.0f'%(t,100*ok[np.isin(p,[i for i in range(24,51) if f't{t}_' in lab[i]])].mean()) for t in range(10,16)))
