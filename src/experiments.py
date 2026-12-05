"""Main experiments. Run from the work directory holding feats.npz and scores.npz:
    python experiments.py out.json figdir
(1) friction control compared at equal target: static, split, Mondrian, monthly recalibration, rolling window,
    global ACI, Mondrian+ACI, bounded adaptive step-up (BAS), random;
(2) threshold-inflation attack against ACI and BAS;  (3) saturation, clip term, per-user concentration."""
import numpy as np, json, math, bisect, collections, sys, os
d=np.load('feats.npz'); M=d['M']; sc=np.load('scores.npz')
uid,t,split,cls,nh=M[:,0],M[:,1],M[:,2],M[:,3],M[:,5]
st5=np.digitize(nh,[3,6,15,50]); te=split==2; cal=(split==1)&(cls==0); tr0=(split==0)&(cls==0); leg=te&(cls==0)
idx=np.where(te)[0]; day=(t//86400).astype(np.int64)
month=((t.astype('datetime64[s]').astype('datetime64[M]')-np.datetime64('2020-09','M')).astype(int))
week=((t-t[te].min())//(7*86400)).astype(int)
CL={2:'ATO',3:'S1',4:'S2',5:'S3',6:'S4'}
def kq(srt,a):
    m=len(srt); kk=math.ceil((m+1)*(1-a)); return np.inf if kk>m else srt[max(kk,1)-1]
def control(s,a,method,strat=True,gamma=0.005,lo=None,hi=None,cap=False,W=500,seed=0):
    st=st5 if strat else np.zeros(len(s),int); NS=int(st.max())+1
    fl=np.zeros(len(s),bool); info={}
    if method=='static': fl[idx]=s[idx]>np.quantile(s[tr0],1-a)
    elif method=='split':
        ths=np.array([kq(np.sort(s[cal&(st==k)]),a) for k in range(NS)]); fl[idx]=s[idx]>ths[st[idx]]
    elif method=='random': fl[idx]=np.random.default_rng(seed).random(len(idx))<a
    elif method=='monthly':
        nxt=t[idx[0]]; ths=None
        for i in idx:
            if t[i]>=nxt:
                past=(cls==0)&(t<nxt)&(t>=nxt-61*86400); ths=[kq(np.sort(s[past&(st==k)]),a) for k in range(NS)]; nxt+=30*86400
            fl[i]=s[i]>ths[st[i]]
    elif method=='roll':
        win=[collections.deque(s[cal&(st==k)][-W:].tolist(),maxlen=W) for k in range(NS)]; srt=[sorted(w) for w in win]
        for i in idx:
            k=st[i]; fl[i]=s[i]>kq(srt[k],a)
            if cls[i]==0:
                if len(win[k])==W: del srt[k][bisect.bisect_left(srt[k],win[k][0])]
                win[k].append(s[i]); bisect.insort(srt[k],s[i])
    elif method=='aci':
        srt=[np.sort(s[cal&(st==k)]) for k in range(NS)]; al=np.full(NS,a); clip=np.zeros(NS); sat=0; last={}; dS1=np.zeros(NS); dS0=np.zeros(NS); nfed=np.zeros(NS)
        for i in idx:
            k=st[i]; m=len(srt[k]); sat+=al[k]<=1/(m+1)
            fl[i]=s[i]>kq(srt[k],min(max(al[k],1/(m+1)),0.5))
            if cls[i]==0:
                if cap==2 or (cap and fl[i]):   # cap=1: an account's challenged logins move the level at most once per day; cap=2: all of its logins
                    if last.get(uid[i])==day[i]:
                        if fl[i]: dS1[k]+=1
                        else: dS0[k]+=1
                        nfed[k]+=1; continue
                    last[uid[i]]=day[i]
                nfed[k]+=1
                v=al[k]+gamma*(a-float(fl[i]))
                if lo is not None:
                    w=min(max(v,lo),hi); clip[k]+=w-v; v=w
                al[k]=v
        info=dict(al_final=al.tolist(),C=clip.tolist(),S1=dS1.tolist(),S0=dS0.tolist(),T=nfed.tolist(),saturated=float(sat/len(idx)),clip_pp=(100*clip/gamma/np.array([max(1,(leg&(st==k)).sum()) for k in range(NS)])).tolist())
    return fl,info
def summ(fl,a):
    o=dict(friction=float(fl[leg].mean()),max_stratum_gap=float(max(abs(fl[leg&(st5==k)].mean()-a) for k in range(5))))
    o['mean_week_gap']=float(np.mean([abs(fl[leg&(week==w)].mean()-a) for w in range(week[leg].max()+1) if (leg&(week==w)).sum()>=500]))
    o['max_month_gap']=float(max(abs(fl[leg&(month==m)].mean()-a) for m in range(6)))
    for c,nm in CL.items(): o[nm]=float(fl[te&(cls==c)].mean())
    return o
def runs(name): return [k for k in sc.files if (k.rsplit('_',1)[0]==name if k[-2]=='_' else k==name)]
def bas(a): return dict(method='aci',gamma=a/10,lo=a/4,hi=4*a,cap=2)   # BAS: per-account cap on all feedback (revision 2; revision 1 capped challenged feedback only)
def METHODS(a): return [('Static',dict(method='static')),('Split conformal',dict(method='split',strat=False)),('Mondrian conformal',dict(method='split')),
  ('Monthly recalibration',dict(method='monthly')),('Rolling window (500)',dict(method='roll')),('Global ACI',dict(method='aci',strat=False)),
  ('Mondrian+ACI',dict(method='aci')),('BAS (proposed)',bas(a)),('Random',dict(method='random'))]
NAMES=['freeman','iforest','lgbm','mlp','hf']; out={'main':{}}
for a in (0.05,0.01):
    for name in NAMES:
        for lab,kw in METHODS(a):
            ag=collections.defaultdict(list)
            for r in runs(name):
                fl,info=control(sc[r].astype(np.float64),a,**kw); o=summ(fl,a)
                if 'saturated' in info: o['saturated']=info['saturated']; o['max_clip_pp']=float(np.max(np.abs(info['clip_pp'])))
                for k,v in o.items(): ag[k].append(v)
            out['main'][f'{a}|{name}|{lab}']={k:float(np.mean(v)) for k,v in ag.items()}
            out.setdefault('main_sd',{})[f'{a}|{name}|{lab}']={k:float(np.std(v)) for k,v in ag.items()}   # spread over the seeds of the scorer (0 for deterministic scorers)
        print(a,name,flush=True)
# ---- per-user concentration (Mondrian+ACI, 5%) ----
u_all=np.unique(uid[leg]); inv=np.searchsorted(u_all,uid[leg]); den=np.bincount(inv,minlength=len(u_all)); out['users']={}
for name in ('lgbm_0','hf_0'):
    fl,_=control(sc[name].astype(np.float64),0.05,'aci'); num=np.bincount(inv,weights=fl[leg].astype(float),minlength=len(u_all)); big=den>=20; r=num[big]/den[big]
    out['users'][name]=dict(n_users=int(big.sum()),never=float((r==0).mean()),over20=float((r>0.2).mean()),top5_share=float(np.sort(num)[::-1][:len(num)//20].sum()/num.sum()))
# ---- threshold-inflation attack ----
def attack(s,k,a,J,t0,gamma,lo=None,hi=None,cap=False,ndays=14):
    srt=np.sort(s[cal&(st5==k)]); m=len(srt); ii=np.where(te&(st5==k))[0]; al=a; inj=False; fl=np.zeros(len(s),bool); last={}
    def upd(al,e):
        v=al+gamma*(a-e); return min(max(v,lo),hi) if lo is not None else v
    for i in ii:
        if (not inj) and t[i]>=t0:
            inj=True
            for _ in range(J):   # poisoned logins: score above every calibration score, confirmed as legitimate
                e=float(np.inf>kq(srt,min(max(al,1/(m+1)),0.5))); al=upd(al,e)
        fl[i]=s[i]>kq(srt,min(max(al,1/(m+1)),0.5))
        if cls[i]==0:
            if cap==2 or (cap and fl[i]):
                if last.get(uid[i])==day[i]: continue
                last[uid[i]]=day[i]
            al=upd(al,float(fl[i]))
    res={}
    for h in (1,7):
        w=te&(st5==k)&(t>=t0)&(t<t0+h*86400); res[f'S1_{h}']=float(fl[w&(cls==3)].mean()); res[f'S2_{h}']=float(fl[w&(cls==4)].mean()); res[f'fr_{h}']=float(fl[w&(cls==0)].mean())
    res['daily_S2']=[float(fl[te&(st5==k)&(cls==4)&(t>=t0+dd*86400)&(t<t0+(dd+1)*86400)].mean()) for dd in range(ndays)]
    return res
t_start=t[te].min(); starts=[t_start+x*86400 for x in (20,50,80,110,140)]; out['attack']={}; a=0.05
for name in ('freeman','iforest','lgbm_0','mlp_0','hf_0'):
    s=sc[name].astype(np.float64)
    for k in (0,2):
        for lab,kw in (('ACI',dict(gamma=0.005)),('BAS',dict(gamma=a/10,lo=a/4,hi=4*a,cap=2))):
            for J in (0,5,11,25,100):
                rs=[attack(s,k,a,J,t0,**kw) for t0 in starts]
                o={q:float(np.nanmean([r[q] for r in rs])) for q in rs[0] if q!='daily_S2'}; o['daily_S2']=np.nanmean([r['daily_S2'] for r in rs],0).tolist()
                out['attack'][f'{name}|{k}|{lab}|{J}']=o
    print('attack',name,flush=True)
# detection floor of BAS: TPR at the fixed threshold Q_k(alpha/4)
out['floor']={}
for name in ('freeman','iforest','lgbm_0','mlp_0','hf_0'):
    s=sc[name].astype(np.float64); ths=np.array([kq(np.sort(s[cal&(st5==k)]),a/4) for k in range(5)]); f=s>ths[st5]
    out['floor'][name]={nm:float(f[te&(cls==c)].mean()) for c,nm in CL.items()}
json.dump(out,open(sys.argv[1],'w'),indent=1)
print('done')
