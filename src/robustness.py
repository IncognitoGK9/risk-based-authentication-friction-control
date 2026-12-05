"""Robustness of the attack and of BAS (login data). Run from the work directory: python ../src/robustness.py robust.json
(1) attack with every seed of every scorer and 20 attack times; (2) sensitivity of BAS to its floor, step size and cap."""
import numpy as np, json, sys, os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'experiments.py')).read().split("NAMES=['freeman'")[0])
def attack(s,k,a,J,t0,gamma,lo=None,hi=None,cap=False):
    srt=np.sort(s[cal&(st5==k)]); m=len(srt); ii=np.where(te&(st5==k))[0]; al=a; inj=False; fl=np.zeros(len(s),bool); last={}
    def upd(al,e):
        v=al+gamma*(a-e); return min(max(v,lo),hi) if lo is not None else v
    for i in ii:
        if (not inj) and t[i]>=t0:
            inj=True
            for _ in range(J): al=upd(al,float(np.inf>kq(srt,min(max(al,1/(m+1)),0.5))))
        if t[i]>=t0+7*86400: break
        fl[i]=s[i]>kq(srt,min(max(al,1/(m+1)),0.5))
        if cls[i]==0:
            if cap==2 or (cap and fl[i]):
                if last.get(uid[i])==day[i]: continue
                last[uid[i]]=day[i]
            al=upd(al,float(fl[i]))
    w=te&(st5==k)&(t>=t0); w1=w&(t<t0+86400); w7=w&(t<t0+7*86400)
    return float(fl[w1&(cls==4)].mean()),float(fl[w7&(cls==4)].mean()),float(fl[w1&(cls==3)].mean())
t_start=t[te].min(); starts=[t_start+x*86400 for x in range(14,154,7)]; a=0.05; out={'attack':{},'sens':{},'n_times':len(starts)}
for name in sc.files:
    s=sc[name].astype(np.float64)
    for lab,kw in (('ACI',dict(gamma=0.005)),('BAS',dict(gamma=a/10,lo=a/4,hi=4*a,cap=2))):
        for J in (0,25,100):
            r=np.array([[attack(s,k,a,J,t0,**kw) for t0 in starts] for k in (0,2)])   # strata x times x 3
            v=np.nanmean(r,0)                                                            # mean over strata, per time
            out['attack'][f'{name}|{lab}|{J}']=dict(S2_1=float(np.nanmean(v[:,0])),S2_1_sd=float(np.nanstd(v[:,0])),S2_7=float(np.nanmean(v[:,1])),S1_1=float(np.nanmean(v[:,2])),S2_1_min=float(np.nanmin(v[:,0])),S2_1_max=float(np.nanmax(v[:,0])))
    print('attack',name,flush=True)
VAR=[('BAS (α/4, α/10, cap: all)',dict(lo=a/4,hi=4*a,gamma=a/10,cap=2)),('cap: challenged only',dict(lo=a/4,hi=4*a,gamma=a/10,cap=1)),('floor α/2',dict(lo=a/2,hi=4*a,gamma=a/10,cap=2)),('floor α/8',dict(lo=a/8,hi=4*a,gamma=a/10,cap=2)),
     ('step α/20',dict(lo=a/4,hi=4*a,gamma=a/20,cap=2)),('step α/5',dict(lo=a/4,hi=4*a,gamma=a/5,cap=2)),('no cap',dict(lo=a/4,hi=4*a,gamma=a/10,cap=False)),('ceiling 2α',dict(lo=a/4,hi=2*a,gamma=a/10,cap=2))]
st3=[t_start+x*86400 for x in (20,50,80,110,140)]
for lab,kw in VAR:
    fr=[];gap=[];s2=[];att=[]
    for name in ('freeman','iforest','lgbm_0','mlp_0','hf_0'):
        s=sc[name].astype(np.float64); fl,_=control(s,a,'aci',**kw); o=summ(fl,a); fr.append(o['friction']); gap.append(o['max_stratum_gap']); s2.append(o['S2'])
        if name in ('lgbm_0','mlp_0','hf_0'): att.append(np.mean([attack(s,k,a,100,t0,**kw)[0] for k in (0,2) for t0 in st3]))
    out['sens'][lab]=dict(fr_min=min(fr),fr_max=max(fr),gap_max=max(gap),S2=s2,att_min=float(min(att)),att_max=float(max(att)))
    print('sens',lab,flush=True)
json.dump(out,open(sys.argv[1],'w'),indent=1)
