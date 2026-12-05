import numpy as np, json, math, collections
from sklearn.metrics import roc_auc_score
d=np.load('feats.npz'); M=d['M']; sc=np.load('scores.npz')
uid=M[:,0]; t=M[:,1]; split=M[:,2]; cls=M[:,3]; n=M[:,5]
strata=np.digitize(n,[3,6,15,50]); NS=5
month=((t.astype('datetime64[s]').astype('datetime64[M]')-np.datetime64('2020-09','M')).astype(int))
CL={1:'attip',10:'failed',2:'ato',3:'S1',4:'S2',5:'S3',6:'S4'}   # attip: logins from listed attacker IPs; failed: other failed logins
tr0=(split==0)&(cls==0); cal=(split==1)&(cls==0); te=split==2
names=sorted(set(k.rsplit('_',1)[0] if k[-2]=='_' else k for k in sc.files))
def runs(name): return [k for k in sc.files if (k.rsplit('_',1)[0]==name if k[-2]=='_' else k==name)]
def kq(arr,a):
    m=len(arr); k=math.ceil((m+1)*(1-a))
    if k>m: return np.inf
    return np.sort(arr)[k-1]
def decisions(s,a,method,gamma=0.005):
    """return flags (bool) for all events in test split + tau array"""
    sc_cal=s[cal]; st_cal=strata[cal]
    idx=np.where(te)[0]; flags=np.zeros(len(s),bool); tau=np.full(len(s),np.nan)
    if method=='static':
        th=np.quantile(s[tr0],1-a); flags[idx]=s[idx]>th; tau[idx]=th
    elif method=='global':
        th=kq(sc_cal,a); flags[idx]=s[idx]>th; tau[idx]=th
    elif method=='mondrian':
        ths=np.array([kq(sc_cal[st_cal==k],a) for k in range(NS)])
        flags[idx]=s[idx]>ths[strata[idx]]; tau[idx]=ths[strata[idx]]
    elif method=='aci':
        srt=[np.sort(sc_cal[st_cal==k]) for k in range(NS)]
        al=np.full(NS,a)
        for i in idx:
            k=strata[i]; m=len(srt[k]); aa=min(max(al[k],1.0/(m+1)),0.5)
            kk=math.ceil((m+1)*(1-aa)); th=np.inf if kk>m else srt[k][kk-1]
            flags[i]=s[i]>th; tau[i]=th
            if cls[i]==0: al[k]+=gamma*(a-float(flags[i]))
    return flags,tau
def summarize(s,a,method):
    flags,tau=decisions(s,a,method)
    leg=te&(cls==0); out={}
    out['friction']=float(flags[leg].mean())
    pm=[flags[leg&(month==m)].mean() for m in range(6)]; out['monthly']=[float(x) for x in pm]
    gaps=[]; ps=[]
    for k in range(NS):
        mk=leg&(strata==k); ps.append(float(flags[mk].mean()) if mk.sum()>0 else None)
        if mk.sum()>=300: gaps.append(abs(flags[mk].mean()-a))
    out['stratum']=ps; out['max_gap']=float(max(gaps)); out['mean_gap']=float(np.mean(gaps))
    for c,nm in CL.items():
        mk=te&(cls==c); out['tpr_'+nm]=float(flags[mk].mean())
    return out
res={}
for name in ['freeman','iforest','lgbm','mlp','hf']:
    rr=runs(name); ag=collections.defaultdict(list)
    for r in rr:
        s=sc[r].astype(np.float64)
        leg=te&(cls==0)
        for c,nm in CL.items():
            mk=(cls==2) if c==2 else te&(cls==c); ag['auc_'+nm].append(roc_auc_score(np.r_[np.zeros(leg.sum()),np.ones(mk.sum())],np.r_[s[leg],s[mk]]))
        for a in (0.01,0.05):
            for meth in ('static','global','mondrian','aci'):
                o=summarize(s,a,meth)
                for k,v in o.items(): ag[f'{a}|{meth}|{k}'].append(v)
    res[name]={k:(np.mean(v,0).tolist(),np.std(v,0).tolist()) for k,v in ag.items()}
    res[name]['nruns']=len(rr)
json.dump(res,open('results.json','w'),indent=1)
print('counts test:',{CL.get(c,'legit'):int((te&(cls==c)).sum()) for c in [0]+list(CL)})
for name in res:
    r=res[name]
    print(name,'AUC',{nm:round(r['auc_'+nm][0],3) for nm in CL.values()})
for a in (0.01,0.05):
    print('alpha',a)
    for name in res:
        for meth in ('static','global','mondrian','aci'):
            r=res[name]
            print(f"{name:8s}{meth:9s} fr={r[f'{a}|{meth}|friction'][0]:.4f} maxgap={r[f'{a}|{meth}|max_gap'][0]:.4f} tprAttip={r[f'{a}|{meth}|tpr_attip'][0]:.3f} S2={r[f'{a}|{meth}|tpr_S2'][0]:.3f} S3={r[f'{a}|{meth}|tpr_S3'][0]:.3f} S4={r[f'{a}|{meth}|tpr_S4'][0]:.3f} ato={r[f'{a}|{meth}|tpr_ato'][0]:.3f}")
