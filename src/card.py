"""Card-transaction data: friction rules, threshold-inflation attack and BAS (no account identifiers, so BAS runs without the cap).
Usage: python src/card.py data/second/creditcard.csv work/card.json"""
import sys, json, math, bisect, collections, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPClassifier
df=pd.read_csv(sys.argv[1]).sort_values('Time',kind='stable').reset_index(drop=True)
T=df.Time.values; y=df.Class.values; X=np.c_[df[[f'V{i}' for i in range(1,29)]].values,np.log1p(df.Amount.values)].astype(np.float32); amt=df.Amount.values
tmax=T.max(); split=np.where(T<0.5*tmax,0,np.where(T<0.7*tmax,1,2)); tr0=(split==0)&(y==0); cal=(split==1)&(y==0); te=split==2; leg=te&(y==0); fraud=te&(y==1)
strata=np.digitize(amt,np.quantile(amt[tr0],[0.2,0.4,0.6,0.8])); NS=5; idx=np.where(te)[0]
def kq(srt,a):
    m=len(srt); kk=math.ceil((m+1)*(1-a)); return np.inf if kk>m else srt[max(kk,1)-1]
def run(s,a,method,gamma=0.005,lo=None,hi=None,W=500,J=0,t0=None,probe=(),P=None):
    """returns flags and, for each probe time, the thresholds in force (per stratum)"""
    fl=np.zeros(len(s),bool); srt=[np.sort(s[cal&(strata==k)]) for k in range(NS)]; ths_at={}
    if method=='static': fl[idx]=s[idx]>np.quantile(s[tr0],1-a); return fl,ths_at
    if method=='split': th=kq(np.sort(s[cal]),a); fl[idx]=s[idx]>th; return fl,ths_at
    if method=='random': fl[idx]=np.random.default_rng(0).random(len(idx))<a; return fl,ths_at
    if method=='roll':
        win=[collections.deque(s[cal&(strata==k)][-W:].tolist(),maxlen=W) for k in range(NS)]; rs=[sorted(w) for w in win]
        for i in idx:
            k=strata[i]; fl[i]=s[i]>kq(rs[k],a)
            if y[i]==0:
                del rs[k][bisect.bisect_left(rs[k],win[k][0])]; win[k].append(s[i]); bisect.insort(rs[k],s[i])
        return fl,ths_at
    al=np.full(NS,a); inj=False; pending=sorted(probe)
    def upd(v,e):
        v=v+gamma*(a-e); return min(max(v,lo),hi) if lo is not None else v
    th=lambda k: kq(srt[k],min(max(al[k],1/(len(srt[k])+1)),0.5))
    for i in idx:
        if J and (not inj) and T[i]>=t0:
            inj=True
            for k in range(NS):
                for p in (P[k][:J] if P is not None else [np.inf]*J): al[k]=upd(al[k],float(p>th(k)))   # P: scores of the poisoned feedbacks (default +infinity)
        while pending and T[i]>=pending[0]: ths_at[pending.pop(0)]=[th(k) for k in range(NS)]
        k=strata[i]; fl[i]=s[i]>th(k)
        if y[i]==0: al[k]=upd(al[k],float(fl[i]))
    return fl,ths_at
scores={}
scores['iforest']=[-IsolationForest(n_estimators=200,random_state=0,n_jobs=2).fit(X[tr0]).decision_function(X)]
trn=split==0; mu,sd=X[trn].mean(0),X[trn].std(0)+1e-6; Xn=(X-mu)/sd; scores['lgbm']=[]; scores['mlp']=[]
for seed in range(3):
    scores['lgbm'].append(lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=31,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=seed,n_jobs=2,verbose=-1).fit(X[trn],y[trn]).predict_proba(X)[:,1])
    scores['mlp'].append(MLPClassifier((64,32),max_iter=60,random_state=seed,early_stopping=True).fit(Xn[trn],y[trn]).predict_proba(Xn)[:,1])
def realistic_poison(s,rng,Jmax=100):
    """Poisoned transactions: scores of known frauds from the training and calibration periods (the attacker mimics fraud, the test frauds are not used), per stratum."""
    out=[]
    for k in range(NS):
        pool=np.where((y==1)&(split<2)&(strata==k))[0]
        if len(pool)<5: pool=np.where((y==1)&(split<2))[0]
        out.append(s[rng.choice(pool,Jmax)])
    return out
a=0.05; RULES=[('Static',dict(method='static')),('Split conformal',dict(method='split')),('Rolling window (500)',dict(method='roll')),('Mondrian+ACI',dict(method='aci')),('BAS (no cap)',dict(method='aci',gamma=a/10,lo=a/4,hi=4*a)),('Random',dict(method='random'))]
t_te=0.7*tmax; starts=[t_te+f*(tmax-t_te) for f in (0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8)]; out={'meta':dict(legit_test=int(leg.sum()),fraud_test=int(fraud.sum()),test_hours=float((tmax-t_te)/3600),legit_per_stratum=[int((leg&(strata==k)).sum()) for k in range(NS)])}
def cf(s,ths): return float(np.mean([s[i]>ths[strata[i]] for i in np.where(fraud)[0]]))   # share of all test frauds above the thresholds in force
for name,lst in scores.items():
    ag=collections.defaultdict(list)
    for s in lst:
        s=s.astype(np.float64)
        for lab,kw in RULES:
            fl,_=run(s,a,**kw); ag[f'{lab}|friction'].append(fl[leg].mean()); ag[f'{lab}|tpr'].append(fl[fraud].mean())
            ag[f'{lab}|gap'].append(max(abs(fl[leg&(strata==k)].mean()-a) for k in range(NS)))
        for lab,kw in (('ACI',dict(gamma=0.005)),('BAS',dict(gamma=a/10,lo=a/4,hi=4*a))):
            for J in (0,25,100):
                r0=[];r1=[]
                for t0 in starts:
                    _,ths=run(s,a,'aci',J=J,t0=t0,probe=(t0+1,t0+1800,t0+3600),**kw)
                    if len(ths)==3: k_=sorted(ths); r0.append(cf(s,ths[k_[0]])); r1.append([cf(s,ths[k_[1]]),cf(s,ths[k_[2]])])
                if J:   # realistic poison: scores of frauds from earlier periods (upper bound above uses +infinity)
                    q0=[];q1=[]
                    for t0 in starts:
                        _,ths=run(s,a,'aci',J=J,t0=t0,probe=(t0+1,t0+1800,t0+3600),P=realistic_poison(s,np.random.default_rng(int(t0))),**kw)
                        if len(ths)==3: k_=sorted(ths); q0.append(cf(s,ths[k_[0]])); q1.append([cf(s,ths[k_[1]]),cf(s,ths[k_[2]])])
                    ag[f'attR|{lab}|{J}|now'].append(np.mean(q0)); ag[f'attR|{lab}|{J}|30min'].append(np.mean([x[0] for x in q1])); ag[f'attR|{lab}|{J}|60min'].append(np.mean([x[1] for x in q1]))
                ag[f'att|{lab}|{J}|now'].append(np.mean(r0)); ag[f'att|{lab}|{J}|30min'].append(np.mean([x[0] for x in r1])); ag[f'att|{lab}|{J}|60min'].append(np.mean([x[1] for x in r1]))
    out[name]={k:float(np.mean(v)) for k,v in ag.items()}; out.setdefault('_sd',{})[name]={k:float(np.std(v)) for k,v in ag.items()}; print(name,{k:round(v,3) for k,v in out[name].items()},flush=True)
json.dump(out,open(sys.argv[2],'w'),indent=1)
