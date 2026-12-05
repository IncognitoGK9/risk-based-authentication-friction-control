import pandas as pd, numpy as np, collections, math, pickle, sys, os
# Run from work/.  Optional environment: BURN_DAYS (use the first days only to warm up the global counters, do not emit rows)
# and FEATS_OUT (output file, default feats.npz).
BURN=int(os.environ.get('BURN_DAYS','0')); OUT=os.environ.get('FEATS_OUT','feats.npz')
rng=np.random.default_rng(0)     # simulated attackers S1-S4 (same stream as before)
rng2=np.random.default_rng(1)    # poisoning logins P1, P2, P0 (separate stream: S1-S4 rows are unchanged)
df=pd.read_parquet('sub.parquet')
df['legit']=df.succ & ~df.attip & ~df.ato
print('legit',df.legit.sum(),'attip',df.attip.sum(),'ato',df.ato.sum(), 'attip&succ',(df.attip&df.succ).sum())
F=['ip','country','asn','ua','browser','os','device']
codes={}
for f in F:
    codes[f]=pd.factorize(df[f].astype(str))[0].astype(np.int64)
rtt=df.rtt.values; ts=df.ts.values.astype('datetime64[s]').astype(np.int64)
uid=pd.factorize(df.uid)[0]; leg=df.legit.values; attip=df.attip.values; ato=df.ato.values
T_TRAIN=np.datetime64('2020-07-01').astype('datetime64[s]').astype(np.int64)
T_CAL=np.datetime64('2020-09-01').astype('datetime64[s]').astype(np.int64)
L=15; K=len(F)
G=[collections.Counter() for _ in F]; NG=0
H={}  # uid -> dict
VOC=2**20
rows=[]; seqs=[]; meta=[]
def feat(h,c,t,r):
    n=h['n']; out=[]; s=0.0
    for k in range(K):
        v=c[k]; cu=h['c'][k].get(v,0); g=G[k].get(v,0)
        pg=(g+1)/(NG+len(G[k])+1); pu=(cu+pg)/(n+1)
        seen=1.0 if cu>0 else 0.0
        out+= [seen, cu/n if n>0 else 0.0, math.log(pg)]
        s+= math.log(pg)-math.log(pu)
    last=h['last']; dt=math.log1p(max(t-last,0)/86400.0) if last>0 else -1.0
    hr=(t%86400)/86400.0*2*math.pi
    out+=[math.log1p(n),dt,math.sin(hr),math.cos(hr),math.log1p(r) if r==r else -1.0,s]
    return out
# attacker pools from train period
pool_att=[]; pool_ip_by_cty=collections.defaultdict(list); pool_asn_by_cty=collections.defaultdict(list)
for i in range(len(df)):
    if ts[i]<T_TRAIN:
        if attip[i]: pool_att.append((codes['ip'][i],codes['country'][i],codes['asn'][i]))
        if leg[i]:
            pool_ip_by_cty[codes['country'][i]].append((codes['ip'][i],codes['asn'][i]))
legit_pool_ua=[(codes['ua'][i],codes['browser'][i],codes['os'][i],codes['device'][i]) for i in np.where(leg & (ts<T_TRAIN))[0][:50000]]
def window(h):
    w=np.full((L,K),-1,dtype=np.int64)
    for j,c in enumerate(list(h['seq'])[-L:]): w[L-len(list(h['seq'])[-L:])+j]=c
    return w
def top(h,k):
    d=h['c'][k]; return max(d,key=d.get)
nrow=0; T0=ts.min()
for i in range(len(df)):
    u=uid[i]; c=[codes[f][i] for f in F]; t=ts[i]
    h=H.get(u)
    if h is None:
        h={'n':0,'c':[{} for _ in F],'last':0,'seq':collections.deque(maxlen=L)}; H[u]=h
    split=0 if t<T_TRAIN else (1 if t<T_CAL else 2)
    if h['n']>=1:
        cls= 0 if leg[i] else (2 if ato[i] else (1 if attip[i] else 10))   # 0 legit, 1 listed attacker IP, 2 takeover, 10 other non-legitimate (failed logins from other IPs)
        use = bool(t>=T0+BURN*86400)
        if use:
            rows.append(feat(h,c,t,rtt[i])); seqs.append(window(h)); meta.append((u,t,split,cls,0,h['n'],c[:]) if False else (u,t,split,cls,0,h['n']))
            cand=c
            seqs[-1]=np.concatenate([seqs[-1],np.array([cand])],0)
        # simulated attackers during test (for legit events only, subsample)
        if use and leg[i] and ((split==2 and rng.random()<0.25) or (split==0 and rng.random()<0.5)) and len(pool_att)>0:
            top_cty=top(h,1); 
            uas=legit_pool_ua[rng.integers(len(legit_pool_ua))]
            a=pool_att[rng.integers(len(pool_att))]
            # S1 untargeted
            c1=[a[0],a[1],a[2],uas[0],uas[1],uas[2],uas[3]]
            # S2 geo-targeted: ip from user's top country but not user's ip; random ua
            lst=pool_ip_by_cty.get(top_cty)
            if lst:
                ipp,asp=lst[rng.integers(len(lst))]
                c2=[ipp,top_cty,asp,uas[0],uas[1],uas[2],uas[3]]
                # S3 geo+device mimic: S2 + user's top ua/browser/os/device
                c3=[ipp,top_cty,asp,top(h,3),top(h,4),top(h,5),top(h,6)]
                # S4 control: replay a user's own previous login features
                seqarr=list(h['seq']); c4=list(seqarr[rng.integers(len(seqarr))]) if seqarr else None
                for sid,cc in ((3,c1),(4,c2),(5,c3),(6,c4)):
                    if cc is None: continue
                    rows.append(feat(h,cc,t,rtt[i])); w=window(h); seqs.append(np.concatenate([w,np.array([cc])],0))
                    meta.append((u,t,split,sid,0,h['n']))
        # poisoning logins (Section 4): an attacker-owned account with a real history logs in from an unusual context
        # (P1: attacker IP, random user agent; P2: new IP in the account's usual country) or from its own usual context (P0: replay)
        if leg[i] and split==2 and rng2.random()<0.25 and len(pool_att)>0 and use:
            uas2=legit_pool_ua[rng2.integers(len(legit_pool_ua))]; a2=pool_att[rng2.integers(len(pool_att))]
            cp1=[a2[0],a2[1],a2[2],uas2[0],uas2[1],uas2[2],uas2[3]]
            cands=[(7,cp1)]
            lst2=pool_ip_by_cty.get(top(h,1))
            if lst2:
                ip2,as2=lst2[rng2.integers(len(lst2))]; cands.append((8,[ip2,top(h,1),as2,uas2[0],uas2[1],uas2[2],uas2[3]]))
            sq=list(h['seq'])
            if sq: cands.append((9,list(sq[rng2.integers(len(sq))])))
            for sid,cc in cands:
                rows.append(feat(h,cc,t,rtt[i])); w=window(h); seqs.append(np.concatenate([w,np.array([cc])],0)); meta.append((u,t,split,sid,0,h['n']))
    if leg[i]:
        for k in range(K):
            h['c'][k][c[k]]=h['c'][k].get(c[k],0)+1; G[k][c[k]]+=1
        NG+=1; h['n']+=1; h['last']=t; h['seq'].append(tuple(c))
X=np.array(rows,dtype=np.float32); S=np.stack(seqs).astype(np.int32); M=np.array(meta,dtype=np.int64)
print(X.shape,S.shape,M.shape)
np.savez_compressed(OUT,X=X,S=S,M=M)
import collections as C
print(C.Counter(zip(M[:,2].tolist(),M[:,3].tolist())))
