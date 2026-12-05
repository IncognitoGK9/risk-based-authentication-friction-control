import os, numpy as np, torch, torch.nn as nn, time, sys, lightgbm as lgb
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
torch.set_num_threads(2)
d=np.load('feats.npz'); X=d['X']; S=d['S']; M=d['M']
split=M[:,2]; cls=M[:,3]
tr=(split==0)&((cls==0)|(cls==3)|(cls==4))
mu=X[tr].mean(0); sd=X[tr].std(0)+1e-6; Xn=((X-mu)/sd).astype(np.float32)
scores={}
BUDGET=float(os.environ.get('BUDGET','1e9')); T_START=time.time(); os.makedirs('parts',exist_ok=True)
def part(name,fn):
    p=f'parts/{name}.npy'
    if os.path.exists(p): return np.load(p)
    v=fn(); np.save(p,v); return v
scores['freeman']=X[:,-1].copy()
# isolation forest on legit train
rng=np.random.default_rng(0)
idx0=np.where((split==0)&(cls==0))[0]; sub=rng.choice(idx0,min(60000,len(idx0)),replace=False)
scores['iforest']=part('iforest',lambda: -IsolationForest(n_estimators=200,random_state=0,n_jobs=2).fit(X[sub]).decision_function(X))
print('iforest done',flush=True)
y=((cls==3)|(cls==4)).astype(int)
for seed in range(3):
    def _l(seed=seed):
        m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,num_leaves=31,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=seed,n_jobs=2,verbose=-1)
        m.fit(X[tr],y[tr]); return m.predict_proba(X)[:,1]
    scores[f'lgbm_{seed}']=part(f'lgbm_{seed}',_l)
    print('lgbm',seed,flush=True)
Vs=[2**16,2**12,2**13,2**14,2**12,2**12,2**8]
class Net(nn.Module):
    def __init__(s,attn=True,d=64):
        super().__init__(); s.attn=attn
        s.emb=nn.ModuleList([nn.Embedding(v+1,d,padding_idx=0) for v in Vs])
        s.pos=nn.Embedding(16,d); s.side=nn.Sequential(nn.Linear(X.shape[1],d),nn.ReLU(),nn.Linear(d,d))
        if attn:
            el=nn.TransformerEncoderLayer(d,4,128,0.1,batch_first=True,norm_first=True)
            s.enc=nn.TransformerEncoder(el,2)
        else:
            s.mlp=nn.Sequential(nn.Linear(d,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU())
        s.head=nn.Sequential(nn.LayerNorm(d if attn else 64),nn.Linear(d if attn else 64,1))
    def forward(s,seq,x):
        B,Lp,K=seq.shape
        if s.attn:
            h=0
            for k in range(K):
                c=seq[:,:,k].long(); idx=torch.where(c<0,torch.zeros_like(c),(c%Vs[k])+1); h=h+s.emb[k](idx)
            h=h+s.pos(torch.arange(Lp)[None,:])
            h=torch.cat([h[:,:-1],(h[:,-1]+s.side(x))[:,None]],1)
            mask=(seq[:,:,0]<0); mask[:,-1]=False
            o=s.enc(h,src_key_padding_mask=mask)[:,-1]
        else:
            o=s.mlp(s.side(x))
        return s.head(o).squeeze(-1)
def fit_predict(attn,seed,epochs=5):
    """Resumable: checkpoints after every epoch; exits with code 3 when the BUDGET (s) is used up. Re-run to continue."""
    torch.manual_seed(seed); np.random.seed(seed)
    net=Net(attn); opt=torch.optim.AdamW(net.parameters(),lr=2e-3,weight_decay=1e-2)
    ti=np.where(tr)[0]; Xt=torch.tensor(Xn); St=torch.tensor(S); yt=torch.tensor(y,dtype=torch.float32)
    n=len(ti); steps=epochs*((n+511)//512); sched=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=steps)
    lossf=nn.BCEWithLogitsLoss(); t0=time.time(); ck=f'parts/ckpt_{int(attn)}_{seed}.pt'; ep0=0
    if os.path.exists(ck):
        c=torch.load(ck,weights_only=False); net.load_state_dict(c['net']); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched']); ep0=c['ep']; np.random.set_state(c['np'])
    for ep in range(ep0,epochs):
        net.train(); perm=np.random.permutation(ti); tot=0
        for b in range(0,n,512):
            bi=perm[b:b+512]; opt.zero_grad(); l=lossf(net(St[bi],Xt[bi]),yt[bi]); l.backward(); opt.step(); sched.step(); tot+=l.item()*len(bi)
        print(f'  attn={attn} seed={seed} ep={ep} loss={tot/n:.4f} t={time.time()-t0:.0f}s',flush=True)
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),ep=ep+1,np=np.random.get_state()),ck)
        if time.time()-T_START>BUDGET and ep+1<epochs: print('budget used; re-run to continue'); sys.exit(3)
    net.eval(); out=np.zeros(len(X),dtype=np.float32)
    with torch.no_grad():
        for b in range(0,len(X),4096):
            out[b:b+4096]=net(St[b:b+4096],Xt[b:b+4096]).numpy()
    return out
for seed in range(3):
    scores[f'mlp_{seed}']=part(f'mlp_{seed}',lambda: fit_predict(False,seed))
    scores[f'hf_{seed}']=part(f'hf_{seed}',lambda: fit_predict(True,seed))
np.savez_compressed('scores.npz',**scores)
print('done')
