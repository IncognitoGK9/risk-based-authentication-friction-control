"""Cold-start check (revision 2). Run from work/:  python ../src/burnin.py burnin.json
Rebuilds the features with the first B days used only to warm up the global counters (feats.py, BURN_DAYS=B), retrains the two cheap learned scorers
(IsolationForest, LightGBM seed 0) and reports the friction of static, split and Mondrian thresholds at a 5% target. The neural scorers are not retrained."""
import os, sys, json, math, subprocess, numpy as np
import lightgbm as lgb
from sklearn.ensemble import IsolationForest
A = 0.05
def kq(arr, a):
    m = len(arr); k = math.ceil((m + 1) * (1 - a)); return np.inf if k > m else np.sort(arr)[k - 1]
def friction(fn, scorers):
    d = np.load(fn); X, M = d['X'], d['M']; split, cls, nh = M[:, 2], M[:, 3], M[:, 5]
    st = np.digitize(nh, [3, 6, 15, 50]); tr0 = (split == 0) & (cls == 0); cal = (split == 1) & (cls == 0); leg = (split == 2) & (cls == 0)
    y = ((cls == 3) | (cls == 4)).astype(int); tr = (split == 0) & ((cls == 0) | (cls == 3) | (cls == 4))
    S = {'Freeman': X[:, -1].astype(float)}
    idx0 = np.where(tr0)[0]; sub = np.random.default_rng(0).choice(idx0, min(60000, len(idx0)), replace=False)
    S['IsolationForest'] = -IsolationForest(n_estimators=200, random_state=0, n_jobs=2).fit(X[sub]).decision_function(X)
    m_ = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, n_jobs=2, verbose=-1).fit(X[tr], y[tr])
    S['LightGBM'] = m_.predict_proba(X)[:, 1]
    out = {}
    for nm, s in S.items():
        th_static = np.quantile(s[tr0], 1 - A); th_split = kq(s[cal], A)
        ths = [kq(s[cal & (st == k)], A) for k in range(5)]
        out[nm] = dict(static=float((s[leg] > th_static).mean()), split=float((s[leg] > th_split).mean()),
                       mondrian=float(np.mean(s[leg] > np.array(ths)[st[leg]])), n_train=int(tr0.sum()))
    return out
res = {}
for B in (0, 28, 56):
    fn = 'feats.npz' if B == 0 else f'feats_burn{B}.npz'
    if B and not os.path.exists(fn):
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'feats.py')], env=dict(os.environ, BURN_DAYS=str(B), FEATS_OUT=fn), check=True, stdout=subprocess.DEVNULL)
    res[f'burn_{B}'] = friction(fn, None); print(B, {k: {q: round(v, 4) for q, v in x.items()} for k, x in res[f'burn_{B}'].items()}, flush=True)
json.dump(res, open(sys.argv[1], 'w'), indent=1)
