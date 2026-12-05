"""Real versus simulated attackers (revision 2). Run from work/:  python ../src/realism.py realism.json
Profiles the logins of listed attacker IPs in the test period (real attack traffic of the data set) next to the simulated attackers S1 and S2:
the share of logins whose value of each feature the user has shown before, and the share of the real attacker-IP logins that were successful."""
import numpy as np, pandas as pd, json, sys
d = np.load('feats.npz'); X = d['X']; M = d['M']; sc = np.load('scores.npz')
split, cls = M[:, 2], M[:, 3]; te = split == 2
names = ['ip', 'country', 'asn', 'user agent', 'browser', 'os', 'device']
out = {}
for lab, c in (('legitimate', 0), ('listed attacker IP (real)', 1), ('other failed logins (real)', 10), ('S1 (simulated)', 3), ('S2 (simulated)', 4)):
    m = te & (cls == c)
    out[lab] = dict(n=int(m.sum()), seen={nm: float(X[m, 3 * i].mean()) for i, nm in enumerate(names)})
df = pd.read_parquet('sub.parquet')
T_CAL = np.datetime64('2020-09-01')
tm = df.ts.values.astype('datetime64[s]') >= T_CAL
at = df[tm & df.attip.values]
out['attacker_ip_rows_test'] = dict(n=int(len(at)), successful=float(at.succ.mean()), users=int(at.uid.nunique()))
# score distributions: median score of real attacker-IP logins against legitimate, per scorer (seed 0)
for nm in ['lgbm_0', 'hf_0', 'freeman']:
    s = sc[nm].astype(float); leg = s[te & (cls == 0)]
    out.setdefault('score_quantile_of_median', {})[nm] = {lab: float((leg < np.median(s[te & (cls == c)])).mean()) for lab, c in (('listed attacker IP (real)', 1), ('S1 (simulated)', 3), ('S2 (simulated)', 4))}
json.dump(out, open(sys.argv[1], 'w'), indent=1)
print(json.dumps(out, indent=1)[:1500])
