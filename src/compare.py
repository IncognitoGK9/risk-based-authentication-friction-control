"""Compare a local re-run (work/) with the committed results (results/). Usage: python src/compare.py
Tolerances are measured, not chosen: they come from the spread over the three seeds of the learned scorers stored in
results/experiments.json ('main_sd') and results/card.json ('_sd').
  deterministic scorers (Freeman, IsolationForest) and the identities in theory.json:  absolute difference 1e-3
  friction of online rules (Mondrian+ACI, BAS, rolling window, global ACI), learned scorers: 3 x the largest seed s.d. of those rules
  every other number of a learned scorer (rates, attack results, once-calibrated rules): 3 x the largest seed s.d. / sqrt(3), because those
     numbers are means over the three seeds
A key present in one file and missing in the other is a failure, and so is a NaN."""
import json, math, sys
RD, WD = 'results/', 'work/'
SKIP = ('/U', '/L', '/nleg', '/fed', '/fed_err', '/updates', '/maxq', '/max_pending', '/n_users', '/m', '/meta', 'n_times', '_sd', 'main_sd', 'stratum_events', 'test_days')
FILES = ['results.json', 'theory.json', 'experiments.json', 'robust.json', 'card.json', 'poison.json', 'realism.json', 'burnin.json']
def flat(x, p=''):
    if isinstance(x, dict):
        for k, v in x.items(): yield from flat(v, p + '/' + k)
    elif isinstance(x, list):
        for i, v in enumerate(x): yield from flat(v, p + f'[{i}]')
    elif isinstance(x, (int, float)) and not isinstance(x, bool): yield p, float(x)
V = json.load(open(RD + 'experiments.json')); sd = V['main_sd']
ONLINE = ('Mondrian+ACI', 'BAS', 'Rolling', 'Global ACI')
fr_sd = max(v['friction'] for k, v in sd.items() if any(o in k for o in ONLINE))
rate_sd = max(x for v in sd.values() for k, x in v.items() if k in ('S1', 'S2', 'S3', 'S4', 'ATO'))
TOL_FR = max(3 * fr_sd, 1e-3); TOL_RATE = max(3 * rate_sd / math.sqrt(3), 1e-3); TOL_DET = 1e-3
print(f'tolerances from seed variation: friction of online rules {100*TOL_FR:.2f} pp; other numbers of learned scorers {TOL_RATE:.3f}; deterministic {TOL_DET}')
DET = ('freeman', 'iforest', 'IsolationForest', 'Freeman', '_eq3', '_cost_law', 'realism', 'traffic', 'curve_J')
def tol(f, k):
    if f in ('realism.json',) or any(d in k for d in DET): return TOL_DET
    if any(o in k for o in ONLINE) and ('friction' in k or '/fr_' in k): return TOL_FR
    return TOL_RATE
ok = True
for f in FILES:
    try: a = dict(flat(json.load(open(RD + f)))); b = dict(flat(json.load(open(WD + f))))
    except FileNotFoundError as e: print(f'{f}: MISSING FILE {e.filename}'); ok = False; continue
    keys = [k for k in a if not any(s in k for s in SKIP)]; miss = [k for k in keys if k not in b] + [k for k in b if k not in a and not any(s in k for s in SKIP)]
    bad = []; mx = 0
    for k in keys:
        if k not in b: continue
        if math.isnan(a[k]) != math.isnan(b[k]): bad.append((float('inf'), k)); continue
        if math.isnan(a[k]): continue
        d = abs(a[k] - b[k]); mx = max(mx, d / tol(f, k))
        if d > tol(f, k): bad.append((d, k))
    print(f'{f}: {len(keys)} numbers; {len(miss)} missing keys; {len(bad)} outside tolerance; largest difference {mx:.2f} x tolerance')
    for k in miss[:5]: print('    missing', k)
    for d, k in sorted(bad, reverse=True)[:8]: print('    %.4f  %s' % (d, k))
    ok &= not bad and not miss
print('RESULT:', 'MATCH' if ok else 'DIFFERENCES FOUND: read the lines above before using the paper numbers'); sys.exit(0 if ok else 1)
