"""Numerical verification of the propositions in Section 3 on the saved scorer outputs.

Run from the work/ directory (needs feats.npz and scores.npz produced by feats.py / train.py):
    python ../src/theory_checks.py theory.json

For each scorer (first seed) and alpha it measures
  (a) deployed ACI (state alpha_t unclipped, used level clipped to [1/(m+1), 0.5])
      versus the certified variant (extended quantile semantics, no clipping);
  (b) the identity and the a-priori bound of Proposition 1(a)-(c) per history stratum;
  (c) delayed feedback (count delays and wall-clock delays) against the bound of Proposition 1(d);
  (d) contaminated feedback (undetected attacks fed back as legitimate) against identity (a);
  (e) the drift floor: total-variation lower bound implied by split-conformal friction;
  (f) audit identity, Eq. (3), of bounded adaptive step-up (BAS) for every cap variant, with and without poisoned feedback;
  (g) the cost law: poisoned events needed to push each rule to its limit, against the exact formulas.
"""
import json, math, sys, collections
import numpy as np
from collections import deque
from scipy.stats import ks_2samp

d = np.load('feats.npz'); M = d['M']; sc = np.load('scores.npz')
uid, t, split, cls, nhist = M[:, 0], M[:, 1], M[:, 2], M[:, 3], M[:, 5]
strata = np.digitize(nhist, [3, 6, 15, 50]); NS = 5
tr0 = (split == 0) & (cls == 0); cal = (split == 1) & (cls == 0); te = split == 2
GAMMA = 0.005
S3 = 5  # class id of the geo + device mimic attack
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))


def first_run(name):
    ks = sorted(k for k in sc.files if (k.rsplit('_', 1)[0] == name if k[-2] == '_' else k == name))
    return ks[0]


def threshold(srt, m, al, variant):
    if variant == 'deployed':
        aa = min(max(al, 1.0 / (m + 1)), 0.5)
        kk = math.ceil((m + 1) * (1 - aa))
    else:  # certified: extended quantile semantics
        kk = math.ceil((m + 1) * (1 - al))
    if kk > m:
        return math.inf
    if kk < 1:
        return -math.inf
    return srt[kk - 1]


def run(s, a, variant='certified', delay=None, rho=0.0, seed=0):
    """Process the test stream in time order. Feedback comes from legitimate events only
    (plus, if rho>0, undetected attacks that are fed back as legitimate).
    delay = ('n', tau) | ('t', seconds) | None."""
    sc_cal = s[cal]; st_cal = strata[cal]
    srt = [np.sort(sc_cal[st_cal == k]) for k in range(NS)]
    ms = [len(x) for x in srt]
    al = np.full(NS, a); a1 = al.copy()
    idx = np.where(te)[0]
    idx = idx[np.argsort(t[idx], kind='stable')]
    nleg = np.zeros(NS); errs = np.zeros(NS)          # legitimate events, flagged legitimate events
    fed = np.zeros(NS); fed_err = np.zeros(NS)        # events actually fed back (incl. contamination)
    updates = np.zeros(NS)
    q = deque(); maxq = np.zeros(NS); qk = np.zeros(NS)
    rng = np.random.default_rng(seed)
    p_att = 0.0
    if rho > 0:
        p_att = min(1.0, rho * (cls[idx] == 0).sum() / max(1, (cls[idx] == S3).sum()))
    for i in idx:
        c = cls[i]
        if c != 0 and not (rho > 0 and c == S3 and rng.random() < p_att):
            continue  # attack events outside the live stream are not scored here
        k = strata[i]
        if delay is not None and delay[0] == 't':
            while q and q[0][0] + delay[1] <= t[i]:
                _, kk_, e_ = q.popleft(); qk[kk_] -= 1
                al[kk_] += GAMMA * (a - e_); updates[kk_] += 1
        th = threshold(srt[k], ms[k], al[k], variant)
        flag = float(s[i] > th)
        if c == 0:
            nleg[k] += 1; errs[k] += flag
            fb = flag
        else:  # undetected attack fed back as legitimate; a detected one is known to be an attack
            if flag:
                continue
            fb = 0.0
        fed[k] += 1; fed_err[k] += fb
        if delay is None:
            al[k] += GAMMA * (a - fb); updates[k] += 1
        elif delay[0] == 'n':
            q.append((t[i], k, fb)); qk[k] += 1; maxq[k] = max(maxq[k], qk[k])
            if len(q) > delay[1]:
                _, kk_, e_ = q.popleft(); qk[kk_] -= 1
                al[kk_] += GAMMA * (a - e_); updates[kk_] += 1
        else:
            q.append((t[i], k, fb)); qk[k] += 1; maxq[k] = max(maxq[k], qk[k])
    out = dict(nleg=nleg.tolist(), friction_k=(errs / np.maximum(nleg, 1)).tolist(),
               friction=float(errs.sum() / nleg.sum()), alpha_final=al.tolist(),
               fed=fed.tolist(), fed_err=fed_err.tolist(), updates=updates.tolist(), maxq=maxq.tolist())
    return out


def certificate(res, a, tau=0):
    """A-priori bound of Theorem 1 / Proposition 3 per stratum and the exact identity residual."""
    k_out = []
    for k in range(NS):
        T = res['nleg'][k]
        if T < 1:
            k_out.append(None); continue
        b = (max(a, 1 - a) + GAMMA * (tau + 1)) / (GAMMA * T) + tau / T
        k_out.append(b)
    return k_out


def eq3_check():
    """Eq. (3): F - a = (a - alpha_end)/(gamma T) + C/(gamma T) + (S1 (1-a) - S0 a)/T, for BAS, all strata, every scorer, caps 0/1/2,
    with the live test stream plus 60 poisoned logins (distinct accounts, P1) and 60 mirror logins from 3 accounts on the same day."""
    import poison as P
    from ctrl import chain
    rows = []
    for name in ['freeman', 'iforest', 'lgbm', 'mlp', 'hf']:
        sc_ = P.Scorer(first_run(name))
        for a in (0.05, 0.01):
            g, lo, hi = a / 10, a / 4, 4 * a
            for cap in (0, 1, 2):
                for poison in (False, True):
                    for k in range(NS):
                        S = P.ST[k]; srt = sc_.srt[k]; m = len(srt)
                        s_ev, fed, acc, dy, tt = sc_.ev[k], S.fed, S.acct, S.day, S.T
                        if poison:
                            t0 = int(np.median(tt)); rng = np.random.default_rng(k)
                            b1 = P.make_batches(S, sc_, 'P1', 60, t0, rng); b2 = P.make_batches(S, sc_, 'mirror_inf', 60, t0, rng, accounts=3)
                            ps = np.concatenate([b[1] for b in b1 + b2]); pa = np.concatenate([b[2] for b in b1 + b2]) + np.concatenate([np.zeros(60, int), np.full(60, 100)])
                            T_all = np.concatenate([np.full(len(ps), t0), tt]); o = np.argsort(T_all, kind='stable')
                            s_ev = np.concatenate([ps, s_ev])[o]; fed = np.concatenate([np.ones(len(ps), bool), fed])[o]
                            acc = np.concatenate([pa, acc])[o]; dy = np.concatenate([np.full(len(ps), t0 // 86400), dy])[o]
                        st = np.array([a, 0.0, 0.0, 0.0, 0.0]); last = np.full(S.nacct + 400, -1, np.int64); fl = np.zeros(len(s_ev), np.bool_)
                        chain(srt, m, s_ev, fed, acc, dy, a, g, lo, hi, True, cap, st, last, fl)
                        T = st[4]; F = fl[fed].sum() / T
                        lhs = F - a; rhs = (a - st[0]) / (g * T) + st[1] / (g * T) + (st[2] * (1 - a) - st[3] * a) / T
                        rows.append(dict(scorer=name, alpha=a, cap=cap, poison=poison, stratum=k, T=float(T), lhs=float(lhs), rhs=float(rhs), residual=float(abs(lhs - rhs)),
                                         C=float(st[1]), S1=float(st[2]), S0=float(st[3]), first_term_bound=float((hi - lo) / (g * T))))
    return dict(max_residual=max(r['residual'] for r in rows), n_checks=len(rows), rows=rows[:0],
                max_by_cap={str(c): max(r['residual'] for r in rows if r['cap'] == c) for c in (0, 1, 2)},
                max_S0_over_T={str(c): max(r['S0'] / r['T'] for r in rows if r['cap'] == c) for c in (0, 1, 2)},
                max_S1_over_T={str(c): max(r['S1'] / r['T'] for r in rows if r['cap'] == c) for c in (0, 1, 2)})


def cost_law():
    """Poisoned events (score +infinity, recorded as legitimate, distinct accounts) needed to push a rule to its limit."""
    import poison as P
    from ctrl import roll, kqi
    out = {}
    # (i) chain (ACI): the level must fall to 1/(m+1), where the threshold sits at the largest calibration score
    aci = []
    for a in (0.01, 0.05, 0.1):
        for g in (0.0025, 0.005, 0.01, 0.02):
            for m in (1000, 10000):
                lvl = a; J = 0
                while lvl > 1 / (m + 1): lvl -= g * (1 - a); J += 1
                aci.append(dict(alpha=a, gamma=g, m=m, J=J, formula=math.ceil((a - 1 / (m + 1)) / (g * (1 - a))), approx_alpha_M_over_1ma=a * (1 / g) / (1 - a)))
    out['aci'] = aci; out['aci_max_abs_diff'] = max(abs(r['J'] - r['formula']) for r in aci)
    # (ii) rolling window of the last W legitimate scores: the threshold becomes +infinity
    s = P.Scorer(first_run('lgbm')); roll_rows = []
    for Wd in (100, 250, 500, 1000, 2000):
        for a in (0.01, 0.05, 0.1):
            cal_s = P.sc[first_run('lgbm')][P.ST[2].cal_idx].astype(np.float64); cal_s = np.concatenate([cal_s, cal_s])[-Wd:]
            buf = cal_s.copy(); srt = np.sort(buf); ptr = np.zeros(1, np.int64); J = 0
            while kqi(srt, Wd, a) != np.inf:
                roll(buf, srt, ptr, np.array([np.inf]), np.array([True]), a, np.zeros(1, np.bool_)); J += 1
            kk = math.ceil((Wd + 1) * (1 - a)); roll_rows.append(dict(W=Wd, alpha=a, J=J, formula=Wd - kk + 1, alpha_W=a * Wd))
    out['roll'] = roll_rows; out['roll_max_abs_diff'] = max(abs(r['J'] - r['formula']) for r in roll_rows)
    # (iii) monthly recalibration: poisoned scores are added to the 61-day window of the stratum
    mon = []
    for k in range(NS):
        for r in range(1, 6):
            nxt = P.t_start + 30 * 86400 * r; th, nw = P.monthly_thresholds(P.ST[k], s, nxt, np.array([]))
            J = 0
            while math.ceil((nw + J + 1) * (1 - 0.05)) <= nw: J += 1
            mon.append(dict(stratum=k, refresh=r, n_window=nw, J=J, alpha_n_over_1ma=0.05 * (nw + 1) / 0.95))
    out['monthly'] = mon
    # (iv) BAS: floor and recovery
    a = 0.05; g = a / 10; lo = a / 4; lvl = a; J = 0
    while lvl > lo: lvl = max(lo, lvl - g * (1 - a)); J += 1
    rec = 0; lvl = lo
    while lvl < a: lvl += g * a; rec += 1
    out['bas'] = dict(J_floor=J, formula_floor=math.ceil((a - lo) / (g * (1 - a))), recovery=rec, formula_recovery=math.ceil(round((a - lo) / (g * a), 9)))
    return out


def main(out_path):
    cfgs = []
    out = {}
    nl_total = None
    for name in ['freeman', 'iforest', 'lgbm', 'mlp', 'hf']:
        s = sc[first_run(name)].astype(np.float64)
        o = {}
        for a in (0.05, 0.01):
            for v in ('deployed', 'certified'):
                r = run(s, a, v)
                T = np.array(r['nleg']); bnd = np.array([x if x is not None else np.nan for x in certificate(r, a)])
                dev = np.abs(np.array(r['friction_k']) - a)
                idres = [r['friction_k'][k] - a - (a - r['alpha_final'][k]) / (GAMMA * r['nleg'][k])
                         for k in range(NS) if r['nleg'][k] > 0]
                o[f'{a}|{v}'] = dict(friction=r['friction'], friction_k=r['friction_k'], nleg=r['nleg'],
                                     dev_k=dev.tolist(), bound_k=bnd.tolist(),
                                     overall_dev=abs(r['friction'] - a),
                                     overall_bound=float(np.nansum(T / T.sum() * bnd)),
                                     alpha_final=r['alpha_final'],
                                     identity_residual=float(np.max(np.abs(idres))))
        a = 0.05
        for tau in (10, 100, 1000, 10000):
            r = run(s, a, 'certified', delay=('n', tau))
            o[f'delay_n|{tau}'] = dict(friction=r['friction'], friction_k=r['friction_k'], nleg=r['nleg'],
                                       dev=abs(r['friction'] - a),
                                       bound=float(np.nansum(np.array(r['nleg']) / sum(r['nleg']) *
                                                             np.array([x if x is not None else np.nan for x in certificate(r, a, tau)]))))
        for days in (1, 7, 30):
            r = run(s, a, 'certified', delay=('t', days * 86400))
            tmax = max(r['maxq'])
            o[f'delay_t|{days}'] = dict(friction=r['friction'], dev=abs(r['friction'] - a), max_pending=tmax,
                                        friction_k=r['friction_k'], nleg=r['nleg'],
                                        bound=float(np.nansum(np.array(r['nleg']) / sum(r['nleg']) *
                                                              np.array([x if x is not None else np.nan
                                                                        for x in [certificate(r, a, int(r['maxq'][k]))[k] for k in range(NS)]]))))
        for rho in (0.005, 0.01, 0.05):
            r = run(s, a, 'certified', rho=rho)
            U = float(sum(r['fed']) - sum(r['nleg']))
            L = float(sum(r['nleg']))
            o[f'contam|{rho}'] = dict(friction=r['friction'], excess=r['friction'] - a, U=U, L=L,
                                      rho_realised=U / L, predicted_excess_bound=a * U / L)
        # Lemma 1: drift floor
        from math import ceil
        m = int(cal.sum())
        leg = te & (cls == 0)
        thr = np.sort(s[cal])[ceil((m + 1) * (1 - a)) - 1]
        F_split = float((s[leg] > thr).mean())
        ks = float(ks_2samp(s[cal], s[leg]).statistic)
        o['drift'] = dict(F_split=F_split, tv_lower_split=max(0.0, F_split - a - 1.0 / (m + 1)), ks=ks, m=m)
        out[name] = o
        print(name, 'ok', flush=True)
    out['_eq3'] = eq3_check(); print('eq3 max residual', out['_eq3']['max_residual'], flush=True)
    out['_cost_law'] = cost_law()
    json.dump(out, open(out_path, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1])
