"""Fast controllers for the poisoning experiments (numba). One stratum, events in time order.
Every event is (score, fed, account, day): fed=True means that the login is recorded as legitimate and feeds the controller.
kqi, chain and roll reproduce the rules of experiments.py exactly (same quantile, same clipping); the ledger C, S1, S0 of BAS is recorded.
"""
import math
import numpy as np
from numba import njit


@njit(cache=True)
def kqi(srt, m, a):
    kk = int(math.ceil((m + 1) * (1.0 - a)))
    if kk > m:
        return np.inf
    if kk < 1:
        kk = 1
    return srt[kk - 1]


@njit(cache=True)
def chain(srt, m, s, fed, acct, day, a, gamma, lo, hi, clip, cap, st, lastday, flags):
    """ACI / BAS chain. st = [level, C, S1, S0, T_fed]; cap: 0 none, 1 challenged feedback only, 2 all feedback.
    Level used in the quantile is clipped to [1/(m+1), 0.5] (as in the deployed ACI); the state is not."""
    lo_m = 1.0 / (m + 1)
    for i in range(len(s)):
        al = st[0]
        aa = min(max(al, lo_m), 0.5)
        th = kqi(srt, m, aa)
        f = s[i] > th
        flags[i] = f
        if fed[i]:
            st[4] += 1.0
            if cap == 2 or (cap == 1 and f):
                if lastday[acct[i]] == day[i]:
                    if f:
                        st[2] += 1.0
                    else:
                        st[3] += 1.0
                    continue
                lastday[acct[i]] = day[i]
            v = al + gamma * (a - (1.0 if f else 0.0))
            if clip:
                w = min(max(v, lo), hi)
                st[1] += w - v
                v = w
            st[0] = v


@njit(cache=True)
def roll(buf, srt, ptr, s, fed, a, flags):
    """Rolling window of the last W recorded-legitimate scores (circular buffer buf, sorted copy srt)."""
    W = len(buf)
    for i in range(len(s)):
        th = kqi(srt, W, a)
        flags[i] = s[i] > th
        if fed[i]:
            old = buf[ptr[0]]
            j = np.searchsorted(srt, old)
            for q in range(j, W - 1):
                srt[q] = srt[q + 1]
            x = s[i]
            k = np.searchsorted(srt[:W - 1], x)
            for q in range(W - 1, k, -1):
                srt[q] = srt[q - 1]
            srt[k] = x
            buf[ptr[0]] = x
            ptr[0] = (ptr[0] + 1) % W
