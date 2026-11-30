"""Evidence for the 1/3/5/10-day leads: Gram matrices of [terms at t, mean tendency over each lead].

For lead L the target is the mean tendency over the lead, y_L = (x[t+L] - x[t]) / (L day), regressed on the same
term values at day t as the one-day tendency. The terms are evaluated once and all leads share them, so one pass
over the days gives the Gram matrix of [K terms, y_1, y_3, y_5, y_10]: shape (Lc, K + nL, K + nL).

A lead-L forecast is then direct, x[t+L] = x[t] + L day * sum_k c_k^(L) term_k(x[t]): the tendency the ontology
gives, with lead-specific coefficients, and no iteration that can blow up.
"""
import json
import os
import time

import numpy as np

from . import contract as C
from .compile import Context, eq_channels
from .onto import signature


def gram_leads(data, Q, eq, feats, days, leads=C.LEADS, chunk=32):
    ch = eq_channels(eq)
    K, Lc, nL = len(feats), len(ch), len(leads)
    G = np.zeros((Lc, K + nL, K + nL))
    sw = np.sqrt(data.grid.w.astype(np.float64))[None, None]
    n = 0
    for i in range(0, len(days), chunk):
        t = days[i:i + chunk]
        ctx = Context(data.grid, Q, data.x[t], data.x[t - 1], data.clim(t))
        x0 = data.x[t][:, ch]
        M = np.empty((K + nL,) + x0.shape, np.float64)
        for k, f in enumerate(feats):
            M[k] = ctx.term(f)
        for j, L in enumerate(leads):
            M[K + j] = (data.x[t + L][:, ch] - x0) / np.float32(L * C.DAY)
        M *= sw
        for l in range(Lc):
            A = M[:, :, l].reshape(K + nL, -1)
            G[l] += A @ A.T
        n += x0.shape[0] * x0.shape[2] * x0.shape[3]
    return G / n


def lead_gram(G, j, nL=len(C.LEADS)):
    """The Gram matrix [terms, y_lead j] (Lc, K+1, K+1) out of the multi-lead one."""
    K = G.shape[1] - nL
    idx = list(range(K)) + [K + j]
    return G[:, idx][:, :, idx]


def evidence_leads(data, Q, eq, feats, cache, train_days, dev_days, log=print):
    os.makedirs(cache, exist_ok=True)
    f = os.path.join(cache, f"gram_leads_{eq}.npz")
    sigs = [signature(x) for x in feats]
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        if list(z["sigs"]) == sigs:
            return z["Gtr"], z["Gdev"]
    t = time.time()
    Gtr = gram_leads(data, Q, eq, feats, train_days)
    Gdev = gram_leads(data, Q, eq, feats, dev_days)
    np.savez(f, sigs=np.array(sigs), Gtr=Gtr, Gdev=Gdev,
             info=json.dumps({"seconds": round(time.time() - t, 1), "train_days": len(train_days),
                              "dev_days": len(dev_days), "leads": C.LEADS}))
    log(f"evidence {eq}: {len(feats)} terms x {len(C.LEADS)} leads, {time.time() - t:.0f}s")
    return Gtr, Gdev
