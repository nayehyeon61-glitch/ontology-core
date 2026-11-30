"""Evidence for the 1/3/5/10-day leads (ontocore.learn.gram), cached for the LLM tendency core.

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
from . import learn
from .onto import signature


def lead_gram(G, j, nL=len(C.LEADS)):
    """The Gram matrix [terms, y_lead j] (Lc, K+1, K+1) out of the multi-lead one."""
    K = G.shape[1] - nL
    idx = list(range(K)) + [K + j]
    return G[:, idx][:, :, idx]


def evidence_leads(data, Q, eq, feats, cache, train_days, dev_days, log=print, make_ctx=None, chunk=32):
    os.makedirs(cache, exist_ok=True)
    f = os.path.join(cache, f"gram_leads_{eq}.npz")
    sigs = [signature(x) for x in feats]
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        if list(z["sigs"]) == sigs:
            return z["Gtr"], z["Gdev"]
    t = time.time()
    Gtr = learn.gram(data, Q, eq, feats, train_days, chunk=chunk, make_ctx=make_ctx)
    Gdev = learn.gram(data, Q, eq, feats, dev_days, chunk=chunk, make_ctx=make_ctx)
    np.savez(f, sigs=np.array(sigs), Gtr=Gtr, Gdev=Gdev,
             info=json.dumps({"seconds": round(time.time() - t, 1), "train_days": len(train_days),
                              "dev_days": len(dev_days), "leads": C.LEADS}))
    log(f"evidence {eq}: {len(feats)} terms x {len(C.LEADS)} leads, {time.time() - t:.0f}s")
    return Gtr, Gdev
