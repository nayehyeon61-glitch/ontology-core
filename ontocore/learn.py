"""Learning the ontology from data: evidence (Gram matrices), coefficients, selection, pruning.

For one equation the daily tendency y = (x[t+1] - x[t]) / day is regressed on the term values at day t:
    y = sum_k c_k term_k(x[t], x[t-1], climatology)        per level, area weighted
All that the fit and the selection need is the Gram matrix of [terms, y], accumulated once over the days.
Skill = 1 - MSE / mean(y^2): the share of the squared daily tendency that the equation explains
(0 = persistence).
"""
import numpy as np

from . import contract as C
from .compile import Context, eq_channels


def gram(data, Q, eq, feats, days, chunk=32):
    """G (Lc, K+1, K+1) float64: weighted second moments of the K term values and the target (last)."""
    ch = eq_channels(eq)
    K, Lc = len(feats), len(ch)
    G = np.zeros((Lc, K + 1, K + 1))
    sw = np.sqrt(data.grid.w.astype(np.float64))[None, None]
    n = 0
    for i in range(0, len(days), chunk):
        t = days[i:i + chunk]
        ctx = Context(data.grid, Q, data.x[t], data.x[t - 1], data.clim(t))
        y = (data.x[t + 1][:, ch] - data.x[t][:, ch]) / np.float32(C.DAY)
        M = np.empty((K + 1,) + y.shape, np.float64)
        for k, f in enumerate(feats):
            M[k] = ctx.term(f)
        M[K] = y
        M *= sw
        for l in range(Lc):
            A = M[:, :, l].reshape(K + 1, -1)
            G[l] += A @ A.T
        n += y.shape[0] * y.shape[2] * y.shape[3]
    return G / n


def fit(G, idx, ridge=1e-6):
    """Coefficients (Lc, len(idx)) of the terms idx by scaled ridge least squares."""
    idx = list(idx)
    Lc = G.shape[0]
    c = np.zeros((Lc, len(idx)))
    if not idx:
        return c
    for l in range(Lc):
        A, b = G[l][np.ix_(idx, idx)], G[l][idx, -1]
        d = np.sqrt(np.maximum(np.diag(A), 1e-300))
        c[l] = np.linalg.solve(A / np.outer(d, d) + ridge * np.eye(len(idx)), b / d) / d
    return c


def skill(G, idx, coef):
    """Per level 1 - MSE / mean(y^2) of the terms idx with coefficients coef on the data behind G."""
    idx = list(idx)
    out = np.zeros(G.shape[0])
    for l in range(G.shape[0]):
        yy = G[l][-1, -1]
        if idx:
            A, b = G[l][np.ix_(idx, idx)], G[l][idx, -1]
            mse = yy - 2 * coef[l] @ b + coef[l] @ A @ coef[l]
        else:
            mse = yy
        out[l] = 1 - mse / yy
    return out


def score(Gtr, Gdev, idx):
    """Mean over levels of the dev skill of the terms idx fitted on the training Gram."""
    return float(skill(Gdev, idx, fit(Gtr, idx)).mean())


def select(Gtr, Gdev, base, cands, delta):
    """Greedy forward selection. base, cands: indices into the Gram. Returns (accepted, log)."""
    cur, s0, log = list(base), score(Gtr, Gdev, base), []
    left = list(cands)
    while left:
        gains = [(score(Gtr, Gdev, cur + [k]) - s0, k) for k in left]
        g, k = max(gains)
        if g < delta:
            log += [(kk, gg, False) for gg, kk in gains]
            break
        cur.append(k)
        left.remove(k)
        s0 += g
        log.append((k, g, True))
    return cur[len(base):], log


def prune(Gtr, Gdev, idx, delta):
    """Backward step: retract the term whose removal costs least, while that cost stays below delta."""
    cur, out = list(idx), []
    while len(cur) > 0:
        s0 = score(Gtr, Gdev, cur)
        loss = [(s0 - score(Gtr, Gdev, [j for j in cur if j != k]), k) for k in cur]
        g, k = min(loss)
        if g >= delta:
            break
        cur.remove(k)
        out.append((k, g))
    return cur, out
