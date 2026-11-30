"""Learning the ontology from data: evidence (Gram matrices), coefficients, selection, pruning.

For one equation and lead k the mean tendency over k days is regressed on the term values at the initial day t:
    (x[t+k] - x[t]) / (k day) = sum_j c_kj term_j(x[t], x[t-1], climatology(t))        per level, area weighted
Lead 1 is the one-day tendency of the tendency core; leads 3/5/10 are the direct forecasts of the 1/3/5/10-day
experiment. Everything the fit and the selection need is the Gram matrix of [terms, targets], accumulated once.
Skill = 1 - MSE / mean(y^2): the share of the squared k-day mean tendency explained (0 = persistence).
"""
import numpy as np

from . import contract as C
from .compile import Context, eq_channels


def gram(data, Q, eq, feats, days, leads=C.LEADS, chunk=32, make_ctx=None):
    """G (Lc, K+T, K+T) float64: weighted second moments of the K term values and the T lead targets (last)."""
    ch = eq_channels(eq)
    K, T, Lc = len(feats), len(leads), len(ch)
    G = np.zeros((Lc, K + T, K + T))
    sw = np.sqrt(data.grid.w.astype(np.float64))[None, None]
    n = 0
    for i in range(0, len(days), chunk):
        t = days[i:i + chunk]
        ctx = (make_ctx or Context)(data.grid, Q, data.x[t], data.x[t - 1], data.clim(t))
        x0 = data.x[t][:, ch]
        M = np.empty((K + T,) + x0.shape, np.float64)
        for k, f in enumerate(feats):
            M[k] = ctx.term(f)
        for j, L in enumerate(leads):
            M[K + j] = (data.x[t + L][:, ch] - x0) / np.float32(L * C.DAY)
        M *= sw
        for l in range(Lc):
            A = M[:, :, l].reshape(K + T, -1)
            G[l] += A @ A.T
        n += x0.shape[0] * x0.shape[2] * x0.shape[3]
    return G / n


def targets(G, n_leads=len(C.LEADS)):
    return list(range(G.shape[1] - n_leads, G.shape[1]))


def fit(G, idx, y, ridge=1e-6):
    """Coefficients (Lc, len(idx)) of the terms idx for the target column y, scaled ridge least squares."""
    idx = list(idx)
    c = np.zeros((G.shape[0], len(idx)))
    if not idx:
        return c
    for l in range(G.shape[0]):
        A, b = G[l][np.ix_(idx, idx)], G[l][idx, y]
        d = np.sqrt(np.maximum(np.diag(A), 1e-300))
        c[l] = np.linalg.solve(A / np.outer(d, d) + ridge * np.eye(len(idx)), b / d) / d
    return c


def mse(G, idx, coef, y):
    """(Lc,) mean squared error of the target y predicted by the terms idx with coefficients coef."""
    idx = list(idx)
    out = np.zeros(G.shape[0])
    for l in range(G.shape[0]):
        out[l] = G[l][y, y]
        if idx:
            A, b = G[l][np.ix_(idx, idx)], G[l][idx, y]
            out[l] += -2 * coef[l] @ b + coef[l] @ A @ coef[l]
    return np.maximum(out, 0.0)


def skill(G, idx, coef, y):
    return 1 - mse(G, idx, coef, y) / np.array([G[l][y, y] for l in range(G.shape[0])])


def score(Gtr, Gdev, idx, ys):
    """Mean over levels and lead targets of the dev skill of the terms idx fitted on the training Gram."""
    return float(np.mean([skill(Gdev, idx, fit(Gtr, idx, y), y).mean() for y in ys]))


def select(Gtr, Gdev, base, cands, delta, ys):
    """Greedy forward selection. base, cands: indices into the Gram. Returns (accepted, log)."""
    cur, s0, log = list(base), score(Gtr, Gdev, base, ys), []
    left = list(cands)
    while left:
        gains = [(score(Gtr, Gdev, cur + [k], ys) - s0, k) for k in left]
        g, k = max(gains)
        if g < delta:
            log += [(kk, gg, False) for gg, kk in gains]
            break
        cur.append(k)
        left.remove(k)
        s0 += g
        log.append((k, g, True))
    return cur[len(base):], log


def prune(Gtr, Gdev, idx, delta, ys):
    """Backward step: retract the term whose removal costs least, while that cost stays below delta."""
    cur, out = list(idx), []
    while cur:
        s0 = score(Gtr, Gdev, cur, ys)
        loss = [(s0 - score(Gtr, Gdev, [j for j in cur if j != k], ys), k) for k in cur]
        g, k = min(loss)
        if g >= delta:
            break
        cur.remove(k)
        out.append((k, g))
    return cur, out
