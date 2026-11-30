"""Forecasts from an ontology version and their scores.

Main mode, ``direct``: every lead k has its own coefficients (tc:leadCoefficients), fitted on the k-day mean
tendency, and the forecast is read off the initial state without a rollout:
    x[t+k] = x[t] + k day sum_j c_kj term_j(x[t], x[t] - x[t-1], climatology(t))
Secondary mode, ``rollout`` (below): the lead-1 coefficients integrated in time. It is unstable for every learned
version tried so far (docs/results.md), so it is reported as a diagnostic only.

    dx/dt = sum_k c_k term_k(x, x[t] - x[t-1], climatology(t))
integrated over one day with a fixed Runge-Kutta solver (RK4, N_SUB substeps); the memory factor (dlag) and the
climatology are held over the day. q and tcwv are kept non-negative. No network and no weights: the model is the
ontology. (Forward Euler with a one-day step, the map the coefficients are fitted on, is unstable for the
advection terms on this grid.)
"""
import numpy as np

from . import contract as C
from .compile import tendency
from .onto import Onto

POSITIVE = list(range(C.NCH)[C.lev("q")]) + [C.IDX["tcwv"]]


def model_of(o: Onto):
    return {eq: [(t.factors, t.coef) for t in o.terms(eq)] for eq in
            sorted({t.eq for t in o.terms()})}


N_SUB = 2


class Frozen:
    """Tendency with the day's memory and climatology held fixed: the state the solver integrates."""

    def __init__(self, model, grid, Q, x0, xp, clim):
        self.a = (model, grid, Q)
        self.lag, self.clim = (None if xp is None else x0 - xp), clim

    def __call__(self, x):
        xp = None if self.lag is None else x - self.lag
        return tendency(*self.a, x, xp, self.clim)


def step_day(model, grid, Q, x, xp, clim, n_sub=None, scheme="rk4"):
    f, h = Frozen(model, grid, Q, x, xp, clim), np.float32(C.DAY / (n_sub or N_SUB))
    with np.errstate(all="ignore"):
        for _ in range(n_sub or N_SUB):
            if scheme == "euler":
                x = x + h * f(x)
            elif scheme == "heun":
                k1 = f(x)
                x = x + h / 2 * (k1 + f(x + h * k1))
            else:
                k1 = f(x)
                k2 = f(x + h / 2 * k1)
                k3 = f(x + h / 2 * k2)
                x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + f(x + h * k3))
    return x


def rollout(model, data, Q, ics, leads=C.LEADS, chunk=64, n_sub=None, scheme="rk4"):
    """Forecasts (len(ics), len(leads), NCH, H, W) at the given lead days."""
    out = np.empty((len(ics), len(leads)) + data.x.shape[1:], np.float32)
    for i in range(0, len(ics), chunk):
        t0 = ics[i:i + chunk]
        x, xp = data.x[t0].copy(), data.x[t0 - 1].copy()
        for k in range(1, max(leads) + 1):
            xp, x = x, step_day(model, data.grid, Q, x, xp, data.clim(t0 + k - 1), n_sub, scheme)
            x[:, POSITIVE] = np.maximum(x[:, POSITIVE], 0.0)
            if k in leads:
                out[i:i + chunk, leads.index(k)] = x
    return out


def direct_model_of(o: Onto, leads=C.LEADS):
    """{lead: {eq: [(factors, coef)]}} from the lead coefficients of the accepted terms."""
    out = {}
    for L in leads:
        m = {}
        for t in o.terms():
            if t.lead_coef is None or str(L) not in t.lead_coef:
                raise ValueError(f"term {t.eq} {t.sig} has no coefficients for lead {L}")
            m.setdefault(t.eq, []).append((t.factors, t.lead_coef[str(L)]))
        out[L] = m
    return out


def direct(o_or_models, data, Q, ics, leads=C.LEADS, chunk=64, make_ctx=None):
    """Direct forecasts (len(ics), len(leads), NCH, H, W)."""
    models = o_or_models if isinstance(o_or_models, dict) else direct_model_of(o_or_models, leads)
    out = np.empty((len(ics), len(leads)) + data.x.shape[1:], np.float32)
    for i in range(0, len(ics), chunk):
        t0 = ics[i:i + chunk]
        x, xp, cl = data.x[t0], data.x[t0 - 1], data.clim(t0)
        for j, L in enumerate(leads):
            y = x + np.float32(L * C.DAY) * tendency(models[L], data.grid, Q, x, xp, cl, make_ctx)
            y[:, POSITIVE] = np.maximum(y[:, POSITIVE], 0.0)
            out[i:i + chunk, j] = y
    return out


def truth(data, ics, leads=C.LEADS):
    return np.stack([data.x[ics + k] for k in leads], 1)


def persistence(data, ics, leads=C.LEADS):
    return np.stack([data.x[ics] for _ in leads], 1)


def climatology(data, ics, leads=C.LEADS):
    return np.stack([data.clim(ics + k) for k in leads], 1)


def rmse(fc, tr, grid):
    """(leads, NCH) area-weighted RMSE over initial conditions and space."""
    w = grid.w[None, None, None]
    with np.errstate(all="ignore"):
        e = ((fc.astype(np.float64) - tr) ** 2 * w).mean((0, 3, 4))
    return np.sqrt(e)


def nrmse(fc, tr, data):
    """(leads,) mean over channels of RMSE / channel standard deviation of the training years."""
    r = (rmse(fc, tr, data.grid) / data.std[None]).mean(1)
    return np.where(np.isfinite(r), r, np.inf)


def acc(fc, tr, cl, grid):
    """(leads,) mean over channels of the anomaly correlation with respect to the climatology."""
    w = grid.w[None, None, None].astype(np.float64)
    a, b = fc.astype(np.float64) - cl, tr.astype(np.float64) - cl
    num = (a * b * w).mean((0, 3, 4))
    den = np.sqrt((a * a * w).mean((0, 3, 4)) * (b * b * w).mean((0, 3, 4)))
    return (num / den).mean(1)


def activity(fc, tr, cl, grid):
    """(leads,) mean over channels of forecast anomaly amplitude / observed anomaly amplitude."""
    w = grid.w[None, None, None].astype(np.float64)
    a, b = fc.astype(np.float64) - cl, tr.astype(np.float64) - cl
    return np.sqrt((a * a * w).mean((0, 3, 4)) / (b * b * w).mean((0, 3, 4))).mean(1)


class Blend:
    """Lead- and channel-wise least-squares combination of forecasts (paper eq. 9), in anomaly form:
    truth - clim = b0 + sum_i b_i (F_i - clim). One weight per lead, channel and component."""

    def fit(self, comps, tr, cl, grid):
        w = np.sqrt(grid.w[None, None, None].astype(np.float64))
        nL, nC = tr.shape[1], tr.shape[2]
        self.beta = np.zeros((nL, nC, len(comps) + 1))
        for l in range(nL):
            for c in range(nC):
                A = np.stack([np.ones_like(tr[:, l, c], dtype=np.float64) * w[0, 0]] +
                             [((f[:, l, c] - cl[:, l, c]) * w[0, 0]) for f in comps], -1).reshape(-1, len(comps) + 1)
                y = ((tr[:, l, c] - cl[:, l, c]) * w[0, 0]).reshape(-1)
                self.beta[l, c] = np.linalg.lstsq(A, y, rcond=None)[0]
        return self

    def apply(self, comps, cl):
        b = self.beta
        out = cl.astype(np.float64) + b[None, :, :, 0, None, None]
        for i, f in enumerate(comps):
            out = out + b[None, :, :, i + 1, None, None] * (f - cl)
        return out.astype(np.float32)
