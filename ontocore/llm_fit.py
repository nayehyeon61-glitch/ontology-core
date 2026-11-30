"""Predictors on top of the multi-lead evidence, and the dev score that the gate uses.

Shared      the LLM tendency core: c_k^(L)[l] = scale * (z_k . R_L[slot(l)]), one readout per lead and level slot
            shared by every equation and every term (z_k = the term vector from the LLM, ontocore.llm_core).
Independent the ontology-only control: every term has its own free coefficients per level and lead
            (no LLM; the same ridge in the same scaled units).

Both are fitted on the training Gram matrices and scored on the dev ones. Skill = 1 - MSE / mean(y^2) of the mean
tendency over the lead (0 = persistence); the score is the mean over leads, equations and levels.
"""
import numpy as np

from . import contract as C
from .llm_core import N_SLOT, normalized, slot_of
from .llm_leads import lead_gram
from .onto import EQUATION_VARS

NL = len(C.LEADS)


def skill(G, idx, coef):
    """(Lc,) 1 - MSE / mean(y^2) of the terms idx with coefficients coef; G = [terms, target] (target last).
    Kept here so that this module does not depend on the signature of ontocore.learn."""
    idx = list(idx)
    out = np.zeros(G.shape[0])
    for l in range(G.shape[0]):
        yy = G[l][-1, -1]
        mse = yy
        if idx:
            A, b = G[l][np.ix_(idx, idx)], G[l][idx, -1]
            mse = yy - 2 * coef[l] @ b + coef[l] @ A @ coef[l]
        out[l] = 1 - mse / yy
    return out


class Evidence:
    def __init__(self, Gtr, Gdev):
        self.tr = {eq: [lead_gram(Gtr[eq], j) for j in range(NL)] for eq in Gtr}
        self.dev = {eq: [lead_gram(Gdev[eq], j) for j in range(NL)] for eq in Gdev}


class Shared:
    """The LLM readout. Z: {eq: (K_eq, dz)} term vectors of every feature of every equation."""

    def __init__(self, ev: Evidence, Z, lam=1e-2):
        self.ev, self.Z, self.lam = ev, Z, lam
        self.dz = next(iter(Z.values())).shape[1]
        self._c = {}

    def contrib(self, eq, idx):
        M = np.zeros((NL, N_SLOT, self.dz, self.dz))
        r = np.zeros((NL, N_SLOT, self.dz))
        if not idx:
            return M, r
        Z = self.Z[eq][idx]
        for j in range(NL):
            A, b, _, _ = normalized(self.ev.tr[eq][j], idx)
            for li, sl in enumerate(slot_of(eq)):
                M[j, sl] += Z.T @ A[li] @ Z
                r[j, sl] += Z.T @ b[li]
        return M, r

    def solve(self, M, r):
        R = np.zeros((NL, N_SLOT, self.dz))
        for j in range(NL):
            for sl in range(N_SLOT):
                if np.any(M[j, sl]):
                    tr = np.trace(M[j, sl]) / self.dz
                    R[j, sl] = np.linalg.solve(M[j, sl] + self.lam * tr * np.eye(self.dz), r[j, sl])
        return R

    def fit(self, S):
        """S: {eq: [feature indices]}. Returns {eq: [coef (Lc, k) per lead]} in SI units."""
        self._c = {eq: self.contrib(eq, S[eq]) for eq in S}
        M = sum(v[0] for v in self._c.values())
        r = sum(v[1] for v in self._c.values())
        self.R = self.solve(M, r)
        return self.coefs(S)

    def refit_with(self, S, eq, idx):
        """Coefficients when equation eq holds idx instead of S[eq] (the other contributions are reused)."""
        M = sum(v[0] for e, v in self._c.items() if e != eq)
        r = sum(v[1] for e, v in self._c.items() if e != eq)
        m2, r2 = self.contrib(eq, idx)
        R_old, self.R = getattr(self, "R", None), self.solve(M + m2, r + r2)
        S2 = dict(S)
        S2[eq] = idx
        out = self.coefs(S2)
        self.R = R_old
        return out

    def coef_one(self, eq, idx, j, R=None):
        R = self.R if R is None else R
        if not idx:
            return np.zeros((len(slot_of(eq)), 0))
        _, _, d, s = normalized(self.ev.tr[eq][j], idx)
        Z = self.Z[eq][idx]
        ct = np.stack([Z @ R[j, sl] for sl in slot_of(eq)])
        # a term that vanishes at a level (the hydrostatic integral at the lowest one) has no coefficient there
        return np.where(d > 1e-140, ct * s[:, None] / d, 0.0)

    def coefs(self, S):
        return {eq: [self.coef_one(eq, S[eq], j) for j in range(NL)] for eq in S}

    def zero_shot_gain(self, S, eq, k):
        """Train skill gain of adding term k to eq with the coefficient the current readout gives it."""
        g = 0.0
        for j in range(NL):
            idx = S[eq] + [k]
            c = self.coef_one(eq, idx, j)
            c0 = c[:, :-1]
            g += skill(self.ev.tr[eq][j], idx, c).mean() - skill(self.ev.tr[eq][j], S[eq], c0).mean()
        return g / NL


class Independent:
    """The ontology-only control: free coefficients per term, level and lead."""

    def __init__(self, ev: Evidence, lam=1e-2):
        self.ev, self.lam = ev, lam

    def fit_eq(self, eq, idx):
        out = []
        for j in range(NL):
            if not idx:
                out.append(np.zeros((len(slot_of(eq)), 0)))
                continue
            A, b, d, s = normalized(self.ev.tr[eq][j], idx)
            k = len(idx)
            A = A.copy()
            for l in range(A.shape[0]):  # a term that vanishes at a level (hint at the lowest one) gets 0 there
                z = np.diag(A[l]) == 0
                A[l][z, z] = 1.0
            ct = np.stack([np.linalg.solve(A[l] + self.lam * np.trace(A[l]) / k * np.eye(k), b[l])
                           for l in range(A.shape[0])])
            out.append(ct * s[:, None] / d)
        return out

    def fit(self, S):
        self._cache = {eq: self.fit_eq(eq, S[eq]) for eq in S}
        return dict(self._cache)

    def refit_with(self, S, eq, idx):
        out = dict(self._cache)
        out[eq] = self.fit_eq(eq, idx)
        return out

    def zero_shot_gain(self, S, eq, k):
        return 0.0


def dev_skill(ev: Evidence, S, coefs, which="dev"):
    """{eq: (NL,) mean-over-levels skill} of the coefficients on the dev (or train) evidence."""
    G = ev.dev if which == "dev" else ev.tr
    return {eq: np.array([skill(G[eq][j], S[eq], coefs[eq][j]).mean() if S[eq] else 0.0 for j in range(NL)])
            for eq in S}


def score(sk):
    return float(np.mean([v.mean() for v in sk.values()]))


def full_S(S):
    return {eq: list(S.get(eq, [])) for eq in EQUATION_VARS}
