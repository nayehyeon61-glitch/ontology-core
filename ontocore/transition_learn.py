"""The transition with numbers that are learned from the error of the composed forecast (PyTorch, CPU).

ontocore.transition moves the stream function of every level on its own with fixed numbers. Here the same law is
written so that the error of a forecast several days ahead can be differentiated with respect to the numbers of
the transition, the way the tendency core was trained, with the ontology's relations in the place of a network:

    q_l = lap(psi_l) - mu2_l psi_l                                          what is moved, level l
    dq_l/dt = -[J(sum_m S_lm psi_m, zeta_l + f) - the same of the climatology]     transport by the steering flow
              - r_l (q_l - q_l of the climatology) - nu4 lap(lap(zeta_l - zeta_l of the climatology))
              + d(q_l of the climatology)/dt                                      the annual march

    S_lm   steering: how much the flow of level m carries the vorticity of level l   (a relation between levels)
    mu2_l  1 / (deformation length)^2: slows the longest waves                        (a property of the level)
    r_l    1 / (time scale) of the return of an anomaly to the climatology            (a property of the level)

With couple > 0 the levels are also tied by the stretching term of quasi-geostrophic potential vorticity:

    q_l = lap(psi_l) - mu2_l psi_l + (G psi)_l,   (G psi)_l = [k_l+ (psi_l+1 - psi_l) - k_l- (psi_l - psi_l-1)] / dp_l
    k = m * f0^2 / (sigma dp)     sigma: static stability between two levels (from the mean temperature profile),
                                  m: a learned factor per pair of neighbouring levels

and what the flow carries is zeta_l + f + (G psi)_l, so that the thickness between levels (temperature) is carried
too and a wave can grow at the expense of the temperature contrast (baroclinic growth). The inverse is taken in
the vertical modes of -mu2 + G (a symmetric eigenproblem of the size of the number of levels).

The climatology is a solution of this equation by construction, so the transition moves anomalies and the mean
state stays where the data have it. One day is n_sub Runge-Kutta steps; L days are L such days, one after another,
each from the state the day before left: nothing is fitted per lead.
"""
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from . import contract as C
from .transition import Sphere


F0 = 2 * C.OMEGA * np.sin(np.deg2rad(45.0))  # Coriolis parameter of the quasi-geostrophic coupling


def _t(x):
    return torch.as_tensor(np.asarray(x, np.float32))


def stability(T, p=None):
    """Static stability sigma = -(R T / (p theta)) d(theta)/dp between neighbouring levels (m^2 s^-2 Pa^-2) of a
    temperature profile T (K) on the levels p (Pa)."""
    p = np.asarray(C.LEVELS_PA if p is None else p, float)
    T = np.asarray(T, float)
    kappa = C.R_DRY / C.CP_DRY
    th = T * (1.0e5 / p) ** kappa
    pm, Tm, thm = 0.5 * (p[1:] + p[:-1]), 0.5 * (T[1:] + T[:-1]), 0.5 * (th[1:] + th[:-1])
    return -(C.R_DRY * Tm / (pm * thm)) * np.diff(th) / np.diff(p)


def standard_temperature(p=None):
    """Temperature of the standard atmosphere on the levels (6.5 K/km below the tropopause, 216.65 K above)."""
    p = np.asarray(C.LEVELS_PA if p is None else p, float)
    return np.maximum(288.15 * (p / 101325.0) ** (C.R_DRY * 6.5e-3 / 9.80665), 216.65)


class Core(torch.nn.Module):
    def __init__(self, g, n_sub=12, nu4=2.0e16, mu_km=2000.0, relax_days=30.0, couple=0.0, stab=None):
        """couple: first value of the learned factor on the stretching coupling between levels (0: no coupling,
        every level on its own). stab: static stability between neighbouring levels (default: standard atmosphere)."""
        super().__init__()
        s = Sphere(g)
        self.H, self.W, self.L, self.n_sub, self.nu4 = g.H, g.W, len(C.LEVELS_HPA), n_sub, float(nu4)
        self.dphi, self.dlam = s.dphi, s.dlam
        for name, v in (("up", s.up), ("lo", s.lo), ("zon", s.zon), ("jac", s.jac), ("f", s.f), ("c", s.c),
                        ("pf_mask", g.pf_mask)):
            self.register_buffer(name, _t(v))
        self.register_buffer("pf_rows", torch.as_tensor(g.pf_rows))
        # (lap - mu2)^-1 for any mu2: lap is similar to a symmetric matrix per zonal wavenumber, D T D^-1 with
        # D = sqrt(cos phi); its eigenvectors do not depend on mu2
        up, lo, zon = (x[:, 0] for x in s._w)
        d = np.sqrt(s.c[:, 0])
        Q, lam = [], []
        j = np.arange(self.H)
        for m in range(self.W // 2 + 1):
            Tm = np.zeros((self.H, self.H))
            Tm[j, j] = -(up + lo) - 4 * np.sin(m * s.dlam / 2) ** 2 * zon
            Tm[j[:-1], j[:-1] + 1] = up[:-1]
            Tm[j[1:], j[1:] - 1] = lo[1:]
            Sm = (d[:, None] * Tm) / d[None, :]
            w, V = np.linalg.eigh(0.5 * (Sm + Sm.T))
            Q.append(V)
            lam.append(w)
        lam = np.stack(lam)
        null = np.zeros_like(lam)
        null[0, np.abs(lam[0]).argmin()] = 1.0  # the global constant: left out of psi
        scale = float(np.abs(lam).max())
        self.lam_scale = scale
        self.register_buffer("Q", _t(np.stack(Q)))
        self.register_buffer("lam", _t(lam / scale))
        self.register_buffer("keep", _t(1.0 - null))
        self.register_buffer("d", _t(d[:, None]))
        # the numbers that are learned
        self.S = torch.nn.Parameter(torch.eye(self.L))
        self.raw_mu2 = torch.nn.Parameter(torch.full((self.L,), self._inv_softplus(1.0 / (mu_km * 1e3) ** 2 / scale)))
        self.raw_r = torch.nn.Parameter(torch.full((self.L,), self._inv_softplus(1.0 / relax_days)))
        self.couple = float(couple)
        if self.couple > 0:
            p = np.asarray(C.LEVELS_PA, float)
            edge = np.concatenate([[0.0], 0.5 * (p[1:] + p[:-1]), [p[-1] + 0.5 * (p[-1] - p[-2])]])
            dp = np.diff(edge)  # the layer a level stands for
            stab = stability(standard_temperature()) if stab is None else np.asarray(stab, float)
            self.stab = [float(x) for x in stab]
            # k / dp_l is in 1/m^2; kept in the units of the scaled eigenvalues, with dp relative to its mean
            self.register_buffer("k0", _t(F0 ** 2 / (stab * np.diff(p) * dp.mean()) / scale))
            self.register_buffer("dsq", _t(np.sqrt(dp / dp.mean())))
            self.raw_k = torch.nn.Parameter(torch.full((self.L - 1,), self._inv_softplus(self.couple)))

    @staticmethod
    def _inv_softplus(y):
        return float(np.log(np.expm1(y))) if y < 20 else float(y)

    # ---- the numbers in physical units
    def mu2(self):
        return torch.nn.functional.softplus(self.raw_mu2) * self.lam_scale  # 1/m^2

    def rate(self):
        return torch.nn.functional.softplus(self.raw_r) / C.DAY  # 1/s

    def vertical(self, mu2):
        """(G, mode_mu2, E) of the coupling between levels, or (None, None, None) without it.
        G (L, L) in 1/m^2: the stretching term is G psi. mode_mu2 (L,), E (L, L): -mu2 + G in its vertical modes,
        D^(1/2) (-mu2 + G) D^(-1/2) = E diag(-mode_mu2) E^T with D = layer thickness."""
        if self.couple <= 0:
            return None, None, None
        k = torch.nn.functional.softplus(self.raw_k) * self.k0
        z = torch.zeros(1, dtype=k.dtype)
        K = torch.diag(k, 1) + torch.diag(k, -1) - torch.diag(torch.cat([k, z]) + torch.cat([z, k]))
        d = self.dsq
        V = K / (d[:, None] * d[None, :]) - torch.diag(mu2 / self.lam_scale)
        lam, E = torch.linalg.eigh(V.double())
        return K / (d * d)[:, None] * self.lam_scale, (-lam.float()).clamp(min=0.0) * self.lam_scale, E.float()

    # ---- operators (fields are (B, L, H, W))
    def pad(self, x, sign=1.0):
        s, n = torch.roll(x[..., :1, :], self.W // 2, -1), torch.roll(x[..., -1:, :], self.W // 2, -1)
        return torch.cat([sign * s, x, sign * n], -2)

    def _merid(self, x, up, lo):
        dd = x[..., 1:, :] - x[..., :-1, :]
        z = torch.zeros_like(x[..., :1, :])
        return up * torch.cat([dd, z], -2) - lo * torch.cat([z, dd], -2)

    def lap(self, x):
        return self._merid(x, self.up, self.lo) + self.zon * (torch.roll(x, -1, -1) - 2 * x + torch.roll(x, 1, -1))

    def div_f_grad(self, x, fh_up, fh_lo):
        return self._merid(x, fh_up, fh_lo) + self.f * self.zon * (torch.roll(x, -1, -1) - 2 * x + torch.roll(x, 1, -1))

    def inverse(self, x, mu2=None):
        """y with lap(y) - mu2_l y = x; mu2 (L,) in 1/m^2 or None for 0. The global constant of y is left out."""
        X = torch.fft.rfft(x * self.d, dim=-1)  # (B, L, H, M)
        Y = torch.einsum("mjk,bljm->blkm", self.Q.to(X.dtype), X)
        den = self.lam.T[None, None]  # (1, 1, K, M), scaled
        if mu2 is not None:
            den = den - (mu2 / self.lam_scale)[None, :, None, None]
        inv = self.keep.T[None, None] / torch.where(den.abs() > 1e-12, den, torch.ones_like(den)) / self.lam_scale
        Y = torch.einsum("mjk,blkm->bljm", self.Q.to(X.dtype), Y * inv)
        return torch.fft.irfft(Y, n=self.W, dim=-1) / self.d

    def jacobian(self, a, b):
        A, B = self.pad(a), self.pad(b)
        AE, AW, BE, BW = torch.roll(A, -1, -1), torch.roll(A, 1, -1), torch.roll(B, -1, -1), torch.roll(B, 1, -1)
        N, M, S = slice(2, None), slice(1, -1), slice(None, -2)

        def r(x, k):
            return x[..., k, :]
        j1 = (r(AE, M) - r(AW, M)) * (r(B, N) - r(B, S)) - (r(A, N) - r(A, S)) * (r(BE, M) - r(BW, M))
        j2 = r(AE, M) * (r(BE, N) - r(BE, S)) - r(AW, M) * (r(BW, N) - r(BW, S)) \
            - r(A, N) * (r(BE, N) - r(BW, N)) + r(A, S) * (r(BE, S) - r(BW, S))
        j3 = r(B, N) * (r(AE, N) - r(AW, N)) - r(B, S) * (r(AE, S) - r(AW, S)) \
            - r(BE, M) * (r(AE, N) - r(AE, S)) + r(BW, M) * (r(AW, N) - r(AW, S))
        return self.jac * (j1 + j2 + j3)

    def polar(self, x):
        rows = self.pf_rows
        y = torch.fft.irfft(torch.fft.rfft(x[..., rows, :], dim=-1) * self.pf_mask, n=self.W, dim=-1)
        out = x.clone()
        out[..., rows, :] = y
        return out

    def vorticity(self, u, v):
        uc = self.pad(u * self.c, -1.0)
        return ((torch.roll(v, -1, -1) - torch.roll(v, 1, -1)) / (2 * self.dlam)
                - (uc[..., 2:, :] - uc[..., :-2, :]) / (2 * self.dphi)) / (C.A_EARTH * self.c)

    # ---- the transition
    def steer(self, psi):
        return torch.einsum("lm,bmhw->blhw", self.S, psi)

    def psi_of(self, q, mu2, G=None, mode_mu2=None, E=None):
        """psi with lap(psi) - mu2 psi + G psi = q."""
        if G is None:
            return self.inverse(q, mu2)
        d = self.dsq
        qt = torch.einsum("lk,blhw->bkhw", E * d[:, None], q)
        return torch.einsum("lk,bkhw->blhw", E / d[:, None], self.inverse(qt, mode_mu2))

    def q_of(self, zeta, psi, mu2, G=None):
        q = zeta - mu2[None, :, None, None] * psi
        return q if G is None else q + torch.einsum("lm,bmhw->blhw", G, psi)

    def tendency(self, q, mu2, rate, qc, zc, adv_c, dqc, G=None, mode_mu2=None, E=None):
        psi = self.psi_of(q, mu2, G, mode_mu2, E)
        zeta = q + mu2[None, :, None, None] * psi
        carried = zeta + self.f
        if G is not None:
            st = torch.einsum("lm,bmhw->blhw", G, psi)
            zeta = zeta - st
            carried = zeta + self.f + st
        t = -(self.jacobian(self.steer(psi), carried) - adv_c) - rate[None, :, None, None] * (q - qc) \
            - self.nu4 * self.lap(self.lap(zeta - zc)) + dqc
        return self.polar(t)

    def substep(self, q, mu2, rate, qc, zc, adv_c, dqc, G=None, mode_mu2=None, E=None):
        h = C.DAY / self.n_sub
        f = lambda x: self.tendency(x, mu2, rate, qc, zc, adv_c, dqc, G, mode_mu2, E)  # noqa: E731
        k1 = f(q)
        k2 = f(q + h / 2 * k1)
        k3 = f(q + h / 2 * k2)
        return q + h / 6 * (k1 + 2 * k2 + 2 * k3 + f(q + h * k3))

    def one_day(self, q, zc, zc_next, mu2, rate, save_memory=False, G=None, mode_mu2=None, E=None):
        """q a day later. zc, zc_next: relative vorticity of the climatology of this day and the next.
        save_memory: keep only the state between substeps and recompute a substep when its gradient is needed."""
        pc, pc_next = self.inverse(zc), self.inverse(zc_next)
        qc = self.q_of(zc, pc, mu2, G)
        dqc = (self.q_of(zc_next, pc_next, mu2, G) - qc) / C.DAY
        carried = zc + self.f if G is None else zc + self.f + torch.einsum("lm,bmhw->blhw", G, pc)
        adv_c = self.jacobian(self.steer(pc), carried)
        for _ in range(self.n_sub):
            if save_memory:
                q = checkpoint(self.substep, q, mu2, rate, qc, zc, adv_c, dqc, G, mode_mu2, E, use_reentrant=False)
            else:
                q = self.substep(q, mu2, rate, qc, zc, adv_c, dqc, G, mode_mu2, E)
        return q

    def forward(self, zeta0, zc, leads, save_memory=True):
        """zeta0 (B, L, H, W): relative vorticity of the initial day. zc (B, days + 1, L, H, W): that of the
        climatology of the initial day and of every day after it. Returns {lead: psi of that day}."""
        mu2, rate = self.mu2(), self.rate()
        G, mode_mu2, E = self.vertical(mu2)
        zeta0 = self.polar(zeta0)
        q = self.q_of(zeta0, self.inverse(zeta0), mu2, G)
        out = {}
        for day in range(1, max(leads) + 1):
            a, b = zc[:, day - 1], zc[:, day]
            q = self.one_day(q, a, b, mu2, rate, save_memory and q.requires_grad, G, mode_mu2, E)
            if day in leads:
                out[day] = self.psi_of(q, mu2, G, mode_mu2, E)
        return out

    def describe(self):
        """The learned numbers in units a reader can check."""
        with torch.no_grad():
            mu2, r, S = self.mu2().numpy(), self.rate().numpy() * C.DAY, self.S.numpy()
        out = {"levels_hPa": C.LEVELS_HPA, "deformation_length_km": [float(1e-3 / np.sqrt(x)) for x in mu2],
               "relaxation_time_days": [float(1 / x) for x in r], "steering": S.tolist()}
        if self.couple > 0:
            with torch.no_grad():
                _, mode_mu2, _ = self.vertical(self.mu2())
                out["stretching_factor"] = torch.nn.functional.softplus(self.raw_k).tolist()
                out["static_stability"] = self.stab
                out["mode_deformation_km"] = [float(1e-3 / np.sqrt(max(float(x), 1e-30))) for x in mode_mu2]
        return out


class Fields:
    """What the transition needs from the data: relative vorticity of states and of the climatology (torch)."""

    def __init__(self, core, data):
        self.core, self.data = core, data
        with torch.no_grad():
            cl = data._clim
            self.zc = torch.cat([core.polar(core.vorticity(_t(cl[i:i + 61, C.lev("u")]), _t(cl[i:i + 61, C.lev("v")])))
                                 for i in range(0, len(cl), 61)])  # (366, L, H, W)

    def zeta(self, days):
        x = self.data.x[np.asarray(days)]
        with torch.no_grad():
            return self.core.polar(self.core.vorticity(_t(x[:, C.lev("u")]), _t(x[:, C.lev("v")])))

    def clim(self, days, n_days):
        """(B, n_days + 1, L, H, W): the climatology's vorticity on the initial day and the days after it."""
        doy = self.data.doy[np.asarray(days)]
        return torch.stack([self.zc[(doy + k) % len(self.zc)] for k in range(n_days + 1)], 1)


class Learned:
    """A trained Core with the interface the probe uses (scripts/transition_test.py): the change of psi per lead.

    members > 1: the mean of an ensemble. Every member starts from the initial vorticity plus eps times the
    difference of two states of the training years from the same season (random-field perturbations, in pairs of
    opposite sign), so that what the transition cannot know at a long lead averages out instead of being damped
    after the fact."""

    def __init__(self, core, data, batch=16, members=1, eps=0.2, season=30):
        from .transition import Sphere as _S
        self.core, self.fields, self.batch, self.s = core, Fields(core, data), batch, _S(data.grid)
        self.data, self.members, self.eps, self.season = data, int(members), float(eps), season
        self._pool = np.nonzero(data.train)[0]

    def _perturbation(self, day, k):
        """The k-th pair of states for an initial day: two training days within `season` days of its day of year."""
        rng = np.random.default_rng([int(day), int(k)])
        gap = np.abs((self.data.doy[self._pool] - self.data.doy[day] + 183) % 366 - 183)
        near = self._pool[gap <= self.season]
        return rng.choice(near, 2, replace=False)

    def advance_days(self, days, leads=C.LEADS):
        out = {L: [] for L in leads}
        with torch.no_grad():
            for i in range(0, len(days), self.batch):
                d = np.asarray(days[i:i + self.batch])
                z0 = self.fields.zeta(d)
                psi0 = self.core.inverse(z0)
                zc = self.fields.clim(d, max(leads))
                if self.members <= 1:
                    psi = self.core(z0, zc, leads)
                else:
                    psi = {L: 0.0 for L in leads}
                    for k in range((self.members + 1) // 2):
                        ab = np.array([self._perturbation(t, k) for t in d])
                        dz = self.eps * (self.fields.zeta(ab[:, 0]) - self.fields.zeta(ab[:, 1]))
                        for sign in ((1.0, -1.0) if 2 * k + 1 < self.members else (1.0,)):
                            one = self.core(z0 + sign * dz, zc, leads)
                            for L in leads:
                                psi[L] = psi[L] + one[L] / self.members
                for L in leads:
                    out[L].append((psi[L] - psi0).numpy())
        return {L: np.concatenate(v) for L, v in out.items()}

    def courant(self, speed=50.0, lat=60.0):
        dx = C.A_EARTH * np.cos(np.deg2rad(lat)) * self.core.dlam
        return float(speed * C.DAY / self.core.n_sub / dx)


def load(path, data):
    ck = torch.load(path, weights_only=False)
    core = Core(data.grid, **ck["config"])
    core.load_state_dict(ck["state"])
    return core.eval()
