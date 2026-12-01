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

Processes that can be added to the transition (entities of the ontology's dynamics layer, each with numbers of its
own; all start at "no effect", so a model with a new process starts as the model without it):

    orography   the flow over mountains stretches the lowest layers: what is carried gets + kappa_l f h / H
    thermal     an anomaly of the thickness between levels (temperature) returns at a rate of its own:
                - a_l (G psi - the same of the climatology)_l
    friction    the relative vorticity of the lowest levels is spun down: - e_l (zeta_l - climatology)
    diffusion   the scale-selective damping has a factor per level: nu4 exp(d_l)
    regions     the return time depends on the latitude belt: r_l exp(sum_k c_lk m_k(latitude))
    moisture    an anomaly of the column water vapour of the initial day forces the flow while it fades
    surface     the same for the anomaly of the 2 m temperature
    memory      the error of the transition over the day before the start keeps acting while it fades
    cooling     as thermal, but written so that the anomaly of the thickness can never grow by itself: its return
                rate is a positive multiple g_l of the return rate of the level, - r_l (g_l - 1)(G psi - clim.)_l
    waves       the waves of a band of zonal wavenumbers move along the latitude circle at an angular speed of
                their own: - c_lb d/d(longitude) of the part of q - q_clim. in the band b

The climatology is a solution of this equation by construction, so the transition moves anomalies and the mean
state stays where the data have it. One day is n_sub Runge-Kutta steps; L days are L such days, one after another,
each from the state the day before left: nothing is fitted per lead.
"""
import os

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from . import contract as C
from .processes import ACTS_ON, BELT_EDGES, LAYER_EDGES, PROCESSES, REGIONS, SOURCES, WAVE_BANDS
from .transition import Sphere


F0 = 2 * C.OMEGA * np.sin(np.deg2rad(45.0))  # Coriolis parameter of the quasi-geostrophic coupling
H_SCALE = 8.0e3  # m: depth over which a mountain of height h squeezes the column (f h / H)
FORCE_UNIT = 1.0e-5 / C.DAY  # a forcing of 1 changes q by 1e-5 1/s in a day, per standard deviation of its source
COOL_MAX = 2.0  # the factor on the return of the thickness stays below exp(2) = 7.4
WAVE_UNIT = 10.0  # degrees of longitude per day: the angular speed of a band of waves for a number of 1
WAVE_MAX = 6.0  # the speed stays within 60 degrees per day (the explicit step is stable far beyond)
NU_MAX = 1.6  # the factor on the scale-selective damping stays below exp(1.6) = 5 (the explicit step is stable to 7)


def memberships(lat_deg, width=8.0, edges=None):
    """(belts, H): how much each latitude belongs to each belt (smooth edges, the belts sum to one)."""
    e = torch.as_tensor(np.asarray(BELT_EDGES if edges is None else edges, np.float32))
    return soft_classes(torch.as_tensor(np.asarray(lat_deg, np.float32)), e, width).T.numpy()


def soft_classes(x, edges, width, hard=False):
    """(len(x), len(edges) + 1): membership of every x in the classes that the edges separate. A class holds the
    x between two edges; the memberships of an x sum to one. hard: every x in one class only."""
    s = torch.sigmoid((x[:, None] - edges[None, :]) * (4.0 / width))
    one, zero = torch.ones_like(s[:, :1]), torch.zeros_like(s[:, :1])
    m = torch.cat([one, s], 1) - torch.cat([s, zero], 1)
    if hard:
        m = torch.nn.functional.one_hot(m.argmax(1), m.shape[1]).to(m.dtype)
    return m


# where the tensors live: "cpu", or "cuda" on a GPU server (OC_DEVICE=cuda, or set_device)
DEVICE = torch.device(os.environ.get("OC_DEVICE", "cpu"))


def set_device(name):
    global DEVICE
    DEVICE = torch.device(name)
    return DEVICE


def _t(x):
    return torch.as_tensor(np.asarray(x, np.float32), device=DEVICE)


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
    def __init__(self, g, n_sub=12, nu4=2.0e16, mu_km=2000.0, relax_days=30.0, couple=0.0, stab=None,
                 processes=(), orog=None, layers=0, hard=False, start_hour=0):
        """couple: first value of the learned factor on the stretching coupling between levels (0: no coupling,
        every level on its own). stab: static stability between neighbouring levels (default: standard atmosphere).
        processes: names from PROCESSES that are added to the transition. orog: (H, W) height of the surface in m
        (needed by the process orography).
        layers: with K > 1 the levels are members of K classes of layers that follow one another in pressure. The
        deformation length and the return time are numbers of the class, shared by its members, and the pressures
        where one class ends are learned (soft memberships while learning; hard: every level in one class).
        start_hour: 0, the transition starts from the daily mean of the initial day and gives the state a whole number
        of days later; 18, it starts from the state at 18 UTC of the initial day and gives, for day L, the mean of
        the states at 00/06/12/18 UTC of that day (6, 12, 18 and 24 hours into its L-th day): the daily mean the
        forecast is scored on, without averaging away how the initial day ended."""
        super().__init__()
        assert start_hour in (0, 18), "start_hour: 0 (daily mean) or 18 (18 UTC)"
        assert start_hour == 0 or n_sub % 4 == 0, "the four times of a day need a number of substeps divisible by 4"
        self.start_hour = int(start_hour)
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
        self.layers, self.hard = int(layers), bool(hard)
        n_own = self.layers if self.layers > 1 else self.L  # numbers of the classes, or of every level
        self.raw_mu2 = torch.nn.Parameter(torch.full((n_own,), self._inv_softplus(1.0 / (mu_km * 1e3) ** 2 / scale)))
        self.raw_r = torch.nn.Parameter(torch.full((n_own,), self._inv_softplus(1.0 / relax_days)))
        if self.layers > 1:
            self.register_buffer("lnp", _t(np.log(np.asarray(C.LEVELS_HPA, float))))
            self.layer_edge = torch.nn.Parameter(_t(np.log(LAYER_EDGES[self.layers])))  # ln(hPa), learned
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
        # ---- processes added to the transition: every number starts where the process has no effect
        self.processes = tuple(x for x in PROCESSES if x in set(processes))
        unknown = set(processes) - set(PROCESSES)
        assert not unknown, f"unknown processes {sorted(unknown)}"
        lev = list(C.LEVELS_HPA)
        zeros = lambda n: torch.nn.Parameter(torch.zeros(n))  # noqa: E731
        if "orography" in self.processes:
            assert orog is not None, "the process orography needs the height of the surface"
            self.register_buffer("topo", _t(s.f * np.asarray(orog, float) / H_SCALE))  # (H, W), 1/s
            self.register_buffer("oro_idx", torch.tensor([lev.index(p) for p in ACTS_ON["orography"]]))
            self.oro = zeros(len(ACTS_ON["orography"]))
        if "thermal" in self.processes:
            assert self.couple > 0, "the process thermal acts on the thickness between coupled levels"
            self.thermal = zeros(self.L)  # 1/day
        if "friction" in self.processes:
            self.register_buffer("fric_idx", torch.tensor([lev.index(p) for p in ACTS_ON["friction"]]))
            self.friction = zeros(len(ACTS_ON["friction"]))  # 1/day
        if "diffusion" in self.processes:
            self.log_nu = zeros(self.L)
        if "regions" in self.processes:
            self.register_buffer("lat", _t(g.lat_deg))
            self.region = torch.nn.Parameter(torch.zeros(self.L, len(REGIONS)))
            self.belt_edge = torch.nn.Parameter(_t(BELT_EDGES) / 10.0)  # in tens of degrees, learned
        self.sources = [x for x in self.processes if x in SOURCES]
        for name in self.sources:
            setattr(self, "amp_" + name, zeros(self.L))  # in FORCE_UNIT per standard deviation of the source
            setattr(self, "raw_tau_" + name, torch.nn.Parameter(torch.tensor(self._inv_softplus(5.0))))  # days
        if "cooling" in self.processes:
            assert self.couple > 0, "the process cooling acts on the thickness between coupled levels"
            self.log_cool = zeros(self.L)  # log of the factor on the return rate of the level
        if "waves" in self.processes:
            k = np.arange(g.W // 2 + 1)
            band = np.stack([(k >= lo) & (k <= hi) for _, lo, hi in WAVE_BANDS]).astype(float)  # (bands, wavenumbers)
            self.register_buffer("wave_k", _t(band * k * np.deg2rad(WAVE_UNIT) / C.DAY))  # 1/s for a number of 1
            self.wave_speed = torch.nn.Parameter(torch.zeros(self.L, len(WAVE_BANDS)))  # in WAVE_UNIT, eastward
        self.has_memory = "memory" in self.processes
        if self.has_memory:  # the part of the error of the day before the start that keeps acting, and for how long
            self.amp_memory = zeros(self.L)  # 1: the whole error of that day is added again during the first day
            self.raw_tau_memory = torch.nn.Parameter(torch.tensor(self._inv_softplus(3.0)))  # days
        self.to(DEVICE)

    @staticmethod
    def _inv_softplus(y):
        return float(np.log(np.expm1(y))) if y < 20 else float(y)

    # ---- the numbers in physical units
    LAYER_WIDTH = 0.25  # in ln(pressure): how sharp the boundary between two classes of layers is while learning

    def layer_membership(self):
        """(L, K): membership of every level in the classes of layers."""
        return soft_classes(self.lnp, self.layer_edge, self.LAYER_WIDTH, self.hard)

    def _per_level(self, raw):
        v = torch.nn.functional.softplus(raw)
        return self.layer_membership() @ v if self.layers > 1 else v

    def mu2(self):
        return self._per_level(self.raw_mu2) * self.lam_scale  # 1/m^2, per level

    def rate(self):
        return self._per_level(self.raw_r) / C.DAY  # 1/s, per level

    def tie_from(self, state):
        """Start the classes of layers from a model that has numbers per level: every class takes the mean of its
        members (in the raw numbers), and everything else is copied."""
        own = self.state_dict()
        with torch.no_grad():
            m = soft_classes(self.lnp, self.layer_edge, self.LAYER_WIDTH, True)  # (L, K)
            for k in ("raw_mu2", "raw_r"):
                if state[k].shape[0] == self.L and self.layers > 1:
                    v = torch.nn.functional.softplus(state[k])
                    mean = (m * v[:, None]).sum(0) / m.sum(0).clamp(min=1)
                    own[k] = torch.log(torch.expm1(mean.clamp(min=1e-8)))
                else:
                    own[k] = state[k]
            for k, v in state.items():
                if k in own and k not in ("raw_mu2", "raw_r") and own[k].shape == v.shape:
                    own[k] = v
        self.load_state_dict(own)
        return [k for k in own if k not in state or state[k].shape != own[k].shape]  # what has to be learned anew

    def vertical(self, mu2):
        """(G, mode_mu2, E) of the coupling between levels, or (None, None, None) without it.
        G (L, L) in 1/m^2: the stretching term is G psi. mode_mu2 (L,), E (L, L): -mu2 + G in its vertical modes,
        D^(1/2) (-mu2 + G) D^(-1/2) = E diag(-mode_mu2) E^T with D = layer thickness."""
        if self.couple <= 0:
            return None, None, None
        k = torch.nn.functional.softplus(self.raw_k) * self.k0
        z = torch.zeros(1, dtype=k.dtype, device=k.device)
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

    def _on_levels(self, idx, values):
        """(L,) with `values` on the levels idx and zero elsewhere."""
        return torch.zeros(self.L, dtype=values.dtype, device=values.device).scatter(0, idx, values)

    BELT_WIDTH = 8.0  # degrees: how sharp the edge between two latitude belts is

    def belts(self):
        """(H, belts): membership of every latitude in the belts, with the learned edges."""
        return soft_classes(self.lat, self.belt_edge * 10.0, self.BELT_WIDTH)

    def carried_extra(self):
        """What the processes add to the quantity the flow carries: (1, L, H, W) or None."""
        if "orography" not in self.processes:
            return None
        return self._on_levels(self.oro_idx, self.oro)[None, :, None, None] * self.topo[None, None]

    def forcing(self, src, day, mem=None):
        """(B, L, H, W) forcing of q during `day` (1 = the first day) from the initial anomalies src (B, sources,
        H, W) and from the error of the day before the start mem (B, L, H, W; Fields.memory), each fading with a
        time scale of its own; None without such a process."""
        out = None
        if self.sources and src is not None:
            out = 0.0
            for k, name in enumerate(self.sources):
                tau = torch.nn.functional.softplus(getattr(self, "raw_tau_" + name))
                amp = getattr(self, "amp_" + name) * torch.exp(-(day - 0.5) / tau) * FORCE_UNIT
                out = out + amp[None, :, None, None] * src[:, k, None]
        if self.has_memory and mem is not None:
            tau = torch.nn.functional.softplus(self.raw_tau_memory)
            amp = self.amp_memory * torch.exp(-(day - 0.5) / tau) / C.DAY
            out = (0.0 if out is None else out) + amp[None, :, None, None] * mem
        return out

    def day_error(self, zeta_before, zeta0, zc, src=None):
        """q of a day minus the q that the transition forecast for it from the day before (B, L, H, W), without the
        process memory: what that process reads. zc (B, 2, L, H, W): the climatology of the two days."""
        mu2, rate = self.mu2(), self.rate()
        G, mode_mu2, E = self.vertical(mu2)
        zb, z0 = self.polar(zeta_before), self.polar(zeta0)
        q = self.q_of(zb, self.inverse(zb), mu2, G)
        q = self.one_day(q, zc[:, 0], zc[:, 1], mu2, rate, False, G, mode_mu2, E, self.forcing(src, 1))
        return self.q_of(z0, self.inverse(z0), mu2, G) - q

    def tendency(self, q, mu2, rate, qc, zc, adv_c, dqc, G=None, mode_mu2=None, E=None, stc=None, force=None):
        psi = self.psi_of(q, mu2, G, mode_mu2, E)
        zeta = q + mu2[None, :, None, None] * psi
        carried = zeta + self.f
        st = None
        if G is not None:
            st = torch.einsum("lm,bmhw->blhw", G, psi)
            zeta = zeta - st
            carried = zeta + self.f + st
        P = self.processes
        if "orography" in P:
            carried = carried + self.carried_extra()
        damp = rate[None, :, None, None]
        if "regions" in P:
            damp = damp * torch.exp(self.region @ self.belts().T)[None, :, :, None]
        nu = self.nu4
        if "diffusion" in P:
            nu = self.nu4 * torch.exp(self.log_nu.clamp(max=NU_MAX))[None, :, None, None]
        t = -(self.jacobian(self.steer(psi), carried) - adv_c) - damp * (q - qc) \
            - nu * self.lap(self.lap(zeta - zc)) + dqc
        if "thermal" in P:
            t = t - (self.thermal / C.DAY)[None, :, None, None] * (st - stc)
        if "cooling" in P:  # the thickness returns at the rate of the level times a positive factor
            t = t - damp * torch.expm1(self.log_cool.clamp(max=COOL_MAX))[None, :, None, None] * (st - stc)
        if "waves" in P:  # d/d(longitude) of the band, times its angular speed
            ck = self.wave_speed.clamp(-WAVE_MAX, WAVE_MAX) @ self.wave_k  # (L, wavenumbers), 1/s times k
            t = t - torch.fft.irfft(1j * ck[None, :, None, :] * torch.fft.rfft(q - qc, dim=-1), n=q.shape[-1], dim=-1)
        if "friction" in P:
            t = t - (self._on_levels(self.fric_idx, self.friction) / C.DAY)[None, :, None, None] * (zeta - zc)
        if force is not None:
            t = t + force
        return self.polar(t)

    def substep(self, q, mu2, rate, qc, zc, adv_c, dqc, G=None, mode_mu2=None, E=None, stc=None, force=None):
        h = C.DAY / self.n_sub
        f = lambda x: self.tendency(x, mu2, rate, qc, zc, adv_c, dqc, G, mode_mu2, E, stc, force)  # noqa: E731
        k1 = f(q)
        k2 = f(q + h / 2 * k1)
        k3 = f(q + h / 2 * k2)
        return q + h / 6 * (k1 + 2 * k2 + 2 * k3 + f(q + h * k3))

    def one_day(self, q, zc, zc_next, mu2, rate, save_memory=False, G=None, mode_mu2=None, E=None, force=None,
                quarters=None):
        """q a day later. zc, zc_next: relative vorticity of the climatology of this day and the next.
        save_memory: keep only the state between substeps and recompute a substep when its gradient is needed.
        force: (B, L, H, W) forcing of q during this day, or None.
        quarters: a list that gets q after each quarter of the day (6, 12, 18 and 24 hours)."""
        pc, pc_next = self.inverse(zc), self.inverse(zc_next)
        qc = self.q_of(zc, pc, mu2, G)
        dqc = (self.q_of(zc_next, pc_next, mu2, G) - qc) / C.DAY
        stc = None if G is None else torch.einsum("lm,bmhw->blhw", G, pc)
        carried = zc + self.f if G is None else zc + self.f + stc
        if "orography" in self.processes:
            carried = carried + self.carried_extra()
        adv_c = self.jacobian(self.steer(pc), carried)
        for k in range(self.n_sub):
            if save_memory:
                q = checkpoint(self.substep, q, mu2, rate, qc, zc, adv_c, dqc, G, mode_mu2, E, stc, force,
                               use_reentrant=False)
            else:
                q = self.substep(q, mu2, rate, qc, zc, adv_c, dqc, G, mode_mu2, E, stc, force)
            if quarters is not None and (k + 1) % (self.n_sub // 4) == 0:
                quarters.append(q)
        return q

    def forward(self, zeta0, zc, leads, save_memory=True, src=None, mem=None):
        """zeta0 (B, L, H, W): relative vorticity of the initial day. zc (B, days + 1, L, H, W): that of the
        climatology of the initial day and of every day after it. src (B, sources, H, W): the initial anomalies
        that force the flow (Fields.sources), for the processes that have one. mem (B, L, H, W): the error of the
        day before the start (Fields.memory), for the process memory. Returns {lead: psi of that day}; with
        start_hour 18 zeta0 is that of 18 UTC and psi of a day is the mean of its four times (psi is linear in q)."""
        mu2, rate = self.mu2(), self.rate()
        G, mode_mu2, E = self.vertical(mu2)
        zeta0 = self.polar(zeta0)
        q = self.q_of(zeta0, self.inverse(zeta0), mu2, G)
        out = {}
        for day in range(1, max(leads) + 1):
            a, b = zc[:, day - 1], zc[:, day]
            quarters = [] if self.start_hour and day in leads else None
            q = self.one_day(q, a, b, mu2, rate, save_memory and q.requires_grad, G, mode_mu2, E,
                             self.forcing(src, day, mem), quarters)
            if day in leads:
                out[day] = self.psi_of(q if quarters is None else torch.stack(quarters).mean(0), mu2, G, mode_mu2, E)
        return out

    def describe(self):
        """The learned numbers in units a reader can check."""
        with torch.no_grad():
            mu2, r, S = self.mu2().cpu().numpy(), self.rate().cpu().numpy() * C.DAY, self.S.cpu().numpy()
        out = {"levels_hPa": C.LEVELS_HPA, "deformation_length_km": [float(1e-3 / np.sqrt(x)) for x in mu2],
               "relaxation_time_days": [float(1 / x) for x in r], "steering": S.tolist()}
        if self.start_hour:
            out["start_hour_utc"] = self.start_hour
        if self.couple > 0:
            with torch.no_grad():
                _, mode_mu2, _ = self.vertical(self.mu2())
                out["stretching_factor"] = torch.nn.functional.softplus(self.raw_k).tolist()
                out["static_stability"] = self.stab
                out["mode_deformation_km"] = [float(1e-3 / np.sqrt(max(float(x), 1e-30))) for x in mode_mu2]
        if self.processes:
            out["processes"] = self.describe_processes()
        if self.layers > 1:
            with torch.no_grad():
                m = soft_classes(self.lnp, self.layer_edge, self.LAYER_WIDTH, True).cpu().numpy()
                sp = torch.nn.functional.softplus
                out["layer_classes"] = {
                    "edges_hPa": torch.exp(self.layer_edge).tolist(), "hard": self.hard,
                    "members": [[int(p) for p, x in zip(C.LEVELS_HPA, m[:, k]) if x > 0.5] for k in range(self.layers)],
                    "deformation_length_km": [float(1e-3 / np.sqrt(x)) for x in (sp(self.raw_mu2) * self.lam_scale)],
                    "relaxation_time_days": [float(1 / x) for x in sp(self.raw_r)]}
        return out

    def describe_processes(self):
        """{process: its learned numbers}, in the units the ontology stores."""
        out = {}
        with torch.no_grad():
            P = self.processes
            if "orography" in P:
                out["orography"] = {"levels_hPa": ACTS_ON["orography"], "strength": self.oro.tolist(),
                                    "depth_m": H_SCALE}
            if "thermal" in P:
                out["thermal"] = {"rate_per_day": self.thermal.tolist()}
            if "friction" in P:
                out["friction"] = {"levels_hPa": ACTS_ON["friction"], "rate_per_day": self.friction.tolist()}
            if "diffusion" in P:
                out["diffusion"] = {"factor": torch.exp(self.log_nu.clamp(max=NU_MAX)).tolist()}
            if "cooling" in P:
                out["cooling"] = {"factor": torch.exp(self.log_cool.clamp(max=COOL_MAX)).tolist()}
            if "waves" in P:
                out["waves"] = {"bands": [[lo, hi] for _, lo, hi in WAVE_BANDS],
                                "speed_deg_per_day": (self.wave_speed.clamp(-WAVE_MAX, WAVE_MAX) * WAVE_UNIT).tolist()}
            if "regions" in P:
                out["regions"] = {"names": [r[0] for r in REGIONS], "factor": torch.exp(self.region).tolist(),
                                  "edges": (self.belt_edge * 10.0).tolist()}
            for name in self.sources:
                out[name] = {"source": SOURCES[name], "strength": getattr(self, "amp_" + name).tolist(),
                             "fading_days": float(torch.nn.functional.softplus(getattr(self, "raw_tau_" + name)))}
            if self.has_memory:
                out["memory"] = {"source": "day_before", "strength": self.amp_memory.tolist(),
                                 "fading_days": float(torch.nn.functional.softplus(self.raw_tau_memory))}
        return out

    def set_processes(self, numbers):
        """Put stored numbers (the format of describe_processes) back into the model."""
        with torch.no_grad():
            f32 = lambda x: torch.as_tensor(np.asarray(x, np.float32))  # noqa: E731
            for name, n in numbers.items():
                if name == "orography":
                    self.oro.copy_(f32(n["strength"]))
                elif name == "thermal":
                    self.thermal.copy_(f32(n["rate_per_day"]))
                elif name == "friction":
                    self.friction.copy_(f32(n["rate_per_day"]))
                elif name == "diffusion":
                    self.log_nu.copy_(torch.log(f32(n["factor"])))
                elif name == "cooling":
                    self.log_cool.copy_(torch.log(f32(n["factor"])))
                elif name == "waves":
                    self.wave_speed.copy_(f32(n["speed_deg_per_day"]) / WAVE_UNIT)
                elif name == "regions":
                    self.region.copy_(torch.log(f32(n["factor"])))
                    self.belt_edge.copy_(f32(n["edges"]) / 10.0)
                else:
                    getattr(self, "amp_" + name).copy_(f32(n["strength"]))
                    getattr(self, "raw_tau_" + name).fill_(self._inv_softplus(float(n["fading_days"])))


SIX_INDEX = {0: 0, 6: 1, 12: 2, 18: 3}  # time of day (UTC) -> index in the four times of data.six


class Fields:
    """What the transition needs from the data: relative vorticity of states and of the climatology (torch)."""

    def __init__(self, core, data):
        self.core, self.data = core, data
        with torch.no_grad():
            cl = data._clim
            self.zc = torch.cat([core.polar(core.vorticity(_t(cl[i:i + 61, C.lev("u")]), _t(cl[i:i + 61, C.lev("v")])))
                                 for i in range(0, len(cl), 61)])  # (366, L, H, W)

    def zeta(self, days):
        """Relative vorticity of the daily means of the days."""
        x = self.data.x[np.asarray(days)]
        with torch.no_grad():
            return self.core.polar(self.core.vorticity(_t(x[:, C.lev("u")]), _t(x[:, C.lev("v")])))

    def zeta0(self, days):
        """Relative vorticity of the state the transition starts from: the daily mean, or with start_hour 18 the
        state at 18 UTC of the day (data.six, minus the mean difference of 18 UTC from the daily mean)."""
        if not self.core.start_hour:
            return self.zeta(days)
        assert getattr(self.data, "six", None) is not None, "start_hour 18 needs the four times of the days"
        x = self.data.six.at(days, SIX_INDEX[self.core.start_hour])
        with torch.no_grad():
            return self.core.polar(self.core.vorticity(_t(x[:, C.lev("u")]), _t(x[:, C.lev("v")])))

    def clim(self, days, n_days):
        """(B, n_days + 1, L, H, W): the climatology's vorticity on the initial day and the days after it."""
        doy = self.data.doy[np.asarray(days)]
        return torch.stack([self.zc[(doy + k) % len(self.zc)] for k in range(n_days + 1)], 1)

    def sources(self, days):
        """(B, sources, H, W): the anomalies of the initial day that force the flow, in standard deviations of
        their variable; None if the transition has no such process."""
        if not self.core.sources:
            return None
        days = np.asarray(days)
        ch = [C.IDX[SOURCES[name]] for name in self.core.sources]
        x = self.data.x[days][:, ch]
        cl = self.data._clim[self.data.doy[days]][:, ch]
        return _t((x - cl) / self.data.std[ch][None, :, None, None])

    def memory(self, days):
        """(B, L, H, W): what the transition got wrong over the day before each initial day (q of the initial day
        minus the forecast for it that started a day earlier), read without gradient; None if the transition has
        no process memory. An initial day without a day before it gets zero."""
        if not self.core.has_memory:
            return None
        days = np.asarray(days)
        before = np.maximum(days - 1, 0)
        with torch.no_grad():
            e = self.core.day_error(self.zeta0(before), self.zeta0(days), self.clim(before, 1), self.sources(before))
            e[torch.as_tensor(days < 1, device=e.device)] = 0.0
        return e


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
                z0 = self.fields.zeta0(d)
                psi0 = self.core.inverse(self.fields.zeta(d))  # the change is handed over to the daily mean
                zc = self.fields.clim(d, max(leads))
                src, mem = self.fields.sources(d), self.fields.memory(d)
                if self.members <= 1:
                    psi = self.core(z0, zc, leads, src=src, mem=mem)
                else:
                    psi = {L: 0.0 for L in leads}
                    for k in range((self.members + 1) // 2):
                        ab = np.array([self._perturbation(t, k) for t in d])
                        dz = self.eps * (self.fields.zeta(ab[:, 0]) - self.fields.zeta(ab[:, 1]))
                        for sign in ((1.0, -1.0) if 2 * k + 1 < self.members else (1.0,)):
                            one = self.core(z0 + sign * dz, zc, leads, src=src, mem=mem)
                            for L in leads:
                                psi[L] = psi[L] + one[L] / self.members
                for L in leads:
                    out[L].append((psi[L] - psi0).cpu().numpy())
        return {L: np.concatenate(v) for L, v in out.items()}

    def courant(self, speed=50.0, lat=60.0):
        dx = C.A_EARTH * np.cos(np.deg2rad(lat)) * self.core.dlam
        return float(speed * C.DAY / self.core.n_sub / dx)


def cpu_state(module):
    """The state of a module on the CPU: a checkpoint that loads anywhere."""
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def load(path, data):
    ck = torch.load(path, weights_only=False, map_location="cpu")
    core = Core(data.grid, **ck["config"])
    core.load_state_dict(ck["state"])
    return core.eval()
