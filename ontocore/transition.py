"""Transition of the slow part of the flow: the stream function moved forward in time by the vorticity equation.

The direct forecasts of this repository read every lead off the initial state with its own coefficients, so what is
learned for day 1 is not used for day 3. A transition is the other way to reach a later day: one property of the
flow is changed by its own law over a short step, the step is repeated, and the other properties follow through
relations that hold at every time (balance relations). The property taken here is the one the textbook route
singled out in the data (docs/theory_design.md): the rotational flow.

    q = lap(psi) - mu2 psi                              the property that is moved (mu2 = 0: the relative vorticity)
    dq/dt = -J(psi, lap(psi) + f) - nu4 lap(lap(lap(psi)))            Satoh eq. 20.2.41 without the divergent part
    J(a, b) = (da/dlam db/dphi - da/dphi db/dlam) / (a^2 cos phi)     transport of b by the rotational wind of a

The substep is short enough for the transport to be stable on this mesh (Courant number below one, Evans sec.
7.2.4), so it can be iterated, unlike the one-day step of the direct forecast. After L days the change of psi is
handed to the other properties:

    wind          the rotational wind of the change of psi                     (Satoh eq. 20.2.34)
    geopotential  linear balance, lap(dPhi) = div(f grad(d psi))               (geostrophic balance, Satoh eq. 2.2.1)
    temperature   hydrostatic balance, dT = -(p / R) d(dPhi)/dp                (Satoh eq. 3.3.43)

mu2 > 0 is the equivalent-barotropic form, in which the longest waves do not run westward too fast.
Each level is moved on its own: no vertical coupling, no divergence, no heating.

The operators here are not those of ontocore.grid: iteration needs a discretisation that does not create energy.
The Laplacian is in flux form (no flux through the poles), the transport is Arakawa's Jacobian (it conserves the
mean vorticity, energy and enstrophy on a uniform mesh), and rows next to a pole take their neighbours from across it.
"""
import numpy as np

from . import contract as C


class Sphere:
    """Flux-form operators on the latitude-longitude mesh of a Grid. Fields are (..., H, W)."""

    def __init__(self, g):
        self.g, self.H, self.W = g, g.H, g.W
        self.dphi, self.dlam = float(np.deg2rad(g.lat_deg[1] - g.lat_deg[0])), float(g.dlam)
        phi = g.latr
        half = np.concatenate([[-np.pi / 2], 0.5 * (phi[1:] + phi[:-1]), [np.pi / 2]])
        self.c = np.cos(phi)[:, None]
        self.ch = np.cos(half)
        self.ch[0] = self.ch[-1] = 0.0
        self.fh = 2 * C.OMEGA * np.sin(half)
        self.f = (2 * C.OMEGA * np.sin(phi))[:, None].astype(np.float32)
        a2 = C.A_EARTH ** 2
        self._w = (self.ch[1:, None] / (a2 * self.c * self.dphi ** 2), self.ch[:-1, None] / (a2 * self.c * self.dphi ** 2),
                   1.0 / (a2 * self.c ** 2 * self.dlam ** 2))  # in double precision, for the inverse
        self.up = self._w[0].astype(np.float32)   # weight of x[j+1] - x[j]
        self.lo = self._w[1].astype(np.float32)   # weight of x[j] - x[j-1]
        self.zon = self._w[2].astype(np.float32)
        self.upf = (self.up * self.fh[1:, None]).astype(np.float32)
        self.lof = (self.lo * self.fh[:-1, None]).astype(np.float32)
        self.jac = (1.0 / (12 * self.dlam * self.dphi * a2 * self.c)).astype(np.float32)
        self._inv = {}

    def pad(self, x, sign=1.0):
        """Two more rows: the neighbours across the poles (the same row, half a turn away; sign -1 for a wind)."""
        s, n = np.roll(x[..., :1, :], self.W // 2, -1), np.roll(x[..., -1:, :], self.W // 2, -1)
        return np.concatenate([sign * s, x, sign * n], -2)

    def _merid(self, x, up, lo):
        d = np.diff(x, axis=-2)  # x[j+1] - x[j], (..., H-1, W)
        z = np.zeros_like(x[..., :1, :])
        return up * np.concatenate([d, z], -2) - lo * np.concatenate([z, d], -2)

    def lap(self, x):
        return self._merid(x, self.up, self.lo) + self.zon * (np.roll(x, -1, -1) - 2 * x + np.roll(x, 1, -1))

    def div_f_grad(self, x):
        """div(f grad x): the right-hand side of the linear balance equation."""
        return self._merid(x, self.upf, self.lof) + self.f * self.zon * (np.roll(x, -1, -1) - 2 * x + np.roll(x, 1, -1))

    def inverse(self, x, mu2=0.0):
        """The y with lap(y) - mu2 y = x (mu2 = 0: the one without a global mean)."""
        if mu2 not in self._inv:
            mats = []
            for m in range(self.W // 2 + 1):
                k2 = 4 * np.sin(m * self.dlam / 2) ** 2
                Tm = np.zeros((self.H, self.H))
                j = np.arange(self.H)
                up, lo, zon = (x[:, 0] for x in self._w)
                Tm[j, j] = -(up + lo) - k2 * zon - mu2
                Tm[j[:-1], j[:-1] + 1] = up[:-1]
                Tm[j[1:], j[1:] - 1] = lo[1:]
                mats.append(np.linalg.pinv(Tm, rcond=1e-6) if (m == 0 and mu2 == 0) else np.linalg.inv(Tm))
            self._inv[mu2] = np.stack(mats)
        X = np.fft.rfft(np.asarray(x, np.float64), axis=-1)
        Y = np.einsum("mij,...jm->...im", self._inv[mu2], X, optimize=True)
        return np.fft.irfft(Y, n=self.W, axis=-1).astype(np.float32)

    def jacobian(self, a, b):
        """Arakawa (1966): (da/dlam db/dphi - da/dphi db/dlam) / (a^2 cos phi)."""
        A, B = self.pad(a), self.pad(b)
        AE, AW, BE, BW = np.roll(A, -1, -1), np.roll(A, 1, -1), np.roll(B, -1, -1), np.roll(B, 1, -1)
        N, M, S = slice(2, None), slice(1, -1), slice(None, -2)

        def r(x, k):
            return x[..., k, :]
        j1 = (r(AE, M) - r(AW, M)) * (r(B, N) - r(B, S)) - (r(A, N) - r(A, S)) * (r(BE, M) - r(BW, M))
        j2 = r(AE, M) * (r(BE, N) - r(BE, S)) - r(AW, M) * (r(BW, N) - r(BW, S)) \
            - r(A, N) * (r(BE, N) - r(BW, N)) + r(A, S) * (r(BE, S) - r(BW, S))
        j3 = r(B, N) * (r(AE, N) - r(AW, N)) - r(B, S) * (r(AE, S) - r(AW, S)) \
            - r(BE, M) * (r(AE, N) - r(AE, S)) + r(BW, M) * (r(AW, N) - r(AW, S))
        return self.jac * (j1 + j2 + j3)

    def grad(self, x):
        """(dx/dlam / (a cos phi), dx/dphi / a) of a scalar."""
        X = self.pad(x)
        return ((np.roll(x, -1, -1) - np.roll(x, 1, -1)) / np.float32(2 * self.dlam * C.A_EARTH) / self.c).astype(
            np.float32), ((X[..., 2:, :] - X[..., :-2, :]) / np.float32(2 * self.dphi * C.A_EARTH)).astype(np.float32)

    def vorticity(self, u, v):
        uc = self.pad(u * self.c.astype(np.float32), -1.0)
        return ((np.roll(v, -1, -1) - np.roll(v, 1, -1)) / np.float32(2 * self.dlam)
                - (uc[..., 2:, :] - uc[..., :-2, :]) / np.float32(2 * self.dphi)) / (C.A_EARTH * self.c).astype(np.float32)


class Vorticity:
    """The transition. advance(u, v) returns {lead in days: change of psi since the initial day}."""

    def __init__(self, g, mu_km=0.0, nu4=2.0e16, n_sub=16):
        self.g, self.s, self.nu4, self.n_sub = g, Sphere(g), np.float32(nu4), n_sub
        self.mu2 = 0.0 if not mu_km else 1.0 / (mu_km * 1e3) ** 2

    def tendency(self, q):
        s = self.s
        psi = s.inverse(q, self.mu2)
        zeta = q + np.float32(self.mu2) * psi if self.mu2 else q
        t = -s.jacobian(psi, zeta + s.f) - self.nu4 * s.lap(s.lap(zeta))
        return self.g.polar_filter(t.astype(np.float32))

    def advance(self, u, v, leads=C.LEADS):
        s, h = self.s, np.float32(C.DAY / self.n_sub)
        zeta = self.g.polar_filter(s.vorticity(u, v).astype(np.float32))
        psi0 = s.inverse(zeta, 0.0)
        q = zeta - np.float32(self.mu2) * psi0 if self.mu2 else zeta
        out, f = {}, self.tendency
        with np.errstate(all="ignore"):
            for day in range(1, max(leads) + 1):
                for _ in range(self.n_sub):
                    k1 = f(q)
                    k2 = f(q + h / 2 * k1)
                    k3 = f(q + h / 2 * k2)
                    q = q + h / 6 * (k1 + 2 * k2 + 2 * k3 + f(q + h * k3))
                if day in leads:
                    out[day] = s.inverse(q, self.mu2) - psi0
        return out

    def courant(self, speed=50.0, lat=60.0):
        """Courant number of the substep for the given flow speed (the mesh is filtered poleward of 60 degrees)."""
        dx = C.A_EARTH * np.cos(np.deg2rad(lat)) * self.g.dlam
        return float(speed * C.DAY / self.n_sub / dx)


def handover(g, dpsi, s=None):
    """What the change of psi means for the other properties: (du, dv, dPhi, dT), each (B, levels, H, W)."""
    s = s or Sphere(g)
    gx, gy = s.grad(dpsi)
    dphi = s.inverse(s.div_f_grad(dpsi), 0.0)
    dT = -(g.p3 / np.float32(C.R_DRY)) * g.ddp(dphi)
    return -gy, gx, dphi, dT.astype(np.float32)


def increments(g, dpsi, s=None):
    """The handed-over change as a state increment (B, NCH, H, W); channels the transition says nothing about are 0.
    The lowest level stands for the surface: msl and sp take the change of geopotential there, t2m of temperature."""
    du, dv, dphi, dT = handover(g, dpsi, s)
    out = np.zeros((dpsi.shape[0], C.NCH) + dpsi.shape[2:], np.float32)
    out[:, C.lev("u")], out[:, C.lev("v")], out[:, C.lev("z")], out[:, C.lev("t")] = du, dv, dphi, dT
    out[:, C.IDX["msl"]] = out[:, C.IDX["sp"]] = dphi[:, -1]
    out[:, C.IDX["t2m"]] = dT[:, -1]
    return out
