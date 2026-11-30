"""Finite differences on the lat-lon-pressure grid (NumPy). Arrays are (..., L, H, W) or (..., 1, H, W)."""
import numpy as np

from . import contract as C


class Grid:
    def __init__(self, lat_deg, lon_deg, levels_pa=C.LEVELS_PA):
        self.lat_deg = np.asarray(lat_deg, np.float64)
        self.lon_deg = np.asarray(lon_deg, np.float64)
        self.H, self.W = len(self.lat_deg), len(self.lon_deg)
        self.latr = np.deg2rad(self.lat_deg)
        self.dlam = 2 * np.pi / self.W
        phi = self.latr[:, None]
        pole = np.abs(self.lat_deg)[:, None] > 89.9
        cos = np.where(pole, 1.0, np.cos(phi))
        f32 = np.float32
        self.pole = pole
        self.inv_a_cosphi = np.where(pole, 0.0, 1.0 / (C.A_EARTH * cos)).astype(f32)
        self.inv_a = np.full_like(self.inv_a_cosphi, 1.0 / C.A_EARTH)
        self.tanphi_over_a = np.where(pole, 0.0, np.tan(phi) / C.A_EARTH).astype(f32)
        self.f = (2 * C.OMEGA * np.sin(phi)).astype(f32)
        self.p = np.asarray(levels_pa, np.float64)
        self.p3 = self.p[:, None, None].astype(f32)
        w = np.cos(phi)
        self.w = (w / w.mean()).astype(f32)  # area weight, mean 1, shape (H, 1)
        # polar filter: poleward of lat_c keep the zonal wavenumbers the grid resolves as well as at lat_c
        lat_c, M = 60.0, self.W // 2
        self.pf_rows = np.nonzero(np.abs(self.lat_deg) > lat_c)[0]
        keep = np.maximum(1, np.floor(M * np.cos(self.latr[self.pf_rows]) / np.cos(np.deg2rad(lat_c))))
        self.pf_mask = (np.arange(M + 1)[None, :] <= keep[:, None]).astype(f32)

    def polar_filter(self, x):
        """Zonal Fourier truncation of the rows poleward of 60 deg (a tendency filter, x: (..., H, W))."""
        if len(self.pf_rows) == 0 or x.shape[-2] != self.H or x.shape[-1] != self.W:
            return x
        x = np.array(x, copy=True)
        r = self.pf_rows
        x[..., r, :] = np.fft.irfft(np.fft.rfft(x[..., r, :], axis=-1) * self.pf_mask, n=self.W, axis=-1)
        return x

    def ddlam(self, x):
        return (np.roll(x, -1, -1) - np.roll(x, 1, -1)) / np.float32(2 * self.dlam)

    def ddphi(self, x):
        return np.gradient(x, self.latr, axis=-2).astype(x.dtype, copy=False)

    def ddp(self, x):
        if x.shape[-3] != len(self.p):
            raise ValueError("ddp needs a level field")
        return np.gradient(x, self.p, axis=-3).astype(x.dtype, copy=False)

    def lap(self, x):
        d1 = self.ddphi(x)
        d2 = self.ddphi(d1)
        dl2 = (np.roll(x, -1, -1) - 2 * x + np.roll(x, 1, -1)) / np.float32(self.dlam ** 2)
        return self.inv_a_cosphi ** 2 * dl2 + self.inv_a ** 2 * d2 - self.inv_a * self.tanphi_over_a * d1

    def hint(self, x, R=C.R_DRY):
        """Hydrostatic integral: the sum of R x d(ln p) from each level down to the lowest one (0 there).
        With x = virtual temperature this is the geopotential above the lowest level (the thickness)."""
        lnp = np.log(self.p)
        if x.shape[-3] != len(self.p):
            raise ValueError("hint needs a level field")
        out = np.zeros_like(x)
        for k in range(len(self.p) - 2, -1, -1):
            out[..., k, :, :] = out[..., k + 1, :, :] + (x[..., k, :, :] + x[..., k + 1, :, :]) * \
                np.float32(0.5 * R * (lnp[k + 1] - lnp[k]))
        return out

    def column(self, x, g0=C.G0):
        """Mass-weighted column integral (1/g) int x dp over the pressure levels, trapezoid: (..., 1, H, W)."""
        dp = np.diff(self.p)
        w = np.zeros(len(self.p))
        w[:-1] += 0.5 * dp
        w[1:] += 0.5 * dp
        return (x * (w / g0).astype(np.float32)[:, None, None]).sum(-3, keepdims=True)

    def ilap(self, x):
        """Inverse of lap (zero for the part lap cannot see, the global constant): Fourier in longitude and, for
        each zonal wavenumber, the pseudo-inverse of the latitude differences that lap itself uses."""
        if getattr(self, "_ilap", None) is None:
            lam = np.arange(self.W) * self.dlam
            inv = []
            for m in range(self.W // 2 + 1):
                e = np.zeros((self.H, self.H, self.W))
                e[np.arange(self.H), np.arange(self.H)] = np.cos(m * lam)
                Lm = (self.lap(e) * np.cos(m * lam)).sum(-1).T * ((1 if m in (0, self.W // 2) else 2) / self.W)
                inv.append(np.linalg.pinv(Lm, rcond=1e-6))
            self._ilap = np.stack(inv)
        X = np.fft.rfft(np.asarray(x, np.float64), axis=-1)
        return np.fft.irfft(np.einsum("mij,...jm->...im", self._ilap, X), n=self.W, axis=-1).astype(np.float32)

    def divergence(self, u, v):
        return self.inv_a_cosphi * self.ddlam(u) + self.inv_a * self.ddphi(v) - self.tanphi_over_a * v

    def vorticity(self, u, v):
        return self.inv_a_cosphi * self.ddlam(v) - self.inv_a * self.ddphi(u) + self.tanphi_over_a * u

    def omega(self, u, v):
        """Vertical velocity [Pa/s] from continuity, omega = 0 at p = 0, trapezoid downward."""
        div = self.divergence(u, v)
        om = np.empty_like(div)
        om[..., 0, :, :] = -div[..., 0, :, :] * np.float32(self.p[0])
        for k in range(1, len(self.p)):
            dp = np.float32(self.p[k] - self.p[k - 1])
            om[..., k, :, :] = om[..., k - 1, :, :] - 0.5 * (div[..., k, :, :] + div[..., k - 1, :, :]) * dp
        return om
