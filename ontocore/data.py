"""ERA5 daily means in memory, day-of-year climatology of the training years, channel statistics."""
import os

import numpy as np

from . import contract as C
from .grid import Grid


class Data:
    def __init__(self, root, years, train_years):
        st = np.load(os.path.join(root, "static.npz"))
        self.grid = Grid(st["lat"], st["lon"])
        xs, doy, yr = [], [], []
        for y in years:
            a = np.load(os.path.join(root, f"{y}.npy"), mmap_mode="r")
            xs.append(a)
            doy.append(np.arange(len(a)))
            yr.append(np.full(len(a), y))
        self.x = np.concatenate(xs, 0)  # (T, NCH, H, W) float32, SI
        self.doy, self.year = np.concatenate(doy), np.concatenate(yr)
        self.train = np.isin(self.year, train_years)
        self._fit_clim()

    def _fit_clim(self, n_harm=3):
        """Mean annual cycle per grid point and channel: least-squares fit of n_harm annual harmonics."""
        t = self.doy[self.train] / 365.25

        def basis(tt):
            cols = [np.ones_like(tt)]
            for k in range(1, n_harm + 1):
                cols += [np.cos(2 * np.pi * k * tt), np.sin(2 * np.pi * k * tt)]
            return np.stack(cols, 1)
        Bm = basis(t)
        X = self.x[self.train].reshape(len(t), -1).astype(np.float64)
        coef = np.linalg.lstsq(Bm, X, rcond=None)[0]
        self._clim = (basis(np.arange(366) / 365.25) @ coef).astype(np.float32).reshape(366, *self.x.shape[1:])
        w = self.grid.w[None, None]
        xt = self.x[self.train]
        m = (xt * w).mean((0, 2, 3), keepdims=True)
        self.std = np.sqrt((((xt - m) ** 2) * w).mean((0, 2, 3))).astype(np.float64)  # (NCH,)
        d = np.diff(self.x, axis=0)[self.train[1:] & self.train[:-1]]
        self.inc_std = np.sqrt(((d ** 2) * w).mean((0, 2, 3))).astype(np.float64)

    def clim(self, idx):
        return self._clim[self.doy[np.asarray(idx)]]

    def days(self, years, lo=1, hi=1):
        """Indices t of the given years with t - lo and t + hi inside the record."""
        t = np.nonzero(np.isin(self.year, years))[0]
        return t[(t - lo >= 0) & (t + hi < len(self.x))]

    def ics(self, year, every=3, max_lead=10):
        """Initial conditions: every third day of the year whose longest lead stays inside the year."""
        t = np.nonzero(self.year == year)[0]
        t = t[::every]
        return t[(self.year[np.minimum(t + max_lead, len(self.x) - 1)] == year) & (t + max_lead < len(self.x))]
