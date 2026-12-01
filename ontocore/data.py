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
        full = basis(np.arange(366) / 365.25)
        nch = self.x.shape[1]
        self._clim = np.empty((366,) + self.x.shape[1:], np.float32)
        self.std, self.inc_std = np.empty(nch), np.empty(nch)
        w = self.grid.w[None]
        pair = self.train[1:] & self.train[:-1]
        for c in range(nch):  # one channel at a time: the same numbers as a single solve, a fraction of the memory
            xc = self.x[:, c]
            xt = xc[self.train]
            coef = np.linalg.lstsq(Bm, xt.reshape(len(t), -1).astype(np.float64), rcond=None)[0]
            self._clim[:, c] = (full @ coef).astype(np.float32).reshape(366, *xc.shape[1:])
            m = (xt * w).mean()
            self.std[c] = np.sqrt((((xt - m) ** 2) * w).mean())
            d = np.diff(xc, axis=0)[pair]
            self.inc_std[c] = np.sqrt(((d ** 2) * w).mean())

    def clim(self, idx):
        return self._clim[self.doy[np.asarray(idx)]]

    def days(self, years, lo=1, hi=1):
        """Indices t of the given years with t - lo and t + hi inside the record."""
        t = np.nonzero(np.isin(self.year, years))[0]
        return t[(t - lo >= 0) & (t + hi < len(self.x))]

    def ics(self, year, every=3, max_lead=10):
        """Initial conditions: every third day of the year whose longest lead stays inside the year (and whose day
        before, if the record has one, is the day before in the calendar: years need not follow one another)."""
        t = np.nonzero(self.year == year)[0]
        t = t[::every]
        t = t[(self.year[np.minimum(t + max_lead, len(self.x) - 1)] == year) & (t + max_lead < len(self.x))]
        return t[self.follows(t)]

    def follows(self, t):
        """True where index t is the first of the record or the calendar day after index t - 1."""
        t = np.asarray(t)
        start = np.array([np.datetime64(f"{y}-01-01") for y in range(int(self.year.min()), int(self.year.max()) + 2)])
        date = start[self.year - self.year.min()] + self.doy.astype("timedelta64[D]")
        prev = date[np.maximum(t - 1, 0)]
        return (t == 0) | (date[t] - prev == np.timedelta64(1, "D"))
