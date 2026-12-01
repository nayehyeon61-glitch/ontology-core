"""The same data as ontocore.data.Data, read from disk when a day is asked for (a few hundred MB less in memory).

Data copies every year into memory; here the yearly files stay memory-mapped and an index picks days out of them.
The climatology and the statistics are fitted by the code of Data, channel by channel, so the numbers are the same.
"""
import os

import numpy as np

from .data import Data
from .grid import Grid


class Days:
    """The days of several yearly arrays as one array: x[days] and x[:, channel] read what is asked for."""

    def __init__(self, arrays):
        self.a = arrays
        self.off = np.cumsum([0] + [len(a) for a in arrays])
        self.shape = (int(self.off[-1]),) + arrays[0].shape[1:]

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, k):
        if isinstance(k, tuple):
            if k[0] != slice(None):
                raise IndexError("only x[days] and x[:, channel] are supported")
            return np.concatenate([np.asarray(a[k]) for a in self.a], 0)
        idx = np.atleast_1d(np.asarray(k))
        year = np.searchsorted(self.off, idx, side="right") - 1
        out = np.stack([self.a[j][i - self.off[j]] for i, j in zip(idx, year)])
        return out if np.ndim(k) else out[0]


class SixHourly:
    """The four times of a day (00/06/12/18 UTC, <year>_6h.npy of scripts/fetch_era5.py --six-hourly).
    at(days, k): the state at time k of each day minus the mean difference of that time of day from the daily mean
    (per grid point and channel, from every fourth day of the training years), so that a state of one time of day
    sits on the same climatology as the daily means."""

    TIMES_UTC = (0, 6, 12, 18)

    def __init__(self, arrays, train_days):
        self.x = Days(arrays)
        self._train_days = train_days[::4]
        self._cycle = None

    @property
    def cycle(self):
        if self._cycle is None:
            acc = None
            for i in range(0, len(self._train_days), 32):
                s = self.x[self._train_days[i:i + 32]].astype(np.float64)
                d = (s - s.mean(1, keepdims=True)).sum(0)
                acc = d if acc is None else acc + d
            self._cycle = (acc / len(self._train_days)).astype(np.float32)  # (4, NCH, H, W)
        return self._cycle

    def at(self, days, k):
        days = np.atleast_1d(np.asarray(days))
        return self.x[days][:, k] - self.cycle[k]


class LeanData(Data):
    def __init__(self, root, years, train_years, six_hourly="auto"):
        """six_hourly: also map the four times of the days (self.six, a SixHourly); "auto": if the files of all
        years are there, else self.six is None."""
        st = np.load(os.path.join(root, "static.npz"))
        self.grid = Grid(st["lat"], st["lon"])
        xs = [np.load(os.path.join(root, f"{y}.npy"), mmap_mode="r") for y in years]
        self.x = Days(xs)
        self.doy = np.concatenate([np.arange(len(a)) for a in xs])
        self.year = np.concatenate([np.full(len(a), y) for a, y in zip(xs, years)])
        self.train = np.isin(self.year, train_years)
        self._fit_clim()
        files = [os.path.join(root, f"{y}_6h.npy") for y in years]
        self.six = None
        if six_hourly is True or (six_hourly == "auto" and all(os.path.exists(f) for f in files)):
            six = [np.load(f, mmap_mode="r") for f in files]
            assert [len(a) for a in six] == [len(a) for a in xs], "the four times and the daily means differ in days"
            self.six = SixHourly(six, np.nonzero(self.train)[0])
