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


class LeanData(Data):
    def __init__(self, root, years, train_years):
        st = np.load(os.path.join(root, "static.npz"))
        self.grid = Grid(st["lat"], st["lon"])
        xs = [np.load(os.path.join(root, f"{y}.npy"), mmap_mode="r") for y in years]
        self.x = Days(xs)
        self.doy = np.concatenate([np.arange(len(a)) for a in xs])
        self.year = np.concatenate([np.full(len(a), y) for a, y in zip(xs, years)])
        self.train = np.isin(self.year, train_years)
        self._fit_clim()
