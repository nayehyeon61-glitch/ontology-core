"""RMSE of the climatology forecast of 2017 as a function of the years the climatology is fitted on
(3 annual harmonics per grid point, as ontocore.data does), for the headline channels."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from ontocore import contract as C  # noqa: E402

root = "data/era5_5p625"
st = np.load(os.path.join(root, "static.npz"))
w = np.cos(np.deg2rad(st["lat"]))
w = (w / w.mean())[:, None]
names = ["z500", "t850", "u850", "t2m", "msl"]
idx = [C.IDX[n] for n in names]


def basis(tt, n_harm=3):
    cols = [np.ones_like(tt)]
    for k in range(1, n_harm + 1):
        cols += [np.cos(2 * np.pi * k * tt), np.sin(2 * np.pi * k * tt)]
    return np.stack(cols, 1)


def load(y):
    return np.load(os.path.join(root, f"{y}.npy"), mmap_mode="r")[:, idx].astype(np.float64)


test = load(2017)
full = basis(np.arange(len(test)) / 365.25)
have = [y for y in range(2000, 2016) if os.path.exists(os.path.join(root, f"{y}.npy"))]
X = {y: load(y) for y in have}
out = {}
sets = {}
for n in (1, 2, 4, 8, 12, 16):
    ys = [y for y in range(2016 - n, 2016)]
    if all(y in X for y in ys):
        sets[f"last {n} (" + f"{ys[0]}-{ys[-1]})"] = ys
for name, ys in sets.items():
    t = np.concatenate([np.arange(len(X[y])) for y in ys]) / 365.25
    x = np.concatenate([X[y] for y in ys], 0)
    coef = np.linalg.lstsq(basis(t), x.reshape(len(t), -1), rcond=None)[0]
    clim = (full @ coef).reshape(test.shape)
    e = np.sqrt((((test - clim) ** 2) * w).mean((0, 2, 3)))
    out[name] = {n_: float(v) for n_, v in zip(names, e)}
    print(f"{name:22s} " + "  ".join(f"{n_} {v:9.3f}" for n_, v in zip(names, e)), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
