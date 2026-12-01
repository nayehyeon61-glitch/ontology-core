"""A local correction of the first days: what the neighbours of a grid point add to the forecast of the transition.

The blend of scripts/transition_test.py gives a variable one weight per component for the whole globe. Here the
forecast at a point is a weighted sum, over a stencil of neighbouring points, of

    the initial anomaly                           x[t] - clim
    the change handed over by the transition      (balance relations applied to the change of the stream function)
    the forecast that started a day earlier       x[t-1] + its handed-over change - clim, valid on the same day

with one set of weights per latitude (ridge regression on the training years; the ridge is chosen on 2016, the
scores are of 2017). It is a correction of the output of a day: it does not change the state the transition carries
on, so a later lead gains only what its own stencil finds. The rows without a stencil (one weight per component and
latitude-independent) are the reference.

    python scripts/first_day_local.py --core runs/grow1/final/core.pt --out runs/first_day/local_grown.json
    python scripts/first_day_local.py --core runs/grow2/final/core.pt --out runs/six_hourly/local.json --six-hourly
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ontocore import contract as C  # noqa: E402
from ontocore import transition as T  # noqa: E402
from ontocore import transition_learn as TL  # noqa: E402
from ontocore.lean import LeanData  # noqa: E402

# the training years can be widened for a test: OC_TRAIN_YEARS="2000 2001 ... 2015"
TRAIN, DEV, TEST = [int(y) for y in os.environ.get("OC_TRAIN_YEARS", "2012 2013 2014 2015").split()], 2016, 2017
ROWS = (("point", ("anomaly", "transition"), 0, 0), ("point + earlier start", ("anomaly", "transition", "earlier"), 0, 0),
        ("stencil 3x5", ("anomaly", "transition", "earlier"), 1, 2),
        ("stencil 5x9", ("anomaly", "transition", "earlier"), 2, 4))
TIMES = ("s00", "s06", "s12", "s18")
# with --six-hourly: the four states of the initial day (00/06/12/18 UTC) as further components
SIX_ROWS = (("stencil 3x5 + four times", ("anomaly", "transition", "earlier") + TIMES, 1, 2),
            ("stencil 5x9 + four times", ("anomaly", "transition", "earlier") + TIMES, 2, 4))
# with --from-18utc: also the transition started from the state at 18 UTC of the initial day, run L and L - 1 days
# (the daily mean of day d + L is centred 15 hours after 18 UTC of day d + L - 1; the regression weighs the two)
FROM18 = ("t18", "t18m")
ROWS_18 = (("stencil 3x5 + four times + from 18 UTC", ("anomaly", "transition", "earlier") + TIMES + FROM18, 1, 2),
           ("stencil 5x9 + four times + from 18 UTC", ("anomaly", "transition", "earlier") + TIMES + FROM18, 2, 4))


class Snapshots:
    """The four times of every day of the given years (data/<year>_6h.npy of scripts/fetch_era5.py --six-hourly):
    x[days] -> (B, 4, channels, H, W)."""

    def __init__(self, root, years, chans):
        self.a = [np.load(os.path.join(root, f"{y}_6h.npy"), mmap_mode="r") for y in years]
        self.off = np.cumsum([0] + [len(a) for a in self.a])
        self.chans = chans

    def __call__(self, idx):
        j = np.searchsorted(self.off, idx, side="right") - 1
        return np.stack([np.asarray(self.a[k][i - self.off[k]][:, self.chans]) for i, k in zip(idx, j)])


class At18:
    """The data as the transition reads it, with the state at 18 UTC of a day (minus the mean difference of 18 UTC
    from the daily mean, per grid point and channel) in the place of the daily mean."""

    def __init__(self, data, snap, cycle18):
        self.data, self.snap, self.cycle18 = data, snap, cycle18
        self.grid, self._clim, self.doy, self.year = data.grid, data._clim, data.doy, data.year
        self.std, self.train = data.std, data.train
        self.x = self

    def __getitem__(self, days):
        d = np.atleast_1d(np.asarray(days))
        out = self.snap(d)[:, 3] - self.cycle18
        return out if np.ndim(days) else out[0]

    def clim(self, idx):
        return self.data.clim(idx)


def collect(lr, data, days, leads, chans, batch, log, tag, six=None, lr18=None):
    """{name: (B, leads, channels, H, W)} of the three components and of the truth, all minus the climatology.
    six = (Snapshots, daily cycle (1, 4, channels, H, W)): also the four states of the initial day, each minus the
    daily cycle of its time of day and minus the climatology of the valid day."""
    out = {k: [] for k in ("truth", "anomaly", "transition", "earlier") + (TIMES if six else ()) + (FROM18 if lr18 else ())}
    for i in range(0, len(days), batch):
        d = days[i:i + batch]
        now = lr.advance_days(d, leads)
        before = lr.advance_days(d - 1, [L + 1 for L in leads])
        rec = {k: [] for k in out}
        snap = six[0](d) - six[1] if six else None
        if lr18:
            x18 = lr18.data.x[d]
            run18 = lr18.advance_days(d, sorted({L for L in leads} | {L - 1 for L in leads if L > 1}))
        for L in leads:
            cl = data.clim(d + L)[:, chans]
            rec["truth"].append(data.x[d + L][:, chans] - cl)
            rec["anomaly"].append(data.x[d][:, chans] - cl)
            rec["transition"].append(T.increments(data.grid, now[L], lr.s)[:, chans])
            rec["earlier"].append(data.x[d - 1][:, chans] + T.increments(data.grid, before[L + 1], lr.s)[:, chans] - cl)
            for ti, name in enumerate(TIMES if six else ()):
                rec[name].append(snap[:, ti] - cl)
            if lr18:
                rec["t18"].append(x18[:, chans] + T.increments(data.grid, run18[L], lr.s)[:, chans] - cl)
                rec["t18m"].append(x18[:, chans] - cl + (T.increments(data.grid, run18[L - 1], lr.s)[:, chans] if L > 1 else 0.0))
        for k in out:
            out[k].append(np.stack(rec[k], 1))
        if i % (batch * 10) == 0:
            log(f"{tag}: {i}/{len(days)} days")
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}


def stencil(a, nlat, nlon):
    """(B, H, W) -> (B, H, W, (2 nlat + 1)(2 nlon + 1)): the neighbours of every point (rows beyond a pole: the
    last row again; around a latitude circle the grid is periodic)."""
    ap = np.concatenate([a[:, :1]] * nlat + [a] + [a[:, -1:]] * nlat, 1)
    return np.stack([np.roll(ap, -di, -1)[:, nlat + dj: nlat + dj + a.shape[1]]
                     for dj in range(-nlat, nlat + 1) for di in range(-nlon, nlon + 1)], -1)


def predict(fit, sets, names, nlat, nlon, ridge, per_latitude):
    """Weights on the set `fit`; the forecasts of every set of `sets`. Arrays (B, H, W) per name."""
    Xf = np.concatenate([stencil(fit[n].astype(np.float64), nlat, nlon) for n in names], -1)
    Xs = [np.concatenate([stencil(s[n].astype(np.float64), nlat, nlon) for n in names], -1) for s in sets]
    y = fit["truth"].astype(np.float64)
    K, H = Xf.shape[-1], y.shape[1]
    out = [np.zeros(s["truth"].shape) for s in sets]
    for rows in ([[j] for j in range(H)] if per_latitude else [list(range(H))]):
        A = Xf[:, rows].reshape(-1, K)
        sd = A.std(0) + 1e-9
        A = A / sd
        b = np.linalg.solve(A.T @ A + ridge * len(A) * np.eye(K), A.T @ y[:, rows].reshape(-1))
        for o, X in zip(out, Xs):
            o[:, rows] = (X[:, rows] / sd) @ b
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625")
    ap.add_argument("--core", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--channels", nargs="+", default=["z500", "t850", "u850", "t2m", "msl"])
    ap.add_argument("--ridge", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--six-hourly", action="store_true",
                    help="add the four states of the initial day as components (rows '... + four times')")
    ap.add_argument("--only-six", action="store_true", help="with --six-hourly: only the rows with the four times")
    ap.add_argument("--from-18utc", action="store_true",
                    help="with --six-hourly: also the transition started from 18 UTC of the initial day")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)  # noqa: E731
    data = LeanData(a.data, TRAIN + [DEV, TEST], TRAIN)
    lr = TL.Learned(TL.load(a.core, data), data, a.batch)
    chans = [C.IDX[c] for c in a.channels]
    w = np.broadcast_to(np.asarray(data.grid.w, np.float64), (data.grid.H, data.grid.W))
    w = w / w.mean()
    days = {"train": np.concatenate([data.ics(y) for y in TRAIN]), "dev": data.ics(DEV), "test": data.ics(TEST)}
    six = None
    if a.six_hourly:
        snap = Snapshots(a.data, TRAIN + [DEV, TEST], chans)
        tr6 = snap(days["train"][days["train"] >= 2]).astype(np.float64)
        six = (snap, (tr6 - tr6.mean(1, keepdims=True)).mean(0, keepdims=True).astype(np.float32))
        del tr6
    rows = (SIX_ROWS if a.only_six else ROWS + SIX_ROWS) if a.six_hourly else ROWS
    lr18 = None
    if a.from_18utc:
        every = Snapshots(a.data, TRAIN + [DEV, TEST], list(range(C.NCH)))
        tr6 = every(days["train"][days["train"] >= 2][::4]).astype(np.float64)
        cycle18 = (tr6[:, 3] - tr6.mean(1)).mean(0).astype(np.float32)
        del tr6
        lr18 = TL.Learned(lr.core, At18(data, every, cycle18), a.batch)
        rows = rows + ROWS_18
    F = {k: collect(lr, data, d[d >= 2], a.leads, chans, a.batch, log, k, six, lr18) for k, d in days.items()}
    unit = lambda c: 0.01 if c == "msl" else 1.0  # noqa: E731  (hPa, as in the tables of the test)
    rmse = lambda p, y: float(np.sqrt(((p - y) ** 2 * w).mean()))  # noqa: E731
    out = {"core": a.core, "leads": a.leads, "channels": a.channels, "days": {k: int((d >= 2).sum()) for k, d in days.items()},
           "rows": {}}
    for ci, c in enumerate(a.channels):
        for li, L in enumerate(a.leads):
            pick = lambda s: {k: v[:, li, ci] for k, v in F[s].items()}  # noqa: E731
            tr, dv, te = pick("train"), pick("dev"), pick("test")
            for name, names, nlat, nlon in rows:
                best = None
                for ridge in (a.ridge if nlat else [0.0]):
                    pd, pt = predict(tr, [dv, te], names, nlat, nlon, ridge, per_latitude=bool(nlat))
                    r = {"ridge": ridge, "dev": rmse(pd, dv["truth"]) * unit(c), "test": rmse(pt, te["truth"]) * unit(c)}
                    best = r if best is None or r["dev"] < best["dev"] else best
                out["rows"].setdefault(c, {}).setdefault(str(L), {})[name] = best
                log(f"{c} {L}d {name:22s} dev {best['dev']:.4g} test {best['test']:.4g} (ridge {best['ridge']})")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
