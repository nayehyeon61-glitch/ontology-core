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

    def __init__(self, root, years, chans, data=None):
        """data: the days are indices of data (its year and day of year pick the file and the row), so that the
        four times may be held for only some of its years; without it, of the given years one after another."""
        self.a = [np.load(os.path.join(root, f"{y}_6h.npy"), mmap_mode="r") for y in years]
        self.off = np.cumsum([0] + [len(a) for a in self.a])
        self.chans, self.data, self.index = chans, data, {int(y): k for k, y in enumerate(years)}

    def __call__(self, idx):
        if self.data is not None:
            pairs = [(self.index[int(self.data.year[i])], int(self.data.doy[i])) for i in idx]
        else:
            j = np.searchsorted(self.off, idx, side="right") - 1
            pairs = [(k, i - self.off[k]) for i, k in zip(idx, j)]
        return np.stack([np.asarray(self.a[k][i][:, self.chans]) for k, i in pairs])


def daily_cycle(snap, days, chunk=32):
    """(1, 4, channels, H, W): the mean difference of each time of day from the daily mean over the days, summed
    a chunk of days at a time (the four times of 32 years at 1.5 deg do not fit in memory)."""
    acc = None
    for i in range(0, len(days), chunk):
        x = snap(days[i:i + chunk]).astype(np.float64)
        d = (x - x.mean(1, keepdims=True)).sum(0)
        acc = d if acc is None else acc + d
    return (acc / len(days))[None].astype(np.float32)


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


def stencil(a, nlat, nlon, stride=1):
    """(B, H, W) -> (B, H, W, (2 nlat + 1)(2 nlon + 1)): the neighbours of every point, `stride` grid points apart
    (rows beyond a pole: the last row again; around a latitude circle the grid is periodic)."""
    n = nlat * stride
    ap = np.concatenate([a[:, :1]] * n + [a] + [a[:, -1:]] * n, 1)
    return np.stack([np.roll(ap, -di * stride, -1)[:, n + dj * stride: n + dj * stride + a.shape[1]]
                     for dj in range(-nlat, nlat + 1) for di in range(-nlon, nlon + 1)], -1)


def default_stride(grid):
    """Grid points between the neighbours of the stencil: the stencil spans about the same distance as on the
    5.625 deg grid it was chosen on (1 there, 4 at 1.5 deg)."""
    return max(1, int(round(5.625 / abs(float(grid.lat_deg[1] - grid.lat_deg[0])))))


class Normal:
    """The normal equations of the per-latitude ridge regression of predict(), summed over batches of days, so
    that the training years need not sit in memory (32 years at 1.5 deg). The same weights as predict(): the
    columns are scaled by their standard deviation over the rows of a latitude, the ridge is ridge * rows."""

    def __init__(self, H, K, device):
        import torch
        self.t, self.dev = torch, device
        f64 = dict(dtype=torch.float64, device=device)
        self.XX, self.Xy = torch.zeros(H, K, K, **f64), torch.zeros(H, K, **f64)
        self.s1, self.s2, self.n = torch.zeros(H, K, **f64), torch.zeros(H, K, **f64), 0

    def add(self, X, y):
        """X (B, H, W, K), y (B, H, W)."""
        t = self.t
        X = t.as_tensor(X, dtype=t.float32, device=self.dev)
        y = t.as_tensor(y, dtype=t.float32, device=self.dev)
        self.XX += t.einsum("bhwk,bhwl->hkl", X, X).double()  # a batch in float32, the sum over batches in float64
        self.Xy += t.einsum("bhwk,bhw->hk", X, y).double()
        self.s1 += X.sum((0, 2)).double()
        self.s2 += (X.double() ** 2).sum((0, 2))
        self.n += X.shape[0] * X.shape[2]

    def solve(self, ridge, pooled=False):
        """(H, K) weights on the scaled columns and (H, K) the scales. pooled: one set of weights for every
        latitude (the rows without a stencil)."""
        t = self.t
        XX, Xy, s1, s2, n = self.XX, self.Xy, self.s1, self.s2, self.n
        if pooled:
            XX, Xy, s1, s2, n = XX.sum(0, True), Xy.sum(0, True), s1.sum(0, True), s2.sum(0, True), n * XX.shape[0]
        m = s1 / n
        sd = (s2 / n - m ** 2).clamp_min(0).sqrt() + 1e-9
        A = XX / (sd[:, :, None] * sd[:, None, :]) + ridge * n * t.eye(sd.shape[1], dtype=t.float64, device=self.dev)
        rhs = (Xy / sd)[..., None]
        # Cholesky, not linalg.solve: on a CPU, torch 2.15 with oneMKL stops in a batched solve of several 315 x 315
        # matrices ("Parameter 6 was incorrect on entry to DLASWP"); A is symmetric and, with a ridge, positive
        L, info = t.linalg.cholesky_ex(A)
        if int(info.max()) == 0:
            b = t.cholesky_solve(rhs, L)[..., 0]
        else:  # no ridge and columns that repeat: the least-squares solution
            b = t.as_tensor(np.linalg.pinv(A.cpu().numpy(), hermitian=True) @ rhs.cpu().numpy(), device=self.dev)[..., 0]
        H = self.XX.shape[0]
        return (b.expand(H, -1), sd.expand(H, -1)) if pooled else (b, sd)


def stream(lr, data, days, leads, chans, batch, log, six, lr18, rows, ridges, stride, device):
    """The scores of predict() without holding the days: the normal equations of the training days are summed
    batch by batch, then the dev and test days are forecast again batch by batch and their errors summed.
    Returns {channel: {lead: {row: {"ridge", "dev", "test"}}}} (the ridge chosen on dev) and the weights."""
    import torch
    H, W = data.grid.H, data.grid.W
    wgt = torch.as_tensor(np.broadcast_to(np.asarray(data.grid.w, np.float64), (H, W)), device=device)
    wgt = wgt / wgt.mean()
    K = {name: len(names) * (2 * nlat + 1) * (2 * nlon + 1) for name, names, nlat, nlon in rows}
    NE = {(c, L, name): Normal(H, K[name], device) for c in range(len(chans)) for L in range(len(leads)) for name in K}

    def features(F, li, ci, names, nlat, nlon):
        return np.concatenate([stencil(F[n][:, li, ci], nlat, nlon, stride) for n in names], -1)

    d = days["train"]
    for i in range(0, len(d), batch):
        F = collect(lr, data, d[i:i + batch], leads, chans, batch, lambda s: None, "train", six, lr18)
        for ci in range(len(chans)):
            for li in range(len(leads)):
                for name, names, nlat, nlon in rows:
                    NE[(ci, li, name)].add(features(F, li, ci, names, nlat, nlon), F["truth"][:, li, ci])
        if (i // batch) % 10 == 0:
            log(f"train: {min(i + batch, len(d))}/{len(d)} days")
    has = {name: bool(nlat) for name, _, nlat, _ in rows}  # a stencil: weights per latitude and a ridge
    sol = {k: [ne.solve(r, pooled=not has[k[2]]) for r in (ridges if has[k[2]] else [0.0])] for k, ne in NE.items()}
    err = {(s, k): torch.zeros(len(v), dtype=torch.float64, device=device) for s in ("dev", "test") for k, v in sol.items()}
    cnt = {"dev": 0, "test": 0}
    for s in ("dev", "test"):
        d = days[s]
        for i in range(0, len(d), batch):
            F = collect(lr, data, d[i:i + batch], leads, chans, batch, lambda s: None, s, six, lr18)
            cnt[s] += F["truth"].shape[0] * H * W
            for ci in range(len(chans)):
                for li in range(len(leads)):
                    y = torch.as_tensor(F["truth"][:, li, ci], dtype=torch.float64, device=device)
                    for name, names, nlat, nlon in rows:
                        X = torch.as_tensor(features(F, li, ci, names, nlat, nlon), dtype=torch.float64, device=device)
                        for j, (b, sd) in enumerate(sol[(ci, li, name)]):
                            p = torch.einsum("bhwk,hk->bhw", X / sd[None, :, None, :], b)
                            err[(s, (ci, li, name))][j] += (((p - y) ** 2) * wgt).sum()
        log(f"{s}: {len(d)} days")
    out = {}
    for (ci, li, name), v in sol.items():
        rs = ridges if has[name] else [0.0]
        dv = (err[("dev", (ci, li, name))] / cnt["dev"]).sqrt().cpu().numpy()
        te = (err[("test", (ci, li, name))] / cnt["test"]).sqrt().cpu().numpy()
        j = int(np.argmin(dv))
        out.setdefault(ci, {}).setdefault(li, {})[name] = {"ridge": rs[j], "dev": float(dv[j]), "test": float(te[j])}
    return out, sol


def predict(fit, sets, names, nlat, nlon, ridge, per_latitude, stride=1):
    """Weights on the set `fit`; the forecasts of every set of `sets`. Arrays (B, H, W) per name."""
    Xf = np.concatenate([stencil(fit[n].astype(np.float64), nlat, nlon, stride) for n in names], -1)
    Xs = [np.concatenate([stencil(s[n].astype(np.float64), nlat, nlon, stride) for n in names], -1) for s in sets]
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
    ap.add_argument("--stream", action="store_true",
                    help="sum the normal equations batch by batch instead of holding the training days (1.5 deg, "
                         "32 years); the same weights")
    ap.add_argument("--rows", nargs="+", default=None, help="only these rows (names as in the output), e.g. "
                    "'point' 'stencil 5x9 + four times + from 18 UTC'")
    ap.add_argument("--stride", type=int, default=0, help="grid points between neighbours of the stencil "
                    "(default: as far apart as on the 5.625 deg grid)")
    ap.add_argument("--train-every", type=int, default=1, help="every n-th initial day of the training years")
    ap.add_argument("--fit-years", type=int, nargs="+", default=None,
                    help="the training years whose days fit the weights (default all; with the four times only "
                         "these years need data/<year>_6h.npy)")
    ap.add_argument("--device", default=os.environ.get("OC_DEVICE", "cpu"), help="cpu or cuda")
    ap.add_argument("--save-weights", default=None, help="with --stream: .npz of the weights of every channel, lead "
                    "and row at the ridge chosen on dev (the local correction as a part of a versioned model)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    TL.set_device(a.device)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)  # noqa: E731
    data = LeanData(a.data, TRAIN + [DEV, TEST], TRAIN)
    lr = TL.Learned(TL.load(a.core, data), data, a.batch)
    chans = [C.IDX[c] for c in a.channels]
    w = np.broadcast_to(np.asarray(data.grid.w, np.float64), (data.grid.H, data.grid.W))
    w = w / w.mean()
    fit = a.fit_years or TRAIN
    days = {"train": np.concatenate([data.ics(y) for y in fit])[::a.train_every], "dev": data.ics(DEV),
            "test": data.ics(TEST)}
    if a.fit_years and a.six_hourly:  # the day before an initial day must have its four times too
        tr = days["train"]
        days["train"] = tr[np.isin(data.year[np.maximum(tr - 1, 0)], fit)]
    stride = a.stride or default_stride(data.grid)
    six = None
    if a.six_hourly:
        snap = Snapshots(a.data, list(fit) + [DEV, TEST], chans, data)
        six = (snap, daily_cycle(snap, days["train"][days["train"] >= 2]))
    rows = (SIX_ROWS if a.only_six else ROWS + SIX_ROWS) if a.six_hourly else ROWS
    lr18 = None
    if a.from_18utc:
        every = Snapshots(a.data, list(fit) + [DEV, TEST], list(range(C.NCH)), data)
        cycle18 = daily_cycle(every, days["train"][days["train"] >= 2][::4])[0, 3]
        lr18 = TL.Learned(lr.core, At18(data, every, cycle18), a.batch)
        rows = rows + ROWS_18
    if a.rows:
        rows = tuple(r for r in rows if r[0] in a.rows)
        assert len(rows) == len(a.rows), f"unknown rows: {set(a.rows) - {r[0] for r in rows}}"
    unit = lambda c: 0.01 if c == "msl" else 1.0  # noqa: E731  (hPa, as in the tables of the test)
    if a.stream:
        res, sol = stream(lr, data, {k: d[d >= 2] for k, d in days.items()}, a.leads, chans, a.batch, log, six, lr18,
                        rows, a.ridge, stride, TL.DEVICE)
        out = {"core": a.core, "leads": a.leads, "channels": a.channels, "stride": stride, "stream": True,
               "days": {k: int((d >= 2).sum()) for k, d in days.items()}, "rows": {}}
        for ci, c in enumerate(a.channels):
            for li, L in enumerate(a.leads):
                for name, *_ in rows:
                    r = dict(res[ci][li][name])
                    r["dev"], r["test"] = r["dev"] * unit(c), r["test"] * unit(c)
                    out["rows"].setdefault(c, {}).setdefault(str(L), {})[name] = r
                    log(f"{c} {L}d {name:22s} dev {r['dev']:.4g} test {r['test']:.4g} (ridge {r['ridge']})")
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        if a.save_weights:
            arrays, rs = {}, {}
            for ci, c in enumerate(a.channels):
                for li, L in enumerate(a.leads):
                    for name, names, nlat, nlon in rows:
                        ridges = a.ridge if nlat else [0.0]
                        j = ridges.index(res[ci][li][name]["ridge"])
                        b, sd = sol[(ci, li, name)][j]
                        key = f"{c}|{L}|{name}"
                        arrays[key + "|weights"] = b.cpu().numpy()
                        arrays[key + "|scale"] = sd.cpu().numpy()
            meta = {"channels": a.channels, "leads": a.leads, "stride": stride, "core": a.core,
                    "rows": {name: {"components": list(names), "stencil": [2 * nlat + 1, 2 * nlon + 1]}
                             for name, names, nlat, nlon in rows},
                    "forecast": "sum over components and stencil points of weights * value / scale, per latitude; "
                                "values are anomalies from the climatology of the valid day (see collect)"}
            np.savez(a.save_weights, meta=json.dumps(meta), **arrays)
            log(f"weights saved: {a.save_weights}")
        return
    F = {k: collect(lr, data, d[d >= 2], a.leads, chans, a.batch, log, k, six, lr18) for k, d in days.items()}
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
                    pd, pt = predict(tr, [dv, te], names, nlat, nlon, ridge, per_latitude=bool(nlat), stride=stride)
                    r = {"ridge": ridge, "dev": rmse(pd, dv["truth"]) * unit(c), "test": rmse(pt, te["truth"]) * unit(c)}
                    best = r if best is None or r["dev"] < best["dev"] else best
                out["rows"].setdefault(c, {}).setdefault(str(L), {})[name] = best
                log(f"{c} {L}d {name:22s} dev {best['dev']:.4g} test {best['test']:.4g} (ridge {best['ridge']})")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
