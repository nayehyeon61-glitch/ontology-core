"""How much of the first day is in the four times of the initial day? A probe without the transition.

The forecasts so far start from the daily mean of day d (mean of 00/06/12/18 UTC). The mean hides where the air was
going within the day. Here the daily mean of day d + L is regressed on
    a        the daily mean of day d (damped persistence)
    a + s18  and the state at 18 UTC of day d
    a + s4   and the four states of day d
at the point itself and on a stencil of neighbours with weights per latitude (as scripts/first_day_local.py).
Everything is minus the climatology of the valid day; the states of a time of day also minus the mean difference
of that time of day from the daily mean (the daily cycle, per grid point, from the training years).
Weights from the training years, ridge chosen on 2016, scores of 2017.

    python scripts/fetch_era5.py --years 2012 2013 2014 2015 2016 2017 --six-hourly
    python scripts/six_hourly_probe.py --out runs/six_hourly/probe.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from first_day_local import DEV, TEST, TIMES, TRAIN, Snapshots, predict  # noqa: E402
from ontocore import contract as C  # noqa: E402
from ontocore.lean import LeanData  # noqa: E402

ROWS = [("daily mean, point", ["anomaly"], 0, 0),
        ("+ 18 UTC, point", ["anomaly", "s18"], 0, 0),
        ("+ four times, point", ["anomaly", "s00", "s06", "s12", "s18"], 0, 0),
        ("daily mean, stencil 3x5", ["anomaly"], 1, 2),
        ("+ 18 UTC, stencil 3x5", ["anomaly", "s18"], 1, 2),
        ("+ four times, stencil 3x5", ["anomaly", "s00", "s06", "s12", "s18"], 1, 2),
        ("+ four times, stencil 5x9", ["anomaly", "s00", "s06", "s12", "s18"], 2, 4)]
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625")
    ap.add_argument("--out", required=True)
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--channels", nargs="+", default=["z500", "t850", "u850", "t2m", "msl"])
    ap.add_argument("--ridge", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2])
    a = ap.parse_args()
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)  # noqa: E731
    years = TRAIN + [DEV, TEST]
    data = LeanData(a.data, years, TRAIN)
    chans = [C.IDX[c] for c in a.channels]
    snap = Snapshots(a.data, years, chans)
    w = np.broadcast_to(np.asarray(data.grid.w, np.float64), (data.grid.H, data.grid.W))
    w = w / w.mean()
    days = {"train": np.concatenate([data.ics(y) for y in TRAIN]), "dev": data.ics(DEV), "test": data.ics(TEST)}
    S = {k: snap(d).astype(np.float64) for k, d in days.items()}
    # the daily cycle: mean difference of a time of day from the daily mean, per grid point, training years
    cycle = (S["train"] - S["train"].mean(1, keepdims=True)).mean(0, keepdims=True)
    log("the four times of the initial days are read; largest daily cycle per channel: "
        + " ".join(f"{c} {np.abs(cycle[0, :, i]).max():.3g}" for i, c in enumerate(a.channels)))
    check = max(float(np.abs(S[k].mean(1) - data.x[d][:, chans]).max() / np.abs(data.x[d][:, chans]).max())
                for k, d in days.items())
    assert check < 1e-5, f"the mean of the four times is not the daily mean ({check})"
    unit = lambda c: 0.01 if c == "msl" else 1.0  # noqa: E731
    rmse = lambda p, y: float(np.sqrt(((p - y) ** 2 * w).mean()))  # noqa: E731
    out = {"leads": a.leads, "channels": a.channels, "days": {k: int(len(d)) for k, d in days.items()}, "rows": {}}
    for ci, c in enumerate(a.channels):
        for L in a.leads:
            F = {}
            for k, d in days.items():
                cl = data.clim(d + L)[:, chans[ci]].astype(np.float64)
                F[k] = {"truth": data.x[d + L][:, chans[ci]] - cl, "anomaly": data.x[d][:, chans[ci]] - cl}
                for ti, name in enumerate(TIMES):
                    F[k][name] = S[k][:, ti, ci] - cycle[0, ti, ci] - cl
            for name, names, nlat, nlon in ROWS:
                best = None
                for ridge in (a.ridge if nlat else [0.0]):
                    pd, pt = predict(F["train"], [F["dev"], F["test"]], names, nlat, nlon, ridge, per_latitude=bool(nlat))
                    r = {"ridge": ridge, "dev": rmse(pd, F["dev"]["truth"]) * unit(c),
                         "test": rmse(pt, F["test"]["truth"]) * unit(c)}
                    best = r if best is None or r["dev"] < best["dev"] else best
                out["rows"].setdefault(c, {}).setdefault(str(L), {})[name] = best
                log(f"{c} {L}d {name:28s} dev {best['dev']:.4g} test {best['test']:.4g} (ridge {best['ridge']})")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
