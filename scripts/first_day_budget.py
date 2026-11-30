"""Where is the error of the first day? The budget of the one-day forecast of a transition on the development year.

The error of the stream function after one day is set against the change that happened (1: no better than keeping
the initial state), per level, per latitude belt and per band of zonal wavenumber; and for geopotential at 500 hPa
the part is measured that the balance relations leave when the change of the stream function is the true one.
The budget is written as numbers (JSON) and as statements in the form of the ontology text, so that a reader of
the ontology (the LLM that orders candidate processes) can be told where the start goes wrong.

    python scripts/first_day_budget.py --core runs/transition_couple/core.pt --out runs/first_day/budget.json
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
from ontocore import processes as PR  # noqa: E402
from ontocore import transition as T  # noqa: E402
from ontocore import transition_learn as TL  # noqa: E402
from ontocore.lean import LeanData  # noqa: E402

BANDS = (("zonal_mean", "the zonal mean (zonal wavenumber 0)", 0, 1),
         ("planetary", "planetary waves (zonal wavenumbers 1 to 3)", 1, 4),
         ("synoptic", "synoptic waves (zonal wavenumbers 4 to 7)", 4, 8),
         ("small", "the smallest scales of the grid (zonal wavenumbers 8 and more)", 8, 10 ** 6))


def text(b):
    """The budget as statements in the form of the ontology text."""
    f = lambda x: f"{x:.2f}"  # noqa: E731
    lev = sorted(zip(b["by_level"]["relative_error"], b["levels_hPa"]))
    L = ["\n# where the forecast of the first day goes wrong (development year). tc:relativeError: the error of the "
         "stream function after one day over the change that happened; tc:shareOfError: part of the whole error",
         f'tc:err_day1 a tc:ForecastError ; rdfs:label "what the forecast of the transition gets wrong after one day" ; '
         f'tc:errorOf tc:trans_vorticity ; tc:leadDays 1 ; tc:relativeError {f(b["relative_error"])} ; tc:largestOn '
         + " , ".join(f"tc:prop_psi_{p}" for _, p in lev[-3:][::-1]) + " ; tc:smallestOn "
         + " , ".join(f"tc:prop_psi_{p}" for _, p in lev[:3]) + " ."]
    L.append(" ".join(f"tc:prop_psi_{p} tc:relativeErrorAfterOneDay {f(r)} ."
                      for p, r in zip(b["levels_hPa"], b["by_level"]["relative_error"])))
    for name, label, _, _ in BANDS:
        s = b["by_scale"][name]
        L.append(f'tc:err_day1_{name} a tc:ForecastError ; rdfs:label "the error of the first day in {label}" ; '
                 f'tc:partOfError tc:err_day1 ; tc:shareOfError {f(s["share"])} ; tc:relativeError {f(s["relative_error"])} .')
    for name, _, _ in PR.REGIONS:
        s = b["by_belt"][name]
        L.append(f'tc:err_day1_{name} a tc:ForecastError ; rdfs:label "the error of the first day in the latitude belt '
                 f'{name.replace("_", " ")}" ; tc:partOfError tc:err_day1 ; tc:shareOfError {f(s["share"])} ; '
                 f'tc:relativeError {f(s["relative_error"])} .')
    h = b["z500"]
    L.append(f'tc:err_day1_handover a tc:ForecastError ; rdfs:label "the part of the error of geopotential at 500 hPa '
             f'after one day that the balance relations leave when the change of the stream function is the true one" ; '
             f'tc:partOfError tc:err_day1 ; tc:shareOfError {f(h["share_of_handover"])} .')
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625")
    ap.add_argument("--core", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--year", type=int, default=2016)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    data = LeanData(a.data, [2012, 2013, 2014, 2015, 2016], [2012, 2013, 2014, 2015])
    core = TL.load(a.core, data)
    lr = TL.Learned(core, data, a.batch)
    days = data.ics(a.year)
    g = data.grid
    w = np.broadcast_to(np.asarray(g.w, np.float64), (g.H, g.W))
    w = w / w.mean()
    k500 = C.LEVELS_HPA.index(500)
    zc = C.lev("z").start + k500
    belts = [(n, (g.lat_deg >= lo) & (g.lat_deg < hi + (hi == 90.0))) for n, lo, hi in PR.REGIONS]
    nk = g.W // 2 + 1
    fac = np.where((np.arange(nk) == 0) | ((np.arange(nk) == g.W // 2) & (g.W % 2 == 0)), 1.0, 2.0)
    wl = w.mean(1)[None, None, :, None]
    S = {k: 0.0 for k in ("ee", "tt")}  # per level
    Sb = {k: np.zeros((C.NLEV, len(belts))) for k in ("ee", "tt")}
    Sk = {k: np.zeros((C.NLEV, nk)) for k in ("ee", "tt")}
    M = np.zeros((2, 3, 3))  # Z500: moments of (anomaly, handed-over change, truth), forecast and true change
    for i in range(0, len(days), a.batch):
        d = days[i:i + a.batch]
        dpsi = lr.advance_days(d, [1])[1].astype(np.float64)
        with torch.no_grad():
            p0 = core.inverse(lr.fields.zeta(d)).numpy().astype(np.float64)
            p1 = core.inverse(lr.fields.zeta(d + 1)).numpy().astype(np.float64)
        err, tot = p0 + dpsi - p1, p1 - p0
        for k, x in (("ee", err), ("tt", tot)):
            S[k] = S[k] + (x ** 2 * w).sum((0, 2, 3))
            for j, (_, m) in enumerate(belts):
                Sb[k][:, j] += (x[:, :, m] ** 2 * w[m]).sum((0, 2, 3))
            Sk[k] += ((np.abs(np.fft.rfft(x, axis=-1)) ** 2 * fac * wl).sum((0, 2))) / g.W
        cl = data.clim(d + 1)[:, zc].astype(np.float64)
        y, a1 = data.x[d + 1][:, zc] - cl, data.x[d][:, zc] - cl
        for j, dp in enumerate((dpsi, tot)):
            inc = T.increments(g, dp.astype(np.float32), lr.s)[:, zc].astype(np.float64)
            A = [a1, inc, y]
            M[j] += np.array([[(p * q * w).sum() for q in A] for p in A])
    n = len(days) * g.H * g.W
    rel_l = S["ee"] / S["tt"]
    norm = S["tt"][:, None]  # every level counts the same: its error over its own change
    out = {"core": a.core, "year": a.year, "days": int(len(days)), "levels_hPa": list(C.LEVELS_HPA),
           "relative_error": float(np.sqrt(rel_l.mean())),
           "by_level": {"relative_error": [float(np.sqrt(x)) for x in rel_l]}, "by_belt": {}, "by_scale": {}}
    eb, tb = (Sb["ee"] / norm).mean(0), (Sb["tt"] / norm).mean(0)
    for j, (name, _) in enumerate(belts):
        out["by_belt"][name] = {"share": float(eb[j] / eb.sum()), "relative_error": float(np.sqrt(eb[j] / tb[j]))}
    ek, tk = (Sk["ee"] / norm).mean(0), (Sk["tt"] / norm).mean(0)
    for name, _, k0, k1 in BANDS:
        out["by_scale"][name] = {"share": float(ek[k0:k1].sum() / ek.sum()),
                                 "relative_error": float(np.sqrt(ek[k0:k1].sum() / tk[k0:k1].sum()))}
    rm = []
    for j in range(2):  # weights fitted on the same days: the two numbers are compared with each other only
        m = M[j] / n
        b = np.linalg.solve(m[:2, :2], m[:2, 2])
        rm.append(float(np.sqrt(max(m[2, 2] - b @ m[:2, 2], 0.0))))
    out["z500"] = {"rmse": rm[0], "rmse_with_the_true_change_of_psi": rm[1], "climatology": float(np.sqrt(M[0][2, 2] / n)),
                   "share_of_handover": float(rm[1] ** 2 / rm[0] ** 2)}
    out["text"] = text(out)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(out["text"])
    print(f"Z500 after one day: {rm[0]:.1f} m2/s2, with the true change of psi {rm[1]:.1f} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
