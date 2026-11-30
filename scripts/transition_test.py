"""Does a transition carry the skill of the first day to days 3, 5 and 10? A probe without learning.

The stream function is moved forward by the vorticity equation in short steps (ontocore.transition) and its change
is handed to wind, geopotential and temperature through balance relations. Whether that helps is measured the way
the paper blends forecasts (eq. 9), per lead and channel, in anomaly form with the climatology of the valid day:

    truth - clim = b0 + b1 (x[t] - clim) + b2 (direct forecast of an ontology - clim) + b3 (handed-over change)

    P       b1 only: damped persistence that also follows the annual march of the climatology
    P+D     with the direct forecast of the ontology (lead-wise coefficients, read off the initial state)
    P+T     with the transition
    P+D+T   both
Weights are fitted on the training years, the options of the transition are chosen on 2016, the scores are of 2017.

    python scripts/transition_test.py --out runs/transition_test
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ontocore import contract as C  # noqa: E402
from ontocore import forecast as F  # noqa: E402
from ontocore import transition as T  # noqa: E402
from ontocore.lean import LeanData  # noqa: E402
from ontocore.onto import Onto  # noqa: E402

TRAIN, DEV, TEST = [2012, 2013, 2014, 2015], 2016, 2017
SETS = {"P": [0, 1], "P+D": [0, 1, 2], "P+T": [0, 1, 3], "P+D+T": [0, 1, 2, 3]}
NL = len(C.LEADS)


def components(data, days, vort, onto, Q):
    """(4, B, leads, NCH, H, W): one, x[t] - clim, direct - clim, handed-over change; and truth - clim."""
    x = data.x[days]
    cl = np.stack([data.clim(days + L) for L in C.LEADS], 1)
    y = np.stack([data.x[days + L] for L in C.LEADS], 1) - cl
    A = np.zeros((4, len(days), NL) + x.shape[1:], np.float32)
    A[0] = 1.0
    A[1] = x[:, None] - cl
    if onto is not None:
        A[2] = F.direct(onto, data, Q, days, chunk=len(days)) - cl
    if vort is not None:
        dpsi = vort.advance_days(days) if hasattr(vort, "advance_days") else \
            vort.advance(x[:, C.lev("u")], x[:, C.lev("v")])
        for j, L in enumerate(C.LEADS):
            A[3][:, j] = T.increments(data.grid, dpsi[L], vort.s)
    return np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0), y


def normal_equations(data, days, vort, onto, Q, batch, log):
    """M (leads, NCH, 4, 4), r (leads, NCH, 4), yy (leads, NCH): area-weighted second moments."""
    M, r, yy, n = np.zeros((NL, C.NCH, 4, 4)), np.zeros((NL, C.NCH, 4)), np.zeros((NL, C.NCH)), 0
    w = data.grid.w[None, None, None].astype(np.float64)
    t0 = time.time()
    for i in range(0, len(days), batch):
        A, y = components(data, days[i:i + batch], vort, onto, Q)
        for l in range(NL):  # one lead at a time keeps the double-precision copies small
            Al = A[:, :, l].astype(np.float64)
            Aw = Al * w[0]
            M[l] += np.einsum("abchw,dbchw->cad", Aw, Al, optimize=True)
            r[l] += np.einsum("abchw,bchw->ca", Aw, y[:, l], optimize=True)
            yy[l] += (y[:, l].astype(np.float64) ** 2 * w[0]).sum((0, 2, 3))
        n += y.shape[0] * y.shape[3] * y.shape[4]
        log(f"  {min(i + batch, len(days))}/{len(days)} days, {time.time() - t0:.0f}s")
    return M / n, r / n, yy / n


def weights(M, r, idx):
    b = np.zeros((NL, C.NCH, 4))
    for l in range(NL):
        for c in range(C.NCH):
            b[l, c, idx] = np.linalg.lstsq(M[l, c][np.ix_(idx, idx)], r[l, c, idx], rcond=1e-10)[0]
    return b


def mse(M, r, yy, b):
    """(leads, NCH) mean squared error of weights b on the moments (M, r, yy)."""
    return yy - 2 * (b * r).sum(-1) + np.einsum("lca,lcad,lcd->lc", b, M, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625")
    ap.add_argument("--out", required=True)
    ap.add_argument("--onto", default="runs/llm/pso_free_rules/ontology/final.ttl",
                    help="ontology whose direct forecast is the component D (symbols of v000)")
    ap.add_argument("--mu_km", type=float, nargs="+", default=[0.0, 2000.0, 1000.0],
                    help="deformation lengths tried on the dev year (0: the plain vorticity equation)")
    ap.add_argument("--nu4", type=float, default=2.0e16, help="hyperdiffusion of the transition, m^4/s")
    ap.add_argument("--sub", type=int, default=16, help="substeps per day of the transition")
    ap.add_argument("--every", type=int, default=3, help="every n-th training day")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="use only this many days of each set (quick check)")
    ap.add_argument("--learned", default=None, help="core.pt of scripts/train_transition.py, or an ontology (.ttl) "
                                                    "with the dynamics layer: the transition with learned "
                                                    "numbers instead of the fixed one")
    ap.add_argument("--ens", type=int, default=1, help="with --learned: members of the ensemble whose mean is scored")
    ap.add_argument("--eps", type=float, default=0.2, help="size of the perturbations of the members")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = lambda s: print(s, flush=True)  # noqa: E731
    data = LeanData(a.data, TRAIN + [DEV, TEST], TRAIN)
    g = data.grid
    onto, Q = Onto.load(a.onto), Onto.v000().quantities()
    tr = data.days(TRAIN, hi=10)
    tr = tr[data.train[tr + 10]][::a.every]
    dev, test = data.ics(DEV), data.ics(TEST)
    if a.limit:
        tr, dev, test = tr[:a.limit], dev[:a.limit], test[:a.limit]
    dyn = [C.IDX[f"{v}{p}"] for v in "zuvt" for p in C.LEVELS_HPA]
    # the option of the transition, on the dev year: gain of P+T over P, weights fitted on the dev year itself
    # (two or three numbers per lead and channel against 122 days x 2048 points)
    choice = {}
    if a.learned:
        from ontocore import transition_learn as TL
        if a.learned.endswith(".ttl"):  # the model is built from the ontology alone
            from ontocore import dynamics
            core = dynamics.core_of(Onto.load(a.learned), g)
        else:
            core = TL.load(a.learned, data)
        vort, best = TL.Learned(core, data, a.batch, a.ens, a.eps), -1.0
    for mu in ([] if a.learned else a.mu_km):
        vort = T.Vorticity(g, mu, a.nu4, a.sub)
        log(f"dev {DEV}: mu {mu:.0f} km, Courant number of the substep {vort.courant():.2f}")
        M, r, yy = normal_equations(data, dev, vort, None, Q, a.batch, log)
        e0, e1 = mse(M, r, yy, weights(M, r, SETS["P"])), mse(M, r, yy, weights(M, r, SETS["P+T"]))
        gain = 1 - e1[:, dyn] / e0[:, dyn]
        choice[mu] = {"gain_by_lead": [float(x) for x in gain.mean(1)], "gain": float(gain.mean()),
                      "z500": [float(1 - e1[l, C.IDX["z500"]] / e0[l, C.IDX["z500"]]) for l in range(NL)]}
        log(f"  gain of the transition over damped persistence (z, u, v, t; 1/3/5/10 d): "
            + " ".join(f"{x:+.3f}" for x in gain.mean(1)) + " | z500 " + " ".join(f"{x:+.3f}" for x in choice[mu]["z500"]))
    if not a.learned:
        best = max(choice, key=lambda m: choice[m]["gain"])
        vort = T.Vorticity(g, best, a.nu4, a.sub)
    log(f"chosen mu {best:.0f} km; training years: {len(tr)} days")
    M, r, _ = normal_equations(data, tr, vort, onto, Q, a.batch, log)
    B = {name: weights(M, r, idx) for name, idx in SETS.items()}
    log(f"test {TEST}: {len(test)} initial conditions")
    Mt, rt, yyt = normal_equations(data, test, vort, onto, Q, a.batch, log)
    # persistence, climatology and the direct forecast as they are, for reference
    one = lambda k: np.eye(4)[k][None, None].repeat(NL, 0).repeat(C.NCH, 1)  # noqa: E731
    rows = {"persistence": mse(Mt, rt, yyt, one(1)), "climatology": yyt, "direct (as fitted)": mse(Mt, rt, yyt, one(2))}
    rows.update({name: mse(Mt, rt, yyt, b) for name, b in B.items()})
    scale = lambda v: 0.01 if v == "msl" else 1.0  # noqa: E731
    table = {name: {v: [float(np.sqrt(max(e[l, C.IDX[v]], 0.0)) * scale(v)) for l in range(NL)] for v in C.HEADLINE}
             for name, e in rows.items()}
    nr = {name: [float((np.sqrt(np.maximum(e[l], 0.0)) / data.std).mean()) for l in range(NL)]
          for name, e in rows.items()}
    json.dump({"mu_km": best, "nu4": a.nu4, "substeps_per_day": a.sub, "courant": vort.courant(), "dev_choice": choice,
               "learned": a.learned, "ensemble": {"members": a.ens, "eps": a.eps},
               "train_days": len(tr), "test_ics": len(test), "onto": a.onto, "rmse": table, "nrmse": nr,
               "weights": {k: v.tolist() for k, v in B.items()}},
              open(os.path.join(a.out, "transition_test.json"), "w"), indent=1)
    for v in C.HEADLINE:
        log(f"\n{v} RMSE at 1/3/5/10 days")
        for name in rows:
            log(f"  {name:20s} " + " ".join(f"{x:9.2f}" for x in table[name][v]))
    log("\nnRMSE (64 channels)")
    for name in rows:
        log(f"  {name:20s} " + " ".join(f"{x:.4f}" for x in nr[name]))


if __name__ == "__main__":
    main()
