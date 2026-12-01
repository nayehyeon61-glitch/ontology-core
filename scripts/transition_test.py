"""Does a transition carry the skill of the first day to days 3, 5 and 10? A probe without learning.

The stream function is moved forward by the vorticity equation in short steps (ontocore.transition) and its change
is handed to wind, geopotential and temperature through balance relations. Whether that helps is measured the way
the paper blends forecasts (eq. 9), per lead and channel, in anomaly form with the climatology of the valid day:

    truth - clim = b0 + b1 (x[t] - clim) + b2 (direct forecast of an ontology - clim) + b3 (handed-over change)

    P       b1 only: damped persistence that also follows the annual march of the climatology
    P+D     with the direct forecast of the ontology (lead-wise coefficients, read off the initial state)
    P+T     with the transition
    P+D+T   both
With --second (a core.pt of scripts/train_primitive.py next to --learned) the primitive-equation transition is a
second handed-over change S, and the sets P+D+S and P+D+T+S are scored too: the blend then takes per lead and channel
what each transition knows.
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

# the training years can be widened for a test: OC_TRAIN_YEARS="2000 2001 ... 2015"
TRAIN, DEV, TEST = [int(y) for y in os.environ.get("OC_TRAIN_YEARS", "2012 2013 2014 2015").split()], 2016, 2017
NL = len(C.LEADS)


def layout(bands, second=False):
    """Where the components sit: {"P": [...], "D": [k], "T": [...]}, and the sets that are scored.
    Without bands there are four components (one, P, D, T). With bands (edges of zonal wavenumber) the initial
    anomaly and the handed-over change get one weight per band: what is predictable at ten days is the large scale.
    second: a second handed-over change S after T (bands like T)."""
    nb = len(bands) if bands else 1
    where = {"P": list(range(1, 1 + nb)), "D": [1 + nb], "T": list(range(2 + nb, 2 + 2 * nb))}
    sets = {"P": [0] + where["P"], "P+D": [0] + where["P"] + where["D"], "P+T": [0] + where["P"] + where["T"],
            "P+D+T": [0] + where["P"] + where["D"] + where["T"]}
    if second:
        where["S"] = list(range(2 + 2 * nb, 2 + 3 * nb))
        sets.update({"P+D+S": [0] + where["P"] + where["D"] + where["S"],
                     "P+D+T+S": [0] + where["P"] + where["D"] + where["T"] + where["S"]})
        return where, sets, 2 + 3 * nb
    return where, sets, 2 + 2 * nb


def split_bands(a, edges):
    """(bands, ...) parts of a field by zonal wavenumber: [edges[i], edges[i+1]), the last one from edges[-1] on."""
    f = np.fft.rfft(a, axis=-1)
    k = np.arange(f.shape[-1])
    out = []
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else f.shape[-1]
        out.append(np.fft.irfft(np.where((k >= lo) & (k < hi), f, 0), n=a.shape[-1], axis=-1).astype(np.float32))
    return np.stack(out)


def components(data, days, vort, onto, Q, bands=None, second=None):
    """(K, B, leads, NCH, H, W): one, x[t] - clim, direct - clim, handed-over change(s); and truth - clim.
    With bands, x[t] - clim and the handed-over changes are split by zonal wavenumber (see layout)."""
    x = data.x[days]
    cl = np.stack([data.clim(days + L) for L in C.LEADS], 1)
    y = np.stack([data.x[days + L] for L in C.LEADS], 1) - cl
    A = np.zeros((5 if second is not None else 4, len(days), NL) + x.shape[1:], np.float32)
    A[0] = 1.0
    A[1] = x[:, None] - cl
    if onto is not None:
        A[2] = F.direct(onto, data, Q, days, chunk=len(days)) - cl
    if vort is not None and hasattr(vort, "changes"):  # the primitive equations forecast the channels themselves
        ch = vort.changes(days)
        for j, L in enumerate(C.LEADS):
            A[3][:, j] = ch[L]
    elif vort is not None:
        dpsi = vort.advance_days(days) if hasattr(vort, "advance_days") else \
            vort.advance(x[:, C.lev("u")], x[:, C.lev("v")])
        for j, L in enumerate(C.LEADS):
            A[3][:, j] = T.increments(data.grid, dpsi[L], vort.s)
    if second is not None:
        ch = second.changes(days)
        for j, L in enumerate(C.LEADS):
            A[4][:, j] = ch[L]
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
    if bands:
        A = np.concatenate([A[:1], split_bands(A[1], bands), A[2:3], split_bands(A[3], bands)]
                           + ([split_bands(A[4], bands)] if second is not None else []))
    return A, y


def normal_equations(data, days, vort, onto, Q, batch, log, bands=None, second=None):
    """M (leads, NCH, K, K), r (leads, NCH, K), yy (leads, NCH): area-weighted second moments."""
    K = layout(bands, second is not None)[2]
    M, r, yy, n = np.zeros((NL, C.NCH, K, K)), np.zeros((NL, C.NCH, K)), np.zeros((NL, C.NCH)), 0
    w = data.grid.w[None, None, None].astype(np.float64)
    t0 = time.time()
    for i in range(0, len(days), batch):
        A, y = components(data, days[i:i + batch], vort, onto, Q, bands, second)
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
    b = np.zeros((NL, C.NCH, M.shape[-1]))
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
    ap.add_argument("--primitive", default=None, help="core.pt of scripts/train_primitive.py: the transition of the "
                                                      "primitive equations (ontocore.primitive) as the component T")
    ap.add_argument("--second", default=None, help="with --learned: core.pt of scripts/train_primitive.py, the "
                                                    "primitive-equation transition as a second handed-over change S")
    ap.add_argument("--ens", type=int, default=1, help="with --learned: members of the ensemble whose mean is scored")
    ap.add_argument("--eps", type=float, default=0.2, help="size of the perturbations of the members")
    ap.add_argument("--bands", type=int, nargs="+", default=None,
                    help="lower edges of bands of zonal wavenumber (e.g. 0 1 4 8): the initial anomaly and the "
                         "transition get one weight per band instead of one for all scales")
    ap.add_argument("--device", default=os.environ.get("OC_DEVICE", "cpu"), help="cpu or cuda (the learned transition)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from ontocore import transition_learn as _TL
    _TL.set_device(a.device)
    log = lambda s: print(s, flush=True)  # noqa: E731
    data = LeanData(a.data, TRAIN + [DEV, TEST], TRAIN)
    g = data.grid
    onto, Q = Onto.load(a.onto), Onto.v000().quantities()
    where, SETS, K = layout(a.bands, bool(a.second))
    tr = data.days(TRAIN, hi=10)
    tr = tr[data.train[tr + 10]][::a.every]
    dev, test = data.ics(DEV), data.ics(TEST)
    if a.limit:
        tr, dev, test = tr[:a.limit], dev[:a.limit], test[:a.limit]
    dyn = [C.IDX[f"{v}{p}"] for v in "zuvt" for p in C.LEVELS_HPA]
    # the option of the transition, on the dev year: gain of P+T over P, weights fitted on the dev year itself
    # (two or three numbers per lead and channel against 122 days x 2048 points)
    choice = {}
    if a.primitive:
        from ontocore import primitive as PE
        vort, best = PE.Forecaster(PE.load(a.primitive, data), data, a.batch), -1.0
    elif a.learned:
        from ontocore import transition_learn as TL
        if a.learned.endswith(".ttl"):  # the model is built from the ontology alone
            from ontocore import dynamics
            orog = np.load(os.path.join(a.data, "static.npz"))["orog"] / 9.80665  # height of the surface, m
            core = dynamics.core_of(Onto.load(a.learned), g, orog=orog)
        else:
            core = TL.load(a.learned, data)
        vort, best = TL.Learned(core, data, a.batch, a.ens, a.eps), -1.0
    second = None
    if a.second:
        from ontocore import primitive as PE
        second = PE.Forecaster(PE.load(a.second, data), data, a.batch)
    for mu in ([] if a.learned or a.primitive else a.mu_km):
        vort = T.Vorticity(g, mu, a.nu4, a.sub)
        log(f"dev {DEV}: mu {mu:.0f} km, Courant number of the substep {vort.courant():.2f}")
        M, r, yy = normal_equations(data, dev, vort, None, Q, a.batch, log, a.bands)
        e0, e1 = mse(M, r, yy, weights(M, r, SETS["P"])), mse(M, r, yy, weights(M, r, SETS["P+T"]))
        gain = 1 - e1[:, dyn] / e0[:, dyn]
        choice[mu] = {"gain_by_lead": [float(x) for x in gain.mean(1)], "gain": float(gain.mean()),
                      "z500": [float(1 - e1[l, C.IDX["z500"]] / e0[l, C.IDX["z500"]]) for l in range(NL)]}
        log(f"  gain of the transition over damped persistence (z, u, v, t; 1/3/5/10 d): "
            + " ".join(f"{x:+.3f}" for x in gain.mean(1)) + " | z500 " + " ".join(f"{x:+.3f}" for x in choice[mu]["z500"]))
    if not (a.learned or a.primitive):
        best = max(choice, key=lambda m: choice[m]["gain"])
        vort = T.Vorticity(g, best, a.nu4, a.sub)
    log(f"chosen mu {best:.0f} km; training years: {len(tr)} days")
    M, r, _ = normal_equations(data, tr, vort, onto, Q, a.batch, log, a.bands, second)
    B = {name: weights(M, r, idx) for name, idx in SETS.items()}
    log(f"test {TEST}: {len(test)} initial conditions")
    Mt, rt, yyt = normal_equations(data, test, vort, onto, Q, a.batch, log, a.bands, second)
    # persistence, climatology and the direct forecast as they are, for reference
    one = lambda ks: np.eye(K)[ks].sum(0)[None, None].repeat(NL, 0).repeat(C.NCH, 1)  # noqa: E731
    rows = {"persistence": mse(Mt, rt, yyt, one(where["P"])), "climatology": yyt,
            "direct (as fitted)": mse(Mt, rt, yyt, one(where["D"]))}
    if a.bands:  # the same sets with one weight for all scales: the moments of the summed bands
        w4, s4, k4 = layout(None, bool(a.second))
        col = np.zeros((k4, K))
        col[0, 0], col[w4["P"][0], where["P"]], col[w4["D"][0], where["D"]], col[w4["T"][0], where["T"]] = 1, 1, 1, 1
        if a.second:
            col[w4["S"][0], where["S"]] = 1
        fold = lambda M_, r_: (np.einsum("ak,lckj,bj->lcab", col, M_, col), np.einsum("ak,lck->lca", col, r_))  # noqa: E731
        (M4, r4), (Mt4, rt4) = fold(M, r), fold(Mt, rt)
        B4 = {name: weights(M4, r4, idx) for name, idx in s4.items()}
        rows.update({name: mse(Mt4, rt4, yyt, b) for name, b in B4.items()})
        rows.update({name + " by scale": mse(Mt, rt, yyt, b) for name, b in B.items()})
        B, by_scale = B4, {k: v.tolist() for k, v in B.items()}
    else:
        rows.update({name: mse(Mt, rt, yyt, b) for name, b in B.items()})
        by_scale = None
    scale = lambda v: 0.01 if v == "msl" else 1.0  # noqa: E731
    table = {name: {v: [float(np.sqrt(max(e[l, C.IDX[v]], 0.0)) * scale(v)) for l in range(NL)] for v in C.HEADLINE}
             for name, e in rows.items()}
    nr = {name: [float((np.sqrt(np.maximum(e[l], 0.0)) / data.std).mean()) for l in range(NL)]
          for name, e in rows.items()}
    json.dump({"mu_km": best, "nu4": a.nu4, "substeps_per_day": a.sub, "courant": vort.courant(), "dev_choice": choice,
               "learned": a.learned, "primitive": a.primitive, "second": a.second, "ensemble": {"members": a.ens, "eps": a.eps}, "bands": a.bands,
               "train_days": len(tr), "test_ics": len(test), "onto": a.onto, "rmse": table, "nrmse": nr,
               "weights": {k: v.tolist() for k, v in B.items()}, "weights_by_scale": by_scale},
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
