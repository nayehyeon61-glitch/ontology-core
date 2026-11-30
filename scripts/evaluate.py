"""Score ontology versions on the test year (2017): 119 initial conditions, leads 1/3/5/10 days.

Reference forecasts: persistence, climatology (training-year annual cycle), the damping control (persistence
relaxed toward climatology with one weight per lead and channel, fitted on the training years: the shrinkage a
lead-wise fit can buy without physics), and the ontology versions given on the command line (direct forecasts).
Optionally the lead-1 coefficients integrated in time (--rollout), a diagnostic.

    python scripts/evaluate.py --out runs/eval runs/rules/ontology/v000.ttl runs/rules/ontology/final.ttl
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ontocore import contract as C, forecast as F, learn, pso, theory  # noqa: E402
from ontocore.compile import eq_channels  # noqa: E402
from ontocore.data import Data  # noqa: E402
from ontocore.onto import EQUATION_VARS, Onto, canon  # noqa: E402


def damping_models(data, Q, train_days):
    """{lead: {eq: [(rate * anom(eq), coef)]}}: the relaxation toward climatology alone, fitted per lead."""
    out = {L: {} for L in C.LEADS}
    for eq in EQUATION_VARS:
        f = canon([("id", "rate", 1), ("anom", eq, 1)])
        G = learn.gram(data, Q, eq, [f], train_days)
        for L, y in zip(C.LEADS, learn.targets(G)):
            out[L][eq] = [(f, list(learn.fit(G, [0], y)[:, 0]))]
    return out


def v000_direct(o):
    """The primitive equations as written, used as a k-day tendency (no fitting)."""
    m = F.model_of(o)
    return {L: m for L in C.LEADS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ontologies", nargs="*")
    ap.add_argument("--data", default="data/era5_5p625")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, nargs="+", default=[2012, 2013, 2014, 2015])
    ap.add_argument("--test", type=int, default=2017)
    ap.add_argument("--rollout", action="store_true")
    ap.add_argument("--scheme", default="rk4", choices=["rk4", "heun", "euler"], help="solver of --rollout")
    ap.add_argument("--sub", type=int, default=None, help="substeps per day of --rollout (euler with 1 iterates the fitted one-day map)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = Data(a.data, a.train + [2016, a.test], a.train)
    ics = data.ics(a.test, every=3)
    tr = F.truth(data, ics)
    cl = F.climatology(data, ics)
    hi = max(C.LEADS)
    tr_days = data.days(a.train, hi=hi)
    tr_days = tr_days[np.isin(data.year[tr_days + hi], a.train)]
    Q = Onto.v000().quantities()
    # one forecast set at a time (each is len(ics) x leads x 64 channels): made, scored, dropped
    jobs = [("persistence", lambda: F.persistence(data, ics)), ("climatology", lambda: cl),
            ("damping_control", lambda: F.direct(damping_models(data, Q, tr_days), data, Q, ics))]

    def onto_job(o, lc):
        # an ontology with the textbook layer has symbols of its own: they are evaluated through its records
        Qo, mk = (o.quantities(), pso.context_factory(o)) if theory.is_theory(o) else (Q, None)
        return lambda: F.direct(o if lc else v000_direct(o), data, Qo, ics, make_ctx=mk)

    for p in a.ontologies:
        o = Onto.load(p)
        name = os.path.relpath(p).replace("runs/", "").replace("/ontology/", ":").replace(".ttl", "")
        lc = all(t.lead_coef for t in o.terms())
        jobs.append((name, onto_job(o, lc)))
        if a.rollout and lc:
            tag = f"+rollout[{a.scheme},{a.sub or F.N_SUB}/day]"
            jobs.append((name + tag, lambda o=o: F.rollout(F.model_of(o), data, Q, ics, n_sub=a.sub,
                                                         scheme=a.scheme)))
    rows, var_rows = [], []
    for name, make in jobs:
        fc = make()
        nr, ac, act = F.nrmse(fc, tr, data), F.acc(fc, tr, cl, data.grid), F.activity(fc, tr, cl, data.grid)
        r = F.rmse(fc, tr, data.grid)
        del fc
        row = {"model": name, **{f"nrmse_d{L}": float(v) for L, v in zip(C.LEADS, nr)},
               **{f"acc_d{L}": float(v) for L, v in zip(C.LEADS, ac)},
               **{f"activity_d{L}": float(v) for L, v in zip(C.LEADS, act)}}
        rows.append(row)
        for v in C.HEADLINE:
            scale = 0.01 if v == "msl" else 1.0
            var_rows.append({"model": name, "variable": v,
                             **{f"d{L}": float(r[j, C.IDX[v]] * scale) for j, L in enumerate(C.LEADS)}})
        print(f"{name:40s} nRMSE " + " ".join(f"{v:.4f}" for v in nr) + "  ACC " + " ".join(f"{v:.3f}" for v in ac),
              flush=True)
    for fn, rr in (("scores.csv", rows), ("variables.csv", var_rows)):
        with open(os.path.join(a.out, fn), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
    json.dump({"test_year": a.test, "ics": len(ics), "first_ic_doy": int(data.doy[ics[0]]), "train": a.train,
               "channels": C.NCH, "grid": [data.grid.H, data.grid.W]}, open(os.path.join(a.out, "eval.json"), "w"))


if __name__ == "__main__":
    main()
