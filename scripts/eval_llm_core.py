"""Test-year evaluation of LLM tendency-core runs: 2017, 119 initial conditions, leads 1/3/5/10 days.

For every run directory (model.npz from scripts/run_llm_core.py):
  direct    x[t+L] = x[t] + L day * sum_k c_k^(L) term_k(x[t])      (lead-specific coefficients from the LLM)
  rollout   the lead-1 tendency integrated day by day (ontocore.forecast.rollout, RK4)
  blend     direct and persistence combined per lead and channel against the climatology (paper eq. 9),
            weights fitted on the 2016 initial conditions only
Baselines: persistence, climatology, damped persistence (persistence blended with the climatology, fitted on 2016).
Metrics: 64-channel nRMSE, RMSE of z500 / t850 / u850 / t2m / msl, mean ACC.

    python scripts/eval_llm_core.py runs/llm/* --out runs/llm/eval
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ontocore import contract as C, forecast as F  # noqa: E402
from ontocore.compile import tendency  # noqa: E402
from ontocore.data import Data  # noqa: E402
from ontocore.onto import Onto  # noqa: E402

TRAIN = [2012, 2013, 2014, 2015]


def load_model(run):
    m = json.loads(str(np.load(os.path.join(run, "model.npz"))["model"]))
    out = {}
    for j, Ld in enumerate(C.LEADS):
        out[Ld] = {eq: [(tuple(tuple(f) for f in fac), np.array(c)[:, i])
                        for i, fac in enumerate(v["factors"])] for eq, v in m.items() if v["factors"]
                   for c in [v["coef"][str(Ld)]]}
    return out


def direct(model, data, Q, ics, chunk=32):
    out = np.empty((len(ics), len(C.LEADS)) + data.x.shape[1:], np.float32)
    for i in range(0, len(ics), chunk):
        t0 = ics[i:i + chunk]
        x0, xp, cl = data.x[t0], data.x[t0 - 1], data.clim(t0)
        for j, Ld in enumerate(C.LEADS):
            with np.errstate(all="ignore"):
                x = x0 + np.float32(Ld * C.DAY) * tendency(model[Ld], data.grid, Q, x0, xp, cl)
            x[:, F.POSITIVE] = np.maximum(x[:, F.POSITIVE], 0.0)
            out[i:i + chunk, j] = x
    return out


def scores(fc, tr, cl, data):
    r = F.rmse(fc, tr, data.grid)
    return {"nrmse": [round(float(v), 4) for v in F.nrmse(fc, tr, data)],
            "acc": [round(float(v), 4) for v in F.acc(fc, tr, cl, data.grid)],
            **{h: [round(float(v), 3) for v in r[:, C.IDX[h]]] for h in C.HEADLINE}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", default="data/era5_5p625")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-rollout", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = Data(a.data, TRAIN + [2016, 2017], TRAIN)
    Q = Onto.v000().quantities()
    dev, test = data.ics(2016), data.ics(2017)
    print(f"dev ICs {len(dev)}, test ICs {len(test)}", flush=True)
    tr_d, tr_t = F.truth(data, dev), F.truth(data, test)
    cl_d, cl_t = F.climatology(data, dev), F.climatology(data, test)
    pe_d, pe_t = F.persistence(data, dev), F.persistence(data, test)
    res = {"persistence": scores(pe_t, tr_t, cl_t, data), "climatology": scores(cl_t, tr_t, cl_t, data)}
    damp = F.Blend().fit([pe_d], tr_d, cl_d, data.grid)
    res["damped_persistence"] = scores(damp.apply([pe_t], cl_t), tr_t, cl_t, data)
    for run in a.runs:
        if not os.path.exists(os.path.join(run, "model.npz")):
            continue
        name = os.path.basename(run.rstrip("/"))
        model = load_model(run)
        fd, ft = direct(model, data, Q, dev), direct(model, data, Q, test)
        res[f"{name}/direct"] = scores(ft, tr_t, cl_t, data)
        b = F.Blend().fit([fd, pe_d], tr_d, cl_d, data.grid)
        res[f"{name}/blend"] = scores(b.apply([ft, pe_t], cl_t), tr_t, cl_t, data)
        if not a.no_rollout:
            m1 = {eq: [(f, c) for f, c in v] for eq, v in model[1].items()}
            fr = F.rollout(m1, data, Q, test)
            res[f"{name}/rollout"] = scores(fr, tr_t, cl_t, data)
        print(name, json.dumps({k: v["nrmse"] for k, v in res.items() if k.startswith(name)}), flush=True)
    json.dump({"leads": C.LEADS, "test_ics": len(test), "dev_ics": len(dev), "results": res},
              open(os.path.join(a.out, "eval.json"), "w"), indent=1)
    lines = ["| model | " + " | ".join(f"nRMSE d{L}" for L in C.LEADS) + " | " +
             " | ".join(f"ACC d{L}" for L in C.LEADS) + " | z500 d5 | t850 d5 | t2m d5 |",
             "|---" * (2 * len(C.LEADS) + 4) + "|"]
    for k, v in res.items():
        lines.append(f"| {k} | " + " | ".join(f"{x:.3f}" for x in v["nrmse"]) + " | " +
                     " | ".join(f"{x:.3f}" for x in v["acc"]) +
                     f" | {v['z500'][2]:.1f} | {v['t850'][2]:.2f} | {v['t2m'][2]:.2f} |")
    open(os.path.join(a.out, "eval.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
