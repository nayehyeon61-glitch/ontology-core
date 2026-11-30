"""Ontology-native learning of the tendency core: the generators stay frozen, the ontology changes.

    O_{t+1} = Validate(O_t + Propose(theta*, O_t, D_t))

Round 0   v000: the primitive equations of the tendency core as written (coefficients +-1).
Round 1   calibration: coefficients of the existing terms from ERA5, terms without evidence are retracted.
Round 2+  a frozen generator ranks the candidate terms of every equation and proposes its top K. The gate checks
          types, dimension and parity, then the numerical evidence: a term is accepted only if it raises the mean
          dev-year (2016) skill over the 1/3/5/10-day targets by at least delta. Accepted terms are committed to the
          next version with lead-1 and per-lead coefficients fitted on the training years; the rest is recorded as
          rejected. The test year is never loaded here.

    python scripts/run_onl.py --generator rules --out runs/rules
"""
import argparse
import csv
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ontocore import contract as C, gate, learn, propose  # noqa: E402
from ontocore.compile import eq_channels  # noqa: E402
from ontocore.data import Data  # noqa: E402
from ontocore.onto import EQUATION_VARS, Onto, Term, n_coef, signature  # noqa: E402


def evidence(data, Q, o, eq, cache, train_days, dev_days):
    """Gram matrices of [v000 terms + the whole gated pool, lead targets] for one equation, cached on disk."""
    f = os.path.join(cache, f"gram_{eq}.npz")
    pool, stats = propose.pool(o, eq)
    feats = [t.factors for t in o.terms(eq)] + pool
    sigs = [signature(x) for x in feats]
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        if list(z["sigs"]) == sigs:
            return feats, z["Gtr"], z["Gdev"], json.loads(str(z["stats"]))
    t = time.time()
    Gtr, Gdev = learn.gram(data, Q, eq, feats, train_days), learn.gram(data, Q, eq, feats, dev_days)
    stats["seconds"] = round(time.time() - t, 1)
    np.savez(f, sigs=np.array(sigs), Gtr=Gtr, Gdev=Gdev, stats=json.dumps(stats))
    return feats, Gtr, Gdev, stats


def refit(o, eq, ev, col, extra=()):
    """Fit lead-1 and per-lead coefficients of the equation's accepted terms (+ extra indices) on the training Gram.
    Returns {index: Term-ready (coef, lead_coef)}."""
    feats, Gtr, _, _ = ev
    keep = [col[t.sig] for t in o.terms(eq)] + list(extra)
    ys = learn.targets(Gtr)
    cs = {L: learn.fit(Gtr, keep, y) for L, y in zip(C.LEADS, ys)}
    return {k: (list(cs[1][:, i]), {str(L): list(cs[L][:, i]) for L in C.LEADS}) for i, k in enumerate(keep)}


def dev_metrics(o, ev, col, std):
    """Dev-year nRMSE per lead of the direct forecasts, from the Gram matrices (all 64 channels), and skill per eq."""
    mse = np.zeros((len(C.LEADS), C.NCH))
    sk = {}
    for eq in EQUATION_VARS:
        _, _, Gdev, _ = ev[eq]
        ys = learn.targets(Gdev)
        T = o.terms(eq)
        idx = [col[eq][t.sig] for t in T]
        ch = eq_channels(eq)
        s = []
        for j, (L, y) in enumerate(zip(C.LEADS, ys)):
            coef = np.array([t.lead_coef[str(L)] if t.lead_coef else t.coef for t in T]).T.reshape(len(ch), -1)
            m = learn.mse(Gdev, idx, coef, y)
            mse[j, ch] = m * (L * C.DAY) ** 2
            s.append(float((1 - m / np.array([Gdev[l][y, y] for l in range(len(ch))])).mean()))
        sk[eq] = s
    return (np.sqrt(mse) / std[None]).mean(1), sk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--generator", default="rules")
    ap.add_argument("--rounds", type=int, default=5, help="proposal rounds after the calibration")
    ap.add_argument("--k", type=int, default=12, help="candidates per equation and round (0 = the whole pool)")
    ap.add_argument("--delta", type=float, default=0.002, help="least gain in mean dev skill to accept a term")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", type=int, nargs="+", default=[2012, 2013, 2014, 2015])
    ap.add_argument("--dev", type=int, default=2016)
    ap.add_argument("--no-validation", action="store_true", help="ablation: commit every proposal")
    a = ap.parse_args()
    cache = a.cache or os.path.join(os.path.dirname(a.out.rstrip("/")), "cache")
    for d in (a.out, cache, os.path.join(a.out, "ontology")):
        os.makedirs(d, exist_ok=True)
    data = Data(a.data, a.train + [a.dev], a.train)  # the test year is not loaded: it cannot leak
    o = Onto.v000()
    Q = o.quantities()
    hi = max(C.LEADS)
    tr_days = data.days(a.train, hi=hi)
    tr_days = tr_days[np.isin(data.year[tr_days + hi], a.train)]
    dev_days = data.days([a.dev], hi=hi)
    if a.generator == "ultra":
        from ontocore.ultra_gen import rank_ultra as rank
    elif a.generator == "llm":
        from ontocore.llm_gen import rank_llm as rank
    elif a.generator in propose.GENERATORS:
        rank = propose.GENERATORS[a.generator]
    else:
        raise SystemExit(f"unknown generator {a.generator}")
    json.dump({**vars(a), "python": platform.python_version(), "numpy": np.__version__, "cpu": platform.processor(),
               "cores": os.cpu_count(), "grid": [data.grid.H, data.grid.W], "channels": C.NCH,
               "train_days": len(tr_days), "dev_days": len(dev_days)},
              open(os.path.join(a.out, "config.json"), "w"), indent=1)

    ev = {}
    for eq in EQUATION_VARS:
        ev[eq] = evidence(data, Q, o, eq, cache, tr_days, dev_days)
        print(f"evidence {eq}: {len(ev[eq][0])} terms, pool {ev[eq][3]}", flush=True)
    col = {eq: {signature(f): i for i, f in enumerate(ev[eq][0])} for eq in EQUATION_VARS}
    ys = {eq: learn.targets(ev[eq][1]) for eq in EQUATION_VARS}
    tried = {eq: set() for eq in EQUATION_VARS}
    cand_log = open(os.path.join(a.out, "candidates.jsonl"), "w")
    val_log = open(os.path.join(a.out, "validation.jsonl"), "w")
    rows = []

    def commit(rnd, n_prop, n_acc, n_ret, t0):
        prob = gate.check_graph(o)
        assert not prob, prob
        ver = f"v{rnd:03d}"
        o.save(os.path.join(a.out, "ontology", f"{ver}.ttl"), ver)
        nr, sk = dev_metrics(o, ev, col, data.std)
        row = {"round": rnd, "version": ver, "generator": a.generator, "terms": len(o.terms()),
               "proposed": n_prop, "accepted": n_acc, "retracted": n_ret,
               **{f"dev_nrmse_d{L}": round(float(v), 4) for L, v in zip(C.LEADS, nr)},
               **{f"skill1_{eq}": round(v[0], 4) for eq, v in sk.items()},
               "skill_mean": round(float(np.mean([np.mean(v) for v in sk.values()])), 4),
               "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)

    commit(0, 0, 0, 0, time.time())

    # round 1: calibration of what is already known
    t0, n_ret = time.time(), 0
    for eq in EQUATION_VARS:
        T = o.terms(eq)
        if not T:
            continue
        _, Gtr, Gdev, _ = ev[eq]
        idx = [col[eq][t.sig] for t in T]
        keep, out = (idx, []) if a.no_validation else learn.prune(Gtr, Gdev, idx, a.delta / 2, ys[eq])
        for t in T:
            if col[eq][t.sig] not in keep:
                t.status, t.evidence = "Retracted", dict(out)[col[eq][t.sig]]
                n_ret += 1
                val_log.write(json.dumps({"round": 1, "eq": eq, "term": t.sig, "stage": "evidence",
                                          "result": "retracted", "loss": t.evidence}) + "\n")
                o.add_term(t)
        fits = refit(o, eq, ev[eq], col[eq])
        for t in o.terms(eq):
            t.coef, t.lead_coef = fits[col[eq][t.sig]]
            o.add_term(t)
    commit(1, 0, 0, n_ret, t0)

    for rnd in range(2, a.rounds + 2):
        t0, n_prop, n_acc = time.time(), 0, 0
        for eq in EQUATION_VARS:
            feats, Gtr, Gdev, _ = ev[eq]
            pool = [f for f in feats if not o.has(eq, f) and signature(f) not in tried[eq]]
            if not pool:
                continue
            ranked = rank(o, eq, pool, seed=a.seed)
            props = ranked if a.k == 0 else ranked[:a.k]
            n_prop += len(props)
            for r, f in enumerate(props):
                tried[eq].add(signature(f))
                cand_log.write(json.dumps({"round": rnd, "eq": eq, "term": signature(f), "rank": r,
                                           "generator": a.generator}) + "\n")
            hard = [(f, gate.check_hard(o, eq, f)) for f in props]
            for f, r in hard:
                if r:
                    val_log.write(json.dumps({"round": rnd, "eq": eq, "term": signature(f), "stage": r[0],
                                              "result": "rejected", "reason": r[1]}) + "\n")
            cidx = [col[eq][signature(f)] for f, r in hard if r is None]
            base = [col[eq][t.sig] for t in o.terms(eq)]
            if a.no_validation:
                acc_idx, log = cidx, [(k, 0.0, True) for k in cidx]
            else:
                acc_idx, log = learn.select(Gtr, Gdev, base, cidx, a.delta, ys[eq])
            gains = {k: g for k, g, _ in log}
            fits = refit(o, eq, ev[eq], col[eq], acc_idx)
            for t in o.terms(eq):
                t.coef, t.lead_coef = fits[col[eq][t.sig]]
                o.add_term(t)
            for k in cidx:
                ok = k in acc_idx
                val_log.write(json.dumps({"round": rnd, "eq": eq, "term": signature(feats[k]), "stage": "evidence",
                                          "result": "accepted" if ok else "rejected", "gain": gains.get(k)}) + "\n")
                if ok:
                    c, lc = fits[k]
                    o.add_term(Term(eq, feats[k], c, "Accepted", "learned", a.generator, rnd, gains[k], lc))
                else:
                    o.add_term(Term(eq, feats[k], [0.0] * n_coef(eq), "Rejected", "", a.generator, rnd,
                                    gains.get(k)))
            n_acc += len(acc_idx)
        commit(rnd, n_prop, n_acc, 0, t0)
        cand_log.flush(), val_log.flush()
    with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    o.save(os.path.join(a.out, "ontology", "final.ttl"))


if __name__ == "__main__":
    main()
