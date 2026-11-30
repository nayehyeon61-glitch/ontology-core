"""Ontology-native learning of the tendency core: the weights of every generator stay frozen, the ontology changes.

    O_{t+1} = Validate(O_t + Propose(theta*, O_t, D_t))

Round 0   v000: the primitive equations of the tendency core as written (coefficients +-1).
Round 1   calibration: coefficients of the existing terms from ERA5, terms without evidence are retracted.
Round 2+  a frozen generator proposes K candidate terms per equation; the gate checks types, dimension and
          parity, then the numerical evidence on the dev year, then the 1/3/5/10-day rollout on the dev year.
          Accepted terms are committed to the next version; the rest is recorded as rejected.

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
from ontocore import contract as C, forecast as F, gate, learn, propose  # noqa: E402
from ontocore.data import Data  # noqa: E402
from ontocore.onto import EQUATION_VARS, Onto, Term, n_coef, signature  # noqa: E402


def evidence(data, Q, o, eq, cache, train_days, dev_days):
    """Gram matrices of [v000 terms + the whole gated pool, target] for one equation, cached on disk."""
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


def dev_score(o, data, Q, ics):
    fc = F.rollout(F.model_of(o), data, Q, ics)
    return F.nrmse(fc, F.truth(data, ics), data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--generator", default="rules")
    ap.add_argument("--rounds", type=int, default=5, help="proposal rounds after the calibration")
    ap.add_argument("--k", type=int, default=12, help="candidates per equation and round (0 = the whole pool)")
    ap.add_argument("--delta", type=float, default=0.002, help="least gain in dev skill to accept a term")
    ap.add_argument("--tol", type=float, default=0.002, help="rollout gate: allowed relative loss")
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
    tr_days, dev_days = data.days(a.train), data.days([a.dev])
    ics = data.ics(a.dev, every=6)
    if a.generator == "ultra":
        from ontocore.ultra_gen import rank_ultra
        rank = rank_ultra
    elif a.generator == "llm":
        from ontocore.llm_gen import rank_llm
        rank = rank_llm
    else:
        rank = propose.GENERATORS[a.generator]
    json.dump({**vars(a), "python": platform.python_version(), "numpy": np.__version__, "cpu": platform.processor(),
               "cores": os.cpu_count(), "grid": [data.grid.H, data.grid.W], "channels": C.NCH,
               "dev_ics": len(ics)}, open(os.path.join(a.out, "config.json"), "w"), indent=1)

    ev = {}
    for eq in EQUATION_VARS:
        ev[eq] = evidence(data, Q, o, eq, cache, tr_days, dev_days)
        print(f"evidence {eq}: {len(ev[eq][0])} terms, pool stats {ev[eq][3]}", flush=True)
    col = {eq: {signature(f): i for i, f in enumerate(ev[eq][0])} for eq in EQUATION_VARS}
    tried = {eq: set() for eq in EQUATION_VARS}
    cand_log = open(os.path.join(a.out, "candidates.jsonl"), "w")
    val_log = open(os.path.join(a.out, "validation.jsonl"), "w")
    rows = []

    def commit(rnd, n_prop, n_acc, n_ret, n_roll, t0):
        prob = gate.check_graph(o)
        assert not prob, prob
        ver = f"v{rnd:03d}"
        o.save(os.path.join(a.out, "ontology", f"{ver}.ttl"), ver)
        sk = {}
        for eq in EQUATION_VARS:
            T = o.terms(eq)
            idx = [col[eq][t.sig] for t in T]
            sk[eq] = float(learn.skill(ev[eq][2], idx, np.array([t.coef for t in T]).T.reshape(n_coef(eq), -1)).mean())
        s = dev_score(o, data, Q, ics)
        row = {"round": rnd, "version": ver, "generator": a.generator, "terms": len(o.terms()),
               "proposed": n_prop, "accepted": n_acc, "retracted": n_ret, "rolled_back": n_roll,
               **{f"dev_nrmse_d{k}": round(float(v), 4) for k, v in zip(C.LEADS, s)},
               "dev_nrmse_mean": round(float(np.mean(s)), 4),
               **{f"skill_{eq}": round(v, 4) for eq, v in sk.items()}, "seconds": round(time.time() - t0, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
        return float(np.mean(s))

    t0 = time.time()
    best = commit(0, 0, 0, 0, 0, t0)

    # round 1: calibration of what is already known
    t0, n_ret = time.time(), 0
    for eq in EQUATION_VARS:
        T = o.terms(eq)
        if not T:
            continue
        feats, Gtr, Gdev, _ = ev[eq]
        idx = [col[eq][t.sig] for t in T]
        keep, out = (idx, []) if a.no_validation else learn.prune(Gtr, Gdev, idx, a.delta / 2)
        c = learn.fit(Gtr, keep)
        for t in T:
            k = col[eq][t.sig]
            if k in keep:
                t.coef = list(c[:, keep.index(k)])
            else:
                t.status, t.evidence = "Retracted", dict(out)[k]
                n_ret += 1
                val_log.write(json.dumps({"round": 1, "eq": eq, "term": t.sig, "stage": "evidence",
                                          "result": "retracted", "gain": dict(out)[k]}) + "\n")
            t.round = t.round
            o.add_term(t)
    best = commit(1, 0, 0, n_ret, 0, t0)

    for rnd in range(2, a.rounds + 2):
        t0, n_prop, n_acc, n_ret, n_roll = time.time(), 0, 0, 0, 0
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
            ok = [f for f, r in hard if r is None]
            base = [col[eq][t.sig] for t in o.terms(eq)]
            cidx = [col[eq][signature(f)] for f in ok]
            if a.no_validation:
                acc_idx, log = cidx, [(k, 0.0, True) for k in cidx]
            else:
                acc_idx, log = learn.select(Gtr, Gdev, base, cidx, a.delta)
            gains = {k: g for k, g, _ in log}
            new = o.copy()
            keep = base + acc_idx
            c = learn.fit(Gtr, keep)
            for t in o.terms(eq):
                t.coef = list(c[:, keep.index(col[eq][t.sig])])
                new.add_term(t)
            for k in acc_idx:
                new.add_term(Term(eq, feats[k], list(c[:, keep.index(k)]), "Accepted", "learned", a.generator, rnd,
                                  gains[k]))
            rolled = False
            if acc_idx and not a.no_validation:
                s = float(np.mean(dev_score(new, data, Q, ics)))
                if np.isfinite(best) and not s <= best * (1 + a.tol):
                    rolled = True
                elif np.isfinite(s):
                    best = min(best, s)
            for k in cidx:
                status = "Accepted" if (k in acc_idx and not rolled) else "Rejected"
                stage = "rollout" if (k in acc_idx and rolled) else "evidence"
                val_log.write(json.dumps({"round": rnd, "eq": eq, "term": signature(feats[k]), "stage": stage,
                                          "result": status.lower(), "gain": gains.get(k)}) + "\n")
                if status == "Rejected":
                    o.add_term(Term(eq, feats[k], [0.0] * n_coef(eq), "Rejected", "", a.generator, rnd, gains.get(k)))
            if rolled:
                n_roll += len(acc_idx)
            elif acc_idx:
                for t in new.terms(eq):
                    o.add_term(t)
                n_acc += len(acc_idx)
        if a.no_validation:
            best = float("nan")
        commit(rnd, n_prop, n_acc, n_ret, n_roll, t0)
        cand_log.flush(), val_log.flush()
    with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    o.save(os.path.join(a.out, "ontology", "final.ttl"))


if __name__ == "__main__":
    main()
