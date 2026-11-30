"""The gate's records as training data for the proposer (the LLM's ranking of candidate terms).

For several versions of the ontology that earlier runs committed (the "states"), every term that is not in the
version is added alone to its equation with free coefficients, and the gain in skill is recorded on the training
years (the label the LLM is tuned on) and on the dev year (the answer key the tuned ranking is judged by). No LLM
is used here.

    python scripts/proposer_data.py --out runs/finetune/data.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import run_llm_core as R  # noqa: E402
from ontocore import propose, pso  # noqa: E402
from ontocore.llm_fit import Independent, skill  # noqa: E402
from ontocore.onto import EQUATION_VARS, Onto, signature  # noqa: E402

RUNS = ["pso_free_rules", "pso_random_zs", "pso_onto-llama_zs", "pso_onto-llama_ll"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--root", default="runs/llm")
    ap.add_argument("--cache", default="runs/cache_leads")
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    o0 = pso.extend(Onto.v000())
    feats = {eq: R.features(o0, eq) for eq in EQUATION_VARS}
    ev = R.load_evidence(feats, a.cache)
    pos = {eq: {signature(f): k for k, f in enumerate(feats[eq])} for eq in EQUATION_VARS}
    frags = {eq: [pso.term_text(o0, eq, f) for f in feats[eq]] for eq in EQUATION_VARS}
    pred = Independent(ev, a.lam)

    def mean_skill(G, eq, idx, coefs):
        return float(np.mean([skill(G[eq][j], idx, coefs[j]).mean() if idx else 0.0 for j in range(len(coefs))]))

    states, seen = [], set()
    for run in a.runs:
        for v in range(1, 6):
            path = os.path.join(a.root, run, "ontology", f"v{v:03d}.ttl")
            if not os.path.exists(path):
                continue
            o = Onto.load(path)
            S = {eq: sorted(pos[eq][signature(t.factors)] for t in o.terms(eq)) for eq in EQUATION_VARS}
            key = json.dumps(S, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            st = {"name": f"{run}:v{v:03d}", "path": path, "prefix": pso.llm_text(o), "S": S,
                  "gain_train": {}, "gain_dev": {}, "rules": {}}
            for eq in EQUATION_VARS:
                c0 = pred.fit_eq(eq, S[eq])
                b_tr, b_dev = mean_skill(ev.tr, eq, S[eq], c0), mean_skill(ev.dev, eq, S[eq], c0)
                gt, gd = [None] * len(feats[eq]), [None] * len(feats[eq])
                cands = [k for k in range(len(feats[eq])) if k not in S[eq]]
                for k in cands:
                    idx = S[eq] + [k]
                    c = pred.fit_eq(eq, idx)
                    gt[k] = mean_skill(ev.tr, eq, idx, c) - b_tr
                    gd[k] = mean_skill(ev.dev, eq, idx, c) - b_dev
                st["gain_train"][eq], st["gain_dev"][eq] = gt, gd
                order = propose.rank_rules(o, eq, [feats[eq][k] for k in cands], seed=0)
                st["rules"][eq] = [pos[eq][signature(f)] for f in order]
            states.append(st)
            n = sum(len(v) for v in S.values())
            good = sum(1 for eq in EQUATION_VARS for g in st["gain_dev"][eq] if g is not None and g >= 9e-3)
            print(f"{st['name']}: {n} terms, {good} candidates with a dev gain of at least 0.009 in their equation",
                  flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"equations": list(EQUATION_VARS), "fragments": frags, "states": states,
               "note": "gain: mean over leads and levels of the skill of the equation with the term minus without; "
                       "the gate's threshold 0.001 on the score of nine equations is 0.009 here"},
              open(a.out, "w"))
    print(f"{len(states)} states, {sum(len(v) for v in frags.values())} fragments -> {a.out}")


if __name__ == "__main__":
    main()
