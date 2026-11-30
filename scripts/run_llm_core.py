"""LLM tendency core with ontology-native learning: the LLM gives the tendency and edits the ontology.

Every round:
  1. the current ontology O_t is written as Turtle and read by the frozen LLM (prefix, KV cache);
     every term of the search space (accepted or candidate) is read as a fragment after it -> term vector h_k
     and the log-likelihood of the fragment given O_t;
  2. the readout turns term vectors into coefficients for the 1/3/5/10-day leads (ontocore.llm_fit.Shared,
     fitted in closed form on 2012-2015); the tendency is sum_k c_k term_k(x);
  3. the LLM proposes K new terms per equation (by its log-likelihood, or by the gain its readout predicts);
     the gate checks type / dimension / parity, then the dev-year (2016) skill of the LLM's tendency;
     accepted terms and the coefficients the LLM gives every term are committed as O_{t+1}.
Round 0 calibrates v000 (the primitive equations as written) and retracts terms that do not help.

    python scripts/run_llm_core.py --embed onto-llama --gen ll --out runs/llm/onto-llama_ll
    python scripts/run_llm_core.py --embed onehot --gen rules --out runs/llm/onehot_rules   # ontology-only control
The test year is never read here (scripts/eval_llm_core.py does that once at the end).
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ontocore import contract as C, gate, propose  # noqa: E402
from ontocore import llm_core as L  # noqa: E402
from ontocore.llm_fit import NL, Evidence, Independent, Shared, dev_skill, score  # noqa: E402
from ontocore.onto import EQUATION_VARS, TC, Onto, Term, signature  # noqa: E402
from rdflib import Literal  # noqa: E402

MODELS = {"onto-llama": "/home/user/models/Llama-3.2-1B-OntlogyLearning-DBpediaArchivo-StructSelect-Q1-e1",
          "llama": "/home/user/models/Llama-3.2-1B"}
HF_ID = {"onto-llama": "gplsi/Llama-3.2-1B-OntlogyLearning-DBpediaArchivo-StructSelect-Q1-e1",
         "llama": "unsloth/Llama-3.2-1B (same weights as meta-llama/Llama-3.2-1B)"}


def features(o, eq):
    pool, _ = propose.pool(o, eq)
    return [t.factors for t in o.terms(eq)] + pool


def load_evidence(feats, cache):
    Gtr, Gdev = {}, {}
    for eq in EQUATION_VARS:
        z = np.load(os.path.join(cache, f"gram_leads_{eq}.npz"), allow_pickle=True)
        assert list(z["sigs"]) == [signature(f) for f in feats[eq]], f"stale evidence for {eq}"
        Gtr[eq], Gdev[eq] = z["Gtr"], z["Gdev"]
    return Evidence(Gtr, Gdev)


class Embedder:
    def __init__(self, kind, cache, seed=0, model_dir=None):
        self.kind, self.cache, self.seed = kind, cache, seed
        self.enc = None
        self.path = (model_dir or {}).get(kind, MODELS.get(kind))
        os.makedirs(cache, exist_ok=True)

    def __call__(self, prefix, frags, log):
        if self.kind == "random":
            H = np.stack([np.random.default_rng(int(hashlib.sha1(f.encode()).hexdigest()[:8], 16) + self.seed)
                          .normal(size=4096) for f in frags])
            LL = np.random.default_rng(self.seed).normal(size=len(frags))
            return H, LL, {"kind": "random"}
        key = hashlib.sha1((self.kind + "\0" + prefix + "\0" + "\0".join(frags)).encode()).hexdigest()[:16]
        f = os.path.join(self.cache, f"{self.kind}_{key}.npz")
        if os.path.exists(f):
            z = np.load(f)
            return z["H"], z["LL"], json.loads(str(z["info"]))
        if self.enc is None:
            self.enc = L.Encoder(self.path, threads=os.cpu_count())
        H, LL, info = self.enc.encode(prefix, frags, log=log)
        info["weights_sha"] = self.enc.weights_sha
        np.savez(f, H=H.astype(np.float32), LL=LL, info=json.dumps(info))
        return H, LL, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", required=True, choices=["onto-llama", "llama", "random", "onehot"])
    ap.add_argument("--gen", default="ll", choices=["ll", "zs", "random", "rules"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="runs/cache_leads")
    ap.add_argument("--emb-cache", default="runs/cache_emb")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--d", type=int, default=64, help="PCA dimension of the term vectors")
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--delta", type=float, default=1e-3, help="least gain in dev score to accept a term")
    ap.add_argument("--no-terms-prefix", action="store_true", help="ablation: the LLM does not see the terms")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "ontology"), exist_ok=True)
    t_start = time.time()

    def log(s):
        print(f"[{time.time() - t_start:7.0f}s] {s}", flush=True)

    o = Onto.v000()
    feats = {eq: features(o, eq) for eq in EQUATION_VARS}
    ev = load_evidence(feats, a.cache)
    frags, owner = [], []
    for eq in EQUATION_VARS:
        for k, f in enumerate(feats[eq]):
            frags.append(L.term_text(eq, f))
            owner.append((eq, k))
    emb = Embedder(a.embed, a.emb_cache, a.seed)
    tag = f"llm:{a.embed}" if a.embed in MODELS else a.embed
    S = {eq: list(range(len(o.terms(eq)))) for eq in EQUATION_VARS}
    kinds = {(eq, k): t.kind for eq in EQUATION_VARS for k, t in enumerate(o.terms(eq))}
    tried = {eq: set() for eq in EQUATION_VARS}
    rows, enc_info = [], []
    cand_log = open(os.path.join(a.out, "candidates.jsonl"), "w")
    val_log = open(os.path.join(a.out, "validation.jsonl"), "w")
    json.dump({**vars(a), "model": HF_ID.get(a.embed, a.embed), "python": platform.python_version(),
               "numpy": np.__version__, "cores": os.cpu_count(), "leads": C.LEADS,
               "features": {eq: len(v) for eq, v in feats.items()}},
              open(os.path.join(a.out, "config.json"), "w"), indent=1)

    def encode():
        if a.embed == "onehot":
            return None, None
        prefix = L.ontology_text(o, with_terms=not a.no_terms_prefix)
        H, LL, info = emb(prefix, frags, log)
        enc_info.append(info)
        log(f"encoded: {info}")
        Z = L.Pca(H, a.d)(H)
        Zs, LLs = {}, {}
        for eq in EQUATION_VARS:
            ii = [i for i, (e, _) in enumerate(owner) if e == eq]
            Zs[eq], LLs[eq] = Z[ii], LL[ii]
        return Zs, LLs

    def predictor(Z):
        return Independent(ev, a.lam) if Z is None else Shared(ev, Z, a.lam)

    def commit(rnd, coefs, sk, extra):
        ver = f"v{rnd:03d}"
        for eq in EQUATION_VARS:
            for i, k in enumerate(S[eq]):
                c = [coefs[eq][j][:, i] for j in range(NL)]
                t = Term(eq, feats[eq][k], list(c[0]), "Accepted", kinds.get((eq, k), "learned"),
                         "primitive_equations" if (eq, k) in kinds else tag, extra["round_of"].get((eq, k), 0))
                o.add_term(t)
                o.g.set((TC[t.tid], TC.coefficientByLead,
                         Literal(json.dumps({str(Ld): [float(f"{v:.6g}") for v in cc] for Ld, cc in zip(C.LEADS, c)}))))
        prob = gate.check_graph(o)
        assert not prob, prob
        o.save(os.path.join(a.out, "ontology", f"{ver}.ttl"), ver)
        row = {"round": rnd, "version": ver, "embed": a.embed, "gen": a.gen, "terms": len(o.terms()),
               **{k: v for k, v in extra.items() if k != "round_of"},
               **{f"dev_skill_d{Ld}": round(float(np.mean([v[j] for v in sk.values()])), 4)
                  for j, Ld in enumerate(C.LEADS)},
               "dev_score": round(score(sk), 4),
               **{f"skill_{eq}": round(float(v.mean()), 4) for eq, v in sk.items()},
               "seconds": round(time.time() - t_start, 1)}
        rows.append(row)
        log(json.dumps(row))
        with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    round_of = {}
    # v000: the primitive equations as written (coefficient +-1 for every lead)
    v0 = {eq: [np.array([t.coef for t in o.terms(eq)]).T.reshape(-1, len(S[eq])) if S[eq] else
               np.zeros((len(L.slot_of(eq)), 0))] * NL for eq in EQUATION_VARS}
    commit(0, v0, dev_skill(ev, S, v0), {"proposed": 0, "accepted": 0, "retracted": 0, "round_of": round_of,
                                          "dev_score_reencoded": None})

    # round 1: the LLM calibrates what the ontology holds; terms whose removal does not hurt are retracted
    Z, LLs = encode()
    pred = predictor(Z)
    coefs = pred.fit(S)
    best = score(dev_skill(ev, S, coefs))
    n_ret = 0
    while True:
        trials = []
        for eq in EQUATION_VARS:
            for k in S[eq]:
                idx = [i for i in S[eq] if i != k]
                c2 = pred.refit_with(S, eq, idx)
                trials.append((score(dev_skill(ev, {**S, eq: idx}, c2)), eq, k))
        if not trials:
            break
        s2, eq, k = max(trials)
        if s2 < best - a.delta / 2:
            break
        S[eq].remove(k)
        n_ret += 1
        o.add_term(Term(eq, feats[eq][k], [0.0] * len(L.slot_of(eq)), "Retracted", kinds.get((eq, k), ""),
                        "primitive_equations", 0, s2 - best))
        val_log.write(json.dumps({"round": 1, "eq": eq, "term": signature(feats[eq][k]), "stage": "evidence",
                                  "result": "retracted", "gain": s2 - best}) + "\n")
        coefs = pred.fit(S)
        best = score(dev_skill(ev, S, coefs))
    sk = dev_skill(ev, S, coefs)
    commit(1, coefs, sk, {"proposed": 0, "accepted": 0, "retracted": n_ret, "round_of": round_of,
                          "dev_score_reencoded": round(best, 4)})
    loeo = {"v001": leave_one_equation_out(pred, ev, S) if Z is not None else None}

    for rnd in range(2, a.rounds + 2):
        Z, LLs = encode()  # the ontology changed: the LLM reads the new version
        pred = predictor(Z)
        coefs = pred.fit(S)
        best = score(dev_skill(ev, S, coefs))
        best_reenc = best
        n_prop = n_acc = 0
        for eq in EQUATION_VARS:
            cands = [k for k in range(len(feats[eq])) if k not in S[eq] and k not in tried[eq]]
            if not cands:
                continue
            if a.gen == "ll":
                ranked = sorted(cands, key=lambda k: -LLs[eq][k])
            elif a.gen == "zs":
                ranked = sorted(cands, key=lambda k: -pred.zero_shot_gain(S, eq, k))
            elif a.gen == "rules":
                fr = propose.rank_rules(o, eq, [feats[eq][k] for k in cands], seed=a.seed)
                pos = {signature(f): k for k, f in zip(cands, [feats[eq][k] for k in cands])}
                ranked = [pos[signature(f)] for f in fr]
            else:
                ranked = list(cands)
                random.Random(f"{a.seed}-{rnd}-{eq}").shuffle(ranked)
            props = ranked[:a.k]
            n_prop += len(props)
            for r, k in enumerate(props):
                tried[eq].add(k)
                cand_log.write(json.dumps({"round": rnd, "eq": eq, "term": signature(feats[eq][k]), "rank": r,
                                           "generator": f"{tag}/{a.gen}",
                                           "loglik": None if LLs is None else float(LLs[eq][k])}) + "\n")
            ok = [k for k in props if gate.check_hard(o, eq, feats[eq][k]) is None]
            for k in set(props) - set(ok):
                val_log.write(json.dumps({"round": rnd, "eq": eq, "term": signature(feats[eq][k]),
                                          "stage": "hard", "result": "rejected"}) + "\n")
            left, gains = list(ok), {}
            while left:
                trials = []
                for k in left:
                    idx = S[eq] + [k]
                    c2 = pred.refit_with(S, eq, idx)
                    trials.append((score(dev_skill(ev, {**S, eq: idx}, c2)) - best, k))
                g, k = max(trials)
                for gg, kk in trials:
                    gains.setdefault(kk, gg)
                if g < a.delta:
                    break
                S[eq].append(k)
                round_of[(eq, k)] = rnd
                gains[k] = g
                left.remove(k)
                coefs = pred.fit(S)
                best = score(dev_skill(ev, S, coefs))
                n_acc += 1
            for k in ok:
                acc = k in S[eq]
                val_log.write(json.dumps({"round": rnd, "eq": eq, "term": signature(feats[eq][k]),
                                          "stage": "evidence", "result": "accepted" if acc else "rejected",
                                          "gain": gains.get(k)}) + "\n")
                if not acc:
                    o.add_term(Term(eq, feats[eq][k], [0.0] * len(L.slot_of(eq)), "Rejected", "", tag, rnd,
                                    gains.get(k)))
        coefs = pred.fit(S)
        sk = dev_skill(ev, S, coefs)
        commit(rnd, coefs, sk, {"proposed": n_prop, "accepted": n_acc, "retracted": 0, "round_of": round_of,
                                "dev_score_reencoded": round(best_reenc, 4)})
        cand_log.flush(), val_log.flush()

    # final: the LLM reads the final ontology once more; the readout of that reading is the model we test
    Z, _ = encode()
    pred = predictor(Z)
    coefs = pred.fit(S)
    sk = dev_skill(ev, S, coefs)
    if Z is not None:
        loeo["final"] = leave_one_equation_out(pred, ev, S)
    o.save(os.path.join(a.out, "ontology", "final.ttl"))
    np.savez(os.path.join(a.out, "model.npz"),
             model=json.dumps({eq: {"sigs": [signature(feats[eq][k]) for k in S[eq]],
                                    "factors": [feats[eq][k] for k in S[eq]],
                                    "coef": {str(Ld): coefs[eq][j].tolist() for j, Ld in enumerate(C.LEADS)}}
                               for eq in EQUATION_VARS}),
             dev_skill=json.dumps({eq: v.tolist() for eq, v in sk.items()}))
    json.dump({"final_dev_score": score(sk), "final_dev_skill": {eq: v.tolist() for eq, v in sk.items()},
               "leave_one_equation_out": loeo, "encodings": enc_info, "seconds": round(time.time() - t_start)},
              open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    log(f"done: final dev score {score(sk):.4f}, loeo {json.dumps(loeo)}")


def leave_one_equation_out(pred, ev, S):
    """Structure transfer: fit the readout without equation e, then give e's terms their coefficients from the
    readout alone (zero-shot) and score them on the dev year. Random term vectors cannot do better than 0."""
    out = {}
    for eq in EQUATION_VARS:
        if not S[eq]:
            continue
        S2 = {**S, eq: []}
        pred.fit(S2)
        c = {eq: [pred.coef_one(eq, S[eq], j) for j in range(NL)]}
        out[eq] = [round(float(v), 4) for v in dev_skill(ev, {eq: S[eq]}, c)[eq]]
    pred.fit(S)
    return out


if __name__ == "__main__":
    main()
