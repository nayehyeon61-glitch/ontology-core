"""Retrieval test: does a textbook passage next to the ontology change which terms the frozen LLM prefers?

The LLM-supported knowledge-graph pipeline of Kommineni et al. (2024) feeds passages of the literature to the LLM
(retrieval-augmented generation). Here the LLM is small and frozen and proposes by the log-likelihood it gives a
term fragment after reading the ontology. The test: for every equation with textbook hypotheses, rank all untried
candidate terms by that log-likelihood under three prefixes and see where the hypotheses (the terms the book
states) land.

    A  the ontology alone
    B  the ontology followed by the passages retrieved from the book for that equation (TF-IDF, top n)
    C  the ontology followed by passages of the same length from elsewhere in the book (control for "more text")

    python scripts/rag_test.py --book satoh.txt --out runs/rag_test            # with the LLM (minutes per prefix)
    python scripts/rag_test.py --book satoh.txt --out runs/rag_test --dry      # retrieval only
The book is not part of the repository; --book is its plain text (pdftotext -layout).
"""
import argparse
import json
import math
import os
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ontocore import llm_core as L, pso, theory  # noqa: E402
from ontocore.onto import Onto, signature  # noqa: E402
from run_llm_core import MODELS  # noqa: E402

# what one would ask the book about each equation (the question of the retrieval, written once by hand)
QUERY = {
    "u": "equation of motion zonal wind momentum Coriolis pressure gradient vorticity equation stream function",
    "v": "equation of motion meridional wind momentum Coriolis pressure gradient vorticity equation stream function",
    "T": "thermodynamic equation temperature tendency static stability vertical velocity potential temperature",
    "Phi": "geopotential hydrostatic balance pressure coordinates geostrophic balance vertical velocity",
}
WORD = re.compile(r"[a-z]{3,}")


def passages(text, size=1200):
    """The book as passages of about `size` characters, cut at blank lines."""
    out, cur = [], ""
    for block in re.split(r"\n\s*\n", text):
        block = re.sub(r"[ \t]+", " ", block).strip()
        if not block:
            continue
        if len(cur) + len(block) > size and cur:
            out.append(cur)
            cur = ""
        cur += ("\n" if cur else "") + block
    return out + ([cur] if cur else [])


class TfIdf:
    def __init__(self, docs):
        self.tf = [Counter(WORD.findall(d.lower())) for d in docs]
        df = Counter(w for t in self.tf for w in t)
        self.idf = {w: math.log(len(docs) / n) for w, n in df.items()}
        self.norm = [math.sqrt(sum((c * self.idf[w]) ** 2 for w, c in t.items())) or 1.0 for t in self.tf]

    def top(self, query, n):
        q = Counter(WORD.findall(query.lower()))
        s = [sum(c * self.idf.get(w, 0.0) ** 2 * t.get(w, 0) for w, c in q.items()) / self.norm[i]
             for i, t in enumerate(self.tf)]
        return list(np.argsort(s)[::-1][:n])


def as_comment(ps):
    """Passages as Turtle comments, so that the prefix stays valid Turtle."""
    return "\n# From the textbook (Satoh 2014):\n" + "\n".join(
        "# " + line for p in ps for line in (p.splitlines() + [""]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--embed", default="onto-llama", choices=list(MODELS))
    ap.add_argument("--n", type=int, default=3, help="passages per equation")
    ap.add_argument("--k", type=int, default=12, help="proposals per equation in the learning loop")
    ap.add_argument("--pack", type=int, default=1024)
    ap.add_argument("--eqs", nargs="+", default=list(QUERY))
    ap.add_argument("--limit", type=int, default=0, help="keep only this many other candidates (quick check)")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ps = passages(open(a.book, encoding="utf-8", errors="ignore").read())
    index = TfIdf(ps)
    o = theory.extend(pso.extend(Onto.v000()))
    base = pso.llm_text(o)
    rng = np.random.default_rng(0)
    plan = {}
    for eq in a.eqs:
        hit = index.top(QUERY[eq], a.n)
        other = [int(i) for i in rng.choice(len(ps), size=a.n, replace=False)]
        feats = theory.features(o, eq)
        n_acc = len(o.terms(eq))
        hyp = {signature(h) for h in theory.hypotheses(o, eq)}
        plan[eq] = {"retrieved": [int(i) for i in hit], "control": other, "feats": feats, "n_acc": n_acc,
                    "hyp": [k for k, f in enumerate(feats) if signature(f) in hyp]}
        print(f"\n== {eq}: {len(feats) - n_acc} candidates, {len(plan[eq]['hyp'])} hypotheses; retrieved passages")
        for i in hit:
            print("  ", ps[i][:160].replace("\n", " | "))
    if a.dry:
        return
    enc = L.Encoder(MODELS[a.embed], threads=os.cpu_count())
    rows = []
    for eq, p in plan.items():
        cands = list(range(p["n_acc"], len(p["feats"])))
        if a.limit:
            rest = [k for k in cands if k not in p["hyp"]]
            cands = sorted(p["hyp"] + [rest[i] for i in rng.choice(len(rest), size=a.limit, replace=False)])
        frags = [pso.term_text(o, eq, p["feats"][k]) for k in cands]
        for cond, extra in (("A ontology", ""), ("B + retrieved", as_comment([ps[i] for i in p["retrieved"]])),
                            ("C + unrelated", as_comment([ps[i] for i in p["control"]]))):
            _, LL, info = enc.encode(base + extra, frags, pack_tokens=a.pack, log=lambda s: None)
            order = [cands[i] for i in np.argsort(-LL)]
            ranks = sorted(order.index(k) + 1 for k in p["hyp"])
            row = {"eq": eq, "prefix": cond, "prefix_tokens": info["prefix_tokens"], "candidates": len(cands),
                   "hypothesis_ranks": ranks, "in_top_k": sum(r <= a.k for r in ranks),
                   "mean_reciprocal_rank": float(np.mean([1 / r for r in ranks])),
                   "median_rank": float(np.median(ranks)),
                   "z_of_hypotheses": float((np.mean([LL[cands.index(k)] for k in p["hyp"]]) - LL.mean()) / LL.std())}
            rows.append(row)
            print(json.dumps(row), flush=True)
            json.dump({"rows": rows, "passages": {e: {"retrieved": [ps[i] for i in q["retrieved"]],
                                                      "control": [ps[i] for i in q["control"]]}
                                                  for e, q in plan.items()}, "query": QUERY, "model": a.embed},
                      open(os.path.join(a.out, "rag_test.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
