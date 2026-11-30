"""Candidate terms: a typed enumerator (the search space) and frozen generators that order it.

The enumerator builds every monomial  [prefactor] x field factor x [second field factor]  from the ontology's
quantities and operators. The hard gate (types, dimension, parity) then removes most of them; what is left is the
pool a generator ranks. A generator never changes its own weights: random, rules (type prior), ULTRA (frozen
knowledge-graph foundation model, ontocore.ultra_gen), LLM (frozen ontology language model, ontocore.llm_gen).
"""
import itertools
import random

from . import gate
from .onto import DERIV, Onto, canon, signature


def enumerate_monomials(o: Onto, eq):
    """All raw monomials of the search space for one equation (before any check)."""
    Q = o.quantities()
    surface = Q[eq].shape == "surface"
    if surface:
        fields = [n for n, q in Q.items() if q.shape == "surface"]
        pre = [n for n, q in Q.items() if q.shape in ("coord", "const")]
    else:
        fields = [n for n, q in Q.items() if q.shape == "level" or (q.shape == "surface" and not q.slice_of)]
        pre = [n for n, q in Q.items() if q.shape in ("coord", "coordp", "const")]
    ops = list(o.operators())
    facs = [(op, f, 1) for f in fields for op in ops]
    ids = [(op, f, p) for (op, f, p) in facs if op == "id"]
    seen, out = set(), []
    for p in [None] + pre:
        head = [] if p is None else [("id", p, 1)]
        for a in facs:
            combos = [[a]] + [[b, a] for b in ids]
            for c in combos:
                fac = canon(head + c)
                s = signature(fac)
                if s not in seen:
                    seen.add(s)
                    out.append(fac)
    return out


def pool(o: Onto, eq):
    """(candidates that pass the hard gate, counts per stage). Terms already in the ontology are left out."""
    raw = enumerate_monomials(o, eq)
    stats = {"raw": len(raw), "type": 0, "dimension": 0, "parity": 0}
    out = []
    for fac in raw:
        r = gate.check_hard(o, eq, fac)
        if r is None:
            for k in stats:
                if k != "raw":
                    stats[k] += 1
            if not o.has(eq, fac):
                out.append(fac)
        else:
            order = ["type", "dimension", "parity"]
            for k in order[:order.index(r[0])]:
                stats[k] += 1
    return out, stats


# ------------------------------------------------------------------------------------------ generators
def rank_random(o, eq, cands, seed=0):
    r = random.Random(f"{seed}-{eq}")
    c = list(cands)
    r.shuffle(c)
    return c


def rank_rules(o, eq, cands, seed=0):
    """A type prior written by hand: terms about the variable itself first (its derivative, anomaly, memory),
    then terms that share factors with what the equation already holds. No data is used."""
    known = set()
    for t in o.terms(eq):
        known.update((op, q) for op, q, _ in t.factors)
    base = o.quantities()[eq].slice_of or eq

    def score(fac):
        s = 0.0
        for op, q, _ in fac:
            qq = o.quantities()[q].slice_of or q
            if qq == base:
                s += 2.0 if op != "id" else 1.0
            if (op, q) in known:
                s += 0.5
        return s - 0.1 * len(fac)
    r = random.Random(f"{seed}-{eq}")
    return sorted(cands, key=lambda f: (-score(f), r.random()))


GENERATORS = {"random": rank_random, "rules": rank_rules}
