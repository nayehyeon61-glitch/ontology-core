"""The validation gate. Hard checks first (cheap, no data), numerical evidence last (ontocore.learn).

1. RDF round trip: the graph serialises to Turtle and parses back to the same triples.
2. SHACL shapes (ontology/shapes.ttl) with pyshacl.
3. OWL disjointness: no individual in two disjoint classes (after RDFS subclass closure).
4. Type rules: operators apply only to variables, d/dp only to level fields, at most one derivative,
   a surface equation holds no level-shaped factor.
5. Dimension: the product of the factors has the dimension of d(variable)/dt.
6. Parity: under reflection about the equator the term transforms like the variable.
"""
import os

from rdflib import Graph, RDF, RDFS, OWL

from .onto import DERIV, Onto

SHAPES = os.path.join(os.path.dirname(__file__), "..", "ontology", "shapes.ttl")


TYPE_HOOKS = []  # f(o, eq, factors) -> reason or None; type rules of other layers (ontocore.theory)


def check_types(o: Onto, eq, factors):
    Q, O = o.quantities(), o.operators()
    nder = 0
    if eq not in Q or Q[eq].cls != "PrognosticVariable" or Q[eq].slice_of:
        return "equation of a non-prognostic quantity"
    for op, q, p in factors:
        if op not in O or q not in Q:
            return f"unknown symbol {op}({q})"
        if p < 1 or p > 2:
            return "power outside 1..2"
        var = Q[q].cls in ("PrognosticVariable", "DiagnosticVariable")
        if op != "id" and not var:
            return f"operator {op} on a non-variable {q}"
        if op in ("anom", "dlag") and (Q[q].cls != "PrognosticVariable"):
            return f"{op} needs a prognostic variable"
        if op in ("ddp", "hint") and Q[q].shape != "level":
            return "vertical operator on a field without levels"
        if op in DERIV:
            nder += p
        if Q[eq].shape == "surface" and Q[q].shape in ("level", "coordp"):
            return "level-shaped factor in a surface equation"
    if nder > 1:
        return "more than one derivative"
    if not any(Q[q].cls in ("PrognosticVariable", "DiagnosticVariable") for _, q, _ in factors):
        return "no variable in the term"
    for hook in TYPE_HOOKS:
        r = hook(o, eq, factors)
        if r:
            return r
    return None


def check_hard(o: Onto, eq, factors):
    """None if the term passes the type, dimension and parity checks, else (stage, reason)."""
    r = check_types(o, eq, factors)
    if r:
        return ("type", r)
    if o.dims_of(factors) != o.target_dims(eq):
        return ("dimension", f"{o.dims_of(factors)} != {o.target_dims(eq)}")
    if o.parity_of(factors) != o.quantities()[eq].parity:
        return ("parity", "wrong symmetry about the equator")
    return None


def check_graph(o: Onto, shacl=True):
    """Graph-level checks of a whole ontology version. Returns a list of problems (empty = pass)."""
    problems = []
    g2 = Graph()
    g2.parse(data=o.g.serialize(format="turtle"), format="turtle")
    if set(g2) != set(o.g):
        problems.append("rdf: round trip changed the graph")
    sup = {}
    for c, d in o.g.subject_objects(RDFS.subClassOf):
        sup.setdefault(c, set()).add(d)

    def closure(c):
        out, todo = {c}, [c]
        while todo:
            for d in sup.get(todo.pop(), ()):
                if d not in out:
                    out.add(d)
                    todo.append(d)
        return out
    disjoint = {(a, b) for a, b in o.g.subject_objects(OWL.disjointWith)}
    types = {}
    for s, c in o.g.subject_objects(RDF.type):
        types.setdefault(s, set()).update(closure(c))
    for s, cs in types.items():
        for a, b in disjoint:
            if a in cs and b in cs:
                problems.append(f"owl: {s} is in the disjoint classes {a} and {b}")
    for t in o.terms(status="Accepted"):
        r = check_hard(o, t.eq, t.factors)
        if r:
            problems.append(f"{r[0]}: {t.eq} {t.sig}: {r[1]}")
    if shacl:
        import pyshacl
        ok, _, text = pyshacl.validate(o.g, shacl_graph=Graph().parse(SHAPES, format="turtle"), inference="none")
        if not ok:
            problems.append("shacl: " + text[:2000])
    return problems
