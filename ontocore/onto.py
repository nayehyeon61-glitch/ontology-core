"""The tendency core as an ontology (RDF). The graph is the learned state O_t = (C, R, A, I).

Classes      tc:Quantity (+ subclasses), tc:Operator, tc:Factor, tc:Term, tc:Equation
Relations    tc:tendencyOf, tc:hasTerm, tc:hasFactor, tc:hasOperator, tc:ofQuantity, tc:sliceOf
Axioms       dimension exponents (M, L, T, K), parity under reflection about the equator, shape, disjointness
Individuals  variables, coordinate fields, constants, operators, factors, terms, equations

A term is a monomial: the product of its factors (operator applied to a quantity, to a power) times a learned
coefficient per level. An equation is d(variable)/dt = sum of its accepted terms. Version v000 holds the
primitive equations of the earlier tendency core G(x) for u, v, T, q with coefficients +-1, and empty equations
for the channels G(x) did not cover (geopotential and the surface fields).
"""
import hashlib
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from rdflib import Graph, Literal, Namespace, RDF, RDFS, OWL, XSD, URIRef

from . import contract as C

TC = Namespace("https://github.com/nayehyeon61-glitch/ontology-core/ns#")
DIMS = ("dimM", "dimL", "dimT", "dimK")
DERIV = ("ddlam", "ddphi", "ddp", "lap")

# name: (class, dims M L T K, parity, shape, label)
QUANTITIES = {
    "u": ("PrognosticVariable", (0, 1, -1, 0), 1, "level", "zonal wind"),
    "v": ("PrognosticVariable", (0, 1, -1, 0), -1, "level", "meridional wind"),
    "T": ("PrognosticVariable", (0, 0, 0, 1), 1, "level", "temperature"),
    "q": ("PrognosticVariable", (0, 0, 0, 0), 1, "level", "specific humidity"),
    "Phi": ("PrognosticVariable", (0, 2, -2, 0), 1, "level", "geopotential"),
    "t2m": ("PrognosticVariable", (0, 0, 0, 1), 1, "surface", "2 m temperature"),
    "sp": ("PrognosticVariable", (1, -1, -2, 0), 1, "surface", "surface pressure"),
    "tcwv": ("PrognosticVariable", (1, -2, 0, 0), 1, "surface", "total column water vapour"),
    "msl": ("PrognosticVariable", (1, -1, -2, 0), 1, "surface", "mean sea-level pressure"),
    "omega": ("DiagnosticVariable", (1, -1, -3, 0), 1, "level", "vertical velocity from continuity"),
    "Tv": ("DiagnosticVariable", (0, 0, 0, 1), 1, "level", "virtual temperature"),
    "div": ("DiagnosticVariable", (0, 0, -1, 0), 1, "level", "horizontal divergence"),
    "vort": ("DiagnosticVariable", (0, 0, -1, 0), -1, "level", "relative vorticity"),
    "inv_a_cosphi": ("CoordinateField", (0, -1, 0, 0), 1, "coord", "1 / (a cos(lat))"),
    "inv_a": ("CoordinateField", (0, -1, 0, 0), 1, "coord", "1 / a"),
    "tanphi_over_a": ("CoordinateField", (0, -1, 0, 0), -1, "coord", "tan(lat) / a"),
    "f": ("CoordinateField", (0, 0, -1, 0), -1, "coord", "Coriolis parameter"),
    "kappa_over_p": ("CoordinateField", (-1, 1, 2, 0), 1, "coordp", "R_d / (c_p p)"),
    "Rd_over_p": ("CoordinateField", (-1, 3, 0, -1), 1, "coordp", "R_d / p"),
    "rate": ("Constant", (0, 0, -1, 0), 1, "const", "1 / day"),
    "nu": ("Constant", (0, 2, -1, 0), 1, "const", "reference diffusivity 1e6 m2/s"),
}
CHANNEL_OF = {"u": "u", "v": "v", "T": "t", "q": "q", "Phi": "z", "t2m": "t2m", "sp": "sp", "tcwv": "tcwv",
              "msl": "msl"}
SLICES = {"u": (1000, 850, 700, 500), "v": (1000, 850, 700, 500), "omega": (1000, 850, 500),
          "T": (1000, 850), "Phi": (1000, 500), "q": (850,), "div": (1000, 850)}
# name: (dims, parity, label)
OPERATORS = {
    "id": ((0, 0, 0, 0), 1, "identity"),
    "ddlam": ((0, 0, 0, 0), 1, "d / d(longitude)"),
    "ddphi": ((0, 0, 0, 0), -1, "d / d(latitude)"),
    "ddp": ((-1, 1, 2, 0), 1, "d / d(pressure)"),
    "lap": ((0, -2, 0, 0), 1, "horizontal Laplacian"),
    "anom": ((0, 0, 0, 0), 1, "departure from the day-of-year climatology"),
    "dlag": ((0, 0, 0, 0), 1, "change since the previous day (memory)"),
}
EQUATION_VARS = ["u", "v", "T", "q", "Phi", "t2m", "sp", "tcwv", "msl"]

# The primitive equations of the tendency core (paper eqs. 1-4): (sign, factors)
A, B, V = ("id", "inv_a_cosphi", 1), ("id", "inv_a", 1), ("id", "v", 1)
U, OM = ("id", "u", 1), ("id", "omega", 1)
V000 = {
    "u": [(-1, [A, U, ("ddlam", "u", 1)], "advection"), (-1, [B, V, ("ddphi", "u", 1)], "advection"),
          (-1, [OM, ("ddp", "u", 1)], "vertical_advection"), (+1, [("id", "f", 1), V], "coriolis"),
          (+1, [("id", "tanphi_over_a", 1), U, V], "metric"), (-1, [A, ("ddlam", "Phi", 1)], "pressure_gradient")],
    "v": [(-1, [A, U, ("ddlam", "v", 1)], "advection"), (-1, [B, V, ("ddphi", "v", 1)], "advection"),
          (-1, [OM, ("ddp", "v", 1)], "vertical_advection"), (-1, [("id", "f", 1), U], "coriolis"),
          (-1, [("id", "tanphi_over_a", 1), ("id", "u", 2)], "metric"),
          (-1, [B, ("ddphi", "Phi", 1)], "pressure_gradient")],
    "T": [(-1, [A, U, ("ddlam", "T", 1)], "advection"), (-1, [B, V, ("ddphi", "T", 1)], "advection"),
          (-1, [OM, ("ddp", "T", 1)], "vertical_advection"),
          (+1, [("id", "kappa_over_p", 1), ("id", "Tv", 1), OM], "adiabatic")],
    "q": [(-1, [A, U, ("ddlam", "q", 1)], "advection"), (-1, [B, V, ("ddphi", "q", 1)], "advection"),
          (-1, [OM, ("ddp", "q", 1)], "vertical_advection")],
}

Factor = Tuple[str, str, int]


def canon(factors) -> Tuple[Factor, ...]:
    """Canonical factor list: merged powers, sorted."""
    acc: Dict[Tuple[str, str], int] = {}
    for op, q, p in factors:
        acc[(op, q)] = acc.get((op, q), 0) + int(p)
    return tuple(sorted((op, q, p) for (op, q), p in acc.items()))


def signature(factors) -> str:
    return "*".join(f"{op}({q})" + (f"^{p}" if p != 1 else "") for op, q, p in canon(factors))


def term_id(eq: str, factors) -> str:
    return f"term_{eq}_" + hashlib.sha1(signature(factors).encode()).hexdigest()[:10]


@dataclass
class Term:
    eq: str
    factors: Tuple[Factor, ...]
    coef: List[float]
    status: str = "Accepted"
    kind: str = ""
    proposed_by: str = ""
    round: int = 0
    evidence: Optional[float] = None
    lead_coef: Optional[Dict[str, List[float]]] = None  # lead (days) -> coefficients of the direct k-day forecast

    @property
    def sig(self):
        return signature(self.factors)

    @property
    def tid(self):
        return term_id(self.eq, self.factors)


@dataclass
class Quantity:
    name: str
    cls: str
    dims: Tuple[int, int, int, int]
    parity: int
    shape: str
    slice_of: Optional[str] = None
    level: Optional[int] = None


def n_coef(eq: str) -> int:
    return C.NLEV if QUANTITIES[eq][3] == "level" else 1


class Onto:
    def __init__(self, graph: Optional[Graph] = None):
        self.g = graph if graph is not None else Graph()
        self.g.bind("tc", TC)
        self._q = self._o = None

    # ------------------------------------------------------------------ construction
    @classmethod
    def v000(cls):
        o = cls()
        g = o.g
        g.add((TC[""], RDF.type, OWL.Ontology))
        g.add((TC[""], RDFS.label, Literal("Tendency core ontology")))
        g.add((TC[""], OWL.versionInfo, Literal("v000")))
        for c in ("Quantity", "Operator", "Factor", "Term", "Equation"):
            g.add((TC[c], RDF.type, OWL.Class))
        sub = ("PrognosticVariable", "DiagnosticVariable", "CoordinateField", "Constant")
        for c in sub:
            g.add((TC[c], RDF.type, OWL.Class))
            g.add((TC[c], RDFS.subClassOf, TC.Quantity))
        for i, c in enumerate(sub):
            for d in sub[i + 1:]:
                g.add((TC[c], OWL.disjointWith, TC[d]))
        for a_, b_ in (("Quantity", "Operator"), ("Quantity", "Term"), ("Term", "Equation"), ("Factor", "Term"),
                       ("Quantity", "Factor"), ("Operator", "Factor"), ("Quantity", "Equation")):
            g.add((TC[a_], OWL.disjointWith, TC[b_]))
        for p_, dom, ran in (("tendencyOf", "Equation", "PrognosticVariable"), ("hasTerm", "Equation", "Term"),
                             ("hasFactor", "Term", "Factor"), ("hasOperator", "Factor", "Operator"),
                             ("ofQuantity", "Factor", "Quantity"), ("sliceOf", "Quantity", "Quantity")):
            g.add((TC[p_], RDF.type, OWL.ObjectProperty))
            g.add((TC[p_], RDFS.domain, TC[dom]))
            g.add((TC[p_], RDFS.range, TC[ran]))
        for s in ("Accepted", "Candidate", "Rejected", "Retracted"):
            g.add((TC[s], RDF.type, TC.Status))
        for name, (cl, dims, par, shape, label) in QUANTITIES.items():
            o._add_quantity(name, cl, dims, par, shape, label)
        for base, levels in SLICES.items():
            cl, dims, par, _, label = QUANTITIES[base]
            for lv in levels:
                o._add_quantity(f"{base}{lv}", "DiagnosticVariable", dims, par, "surface",
                                f"{label} at {lv} hPa", slice_of=base, level=lv)
        for name, (dims, par, label) in OPERATORS.items():
            n = TC[f"op_{name}"]
            g.add((n, RDF.type, TC.Operator))
            g.add((n, RDFS.label, Literal(label)))
            g.add((n, TC.name, Literal(name)))
            for k, d in zip(DIMS, dims):
                g.add((n, TC[k], Literal(d, datatype=XSD.integer)))
            g.add((n, TC.parity, Literal(par, datatype=XSD.integer)))
        for eq in EQUATION_VARS:
            n = TC[f"eq_{eq}"]
            g.add((n, RDF.type, TC.Equation))
            g.add((n, TC.tendencyOf, TC[f"q_{eq}"]))
            g.add((n, RDFS.label, Literal(f"d({eq})/dt")))
        for eq, terms in V000.items():
            for sign, factors, kind in terms:
                o.add_term(Term(eq, canon(factors), [float(sign)] * n_coef(eq), "Accepted", kind,
                                "primitive_equations", 0))
        return o

    def _add_quantity(self, name, cl, dims, par, shape, label, slice_of=None, level=None):
        g, n = self.g, TC[f"q_{name}"]
        g.add((n, RDF.type, TC[cl]))
        g.add((n, RDFS.label, Literal(label)))
        g.add((n, TC.name, Literal(name)))
        for k, d in zip(DIMS, dims):
            g.add((n, TC[k], Literal(d, datatype=XSD.integer)))
        g.add((n, TC.parity, Literal(par, datatype=XSD.integer)))
        g.add((n, TC.shape, Literal(shape)))
        if slice_of:
            g.add((n, TC.sliceOf, TC[f"q_{slice_of}"]))
            g.add((n, TC.atLevelHPa, Literal(level, datatype=XSD.integer)))
        self._q = self._o = None

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path):
        g = Graph()
        g.parse(path, format="turtle")
        return cls(g)

    def save(self, path, version=None):
        if version is not None:
            self.g.set((TC[""], OWL.versionInfo, Literal(version)))
        self.g.serialize(destination=path, format="turtle")

    def copy(self):
        g = Graph()
        for t in self.g:
            g.add(t)
        return Onto(g)

    # ------------------------------------------------------------------ reading
    def quantities(self) -> Dict[str, Quantity]:
        if self._q is None:
            out = {}
            for n in self.g.subjects(TC.shape, None):
                name = str(self.g.value(n, TC.name))
                cl = [str(c).split("#")[1] for c in self.g.objects(n, RDF.type)][0]
                dims = tuple(int(self.g.value(n, TC[k])) for k in DIMS)
                so = self.g.value(n, TC.sliceOf)
                lv = self.g.value(n, TC.atLevelHPa)
                out[name] = Quantity(name, cl, dims, int(self.g.value(n, TC.parity)), str(self.g.value(n, TC.shape)),
                                     None if so is None else str(self.g.value(so, TC.name)),
                                     None if lv is None else int(lv))
            self._q = out
        return self._q

    def operators(self):
        if self._o is None:
            out = {}
            for n in self.g.subjects(RDF.type, TC.Operator):
                out[str(self.g.value(n, TC.name))] = (tuple(int(self.g.value(n, TC[k])) for k in DIMS),
                                                      int(self.g.value(n, TC.parity)))
            self._o = out
        return self._o

    def _read_term(self, n) -> Term:
        g = self.g
        fac = []
        for f in g.objects(n, TC.hasFactor):
            fac.append((str(g.value(g.value(f, TC.hasOperator), TC.name)),
                        str(g.value(g.value(f, TC.ofQuantity), TC.name)), int(g.value(f, TC.power))))
        eqn = g.value(None, TC.hasTerm, n)
        if eqn is None:
            eqn = g.value(n, TC.candidateFor)
        eq = str(g.value(g.value(eqn, TC.tendencyOf), TC.name))
        ev = g.value(n, TC.evidence)
        lc = g.value(n, TC.leadCoefficients)
        return Term(eq, canon(fac), json.loads(str(g.value(n, TC.coefficient))),
                    str(g.value(n, TC.status)).split("#")[1], str(g.value(n, TC.kind) or ""),
                    str(g.value(n, TC.proposedBy) or ""), int(g.value(n, TC.round) or 0),
                    None if ev is None else float(ev), None if lc is None else json.loads(str(lc)))

    def terms(self, eq: Optional[str] = None, status: Optional[str] = "Accepted") -> List[Term]:
        out = [self._read_term(n) for n in self.g.subjects(RDF.type, TC.Term)]
        out = [t for t in out if (eq is None or t.eq == eq) and (status is None or t.status == status)]
        return sorted(out, key=lambda t: (EQUATION_VARS.index(t.eq), t.round, t.sig))

    def has(self, eq, factors) -> bool:
        return (TC[term_id(eq, factors)], RDF.type, TC.Term) in self.g

    # ------------------------------------------------------------------ writing (the learning steps)
    def _factor_node(self, f: Factor) -> URIRef:
        op, q, p = f
        n = TC[f"fac_{op}_{q}" + (f"_p{p}" if p != 1 else "")]
        if (n, RDF.type, TC.Factor) not in self.g:
            self.g.add((n, RDF.type, TC.Factor))
            self.g.add((n, TC.hasOperator, TC[f"op_{op}"]))
            self.g.add((n, TC.ofQuantity, TC[f"q_{q}"]))
            self.g.add((n, TC.power, Literal(p, datatype=XSD.integer)))
        return n

    def add_term(self, t: Term):
        g, n = self.g, TC[t.tid]
        for pred in (TC.coefficient, TC.status, TC.kind, TC.proposedBy, TC.round, TC.evidence,
                     TC.leadCoefficients):
            g.remove((n, pred, None))
        g.remove((None, TC.hasTerm, n))
        g.remove((n, TC.candidateFor, None))
        g.add((n, RDF.type, TC.Term))
        g.add((n, RDFS.label, Literal(t.sig)))
        for f in t.factors:
            g.add((n, TC.hasFactor, self._factor_node(f)))
        g.add((n, TC.coefficient, Literal(json.dumps([float(f"{c:.6g}") for c in t.coef]))))
        g.add((n, TC.status, TC[t.status]))
        if t.kind:
            g.add((n, TC.kind, Literal(t.kind)))
        g.add((n, TC.proposedBy, Literal(t.proposed_by)))
        g.add((n, TC.round, Literal(t.round, datatype=XSD.integer)))
        if t.evidence is not None:
            g.add((n, TC.evidence, Literal(float(f"{t.evidence:.6g}"), datatype=XSD.double)))
        if t.lead_coef:
            g.add((n, TC.leadCoefficients, Literal(json.dumps(
                {k: [float(f"{c:.6g}") for c in v] for k, v in t.lead_coef.items()}))))
        # only accepted knowledge is linked into the equation; the rest stays as a record
        if t.status == "Accepted":
            g.add((TC[f"eq_{t.eq}"], TC.hasTerm, n))
        else:
            g.add((n, TC.candidateFor, TC[f"eq_{t.eq}"]))

    # ------------------------------------------------------------------ derived axioms
    def dims_of(self, factors) -> Tuple[int, ...]:
        Q, O = self.quantities(), self.operators()
        d = [0, 0, 0, 0]
        for op, q, p in factors:
            for i in range(4):
                d[i] += p * (O[op][0][i] + Q[q].dims[i])
        return tuple(d)

    def parity_of(self, factors) -> int:
        Q, O = self.quantities(), self.operators()
        s = 1
        for op, q, p in factors:
            if p % 2:
                s *= O[op][1] * Q[q].parity
        return s

    def target_dims(self, eq) -> Tuple[int, ...]:
        d = list(self.quantities()[eq].dims)
        d[2] -= 1
        return tuple(d)
