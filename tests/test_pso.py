import numpy as np
from rdflib import BNode, Graph, Literal, XSD

from ontocore import contract as C, gate, pso
from ontocore.compile import Context, tendency
from ontocore.forecast import model_of
from ontocore.onto import TC, Onto, Term, canon, n_coef

from test_core import _state


def test_pso_layers_pass_the_gates():
    o = pso.extend(Onto.v000())
    assert gate.check_graph(o) == []
    problems, notes = pso.check(o)
    assert problems == []
    # what the model honestly lacks is reported, not hidden
    assert "no boundary condition on surf_ground" in notes
    n = len(o.g)
    pso.extend(o)  # idempotent
    assert len(o.g) == n and len(o.terms()) == 19


def test_physics_and_information_do_not_mix():
    o = pso.extend(Onto.v000())
    o.g.add((TC.q_u, pso.RDF.type, pso.PSO.PhysicalProperty))  # a symbol is not the property it is about
    assert any("disjoint" in p for p in gate.check_graph(o, shacl=False))


def test_mechanisms_of_the_primitive_equations():
    o = pso.extend(Onto.v000())
    for t in o.terms():
        kind = {"advection": "horizontal_advection"}.get(t.kind, t.kind)
        assert pso.mechanism_of(o, t.eq, t.factors) == kind
        assert (TC[t.tid], TC.represents, TC["mech_" + kind]) in o.g
    assert pso.mechanism_of(o, "T", canon([("id", "rate", 1), ("anom", "T", 1)])) == "relaxation"
    assert pso.mechanism_of(o, "msl", canon([("id", "nu", 1), ("lap", "msl", 1)])) == "diffusion"


def test_llm_text_is_part_of_the_stored_graph():
    o = pso.extend(Onto.v000())
    g = Graph().parse(data=pso.llm_text(o, with_terms=False), format="turtle")
    missing = [t for t in g if t not in o.g]
    assert len(g) > 500 and missing == []
    full = Graph().parse(data=pso.llm_text(o) + pso.term_text(o, "u", o.terms("v")[0].factors), format="turtle")
    assert len([s for s in full.subjects(pso.RDF.type, TC.Term) if isinstance(s, BNode)]) == 20


def test_ontology_bindings_reproduce_the_compiler():
    g, x = _state()
    o = pso.extend(Onto.v000())
    Q = o.quantities()
    a, b = Context(g, Q, x), pso.PsoContext(o, g, x)
    for name in Q:
        ra, rb = np.asarray(a.quantity(name)), np.asarray(b.quantity(name))
        assert np.allclose(ra, rb, rtol=1e-6, atol=0), name
    m = model_of(o)
    G1, G2 = tendency(m, g, Q, x), pso.tendency(o, m, g, x)
    assert np.abs(G1 - G2).max() <= 1e-6 * np.abs(G1).max()


def test_physics_values_drive_the_implementation():
    g, x = _state()
    o = pso.extend(Onto.v000())
    f0 = pso.PsoContext(o, g, x).quantity("f")
    o.g.set((TC.prop_rotation, TC.value, Literal(2 * C.OMEGA, datatype=XSD.double)))
    pso.extend(o)  # an edited value survives
    assert np.allclose(pso.PsoContext(o, g, x).quantity("f"), 2 * f0)


def test_accepted_terms_teach_physical_relations():
    o = pso.extend(Onto.v000())
    assert pso.sync(o) == []
    f = canon([("id", "rate", 1), ("id", "T850", 1)])  # t2m coupled to the 850 hPa temperature
    o.add_term(Term("t2m", f, [0.1] * n_coef("t2m"), "Accepted", "learned", "test", 2))
    assert pso.sync(o) == []  # t2m ~ T is already known (thermodynamics)
    f = canon([("id", "inv_a_cosphi", 1), ("id", "u850", 1), ("ddlam", "t2m", 1)])  # advection by the 850 hPa wind
    assert pso.mechanism_of(o, "t2m", f) == "horizontal_advection"
    o.add_term(Term("t2m", f, [0.1] * n_coef("t2m"), "Accepted", "learned", "test", 2))
    assert pso.sync(o) == [("t2m", "u")]
    assert (TC.prop_t2m, TC.relatedByEvidence, TC.prop_u) in o.g
    assert gate.check_graph(o) == [] and pso.check(o)[0] == []
    t = [t for t in o.terms("t2m") if t.factors == f][0]
    t.status = "Retracted"
    o.add_term(t)
    assert pso.sync(o) == [] and (TC.prop_t2m, TC.relatedByEvidence, None) not in o.g
