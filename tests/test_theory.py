import numpy as np
from rdflib import Graph

from ontocore import competency, contract as C, gate, pso, theory
from ontocore.compile import tendency
from ontocore.forecast import model_of
from ontocore.onto import Onto, canon

from test_core import _state


def _onto():
    return theory.extend(pso.extend(Onto.v000()))


def test_theory_layer_passes_every_gate():
    o = _onto()
    assert gate.check_graph(o) == [] and theory.check(o)[0] == []
    problems, notes = pso.check(o)
    # the two things the PSO version reported as open are closed: the ground has a condition, gravity is used
    assert problems == [] and notes == []
    assert len(o.terms()) == 33 and len(o.terms(status="Hypothesis")) == 13
    assert all(o.terms(eq) for eq in ("Phi", "t2m", "sp", "tcwv", "msl"))
    assert pso.sync(o) == []  # every coupling the book's terms use is a relation under a law, none is "learned"
    n = len(o.g)
    theory.extend(o)  # idempotent
    assert len(o.g) == n


def test_pso_ontology_is_untouched_by_the_layer():
    o = pso.extend(Onto.v000())
    assert not theory.is_theory(o) and len(o.terms()) == 19
    assert "no boundary condition on surf_ground" in pso.check(o)[1]
    assert pso.mechanism_of(o, "sp", canon([("id", "omega1000", 1)])) == "coupling"
    assert pso.mechanism_of(_onto(), "sp", canon([("id", "omega1000", 1)])) == "mass_convergence"


def test_hydrostatic_integral_and_inverse_laplacian():
    g, x = _state()
    T0 = np.full((1, C.NLEV, g.H, g.W), 250.0, np.float32)
    thick = g.hint(T0)  # isothermal air: thickness = R T ln(p_bottom / p), exact for the trapezoid in ln p
    assert np.allclose(thick[0, :, 0, 0], C.R_DRY * 250.0 * np.log(g.p[-1] / g.p), rtol=1e-5)
    col = g.column(np.ones_like(T0))  # mass of the column between the first and the last level per area
    assert np.allclose(col, (g.p[-1] - g.p[0]) / C.G0, rtol=1e-5)
    f = x[:, C.IDX["z500"]:C.IDX["z500"] + 1]
    back = g.ilap(g.lap(f))
    a, b = f - f.mean((-1, -2), keepdims=True), back - back.mean((-1, -2), keepdims=True)
    assert np.sqrt(((a - b) ** 2).mean() / (a ** 2).mean()) < 1e-3


def test_symbols_are_computed_from_the_ontology_records():
    g, x = _state()
    o = _onto()
    c = pso.PsoContext(o, g, x)
    for name in theory.SYMBOLS:
        v = c.quantity(name)
        assert np.isfinite(v).all() and v.shape[1] == (C.NLEV if o.quantities()[name].shape == "level" else 1), name
    T = c.quantity("T")
    assert np.allclose(c.quantity("theta")[:, -1], T[:, -1], rtol=1e-6)  # theta = T at the reference pressure
    assert np.allclose(c.quantity("absvort"), c.quantity("vort") + c.quantity("f"))
    # the gas constant of the physics layer reaches the hydrostatic operator
    h1 = c.factor("hint", "Tv")
    o.g.set((theory.TC.mat_gas_constant, theory.TC.value, pso._lit(2 * C.R_DRY)))
    h2 = pso.PsoContext(o, g, x).factor("hint", "Tv")
    assert np.allclose(h2, 2 * h1, rtol=1e-6)


def test_book_terms_compile_and_survive_a_round_trip(tmp_path):
    g, x = _state()
    o = _onto()
    G = tendency(model_of(o), g, o.quantities(), x, make_ctx=pso.context_factory(o))
    assert np.isfinite(G).all() and all(np.abs(G[:, C.IDX[ch]]).max() > 0 for ch in ("z500", "sp", "tcwv", "t2m"))
    o.save(tmp_path / "t.ttl")
    o2 = Onto.load(tmp_path / "t.ttl")
    assert theory.is_theory(o2) and len(o2.terms()) == 33 and len(theory.hypotheses(o2, "u")) == 4
    assert gate.check_graph(o2) == [] and competency.check(o2)[0] == []
    feats = theory.features(o2, "Phi")
    assert all(gate.check_hard(o2, "Phi", f) is None for f in feats)
    assert canon([("id", "f", 1), ("id", "psit", 1)]) in feats


def test_type_rules_of_the_layer():
    o = _onto()
    assert gate.check_hard(o, "Phi", canon([("hint", "Tadv", 1)])) is None
    assert gate.check_hard(o, "Phi", canon([("id", "rate", 1), ("hint", "u", 1)]))[0] == "type"
    assert gate.check_hard(o, "u", canon([("id", "inv_a", 1), ("ddphi", "agx", 1)]))[0] == "type"
    assert gate.check_hard(o, "t2m", canon([("id", "rate", 1), ("hint", "t2m", 1)]))[0] == "type"


def test_well_posedness_gate():
    o = _onto()
    diff = canon([("id", "nu", 1), ("lap", "T", 1)])
    assert theory.pde_type(o, "T", diff) == "parabolic"
    assert theory.structure_problem(o, "T", diff) is None
    assert "indefinite sign" in theory.structure_problem(o, "T", canon([("id", "u", 1), ("lap", "T", 1)]))
    ok = {"1": np.full(12, 0.02), "10": np.full(12, 0.01)}
    assert theory.coefficient_problem(o, "T", diff, ok) is None
    assert "backward" in theory.coefficient_problem(o, "T", diff, {"1": np.r_[np.full(11, 0.02), -0.02]})
    relax = canon([("id", "rate", 1), ("anom", "T", 1)])
    assert theory.coefficient_problem(o, "T", relax, {"1": np.full(12, -0.3), "10": np.full(12, -0.09)}) is None
    assert "amplifies" in theory.coefficient_problem(o, "T", relax, {"1": np.full(12, 0.1)})
    assert "amplifies" in theory.coefficient_problem(o, "T", relax, {"10": np.full(12, -0.25)})
    assert theory.violations(o) == []
    assert 10 < theory.courant(o) < 20  # one-day steps cannot be iterated on this mesh


def test_text_for_the_llm_is_part_of_the_stored_graph():
    o = _onto()
    text = pso.llm_text(o, with_terms=False)
    g = Graph().parse(data=text, format="turtle")
    assert [t for t in g if t not in o.g] == []
    for word in ("tc:pdeType", "tc:statedIn", "Satoh eq. 3.3.43", "tc:op_hint", "tc:bc_ground", "tc:q_psit"):
        assert word in text, word
    assert "tc:represents tc:mech_hydrostatic_adjustment" in pso.term_text(o, "Phi", [("hint", "Tadv", 1)])


def test_competency_questions_are_answered():
    o = _onto()
    problems, answers = competency.check(o)
    assert problems == [] and len(answers) == sum(q[0] != "dynamics" for q in competency.QUESTIONS.values())
    assert answers["CQ04"] == 33 and answers["CQ05"] == 2 and answers["CQ11"] == 46
    p2, a2 = competency.check(pso.extend(Onto.v000()))
    assert p2 == [] and "CQ09" not in a2
    # a version that lost the implementation record of a symbol no longer answers its question
    o.g.remove((theory.TC.q_omega, theory.TC.implementedBy, None))
    assert any(p.startswith("CQ02") for p in competency.check(o)[0])
