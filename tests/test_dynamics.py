import numpy as np
import pytest
from rdflib import Graph

from ontocore import competency, contract as C, dynamics, gate, pso, theory
from ontocore.onto import TC, Onto

from test_core import _state


def _onto():
    return dynamics.extend(theory.extend(pso.extend(Onto.v000())))


def test_dynamics_layer_passes_every_gate():
    o = _onto()
    assert dynamics.is_dynamic(o) and not dynamics.is_dynamic(theory.extend(pso.extend(Onto.v000())))
    assert gate.check_graph(o) == [] and theory.check(o)[0] == [] and pso.check(o)[0] == []
    problems, notes = dynamics.check(o)
    assert problems == [] and any("initial" in n for n in notes)
    n = len(o.g)
    dynamics.extend(o)  # idempotent
    assert len(o.g) == n
    # the terms of the equations are untouched by the layer
    assert len(o.terms()) == 33


def test_step_that_cannot_be_repeated_is_a_problem():
    o = dynamics.extend(theory.extend(pso.extend(Onto.v000())), n_sub=4)  # six-hour substep: Courant number 3.4
    assert any("too long" in p for p in dynamics.check(o)[0])
    assert any(p.startswith("CQ16") for p in competency.check(o)[0])


def test_learned_numbers_are_stored_and_read_back():
    o = _onto()
    L = len(dynamics.LEVELS)
    S = np.eye(L) * 0.9
    S[6, 5], S[6, 7], S[6, 0] = 0.3, 0.2, 0.01  # 500 hPa is also carried by the flow of 400 and 600 hPa
    num = {"levels_hPa": C.LEVELS_HPA, "deformation_length_km": list(np.linspace(900, 2500, L)),
           "relaxation_time_days": list(np.linspace(5, 40, L)), "steering": S.tolist()}
    dynamics.store(o, num, handover={"z": {"1": [1.0] * L}})
    back = dynamics.numbers(o)
    assert np.allclose(back["steering"], S, atol=1e-4)
    assert np.allclose(back["deformation_length_km"], num["deformation_length_km"], rtol=1e-4)
    assert np.allclose(back["relaxation_time_days"], num["relaxation_time_days"], rtol=1e-4)
    carriers = sorted(int(r[0]) for r in competency.ask(o, "CQ18"))
    assert carriers == [400, 500, 600]  # the weight 0.01 is below the threshold: no relation
    assert dynamics.check(o) == ([], ["each level is moved on its own law: no divergence, no heating; q, tcwv are "
                                      "not reached"])
    assert gate.check_graph(o) == [] and competency.check(o)[0] == []
    # the graph survives a round trip through Turtle with its numbers
    o2 = Onto(Graph().parse(data=o.g.serialize(format="turtle"), format="turtle"))
    assert dynamics.numbers(o2) == back


def test_text_for_the_model_holds_the_dynamics():
    o = _onto()
    text = pso.llm_text(o, with_terms=False)
    g = Graph().parse(data=text, format="turtle")
    assert [t for t in g if t not in o.g] == []
    for word in ("tc:Transition", "tc:moves tc:prop_psi", "tc:BalanceRelation", "tc:steers", "Satoh eq. 20.2.41",
                 "tc:deformationLengthKm", "tc:toProperty tc:prop_T"):
        assert word in text, word
    assert "tc:Transition" not in pso.llm_text(theory.extend(pso.extend(Onto.v000())))


def test_model_is_built_from_the_graph():
    torch = pytest.importorskip("torch")
    g, _ = _state()
    o = _onto()
    L = len(dynamics.LEVELS)
    S = np.eye(L, dtype=np.float32)
    S[6, 5] = 0.25
    num = {"levels_hPa": C.LEVELS_HPA, "deformation_length_km": list(np.linspace(900, 2500, L)),
           "relaxation_time_days": list(np.linspace(5, 40, L)), "steering": S.tolist()}
    dynamics.store(o, num)
    core = dynamics.core_of(o, g)
    d = core.describe()
    assert np.allclose(d["steering"], S, atol=1e-4)
    assert np.allclose(d["deformation_length_km"], num["deformation_length_km"], rtol=1e-3)
    assert np.allclose(d["relaxation_time_days"], num["relaxation_time_days"], rtol=1e-3)
    assert core.n_sub == 12


def test_coupling_between_levels_is_stored_and_rebuilt():
    torch = pytest.importorskip("torch")
    from ontocore import transition_learn as TL
    g, _ = _state()
    core = TL.Core(g, couple=0.4)
    with torch.no_grad():
        core.raw_k[3] = -8.0  # one pair of levels practically not coupled
    o = _onto()
    assert competency.ask(o, "CQ21") == []
    dynamics.store(o, core.describe())
    pairs = sorted((int(r[0]), int(r[1])) for r in competency.ask(o, "CQ21"))
    assert len(pairs) == C.NLEV - 2 and (250, 300) not in pairs and (500, 600) in pairs
    assert gate.check_graph(o) == [] and competency.check(o)[0] == [] and dynamics.check(o)[0] == []
    assert pso.check(o)[0] == []  # a transition follows one law: with coupling it is the potential-vorticity law
    assert [str(x).split("#")[-1] for x in o.g.objects(dynamics.TC.trans_vorticity, dynamics.TC.followsLaw)] \
        == ["law_potential_vorticity"]
    text = pso.llm_text(o, with_terms=False)
    assert "tc:coupledByStretching" in text and "Satoh eq. 3.2.32" in text
    assert [t for t in Graph().parse(data=text, format="turtle") if t not in o.g] == []
    back = dynamics.core_of(Onto(Graph().parse(data=o.g.serialize(format="turtle"), format="turtle")), g)
    a, b = core.describe(), back.describe()
    assert np.allclose(a["stretching_factor"], b["stretching_factor"], rtol=2e-3, atol=1e-5)
    assert np.allclose(a["mode_deformation_km"], b["mode_deformation_km"], rtol=1e-2)
    dynamics.store(o, TL.Core(g).describe())  # a transition without coupling again: the relations are taken back
    assert competency.ask(o, "CQ21") == [] and "stretching_factor" not in dynamics.numbers(o)
    assert pso.check(o)[0] == []
