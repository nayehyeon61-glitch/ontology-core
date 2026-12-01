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
    assert core.n_sub == 12 and core.start_hour == 0
    num["start_hour_utc"] = 18  # a transition that starts at 18 UTC and forecasts the mean of the four times
    dynamics.store(o, num)
    assert int(o.g.value(TC.trans_vorticity, TC.startsAtHourUTC)) == 18
    assert dynamics.core_of(o, g).start_hour == 18 and "tc:startsAtHourUTC 18" in dynamics._section(o)[1]
    del num["start_hour_utc"]
    dynamics.store(o, num)
    assert (TC.trans_vorticity, TC.startsAtHourUTC, None) not in o.g and dynamics.core_of(o, g).start_hour == 0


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


def test_processes_are_stored_as_individuals_and_the_model_comes_back():
    torch = pytest.importorskip("torch")
    from ontocore import processes as PR
    from ontocore import transition_learn as TL
    g, x = _state(B=2)
    lam, phi = np.deg2rad(g.lon_deg)[None, :], g.latr[:, None]
    orog = (1500.0 * np.exp(-((phi - 0.6) / 0.3) ** 2) * (1 + np.cos(lam - 1.0))).astype(np.float32)
    core = TL.Core(g, couple=0.4, processes=PR.PROCESSES, orog=orog)
    with torch.no_grad():
        core.oro.copy_(torch.tensor([0.2, 0.5, 0.9])), core.thermal.fill_(0.05), core.friction.fill_(0.15)
        core.log_nu.normal_(0, 0.3), core.region.normal_(0, 0.3), core.amp_moisture.normal_(0, 0.2)
        core.amp_memory.fill_(0.3), core.log_cool.normal_(0, 0.3), core.wave_speed.normal_(0, 0.5)
    o = _onto()
    assert competency.ask(o, "CQ22") == [] and "processes" not in dynamics.numbers(o)
    dynamics.store(o, core.describe())
    assert gate.check_graph(o) == [] and pso.check(o)[0] == [] and theory.check(o)[0] == []
    assert dynamics.check(o)[0] == [] and competency.check(o)[0] == []
    rows = {str(r[0]).split("#forc_")[1]: int(r[2]) for r in competency.ask(o, "CQ22")}
    assert rows == {n: len(PR.levels_of(n)) for n in PR.PROCESSES}
    forced = {str(r[1]).split("#")[1] for r in competency.ask(o, "CQ23")}
    assert forced == {"shape_orography", "prop_T", "prop_tcwv", "prop_t2m"}
    starts = {str(r[0]).split("#forc_")[1]: str(r[1]).split("#")[1] for r in competency.ask(o, "CQ26")}
    assert starts == {"memory": "trans_vorticity"}  # the correction of the start says which transition it corrects
    assert len(list(o.g.subjects(dynamics.RDF.type, TC.LatitudeBelt))) == len(PR.REGIONS)
    text = pso.llm_text(o, with_terms=False)
    assert "tc:forc_orography a tc:Forcing" in text and "tc:belt_tropics a tc:LatitudeBelt" in text
    assert [t for t in Graph().parse(data=text, format="turtle") if t not in o.g] == []
    back = dynamics.core_of(Onto(Graph().parse(data=o.g.serialize(format="turtle"), format="turtle")), g, orog=orog)
    assert back.processes == core.processes
    u, v = torch.as_tensor(x[:, C.lev("u")]), torch.as_tensor(x[:, C.lev("v")])
    zeta = core.polar(core.vorticity(u, v))
    zc = zeta[:1, None].repeat(1, 3, 1, 1, 1)
    src = torch.as_tensor(np.random.default_rng(0).normal(size=(1, 2, g.H, g.W)).astype(np.float32))
    with torch.no_grad():
        mem = core.day_error(zeta[:1] + 0.3 * torch.roll(zeta[:1], 5, -1), zeta[1:], zc[:, :2], src)
        a, b = core(zeta[1:], zc, [2], src=src, mem=mem)[2], back(zeta[1:], zc, [2], src=src, mem=mem)[2]
        assert float((a - core(zeta[1:], zc, [2], src=src)[2]).abs().max()) > 1e-4 * float(a.abs().max())
    assert float((a - b).abs().max()) < 2e-3 * float(a.abs().max())
    # a number without physical meaning is a problem of the layer
    bad = core.describe()
    bad["processes"]["friction"]["rate_per_day"] = [-0.2, 0.1]
    dynamics.store(o, bad)
    assert any("friction" in p for p in dynamics.check(o)[0])
    # taken back: a transition without processes holds none of their individuals
    dynamics.store(o, TL.Core(g, couple=0.4).describe())
    assert competency.ask(o, "CQ22") == [] and list(o.g.subjects(dynamics.RDF.type, TC.LatitudeBelt)) == []
    assert pso.check(o)[0] == [] and dynamics.check(o)[0] == []


def test_classes_of_layers_share_numbers_and_are_stored():
    torch = pytest.importorskip("torch")
    from ontocore import transition_learn as TL
    g, x = _state(B=2)
    plain = TL.Core(g, couple=0.4)
    with torch.no_grad():
        plain.raw_r.normal_(-2.0, 0.5), plain.raw_mu2.normal_(float(plain.raw_mu2[0]), 0.3)
    core = TL.Core(g, couple=0.4, layers=3)
    new = core.tie_from(plain.state_dict())
    assert set(new) == {"layer_edge", "lnp", "raw_mu2", "raw_r"} and core.raw_r.shape == (3,) and torch.equal(core.S, plain.S)
    m = core.layer_membership()
    assert m.shape == (C.NLEV, 3) and torch.allclose(m.sum(1), torch.ones(C.NLEV), atol=1e-6)
    u, v = torch.as_tensor(x[:, C.lev("u")]), torch.as_tensor(x[:, C.lev("v")])
    zeta = core.polar(core.vorticity(u, v))
    zc = zeta[:1, None].repeat(1, 2, 1, 1, 1)
    (core(zeta[1:], zc, [1])[1] ** 2).mean().backward()
    assert core.layer_edge.grad is not None and float(core.layer_edge.grad.abs().max()) > 0  # the boundary is learned
    core.hard = True
    d = core.describe()
    lc = d["layer_classes"]
    assert lc["members"] == [[50, 100], [200, 250, 300, 400, 500, 600, 700], [850, 925, 1000]]
    assert len(set(np.round(d["relaxation_time_days"], 6))) == 3  # the members carry the number of their class
    o = _onto()
    dynamics.store(o, d)
    assert gate.check_graph(o) == [] and pso.check(o)[0] == [] and theory.check(o)[0] == []
    assert dynamics.check(o)[0] == [] and competency.check(o)[0] == []
    rows = competency.ask(o, "CQ24")
    assert len(rows) == 3 and sorted(len(str(r[3]).split()) for r in rows) == [2, 3, 7]
    text = pso.llm_text(o, with_terms=False)
    assert "tc:LayerClass_2 a owl:Class" in text
    assert [t for t in Graph().parse(data=text, format="turtle") if t not in o.g] == []
    back = dynamics.core_of(Onto(Graph().parse(data=o.g.serialize(format="turtle"), format="turtle")), g)
    with torch.no_grad():
        a, b = core(zeta[1:], zc, [1])[1], back(zeta[1:], zc, [1])[1]
    assert float((a - b).abs().max()) < 2e-3 * float(a.abs().max())
    dynamics.store(o, plain.describe())  # numbers per level again: the classes are taken back
    assert competency.ask(o, "CQ24") == [] and dynamics.layer_classes(o) == [] and pso.check(o)[0] == []
