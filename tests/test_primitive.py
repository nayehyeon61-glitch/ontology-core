import numpy as np
import pytest

from ontocore import contract as C

from test_core import _state

torch = pytest.importorskip("torch")
from ontocore import primitive as PE  # noqa: E402


def _model(g, **kw):
    sp = np.full((g.H, g.W), 9.5e4)  # the two lowest levels are below the ground
    return PE.Primitive(g, n_sub=48, nu4=3.0e17, surface_pa=sp, **kw)


def _start(x, seed=1, scale=0.01):
    """A climatology from the first state and a start that differs from it by a small smooth anomaly."""
    Xc = PE.state_of(x[:1])
    Xa = PE.state_of(x[1:2])
    X0 = tuple(c + scale * (a - a.mean((-2, -1), keepdim=True)) for c, a in zip(Xc, Xa))
    return Xc, X0


def test_the_climatology_is_a_solution_and_the_terms_have_gradients():
    g, x = _state(B=2)
    m = _model(g)
    Xc, X0 = _start(x)
    with torch.no_grad():
        out = m(Xc, [Xc, Xc, Xc], [1, 2])
    for a, b in zip(out[2], Xc):
        assert float((a - b).abs().max()) == 0.0
    out = m(X0, [Xc, Xc], [1])
    assert all(torch.isfinite(z).all() for z in out[1])
    loss = sum(((a - b) ** 2).mean() / ((x0 - b) ** 2).mean().clamp_min(1e-12)
               for a, b, x0 in zip(out[1], Xc, X0))
    loss.backward()
    for eq, p in m.factor.items():
        assert p.grad is not None and torch.isfinite(p.grad).all(), eq
        assert float(p.grad.abs().max()) > 0, eq
    assert m.raw_r.grad is not None and float(m.raw_r.grad.abs().max()) > 0
    d = m.describe()
    assert d["factors"]["T"]["adiabatic"] == [1.0] * len(C.LEVELS_HPA)
    assert np.allclose(d["return_time_days"]["u"], 30.0, rtol=1e-3)


def test_below_ground_and_caps_return_to_the_climatology():
    g, x = _state(B=2)
    m = _model(g)
    Xc, X0 = _start(x, scale=0.1)
    with torch.no_grad():
        out = m(X0, [Xc, Xc, Xc], [2])[2]
    below = (m.above == 0).expand_as(out[0])
    a0, a2 = (X0[2] - Xc[2])[below], (out[2] - Xc[2])[below]
    # two days at a return time of half a day: e^-4 of the anomaly is left
    assert float(a2.abs().max()) < 0.05 * float(a0.abs().max())


def test_start_at_18_utc_forecasts_the_mean_of_the_four_times_of_a_day():
    g, x = _state(B=2)
    m0, m18 = _model(g), _model(g, start_hour=18)
    m18.load_state_dict(m0.state_dict())
    Xc, X0 = _start(x)
    with torch.no_grad():
        p18 = m18(X0, [Xc, Xc], [1])[1]
        h, X, quarters = C.DAY / m0.n_sub, X0, []
        Nc = m0.terms(Xc)
        dXc = [torch.zeros_like(z) for z in Xc]
        for s in range(m0.n_sub):
            X = m0.substep(h, Xc, Nc, dXc, *X)
            if (s + 1) % (m0.n_sub // 4) == 0:
                quarters.append(X)
        by_hand = [torch.stack(z).mean(0) for z in zip(*quarters)]
    assert len(quarters) == 4
    for a, b in zip(p18, by_hand):
        assert float((a - b).abs().max()) <= 1e-6 * float(b.abs().max())
    assert m18.describe()["start_hour_utc"] == 18


def test_channels_of_the_forecast():
    g, x = _state(B=2)
    m = _model(g)
    X = PE.state_of(x)
    ch = PE.channels_of(m, X)
    assert torch.equal(ch[:, C.lev("u")], X[0]) and torch.equal(ch[:, C.IDX["t2m"]], X[2][:, -1])
    assert torch.allclose(ch[:, C.IDX["z1000"]], X[4][:, 0])
    # the thickness 1000 to 500 hPa of a column at 260 K, dry: R T ln 2
    T = torch.full_like(X[2], 260.0)
    phi = m.thickness(T, torch.zeros_like(X[3])) + X[4]
    i5, i10 = C.LEVELS_HPA.index(500), C.LEVELS_HPA.index(1000)
    exact = C.R_DRY * 260.0 * np.log(2.0)
    assert float((phi[:, i5] - phi[:, i10] - exact).abs().max()) < 1e-3 * exact


def test_the_ontology_holds_the_primitive_transition_and_gives_it_back():
    from types import SimpleNamespace

    from rdflib import Graph

    from ontocore import competency, dynamics, gate, pso, theory
    from ontocore.onto import TC, Onto
    g, x = _state(B=2)
    clim = np.zeros((1, C.NCH, g.H, g.W), np.float32)
    clim[:, C.IDX["sp"]] = 9.5e4
    data = SimpleNamespace(grid=g, _clim=clim)
    m = _model(g, start_hour=18)
    with torch.no_grad():
        for p in m.factor.values():
            p.mul_(torch.linspace(0.5, 1.5, p.shape[-1]))
        m.mass.fill_(0.9)
        m.raw_r.add_(0.3)
    o = dynamics.extend(theory.extend(pso.extend(Onto.v000())))
    assert not dynamics.is_primitive(o) and dynamics.check_primitive(o) == []
    dynamics.store_primitive(o, m.describe())
    assert dynamics.is_primitive(o) and dynamics.check_primitive(o) == []
    assert gate.check_graph(o) == [] and pso.check(o)[0] == [] and dynamics.check(o)[0] == []
    assert competency.check(o)[0] == []
    assert len(list(o.g.objects(TC.trans_primitive, TC.integratesTerm))) == sum(len(t) for t in PE.TERMS.values())
    o2 = Onto(Graph().parse(data=o.g.serialize(format="turtle"), format="turtle"))
    back = dynamics.primitive_numbers(o2)
    want = m.describe()
    for eq in PE.TERMS:
        for name in PE.TERMS[eq]:
            assert np.allclose(back["factors"][eq][name], want["factors"][eq][name], rtol=1e-3)
    assert back["start_hour_utc"] == 18 and np.isclose(back["mass"], 0.9)
    m2 = dynamics.primitive_of(o2, data)
    Xc, X0 = _start(x)
    with torch.no_grad():
        a, b = m(X0, [Xc, Xc], [1])[1], m2(X0, [Xc, Xc], [1])[1]
    for u, w in zip(a, b):
        assert float((u - w).abs().max()) <= 1e-3 * float(u.abs().max())
    text = pso.llm_text(o, with_terms=False)
    assert "tc:integratesTerm" in text and "tc:factorByLevel" in text
    assert [t for t in Graph().parse(data=text, format="turtle") if t not in o.g] == []
