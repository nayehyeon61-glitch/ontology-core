import numpy as np

from ontocore import contract as C, gate, learn, propose
from ontocore.compile import Context, tendency
from ontocore.forecast import model_of
from ontocore.grid import Grid
from ontocore.onto import Onto, Term, canon, n_coef


def _state(B=2, H=32, W=64, seed=0):
    r = np.random.default_rng(seed)
    lat = np.linspace(-87.1875, 87.1875, H)
    lon = np.arange(W) * 360.0 / W
    g = Grid(lat, lon)
    lam, phi = np.deg2rad(lon)[None, :], np.deg2rad(lat)[:, None]
    x = np.zeros((B, C.NCH, H, W), np.float32)
    base = {"z": 5e4, "q": 3e-3, "t": 260.0, "u": 10.0, "v": 0.0, "t2m": 280.0, "sp": 1e5, "tcwv": 20.0, "msl": 1e5}
    amp = {"z": 2e3, "q": 1e-3, "t": 10.0, "u": 10.0, "v": 8.0, "t2m": 10.0, "sp": 1e3, "tcwv": 5.0, "msl": 1e3}
    for i, ch in enumerate(C.CHANNELS):
        v, _ = C.var_of(ch)
        a, b, k = r.normal(size=3)
        x[:, i] = base[v] + amp[v] * (a * np.sin(2 * lam + k) * np.cos(phi) ** 2 + b * np.cos(3 * lam) * np.sin(2 * phi))
    return g, x


def test_v000_passes_the_gate():
    o = Onto.v000()
    assert gate.check_graph(o) == []
    assert len(o.terms()) == 19


def test_compiled_ontology_equals_the_primitive_equations():
    """G_O(x) compiled from v000 = eqs. (1)-(5) of the tendency-core paper written out by hand."""
    g, x = _state()
    o = Onto.v000()
    G = tendency(model_of(o), g, o.quantities(), x)
    u, v, T, q, Phi = (x[:, C.lev(k)] for k in ("u", "v", "t", "q", "z"))
    om = g.omega(u, v)
    A, Bm, tan, f = g.inv_a_cosphi, g.inv_a, g.tanphi_over_a, g.f
    pf = g.polar_filter

    def adv(X):
        return -A * u * g.ddlam(X) - Bm * v * g.ddphi(X) - om * g.ddp(X)
    Gu = adv(u) + (f + tan * u) * v - A * g.ddlam(Phi)
    Gv = adv(v) - (f + tan * u) * u - Bm * g.ddphi(Phi)
    GT = adv(T) + C.R_DRY / C.CP_DRY * T * (1 + C.VIRT * q) * om / g.p3
    Gq = adv(q)
    for name, ref in (("u", Gu), ("v", Gv), ("t", GT), ("q", Gq)):
        got = G[:, C.lev(name)]
        assert np.abs(got - pf(ref)).max() <= 2e-4 * np.abs(ref).max(), name
    assert not G[:, C.lev("z")].any() and not G[:, C.IDX["t2m"]].any()  # empty equations: persistence


def test_hard_gate():
    o = Onto.v000()
    ok = canon([("id", "f", 1), ("id", "v", 1)])
    assert gate.check_hard(o, "u", ok) is None
    assert gate.check_hard(o, "v", ok)[0] == "parity"            # f v is even, dv/dt is odd
    assert gate.check_hard(o, "T", ok)[0] == "dimension"
    assert gate.check_hard(o, "u", canon([("ddp", "sp", 1), ("id", "u", 1)]))[0] == "type"
    assert gate.check_hard(o, "sp", canon([("id", "omega", 1)]))[0] == "type"   # level field in a surface equation
    assert gate.check_hard(o, "sp", canon([("id", "omega1000", 1)])) is None


def test_pool_is_small_and_valid():
    o = Onto.v000()
    cands, stats = propose.pool(o, "q")
    assert stats["raw"] > 50 * stats["parity"] and len(cands) == stats["parity"] - len(o.terms("q"))
    assert all(gate.check_hard(o, "q", f) is None for f in cands)


def test_round_trip_and_retraction(tmp_path):
    o = Onto.v000()
    t = o.terms("q")[0]
    t.status = "Retracted"
    o.add_term(t)
    o.add_term(Term("sp", canon([("id", "omega1000", 1)]), [0.5], "Accepted", "learned", "test", 2, 0.1))
    assert gate.check_graph(o) == []
    p = tmp_path / "v.ttl"
    o.save(str(p), "v001")
    o2 = Onto.load(str(p))
    assert len(o2.terms("q")) == 2 and len(o2.terms("q", status="Retracted")) == 1
    assert o2.terms("sp")[0].coef == [0.5] and n_coef("sp") == 1


def test_fit_recovers_coefficients():
    r = np.random.default_rng(0)
    X = r.normal(size=(3, 5000))
    y = 2.0 * X[0] - 0.5 * X[2] + 0.01 * r.normal(size=5000)
    M = np.vstack([X, y])
    G = (M @ M.T / 5000)[None]
    c = learn.fit(G, [0, 1, 2], 3)
    assert np.allclose(c[0], [2.0, 0.0, -0.5], atol=0.01)
    acc, _ = learn.select(G, G, [], [0, 1, 2], 0.002, [3])
    assert sorted(acc) == [0, 2]
