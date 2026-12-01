import numpy as np
import pytest

from ontocore import contract as C
from ontocore import transition as T

from test_core import _state


def _fields(g, seed=0):
    r = np.random.default_rng(seed)
    lam, phi = g.lonr[None, :] if hasattr(g, "lonr") else np.deg2rad(g.lon_deg)[None, :], g.latr[:, None]
    a = (np.sin(2 * lam + 0.3) * np.cos(phi) ** 2 + 0.5 * np.cos(3 * lam) * np.sin(2 * phi) * np.cos(phi)).astype(np.float32)
    b = (np.cos(lam) * np.cos(phi) ** 3 + 0.3 * np.sin(4 * lam + 1.0) * np.cos(phi) ** 4).astype(np.float32)
    return a + 0 * r.normal(), b


def test_laplacian_and_its_inverse():
    g, _ = _state()
    s = T.Sphere(g)
    a, _ = _fields(g)
    w = g.w / g.w.mean()
    y = s.inverse(s.lap(a))
    assert np.abs((y - a) - ((y - a) * w).mean()).max() < 1e-3 * np.abs(a).max()
    assert abs((s.lap(a) * w).mean()) < 1e-6 * np.abs(s.lap(a)).max()  # flux form: no source of the mean
    # a spherical harmonic of degree 1 is an eigenfunction with eigenvalue -2 / a^2
    y11 = (np.cos(g.latr)[:, None] * np.cos(np.deg2rad(g.lon_deg))[None, :]).astype(np.float32)
    mid = slice(4, -4)
    assert np.abs(s.lap(y11)[mid] * C.A_EARTH ** 2 / -2 - y11[mid]).max() < 0.03
    z = s.inverse(a, mu2=1.0 / 1.0e6 ** 2)  # with a deformation length the operator has no null space
    assert np.abs(s.lap(z) - z / 1.0e6 ** 2 - a).max() < 1e-3 * np.abs(a).max()


def test_arakawa_jacobian_conserves():
    g, _ = _state()
    s = T.Sphere(g)
    a, b = _fields(g)
    J, w = s.jacobian(a, b), g.w / g.w.mean()
    scale = np.abs(J).max()
    assert abs((J * w).mean()) < 1e-5 * scale                    # the mean of what is carried
    assert abs((J * a * w).mean()) < 1e-4 * scale * np.abs(a).max()   # energy
    assert abs((J * b * w).mean()) < 1e-4 * scale * np.abs(b).max()   # enstrophy
    assert np.abs(J + s.jacobian(b, a)).max() < 1e-5 * scale
    assert np.abs(s.jacobian(a, a)).max() < 1e-5 * scale
    # solid-body rotation carries a pattern along the latitude circles: J(psi, b) = omega db/dlam
    om = 1.0e-5
    psi = (-C.A_EARTH ** 2 * om * np.sin(g.latr)[:, None] * np.ones((1, g.W))).astype(np.float32)
    lam = np.deg2rad(g.lon_deg)[None, :]
    bb = (np.cos(g.latr)[:, None] ** 2 * np.sin(2 * lam)).astype(np.float32)
    exact = om * 2 * np.cos(g.latr)[:, None] ** 2 * np.cos(2 * lam)
    assert np.abs(s.jacobian(psi, bb) - exact)[3:-3].max() < 0.05 * np.abs(exact).max()


def test_transition_can_be_iterated_and_handed_over():
    g, x = _state()
    v = T.Vorticity(g, mu_km=1000.0)
    assert v.courant() < 1.0
    d = v.advance(x[:, C.lev("u")], x[:, C.lev("v")], leads=(1, 3, 5))
    assert sorted(d) == [1, 3, 5] and all(np.isfinite(d[L]).all() for L in d)
    s = v.s
    psi0 = s.inverse(g.polar_filter(s.vorticity(x[:, C.lev("u")], x[:, C.lev("v")]).astype(np.float32)))
    gx, gy = s.grad(psi0)
    e0 = ((gx ** 2 + gy ** 2) * g.w).mean()
    gx, gy = s.grad(psi0 + d[5])
    assert ((gx ** 2 + gy ** 2) * g.w).mean() < 1.05 * e0  # five days of transport do not create energy
    inc = T.increments(g, d[1], s)
    assert inc.shape == x.shape and np.isfinite(inc).all()
    assert np.all(inc[:, C.lev("q")] == 0) and np.all(inc[:, C.IDX["tcwv"]] == 0)  # not reached by the transition
    du, dv, dphi, dT = T.handover(g, d[1], s)
    # geostrophic balance of the handed-over change in middle latitudes: f dv = dPhi/dx / (a cos phi)
    px, _ = s.grad(dphi)
    band = (np.abs(g.lat_deg) > 30) & (np.abs(g.lat_deg) < 65)
    num = np.abs(s.f * dv - px)[:, :, band].mean()
    assert num < 0.35 * np.abs(px)[:, :, band].mean()


def test_learnable_core_leaves_the_climatology_alone_and_has_gradients():
    torch = pytest.importorskip("torch")
    from ontocore import transition_learn as TL
    g, x = _state(B=3)
    core = TL.Core(g)
    u, v = torch.as_tensor(x[:, C.lev("u")]), torch.as_tensor(x[:, C.lev("v")])
    zeta = core.polar(core.vorticity(u, v))
    zc = zeta[:1, None].repeat(1, 3, 1, 1, 1)  # a climatology that does not change over two days
    with torch.no_grad():
        psi = core(zeta[:1], zc, [1, 2])
        psi_c = core.inverse(zeta[:1])
    assert float((psi[2] - psi_c).abs().max()) < 1e-3 * float(psi_c.abs().max())  # the climatology is a solution
    out = core(zeta[1:2], zc, [1, 2])
    loss = sum((out[L] ** 2).mean() for L in out) / float((psi_c ** 2).mean())
    loss.backward()
    for p in (core.S, core.raw_mu2, core.raw_r):
        assert p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max()) > 0
    d = core.describe()
    assert np.allclose(d["deformation_length_km"], 2000.0, rtol=1e-3) and np.allclose(d["relaxation_time_days"], 30.0, rtol=1e-3)


def test_coupling_between_levels_inverts_and_reduces_to_separate_levels():
    torch = pytest.importorskip("torch")
    from ontocore import transition_learn as TL
    g, x = _state(B=2)
    u, v = torch.as_tensor(x[:, C.lev("u")]), torch.as_tensor(x[:, C.lev("v")])
    stab = TL.stability(TL.standard_temperature())
    assert stab.shape == (C.NLEV - 1,) and np.all(stab > 0) and 1e-6 < stab[6] < 5e-6  # 500-600 hPa
    core = TL.Core(g, couple=0.5)
    zeta = core.polar(core.vorticity(u, v))
    with torch.no_grad():
        mu2 = core.mu2()
        G, mode_mu2, E = core.vertical(mu2)
        assert float(G.sum(1).abs().max()) < 1e-6 * float(G.abs().max())  # a flow without shear is not stretched
        assert float(mode_mu2.min()) >= 0 and np.allclose((E @ E.T).numpy(), np.eye(C.NLEV), atol=1e-5)
        psi = core.inverse(zeta)
        q = core.q_of(zeta, psi, mu2, G)
        back = core.psi_of(q, mu2, G, mode_mu2, E)
        assert float((back - psi).abs().max()) < 2e-3 * float(psi.abs().max())
        # a coupling factor near zero gives the forecast of separate levels
        weak, plain = TL.Core(g, couple=1e-6), TL.Core(g)
        zc = zeta[:1, None].repeat(1, 2, 1, 1, 1)
        a, b = weak(zeta[1:], zc, [1])[1], plain(zeta[1:], zc, [1])[1]
        assert float((a - b).abs().max()) < 1e-3 * float(b.abs().max())
    zc = zeta[:1, None].repeat(1, 2, 1, 1, 1)
    out = core(zeta[1:], zc, [1])[1]
    (out ** 2).mean().backward()
    assert core.raw_k.grad is not None and torch.isfinite(core.raw_k.grad).all() and float(core.raw_k.grad.abs().max()) > 0
    assert "stretching_factor" in core.describe() and len(core.describe()["mode_deformation_km"]) == C.NLEV


def test_processes_start_without_effect_have_gradients_and_keep_the_climatology():
    torch = pytest.importorskip("torch")
    from ontocore import transition_learn as TL
    g, x = _state(B=3)
    u, v = torch.as_tensor(x[:, C.lev("u")]), torch.as_tensor(x[:, C.lev("v")])
    lam, phi = np.deg2rad(g.lon_deg)[None, :], g.latr[:, None]
    orog = (1500.0 * np.exp(-((phi - 0.6) / 0.3) ** 2) * (1 + np.cos(lam - 1.0))).astype(np.float32)
    plain = TL.Core(g, couple=0.4)
    full = TL.Core(g, couple=0.4, processes=TL.PROCESSES, orog=orog)
    assert full.processes == TL.PROCESSES and full.sources == ["moisture", "surface"]
    m = TL.memberships(g.lat_deg)
    assert m.shape == (len(TL.REGIONS), g.H) and np.allclose(m.sum(0), 1.0) and m[2, g.H // 2] > 0.9
    zeta = plain.polar(plain.vorticity(u, v))
    zc = zeta[:1, None].repeat(1, 3, 1, 1, 1)
    src = torch.as_tensor(np.random.default_rng(0).normal(size=(1, 2, g.H, g.W)).astype(np.float32))
    with torch.no_grad():
        a, b = plain(zeta[1:2], zc, [2])[2], full(zeta[1:2], zc, [2], src=src)[2]
        assert float((a - b).abs().max()) < 1e-5 * float(a.abs().max())  # every process starts at no effect
    with torch.no_grad():  # what the process memory reads: the error of the forecast for day 1 that started on day 0
        before = zeta[:1] + 0.3 * torch.roll(zeta[:1], 5, -1)  # a day before that is not the climatology
        mem = full.day_error(before, zeta[1:2], zc[:, :2], src)
        same = full.day_error(zeta[:1], zeta[:1], zc[:, :2], 0 * src)  # the climatology is forecast without error
        assert mem.shape == zeta[1:2].shape and float(mem.abs().max()) > 0
        assert float(same.abs().max()) < 1e-3 * float(mem.abs().max())
        b = full(zeta[1:2], zc, [2], src=src, mem=mem)[2]
        assert float((a - b).abs().max()) < 1e-5 * float(a.abs().max())
    out = full(zeta[1:2], zc, [1, 2], src=src, mem=mem)
    (sum((out[L] ** 2).mean() for L in out) / float((a ** 2).mean())).backward()
    grads = {k: p.grad for k, p in full.named_parameters() if k in ("oro", "thermal", "friction", "log_nu", "region",
                                                                     "amp_moisture", "amp_surface", "amp_memory",
                                                                     "log_cool", "wave_speed")}
    assert len(grads) == 10
    for k, gr in grads.items():
        assert gr is not None and torch.isfinite(gr).all() and float(gr.abs().max()) > 0, k
    with torch.no_grad():  # numbers away from zero: the forecast changes, the climatology stays a solution
        full.oro.fill_(0.5), full.thermal.fill_(0.1), full.friction.fill_(0.2), full.log_nu.fill_(0.5)
        full.region.normal_(0, 0.3), full.amp_moisture.fill_(0.3)
        full.amp_memory.fill_(0.4), full.log_cool.fill_(-0.5), full.wave_speed.normal_(0, 0.3)
        c = full(zeta[1:2], zc, [2], src=src, mem=mem)[2]
        assert float((c - a).abs().max()) > 1e-3 * float(a.abs().max())
        without = full(zeta[1:2], zc, [2], src=src)[2]  # the correction alone changes the forecast
        assert float((c - without).abs().max()) > 1e-4 * float(a.abs().max())
        psi_c = full.inverse(zeta[:1])
        still = full(zeta[:1], zc, [2], src=0 * src)[2]
        assert float((still - psi_c).abs().max()) < 1e-3 * float(psi_c.abs().max())
    d = full.describe()["processes"]
    assert set(d) == set(TL.PROCESSES) and d["orography"]["levels_hPa"] == [850, 925, 1000]
    again = TL.Core(g, couple=0.4, processes=TL.PROCESSES, orog=orog)
    again.load_state_dict(plain.state_dict(), strict=False)
    again.set_processes(d)
    with torch.no_grad():
        e = again(zeta[1:2], zc, [2], src=src, mem=mem)[2]
    assert float((e - c).abs().max()) < 1e-4 * float(c.abs().max())


def test_waves_of_a_band_move_at_their_own_speed_and_cooling_keeps_the_thickness_from_growing():
    torch = pytest.importorskip("torch")
    from ontocore import processes as PR
    from ontocore import transition_learn as TL
    g, _ = _state(B=1)
    core = TL.Core(g, couple=0.4, processes=("waves", "cooling"))
    lam = torch.as_tensor(np.deg2rad(g.lon_deg), dtype=torch.float32)[None, None, None, :]
    shape = torch.as_tensor(np.cos(g.latr) ** 2, dtype=torch.float32)[None, None, :, None]
    zero = torch.zeros(1, C.NLEV, g.H, g.W)
    with torch.no_grad():
        mu2, rate = core.mu2(), core.rate()
        G, mode_mu2, E = core.vertical(mu2)

        def tend(q):
            return core.tendency(q, mu2, rate, zero, zero, zero, zero, G, mode_mu2, E, stc=zero)
        speed = 20.0  # degrees per day, eastward, for the planetary band only
        for k, moved in ((2, True), (5, False)):
            q = 1e-5 * shape * torch.cos(k * lam).expand(1, C.NLEV, g.H, g.W)
            core.wave_speed.zero_()
            t0 = tend(q)
            core.wave_speed[:, 0] = speed / TL.WAVE_UNIT
            diff = tend(q) - t0
            want = core.polar(np.deg2rad(speed) / C.DAY * k * 1e-5 * shape * torch.sin(k * lam).expand_as(q))
            if moved:  # - c dq/d(longitude): the pattern is carried to the east
                assert float((diff - want).abs().max()) < 1e-3 * float(want.abs().max())
            else:  # a wave outside the band is not touched
                assert float(diff.abs().max()) < 1e-6 * float(want.abs().max())
        core.wave_speed.zero_()
        # cooling: the return of the thickness is the return of the level times a factor that stays positive
        q = 1e-5 * shape * torch.cos(2 * lam).expand(1, C.NLEV, g.H, g.W) * torch.linspace(-1, 1, C.NLEV)[None, :, None, None]
        t0 = tend(q)
        core.log_cool.fill_(-30.0)  # the smallest factor there can be: the thickness is not damped at all any more
        st = torch.einsum("lm,bmhw->blhw", G, core.psi_of(q, mu2, G, mode_mu2, E))
        diff = tend(q) - t0
        want = core.polar(rate[None, :, None, None] * st)
        assert float((diff - want).abs().max()) < 1e-3 * float(want.abs().max())
        assert min(core.describe_processes()["cooling"]["factor"]) >= 0
        assert PR.signs({"cooling": {"factor": [0.5] * C.NLEV}}) == [] and PR.signs({"cooling": {"factor": [0.0]}}) != []
    d = core.describe_processes()
    assert d["waves"]["bands"] == [[1, 3], [4, 7]] and np.asarray(d["waves"]["speed_deg_per_day"]).shape == (C.NLEV, 2)


def test_start_at_18_utc_forecasts_the_mean_of_the_four_times_of_a_day():
    torch = pytest.importorskip("torch")
    from ontocore import transition_learn as TL
    g, x = _state(B=2)
    core0, core18 = TL.Core(g), TL.Core(g, start_hour=18)
    core18.load_state_dict(core0.state_dict())
    u, v = torch.as_tensor(x[:, C.lev("u")]), torch.as_tensor(x[:, C.lev("v")])
    zeta = core0.polar(core0.vorticity(u, v))
    zc = zeta[1:2, None].repeat(1, 3, 1, 1, 1)
    with torch.no_grad():
        p0, p18 = core0(zeta[:1], zc, [1, 2]), core18(zeta[:1], zc, [1, 2])
        # by hand: the states after 6, 12, 18 and 24 hours of the second day, averaged
        mu2, rate = core0.mu2(), core0.rate()
        G, mode_mu2, E = core0.vertical(mu2)
        z = core0.polar(zeta[:1])
        q = core0.q_of(z, core0.inverse(z), mu2, G)
        q = core0.one_day(q, zc[:, 0], zc[:, 1], mu2, rate, False, G, mode_mu2, E)
        quarters = []
        core0.one_day(q, zc[:, 1], zc[:, 2], mu2, rate, False, G, mode_mu2, E, quarters=quarters)
        by_hand = core0.psi_of(torch.stack(quarters).mean(0), mu2, G, mode_mu2, E)
    assert len(quarters) == 4
    assert float((p18[2] - by_hand).abs().max()) < 1e-5 * float(by_hand.abs().max())
    # not the end of the day: the mean of the day differs from its end by a part of what the day changed
    assert float((p18[2] - p0[2]).abs().max()) > 0.1 * float((p0[2] - p0[1]).abs().max())
    assert core18.describe()["start_hour_utc"] == 18 and "start_hour_utc" not in core0.describe()
    with pytest.raises(AssertionError):
        TL.Core(g, start_hour=12)
