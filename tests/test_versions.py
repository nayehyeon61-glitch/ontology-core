"""The pieces of a versioned model on another grid: the ontology moved to a finer mesh, the transition compiled
there, the stencil of the local correction with a stride, the normal equations summed batch by batch, and the
record of a version."""
import json
import os
import sys

import numpy as np
import pytest


torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from ontocore import contract as C, dynamics, pso, theory  # noqa: E402
from ontocore.grid import Grid  # noqa: E402
from ontocore.onto import TC, Onto  # noqa: E402


def _onto():
    return dynamics.extend(theory.extend(pso.extend(Onto.v000())))


def test_on_grid_keeps_the_courant_number_and_the_damping_of_the_shortest_wave():
    n, nu = dynamics.on_grid(12, 2.0e16, 64, 240)
    assert n == 48 and n % 4 == 0
    assert nu == pytest.approx(2.0e16 * (64 / 240) ** 4, rel=1e-5)
    assert dynamics.on_grid(12, 2.0e16, 64, 64) == (12, 2.0e16)


def test_regrid_moves_the_mesh_and_the_transition_and_core_of_follows_the_grid():
    o = _onto()
    assert pso.mesh(o) == (32, 64)
    c0 = float(o.g.value(TC.trans_vorticity, TC.courantNumber))
    moved = dynamics.regrid(o, 119, 240)
    assert moved["n_sub"] == (12, 48) and pso.mesh(o) == (119, 240)
    assert len(list(o.g.objects(TC.mesh_latlon, TC.nlon))) == 1
    c1 = float(o.g.value(TC.trans_vorticity, TC.courantNumber))
    assert c1 == pytest.approx(c0, rel=0.1) and c1 < dynamics.STABLE_BELOW
    assert dynamics.check(o)[0] == []
    from ontocore import gate
    assert gate.check_graph(o) == []  # the moved numbers read back the same from Turtle
    assert dynamics.regrid(o, 119, 240) == {}
    # a model compiled from an ontology of the coarse mesh on a finer grid takes the finer substep
    lat = np.linspace(-88.5, 88.5, 119)[::8]
    g = Grid(lat, np.arange(0, 360, 1.5)[::2])  # 15 x 120: small, the same rule
    core = dynamics.core_of(_onto(), g)
    assert core.n_sub == 24 and core.nu4 == pytest.approx(2.0e16 * (64 / 120) ** 4, rel=1e-5)
    assert dynamics.core_of(_onto(), g, n_sub=32).n_sub == 32


def test_stamp_marks_the_version_and_the_data():
    o = _onto()
    dynamics.stamp(o, "v9.9", {"grid_deg": 1.5, "train_years": [1980, 1981], "dev_year": 2016, "parent": "v1.0"})
    node = TC[""]
    assert str(o.g.value(node, TC.modelVersion)) == "v9.9"
    assert str(o.g.value(node, TC.trainingYears)) == "1980 1981" and str(o.g.value(node, TC.parentVersion)) == "v1.0"
    assert dynamics.check(o)[0] == []


def test_stencil_with_a_stride_reaches_the_same_neighbours_as_a_coarser_grid():
    from first_day_local import stencil
    rng = np.random.default_rng(0)
    a = rng.normal(size=(2, 12, 16))
    s1 = stencil(a, 1, 2, stride=2)
    assert s1.shape == (2, 12, 16, 15)
    # the neighbour two rows up and four columns east of point (5, 3)
    assert s1[0, 5, 3, (1 + 1) * 5 + (2 + 2)] == a[0, 7, 7]
    assert np.array_equal(stencil(a, 1, 2), stencil(a, 1, 2, stride=1))


@pytest.mark.parametrize("pooled", [False, True])
def test_normal_equations_summed_by_batch_give_the_weights_of_predict(pooled):
    from first_day_local import Normal, predict
    rng = np.random.default_rng(1)
    B, H, W = 12, 6, 10
    names = ("anomaly", "transition")
    fit = {n: rng.normal(size=(B, H, W)) * (1 + 3 * i) for i, n in enumerate(names)}
    fit["truth"] = 0.7 * fit["anomaly"] - 0.2 * fit["transition"] + 0.1 * rng.normal(size=(B, H, W))
    new = {n: rng.normal(size=(4, H, W)) for n in names + ("truth",)}
    nlat, nlon, ridge = (0, 0, 0.0) if pooled else (1, 1, 1e-3)
    want = predict(fit, [new], names, nlat, nlon, ridge, per_latitude=not pooled)[0]
    ne = Normal(H, len(names) * (2 * nlat + 1) * (2 * nlon + 1), "cpu")
    from first_day_local import stencil
    feat = lambda s, i: np.concatenate([stencil(s[n][i:i + 5], nlat, nlon) for n in names], -1)  # noqa: E731
    for i in range(0, B, 5):
        ne.add(feat(fit, i), fit["truth"][i:i + 5])
    b, sd = ne.solve(ridge, pooled=pooled)
    X = torch.as_tensor(np.concatenate([stencil(new[n], nlat, nlon) for n in names], -1))
    got = torch.einsum("bhwk,hk->bhw", X / sd[None, :, None, :], b).numpy()
    assert np.abs(got - want).max() < 1e-4 * np.abs(want).max()


def test_initial_days_need_the_day_before_in_the_calendar():
    from ontocore.data import Data

    class Days(Data):
        def __init__(self, years):
            self.year = np.concatenate([np.full(365 + (y % 4 == 0), y) for y in years])
            self.doy = np.concatenate([np.arange(365 + (y % 4 == 0)) for y in years])
            self.x = np.zeros((len(self.year), 1))
    whole, gap = Days([2015, 2016, 2017]), Days([2010, 2011, 2016, 2017])
    assert len(gap.ics(2016)) == len(whole.ics(2016)) - 1  # 2016-01-01 follows 2011-12-31 in the record only
    assert len(gap.ics(2017)) == len(whole.ics(2017)) and gap.follows(np.array([0]))[0]


def test_make_version_writes_a_manifest_with_hashes(tmp_path):
    import subprocess
    o = _onto()
    p = tmp_path / "o.ttl"
    o.save(str(p))
    test = {"rmse": {"P+D+T by scale": {c: [1.0, 2.0, 3.0, 4.0] for c in ("z500", "t850", "u850", "t2m", "msl")}},
            "test_ics": 3}
    json.dump(test, open(tmp_path / "t.json", "w"))
    local = {"leads": [1, 3], "rows": {"z500": {"1": {"stencil 5x9 + four times + from 18 UTC": {"test": 117.0}},
                                                "3": {"stencil 5x9 + four times + from 18 UTC": {"test": 443.0}}}}}
    json.dump(local, open(tmp_path / "l.json", "w"))
    root = os.path.join(os.path.dirname(__file__), "..")
    subprocess.run([sys.executable, os.path.join(root, "scripts", "make_version.py"), "--version", "v0.1",
                    "--onto", str(p), "--test", str(tmp_path / "t.json"), "--local", str(tmp_path / "l.json"),
                    "--grid-deg", "5.625", "--train-years", "2012", "2013", "--root", str(tmp_path / "versions")],
                   check=True, capture_output=True)
    man = json.load(open(tmp_path / "versions" / "v0.1" / "manifest.json"))
    assert man["version"] == "v0.1" and man["data"]["mesh"] == [32, 64]
    assert len(man["files"]["ontology.ttl"]["sha256"]) == 64
    assert man["scores"]["local_correction"]["rmse"]["z500"] == [117.0, 443.0]
    o2 = Onto.load(str(tmp_path / "versions" / "v0.1" / "ontology.ttl"))
    assert str(o2.g.value(TC[""], TC.modelVersion)) == "v0.1"


def test_batch_for_fills_the_given_part_of_the_gpu():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from train_transition import batch_for
    GB = 2 ** 30
    # a step at batch 1 peaks at 3.5 GB, at batch 2 at 6.5 GB: 3 GB a day of the batch, 0.5 GB besides
    b, per, rest = batch_for(3.5 * GB, 6.5 * GB, 96 * GB, 1 * GB, frac=0.7, most=64)
    assert per == 3 * GB and rest == 0.5 * GB and b == int((0.7 * 96 - 1 - 0.5) // 3)
    assert batch_for(3.5 * GB, 6.5 * GB, 96 * GB, 1 * GB, frac=0.7, most=16)[0] == 16
    assert batch_for(30 * GB, 60 * GB, 16 * GB, 0, frac=0.7, most=16)[0] == 1  # never below one day
