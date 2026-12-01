"""Write the learned primitive-equation transition into the ontology, and check that the ontology alone gives the
model back.

    python scripts/store_primitive.py --core runs/primitive/train/core.pt \
        --onto runs/grow2_test_final/ontology_dynamic.ttl --out runs/primitive/test_train/ontology_dynamic.ttl

The factor per term and level of the trained model (ontocore.primitive) is written on the v000 terms the transition
integrates (tc:integratesTerm, tc:factorByLevel), next to the vorticity transition already in the graph. The file is
then read again, the model is built from the graph alone (dynamics.primitive_of) and its forecast compared with that
of the trained model.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ontocore import competency, dynamics, gate, pso, theory  # noqa: E402
from ontocore import primitive as PE  # noqa: E402
from ontocore.lean import LeanData  # noqa: E402
from ontocore.onto import Onto  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625")
    ap.add_argument("--core", required=True, help="core.pt of scripts/train_primitive.py")
    ap.add_argument("--onto", default="runs/grow2_test_final/ontology_dynamic.ttl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    # the mean surface pressure (where the levels are below the ground) is that of the training years, as in training
    train = [int(y) for y in os.environ.get("OC_TRAIN_YEARS", "2012 2013 2014 2015").split()]
    data = LeanData(a.data, train + [2016], train)
    model = PE.load(a.core, data)
    o = Onto.load(a.onto)
    if not dynamics.is_dynamic(o):
        dynamics.extend(o)
    dynamics.store_primitive(o, model.describe())
    problems = (gate.check_graph(o) + pso.check(o)[0] + theory.check(o)[0] + dynamics.check(o)[0]
                + dynamics.check_primitive(o) + competency.check(o)[0])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    o.save(a.out)
    o2 = Onto.load(a.out)
    model2 = dynamics.primitive_of(o2, data)
    days = data.ics(2016)[:4]
    f1, f2 = PE.Forecaster(model, data).changes(days, (1, 3)), PE.Forecaster(model2, data).changes(days, (1, 3))
    diff = {L: float(np.abs(f1[L] - f2[L]).max() / np.abs(f1[L]).max()) for L in (1, 3)}
    n = dynamics.primitive_numbers(o2)
    far = sorted(((abs(np.log(np.asarray(v))).max(), eq, name) for eq, d in n["factors"].items() for name, v in d.items()),
                 reverse=True)
    rep = {"problems": problems, "triples": len(o2.g), "rebuilt_forecast_relative_difference": diff,
           "terms_furthest_from_the_equation": [f"{eq} {name}: max |ln factor| {x:.3f}" for x, eq, name in far[:6]],
           "numbers": n}
    json.dump(rep, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "numbers"}, indent=1))


if __name__ == "__main__":
    main()
