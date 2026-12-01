"""Write the learned transition into the ontology, and check that the ontology alone gives the model back.

    python scripts/store_transition.py --core runs/transition_learn/core.pt \
        --test runs/transition_learned/transition_test.json --out runs/transition_learned/ontology_dynamic.ttl

The numbers of the trained core (steering between levels, deformation length and relaxation time per level) become
triples of the dynamics layer (ontocore.dynamics); levels whose flow carries the vorticity of another level become
tc:steers relations. The file is then read again, the model is built from the graph alone (dynamics.core_of) and
its forecast is compared with that of the trained core.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ontocore import competency, contract as C, dynamics, gate, pso, theory  # noqa: E402
from ontocore import transition_learn as TL  # noqa: E402
from ontocore.lean import LeanData  # noqa: E402
from ontocore.onto import Onto  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625")
    ap.add_argument("--core", required=True, help="core.pt of scripts/train_transition.py")
    ap.add_argument("--test", default=None, help="transition_test.json of the scored core (handover weights)")
    ap.add_argument("--onto", default="runs/llm/theory_free_rules/ontology/final.ttl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.1)
    a = ap.parse_args()
    data = LeanData(a.data, [2016], [2016])
    core = TL.load(a.core, data)
    cfg = torch.load(a.core, weights_only=False, map_location="cpu")["config"]
    o = Onto.load(a.onto)
    moved = dynamics.regrid(o, data.grid.H, data.grid.W)  # the mesh of the data the core was trained on
    if moved:
        print("ontology moved to the grid of the data:", moved)
    o = dynamics.extend(o, n_sub=cfg["n_sub"], nu4=cfg["nu4"])
    handover = None
    if a.test:
        b = np.asarray(json.load(open(a.test))["weights"]["P+D+T"])[:, :, 3]  # (leads, NCH): weight of the change
        handover = {v: {str(L): [float(f"{x:.3g}") for x in b[j, C.lev(v)]] for j, L in enumerate(C.LEADS)}
                    for v in "zuvt"}
        for v in ("msl", "sp", "t2m"):
            handover[v] = {str(L): float(f"{b[j, C.IDX[v]]:.3g}") for j, L in enumerate(C.LEADS)}
    dynamics.store(o, core.describe(), handover, threshold=a.threshold)
    problems = gate.check_graph(o) + pso.check(o)[0] + theory.check(o)[0] + dynamics.check(o)[0] + competency.check(o)[0]
    o.save(a.out)
    # the ontology alone gives the model back
    o2 = Onto.load(a.out)
    core2 = dynamics.core_of(o2, data.grid, orog=cfg.get("orog"))  # the height of the surface is a field of the data
    days = data.ics(2016)[:8]
    d1, d2 = TL.Learned(core, data).advance_days(days, [1, 3]), TL.Learned(core2, data).advance_days(days, [1, 3])
    diff = {L: float(np.abs(d1[L] - d2[L]).max() / np.abs(d1[L]).max()) for L in (1, 3)}
    S = np.asarray(dynamics.numbers(o2)["steering"])
    steers = sorted((str(s).split("_")[-1], str(t).split("_")[-1]) for s, t in o2.g.subject_objects(dynamics.TC.steers)
                    if s != t)
    rep = {"problems": problems, "triples": len(o2.g), "competency": competency.check(o2)[1],
           "processes": {str(r[0]).split("#")[1]: str(r[1]).split("#")[1] for r in competency.ask(o2, "CQ22")},
           "classes_of_processes": [str(r[0]).split("#")[1] for r in competency.ask(o2, "CQ25")],
           "classes_of_layers": dynamics.layer_classes(o2),
           "rebuilt_forecast_relative_difference": diff, "numbers": dynamics.numbers(o2),
           "steers_other_level": [f"{s} hPa carries {t} hPa" for s, t in steers],
           "steering_diagonal": [float(x) for x in np.diag(S)]}
    json.dump(rep, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "numbers"}, indent=1))
    print(competency.report(o2).split("\n| CQ15")[1][:1500])


if __name__ == "__main__":
    main()
