"""A versioned record of the forecast model: versions/<version>/ with the ontology, the learned core, the weights
of the local correction (if saved), and manifest.json (what each file is, its sha256, the data it was trained and
scored on, the scores of 2017, the commands that made it).

    python scripts/make_version.py --version v1.0 --onto runs/grow2_test_final/ontology_dynamic.ttl \
        --core runs/grow2/final/core.pt --test runs/grow2_test_final/transition_test.json \
        --local runs/six_hourly/local_1_3.json runs/six_hourly/local_5_10.json \
        --grid-deg 5.625 --train-years 2012 2013 2014 2015

The ontology is copied with tc:modelVersion and the data it was trained on (dynamics.stamp); the model can be built
again from it alone (dynamics.core_of), on its own grid or another one.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ontocore import dynamics, pso  # noqa: E402
from ontocore.onto import Onto  # noqa: E402

CHANNELS = ("z500", "t850", "u850", "t2m", "msl")
BEST_ROW = "stencil 5x9 + four times + from 18 UTC"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def blend_scores(path):
    d = json.load(open(path))
    r = d["rmse"]["P+D+T by scale"] if "P+D+T by scale" in d["rmse"] else d["rmse"]["P+D+T"]
    return {"what": "blend P+D+T: persistence, the direct per-lead forecast and the transition, weights by scale fitted on the training years",
            "leads_days": [1, 3, 5, 10], "test_ics": d.get("test_ics"),
            "rmse": {c: [round(float(x), 4) for x in r[c]] for c in CHANNELS if c in r},
            "units": "z500 m2/s2, t850 and t2m K, u850 m/s, msl hPa"}


def local_scores(paths, row):
    out = {"what": f"local correction, row '{row}' (ridge chosen on the dev year)", "rmse": {}, "leads_days": []}
    for p in paths:
        d = json.load(open(p))
        for c, by in d["rows"].items():
            for L, rows in by.items():
                if row in rows:
                    out["rmse"].setdefault(c, {})[int(L)] = round(float(rows[row]["test"]), 4)
        out["leads_days"] = sorted(set(out["leads_days"]) | set(int(x) for x in d["leads"]))
    out["rmse"] = {c: [v.get(L) for L in out["leads_days"]] for c, v in out["rmse"].items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--onto", required=True, help="ontology with the learned transition (store_transition output)")
    ap.add_argument("--core", default=None, help="core.pt of the learned transition")
    ap.add_argument("--direct", default=None, help="ontology of the direct per-lead forecast (component D of the blend)")
    ap.add_argument("--test", default=None, help="transition_test.json of the 2017 score")
    ap.add_argument("--local", nargs="*", default=[], help="first_day_local json files")
    ap.add_argument("--local-row", default=BEST_ROW)
    ap.add_argument("--local-weights", default=None, help="npz of first_day_local --stream --save-weights")
    ap.add_argument("--grid-deg", type=float, required=True)
    ap.add_argument("--train-years", type=int, nargs="+", required=True)
    ap.add_argument("--dev-year", type=int, default=2016)
    ap.add_argument("--test-year", type=int, default=2017)
    ap.add_argument("--parent", default=None)
    ap.add_argument("--commands", nargs="*", default=[], help="the commands that made the components")
    ap.add_argument("--note", default="")
    ap.add_argument("--root", default="versions")
    a = ap.parse_args()
    out = os.path.join(a.root, a.version)
    os.makedirs(out, exist_ok=True)
    rec = {"grid_deg": a.grid_deg, "train_years": a.train_years, "dev_year": a.dev_year, "test_year": a.test_year,
           "parent": a.parent}
    o = Onto.load(a.onto)
    dynamics.stamp(o, a.version, rec)
    o.save(os.path.join(out, "ontology.ttl"))
    files = {"ontology.ttl": {"what": "the ontology with the learned transition; dynamics.core_of builds the model "
                                      "from it alone", "from": a.onto}}
    if a.core:
        shutil.copyfile(a.core, os.path.join(out, "core.pt"))
        files["core.pt"] = {"what": "the learned transition (transition_learn.load)", "from": a.core}
    if a.direct:
        shutil.copyfile(a.direct, os.path.join(out, "direct.ttl"))
        files["direct.ttl"] = {"what": "ontology of the direct per-lead forecast, the component D of the blend",
                               "from": a.direct}
    if a.local_weights:
        shutil.copyfile(a.local_weights, os.path.join(out, "local_weights.npz"))
        files["local_weights.npz"] = {"what": "weights of the local correction", "from": a.local_weights}
    for name, f in files.items():
        p = os.path.join(out, name)
        f.update(sha256=sha256(p), bytes=os.path.getsize(p))
    numbers = dynamics.numbers(o)
    kst = datetime.timezone(datetime.timedelta(hours=9))
    man = {"version": a.version, "parent": a.parent,
           "created_kst": datetime.datetime.now(kst).strftime("%Y-%m-%d %H:%M"),
           "data": {"source": "ERA5 from WeatherBench2", "grid_deg": a.grid_deg, "mesh": pso.mesh(o),
                    "train_years": a.train_years, "dev_year": a.dev_year, "test_year": a.test_year,
                    "daily_means_and_four_times": True},
           "model": {"transition": "quasi-geostrophic potential vorticity on 12 levels with learned numbers",
                     "processes": sorted(numbers.get("processes", {})),
                     "start_hour_utc": numbers.get("start_hour_utc", 0), "substeps_per_day": numbers["n_sub"],
                     "hyperdiffusion_m4_s": numbers["nu4"]},
           "files": files, "scores": {}, "commands": a.commands, "note": a.note}
    if a.test:
        man["scores"]["blend"] = blend_scores(a.test)
    if a.local:
        man["scores"]["local_correction"] = local_scores(a.local, a.local_row)
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(man, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
