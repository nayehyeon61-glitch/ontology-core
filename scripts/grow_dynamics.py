"""Grow the dynamics layer: entities and classes enter the ontology by the evidence of the composed forecast.

Until now the dynamics layer held one transition, twelve levels and four balance relations that were written in by
hand; only numbers and relations between levels were learned. Here the other parts of the ontology are learned the
same way, from the error of the forecast that is composed day after day:

    entities     processes that add to the transition (ontocore.processes: orography, heating of the thickness
                 between levels, friction, ...). Each candidate is put into the model with numbers that start at
                 "no effect" and trained for a fixed number of steps.
    attributes   the numbers of a process, and what were constants before (the damping per level, the latitudes
                 where a belt ends), learned by the same backpropagation.
    classes      classes of layers: levels that share their deformation length and return time, with the pressures
                 between classes learned. Classes of processes exist only when a member was admitted.

The gate. Every candidate is compared with a control that is trained exactly as long from the same start on the
same batches, without the candidate (training longer helps by itself, and that is not evidence for a candidate).

    process admitted     its best score on the development year is better than the control's by at least
                         --threshold, and none of its learned numbers has a sign without physical meaning; and,
                         taken in the order of their gains, it still adds --threshold to the processes admitted
                         before it (two processes may explain the same error: only the first is an entity then)
    classes admitted     with every level in exactly one class the score is no worse than the control's by more
                         than --tolerance (the ontology gets simpler: fewer numbers); the smallest number of
                         classes that passes is taken

What was admitted is then trained together and compared once more with a control of the same length. If processes
and classes of layers do not pass together, the processes are tried without the classes, then the classes alone.
What passes is written into the ontology (scripts/store_transition.py checks every gate and builds the model back
from the graph) and scored on 2017.

    python scripts/grow_dynamics.py --base runs/transition_couple/core.pt --out runs/grow1
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from ontocore import processes as PR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625")
    ap.add_argument("--base", required=True, help="core.pt the candidates are added to")
    ap.add_argument("--out", required=True)
    ap.add_argument("--candidates", nargs="*", default=list(PR.PROCESSES), choices=list(PR.PROCESSES))
    ap.add_argument("--layers", type=int, nargs="*", default=[3, 4, 6], help="numbers of classes of layers to try")
    ap.add_argument("--steps", type=int, default=40, help="training steps of a trial")
    ap.add_argument("--final-steps", type=int, default=180, help="training steps of what was admitted, together")
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 2, 3, 5, 7, 10])
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.002, help="learning rate of the numbers the base already has")
    ap.add_argument("--lr-new", type=float, default=0.02, help="learning rate of the numbers of a candidate")
    ap.add_argument("--threshold", type=float, default=0.001)
    ap.add_argument("--tolerance", type=float, default=0.001)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-final", action="store_true", help="stop after the trials")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    def log(s):
        print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)

    def train(name, steps, extra):
        """Train one variant (skipped if it is already there) and return its record."""
        out = os.path.join(a.out, name)
        if not os.path.exists(os.path.join(out, "done")):
            os.makedirs(out, exist_ok=True)
            cmd = [sys.executable, "-W", "ignore", os.path.join(HERE, "train_transition.py"), "--data", a.data,
                   "--out", out, "--init", a.base, "--leads", *map(str, a.leads), "--loss", "blend",
                   "--batch", str(a.batch), "--lr", str(a.lr), "--lr-new", str(a.lr_new), "--steps", str(steps),
                   "--dev_every", str(max(steps // 2, 1) if steps <= 60 else 30), "--threads", str(a.threads)] + extra
            with open(os.path.join(out, "log.txt"), "w") as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
            open(os.path.join(out, "done"), "w").write("")
        rec = json.load(open(os.path.join(out, "train.json")))
        best = min(rec["history"], key=lambda h: h["dev"])
        hard = rec.get("hard")
        return {"name": name, "dev": hard["dev"] if hard else best["dev"], "dev_soft": best["dev"] if hard else None,
                "by_lead": hard["by_lead"] if hard else best["by_lead"], "step": best["step"],
                "start": rec["history"][0]["dev"], "seconds": rec["seconds"], "core": os.path.join(out, "core.pt")}

    def learned(core_path):
        """The numbers of a saved model (its best state on the development year)."""
        import torch

        from ontocore import transition_learn as TL
        from ontocore.grid import Grid
        st = np.load(os.path.join(a.data, "static.npz"))
        ck = torch.load(core_path, weights_only=False)
        core = TL.Core(Grid(st["lat"], st["lon"]), **ck["config"])
        core.load_state_dict(ck["state"])
        return core.describe()

    def signs(d):
        return PR.signs(d.get("processes", {}), [1.0 / x for x in d["relaxation_time_days"]])

    # ---- trials: the control, every process alone, every number of classes of layers
    control = train("control", a.steps, [])
    log(f"control (no candidate, {a.steps} steps): dev {control['dev']:.4f} (start {control['start']:.4f})")
    records, runs = [], {}
    for name in a.candidates:
        r = runs[name] = train("try_" + name, a.steps, ["--processes", name])
        d = learned(r["core"])
        num = d["processes"][name]
        problems = signs(d)
        gain = control["dev"] - r["dev"]
        ok = gain >= a.threshold and not problems
        reason = ("better than the control by %.4f" % gain) if ok else \
            ("; ".join(problems) if problems else "gain %.4f below the threshold %.4f" % (gain, a.threshold))
        records.append({"kind": "entity", "candidate": name, "class": PR.CLASS_OF[name], "law": PR.CATALOG[name][1],
                        "dev": r["dev"], "control": control["dev"], "gain": gain,
                        "gain_by_lead": {L: control["by_lead"][L] - r["by_lead"][L] for L in r["by_lead"]},
                        "numbers": num, "problems": problems, "admitted": bool(ok), "reason": reason})
        log(f"{name:10s} dev {r['dev']:.4f} gain {gain:+.4f} | " + ("ADMITTED" if ok else "refused") + f": {reason}")
    # ---- the processes that passed alone, in the order of their gains: each must add to those admitted before it
    admitted, have = [], control
    for rec in sorted([r for r in records if r["admitted"]], key=lambda r: -r["gain"]):
        name = rec["candidate"]
        if not admitted:
            admitted, have = [name], runs[name]
            rec.update(added_to=[], marginal_gain=rec["gain"])
            continue
        r = train("add_" + "_".join(admitted + [name]), a.steps, ["--processes", *admitted, name])
        problems = signs(learned(r["core"]))
        more = have["dev"] - r["dev"]
        ok = more >= a.threshold and not problems
        rec.update(added_to=list(admitted), marginal_gain=more, admitted=bool(ok))
        if ok:
            rec["reason"] += f"; adds {more:.4f} to {' + '.join(admitted)}"
            admitted, have = admitted + [name], r
        else:
            rec["reason"] = (f"alone better than the control by {rec['gain']:.4f}, but "
                             + ("; ".join(problems) if problems else
                                f"adds only {more:.4f} to {' + '.join(admitted)} (threshold {a.threshold})"))
        log(f"{name:10s} added to {'+'.join(rec['added_to'])}: dev {r['dev']:.4f}, adds {more:+.4f} | "
            + ("ADMITTED" if ok else "refused"))
    layers = []
    for K in sorted(a.layers):
        r = train(f"try_layers{K}", a.steps, ["--layers", str(K)])
        d = learned(r["core"])
        loss = r["dev"] - control["dev"]
        ok = loss <= a.tolerance
        lc = d["layer_classes"]
        n_before, n_after = 2 * len(d["levels_hPa"]), 2 * K + K - 1
        reason = (f"{n_after} numbers instead of {n_before}, score " + ("better" if loss < 0 else "worse")
                  + f" than the control by {abs(loss):.4f}" + ("" if ok else f" (more than the tolerance {a.tolerance})"))
        layers.append({"kind": "class", "candidate": f"layers{K}", "classes": K, "dev": r["dev"],
                       "dev_soft": r["dev_soft"], "control": control["dev"], "gain": -loss, "members": lc["members"],
                       "edges_hPa": lc["edges_hPa"], "deformation_length_km": lc["deformation_length_km"],
                       "relaxation_time_days": lc["relaxation_time_days"], "admitted": bool(ok), "reason": reason})
        log(f"layers {K}: dev {r['dev']:.4f} (soft {r['dev_soft']:.4f}) | " + ("ADMITTED" if ok else "refused")
            + f": {reason} | members {lc['members']}")
    passing = [r for r in layers if r["admitted"]]
    for r in passing[1:]:  # the smallest number of classes that passes is taken
        r.update(admitted=False, reason=r["reason"] + f"; {passing[0]['classes']} classes pass as well and are fewer")
    K = passing[0]["classes"] if passing else 0
    out = {"args": vars(a), "control": control, "trials": records + layers, "admitted_entities": admitted,
           "admitted_layer_classes": K,
           "classes_of_processes": sorted({PR.CLASS_OF[n] for n in admitted})}
    json.dump(out, open(os.path.join(a.out, "gate.json"), "w"), indent=1)
    log(f"admitted entities: {admitted or 'none'}; classes of layers: {K or 'none'}")
    if a.no_final or not (admitted or K):
        return
    # ---- what was admitted, together, against a control of the same length
    c2 = train("final_control", a.final_steps, [])

    def together(tag, procs, K):
        f = train(tag, a.final_steps, (["--processes", *procs] if procs else []) + (["--layers", str(K)] if K else []))
        gain = c2["dev"] - f["dev"]
        d = learned(f["core"])
        problems = signs(d)
        ok = gain >= (a.threshold if procs else -a.tolerance) and not problems
        log(f"together {tag} ({' + '.join(procs) or 'no process'}; classes of layers: {K or 'none'}; {a.final_steps} "
            f"steps): dev {f['dev']:.4f}, control {c2['dev']:.4f}, gain {gain:+.4f} | "
            + ("passes" if ok else "refused") + (f" {problems}" if problems else ""))
        return {"name": tag, "entities": list(procs), "layer_classes_n": K, "dev": f["dev"], "control": c2["dev"],
                "gain": gain, "by_lead": f["by_lead"], "control_by_lead": c2["by_lead"], "problems": problems,
                "admitted": bool(ok), "core": f["core"], "control_core": c2["core"],
                "numbers": d.get("processes", {}), "layer_classes": d.get("layer_classes")}

    tried = [together("final", admitted, K)]
    if not tried[-1]["admitted"] and admitted and K:  # the parts, one at a time: processes first, then the classes
        tried.append(together("final_entities", admitted, 0))
        if not tried[-1]["admitted"]:
            tried.append(together("final_layers", [], K))
    out["final"] = next((t for t in tried if t["admitted"]), tried[0])
    out["final_tried"] = tried
    json.dump(out, open(os.path.join(a.out, "gate.json"), "w"), indent=1)
    f = out["final"]
    log((f"ADMITTED into the ontology: {' + '.join(f['entities']) or 'no process'}; classes of layers: "
         f"{f['layer_classes_n'] or 'none'}") if f["admitted"] else "refused: the ontology stays as it was")
    log("GROW_DONE")


if __name__ == "__main__":
    main()
