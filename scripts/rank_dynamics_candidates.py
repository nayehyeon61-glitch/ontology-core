"""Would the LLM have proposed the processes that the gate admitted?

The frozen LLM reads the ontology with its dynamics layer and then every candidate process as it would be written
into the ontology (ontocore.dynamics.candidate_text). Its mean token log-likelihood orders the candidates, the way
`--gen ll` orders candidate terms. With --adapters the tuned proposer (scripts/finetune_proposer.py) does the same.
The order is set next to the evidence of the gate (scripts/grow_dynamics.py): the gain of each candidate over the
control on the development year.

    python scripts/rank_dynamics_candidates.py --onto runs/transition_couple_test/ontology_dynamic.ttl \
        --gate runs/grow1/gate.json --out runs/grow1/llm_order.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from run_llm_core import MODELS  # noqa: E402
from ontocore import dynamics, processes as PR, pso  # noqa: E402
from ontocore.onto import Onto  # noqa: E402
from ontocore.proposer import Proposer  # noqa: E402


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onto", required=True, help="ontology with the dynamics layer (the state before the candidates)")
    ap.add_argument("--gate", default=None, help="gate.json of scripts/grow_dynamics.py")
    ap.add_argument("--adapters", default=None, help="adapters.pt of scripts/finetune_proposer.py")
    ap.add_argument("--diagnosis", default=None, help="budget.json of scripts/first_day_budget.py: its text (where the "
                    "forecast of the first day goes wrong) is put after the ontology, before the candidates")
    ap.add_argument("--embed", default="onto-llama", choices=list(MODELS))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    o = Onto.load(a.onto)
    dynamics.store_processes(o, {})  # the state before any process was admitted
    prefix = pso.llm_text(o, with_terms=False)
    if a.diagnosis:
        prefix = prefix + "\n" + json.load(open(a.diagnosis))["text"] + "\n"
    names = list(PR.PROCESSES)
    frags = [dynamics.candidate_text(n) for n in names]
    p = Proposer(MODELS[a.embed], top=2, threads=os.cpu_count())
    st = p.read_state(prefix, frags, pack_tokens=512)
    vocab = sorted({t for ids in st["ids"] for t in ids})
    p.tune(vocab)
    out = {"prefix_tokens": st["n"], "candidates": names, "diagnosis": a.diagnosis,
           "frozen": [float(x) for x in p.rank(st, list(range(len(names))))]}
    if a.adapters:  # the tuned proposer: adapters trained on candidate terms of the equations, used here on
        ck = torch.load(a.adapters, weights_only=False)  # texts of a kind they have not seen
        p.load_state_dict(ck["adapters"])
        out["tuned"] = [float(x) for x in p.rank(st, list(range(len(names))))]
    if a.gate:
        g = {r["candidate"]: r for r in json.load(open(a.gate))["trials"] if r["kind"] == "entity"}
        out["gain"] = [g[n]["gain"] if n in g else None for n in names]
        out["admitted"] = [bool(g[n]["admitted"]) if n in g else None for n in names]
        first = min(next(iter(g.values()))["gain_by_lead"], key=int) if g else None
        out["gain_first_lead"] = [g[n]["gain_by_lead"][first] if n in g else None for n in names]
        have = [i for i, x in enumerate(out["gain"]) if x is not None]
        for k in ("frozen", "tuned"):
            if k in out and len(have) > 2:
                out[k + "_rank_correlation_with_gain"] = spearman([out[k][i] for i in have], [out["gain"][i] for i in have])
                out[k + "_rank_correlation_with_gain_of_the_first_day"] = spearman(
                    [out[k][i] for i in have], [out["gain_first_lead"][i] for i in have])
    json.dump(out, open(a.out, "w"), indent=1)
    order = np.argsort(-np.array(out["frozen"]))
    print("order of the frozen LLM: " + ", ".join(f"{names[i]} ({out['frozen'][i]:.3f}"
          + (f", gain {out['gain'][i]:+.4f}" if out.get("gain") and out["gain"][i] is not None else "") + ")" for i in order))
    for k in ("frozen", "tuned"):
        if k + "_rank_correlation_with_gain" in out:
            print(f"rank correlation of the {k} LLM's likelihood with the gate's gain: "
                  f"{out[k + '_rank_correlation_with_gain']:+.2f} (gain of the first day: "
                  f"{out[k + '_rank_correlation_with_gain_of_the_first_day']:+.2f})")


if __name__ == "__main__":
    main()
