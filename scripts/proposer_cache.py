"""The frozen pass of the proposer: the LLM reads ontology versions and every candidate term once, and what the
tuned layers need is kept on disk (ontocore.proposer.Proposer.read_state). This is the only step that needs the
whole LLM in memory; run it alone.

    python scripts/proposer_cache.py --data runs/finetune/data.json --out runs/finetune/cache \
        --states pso_free_rules:v001 pso_free_rules:v002
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from run_llm_core import MODELS  # noqa: E402
from ontocore.proposer import Proposer  # noqa: E402


def file_of(out, name):
    return os.path.join(out, name.replace(":", "_") + ".pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="runs/finetune/data.json")
    ap.add_argument("--out", default="runs/finetune/cache")
    ap.add_argument("--states", nargs="+", required=True)
    ap.add_argument("--embed", default="onto-llama", choices=list(MODELS))
    ap.add_argument("--top", type=int, default=2, help="number of upper layers that will be tuned")
    ap.add_argument("--pack", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="only the first fragments of every equation (quick check)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"],
                    help="precision of the frozen pass (bfloat16 is faster; its likelihoods differ by about 0.01)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)  # noqa: E731
    data = json.load(open(a.data))
    by = {s["name"]: s for s in data["states"]}
    owner = [(eq, k) for eq in data["equations"] for k in range(len(data["fragments"][eq]))
             if not a.limit or k < a.limit]
    frags = [data["fragments"][eq][k] for eq, k in owner]
    p = Proposer(MODELS[a.embed], top=a.top, threads=os.cpu_count(), dtype=a.dtype)
    for name in a.states:
        f = file_of(a.out, name)
        if os.path.exists(f):
            log(f"{name}: already read")
            continue
        st = p.read_state(by[name]["prefix"], frags, a.pack, log)
        st.update(owner=owner, name=name, model=a.embed)
        torch.save(st, f + ".part")
        os.replace(f + ".part", f)
        log(f"{name}: prefix {st['n']} tokens, {len(frags)} fragments -> {f}")
    log("READ_DONE")


if __name__ == "__main__":
    main()
