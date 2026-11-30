"""Tune the upper layers of the LLM (LoRA) so that its ranking of candidate terms follows the gate's evidence.

Label: the gain in training-year skill of a candidate added alone to its equation (scripts/proposer_data.py).
A step takes one ontology version and one equation, a short list of candidates (a few that help, the rest that do
not) and raises the likelihood the LLM gives the helpful ones relative to the others (listwise cross-entropy).
Judged on the dev-year answer key, the way the generators were compared in the runs: of the 12 candidates ranked
first, how many help. Reported apart for equations that were left out of the tuning and for ontology versions that
were left out, next to the frozen LLM, a random order, the hand rules and the order by training gain.

    python scripts/finetune_proposer.py --out runs/finetune/run1 --train-states ... --eval-states ... --held v q sp
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from proposer_cache import file_of  # noqa: E402
from run_llm_core import MODELS  # noqa: E402
from ontocore.proposer import Proposer  # noqa: E402

USEFUL = 9e-3  # the gate's threshold (0.001 on the score of nine equations) for one equation


def judge(order, gd, k=12):
    """(hits, share of the best reachable gain) of the first k of an order against the dev gains."""
    good = {c for c in order if gd[c] >= USEFUL}
    top = order[:k]
    best = sorted((max(gd[c], 0.0) for c in order), reverse=True)[:k]
    return len(good & set(top)), (sum(max(gd[c], 0.0) for c in top) / sum(best) if sum(best) > 0 else 1.0), len(good)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="runs/finetune/data.json")
    ap.add_argument("--cache", default="runs/finetune/cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--embed", default="onto-llama", choices=list(MODELS))
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--train-states", nargs="+", required=True)
    ap.add_argument("--eval-states", nargs="*", default=[])
    ap.add_argument("--held", nargs="*", default=["v", "q", "sp"], help="equations left out of the tuning")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--steps", type=int, default=60, help="steps per ontology version and epoch")
    ap.add_argument("--list", type=int, default=10, help="candidates in a step")
    ap.add_argument("--positives", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tau", type=float, default=0.05, help="first value of the temperature of the list")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="quick check: few steps, few lists")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.threads)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)  # noqa: E731
    data = json.load(open(a.data))
    eqs = data["equations"]
    by = {s["name"]: s for s in data["states"]}
    train_eqs = [e for e in eqs if e not in a.held]
    rng = np.random.default_rng(a.seed)

    def load(name):
        st = torch.load(file_of(a.cache, name), weights_only=False)
        st["flat"] = {tuple(o): i for i, o in enumerate(st["owner"])}
        return st

    first = load(a.train_states[0])
    vocab = {t for ids in first["ids"] for t in ids}
    p = Proposer(MODELS[a.embed], top=a.top, threads=a.threads).tune(vocab, rank=a.rank, seed=a.seed)
    log(f"tuned layers {p.first}..{p.n_layers - 1}, {sum(x.numel() for x in p.parameters())} adapter numbers, "
        f"{len(vocab)} tokens in the term vocabulary")
    log_scale = torch.nn.Parameter(torch.tensor(float(np.log(1.0 / a.tau))))
    opt = torch.optim.AdamW(p.parameters() + [log_scale], lr=a.lr, weight_decay=0.0)

    def cands_of(st, name, eq):
        gt = by[name]["gain_train"][eq]
        return [k for k in range(len(gt)) if gt[k] is not None and (eq, k) in st["flat"]]

    def evaluate(tag):
        """Per group of (version, equation): hits among the first k, for the LLM and the reference orders."""
        rows = []
        for name in a.train_states + a.eval_states:
            st = first if name == a.train_states[0] else load(name)
            for eq in eqs:
                cands = cands_of(st, name, eq)
                if a.limit and eq not in (train_eqs[0], a.held[0] if a.held else train_eqs[0]):
                    continue
                gd, gt = by[name]["gain_dev"][eq], by[name]["gain_train"][eq]
                if len(cands) <= a.k:
                    continue
                s = p.rank(st, [st["flat"][(eq, k)] for k in cands])
                orders = {"llm": [cands[i] for i in np.argsort(-s)],
                          "rules": [k for k in by[name]["rules"][eq] if k in set(cands)],
                          "train_gain": sorted(cands, key=lambda k: -gt[k])}
                rec = {"state": name, "eq": eq, "new_state": name in a.eval_states, "new_eq": eq in a.held,
                       "candidates": len(cands)}
                for g, order in orders.items():
                    rec[g + "_hits"], rec[g + "_share"], rec["useful"] = judge(order, gd, a.k)
                rec["random_hits"] = a.k * rec["useful"] / len(cands)
                rows.append(rec)
            del st
        out = {}
        for ns in (False, True):
            for ne in (False, True):
                sel = [r for r in rows if r["new_state"] == ns and r["new_eq"] == ne]
                if not sel:
                    continue
                key = ("new versions" if ns else "tuned versions") + ", " + ("new equations" if ne else "tuned equations")
                out[key] = {"lists": len(sel), "possible": int(sum(min(r["useful"], a.k) for r in sel)),
                            **{g: round(float(sum(r[g + "_hits"] for r in sel)), 1)
                               for g in ("llm", "random", "rules", "train_gain")},
                            "llm_share": round(float(np.mean([r["llm_share"] for r in sel])), 3),
                            "rules_share": round(float(np.mean([r["rules_share"] for r in sel])), 3)}
                log(f"{tag} | {key}: " + json.dumps(out[key]))
        return out, rows

    report = {"args": vars(a), "before": evaluate("frozen")[0]}
    hist = []
    step = 0
    for ep in range(a.epochs):
        for name in a.train_states:
            st = first if name == a.train_states[0] else load(name)
            lists = {eq: cands_of(st, name, eq) for eq in train_eqs}
            for _ in range(a.steps if not a.limit else a.limit):
                eq = train_eqs[rng.integers(len(train_eqs))]
                cands = lists[eq]
                g = np.array([by[name]["gain_train"][eq][k] for k in cands])
                pos, neg = np.nonzero(g >= USEFUL)[0], np.nonzero(g < USEFUL)[0]
                if len(pos) == 0 or len(neg) == 0:
                    continue
                n_pos = min(len(pos), a.positives)
                pick = np.concatenate([rng.choice(pos, n_pos, replace=False, p=g[pos] / g[pos].sum()),
                                       rng.choice(neg, min(len(neg), a.list - n_pos), replace=False)])
                target = torch.as_tensor(np.maximum(g[pick], 0.0) * (g[pick] >= USEFUL), dtype=torch.float32)
                target = target / target.sum()
                s = p.scores(st, [st["flat"][(eq, cands[i])] for i in pick])
                loss = -(target * torch.log_softmax(log_scale.exp() * (s - s.mean()), 0)).sum()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(p.parameters(), 1.0)
                opt.step()
                step += 1
                hist.append(float(loss))
                if step % 20 == 0:
                    log(f"step {step} ({name}) loss {np.mean(hist[-20:]):.3f} scale {float(log_scale.exp()):.1f}")
            del st
    report["after"] = evaluate("tuned")[0]
    report["loss"] = [float(np.mean(hist[i:i + 20])) for i in range(0, len(hist), 20)]
    report["seconds"] = time.time() - t0
    torch.save({"adapters": p.state_dict(), "log_scale": float(log_scale), "args": vars(a)},
               os.path.join(a.out, "adapters.pt"))
    json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    log("TUNE_DONE")


if __name__ == "__main__":
    main()
