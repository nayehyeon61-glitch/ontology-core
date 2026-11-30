"""Learn the numbers of the transition from the error of the composed forecast (ontocore.transition_learn).

For a batch of days the stream function is moved 1, 2, ... days ahead, each day from the state the day before
left, and compared with the stream function of ERA5 on those days. The loss is the error relative to persistence,
averaged over levels and over the days in --leads; its gradient reaches the steering matrix, the deformation
lengths and the relaxation times through every day of the forecast.

    python scripts/train_transition.py --out runs/transition_learn --epochs 3
Training years 2012-2015, the dev year 2016 picks the saved state; 2017 is not read.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ontocore import contract as C  # noqa: E402
from ontocore import transition_learn as TL  # noqa: E402
from ontocore.lean import LeanData  # noqa: E402

TRAIN, DEV = [2012, 2013, 2014, 2015], 2016


def loss_of(core, fields, days, leads, w):
    """(loss, {lead: error relative to persistence, per level})."""
    z0 = fields.zeta(days)
    with torch.no_grad():
        psi0 = core.inverse(z0)
        truth = {L: core.inverse(fields.zeta(days + L)) for L in leads}
    psi = core(z0, fields.clim(days, max(leads)), leads)
    rel = {}
    for L in leads:
        num = ((psi[L] - truth[L]) ** 2 * w).mean((0, 2, 3))
        den = ((truth[L] - psi0) ** 2 * w).mean((0, 2, 3))
        rel[L] = num / den
    return torch.stack([v.mean() for v in rel.values()]).mean(), rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625")
    ap.add_argument("--out", required=True)
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 2, 3, 5])
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--every", type=int, default=3, help="every n-th training day")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--sub", type=int, default=12)
    ap.add_argument("--mu_km", type=float, default=2000.0)
    ap.add_argument("--relax_days", type=float, default=30.0)
    ap.add_argument("--nu4", type=float, default=2.0e16)
    ap.add_argument("--dev_days", type=int, default=40)
    ap.add_argument("--dev_every", type=int, default=15, help="steps between checks on the dev year")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many steps (quick check)")
    ap.add_argument("--freeze", nargs="*", default=[], choices=["S", "mu", "r"])
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    log = lambda s: print(s, flush=True)  # noqa: E731
    data = LeanData(a.data, TRAIN + [DEV], TRAIN)
    cfg = {"n_sub": a.sub, "nu4": a.nu4, "mu_km": a.mu_km, "relax_days": a.relax_days}
    core = TL.Core(data.grid, **cfg)
    fields = TL.Fields(core, data)
    for name, p in (("S", core.S), ("mu", core.raw_mu2), ("r", core.raw_r)):
        p.requires_grad_(name not in a.freeze)
    w = torch.as_tensor(data.grid.w)[None, None]
    hi = max(a.leads)
    tr = data.days(TRAIN, hi=hi)
    tr = tr[data.train[tr + hi]][::a.every]
    dev = data.days([DEV], hi=hi)
    dev = dev[np.linspace(0, len(dev) - 1, a.dev_days).astype(int)]
    rng = np.random.default_rng(0)
    opt = torch.optim.Adam([p for p in core.parameters() if p.requires_grad], lr=a.lr)
    steps = int(a.epochs * len(tr) / a.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1), eta_min=a.lr * 0.1)

    def on_dev():
        with torch.no_grad():
            tot, per = [], {L: [] for L in a.leads}
            for i in range(0, len(dev), 20):
                l, rel = loss_of(core, fields, dev[i:i + 20], a.leads, w)
                tot.append(float(l) * len(dev[i:i + 20]))
                for L in a.leads:
                    per[L].append(rel[L].numpy() * len(dev[i:i + 20]))
        return sum(tot) / len(dev), {L: (np.sum(v, 0) / len(dev)) for L, v in per.items()}

    t0 = time.time()
    d0, per0 = on_dev()
    log(f"start: dev error relative to persistence {d0:.4f} | by lead " +
        " ".join(f"{L}d {per0[L].mean():.3f}" for L in a.leads) + f" | {time.time() - t0:.0f}s")
    hist, best = [{"step": 0, "dev": d0, "by_lead": {L: float(per0[L].mean()) for L in a.leads}}], (d0, 0)
    torch.save({"config": cfg, "state": core.state_dict(), "step": 0, "dev": d0}, os.path.join(a.out, "core.pt"))
    order, k = rng.permutation(len(tr)), 0
    for step in range(1, steps + 1):
        if k + a.batch > len(order):
            order, k = rng.permutation(len(tr)), 0
        days = np.sort(tr[order[k:k + a.batch]])
        k += a.batch
        opt.zero_grad()
        loss, rel = loss_of(core, fields, days, a.leads, w)
        if not torch.isfinite(loss):
            log(f"step {step}: loss not finite, batch skipped")
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()
        sched.step()
        msg = f"step {step}/{steps} train {float(loss):.4f} " + " ".join(f"{L}d {float(rel[L].mean()):.3f}" for L in a.leads)
        if step % a.dev_every == 0 or step == steps or (a.limit and step == a.limit):
            d, per = on_dev()
            hist.append({"step": step, "dev": d, "train": float(loss),
                         "by_lead": {L: float(per[L].mean()) for L in a.leads}})
            msg += f" | dev {d:.4f} " + " ".join(f"{L}d {per[L].mean():.3f}" for L in a.leads)
            if d < best[0]:
                best = (d, step)
                torch.save({"config": cfg, "state": core.state_dict(), "step": step, "dev": d,
                            "dev_by_lead_level": {L: per[L].tolist() for L in a.leads}},
                           os.path.join(a.out, "core.pt"))
            json.dump({"args": vars(a), "history": hist, "best": {"dev": best[0], "step": best[1]},
                       "learned": core.describe(), "seconds": time.time() - t0},
                      open(os.path.join(a.out, "train.json"), "w"), indent=1)
        log(msg + f" | {time.time() - t0:.0f}s")
        if a.limit and step >= a.limit:
            break
    log(f"best dev {best[0]:.4f} at step {best[1]} (start {d0:.4f})")


if __name__ == "__main__":
    main()
