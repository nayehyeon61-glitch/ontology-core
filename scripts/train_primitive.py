"""Train the primitive-equation transition (ontocore.primitive): the factors of the ontology's terms per level, the
factor on the surface pressure tendency and the return rates, from the error of the composed forecast.

The loss is that of scripts/train_transition.py --loss blend, on the data channels instead of the stream
function: for every lead and channel (z, t, u, v on the twelve levels) the part of the true anomaly that the best
blend of the initial anomaly and the forecast anomaly leaves unexplained, 1 - R^2 from moments pooled over the batch.
The forecast hands its change over to the daily mean of the initial day (as the transition does).
Training years 2012-2015 (OC_TRAIN_YEARS), the dev year 2016 picks the saved state.

    python scripts/train_primitive.py --out runs/primitive/train --leads 1 2 3 5 --steps 120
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
from ontocore import primitive as PE  # noqa: E402
from ontocore.lean import LeanData  # noqa: E402

TRAIN, DEV = [int(y) for y in os.environ.get("OC_TRAIN_YEARS", "2012 2013 2014 2015").split()], 2016
LOSS_CHANNELS = [C.IDX[f"{v}{p}"] for v in "ztuv" for p in C.LEVELS_HPA]


def moments(runner, days, leads, w, chans=LOSS_CHANNELS):
    """{lead: (channels, 6)}: <a0 a0>, <a0 ap>, <ap ap>, <a0 at>, <ap at>, <at at> of the initial anomaly a0, the
    forecast anomaly ap and the true one at, all from the climatology of the valid day."""
    data = runner.data
    fc = runner.forecast(days, leads)
    out = {}
    for L in leads:
        cl = torch.as_tensor(np.asarray(data.clim(days + L)[:, chans], np.float32))
        at = torch.as_tensor(np.asarray(data.x[days + L][:, chans], np.float32)) - cl
        a0 = torch.as_tensor(np.asarray(data.x[days][:, chans], np.float32)) - cl
        ap = fc[L][:, chans] - cl
        m = lambda x, y: (x.double() * y.double() * w).sum((0, 2, 3))  # noqa: E731
        out[L] = torch.stack([m(a0, a0), m(a0, ap), m(ap, ap), m(a0, at), m(ap, at), m(at, at)], -1)
    return out


def unexplained(mom, ridge=1e-6):
    m11, m12, m22, r1, r2, yy = mom.unbind(-1)
    m11, m22 = m11 * (1 + ridge), m22 * (1 + ridge)
    det = m11 * m22 - m12 ** 2
    return 1 - (r1 ** 2 * m22 - 2 * r1 * r2 * m12 + r2 ** 2 * m11) / (det * yy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="core.pt of an earlier run to continue")
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 2, 3, 5])
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--every", type=int, default=3, help="every n-th training day")
    ap.add_argument("--dev_days", type=int, default=40)
    ap.add_argument("--dev_every", type=int, default=30)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n_sub", type=int, default=48)
    ap.add_argument("--nu4", type=float, default=3.0e17)
    ap.add_argument("--start-hour", type=int, default=0, choices=[0, 18])
    ap.add_argument("--share", default="level", choices=PE.SHARE,
                    help="how far the details reach below the shared factor of a schema: schema (none: 6 factors "
                         "and one return rate), equation (per term of an equation), level (per level too)")
    ap.add_argument("--detail-weight", type=float, default=0.0,
                    help="weight of the mean square of the learned details in the loss (keeps a detail at the "
                         "schema's value unless the forecast asks for more)")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many steps (quick check)")
    ap.add_argument("--wild", type=float, default=100.0,
                    help="skip a batch whose forecast anomaly has more than this many times the variance of the "
                         "true anomaly in some channel and lead (a forecast close to blowing up)")
    ap.add_argument("--no-revert", dest="revert", action="store_false",
                    help="keep the state when a dev forecast runs away (default: go back to the best finite state "
                         "and halve the learning rate)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_flush_denormal(True)  # numbers below 1e-38 are 0: on a CPU they make arithmetic a hundred times slower
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)  # noqa: E731
    data = LeanData(a.data, TRAIN + [DEV], TRAIN)
    cfg = {"n_sub": a.n_sub, "nu4": a.nu4, "start_hour": a.start_hour, "share": a.share}
    if a.init:
        ck = torch.load(a.init, weights_only=False)
        cfg.update({k: v for k, v in ck["config"].items() if k not in ("start_hour", "share")})
        cfg["start_hour"], cfg["share"] = a.start_hour, a.share
    model = PE.build(data, **cfg)
    if a.init:
        model.load_state_dict(PE.upgrade(ck["state"]))
        model.set_share(a.share)
        log(f"started from {a.init} (dev {ck.get('dev')})")
    runner = PE.Forecaster(model, data)
    w = torch.as_tensor(data.grid.w)[None, None].double()
    hi = max(a.leads)
    tr = data.days(TRAIN, hi=hi)
    tr = tr[data.train[tr + hi]][::a.every]
    dev = data.days([DEV], hi=hi)
    dev = dev[np.linspace(0, len(dev) - 1, a.dev_days).astype(int)]
    rng = np.random.default_rng(0)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: 0.1 + 0.45 * (1 + np.cos(np.pi * min(k, a.steps) / max(a.steps, 1))))

    def pooled(per):
        return sum(per[L].mean() for L in a.leads) / len(a.leads)

    def on_dev():
        with torch.no_grad():
            tot = None
            for i in range(0, len(dev), 10):
                mom = moments(runner, dev[i:i + 10], a.leads, w)
                tot = mom if tot is None else {L: tot[L] + mom[L] for L in a.leads}
            per = {L: unexplained(tot[L]).numpy() for L in a.leads}
        return float(pooled(per)), per

    d0, per0 = on_dev()
    log(f"start: dev unexplained part of the blend {d0:.4f} | by lead " + " ".join(f"{L}d {per0[L].mean():.3f}" for L in a.leads))
    hist, best = [{"step": 0, "dev": d0, "by_lead": {L: float(per0[L].mean()) for L in a.leads}}], (d0, 0)
    torch.save({"config": cfg, "state": model.state_dict(), "step": 0, "dev": d0}, os.path.join(a.out, "core.pt"))
    order, k = rng.permutation(len(tr)), 0
    for step in range(1, a.steps + 1):
        if k + a.batch > len(order):
            order, k = rng.permutation(len(tr)), 0
        days = np.sort(tr[order[k:k + a.batch]])
        k += a.batch
        opt.zero_grad()
        mom = moments(runner, days, a.leads, w)
        rel = {L: unexplained(mom[L]) for L in a.leads}
        loss = pooled(rel) + a.detail_weight * model.details()
        if not torch.isfinite(loss):
            log(f"step {step}: loss not finite, batch skipped")
            continue
        wild = max(float((mom[L][:, 2] / mom[L][:, 5]).max()) for L in a.leads)
        if wild > a.wild:  # the forecast anomaly far beyond any true one: a forecast close to blowing up
            log(f"step {step}: forecast anomaly {wild:.0f} times the variance of the true one, batch skipped")
            del loss, rel, mom
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        msg = f"step {step}/{a.steps} train {float(loss):.4f} " + " ".join(f"{L}d {float(rel[L].mean()):.3f}" for L in a.leads)
        if step % a.dev_every == 0 or step == a.steps or (a.limit and step == a.limit):
            d, per = on_dev()
            hist.append({"step": step, "dev": d, "train": float(loss), "by_lead": {L: float(per[L].mean()) for L in a.leads}})
            msg += f" | dev {d:.4f} " + " ".join(f"{L}d {per[L].mean():.3f}" for L in a.leads)
            if d < best[0]:
                best = (d, step)
                torch.save({"config": cfg, "state": model.state_dict(), "step": step, "dev": d},
                           os.path.join(a.out, "core.pt"))
            elif not np.isfinite(d) and a.revert:
                # a dev forecast ran away: go on from the best finite state with half the learning rate (the
                # moments of Adam start again, they point the way that led there)
                model.load_state_dict(torch.load(os.path.join(a.out, "core.pt"), weights_only=False)["state"])
                opt.state.clear()
                sched.base_lrs = [b * 0.5 for b in sched.base_lrs]
                msg += f" | back to the state of step {best[1]}, learning rate halved"
            json.dump({"args": vars(a), "history": hist, "best": {"dev": best[0], "step": best[1]},
                       "learned": model.describe(), "seconds": time.time() - t0},
                      open(os.path.join(a.out, "train.json"), "w"), indent=1)
        log(msg)
        del loss, rel, mom
        if a.limit and step >= a.limit:
            break


if __name__ == "__main__":
    main()
