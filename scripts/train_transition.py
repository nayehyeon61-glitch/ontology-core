"""Learn the numbers of the transition from the error of the composed forecast (ontocore.transition_learn).

For a batch of days the stream function is moved 1, 2, ... days ahead, each day from the state the day before
left, and compared with the stream function of ERA5 on those days. The gradient of the loss reaches the steering
matrix, the deformation lengths, the relaxation times (and the coupling between levels) through every day of the
forecast. Two losses:

    mse     the error relative to persistence, averaged over levels and over the days in --leads
    blend   the part of the true anomaly that the forecast leaves unexplained once it is blended the way the
            scoring blends it (anomaly of the valid day = b1 * initial anomaly + b2 * forecast anomaly, b fitted
            in closed form): the transition is not pushed to damp itself at long leads, the blend does that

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

# the training years can be widened for a test: OC_TRAIN_YEARS="2000 2001 ... 2015"
TRAIN, DEV = [int(y) for y in os.environ.get("OC_TRAIN_YEARS", "2012 2013 2014 2015").split()], 2016


def loss_of(core, fields, days, leads, w):
    """(loss, {lead: error relative to persistence, per level})."""
    z0 = fields.zeta0(days)
    with torch.no_grad():
        psi0 = core.inverse(fields.zeta(days))
        truth = {L: core.inverse(fields.zeta(days + L)) for L in leads}
    psi = core(z0, fields.clim(days, max(leads)), leads, src=fields.sources(days), mem=fields.memory(days))
    rel = {}
    for L in leads:
        num = ((psi[L] - truth[L]) ** 2 * w).mean((0, 2, 3))
        den = ((truth[L] - psi0) ** 2 * w).mean((0, 2, 3))
        rel[L] = num / den
    return torch.stack([v.mean() for v in rel.values()]).mean(), rel


def moments(core, fields, days, leads, w):
    """{lead: (levels, 6)} second moments of the blend: with a0 the initial anomaly, ap the forecast anomaly and
    at the true one (all from the climatology of the valid day): <a0 a0>, <a0 ap>, <ap ap>, <a0 at>, <ap at>, <at at>."""
    z0 = fields.zeta0(days)
    zc = fields.clim(days, max(leads))
    with torch.no_grad():
        psi0 = core.inverse(fields.zeta(days))  # the initial anomaly of the blend: the daily mean
    psi = core(z0, zc, leads, src=fields.sources(days), mem=fields.memory(days))
    out = {}
    for L in leads:
        with torch.no_grad():
            pc = core.inverse(zc[:, L])
            at = core.inverse(fields.zeta(days + L)) - pc
            a0 = psi0 - pc
        ap = psi[L] - pc
        m = lambda x, y: (x.double() * y.double() * w).sum((0, 2, 3))  # noqa: E731  (psi^2 summed: beyond float32)
        out[L] = torch.stack([m(a0, a0), m(a0, ap), m(ap, ap), m(a0, at), m(ap, at), m(at, at)], -1)
    return out


def unexplained(mom, ridge=1e-6):
    """(levels,) 1 - R^2 of the two-predictor blend from its moments."""
    m11, m12, m22, r1, r2, yy = mom.unbind(-1)
    m11, m22 = m11 * (1 + ridge), m22 * (1 + ridge)
    det = m11 * m22 - m12 ** 2
    return 1 - (r1 ** 2 * m22 - 2 * r1 * r2 * m12 + r2 ** 2 * m11) / (det * yy)


def batch_for(peak1, peak2, total, used, frac=0.7, most=16):
    """The batch whose training step fits in frac of a GPU's memory, from the peaks of a step at batch 1 and 2
    (bytes above what was allocated before the step), the memory of the GPU and what is allocated already."""
    per = max(peak2 - peak1, 1)
    rest = max(peak1 - per, 0)
    return max(1, min(most, int((frac * total - used - rest) // per))), per, rest


def auto_batch(train_loss, days, params, most=16, frac=0.7, log=print):
    """--batch auto: one training step at batch 1 and one at 2 (no update) measure the memory of a day of the batch
    on the GPU; the batch then fills about frac of it. Without a GPU: 4."""
    if TL.DEVICE.type != "cuda":
        log("batch auto: no GPU, batch 4")
        return 4
    peaks = []
    for b in (1, 2):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(TL.DEVICE)
        before = torch.cuda.memory_allocated(TL.DEVICE)
        loss, _ = train_loss(np.sort(days[:b]))
        loss.backward()
        for p in params:
            p.grad = None
        del loss
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated(TL.DEVICE) - before)
    total = torch.cuda.get_device_properties(TL.DEVICE).total_memory
    batch, per, rest = batch_for(peaks[0], peaks[1], total, torch.cuda.memory_allocated(TL.DEVICE), frac, most)
    log(f"batch auto: {per / 2 ** 30:.2f} GB per day of the batch, {rest / 2 ** 30:.2f} GB besides, "
        f"{total / 2 ** 30:.0f} GB on {torch.cuda.get_device_name(TL.DEVICE)}: batch {batch}")
    return batch


def from_ontology(path, data, root, log):
    """{"config", "state"} of the model compiled from an ontology on the grid of the data, as a core.pt holds them."""
    from ontocore import dynamics, pso
    from ontocore.onto import Onto
    o = Onto.load(path)
    orog = np.load(os.path.join(root, "static.npz"))["orog"] / 9.80665  # height of the surface, m
    core = dynamics.core_of(o, data.grid, orog=orog)
    cfg = {"n_sub": core.n_sub, "nu4": core.nu4, "processes": list(core.processes), "start_hour": core.start_hour}
    if "orography" in core.processes:
        cfg["orog"] = orog.tolist()
    if core.couple > 0:
        cfg.update(couple=core.couple, stab=list(core.stab))
    log(f"compiled from {path} (mesh {pso.mesh(o)}) on the grid {data.grid.H} x {data.grid.W}: "
        f"n_sub {core.n_sub}, nu4 {core.nu4:.3g}, processes {cfg['processes']}, start {core.start_hour} UTC")
    return {"config": cfg, "state": TL.cpu_state(core), "dev": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625")
    ap.add_argument("--out", required=True)
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 2, 3, 5])
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--every", type=int, default=3, help="every n-th training day")
    ap.add_argument("--batch", type=lambda x: x if x == "auto" else int(x), default=8,
                    help="days per step, or auto: as many as fill --gpu-frac of the GPU's memory (at most --batch-max)")
    ap.add_argument("--batch-max", type=int, default=16)
    ap.add_argument("--gpu-frac", type=float, default=0.7)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--sub", type=int, default=None, help="substeps per day (default 12; from an ontology: its own, moved to the grid of the data)")
    ap.add_argument("--mu_km", type=float, default=2000.0)
    ap.add_argument("--relax_days", type=float, default=30.0)
    ap.add_argument("--nu4", type=float, default=None, help="hyperdiffusion, m^4/s (default 2e16; from an ontology: its own, moved to the grid of the data)")
    ap.add_argument("--dev_days", type=int, default=40)
    ap.add_argument("--dev_every", type=int, default=15, help="steps between checks on the dev year")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many steps (quick check)")
    ap.add_argument("--freeze", nargs="*", default=[], choices=["S", "mu", "r"])
    ap.add_argument("--loss", default="mse", choices=["mse", "blend"])
    ap.add_argument("--init", default=None, help="core.pt to start from (numbers it does not hold keep their first value), "
                                                 "or an ontology (.ttl) with the dynamics layer: the model compiled "
                                                 "from it on the grid of the data (dynamics.core_of)")
    ap.add_argument("--device", default=os.environ.get("OC_DEVICE", "cpu"), help="cpu or cuda")
    ap.add_argument("--couple", type=float, default=0.0,
                    help="first value of the learned factor on the stretching coupling between levels (0: none)")
    ap.add_argument("--processes", nargs="*", default=[], choices=list(TL.PROCESSES),
                    help="processes added to the transition (entities of the dynamics layer); their numbers start "
                         "at no effect")
    ap.add_argument("--layers", type=int, default=0, choices=[0, *TL.LAYER_EDGES],
                    help="classes of layers: the levels share deformation length and return time within a class, "
                         "and the pressures where a class ends are learned (0: every level has its own numbers)")
    ap.add_argument("--lr-new", type=float, default=None,
                    help="learning rate of the numbers that --init does not hold (default: --lr)")
    ap.add_argument("--steps", type=int, default=0, help="number of steps (default: from --epochs)")
    ap.add_argument("--level-weights", type=float, nargs="+", default=None,
                    help="weight of each level in the loss and in the choice on the dev year (default: equal)")
    ap.add_argument("--lead-weights", type=float, nargs="+", default=None,
                    help="weight of each lead in the loss and in the choice on the dev year (default: equal)")
    ap.add_argument("--start-hour", type=int, default=None, choices=[0, 18],
                    help="18: the transition starts from 18 UTC of the initial day and forecasts the mean of the four "
                         "times of a day (needs data/<year>_6h.npy); default: as the --init model, else 0")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    TL.set_device(a.device)
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    log = lambda s: print(s, flush=True)  # noqa: E731
    data = LeanData(a.data, TRAIN + [DEV], TRAIN)
    ck = None
    if a.init and a.init.endswith(".ttl"):  # the model compiled from the ontology, on the grid of the data
        ck = from_ontology(a.init, data, a.data, log)
    elif a.init:
        ck = torch.load(a.init, weights_only=False, map_location="cpu")
    cfg = {"n_sub": a.sub or (ck["config"]["n_sub"] if ck and a.init.endswith(".ttl") else 12),
           "nu4": a.nu4 or (ck["config"]["nu4"] if ck and a.init.endswith(".ttl") else 2.0e16),
           "mu_km": a.mu_km, "relax_days": a.relax_days}
    if a.couple > 0:  # static stability between levels from the mean temperature profile of the training years
        Tm = np.array([(data._clim[:, c] * data.grid.w[None]).mean() for c in np.arange(C.NCH)[C.lev("t")]])
        cfg.update(couple=a.couple, stab=[float(x) for x in TL.stability(Tm)])
        log("static stability between levels (1e-6 m2 s-2 Pa-2): " + " ".join(f"{x * 1e6:.2f}" for x in cfg["stab"]))
    if a.processes:
        cfg["processes"] = list(a.processes)
        if "orography" in a.processes:  # height of the surface in m (the archive holds its geopotential)
            cfg["orog"] = (np.load(os.path.join(a.data, "static.npz"))["orog"] / 9.80665).tolist()
    new = []
    if a.init:
        if not a.couple and ck["config"].get("couple"):  # the structure of the model that is continued
            cfg.update(couple=ck["config"]["couple"], stab=ck["config"]["stab"])
        for k in ("processes", "orog"):
            if k in ck["config"] and k not in cfg:
                cfg[k] = ck["config"][k]
        if ck["config"].get("processes"):
            cfg["processes"] = sorted(set(cfg.get("processes", [])) | set(ck["config"]["processes"]))
        if ck["config"].get("layers") and not a.layers:
            cfg["layers"] = ck["config"]["layers"]
    if a.layers:
        cfg["layers"] = a.layers
    start = a.start_hour if a.start_hour is not None else (ck["config"].get("start_hour", 0) if a.init else 0)
    if start:
        cfg["start_hour"] = start
    core = TL.Core(data.grid, **cfg)
    if a.init:
        if cfg.get("layers") and not ck["config"].get("layers"):  # the classes start from the means of their members
            missing = core.tie_from(ck["state"])
        else:
            missing = list(core.load_state_dict(ck["state"], strict=False).missing_keys)
        new = [k for k in missing if k in dict(core.named_parameters())]
        log(f"started from {a.init} (dev {ck.get('dev')}); not in it: {missing}")
    fields = TL.Fields(core, data)
    for name, p in (("S", core.S), ("mu", core.raw_mu2), ("r", core.raw_r)):
        p.requires_grad_(name not in a.freeze)
    w = torch.as_tensor(data.grid.w, device=TL.DEVICE)[None, None]
    wlev = torch.tensor(a.level_weights or [1.0] * len(C.LEVELS_HPA), dtype=torch.float64, device=TL.DEVICE)
    wlead = torch.tensor(a.lead_weights or [1.0] * len(a.leads), dtype=torch.float64)
    wlev, wlead = wlev / wlev.sum(), wlead / wlead.sum()
    i500 = list(C.LEVELS_HPA).index(500)

    def pooled(rel):
        """One number from {lead: (levels,)}: the weighted mean over levels and leads."""
        return sum(float(wl) * (torch.as_tensor(rel[L], device=TL.DEVICE).double() * wlev).sum()
                   for wl, L in zip(wlead, a.leads))

    hi = max(a.leads)
    tr = data.days(TRAIN, hi=hi)
    tr = tr[data.train[tr + hi]][::a.every]
    dev = data.days([DEV], hi=hi)
    dev = dev[np.linspace(0, len(dev) - 1, a.dev_days).astype(int)]
    rng = np.random.default_rng(0)
    named = [(k, p) for k, p in core.named_parameters() if p.requires_grad]
    groups = [{"params": [p for k, p in named if k not in new], "lr": a.lr}]
    if new:
        groups.append({"params": [p for k, p in named if k in new], "lr": a.lr_new or a.lr})
    opt = torch.optim.Adam(groups)

    def train_loss(days):
        if a.loss == "blend":
            mom = moments(core, fields, days, a.leads, w)
            rel = {L: unexplained(mom[L]) for L in a.leads}
            return pooled(rel), rel
        rel = loss_of(core, fields, days, a.leads, w)[1]
        return pooled(rel), rel

    if a.batch == "auto":
        a.batch = auto_batch(train_loss, tr, [p for _, p in named], a.batch_max, a.gpu_frac, log)
    steps = a.steps or int(a.epochs * len(tr) / a.batch)
    floor = [0.1 * g["lr"] for g in groups]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [
        (lambda k, f=f, g=g: (f + 0.5 * (g["lr"] - f) * (1 + np.cos(np.pi * min(k, steps) / max(steps, 1)))) / g["lr"])
        for f, g in zip(floor, groups)])  # a cosine from each group's rate down to a tenth of it

    def on_dev():
        with torch.no_grad():
            if a.loss == "blend":  # moments pooled over the dev days, then one blend per lead and level
                tot = None
                for i in range(0, len(dev), 20):
                    mom = moments(core, fields, dev[i:i + 20], a.leads, w)
                    tot = mom if tot is None else {L: tot[L] + mom[L] for L in a.leads}
                per = {L: unexplained(tot[L]).cpu().numpy() for L in a.leads}
                return float(pooled(per)), per
            tot, per = [], {L: [] for L in a.leads}
            for i in range(0, len(dev), 20):
                l, rel = loss_of(core, fields, dev[i:i + 20], a.leads, w)
                tot.append(float(l) * len(dev[i:i + 20]))
                for L in a.leads:
                    per[L].append(rel[L].cpu().numpy() * len(dev[i:i + 20]))
        per = {L: (np.sum(v, 0) / len(dev)) for L, v in per.items()}
        return float(pooled(per)), per

    t0 = time.time()
    d0, per0 = on_dev()
    log(f"start: dev {'unexplained part of the blend' if a.loss == 'blend' else 'error relative to persistence'} {d0:.4f} | by lead " +
        " ".join(f"{L}d {per0[L].mean():.3f}" for L in a.leads) + f" | {time.time() - t0:.0f}s")
    hist, best = [{"step": 0, "dev": d0, "by_lead": {L: float(per0[L].mean()) for L in a.leads}}], (d0, 0)
    torch.save({"config": cfg, "state": TL.cpu_state(core), "step": 0, "dev": d0}, os.path.join(a.out, "core.pt"))
    order, k = rng.permutation(len(tr)), 0
    for step in range(1, steps + 1):
        if k + a.batch > len(order):
            order, k = rng.permutation(len(tr)), 0
        days = np.sort(tr[order[k:k + a.batch]])
        k += a.batch
        opt.zero_grad()
        loss, rel = train_loss(days)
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
                         "by_lead": {L: float(per[L].mean()) for L in a.leads},
                         "by_lead_500": {L: float(per[L][i500]) for L in a.leads}})
            msg += f" | dev {d:.4f} " + " ".join(f"{L}d {per[L].mean():.3f}" for L in a.leads) + \
                " | 500 hPa " + " ".join(f"{per[L][i500]:.3f}" for L in a.leads)
            if d < best[0]:
                best = (d, step)
                torch.save({"config": cfg, "state": TL.cpu_state(core), "step": step, "dev": d,
                            "dev_by_lead_level": {L: per[L].tolist() for L in a.leads}},
                           os.path.join(a.out, "core.pt"))
            json.dump({"args": vars(a), "history": hist, "best": {"dev": best[0], "step": best[1]},
                       "learned": core.describe(), "seconds": time.time() - t0},
                      open(os.path.join(a.out, "train.json"), "w"), indent=1)
        log(msg + f" | {time.time() - t0:.0f}s")
        del loss, rel  # the graph of this step is freed before the next one is built (half the peak memory)
        if a.limit and step >= a.limit:
            break
    if cfg.get("layers"):  # judged and stored: the model with every level in exactly one class
        ck = torch.load(os.path.join(a.out, "core.pt"), weights_only=False, map_location="cpu")
        core.load_state_dict(ck["state"])
        core.hard = True
        d, per = on_dev()
        cfg["hard"] = True
        torch.save({"config": cfg, "state": TL.cpu_state(core), "step": ck["step"], "dev": d, "dev_soft": ck["dev"],
                    "dev_by_lead_level": {L: per[L].tolist() for L in a.leads}}, os.path.join(a.out, "core.pt"))
        rec = json.load(open(os.path.join(a.out, "train.json")))
        rec.update(hard={"dev": d, "by_lead": {L: float(per[L].mean()) for L in a.leads}}, learned=core.describe())
        json.dump(rec, open(os.path.join(a.out, "train.json"), "w"), indent=1)
        log(f"with every level in one class: dev {d:.4f} " + " ".join(f"{L}d {per[L].mean():.3f}" for L in a.leads)
            + " | classes " + json.dumps(core.describe()["layer_classes"]["members"]))
    log(f"best dev {best[0]:.4f} at step {best[1]} (start {d0:.4f})")


if __name__ == "__main__":
    main()
