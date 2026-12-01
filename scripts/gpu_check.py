"""Before the long run on a GPU server: is the GPU there, does the transition give on it what it gives on the CPU,
how long does a day of forecast take, how much memory does a day of a training batch take, and so which batch and
how many hours the training will take.

    python scripts/gpu_check.py --data data/era5_1p5 --onto versions/v1.0/ontology.ttl --out runs/v2.0/gpu_check.json

The model is compiled from the ontology on the grid of the data (as train_transition --init does). The forecast of
two dev days is made on the CPU and on the GPU and compared; then forecasts of a day at a few batches are timed, and
one training step at batch 1 and at 2 measures the memory (train_transition.auto_batch). Exit 2 when --device cuda
finds no GPU.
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
from ontocore import transition_learn as TL  # noqa: E402
from ontocore.lean import LeanData  # noqa: E402
import train_transition as TT  # noqa: E402


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_1p5")
    ap.add_argument("--onto", default="versions/v1.0/ontology.ttl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 2], help="leads of the CPU/GPU comparison")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 16], help="batches whose forecast is timed")
    ap.add_argument("--train-leads", type=int, nargs="+", default=[1, 2, 3, 5, 7, 10])
    ap.add_argument("--batch-max", type=int, default=16)
    ap.add_argument("--gpu-frac", type=float, default=0.7)
    ap.add_argument("--steps", type=int, default=600, help="steps of the training, for the estimate of its hours")
    ap.add_argument("--dev-every", type=int, default=30)
    ap.add_argument("--dev-days", type=int, default=40)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    log = lambda s: print(s, flush=True)  # noqa: E731
    rep = {"device": a.device, "torch": torch.__version__}
    if a.device.startswith("cuda"):
        if not torch.cuda.is_available():
            log("no GPU: torch.cuda.is_available() is False (torch built without CUDA, or no driver)")
            sys.exit(2)
        props = torch.cuda.get_device_properties(torch.device(a.device))
        rep.update(gpu=props.name, gpu_memory_GB=round(props.total_memory / 2 ** 30, 1), cuda=torch.version.cuda)
        log(f"GPU {props.name}, {rep['gpu_memory_GB']} GB, CUDA {torch.version.cuda}, torch {torch.__version__}")
    data = LeanData(a.data, TT.TRAIN + [TT.DEV], TT.TRAIN)
    rep["grid"] = [data.grid.H, data.grid.W]
    ck = TT.from_ontology(a.onto, data, a.data, log)
    dev = data.days([TT.DEV], hi=max(a.leads))[:2]

    def model(device):
        TL.set_device(device)
        core = TL.Core(data.grid, **ck["config"])
        core.load_state_dict(ck["state"])
        return core.eval()

    # 1 the same forecast on the CPU and on the device
    t0 = time.time()
    on_cpu = TL.Learned(model("cpu"), data, 2).advance_days(dev, a.leads)
    t_cpu = time.time() - t0
    core = model(a.device)
    dv = TL.DEVICE
    learned = TL.Learned(core, data, 2)
    learned.advance_days(dev, [1])  # the first call on a GPU compiles its kernels
    sync(dv)
    t0 = time.time()
    on_dev = learned.advance_days(dev, a.leads)
    sync(dv)
    diff = {L: float(np.abs(on_dev[L] - on_cpu[L]).max() / np.abs(on_cpu[L]).max()) for L in a.leads}
    rep["forecast_relative_difference_cpu_vs_device"] = diff
    rep["seconds_2_days_x_2_samples"] = {"cpu": round(t_cpu, 1), "device": round(time.time() - t0, 1)}
    log(f"CPU vs {a.device}: largest relative difference by lead {diff}; "
        f"seconds for 2 days x {max(a.leads)} leads: CPU {t_cpu:.1f}, {a.device} {rep['seconds_2_days_x_2_samples']['device']}")
    ok = all(v < 1e-3 for v in diff.values())
    rep["same_forecast"] = ok

    # 2 seconds per day of forecast and sample, by batch (no gradients)
    rep["seconds_per_sample_day"] = {}
    for b in a.batches if dv.type == "cuda" else []:
        days = np.resize(data.days([TT.DEV], hi=1), b)
        learned.batch = b
        sync(dv)
        t0 = time.time()
        learned.advance_days(days, [1])
        sync(dv)
        rep["seconds_per_sample_day"][b] = round((time.time() - t0) / b, 4)
        log(f"forecast of a day at batch {b}: {(time.time() - t0) / b:.3f} s per sample")

    # 3 memory of a training step and the batch it allows; the hours of the training
    fields = learned.fields
    w = torch.as_tensor(data.grid.w, device=dv)[None, None]
    hi = max(a.train_leads)
    tr = data.days(TT.TRAIN, hi=hi)
    tr = tr[data.train[tr + hi]]
    params = [p for p in core.parameters() if p.requires_grad]

    def train_loss(days):
        mom = TT.moments(core, fields, days, a.train_leads, w)
        rel = {L: TT.unexplained(mom[L]) for L in a.train_leads}
        return sum(r.mean() for r in rel.values()) / len(rel), rel

    core.train()
    batch = TT.auto_batch(train_loss, tr, params, a.batch_max, a.gpu_frac, log)
    rep["batch"] = batch
    if dv.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dv)
        sync(dv)
        t0 = time.time()
        loss, _ = train_loss(np.sort(tr[:batch]))
        loss.backward()
        sync(dv)
        step = time.time() - t0
        for p in params:
            p.grad = None
        peak = torch.cuda.max_memory_allocated(dv) / 2 ** 30
        per_day = rep["seconds_per_sample_day"].get(max(a.batches), step / batch / hi / 3)
        dev_s = a.dev_days * hi * per_day
        hours = (a.steps * step + (a.steps // a.dev_every + 1) * dev_s) / 3600
        rep.update(seconds_per_training_step=round(step, 1), peak_GB_training_step=round(peak, 1),
                   training_hours_estimate=round(hours, 1))
        log(f"training step at batch {batch}, leads {a.train_leads}: {step:.1f} s, peak {peak:.1f} GB; "
            f"{a.steps} steps with dev checks every {a.dev_every}: about {hours:.1f} hours")
    # only a check that passed is written where run.sh looks for it (a failed one would be skipped on the next start)
    json.dump(rep, open(a.out if ok else a.out + ".failed", "w"), indent=1)
    log(json.dumps(rep, indent=1))
    if not ok:
        log(f"the forecast on {a.device} differs from the CPU's: stop and look before the long run ({a.out}.failed)")
        sys.exit(1)


if __name__ == "__main__":
    main()
