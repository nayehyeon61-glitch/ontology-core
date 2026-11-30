"""Quick look at a transition on the dev year: the part of the stream-function anomaly that the blended forecast
leaves unexplained, per lead (all levels and 500 hPa), for one forecast or for the mean of an ensemble.

    python scripts/transition_dev.py --core runs/transition_learn10/core.pt --ens 1 8 --eps 0.2
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ontocore import contract as C  # noqa: E402
from ontocore import transition_learn as TL  # noqa: E402
from ontocore.lean import LeanData  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/era5_5p625")
    ap.add_argument("--core", required=True, nargs="+")
    ap.add_argument("--ens", type=int, nargs="+", default=[1])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.2])
    ap.add_argument("--leads", type=int, nargs="+", default=[1, 3, 5, 7, 10])
    ap.add_argument("--every", type=int, default=2, help="every n-th initial condition of the dev year")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    data = LeanData(a.data, [2012, 2013, 2014, 2015, 2016], [2012, 2013, 2014, 2015])
    days = data.ics(2016)[::a.every]
    w = data.grid.w[None, None].astype(np.float64)
    k500 = C.LEVELS_HPA.index(500)
    for path in a.core:
        core = TL.load(path, data)
        for n in a.ens:
            for eps in (a.eps if n > 1 else a.eps[:1]):
                t0 = time.time()
                lr = TL.Learned(core, data, a.batch, n, eps)
                mom = {L: np.zeros((C.NLEV, 6)) for L in a.leads}
                for i in range(0, len(days), a.batch):
                    d = days[i:i + a.batch]
                    dpsi = lr.advance_days(d, a.leads)
                    with torch.no_grad():
                        psi0 = core.inverse(lr.fields.zeta(d)).numpy().astype(np.float64)
                        zc = lr.fields.clim(d, max(a.leads))
                        for L in a.leads:
                            pc = core.inverse(zc[:, L]).numpy().astype(np.float64)
                            at = core.inverse(lr.fields.zeta(d + L)).numpy().astype(np.float64) - pc
                            a0, apr = psi0 - pc, psi0 + dpsi[L] - pc
                            m = lambda x, y: (x * y * w).sum((0, 2, 3))  # noqa: E731
                            mom[L] += np.stack([m(a0, a0), m(a0, apr), m(apr, apr), m(a0, at), m(apr, at), m(at, at)], -1)
                un, un0 = {}, {}
                for L in a.leads:
                    m11, m12, m22, r1, r2, yy = mom[L].T
                    un[L] = 1 - (r1 ** 2 * m22 - 2 * r1 * r2 * m12 + r2 ** 2 * m11) / ((m11 * m22 - m12 ** 2) * yy)
                    un0[L] = 1 - r1 ** 2 / (m11 * yy)  # damped persistence alone
                print(f"{path} members {n} eps {eps if n > 1 else 0}: unexplained, all levels "
                      + " ".join(f"{L}d {un[L].mean():.3f}" for L in a.leads) + " | 500 hPa "
                      + " ".join(f"{L}d {un[L][k500]:.3f}" for L in a.leads) + " | damped persistence at 500 hPa "
                      + " ".join(f"{L}d {un0[L][k500]:.3f}" for L in a.leads) + f" | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
