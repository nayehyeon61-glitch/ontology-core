"""Multi-lead evidence (Gram matrices) for the LLM tendency core, cached in runs/cache_leads/.

    python scripts/prep_llm_evidence.py
The test year (2017) is not loaded."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ontocore import propose  # noqa: E402
from ontocore.data import Data  # noqa: E402
from ontocore.llm_leads import evidence_leads  # noqa: E402
from ontocore.onto import EQUATION_VARS, Onto  # noqa: E402

TRAIN, DEV = [2012, 2013, 2014, 2015], 2016


def features(o, eq):
    pool, _ = propose.pool(o, eq)
    return [t.factors for t in o.terms(eq)] + pool


def main(data_dir="data/era5_5p625", cache="runs/cache_leads"):
    data = Data(data_dir, TRAIN + [DEV], TRAIN)
    o = Onto.v000()
    Q = o.quantities()
    tr, dev = data.days(TRAIN, hi=10), data.days([DEV], hi=10)
    tr = tr[data.train[tr + 10]]  # every lead target of a training day stays in the training years
    print(f"train days {len(tr)}, dev days {len(dev)}", flush=True)
    for eq in EQUATION_VARS:
        evidence_leads(data, Q, eq, features(o, eq), cache, tr, dev, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
