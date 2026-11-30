"""ULTRA (Galkin et al., ICLR 2024) as a frozen candidate generator, zero-shot, on the CPU.

The ontology becomes a knowledge graph: equations, terms, factors, operators, quantities and classes are entities;
hasTerm, hasFactor, hasOperator, ofQuantity, sliceOf, tendencyOf, type, subClassOf, rejectedFor and retractedFrom
are relations (+ inverses). Every candidate term of the equation enters as an entity with its factor edges only.
ULTRA answers the query (equation, hasTerm, ?) and the candidates are ranked by its score. The checkpoint
(ultra_50g) is loaded once and never updated.

Runs with a PyTorch environment that has torch_geometric; torch_scatter and ULTRA's fused CUDA kernel are not
needed (a pure-torch scatter shim and PyG's unfused message passing are used instead).
ULTRA_ROOT: the ULTRA repository (default: ../ULTRA next to this repository).
"""
import os
import sys
import types

import numpy as np

from .onto import TC, Onto, signature

RELS = ["hasTerm", "hasFactor", "hasOperator", "ofQuantity", "sliceOf", "tendencyOf", "type", "subClassOf",
        "rejectedFor", "retractedFrom"]
_MODEL = None


def _scatter_shim():
    import torch

    def _bcast(index, src, dim):
        dim = dim % src.dim()
        if index.dim() == 1:
            shape = [1] * src.dim()
            shape[dim] = -1
            index = index.view(shape)
        return index.expand_as(src), dim

    def scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
        index, dim = _bcast(index, src, dim)
        size = list(src.shape)
        size[dim] = dim_size if dim_size is not None else (int(index.max()) + 1 if index.numel() else 0)
        red = {"sum": "sum", "add": "sum", "mean": "mean", "max": "amax", "min": "amin", "mul": "prod"}[reduce]
        res = src.new_zeros(size)
        return res.scatter_reduce(dim, index, src, red, include_self=False)

    def scatter_add(src, index, dim=-1, out=None, dim_size=None):
        return scatter(src, index, dim, None, dim_size, "sum")

    def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
        return scatter(src, index, dim, None, dim_size, "mean")

    def scatter_max(src, index, dim=-1, out=None, dim_size=None):
        return scatter(src, index, dim, None, dim_size, "max"), None

    def scatter_min(src, index, dim=-1, out=None, dim_size=None):
        return scatter(src, index, dim, None, dim_size, "min"), None

    def scatter_softmax(src, index, dim=-1, dim_size=None):
        m = scatter(src, index, dim, None, dim_size, "max")
        idx, d = _bcast(index, src, dim)
        e = (src - m.gather(d, idx)).exp()
        return e / scatter(e, index, dim, None, dim_size, "sum").gather(d, idx)

    def scatter_log_softmax(src, index, dim=-1, dim_size=None):
        return scatter_softmax(src, index, dim, dim_size).log()

    mod = types.ModuleType("torch_scatter")
    for f in (scatter, scatter_add, scatter_mean, scatter_max, scatter_min):
        setattr(mod, f.__name__, f)
    comp = types.ModuleType("torch_scatter.composite")
    comp.scatter_softmax, comp.scatter_log_softmax = scatter_softmax, scatter_log_softmax
    mod.composite = comp
    sys.modules.setdefault("torch_scatter", mod)
    sys.modules.setdefault("torch_scatter.composite", comp)


def _load():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    import torch
    _scatter_shim()
    root = os.environ.get("ULTRA_ROOT", os.path.join(os.path.dirname(__file__), "..", "..", "ULTRA"))
    sys.path.insert(0, os.path.abspath(root))
    from torch_geometric.nn.conv import MessagePassing
    from ultra import layers, tasks
    from ultra.models import Ultra

    def propagate(self, edge_index, size=None, **kw):  # unfused message passing (no CUDA kernel)
        return MessagePassing.propagate(self, edge_index, size, **kw)
    layers.GeneralizedRelationalConv.propagate = propagate
    cfg = dict(input_dim=64, hidden_dims=[64] * 6, message_func="distmult", aggregate_func="sum", short_cut=True,
               layer_norm=True)
    model = Ultra(rel_model_cfg=dict(cfg, **{"class": "RelNBFNet"}), entity_model_cfg=dict(cfg, **{"class": "EntityNBFNet"}))
    state = torch.load(os.path.join(root, "ckpts", "ultra_50g.pth"), map_location="cpu")
    model.load_state_dict(state["model"])
    model.eval()
    _MODEL = (model, tasks)
    return _MODEL


def graph_of(o: Onto, eq, cands):
    """(entity ids, triples (h, r, t) as index arrays, candidate entity ids)."""
    g = o.g
    ent, trip = {}, []

    def e(x):
        return ent.setdefault(str(x), len(ent))
    pred = {TC[r]: r for r in RELS if r not in ("type", "subClassOf", "rejectedFor", "retractedFrom")}
    from rdflib import RDF, RDFS
    pred[RDF.type], pred[RDFS.subClassOf] = "type", "subClassOf"
    keep_types = {TC[c] for c in ("Quantity", "Operator", "Factor", "Term", "Equation", "PrognosticVariable",
                                  "DiagnosticVariable", "CoordinateField", "Constant")}
    for s, p, ob in g:
        if p not in pred:
            continue
        if pred[p] in ("type", "subClassOf") and ob not in keep_types:
            continue
        trip.append((e(s), RELS.index(pred[p]), e(ob)))
    for t in o.terms(status=None):  # rejected and retracted knowledge stays visible as feedback
        if t.status in ("Rejected", "Retracted"):
            trip.append((e(TC[t.tid]), RELS.index("rejectedFor" if t.status == "Rejected" else "retractedFrom"),
                         e(TC[f"eq_{t.eq}"])))
    cid = []
    for f in cands:
        c = e(f"cand:{eq}:{signature(f)}")
        cid.append(c)
        for op, q, p in f:
            fac = TC[f"fac_{op}_{q}" + (f"_p{p}" if p != 1 else "")]
            trip.append((c, RELS.index("hasFactor"), e(fac)))
            trip.append((e(fac), RELS.index("hasOperator"), e(TC[f"op_{op}"])))
            trip.append((e(fac), RELS.index("ofQuantity"), e(TC[f"q_{q}"])))
    return ent, np.array(sorted(set(trip))), cid


def scores(o: Onto, eq, cands):
    import torch
    from torch_geometric.data import Data
    model, tasks = _load()
    ent, tr, cid = graph_of(o, eq, cands)
    nr = len(RELS)
    ei = torch.tensor(tr[:, [0, 2]].T, dtype=torch.long)
    et = torch.tensor(tr[:, 1], dtype=torch.long)
    data = Data(edge_index=torch.cat([ei, ei.flip(0)], 1), edge_type=torch.cat([et, et + nr]),
                num_nodes=len(ent), num_relations=2 * nr)
    data = tasks.build_relation_graph(data)
    h = ent[str(TC[f"eq_{eq}"])]
    batch = torch.tensor([[h, c, RELS.index("hasTerm")] for c in cid], dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        out = model(data, batch)
    return out[0].numpy()


def rank_ultra(o, eq, cands, seed=0):
    s = scores(o, eq, cands)
    order = np.argsort(-s, kind="stable")
    return [cands[i] for i in order]
