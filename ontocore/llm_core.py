"""LLM tendency core: a frozen language model reads the ontology and gives the tendency.

    ontology O_t (Turtle)  ->  frozen LLM  ->  h_k (one vector per term)  ->  shared readout R  ->  c_k
    tendency(x) = sum_k c_k * phi_k(x)          phi_k = the term compiled from the ontology (ontocore.compile)

The LLM sees the current ontology as a Turtle prefix (quantities, operators, equations and their accepted terms)
and then one Turtle fragment per term ("eq hasTerm term . term hasFactor [operator, quantity] ..."). The hidden
states over a fragment give the term vector h_k, and the token log-likelihood of the fragment given the prefix is
the LLM's prior for that term (used to propose new terms). No LLM weight changes. The only fitted numbers are the
readout R, one row per level slot (12 pressure levels + 1 surface slot) shared by all equations and all terms:

    c_k[l] = scale_k[l] * (z_k . R[slot(l)])        z_k = PCA of h_k,  scale_k = rms(target) / rms(term)

R is the closed-form ridge solution of the daily-tendency least squares on the training Gram matrices
(ontocore.learn), so it never needs a backward pass through the LLM. The coefficients the readout produces are
written back into the ontology (tc:coefficient), so the LLM edits the ontology's numbers; new terms it proposes
are committed through the validation gate (scripts/run_llm_core.py), so it edits the structure too.
"""
import hashlib
import os
import time

import numpy as np

from . import contract as C
from .onto import EQUATION_VARS, OPERATORS, QUANTITIES, Onto, canon, n_coef, signature

N_SLOT = C.NLEV + 1


def slot_of(eq):
    """Level slots of an equation: 0..11 for the pressure levels, 12 for a surface equation."""
    return list(range(C.NLEV)) if n_coef(eq) == C.NLEV else [C.NLEV]


# ------------------------------------------------------------------------------------------------ Turtle text
HEAD = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix tc: <https://github.com/nayehyeon61-glitch/ontology-core/ns#> .

tc: a owl:Ontology ;
    rdfs:label "Tendency core ontology: primitive equations of the atmosphere as terms" .
tc:Equation a owl:Class . tc:Term a owl:Class . tc:Quantity a owl:Class . tc:Operator a owl:Class .
tc:hasTerm a owl:ObjectProperty ; rdfs:domain tc:Equation ; rdfs:range tc:Term .
tc:hasFactor a owl:ObjectProperty ; rdfs:domain tc:Term .
tc:tendencyOf a owl:ObjectProperty ; rdfs:domain tc:Equation ; rdfs:range tc:Quantity .
"""


def _q_label(o, name):
    q = o.quantities()[name]
    if q.slice_of:
        return f"{QUANTITIES[q.slice_of][4]} at {q.level} hPa"
    return QUANTITIES[name][4]


def schema_text(o: Onto):
    """Quantities and operators (the vocabulary every term is written in)."""
    out = []
    for name, q in sorted(o.quantities().items()):
        out.append(f'tc:q_{name} a tc:{q.cls} ; rdfs:label "{_q_label(o, name)}" .')
    for name, (_, _, label) in OPERATORS.items():
        out.append(f'tc:op_{name} a tc:Operator ; rdfs:label "{label}" .')
    for eq in EQUATION_VARS:
        out.append(f'tc:eq_{eq} a tc:Equation ; rdfs:label "d({eq})/dt" ; tc:tendencyOf tc:q_{eq} .')
    return "\n".join(out) + "\n"


def term_text(eq, factors, kind=None):
    """One term as a Turtle fragment (the term is a blank node of its equation)."""
    facs = " ,\n        ".join(f"[ tc:hasOperator tc:op_{op} ; tc:ofQuantity tc:q_{q}"
                               + (f" ; tc:power {p}" if p != 1 else "") + " ]" for op, q, p in canon(factors))
    kind = f' ;\n    tc:kind "{kind}"' if kind else ""
    return f"tc:eq_{eq} tc:hasTerm [ a tc:Term ;\n    tc:hasFactor {facs}{kind} ] .\n"


def ontology_text(o: Onto, with_terms=True):
    """The Turtle prefix the LLM reads: vocabulary, then every accepted term of every equation."""
    s = HEAD + "\n" + schema_text(o) + "\n"
    if with_terms:
        for eq in EQUATION_VARS:
            for t in o.terms(eq):
                s += term_text(eq, t.factors, t.kind)
    return s


# ------------------------------------------------------------------------------------------------ the LLM
class Encoder:
    """Frozen causal LM. encode(prefix, fragments) -> (term vectors, mean token log-likelihood)."""

    def __init__(self, path, layers=(8, 16), threads=None, dtype="bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype))
        self.model.eval()
        self.layers = layers
        self.path = path
        self.weights_sha = _weights_hash(path)

    def encode(self, prefix, fragments, pack_tokens=1536, log=None):
        """Prefix once (KV cache), then the fragments packed into rows of about pack_tokens tokens with a block
        mask: each fragment attends to the prefix and to itself only, so its result does not depend on the
        other fragments in the row (checked against one-at-a-time encoding: relative difference < 1e-6 in fp32)."""
        torch = self.torch
        t0 = time.time()
        base, head = self.model.model, self.model.lm_head
        dt = next(self.model.parameters()).dtype
        neg = torch.finfo(dt).min
        with torch.inference_mode():
            pid = self.tok(prefix, return_tensors="pt").input_ids
            out = base(pid, use_cache=True)
            past = out.past_key_values
            last_h = out.last_hidden_state[0, -1]
            n = pid.shape[1]
            t_prefix = time.time() - t0
            ids = [self.tok(f, add_special_tokens=False).input_ids for f in fragments]
            H, LL = [None] * len(ids), np.zeros(len(ids))
            rows, cur = [], []
            for j, c in enumerate(ids):
                if cur and sum(len(ids[k]) for k in cur) + len(c) > pack_tokens:
                    rows.append(cur)
                    cur = []
                cur.append(j)
            rows.append(cur)
            for r, row in enumerate(rows):
                seq = [ids[j] for j in row]
                tot = sum(len(c) for c in seq)
                x = torch.tensor([sum(seq, [])])
                pos = torch.cat([torch.arange(n, n + len(c)) for c in seq])[None]
                mask = torch.full((1, 1, tot, n + tot), neg, dtype=dt)
                mask[..., :n] = 0
                s0 = 0
                for c in seq:
                    k = len(c)
                    mask[0, 0, s0:s0 + k, n + s0:n + s0 + k] = torch.triu(torch.full((k, k), neg, dtype=dt), 1)
                    s0 += k
                o = base(x, past_key_values=past, attention_mask=mask, position_ids=pos, use_cache=True,
                         output_hidden_states=True)
                past.crop(-(past.get_seq_length() - n))
                hs = torch.cat([o.hidden_states[k][0] for k in self.layers], -1).float()
                lh = o.last_hidden_state[0]
                s0 = 0
                for j, c in zip(row, seq):
                    k = len(c)
                    H[j] = hs[s0:s0 + k].mean(0).numpy()
                    # log p(token | prefix, earlier tokens of the same fragment)
                    hprev = torch.cat([last_h[None], lh[s0:s0 + k - 1]], 0)
                    lp = torch.log_softmax(head(hprev).float(), -1).gather(-1, torch.tensor(c)[:, None])
                    LL[j] = float(lp.mean())
                    s0 += k
                if log and r % 10 == 0:
                    log(f"  encoded {row[-1] + 1}/{len(ids)} fragments, {time.time() - t0:.0f}s")
        info = {"prefix_tokens": int(n), "prefix_seconds": round(t_prefix, 1),
                "fragments": len(ids), "fragment_tokens_mean": float(np.mean([len(c) for c in ids])),
                "seconds": round(time.time() - t0, 1)}
        return np.stack(H), LL, info


def _weights_hash(path):
    h = hashlib.sha256()
    for f in sorted(os.listdir(path)):
        if f.endswith(".safetensors"):
            with open(os.path.join(path, f), "rb") as fh:
                h.update(fh.read(1 << 24))  # first 16 MB of each shard: a cheap fingerprint of the frozen weights
            h.update(str(os.path.getsize(os.path.join(path, f))).encode())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ readout
class Pca:
    def __init__(self, H, d):
        self.mu = H.mean(0)
        X = H - self.mu
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        self.V = Vt[:d].T
        self.s = S[:d] / np.sqrt(len(H))
        self.d = d

    def __call__(self, H):
        return np.concatenate([(H - self.mu) @ self.V / np.maximum(self.s, 1e-12), np.ones((len(H), 1))], 1)


def normalized(G, idx):
    """Gram blocks in scaled units: A (Lc,k,k), b (Lc,k), term rms d (Lc,k), target rms s (Lc,)."""
    idx = list(idx)
    A = G[:, idx][:, :, idx]
    b = G[:, idx, -1]
    d = np.sqrt(np.maximum(np.einsum("lkk->lk", A), 1e-300))
    s = np.sqrt(G[:, -1, -1])
    return A / (d[:, :, None] * d[:, None, :]), b / (d * s[:, None]), d, s


class Readout:
    """Shared ridge readout from term vectors to per-level coefficients, fitted on Gram matrices.

    fit(items, lam): items = [(eq, Gtr, idx, Z)], Z (len(idx), dz) the term vectors of the terms idx.
    coef(eq, G, Z) -> (Lc, k) SI coefficients of those terms for that equation."""

    def fit(self, items, lam=1e-2):
        dz = items[0][3].shape[1]
        M = np.zeros((N_SLOT, dz, dz))
        r = np.zeros((N_SLOT, dz))
        for eq, G, idx, Z in items:
            A, b, _, _ = normalized(G, idx)
            for li, sl in enumerate(slot_of(eq)):
                M[sl] += Z.T @ A[li] @ Z
                r[sl] += Z.T @ b[li]
        self.R = np.zeros((N_SLOT, dz))
        for sl in range(N_SLOT):
            if np.any(M[sl]):
                tr = np.trace(M[sl]) / dz
                self.R[sl] = np.linalg.solve(M[sl] + lam * tr * np.eye(dz), r[sl])
        return self

    def coef(self, eq, G, idx, Z):
        _, _, d, s = normalized(G, idx)
        ct = np.stack([Z @ self.R[sl] for sl in slot_of(eq)])  # (Lc, k) dimensionless
        # a term that vanishes at a level (the hydrostatic integral at the lowest one) has no coefficient there
        return np.where(d > 1e-140, ct * s[:, None] / d, 0.0)
