"""The LLM as proposer, tuned on the gate's records (LoRA on its upper layers).

The frozen LLM ranks candidate terms by the likelihood it gives their Turtle text after the ontology (`--gen ll`).
That ranking was close to random: what the LLM finds likely is not what the data accept. Here the upper layers get
low-rank adapters (LoRA) and are tuned so that the terms the gate's evidence favours become the likely ones. The
gate itself is untouched: a tuned proposer only changes which candidates are tried first.

Two steps, so that the tuning itself is light:

    read_state   one pass of the frozen model over an ontology version (the prefix) and every candidate term: kept
                 are the hidden states that enter the first tuned layer, and of the prefix the keys and values of
                 the tuned layers (computed with the frozen weights: the adapters act on the candidate only)
    scores       the tuned layers on top of what was kept: mean log-likelihood of the candidate's tokens, among the
                 tokens that occur in candidate terms (the vocabulary of the term grammar)

    p = Proposer(path, top=2); st = p.read_state(prefix, fragments); p.tune(); s = p.scores(st, [3, 7, 9])
"""
import time

import numpy as np
import torch


class LoRA(torch.nn.Module):
    """A frozen linear map plus a low-rank update B A (B starts at zero: the tuned model starts as the frozen one)."""

    def __init__(self, base, rank=8, alpha=16.0):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.A = torch.nn.Parameter(torch.randn(rank, base.in_features) / np.sqrt(base.in_features))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + (x @ self.A.T) @ self.B.T * self.scale


class _PrefixKV:
    """What the attention of a tuned layer needs from the prefix: its keys and values, put in front of the new ones."""

    def __init__(self, kv, first):
        self.kv, self.first = kv, first

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        K, V = self.kv[layer_idx - self.first]
        return torch.cat([K, key_states], -2), torch.cat([V, value_states], -2)


class Proposer:
    def __init__(self, path, top=2, threads=None, dtype="bfloat16"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype))
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.n_layers = len(self.model.model.layers)
        self.first = self.n_layers - top
        self.tuned = False

    # ------------------------------------------------------------------ the frozen pass
    def read_state(self, prefix, fragments, pack_tokens=1024, log=None):
        """{"n": prefix tokens, "kv": [(K, V)] of the tuned layers, "last": last hidden state of the prefix,
        "h": [per fragment, the hidden states entering the first tuned layer], "ids": [token ids per fragment]}."""
        assert not self.tuned, "read the states before tune(): the frozen pass needs the whole model"
        base = self.model.model
        dt = next(self.model.parameters()).dtype
        neg = torch.finfo(dt).min
        grabbed = {}
        hook = base.layers[self.first].register_forward_pre_hook(
            lambda m, args, kwargs: grabbed.__setitem__("h", args[0] if args else kwargs["hidden_states"]),
            with_kwargs=True)
        t0 = time.time()
        try:
            with torch.no_grad():
                pid = self.tok(prefix, return_tensors="pt").input_ids
                out = base(pid, use_cache=True)
                past = out.past_key_values
                n = pid.shape[1]
                last = out.last_hidden_state[0, -1].float().clone()
                kv = [(past.layers[i].keys[..., :n, :].float().clone(), past.layers[i].values[..., :n, :].float().clone())
                      for i in range(self.first, self.n_layers)]
                ids = [self.tok(f, add_special_tokens=False).input_ids for f in fragments]
                H = [None] * len(ids)
                rows, cur = [], []
                for j, c in enumerate(ids):
                    if cur and sum(len(ids[k]) for k in cur) + len(c) > pack_tokens:
                        rows.append(cur)
                        cur = []
                    cur.append(j)
                rows.append(cur)
                for r, row in enumerate(rows):
                    seq = [ids[j] for j in row]
                    x = torch.tensor([sum(seq, [])])
                    pos, mask = self._layout(n, [len(c) for c in seq], dt, neg)
                    base(x, past_key_values=past, attention_mask=mask, position_ids=pos, use_cache=True)
                    past.crop(-(past.get_seq_length() - n))
                    h, s0 = grabbed["h"][0], 0
                    for j, c in zip(row, seq):
                        H[j] = h[s0:s0 + len(c)].clone()
                        s0 += len(c)
                    if log and r % 20 == 0:
                        log(f"  read {row[-1] + 1}/{len(ids)} fragments, {time.time() - t0:.0f}s")
        finally:
            hook.remove()
        return {"n": int(n), "kv": kv, "last": last, "h": H, "ids": ids, "first": self.first}

    @staticmethod
    def _layout(n, lens, dt, neg):
        """Positions and mask of fragments packed into one row: each sees the prefix and itself only."""
        tot = sum(lens)
        pos = torch.cat([torch.arange(n, n + k) for k in lens])[None]
        mask = torch.full((1, 1, tot, n + tot), neg, dtype=dt)
        mask[..., :n] = 0
        s0 = 0
        for k in lens:
            mask[0, 0, s0:s0 + k, n + s0:n + s0 + k] = torch.triu(torch.full((k, k), neg, dtype=dt), 1)
            s0 += k
        return pos, mask

    # ------------------------------------------------------------------ the tuned layers
    def tune(self, vocabulary, rank=8, alpha=16.0, targets=("q_proj", "v_proj", "o_proj", "down_proj"), seed=0):
        """Keep the layers from `first` on (in float32), put adapters on them, drop the rest of the model.
        vocabulary: the token ids that occur in candidate terms (the likelihood is taken among them)."""
        torch.manual_seed(seed)
        base = self.model.model
        self.layers = torch.nn.ModuleList([layer.float() for layer in base.layers[self.first:]])
        self.norm, self.rotary = base.norm.float(), base.rotary_emb
        sub = torch.tensor(sorted(set(int(t) for t in vocabulary)))
        self.Wsub = self.model.lm_head.weight[sub].float().clone()
        self.where = torch.full((self.model.lm_head.weight.shape[0],), -1, dtype=torch.long)
        self.where[sub] = torch.arange(len(sub))
        self.adapters = torch.nn.ModuleList()
        for layer in self.layers:
            for name in targets:
                parent = layer.mlp if name in ("down_proj", "up_proj", "gate_proj") else layer.self_attn
                ad = LoRA(getattr(parent, name), rank, alpha)
                setattr(parent, name, ad)
                self.adapters.append(ad)
        self.model = None  # the lower layers are no longer needed: what they give is in the states that were read
        self.tuned = True
        return self

    def parameters(self):
        return [p for ad in self.adapters for p in (ad.A, ad.B)]

    def state_dict(self):
        return {f"{i}.{k}": v.detach().clone() for i, ad in enumerate(self.adapters) for k, v in (("A", ad.A), ("B", ad.B))}

    def load_state_dict(self, sd):
        with torch.no_grad():
            for i, ad in enumerate(self.adapters):
                ad.A.copy_(sd[f"{i}.A"])
                ad.B.copy_(sd[f"{i}.B"])

    def scores(self, st, idx):
        """(len(idx),) mean log-likelihood of the tokens of the fragments idx of a state that was read."""
        assert self.tuned and st["first"] == self.first
        lens = [len(st["ids"][k]) for k in idx]
        h = torch.cat([st["h"][k] for k in idx]).float()[None]
        pos, mask = self._layout(st["n"], lens, torch.float32, torch.finfo(torch.float32).min)
        pe = self.rotary(h, position_ids=pos)
        cache = _PrefixKV(st["kv"], self.first)
        for layer in self.layers:
            h = layer(h, attention_mask=mask, position_embeddings=pe, position_ids=pos, cache=cache, use_cache=True)
        h = self.norm(h)[0]
        out, s0 = [], 0
        for k, n in zip(idx, lens):
            prev = torch.cat([st["last"][None], h[s0:s0 + n - 1]], 0)
            lp = torch.log_softmax(prev @ self.Wsub.T, -1)
            out.append(lp.gather(-1, self.where[torch.tensor(st["ids"][k])][:, None]).mean())
            s0 += n
        return torch.stack(out)

    def rank(self, st, cands, rows=12):
        """Scores of many candidates without gradients (packed `rows` at a time)."""
        out = []
        with torch.no_grad():
            for i in range(0, len(cands), rows):
                out.append(self.scores(st, cands[i:i + rows]))
        return torch.cat(out).numpy()
