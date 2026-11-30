import numpy as np
from rdflib import Graph

from ontocore import contract as C
from ontocore import llm_core as L
from ontocore.llm_fit import NL, Evidence, Independent, Shared, dev_skill, score
from ontocore.onto import EQUATION_VARS, Onto


def test_llm_prefix_and_fragments_are_turtle():
    o = Onto.v000()
    pre = L.ontology_text(o)
    g = Graph().parse(data=pre, format="turtle")
    assert len(g) > 100
    frag = L.term_text("u", o.terms("u")[0].factors)
    g2 = Graph().parse(data=pre + frag, format="turtle")
    assert len(g2) > len(g)


def _evidence(rng, K=6, n=2000):
    """Synthetic Gram matrices with a known tendency: y = sum_k c_k x_k + noise, per level."""
    Gtr, Gdev = {}, {}
    for eq in EQUATION_VARS:
        Lc = len(L.slot_of(eq))
        scale = rng.uniform(0.1, 10, size=(Lc, K))
        coef = rng.normal(size=(Lc, NL, K)) * 1e-3
        out = []
        for _ in range(2):  # train and dev: the same law, different samples
            G = np.zeros((Lc, K + NL, K + NL))
            for l in range(Lc):
                X = rng.normal(size=(n, K)) * scale[l]
                Y = np.stack([X @ coef[l, j] + 1e-4 * rng.normal(size=n) for j in range(NL)], 1)
                M = np.concatenate([X, Y], 1)
                G[l] = M.T @ M / n
            out.append(G)
        Gtr[eq], Gdev[eq] = out
    return Evidence(Gtr, Gdev)


def test_shared_readout_with_one_hot_vectors_is_the_independent_fit():
    rng = np.random.default_rng(0)
    K = 6
    ev = _evidence(rng, K)
    S = {eq: list(range(4)) for eq in EQUATION_VARS}
    # one-hot term vectors over (equation, term): every term gets its own coefficients, like the control
    n = len(EQUATION_VARS) * K
    Z = {eq: np.eye(n)[i * K:(i + 1) * K] for i, eq in enumerate(EQUATION_VARS)}
    lam = 1e-8
    cs = Shared(ev, Z, lam).fit(S)
    ci = Independent(ev, lam).fit(S)
    for eq in ["u", "t2m"]:
        for j in range(NL):
            np.testing.assert_allclose(cs[eq][j], ci[eq][j], rtol=1e-4, atol=1e-12)
    assert score(dev_skill(ev, S, ci)) > 0.5


def test_refit_with_matches_a_full_fit():
    rng = np.random.default_rng(1)
    ev = _evidence(rng)
    Z = {eq: rng.normal(size=(6, 5)) for eq in EQUATION_VARS}
    S = {eq: [0, 1] for eq in EQUATION_VARS}
    p = Shared(ev, Z, 1e-3)
    p.fit(S)
    c1 = p.refit_with(S, "T", [0, 1, 2])
    c2 = Shared(ev, Z, 1e-3).fit({**S, "T": [0, 1, 2]})
    for eq in EQUATION_VARS:
        for j in range(NL):
            np.testing.assert_allclose(c1[eq][j], c2[eq][j], rtol=1e-8)
    assert C.LEADS == [1, 3, 5, 10]
