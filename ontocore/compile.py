"""Compile ontology terms into numbers: a term is the product of its factors evaluated on a state.

The ontology says what a quantity is (dimension, parity, shape, slice); this module binds the base quantities
to data channels and implements the few built-in diagnostics and operators.
"""
import numpy as np

from . import contract as C
from .onto import CHANNEL_OF

NU_REF = 1.0e6
GRID_OPS = ("ddlam", "ddphi", "ddp", "lap", "hint")  # operators the grid implements


class Context:
    """One batch of states. x, x_prev, clim: (B, NCH, H, W) in SI units (x_prev, clim may be None)."""

    def __init__(self, grid, quantities, x, x_prev=None, clim=None):
        self.g, self.Q, self.x, self.xp, self.clim = grid, quantities, x, x_prev, clim
        self._c = {}

    def _chan(self, arr, name):
        ch = CHANNEL_OF[name]
        if ch in C.UPPER:
            return arr[:, C.lev(ch)]
        i = C.IDX[ch]
        return arr[:, i:i + 1]

    def quantity(self, name):
        if name in self._c:
            return self._c[name]
        g, q = self.g, self.Q[name]
        if q.slice_of is not None:
            k = C.LEVELS_HPA.index(q.level)
            out = self.quantity(q.slice_of)[:, k:k + 1]
        elif name in CHANNEL_OF:
            out = self._chan(self.x, name)
        elif name == "omega":
            out = g.omega(self.quantity("u"), self.quantity("v"))
        elif name == "Tv":
            out = self.quantity("T") * (1.0 + np.float32(C.VIRT) * self.quantity("q"))
        elif name == "div":
            out = g.divergence(self.quantity("u"), self.quantity("v"))
        elif name == "vort":
            out = g.vorticity(self.quantity("u"), self.quantity("v"))
        elif name in ("inv_a_cosphi", "inv_a", "tanphi_over_a", "f"):
            out = getattr(g, name)
        elif name == "kappa_over_p":
            out = np.float32(C.R_DRY / C.CP_DRY) / g.p3
        elif name == "Rd_over_p":
            out = np.float32(C.R_DRY) / g.p3
        elif name == "rate":
            out = np.float32(1.0 / C.DAY)
        elif name == "nu":
            out = np.float32(NU_REF)
        else:
            raise KeyError(f"no binding for quantity {name}")
        self._c[name] = out
        return out

    def factor(self, op, q, p=1):
        key = (op, q)
        if key not in self._c:
            g = self.g
            if op == "id":
                out = self.quantity(q)
            elif op in GRID_OPS:
                out = self.grid_op(op, self.quantity(q))
            elif op == "anom":
                if self.clim is None:
                    raise ValueError("anom needs the climatology")
                out = self._chan(self.x, q) - self._chan(self.clim, q)
            elif op == "dlag":
                out = np.zeros_like(self._chan(self.x, q)) if self.xp is None else \
                    self._chan(self.x, q) - self._chan(self.xp, q)
            else:
                raise KeyError(op)
            self._c[key] = out
        out = self._c[key]
        return out if p == 1 else out ** p

    def grid_op(self, op, x):
        return getattr(self.g, op)(x)

    def term(self, factors):
        out = None
        for op, q, p in factors:
            f = self.factor(op, q, p)
            out = f if out is None else out * f
        return self.g.polar_filter(np.broadcast_to(out, self.x[:, :1].shape) if out.ndim < 4 else out)

    def target_shape(self, eq):
        return self._chan(self.x, eq).shape


def eq_channels(eq):
    ch = CHANNEL_OF[eq]
    return list(range(C.NCH)[C.lev(ch)]) if ch in C.UPPER else [C.IDX[ch]]


def tendency(terms_by_eq, grid, quantities, x, x_prev=None, clim=None, make_ctx=None):
    """dx/dt (B, NCH, H, W) in SI per second from the accepted terms of every equation.
    make_ctx(grid, quantities, x, x_prev, clim) builds the context (default: the built-in bindings)."""
    ctx = (make_ctx or Context)(grid, quantities, x, x_prev, clim)
    out = np.zeros_like(x)
    for eq, terms in terms_by_eq.items():
        ch = eq_channels(eq)
        acc = np.zeros(ctx.target_shape(eq), np.float32)
        for factors, coef in terms:
            acc += np.asarray(coef, np.float32)[None, :, None, None] * ctx.term(factors)
        out[:, ch] = acc
    return out
