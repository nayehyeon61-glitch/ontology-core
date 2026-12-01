"""The primitive equations as a learnable transition (PyTorch).

The state is u, v, T, q on the twelve pressure levels and the geopotential of the lowest level. Each substep evaluates the terms of the tendency-core
ontology (v000, ontocore.onto.V000): horizontal and vertical advection, Coriolis and metric terms, pressure
gradient, adiabatic heating. The diagnostics are those of the compiler (ontocore.compile): omega from continuity,
downward from omega = 0 at p = 0; the geopotential of the levels from the hydrostatic relation, upward from the
lowest level, whose geopotential follows the column's mass convergence (the surface pressure tendency is omega at
the ground). The omega that advects and heats has the correction of O'Brien (1970) that makes it vanish at the
ground as at the top. Every term has a learned
factor per level that starts at 1 (the equation as written), so what is learned are the coefficients of the
ontology's terms.

As in ontocore.transition_learn.Core the model is written in anomaly form, the climatology is a solution:

    dX/dt = N(X) - N(Xc) + dXc/dt - r (X - Xc) - nu4 lap^2 (X - Xc)

with r a learned return rate per variable and level and nu4 a hyperdiffusion that removes the noise of two grid
lengths. Time stepping is RK4 with n_sub substeps per day (48: 30 minutes, inside the limit of gravity waves of
300 m/s on this mesh once the rows poleward of 60 degrees are filtered). start_hour 18: the run starts from the
state at 18 UTC and a day's forecast is the mean of its four times, as Core does.
"""
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from . import contract as C
from . import transition_learn as TL

VARS = ("u", "v", "T", "q")
CH = {"u": C.lev("u"), "v": C.lev("v"), "T": C.lev("t"), "q": C.lev("q")}
# the terms of v000 per equation, in its order (ontocore.onto.V000); one learned factor per term and level
TERMS = {"u": ("advection_lam", "advection_phi", "vertical_advection", "coriolis", "metric", "pressure_gradient"),
         "v": ("advection_lam", "advection_phi", "vertical_advection", "coriolis", "metric", "pressure_gradient"),
         "T": ("advection_lam", "advection_phi", "vertical_advection", "adiabatic"),
         "q": ("advection_lam", "advection_phi", "vertical_advection")}
# the relations that repeat over the equations: one schema each, with the slots "carried property" (the equation)
# and "level". A schema holds one shared factor; an equation's term and a level add details to it (default 0).
SCHEMATA = {"advection": "the flow carries a property along the pressure surface",
            "vertical_advection": "the vertical motion carries a property across the pressure surfaces",
            "coriolis": "the rotation of the Earth turns the wind",
            "metric": "the curvature of the sphere turns the wind",
            "pressure_gradient": "the slope of the geopotential accelerates the wind",
            "static_stability": "vertical motion changes the temperature against the static stability: sinking air "
                                "is compressed and warms, and brings the temperature of the level above"}
SCHEMA_OF = {"advection_lam": "advection", "advection_phi": "advection"}
# the two terms of the temperature equation that omega drives act together: omega (kappa T / p - dT/dp), omega times
# the static stability. With a factor each, a learned factor of 1.033 on the vertical advection and 0.963 on the
# adiabatic warming made the stability smaller than the data's and a 2016 forecast blew up on its third day
# (runs/primitive/schema at iteration 20); one schema keeps their ratio.
SCHEMA_OF_TERM = {("T", "vertical_advection"): "static_stability", ("T", "adiabatic"): "static_stability"}


def schema_of(eq, name):
    """The schema that the term `name` of equation `eq` instantiates."""
    return SCHEMA_OF_TERM.get((eq, name), SCHEMA_OF.get(name, name))
SHARE = ("schema", "equation", "level")  # how far the details reach: none, per equation's term, per level too
VIRT = float(C.VIRT)


def _inv_softplus(y):
    return float(np.log(np.expm1(y)))


class Primitive(torch.nn.Module):
    def __init__(self, g, n_sub=48, nu4=2.0e16, relax_days=30.0, start_hour=0, surface_pa=None, below_days=0.5,
                 cap_deg=70.0, share="level"):
        """surface_pa: (H, W) mean surface pressure in Pa. Levels below it hold values extrapolated by the analysis:
        there the terms are left out, the state returns to the climatology within below_days, and their
        divergence does not count in omega. cap_deg: poleward of it the same holds for every level (the rows next
        to the poles of a latitude-longitude mesh are not integrated; 6 % of the area at 70 degrees)."""
        super().__init__()
        assert start_hour in (0, 18) and n_sub % 4 == 0 and share in SHARE
        self.share = share
        self.ops = TL.Core(g)  # the mesh operators (pad across the poles, polar filter, flux-form Laplacian)
        for p in self.ops.parameters():
            p.requires_grad_(False)
        self.H, self.W, self.L = g.H, g.W, len(C.LEVELS_HPA)
        self.n_sub, self.nu4, self.start_hour = n_sub, float(nu4), int(start_hour)
        p = np.asarray(C.LEVELS_PA, np.float64)
        self.register_buffer("p", torch.tensor(p, dtype=torch.float32)[:, None, None])
        # d/dp with the weights of np.gradient (second order on the uneven levels, first order at the ends)
        hs, hd = p[1:-1] - p[:-2], p[2:] - p[1:-1]
        self.register_buffer("gp_lo", torch.tensor(-hd / (hs * (hd + hs)), dtype=torch.float32)[:, None, None])
        self.register_buffer("gp_mid", torch.tensor((hd - hs) / (hs * hd), dtype=torch.float32)[:, None, None])
        self.register_buffer("gp_hi", torch.tensor(hs / (hd * (hd + hs)), dtype=torch.float32)[:, None, None])
        self.register_buffer("dp", torch.tensor(np.diff(p), dtype=torch.float32)[:, None, None])
        sp = np.full((g.H, g.W), np.inf) if surface_pa is None else np.asarray(surface_pa, np.float64)
        cap = (np.abs(g.lat_deg) > cap_deg)[None, :, None]
        self.register_buffer("above", torch.tensor(((p[:, None, None] <= sp[None]) & ~cap).astype(np.float32)))
        self.register_buffer("cap", torch.tensor((~cap[0]).astype(np.float32))[None])
        ps = np.minimum(sp, p[-1])[None]  # the ground, or the lowest level where the ground is below it
        self.register_buffer("obrien", torch.tensor(np.minimum(p[:, None, None], ps) / ps, dtype=torch.float32))
        self.below_rate = 1.0 / (below_days * C.DAY)
        self.register_buffer("dlnp", torch.tensor(np.diff(np.log(p)), dtype=torch.float32)[:, None, None])
        wc = np.zeros(len(p))
        wc[:-1] += 0.5 * np.diff(p)
        wc[1:] += 0.5 * np.diff(p)
        self.register_buffer("wcol", torch.tensor(wc / wc.sum(), dtype=torch.float32)[:, None, None])
        c = np.cos(g.latr)[:, None]
        self.register_buffer("cos", torch.tensor(c, dtype=torch.float32))
        self.register_buffer("cos_h", torch.tensor(np.cos(0.5 * (g.latr[1:] + g.latr[:-1]))[:, None], dtype=torch.float32))
        self.register_buffer("tan_a", torch.tensor(np.tan(g.latr)[:, None] / C.A_EARTH, dtype=torch.float32))
        self.register_buffer("f", torch.tensor(2 * C.OMEGA * np.sin(g.latr)[:, None], dtype=torch.float32))
        self.dphi, self.dlam = float(self.ops.dphi), float(self.ops.dlam)
        rows = np.nonzero(np.abs(g.lat_deg) > 60.0)[0]
        ratio = np.minimum(1.0, np.cos(g.latr[rows]) / np.cos(np.deg2rad(60.0)))
        keep = np.maximum(1, np.floor(np.arcsin(ratio) / self.dlam + 1e-6))
        self.register_buffer("pf_rows", torch.as_tensor(rows))
        self.register_buffer("pf_mask", torch.tensor((np.arange(self.W // 2 + 1)[None, :] <= keep[:, None]).astype(np.float32)))
        # learned numbers. The factor of a term at a level is the shared factor of its schema (start 1: the
        # equation as written) plus the detail of the equation's term plus the detail of the level (start 0).
        # share says which details may be learned: "schema" none, "equation" per term, "level" per level too.
        self.schema = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.ones(())) for k in SCHEMATA})
        self.detail_eq = torch.nn.ParameterDict({eq: torch.nn.Parameter(torch.zeros(len(t))) for eq, t in TERMS.items()})
        self.detail = torch.nn.ParameterDict({eq: torch.nn.Parameter(torch.zeros(len(t), self.L)) for eq, t in TERMS.items()})
        self.mass = torch.nn.Parameter(torch.ones(()))  # factor on the diagnosed lowest geopotential
        # return rates: one schema (an anomaly returns to the climatology), details per variable (u, v, T, q and
        # the lowest geopotential) and per level
        self.raw_r0 = torch.nn.Parameter(torch.tensor(_inv_softplus(1.0 / relax_days)))
        self.raw_r_var = torch.nn.Parameter(torch.zeros(len(VARS) + 1))
        self.raw_r_lev = torch.nn.Parameter(torch.zeros(len(VARS) + 1, self.L))
        self.set_share(share)

    def set_share(self, share):
        """Which details are learned from here on (the values already learned are kept)."""
        assert share in SHARE
        self.share = share
        for p in list(self.detail_eq.values()) + [self.raw_r_var]:
            p.requires_grad_(share in ("equation", "level"))
        for p in list(self.detail.values()) + [self.raw_r_lev]:
            p.requires_grad_(share == "level")
        return self

    def factors(self):
        """{equation: (terms, levels)}: the factor of every term at every level."""
        return {eq: torch.stack([self.schema[schema_of(eq, t)] for t in names])[:, None]
                + self.detail_eq[eq][:, None] + self.detail[eq] for eq, names in TERMS.items()}

    @property
    def factor(self):
        return self.factors()

    @property
    def raw_r(self):
        return self.raw_r0 + self.raw_r_var[:, None] + self.raw_r_lev

    def details(self):
        """The mean square of the details that are learned (a penalty that keeps them at the schema's value unless
        the data ask for more), over the factors and the return rates."""
        parts = [p for p in list(self.detail_eq.values()) + list(self.detail.values()) + [self.raw_r_var, self.raw_r_lev]
                 if p.requires_grad]
        return sum((p ** 2).sum() for p in parts) / max(1, sum(p.numel() for p in parts)) if parts else torch.zeros(())

    # ---- operators on (B, L, H, W)
    def ddlam(self, x):
        return (torch.roll(x, -1, -1) - torch.roll(x, 1, -1)) / (2 * self.dlam)

    def ddphi(self, x, sign=1.0):
        xp = self.ops.pad(x, sign)
        return (xp[..., 2:, :] - xp[..., :-2, :]) / (2 * self.dphi)

    def ddp(self, x):
        mid = self.gp_lo * x[:, :-2] + self.gp_mid * x[:, 1:-1] + self.gp_hi * x[:, 2:]
        top = (x[:, 1:2] - x[:, :1]) / self.dp[:1]
        bot = (x[:, -1:] - x[:, -2:-1]) / self.dp[-1:]
        return torch.cat([top, mid, bot], 1)

    def divergence(self, u, v):
        """Flux form: the meridional flux at the edges between rows, zero through the poles."""
        vh = 0.5 * (v[..., 1:, :] + v[..., :-1, :]) * self.cos_h
        z = torch.zeros_like(v[..., :1, :])
        flux = torch.cat([z, vh], -2), torch.cat([vh, z], -2)  # through the southern and the northern edge
        return (self.ddlam(u) + (flux[1] - flux[0]) / self.dphi) / (C.A_EARTH * self.cos)

    def omega(self, u, v):
        d = self.divergence(u, v) * self.above
        steps = 0.5 * (d[:, 1:] + d[:, :-1]) * self.dp
        top = -d[:, :1] * self.p[:1]
        om = torch.cat([top, top - torch.cumsum(steps, 1)], 1)
        return om - om[:, -1:] * self.obrien, om[:, -1:]  # O'Brien: zero at the ground as at the top; ground


    def thickness(self, T, q):
        """Phi of the levels above the lowest one: the thickness R Tv dlnp, trapezoid, upward (0 at the bottom)."""
        tv = T * (1.0 + VIRT * q)
        layer = 0.5 * C.R_DRY * (tv[:, 1:] + tv[:, :-1]) * self.dlnp  # (B, L-1, H, W), thickness between k, k+1
        above = torch.flip(torch.cumsum(torch.flip(layer, [1]), 1), [1])
        return torch.cat([above, torch.zeros_like(tv[:, :1])], 1)

    # ---- the equations
    def rates(self):
        return torch.nn.functional.softplus(self.raw_r) / C.DAY, None

    def terms(self, X):
        """N(X): {variable: tendency (B, L, H, W)}, 'low' (B, 1, H, W) and 'phi', the geopotential of the levels.
        X = (u, v, T, q, phi_low)."""
        u, v, T, q, phi_low = X
        a_cos = 1.0 / (C.A_EARTH * self.cos)
        om, om_ground = self.omega(u, v)
        phi = self.thickness(T, q) + phi_low
        F = self.factors()

        def k(eq, name):
            return F[eq][TERMS[eq].index(name)][None, :, None, None]

        def advect(x, eq, sign=1.0):
            return (-k(eq, "advection_lam") * u * a_cos * self.ddlam(x)
                    - k(eq, "advection_phi") * v / C.A_EARTH * self.ddphi(x, sign)
                    - k(eq, "vertical_advection") * om * self.ddp(x))
        au = advect(u, "u", -1.0) + k("u", "coriolis") * self.f * v + k("u", "metric") * self.tan_a * u * v
        av = advect(v, "v", -1.0) - k("v", "coriolis") * self.f * u - k("v", "metric") * self.tan_a * u * u
        gu, gv = k("u", "pressure_gradient") * a_cos, k("v", "pressure_gradient") / C.A_EARTH
        tv_low = T[:, -1:] * (1.0 + VIRT * q[:, -1:])
        return {"u": au - gu * self.ddlam(phi), "v": av - gv * self.ddphi(phi),
                "T": advect(T, "T") + k("T", "adiabatic") * (C.R_DRY / C.CP_DRY) * T * (1.0 + VIRT * q) * om / self.p,
                "q": advect(q, "q"), "low": self.mass * C.R_DRY * tv_low * om_ground / self.p[-1:], "phi": phi}

    def _filter(self, x):
        """Polar filter of a tendency: poleward of 60 degrees keep the zonal wavenumbers whose centred difference
        is no steeper than the steepest one at 60 degrees, sin(m dlam) <= cos(lat) / cos(60): fast gravity waves
        then see the same mesh everywhere (the filter of the vorticity transition keeps about three times more
        near the poles, enough for flow at 100 m/s but not for waves at 300 m/s)."""
        rows = self.pf_rows
        y = torch.fft.irfft(torch.fft.rfft(x[..., rows, :], dim=-1) * self.pf_mask, n=self.W, dim=-1)
        out = x.clone()
        out[..., rows, :] = y
        return out

    def hyper(self, x):
        return self.nu4 * self.ops.lap(self.ops.lap(x))

    def tendency(self, X, Xc, Nc, dXc):
        N = self.terms(X)
        r, r_low = self.rates()
        out = []
        for i, name in enumerate(VARS):
            a = X[i] - Xc[i]
            t = N[name] - Nc[name] + dXc[i] - r[i][None, :, None, None] * a - self.hyper(a)
            # the return below the ground is local damping and is left out of the filter, so it reaches every wavenumber
            t = self._filter(self.above * t + (1.0 - self.above) * dXc[i]) - (1.0 - self.above) * self.below_rate * a
            out.append(t)
        a = X[4] - Xc[4]
        t = N["low"] - Nc["low"] + dXc[4] - r[len(VARS)][None, -1:, None, None] * a - self.hyper(a)
        out.append(self._filter(self.cap * t + (1.0 - self.cap) * dXc[4]) - (1.0 - self.cap) * self.below_rate * a)
        return out

    def substep(self, h, Xc, Nc, dXc, *X):
        f = lambda Y: self.tendency(Y, Xc, Nc, dXc)  # noqa: E731
        add = lambda Y, K, s: [y + s * kk for y, kk in zip(Y, K)]  # noqa: E731
        k1 = f(X)
        k2 = f(add(X, k1, h / 2))
        k3 = f(add(X, k2, h / 2))
        k4 = f(add(X, k3, h))
        return tuple(x + h / 6 * (a + 2 * b + 2 * c + d) for x, a, b, c, d in zip(X, k1, k2, k3, k4))

    def forward(self, X0, clim, leads, save_memory=True):
        """X0: tuple (u, v, T, q, phi_low) of the start. clim: the climatology as a list of such tuples, one per day from
        the initial day on [Xc_day0, Xc_day1, ...]. Returns {lead: tuple of the day's state (the mean of its four times with
        start_hour 18)}."""
        h = C.DAY / self.n_sub
        X = tuple(X0)
        out = {}
        for day in range(1, max(leads) + 1):
            Xc, Xn = clim[day - 1], clim[day]
            dXc = [(b - a) / C.DAY for a, b in zip(Xc, Xn)]
            Nc = self.terms(Xc)
            quarters = []
            for s in range(self.n_sub):
                if save_memory and X[0].requires_grad:
                    X = checkpoint(self.substep, h, Xc, Nc, dXc, *X, use_reentrant=False)
                else:
                    X = self.substep(h, Xc, Nc, dXc, *X)
                if self.start_hour and (s + 1) % (self.n_sub // 4) == 0:
                    quarters.append(X)
            if day in leads:
                out[day] = X if not self.start_hour else tuple(torch.stack(z).mean(0) for z in zip(*quarters))
        return out

    def describe(self):
        r, r_low = self.rates()
        with torch.no_grad():
            F = self.factors()
            return {"levels_hPa": C.LEVELS_HPA, "n_sub": self.n_sub, "nu4": self.nu4,
                    "start_hour_utc": self.start_hour, "share": self.share,
                    "schemata": {k: float(v) for k, v in self.schema.items()},
                    "detail_by_equation": {eq: {t: float(self.detail_eq[eq][i]) for i, t in enumerate(TERMS[eq])}
                                           for eq in TERMS},
                    "factors": {eq: {t: F[eq][i].tolist() for i, t in enumerate(TERMS[eq])} for eq in TERMS},
                    "mass": float(self.mass),
                    "return_time_days": {name: (1.0 / (r[i] * C.DAY)).tolist() for i, name in enumerate(VARS)},
                    "return_time_days_low": float(1.0 / (r[len(VARS), -1] * C.DAY))}


def state_of(x):
    """(u, v, T, q, phi_low) tensors from states (B, NCH, H, W) in SI units (numpy or torch)."""
    x = torch.as_tensor(np.asarray(x, np.float32))
    return (x[:, CH["u"]], x[:, CH["v"]], x[:, CH["T"]], x[:, CH["q"]], x[:, C.IDX["z1000"]:C.IDX["z1000"] + 1])


def channels_of(model, X):
    """The forecast as data channels (B, NCH, H, W), meant for changes: u, v, z, t, q and the surface channels the
    transition says something about (msl and sp as 1000 hPa plus the density of the lowest level times its
    geopotential, t2m from the lowest temperature); the rest stay 0."""
    u, v, T, q, low = X
    phi = model.thickness(T, q) + low
    out = torch.zeros((u.shape[0], C.NCH) + tuple(u.shape[2:]))
    out[:, C.lev("u")], out[:, C.lev("v")], out[:, C.lev("t")], out[:, C.lev("q")], out[:, C.lev("z")] = u, v, T, q, phi
    rho = model.p[-1] / (C.R_DRY * T[:, -1] * (1.0 + VIRT * q[:, -1]))
    out[:, C.IDX["msl"]] = out[:, C.IDX["sp"]] = model.p[-1] + rho * low[:, 0]
    out[:, C.IDX["t2m"]] = T[:, -1]
    return out


def build(data, **cfg):
    """The transition on the mesh of data, with the mean surface pressure of its climatology."""
    return Primitive(data.grid, surface_pa=data._clim[:, C.IDX["sp"]].mean(0), **cfg)


def upgrade(state):
    """A state saved before the schemata (one factor per term and level, "factor.<eq>" and "raw_r"): the same
    numbers as details of schemata at 1 and of a return rate at the mean."""
    if "raw_r" not in state:
        if "schema.adiabatic" in state:  # before the schema static_stability: the same factors
            state = dict(state)
            a, v = state.pop("schema.adiabatic"), state["schema.vertical_advection"]
            state["schema.static_stability"] = a
            i = TERMS["T"].index("vertical_advection")
            state["detail_eq.T"] = state["detail_eq.T"].clone()
            state["detail_eq.T"][i] += v - a
        return state
    state = dict(state)
    for eq in TERMS:
        state[f"detail.{eq}"] = state.pop(f"factor.{eq}") - 1.0
        state[f"detail_eq.{eq}"] = torch.zeros(len(TERMS[eq]))
    for k in SCHEMATA:
        state[f"schema.{k}"] = torch.ones(())
    raw = state.pop("raw_r")
    state["raw_r0"], state["raw_r_var"] = raw.mean(), torch.zeros(raw.shape[0])
    state["raw_r_lev"] = raw - raw.mean()
    return state


def load(path, data, share=None):
    """The model of a core.pt. share: learn details this far from here on (default: as saved)."""
    ck = torch.load(path, weights_only=False)
    model = build(data, **ck["config"])
    model.load_state_dict(upgrade(ck["state"]))
    if share:
        model.set_share(share)
    return model.eval()


# the channels the transition forecasts; the others keep the initial state
KEEP = np.zeros(C.NCH, bool)
for _v in "uvtqz":
    KEEP[C.lev(_v)] = True
KEEP[[C.IDX["msl"], C.IDX["sp"], C.IDX["t2m"]]] = True


class Forecaster:
    """Forecasts of the model for initial days of data. The change the transition makes from its start is handed
    over to the daily mean of the initial day: x[day] + channels(forecast) - channels(daily mean of the day)."""

    def __init__(self, model, data, batch=8):
        self.m, self.data, self.batch = model, data, batch
        self.keep = torch.as_tensor(KEEP)[None, :, None, None]

    def start(self, days):
        if self.m.start_hour:
            return state_of(self.data.six.at(days, 3))
        return state_of(self.data.x[days])

    def change(self, days, leads):
        """{lead: (B, NCH, H, W) torch}: the change of the channels, 0 where the model says nothing."""
        clim = [state_of(self.data.clim(days + k)) for k in range(max(leads) + 1)]
        out = self.m(self.start(days), clim, leads)
        base = channels_of(self.m, state_of(self.data.x[days]))
        return {L: torch.where(self.keep, channels_of(self.m, out[L]) - base, 0.0) for L in leads}

    def forecast(self, days, leads):
        x0 = torch.as_tensor(np.asarray(self.data.x[days], np.float32))
        return {L: x0 + d for L, d in self.change(days, leads).items()}

    def changes(self, days, leads=tuple(C.LEADS)):
        """The same in numpy, in batches, without gradients (scripts/transition_test.py, component T)."""
        out = {L: [] for L in leads}
        with torch.no_grad():
            for i in range(0, len(days), self.batch):
                d = self.change(np.asarray(days[i:i + self.batch]), list(leads))
                for L in leads:
                    out[L].append(d[L].numpy())
        return {L: np.concatenate(v) for L, v in out.items()}

    def courant(self):
        return None
