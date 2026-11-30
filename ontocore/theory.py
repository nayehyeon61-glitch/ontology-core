"""Theory layer: what two textbooks say about the tendency core, written into the PSO ontology.

  Satoh   M. Satoh, Atmospheric Circulation Dynamics and General Circulation Models, 2nd ed., Springer, 2014.
          Primitive equations in pressure coordinates (sec. 3.3.3) and the equation set of a hydrostatic general
          circulation model (sec. 20.2). Equation numbers below are the book's.
  Evans   L. C. Evans, Partial Differential Equations, American Mathematical Society.
          Type of each kind of term (transport, parabolic, hyperbolic system, ...) and when the problem is
          well posed. Section numbers below are the book's.

What the layer adds to an ontology that already holds the PSO layers (ontocore.pso):

  provenance      tc:statedIn on laws, symbols, terms and conditions (equation or section of the book)
  operator        hint: the hydrostatic integral (Satoh 3.3.43) from a level down to the lowest level
  symbols         potential temperature, static stability, absolute vorticity and its advection, the stream
                  function tendency that advection implies (inverse Laplacian), kinetic energy, geostrophic
                  imbalance, saturation humidity, adiabatic temperature tendencies, column water vapour and its
                  flux convergence, specific volume at the lowest level; each with tc:implementedBy / tc:inputs,
                  so the same record that the LLM reads is what the compiler runs
  terms           first-principle terms for the equations that v000 left empty (geopotential, surface pressure,
                  mean sea-level pressure, 2 m temperature, column water vapour), coefficient +-1 as in the book
  hypotheses      other forms of the same laws (the vorticity equation with the stream function, vector-invariant
                  momentum, static-stability form, ...) stored with status tc:Hypothesis: stated in the book,
                  not yet tested on data
  boundary        the kinematic condition at the ground, which the surface pressure equation implements
  PDE types       every mechanism has a tc:pdeType; a type says when a term of that type is well posed
  gate            structure_problem (no data) and coefficient_problem (with the fitted coefficients):
                  backward diffusion, diffusion with a coefficient of indefinite sign, growing relaxation

Learning is unchanged: the data decide which of the book's terms stay (round 1 retracts the ones that do not
help) and which hypotheses are accepted; the gate now also refuses terms that the theory says are ill posed.
"""
import numpy as np
from rdflib import Literal, RDF, RDFS, OWL, XSD

from . import contract as C
from . import gate, pso
from .onto import DIMS, EQUATION_VARS, TC, Onto, Term, canon, n_coef, signature
from .pso import BFO, PSO

SOURCES = {
    "src_satoh": "M. Satoh, Atmospheric Circulation Dynamics and General Circulation Models, 2nd ed., Springer, 2014",
    "src_evans": "L. C. Evans, Partial Differential Equations, American Mathematical Society",
    "src_cheong": "H. Cheong and A. Butscher, Physics-based simulation ontology, J. Engineering Design 30 (2019)",
}
# where each law of the PSO layer is stated
LAW_SOURCE = {
    "momentum": "Satoh eq. 3.3.42", "thermodynamic": "Satoh eq. 3.3.49", "moisture": "Satoh eq. 20.2.52",
    "continuity": "Satoh eq. 3.3.44", "hydrostatic": "Satoh eq. 3.3.43", "ideal_gas": "Satoh eq. 20.2.54",
    "kinematic": "Satoh eq. 20.2.35, 20.2.36", "transport": "Evans sec. 2.1",
}
NEW_LAWS = {"saturation": ("Clausius-Clapeyron relation for saturated water vapour", "relatedBySaturation",
                           "Satoh eq. 8.1.64"),
            "geostrophic": ("geostrophic balance of Coriolis and pressure gradient force", "relatedByGeostrophy",
                            "Satoh eq. 2.2.1")}
# material properties of water (standard values) needed for the saturation humidity
CONSTANTS = {
    "mat_latent_heat": (PSO.MaterialProperty, "latent heat of vaporisation of water", "sub_moist_air", 2.501e6,
                        "J kg-1"),
    "mat_gas_constant_vapour": (PSO.MaterialProperty, "specific gas constant of water vapour", "sub_moist_air",
                                461.5, "J kg-1 K-1"),
    "mat_saturation_pressure": (PSO.MaterialProperty, "saturation vapour pressure of water at 273.15 K",
                                "sub_moist_air", 611.2, "Pa"),
    "mat_triple_temperature": (PSO.MaterialProperty, "reference temperature of the saturation pressure",
                               "sub_moist_air", 273.15, "K"),
    "prop_reference_pressure": (PSO.PhysicalProperty, "reference pressure of the potential temperature",
                                "obj_atmosphere", 1.0e5, "Pa"),
}
# symbol: (dims M L T K, parity, shape, label, routine, inputs, bearer, [(law, [related properties])], source)
SYMBOLS = {
    "theta": ((0, 0, 0, 1), 1, "level", "potential temperature", "potential_temperature",
              ["q_T", "mat_gas_constant", "mat_heat_capacity", "prop_reference_pressure"], "obj_atmosphere",
              [("thermodynamic", ["T"])], "Satoh eq. 20.2.31"),
    "stab": ((-1, 1, 2, 1), 1, "level", "static stability: kappa T / p - dT/dp", "static_stability",
             ["q_T", "mat_gas_constant", "mat_heat_capacity"], "obj_atmosphere",
             [("thermodynamic", ["T", "theta"])], "Satoh eq. 20.2.30"),
    "absvort": ((0, 0, -1, 0), -1, "level", "absolute vorticity: relative vorticity plus Coriolis parameter",
                "absolute_vorticity", ["q_vort", "q_f"], "obj_atmosphere",
                [("kinematic", ["vort", "rotation"])], "Satoh sec. 1.3"),
    "vadv": ((0, 0, -2, 0), -1, "level", "vorticity tendency by horizontal advection of absolute vorticity",
             "vorticity_advection", ["q_u", "q_v", "q_absvort", "q_inv_a_cosphi", "q_inv_a"], "obj_atmosphere",
             [("momentum", ["absvort", "u", "v"])], "Satoh eq. 20.2.41"),
    "psit": ((0, 2, -2, 0), -1, "level", "stream function tendency: inverse Laplacian of the vorticity tendency "
             "by advection", "inverse_laplacian", ["q_vadv"], "obj_atmosphere",
             [("kinematic", ["vadv", "vort"])], "Satoh eq. 20.2.35, 20.2.41"),
    "ke": ((0, 2, -2, 0), 1, "level", "kinetic energy of the horizontal wind per unit mass", "kinetic_energy",
           ["q_u", "q_v"], "obj_atmosphere", [("kinematic", ["u", "v"])], "Satoh eq. 3.3.50"),
    "agx": ((0, 1, -2, 0), 1, "level", "geostrophic imbalance, eastward: Coriolis plus pressure gradient force",
            "geostrophic_imbalance_x", ["q_v", "q_Phi", "q_f", "q_inv_a_cosphi"], "obj_atmosphere",
            [("momentum", ["v", "Phi", "rotation"])], "Satoh eq. 2.2.1, 3.3.42"),
    "agy": ((0, 1, -2, 0), -1, "level", "geostrophic imbalance, northward: Coriolis plus pressure gradient force",
            "geostrophic_imbalance_y", ["q_u", "q_Phi", "q_f", "q_inv_a"], "obj_atmosphere",
            [("momentum", ["u", "Phi", "rotation"])], "Satoh eq. 2.2.1, 3.3.42"),
    "qsat": ((0, 0, 0, 0), 1, "level", "saturation specific humidity", "saturation_specific_humidity",
             ["q_T", "mat_saturation_pressure", "mat_triple_temperature", "mat_latent_heat",
              "mat_gas_constant_vapour", "mat_gas_constant"], "obj_atmosphere",
             [("saturation", ["T"]), ("moisture", ["q"])], "Satoh eq. 8.1.64"),
    "Tadv": ((0, 0, -1, 1), 1, "level", "temperature tendency by horizontal advection",
             "horizontal_advection_tendency", ["q_u", "q_v", "q_T", "q_inv_a_cosphi", "q_inv_a"], "obj_atmosphere",
             [("transport", ["T", "u", "v"])], "Satoh eq. 3.3.49"),
    "Tvert": ((0, 0, -1, 1), 1, "level", "temperature tendency by vertical motion: static stability times omega",
              "product", ["q_stab", "q_omega"], "obj_atmosphere",
              [("thermodynamic", ["stab", "omega"])], "Satoh eq. 3.3.49, 20.2.29"),
    "colq": ((1, -2, 0, 0), 1, "surface", "water vapour of the air column: integral of q dp / g over the levels",
             "column_integral", ["q_q", "field_gravity"], "obj_atmosphere",
             [("moisture", ["q", "tcwv"]), ("hydrostatic", ["q"])], "Satoh eq. 3.3.43"),
    "mfc": ((1, -2, -1, 0), 1, "surface", "convergence of the water vapour flux of the air column",
            "column_flux_convergence", ["q_q", "q_u", "q_v", "field_gravity"], "obj_atmosphere",
            [("moisture", ["q", "tcwv"]), ("transport", ["q"])], "Satoh eq. 20.2.53"),
    "alpha_s": ((-1, 3, 0, 0), 1, "surface", "specific volume of air at the lowest level", "specific_volume_lowest",
                ["q_Tv", "mat_gas_constant"], "surf_ground", [("ideal_gas", ["Tv"])], "Satoh eq. 20.2.54"),
}
# relations between properties that the book's terms use (law, property, [properties])
RELATIONS = [
    ("hydrostatic", "Phi", ["Tadv", "Tvert", "alpha_s", "omega", "u", "v"]),
    ("continuity", "sp", ["omega", "u", "v"]), ("continuity", "msl", ["omega", "u", "v"]),
    ("transport", "t2m", ["u", "v"]), ("transport", "Phi", ["u", "v"]), ("moisture", "tcwv", ["mfc"]),
    ("momentum", "u", ["absvort", "ke", "agx", "psit"]), ("momentum", "v", ["absvort", "ke", "agy", "u", "psit"]),
    ("geostrophic", "Phi", ["psit", "u", "v"]),
    ("thermodynamic", "T", ["stab"]),
]
# Operators a derived symbol admits (besides the identity). A derivative of a quantity that is itself built from
# derivatives has no place in the book's equations, so the search space leaves it out (a type rule of the gate).
ADMITS = {"theta": ("ddlam", "ddphi", "ddp", "hint"), "ke": ("ddlam", "ddphi"), "qsat": ("ddlam", "ddphi", "ddp"),
          "psit": ("ddlam", "ddphi"),
          "Tadv": ("hint",), "Tvert": ("hint",)}
HINT_ON = ("T", "Tv", "theta", "Tadv", "Tvert")  # the hydrostatic integral acts on a temperature or its tendency
POSITIVE = ["T", "q", "Tv", "t2m", "sp", "tcwv", "msl", "theta", "qsat", "ke", "colq", "alpha_s", "inv_a_cosphi",
            "inv_a", "kappa_over_p", "Rd_over_p", "rate", "nu"]


def _qsat(c, T, es0, T0, L, Rv, Rd):
    es = np.float32(es0) * np.exp(np.float32(L / Rv) * (np.float32(1.0 / T0) - 1.0 / T))
    es = np.minimum(es, 0.5 * c.g.p3)
    eps = np.float32(Rd / Rv)
    return (eps * es / (c.g.p3 - (1 - eps) * es)).astype(np.float32)


ROUTINES = {
    "potential_temperature": lambda c, T, R, cp, p0: T * (np.float32(p0) / c.g.p3) ** np.float32(R / cp),
    "static_stability": lambda c, T, R, cp: np.float32(R / cp) * T / c.g.p3 - c.g.ddp(T),
    "absolute_vorticity": lambda c, vort, f: vort + f,
    "kinetic_energy": lambda c, u, v: np.float32(0.5) * (u * u + v * v),
    "geostrophic_imbalance_x": lambda c, v, Phi, f, iac: f * v - iac * c.g.ddlam(Phi),
    "geostrophic_imbalance_y": lambda c, u, Phi, f, ia: -f * u - ia * c.g.ddphi(Phi),
    "saturation_specific_humidity": _qsat,
    "horizontal_advection_tendency": lambda c, u, v, T, iac, ia: -(iac * u * c.g.ddlam(T) + ia * v * c.g.ddphi(T)),
    "vorticity_advection": lambda c, u, v, av, iac, ia: -(iac * u * c.g.ddlam(av) + ia * v * c.g.ddphi(av)),
    "inverse_laplacian": lambda c, x: c.g.ilap(c.g.polar_filter(x)),
    "product": lambda c, a, b: a * b,
    "column_integral": lambda c, q, g0: c.g.column(q, g0),
    "column_flux_convergence": lambda c, q, u, v, g0: -c.g.column(c.g.divergence(q * u, q * v), g0),
    "specific_volume_lowest": lambda c, Tv, R: np.float32(R) * Tv[:, -1:] / np.float32(c.g.p[-1]),
}
pso.ROUTINES.update(ROUTINES)

# ------------------------------------------------------------------------------------------------ mechanisms, PDE
MECHANISMS = {  # name: (label, law)
    "hydrostatic_adjustment": ("change of geopotential by warming or cooling of the air column below",
                               "hydrostatic"),
    "mass_convergence": ("change of the mass of the air column by the convergence of the flow", "continuity"),
    "moisture_convergence": ("change of column water vapour by the convergence of its flux", "moisture"),
    "geostrophic_adjustment": ("acceleration by the imbalance of Coriolis and pressure gradient force", "momentum"),
    "vorticity_advection": ("change of the rotational flow by advection of absolute vorticity", "momentum"),
    "rotational_advection": ("acceleration by absolute vorticity and the gradient of kinetic energy", "momentum"),
    "static_stability": ("temperature change by vertical motion through the stratification", "thermodynamic"),
    "saturation": ("change of water vapour where the air approaches saturation", "saturation"),
}
PDE_TYPES = {  # name: (label, source, when a term of this type is well posed)
    "transport": ("first-order transport equation: the property is carried along the characteristics of the flow",
                  "Evans sec. 2.1, 3.2",
                  "needs an initial condition, and a boundary condition where characteristics enter the domain"),
    "conservation_law": ("first-order conservation law in flux form", "Evans sec. 3.4, ch. 11",
                         "needs an initial condition; the flux through every boundary must be given"),
    "parabolic": ("second-order parabolic equation of the heat equation type", "Evans sec. 2.3, 7.1",
                  "well posed forward in time only if the diffusion coefficient is positive everywhere"),
    "hyperbolic_system": ("first-order hyperbolic system: waves with finite propagation speed",
                          "Evans sec. 7.3, 7.2.4",
                          "an explicit time step must be shorter than the time a wave needs to cross a grid cell"),
    "relaxation": ("zeroth-order linear term: exponential decay or growth at each point", "Evans sec. 7.4",
                   "a contraction only if the coefficient is not positive"),
    "rotation": ("zeroth-order skew-symmetric coupling of the two wind components, conserving kinetic energy",
                 "Evans sec. 2.4.3", "the coefficients of the two components must be equal and opposite"),
    "algebraic": ("zeroth-order coupling without derivatives", "Evans sec. 7.4", "bounded for a finite time"),
    "recurrence": ("difference of two time levels: a recurrence in time, not a differential term", "",
                   "the recurrence must not amplify"),
    "constraint": ("diagnostic relation without a time derivative: a vertical integral of the state",
                   "Satoh eq. 3.3.43, 3.3.44", "needs the value at one end of the integral (a boundary condition)"),
}
MECH_PDE = {
    "horizontal_advection": "transport", "vertical_advection": "transport", "propagation": "transport",
    "rotational_advection": "transport", "vorticity_advection": "transport", "coriolis": "rotation", "metric": "algebraic",
    "pressure_gradient": "hyperbolic_system", "adiabatic": "hyperbolic_system", "convergence": "hyperbolic_system",
    "gradient_forcing": "hyperbolic_system", "geostrophic_adjustment": "hyperbolic_system",
    "static_stability": "hyperbolic_system", "mass_convergence": "hyperbolic_system",
    "moisture_convergence": "conservation_law", "relaxation": "relaxation", "memory": "recurrence",
    "diffusion": "parabolic", "coupling": "algebraic", "saturation": "algebraic",
    "hydrostatic_adjustment": "constraint",
}
REFERENCE_SPEED = 50.0  # m/s, jet stream: the speed the Courant number of the mesh is quoted for

# ------------------------------------------------------------------------------------------------ terms
A, B = ("id", "inv_a_cosphi", 1), ("id", "inv_a", 1)
U0, V0, OM0, AL = ("id", "u1000", 1), ("id", "v1000", 1), ("id", "omega1000", 1), ("id", "alpha_s", 1)
# where the terms v000 already holds are stated
V000_SOURCE = {"u": "Satoh eq. 3.3.42", "v": "Satoh eq. 3.3.42", "T": "Satoh eq. 3.3.49", "q": "Satoh eq. 20.2.53"}
# first-principle terms for the equations v000 left empty: (sign, factors, source)
FIRST_PRINCIPLES = {
    # geopotential at a pressure level = geopotential of the lowest level + hydrostatic integral of temperature
    "Phi": [(+1, [("hint", "Tadv", 1)], "Satoh eq. 3.3.43, 3.3.49"),
            (+1, [("hint", "Tvert", 1)], "Satoh eq. 3.3.43, 3.3.49"),
            (+1, [AL, OM0], "Satoh eq. 3.3.43, 20.2.25"),
            (-1, [AL, A, U0, ("ddlam", "sp", 1)], "Satoh eq. 3.3.43, 20.2.25"),
            (-1, [AL, B, V0, ("ddphi", "sp", 1)], "Satoh eq. 3.3.43, 20.2.25")],
    # surface pressure: continuity integrated over the column with the kinematic condition at the ground
    "sp": [(+1, [OM0], "Satoh eq. 3.3.44, 20.2.25"),
           (-1, [A, U0, ("ddlam", "sp", 1)], "Satoh eq. 20.2.25"),
           (-1, [B, V0, ("ddphi", "sp", 1)], "Satoh eq. 20.2.25")],
    # mean sea-level pressure: the same mass budget (the reduction to sea level is not represented)
    "msl": [(+1, [OM0], "Satoh eq. 3.3.44, 20.2.25"),
            (-1, [A, U0, ("ddlam", "msl", 1)], "Satoh eq. 20.2.25"),
            (-1, [B, V0, ("ddphi", "msl", 1)], "Satoh eq. 20.2.25")],
    # 2 m temperature: the temperature equation at the lowest layer, horizontal advection only
    "t2m": [(-1, [A, U0, ("ddlam", "t2m", 1)], "Satoh eq. 3.3.49"),
            (-1, [B, V0, ("ddphi", "t2m", 1)], "Satoh eq. 3.3.49")],
    # column water vapour: the moisture equation integrated over the column, without sources
    "tcwv": [(+1, [("id", "mfc", 1)], "Satoh eq. 20.2.53")],
}
# other forms of the same laws: stored as hypotheses, tested by the gate when a generator proposes them
HYPOTHESES = {
    # the vorticity equation: the rotational wind and the balanced geopotential follow the stream function
    "u": [(-1, [B, ("ddphi", "psit", 1)], "Satoh eq. 20.2.34, 20.2.41"),
          (+1, [("id", "absvort", 1), ("id", "v", 1)], "Satoh eq. 3.3.42, sec. 1.3"),
          (-1, [A, ("ddlam", "ke", 1)], "Satoh eq. 3.3.42, 3.3.50"),
          (+1, [("id", "agx", 1)], "Satoh eq. 2.2.1, 3.3.42")],
    "v": [(+1, [A, ("ddlam", "psit", 1)], "Satoh eq. 20.2.34, 20.2.41"),
          (-1, [("id", "absvort", 1), ("id", "u", 1)], "Satoh eq. 3.3.42, sec. 1.3"),
          (-1, [B, ("ddphi", "ke", 1)], "Satoh eq. 3.3.42, 3.3.50"),
          (+1, [("id", "agy", 1)], "Satoh eq. 2.2.1, 3.3.42")],
    "T": [(+1, [("id", "stab", 1), ("id", "omega", 1)], "Satoh eq. 3.3.49, 20.2.30")],
    "Phi": [(+1, [("id", "f", 1), ("id", "psit", 1)], "Satoh eq. 2.2.1, 20.2.41"),
            (-1, [A, ("id", "u", 1), ("ddlam", "Phi", 1)], "Satoh eq. 3.3.46"),
            (-1, [B, ("id", "v", 1), ("ddphi", "Phi", 1)], "Satoh eq. 3.3.46"),
            (+1, [("id", "Rd_over_p", 1), ("id", "Tv", 1), ("id", "omega", 1)], "Satoh eq. 3.3.43, 3.3.46")],
}
# what the book's equations hold and this ontology does not (reported as notes by check)
OPEN = [
    "diabatic heating Q (radiation, condensation, turbulent fluxes) of Satoh eq. 3.3.49 has no term",
    "friction f_H of Satoh eq. 3.3.42 has no term",
    "evaporation and precipitation, the source S_q of Satoh eq. 20.2.52, have no term",
    "the height of the ground is not in the state: the lowest level (1000 hPa) stands for the surface",
]


# ------------------------------------------------------------------------------------------------ building
def is_theory(o: Onto) -> bool:
    return (TC.src_satoh, RDF.type, TC.Source) in o.g


def _mechanism_hook(o, eq, factors):
    if not is_theory(o):
        return None
    Q = o.quantities()
    fac = [(op, Q[q].slice_of or q) for op, q, _ in canon(factors)]
    ops, qs = {op for op, _ in fac}, {q for _, q in fac}
    der = [(op, q) for op, q in fac if op in ("ddlam", "ddphi", "ddp")]
    if ops & {"dlag", "anom", "lap"}:
        return None
    if "hint" in ops:
        return "hydrostatic_adjustment"
    if "psit" in qs or "vadv" in qs:
        return "vorticity_advection"
    if qs & {"agx", "agy"}:
        return "geostrophic_adjustment"
    if "mfc" in qs:
        return "moisture_convergence"
    if "absvort" in qs or (der and der[0][1] == "ke" and eq in ("u", "v")):
        return "rotational_advection"
    if "Tvert" in qs or ("stab" in qs and "omega" in qs):
        return "static_stability"
    if "qsat" in qs:
        return "saturation"
    if ("id", "omega") in fac and not der and eq in ("sp", "msl", "Phi") and not qs & {"kappa_over_p", "Rd_over_p"}:
        return "mass_convergence"
    if "Tadv" in qs:
        return "horizontal_advection"
    return None


pso.MECHANISM_HOOKS.append(_mechanism_hook)


def _type_hook(o, eq, factors):
    if not is_theory(o):
        return None
    Q = o.quantities()
    n_sym = 0
    for op, q, p in factors:
        base = Q[q].slice_of or q
        if op == "hint" and base not in HINT_ON:
            return f"hydrostatic integral of {q}, which is no temperature"
        if base in SYMBOLS:
            n_sym += 1
            if op != "id" and op not in ADMITS.get(base, ()):
                return f"operator {op} on the derived symbol {q}"
    if n_sym > 1 and len(factors) > 2:
        return "more than one derived symbol in a term of three or more factors"
    return None


gate.TYPE_HOOKS.append(_type_hook)


def features(o: Onto, eq):
    """The terms the learner can use for one equation: accepted, the typed search space, the book's hypotheses."""
    from . import propose
    pool, _ = propose.pool(o, eq)
    return [t.factors for t in o.terms(eq)] + pool + hypotheses(o, eq)


def extend(o: Onto) -> Onto:
    """Add the theory layer to an ontology that holds the PSO layers (idempotent)."""
    if not pso.is_extended(o):
        pso.extend(o)
    g = o.g
    first = not is_theory(o)
    for c in (TC.Source, TC.PdeType):
        g.add((c, RDF.type, OWL.Class))
    for p in (TC.pdeType, TC.underLaw):
        g.add((p, RDF.type, OWL.ObjectProperty))
    g.add((TC.pdeType, RDFS.domain, PSO.PhysicalBehaviour))
    g.add((TC.pdeType, RDFS.range, TC.PdeType))
    g.add((TC.Hypothesis, RDF.type, TC.Status))
    for name, label in SOURCES.items():
        g.add((TC[name], RDF.type, TC.Source))
        g.add((TC[name], RDFS.label, Literal(label)))

    def stated(n, text):
        g.add((n, TC.statedIn, Literal(text)))

    for law, src in LAW_SOURCE.items():
        stated(TC[f"law_{law}"], src)
    for law, (label, rel, src) in NEW_LAWS.items():
        g.add((TC[f"law_{law}"], RDF.type, TC.PhysicalLaw))
        g.add((TC[f"law_{law}"], RDFS.label, Literal(label)))
        stated(TC[f"law_{law}"], src)
        g.add((TC[rel], RDF.type, OWL.ObjectProperty))
        g.add((TC[rel], RDFS.subPropertyOf, PSO.physicallyRelatedTo))
        g.add((TC[rel], TC.underLaw, TC[f"law_{law}"]))
    rel_of = {**pso.REL_OF_LAW, **{k: v[1] for k, v in NEW_LAWS.items()}}
    for name, (cls, label, bearer, value, unit) in CONSTANTS.items():
        n = TC[name]
        g.add((n, RDF.type, cls))
        g.add((n, RDFS.label, Literal(label)))
        g.add((n, BFO.sDependsOn, TC[bearer]))
        if (n, TC.value, None) not in g:
            g.add((n, TC.value, Literal(float(value), datatype=XSD.double)))
        g.add((n, TC.unit, Literal(unit)))
    # the hydrostatic integral as an operator
    n = TC.op_hint
    g.add((n, RDF.type, TC.Operator))
    g.add((n, RDFS.label, Literal("hydrostatic integral from the level down to the lowest level")))
    g.add((n, TC.name, Literal("hint")))
    for k, d in zip(DIMS, (0, 2, -2, -1)):
        g.add((n, TC[k], Literal(d, datatype=XSD.integer)))
    g.add((n, TC.parity, Literal(1, datatype=XSD.integer)))
    g.add((n, TC.implementedBy, Literal("grid.hint: trapezoid sum of R_d x d(ln p), zero at the lowest level")))
    g.add((n, TC.inputs, Literal("mat_gas_constant")))
    g.add((n, TC.underLaw, TC.law_hydrostatic))
    stated(n, "Satoh eq. 3.3.43")
    # symbols: the physical property, the symbol that is about it, and its implementation record
    for name, (dims, par, shape, label, routine, inputs, bearer, rels, src) in SYMBOLS.items():
        if (TC[f"q_{name}"], TC.shape, None) not in g:
            o._add_quantity(name, "DiagnosticVariable", dims, par, shape, label)
        prop, q = TC[f"prop_{name}"], TC[f"q_{name}"]
        g.add((prop, RDF.type, PSO.PhysicalProperty))
        g.add((prop, RDFS.label, Literal(label)))
        g.add((prop, BFO.sDependsOn, TC[bearer]))
        g.add((q, PSO.isAbout, prop))
        g.add((q, TC.implementedBy, Literal(routine)))
        g.add((q, TC.inputs, Literal(" ".join(inputs))))
        stated(q, src)
        for i in inputs:
            if i.startswith("q_"):
                g.add((q, TC.derivedFrom, TC[i]))
    for name, (_, _, _, _, _, _, _, rels, _) in SYMBOLS.items():
        for law, others in rels:
            for b in others:
                g.add((TC[f"prop_{name}"], TC[rel_of[law]], TC[f"prop_{b}"]))
    for law, a, others in RELATIONS:
        for b in others:
            g.add((TC[f"prop_{a}"], TC[rel_of[law]], TC[f"prop_{b}"]))
    for name in POSITIVE:
        g.add((TC[f"q_{name}"], TC.sign, Literal("positive")))
    # mechanisms and their PDE types
    for name, (label, law) in MECHANISMS.items():
        n = TC[f"mech_{name}"]
        g.add((n, RDF.type, TC.Mechanism))
        g.add((n, RDFS.label, Literal(label)))
        g.add((n, BFO.processProfileOf, TC.proc_atmospheric_flow))
        g.add((n, TC.followsLaw, TC[f"law_{law}"]))
    for name, (label, src, cond) in PDE_TYPES.items():
        n = TC[f"pde_{name}"]
        g.add((n, RDF.type, TC.PdeType))
        g.add((n, RDFS.label, Literal(label)))
        g.add((n, TC.wellPosedIf, Literal(cond)))
        if src:
            stated(n, src)
    for mech, pde in MECH_PDE.items():
        g.add((TC[f"mech_{mech}"], TC.pdeType, TC[f"pde_{pde}"]))
    # the kinematic boundary condition at the ground; the surface pressure equation implements it
    bc = TC.bc_ground
    g.add((bc, RDF.type, PSO.BoundaryCondition))
    g.add((bc, RDFS.label, Literal("no air crosses the ground: omega at the lowest layer is the rate of change of "
                                   "surface pressure following the flow")))
    for x in (TC.obj_atmosphere, TC.surf_ground, TC.prop_omega, TC.prop_sp):
        g.add((bc, PSO.isAbout, x))
    g.add((bc, TC.implementedBy, Literal("the terms of tc:eq_sp")))
    stated(bc, "Satoh eq. 20.2.23, 20.2.25")
    stated(TC.bc_top, "Satoh eq. 20.2.23")
    # the mesh, the step and the flow speed fix the Courant number: one-day steps cannot be iterated
    cn = courant(o)
    g.set((TC.timestep_day, TC.courantNumber, Literal(f"{cn:.1f}")))
    g.set((TC.timestep_day, TC.integration, Literal(
        "direct forecast per lead" if cn > 1 else "iteration of the time step")))
    stated(TC.timestep_day, "Evans sec. 7.2.4")
    o._q = o._o = None
    if first:
        for eq, src in V000_SOURCE.items():
            for t in o.terms(eq):
                stated(TC[t.tid], src)
        for eq, terms in FIRST_PRINCIPLES.items():
            for sign, factors, src in terms:
                t = Term(eq, canon(factors), [float(sign)] * n_coef(eq), "Accepted",
                         pso.mechanism_of(o, eq, factors), "primitive_equations", 0)
                o.add_term(t)
                stated(TC[t.tid], src)
        for eq, terms in HYPOTHESES.items():
            for sign, factors, src in terms:
                t = Term(eq, canon(factors), [float(sign)] * n_coef(eq), "Hypothesis",
                         pso.mechanism_of(o, eq, factors), "textbook", 0)
                o.add_term(t)
                stated(TC[t.tid], src)
    pso.sync(o)
    return o


def courant(o: Onto, lat=60.0) -> float:
    """Courant number of the one-day step for the reference flow speed at the given latitude."""
    g, val = o.g, pso.values(o)
    dx = val["shape_earth"] * np.cos(np.deg2rad(lat)) * 2 * np.pi / int(g.value(TC.mesh_latlon, TC.nlon))
    return float(REFERENCE_SPEED * val["timestep_day"] / dx)


def hypotheses(o: Onto, eq):
    """Factors of the terms the book states for this equation that the data have not judged yet."""
    return [t.factors for t in o.terms(eq, status="Hypothesis")]


# ------------------------------------------------------------------------------------------------ the gate
def _positive(o, q):
    Q = o.quantities()
    return (TC[f"q_{Q[q].slice_of or q}"], TC.sign, Literal("positive")) in o.g


def pde_type(o: Onto, eq, factors) -> str:
    n = o.g.value(TC["mech_" + pso.mechanism_of(o, eq, factors)], TC.pdeType)
    return "" if n is None else str(n).split("#pde_")[1]


def _own(o, eq, factors, op):
    """The other factors if the term is op(the variable of the equation) times them, else None."""
    fac = canon(factors)
    hit = [f for f in fac if f[0] == op and f[1] == eq and f[2] == 1]
    return [f for f in fac if f not in hit] if len(hit) == 1 else None


def structure_problem(o: Onto, eq, factors):
    """No data needed. A diffusion term of the variable itself is parabolic only if its coefficient has one sign
    everywhere (Evans 7.1.1): every other factor must be a positive quantity without an operator."""
    rest = _own(o, eq, factors, "lap")
    if rest is not None:
        bad = [f"{op}({q})" for op, q, p in rest if op != "id" or (p % 2 and not _positive(o, q))]
        if bad:
            return f"diffusion coefficient of indefinite sign ({', '.join(bad)}): not parabolic"
    return None


def coefficient_problem(o: Onto, eq, factors, coef_by_lead, tol=0.05):
    """With the fitted coefficients {lead in days: (levels,)}. None, or why the term is ill posed.
    diffusion     the diffusivity (coefficient times positive factors) must not be negative: the backward heat
                  equation is ill posed (Evans 2.3, 7.1)
    relaxation    x' = c rate x over a lead of L days multiplies the anomaly by 1 + L c: |1 + L c| <= 1 (Evans 7.4)
    Coefficients within tol of the largest magnitude over the levels count as zero (fit noise)."""
    rest_d, rest_r = _own(o, eq, factors, "lap"), _own(o, eq, factors, "anom")
    if rest_d is None and rest_r is None:
        return None
    for lead, c in coef_by_lead.items():
        c = np.asarray(c, float)
        eps = tol * max(np.abs(c).max(), 1e-300)
        if rest_d is not None and structure_problem(o, eq, factors) is None and (c < -eps).any():
            return f"negative diffusivity at lead {lead} (backward heat equation)"
        if rest_r is not None and [f[:2] for f in rest_r] == [("id", "rate")]:
            amp = 1 + float(lead) * c
            if (c > eps).any() or (amp < -1 - tol).any():
                return f"relaxation amplifies the anomaly at lead {lead}"
    return None


def violations(o: Onto):
    """Accepted terms whose stored coefficients break a well-posedness condition: [(eq, term, reason)]."""
    out = []
    for t in o.terms():
        r = structure_problem(o, t.eq, t.factors) or coefficient_problem(
            o, t.eq, t.factors, t.lead_coef or {"1": t.coef})
        if r:
            out.append((t.eq, t.sig, r))
    return out


def check(o: Onto):
    """Competency of the theory layer: (problems, notes)."""
    g, problems, notes = o.g, [], []
    for n in g.subjects(RDF.type, TC.Mechanism):
        t = list(g.objects(n, TC.pdeType))
        if len(t) != 1 or (t[0], RDF.type, TC.PdeType) not in g:
            problems.append(f"{n} has no single PDE type")
    for n in g.subjects(RDF.type, TC.PdeType):
        if (n, TC.wellPosedIf, None) not in g:
            problems.append(f"{n} states no condition")
    bcs = set(g.subjects(RDF.type, PSO.BoundaryCondition))
    used = {pso.mechanism_of(o, t.eq, t.factors) for t in o.terms()}
    # characteristics of the vertical transport cross the top and the ground (Evans 3.2.3): both need a condition
    if "vertical_advection" in used:
        for s in (TC.surf_top, TC.surf_ground):
            if not any((bc, PSO.isAbout, s) in g for bc in bcs):
                problems.append(f"vertical transport without a boundary condition on {str(s).split('#')[1]}")
    for t in o.terms(status=None):
        if t.proposed_by in ("primitive_equations", "textbook") and (TC[t.tid], TC.statedIn, None) not in g:
            problems.append(f"term {t.eq} {t.sig} is from the book but cites no equation")
    for name in SYMBOLS:
        if (TC[f"q_{name}"], TC.statedIn, None) not in g:
            problems.append(f"symbol {name} cites no equation")
    if (TC.bc_ground, RDF.type, PSO.BoundaryCondition) in g and not o.terms("sp"):
        notes.append("the boundary condition at the ground has no term left that implements it (eq_sp is empty)")
    cn = g.value(TC.timestep_day, TC.courantNumber)
    if cn is not None and float(cn) > 1:
        notes.append(f"Courant number {float(cn):.1f} at 60 deg for {REFERENCE_SPEED:.0f} m/s: the one-day step "
                     f"cannot be iterated, forecasts are direct per lead")
    # the Coriolis terms conserve energy only as a skew pair
    cu = [t for t in o.terms("u") if signature(t.factors) == signature([("id", "f", 1), ("id", "v", 1)])]
    cv = [t for t in o.terms("v") if signature(t.factors) == signature([("id", "f", 1), ("id", "u", 1)])]
    if cu and cv:
        a, b = np.array(cu[0].coef), np.array(cv[0].coef)
        if (a * b > 0).any():
            notes.append("the Coriolis terms of u and v have the same sign at some level: not a rotation")
    elif cu or cv:
        notes.append("only one of the two Coriolis terms is left: the pair does not conserve energy")
    notes += [f"open: {x}" for x in OPEN]
    return problems, notes


# ------------------------------------------------------------------------------------------------ text for the LLM
def _section(o: Onto):
    if not is_theory(o):
        return []
    g, L = o.g, ["\n# theory: sources, and the type of partial differential equation of each mechanism"]
    for n in sorted(g.subjects(RDF.type, TC.Source)):
        L.append(f'{pso._n(n)} a tc:Source ; rdfs:label "{g.value(n, RDFS.label)}" .')
    for n in sorted(g.subjects(RDF.type, TC.PdeType)):
        s = f'{pso._n(n)} a tc:PdeType ; rdfs:label "{g.value(n, RDFS.label)}" ; ' \
            f'tc:wellPosedIf "{g.value(n, TC.wellPosedIf)}"'
        if (n, TC.statedIn, None) in g:
            s += f' ; tc:statedIn "{g.value(n, TC.statedIn)}"'
        L.append(s + " .")
    return L


pso.EXTRA["classes"] += [(TC.Source, None, None), (TC.PdeType, None, None)]
pso.EXTRA["relations"] += [(TC.pdeType, PSO.PhysicalBehaviour, TC.PdeType, None)]
pso.EXTRA["laws"].update({k: v[1] for k, v in NEW_LAWS.items()})
pso.EXTRA["props"] += [TC.pdeType, TC.statedIn, TC.sign, TC.courantNumber, TC.integration]
pso.EXTRA["sections"].append(_section)


def term_source(o: Onto, eq, factors):
    from .onto import term_id
    v = o.g.value(TC[term_id(eq, factors)], TC.statedIn)
    return None if v is None else str(v)


def summary(o: Onto):
    """Counts for reports: terms from the book by status, symbols, mechanisms by PDE type."""
    book = [t for t in o.terms(status=None) if (TC[t.tid], TC.statedIn, None) in o.g]
    by = {}
    for t in book:
        by[t.status] = by.get(t.status, 0) + 1
    return {"book_terms": by, "symbols": len(SYMBOLS), "pde_types": len(PDE_TYPES),
            "equations_with_terms": sum(1 for eq in EQUATION_VARS if o.terms(eq))}
