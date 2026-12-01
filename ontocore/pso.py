"""The tendency core on the Physics-based Simulation Ontology (PSO).

Reference: H. Cheong and A. Butscher, "Physics-based simulation ontology: an ontology to support modelling and
reuse of data for physics-based simulation", J. Engineering Design 30 (2019) 655-687.

PSO has two parts, and so has this ontology:

  PSO-Physics  what exists in the phenomenon, independent of any solver (BFO categories)
               process, physical behaviour, object / object aggregate / fiat object part / fiat object surface,
               material substance, physical property, material property, shape, field, contact
               relations: occupies temporal region, process profile of, has participant, continuant part of,
               located in, s-depends on, made of, physically related to
  PSO-Sim      information content entities that are *about* the physics and that a solver needs
               domain, geometric model, mesh, boundary condition, initial condition, time step
               relation: is about

How the tendency core maps onto it:

  the flow of the global atmosphere                     bfo:Process, with the Earth-atmosphere aggregate as participant
  momentum / thermodynamic / moisture / mass behaviour  pso:PhysicalBehaviour (process profiles; each follows a law)
  advection, Coriolis, pressure gradient, ...           tc:Mechanism (a behaviour at the grain of one equation term)
  wind, temperature, humidity, geopotential, ...        pso:PhysicalProperty, s-depends on the atmosphere or a part
  R_d, c_p, virtual-temperature coefficient             pso:MaterialProperty of the substance moist air
  radius and rotation of the Earth, gravity             pso:Shape, pso:PhysicalProperty, pso:Field of the Earth
  omega ~ divergence, Tv ~ (T, q), Phi ~ Tv, ...        pso:physicallyRelatedTo (sub-relations name the law)
  ------------------------------------------------------------------------------------------------------------
  u, v, T, ... as symbols of the equations              tc:Quantity (PSO-Sim), is about the physical property
  1/(a cos(lat)), f, kappa/p, ...                       tc:Quantity parameters, is about shape / rotation / material
  equation, term, factor, operator                      information content entities; a term is about a mechanism
  lat-lon-pressure grid, one-day step, ERA5 state       pso:Mesh, pso:TimeStep, pso:InitialCondition
  omega = 0 at the top                                  pso:BoundaryCondition (about the top surface and omega)
  ERA5 channel, numerical routine                       tc:implementedBy / tc:inputs: the solver data item of the
                                                        symbol (the last columns of Tables 3-5 of the paper)

The implementation link is executable: PsoContext evaluates every symbol through the routine and the inputs the
ontology records, with the constants taken from the physics layer (change the rotation rate in the Turtle file
and the Coriolis terms change). Learning touches the physics layer too: an accepted term that couples two
properties with no known law between them adds a tc:relatedByEvidence edge (sync).

The BFO and PSO terms are transcribed under local namespaces with readable names (the paper publishes no IRIs);
rdfs:seeAlso points to the OBO IRI of each BFO class. tc:PhysicalLaw and tc:Mechanism are extensions.
"""
import os

import numpy as np
from rdflib import Graph, Literal, Namespace, RDF, RDFS, OWL, XSD

from . import contract as C
from .compile import Context
from .onto import CHANNEL_OF, EQUATION_VARS, OPERATORS, QUANTITIES, TC, Onto, canon

BASE = "https://github.com/nayehyeon61-glitch/ontology-core/"
PSO = Namespace(BASE + "pso#")
BFO = Namespace(BASE + "bfo#")
OBO = "http://purl.obolibrary.org/obo/BFO_"
SHAPES = os.path.join(os.path.dirname(__file__), "..", "ontology", "pso_shapes.ttl")

# ------------------------------------------------------------------------------------------------ classes
# (class, parent, OBO id of the BFO class)
CLASSES = [
    (BFO.Continuant, None, "0000002"), (BFO.Occurrent, None, "0000003"),
    (BFO.IndependentContinuant, BFO.Continuant, "0000004"),
    (BFO.SpecificallyDependentContinuant, BFO.Continuant, "0000020"),
    (BFO.GenericallyDependentContinuant, BFO.Continuant, "0000031"),
    (BFO.MaterialEntity, BFO.IndependentContinuant, "0000040"),
    (BFO.Object, BFO.MaterialEntity, "0000030"), (BFO.ObjectAggregate, BFO.MaterialEntity, "0000027"),
    (BFO.FiatObjectPart, BFO.MaterialEntity, "0000024"), (PSO.FiatObjectSurface, BFO.FiatObjectPart, None),
    (PSO.MaterialSubstance, BFO.MaterialEntity, None), (BFO.Site, BFO.IndependentContinuant, "0000029"),
    (BFO.Quality, BFO.SpecificallyDependentContinuant, "0000019"),
    (PSO.PhysicalProperty, BFO.Quality, None), (PSO.MaterialProperty, BFO.Quality, None),
    (PSO.Shape, BFO.Quality, None), (BFO.RelationalQuality, BFO.Quality, "0000145"),
    (PSO.Contact, BFO.RelationalQuality, None),
    (BFO.Disposition, BFO.SpecificallyDependentContinuant, "0000016"), (PSO.Field, BFO.Disposition, None),
    (BFO.Process, BFO.Occurrent, "0000015"), (BFO.ProcessProfile, BFO.Occurrent, "0000144"),
    (PSO.PhysicalBehaviour, BFO.ProcessProfile, None), (TC.Mechanism, PSO.PhysicalBehaviour, None),
    (BFO.OneDimensionalTemporalRegion, BFO.Occurrent, "0000038"),
    (PSO.InformationContentEntity, BFO.GenericallyDependentContinuant, None),
    (PSO.Domain, PSO.InformationContentEntity, None), (PSO.GeometricModel, PSO.InformationContentEntity, None),
    (PSO.Mesh, PSO.GeometricModel, None), (PSO.BoundaryCondition, PSO.InformationContentEntity, None),
    (PSO.InitialCondition, PSO.InformationContentEntity, None), (PSO.TimeStep, PSO.InformationContentEntity, None),
    (TC.Quantity, PSO.InformationContentEntity, None), (TC.Operator, PSO.InformationContentEntity, None),
    (TC.Factor, PSO.InformationContentEntity, None), (TC.Term, PSO.InformationContentEntity, None),
    (TC.Equation, PSO.InformationContentEntity, None), (TC.PhysicalLaw, None, None),
]
DISJOINT = [(BFO.Continuant, BFO.Occurrent), (BFO.IndependentContinuant, BFO.SpecificallyDependentContinuant),
            (BFO.IndependentContinuant, BFO.GenericallyDependentContinuant),
            (BFO.SpecificallyDependentContinuant, BFO.GenericallyDependentContinuant),
            (PSO.PhysicalProperty, PSO.MaterialProperty), (BFO.Process, BFO.ProcessProfile)]

# ------------------------------------------------------------------------------------------------ relations
# (property, domain, range, super-property)
RELATIONS = [
    (BFO.occupiesTemporalRegion, BFO.Occurrent, BFO.OneDimensionalTemporalRegion, None),
    (BFO.processProfileOf, BFO.ProcessProfile, BFO.Process, None),
    (BFO.hasParticipant, BFO.Process, BFO.Continuant, None),
    (BFO.continuantPartOf, BFO.Continuant, BFO.Continuant, None),
    (BFO.locatedIn, BFO.IndependentContinuant, BFO.IndependentContinuant, None),
    (BFO.sDependsOn, BFO.SpecificallyDependentContinuant, BFO.IndependentContinuant, None),
    (PSO.madeOf, BFO.MaterialEntity, PSO.MaterialSubstance, None),
    (PSO.physicallyRelatedTo, BFO.SpecificallyDependentContinuant, BFO.SpecificallyDependentContinuant, None),
    (PSO.isAbout, PSO.InformationContentEntity, None, None),
    (TC.followsLaw, PSO.PhysicalBehaviour, TC.PhysicalLaw, None),
    (TC.represents, TC.Term, TC.Mechanism, PSO.isAbout),
    (TC.derivedFrom, TC.Quantity, TC.Quantity, None),
]
# sub-relations of pso:physicallyRelatedTo: which law relates the two properties
LAWS = {
    "momentum": "Newton's second law for air on the rotating sphere",
    "thermodynamic": "first law of thermodynamics",
    "moisture": "conservation of water vapour",
    "continuity": "conservation of mass (continuity)",
    "hydrostatic": "hydrostatic balance",
    "ideal_gas": "ideal gas law for moist air",
    "kinematic": "kinematic definition from the wind field",
    "transport": "transport of a property by the flow (material derivative)",
    "empirical": "statistical regularity found in the reanalysis, no first-principle law",
}
REL_OF_LAW = {"momentum": "relatedByMomentum", "thermodynamic": "relatedByThermodynamics",
              "moisture": "relatedByMoisture", "continuity": "relatedByContinuity",
              "hydrostatic": "relatedByHydrostatics", "ideal_gas": "relatedByIdealGas",
              "kinematic": "relatedByKinematics", "transport": "relatedByTransport",
              "empirical": "relatedByEvidence"}
# known relations between physical properties (law, property, [properties])
PHYSICAL_RELATIONS = [
    ("continuity", "omega", ["div"]), ("kinematic", "div", ["u", "v"]), ("kinematic", "vort", ["u", "v"]),
    ("ideal_gas", "Tv", ["T", "q"]), ("hydrostatic", "Phi", ["Tv"]), ("hydrostatic", "msl", ["sp", "t2m"]),
    ("hydrostatic", "sp", ["Phi"]),
    ("momentum", "u", ["v", "Phi", "rotation"]), ("momentum", "v", ["Phi", "rotation"]),
    ("thermodynamic", "T", ["omega"]), ("thermodynamic", "t2m", ["T"]), ("moisture", "tcwv", ["q"]),
    ("transport", "u", ["omega"]), ("transport", "v", ["omega"]),
    ("transport", "T", ["u", "v"]), ("transport", "q", ["u", "v", "omega"]),
]

# ------------------------------------------------------------------------------------------------ physics layer
BEHAVIOURS = {  # name: (label, law, equations that are about it)
    "momentum": ("momentum behaviour of the atmosphere", "momentum", ["u", "v"]),
    "thermodynamic": ("thermodynamic behaviour of the atmosphere", "thermodynamic", ["T", "t2m"]),
    "moisture": ("moisture behaviour of the atmosphere", "moisture", ["q", "tcwv"]),
    "mass": ("mass and pressure behaviour of the atmosphere", "continuity", ["Phi", "sp", "msl"]),
}
MECHANISMS = {  # name: (label, law)
    "horizontal_advection": ("transport by the horizontal wind", "transport"),
    "vertical_advection": ("transport by the vertical motion", "transport"),
    "coriolis": ("deflection by the rotation of the Earth", "momentum"),
    "metric": ("curvature acceleration on the sphere", "momentum"),
    "pressure_gradient": ("acceleration by the pressure (geopotential) gradient", "momentum"),
    "adiabatic": ("heating by adiabatic compression", "thermodynamic"),
    "convergence": ("stretching by the divergence of the flow", "continuity"),
    "relaxation": ("relaxation toward the seasonal mean state", "empirical"),
    "memory": ("persistence of the change since the previous day", "empirical"),
    "diffusion": ("mixing by unresolved eddies", "empirical"),
    "propagation": ("propagation of the pattern at a fixed rate", "empirical"),
    "gradient_forcing": ("forcing by the gradient of another property", "empirical"),
    "coupling": ("local coupling to another property", "empirical"),
}
SURFACE_PROPS = ("t2m", "sp", "msl")
VARIABLES = [n for n, q in QUANTITIES.items() if q[0] in ("PrognosticVariable", "DiagnosticVariable")]
LAYERS = (1000, 850, 700, 500)
# physics entities that carry a number: name: (class, label, bearer, value, unit)
CONSTANTS = {
    "prop_rotation": (PSO.PhysicalProperty, "rotation rate of the Earth", "obj_earth", C.OMEGA, "s-1"),
    "shape_earth": (PSO.Shape, "sphere of the Earth (radius)", "obj_earth", C.A_EARTH, "m"),
    "field_gravity": (PSO.Field, "gravitational field of the Earth", "obj_earth", C.G0, "m s-2"),
    "mat_gas_constant": (PSO.MaterialProperty, "specific gas constant of dry air", "sub_moist_air", C.R_DRY,
                         "J kg-1 K-1"),
    "mat_heat_capacity": (PSO.MaterialProperty, "specific heat capacity of air at constant pressure",
                          "sub_moist_air", C.CP_DRY, "J kg-1 K-1"),
    "mat_virtual_coefficient": (PSO.MaterialProperty, "virtual temperature coefficient of water vapour",
                                "sub_moist_air", C.VIRT, "1"),
}

# ------------------------------------------------------------------------------------------------ sim layer
# what each parameter symbol is about (physics entities)
PARAMETER_ABOUT = {
    "inv_a_cosphi": ["shape_earth"], "inv_a": ["shape_earth"], "tanphi_over_a": ["shape_earth"],
    "f": ["prop_rotation"], "kappa_over_p": ["mat_gas_constant", "mat_heat_capacity"],
    "Rd_over_p": ["mat_gas_constant"], "rate": ["interval_forecast"], "nu": ["mech_diffusion"],
}
# symbol: (routine, inputs). Inputs: q_<symbol>, channel:<ERA5 channel>, or an entity that carries tc:value.
BINDINGS = {
    **{n: ("data_channel", [f"channel:{ch}"]) for n, ch in CHANNEL_OF.items()},
    "omega": ("continuity_integral", ["q_u", "q_v"]),
    "Tv": ("virtual_temperature", ["q_T", "q_q", "mat_virtual_coefficient"]),
    "div": ("divergence", ["q_u", "q_v"]), "vort": ("vorticity", ["q_u", "q_v"]),
    "inv_a_cosphi": ("inverse_a_cosphi", ["shape_earth"]), "inv_a": ("inverse_a", ["shape_earth"]),
    "tanphi_over_a": ("tanphi_over_a", ["shape_earth"]), "f": ("coriolis_parameter", ["prop_rotation"]),
    "kappa_over_p": ("kappa_over_pressure", ["mat_gas_constant", "mat_heat_capacity"]),
    "Rd_over_p": ("gas_constant_over_pressure", ["mat_gas_constant"]),
    "rate": ("inverse_time_step", ["timestep_day"]), "nu": ("reference_value", ["q_nu"]),
}
ERA5_NAME = {"z": "geopotential", "q": "specific_humidity", "t": "temperature", "u": "u_component_of_wind",
             "v": "v_component_of_wind", "t2m": "2m_temperature", "sp": "surface_pressure",
             "tcwv": "total_column_water_vapour", "msl": "mean_sea_level_pressure"}
OPERATOR_IMPL = {
    "id": "identity", "ddlam": "grid.ddlam: centred difference, periodic in longitude",
    "ddphi": "grid.ddphi: centred difference in latitude, one-sided at the poleward rows",
    "ddp": "grid.ddp: centred difference on the pressure levels, one-sided at top and bottom",
    "lap": "grid.lap: spherical Laplacian from the same differences",
    "anom": "state minus the day-of-year climatology of the training years",
    "dlag": "state minus the state of the previous day",
}


def _pole(g):
    return g.pole


ROUTINES = {
    "data_channel": lambda c, ch: c.channel(c.x, ch),
    "continuity_integral": lambda c, u, v: c.g.omega(u, v),
    "virtual_temperature": lambda c, T, q, eps: T * (1.0 + np.float32(eps) * q),
    "divergence": lambda c, u, v: c.g.divergence(u, v),
    "vorticity": lambda c, u, v: c.g.vorticity(u, v),
    "inverse_a_cosphi": lambda c, a: np.where(_pole(c.g), 0.0, 1.0 / (a * np.where(
        _pole(c.g), 1.0, np.cos(c.g.latr[:, None])))).astype(np.float32),
    "inverse_a": lambda c, a: np.full((c.g.H, 1), 1.0 / a, np.float32),
    "tanphi_over_a": lambda c, a: np.where(_pole(c.g), 0.0, np.tan(c.g.latr[:, None]) / a).astype(np.float32),
    "coriolis_parameter": lambda c, om: (2 * om * np.sin(c.g.latr[:, None])).astype(np.float32),
    "kappa_over_pressure": lambda c, R, cp: np.float32(R / cp) / c.g.p3,
    "gas_constant_over_pressure": lambda c, R: np.float32(R) / c.g.p3,
    "inverse_time_step": lambda c, dt: np.float32(1.0 / dt),
    "reference_value": lambda c, v: np.float32(v),
}


# ------------------------------------------------------------------------------------------------ building
def _lit(v):
    return Literal(float(v), datatype=XSD.double)


def mesh(o: Onto):
    """(nlat, nlon) of the grid the ontology describes, or None."""
    g = o.g
    n, m = g.value(TC.mesh_latlon, TC.nlat), g.value(TC.mesh_latlon, TC.nlon)
    return None if n is None or m is None else (int(n), int(m))


def set_mesh(o: Onto, nlat, nlon) -> Onto:
    """Put the ontology on another latitude-longitude grid (one value each; extend only adds)."""
    g = o.g
    g.set((TC.mesh_latlon, TC.nlat, Literal(int(nlat), datatype=XSD.integer)))
    g.set((TC.mesh_latlon, TC.nlon, Literal(int(nlon), datatype=XSD.integer)))
    return o


def extend(o: Onto, nlat=32, nlon=64) -> Onto:
    """Add the PSO-Physics and PSO-Sim layers to a tendency-core ontology and link the two (idempotent)."""
    g = o.g
    g.bind("pso", PSO)
    g.bind("bfo", BFO)
    for c, parent, obo in CLASSES:
        g.add((c, RDF.type, OWL.Class))
        if parent is not None:
            g.add((c, RDFS.subClassOf, parent))
        if obo:
            g.add((c, RDFS.seeAlso, Literal(OBO + obo, datatype=XSD.anyURI)))
    for a, b in DISJOINT:
        g.add((a, OWL.disjointWith, b))
    for p, dom, ran, sup in RELATIONS:
        g.add((p, RDF.type, OWL.ObjectProperty))
        if dom is not None:
            g.add((p, RDFS.domain, dom))
        if ran is not None:
            g.add((p, RDFS.range, ran))
        if sup is not None:
            g.add((p, RDFS.subPropertyOf, sup))
    g.add((PSO.physicallyRelatedTo, RDF.type, OWL.SymmetricProperty))
    g.add((PSO.physicallyRelatedTo, RDF.type, OWL.TransitiveProperty))
    for law, label in LAWS.items():
        g.add((TC[f"law_{law}"], RDF.type, TC.PhysicalLaw))
        g.add((TC[f"law_{law}"], RDFS.label, Literal(label)))
        r = TC[REL_OF_LAW[law]]
        g.add((r, RDF.type, OWL.ObjectProperty))
        g.add((r, RDFS.subPropertyOf, PSO.physicallyRelatedTo))
        g.add((r, TC.underLaw, TC[f"law_{law}"]))

    def ind(name, cls, label):
        g.add((TC[name], RDF.type, cls))
        g.add((TC[name], RDFS.label, Literal(label)))
        return TC[name]

    # ---- PSO-Physics
    proc = ind("proc_atmospheric_flow", BFO.Process, "flow of the global atmosphere")
    ind("interval_forecast", BFO.OneDimensionalTemporalRegion, "forecast interval of 1 to 10 days")
    g.add((proc, BFO.occupiesTemporalRegion, TC.interval_forecast))
    agg = ind("agg_earth_atmosphere", BFO.ObjectAggregate, "the Earth and its atmosphere")
    g.add((proc, BFO.hasParticipant, agg))
    atm = ind("obj_atmosphere", BFO.Object, "the global atmosphere, a portion of air")
    earth = ind("obj_earth", BFO.Object, "the rotating Earth")
    air = ind("sub_moist_air", PSO.MaterialSubstance, "moist air: dry air and water vapour")
    g.add((atm, BFO.continuantPartOf, agg))
    g.add((earth, BFO.continuantPartOf, agg))
    g.add((atm, PSO.madeOf, air))
    for lv in LAYERS:
        g.add((ind(f"layer_{lv}", BFO.FiatObjectPart, f"air layer at {lv} hPa"), BFO.continuantPartOf, atm))
    g.add((ind("surf_ground", PSO.FiatObjectSurface, "lowest air layer, in contact with the ground"),
           BFO.continuantPartOf, atm))
    g.add((ind("surf_top", PSO.FiatObjectSurface, "top of the atmosphere at zero pressure"),
           BFO.continuantPartOf, atm))
    g.add((ind("surf_earth", PSO.FiatObjectSurface, "surface of the Earth, land and ocean"),
           BFO.continuantPartOf, earth))
    ind("contact_ground", PSO.Contact, "contact between the atmosphere and the surface of the Earth")
    g.add((TC.contact_ground, BFO.sDependsOn, TC.surf_ground))
    g.add((TC.contact_ground, BFO.sDependsOn, TC.surf_earth))
    ind("shape_atmosphere", PSO.Shape, "thin spherical shell of the atmosphere")
    g.add((TC.shape_atmosphere, BFO.sDependsOn, atm))
    for name, (cls, label, bearer, value, unit) in CONSTANTS.items():
        n = ind(name, cls, label)
        g.add((n, BFO.sDependsOn, TC[bearer]))
        if (n, TC.value, None) not in g:  # a value edited in the Turtle file is kept
            g.add((n, TC.value, _lit(value)))
        g.add((n, TC.unit, Literal(unit)))
    for v in VARIABLES:
        n = ind(f"prop_{v}", PSO.PhysicalProperty, QUANTITIES[v][4])
        g.add((n, BFO.sDependsOn, TC.surf_ground if v in SURFACE_PROPS else atm))
    for law, a, others in PHYSICAL_RELATIONS:
        for b in others:
            g.add((TC[f"prop_{a}"], TC[REL_OF_LAW[law]], TC[f"prop_{b}"]))
    for name, (label, law, eqs) in BEHAVIOURS.items():
        n = ind(f"beh_{name}", PSO.PhysicalBehaviour, label)
        g.add((n, BFO.processProfileOf, proc))
        g.add((n, TC.followsLaw, TC[f"law_{law}"]))
    for name, (label, law) in MECHANISMS.items():
        n = ind(f"mech_{name}", TC.Mechanism, label)
        g.add((n, BFO.processProfileOf, proc))
        g.add((n, TC.followsLaw, TC[f"law_{law}"]))

    # ---- PSO-Sim
    g.add((ind("domain_atmosphere", PSO.Domain, "computational domain: the global atmosphere"), PSO.isAbout, atm))
    mesh = ind("mesh_latlon", PSO.Mesh, "latitude-longitude grid on pressure levels")
    g.add((mesh, PSO.isAbout, TC.shape_atmosphere))
    g.add((mesh, TC.nlat, Literal(nlat, datatype=XSD.integer)))
    g.add((mesh, TC.nlon, Literal(nlon, datatype=XSD.integer)))
    g.add((mesh, TC.levelsHPa, Literal(" ".join(str(p) for p in C.LEVELS_HPA))))
    ts = ind("timestep_day", PSO.TimeStep, "time step of one day")
    g.add((ts, PSO.isAbout, TC.interval_forecast))
    if (ts, TC.value, None) not in g:
        g.add((ts, TC.value, _lit(C.DAY)))
    g.add((ts, TC.unit, Literal("s")))
    g.add((ts, TC.leadDays, Literal(" ".join(str(k) for k in C.LEADS))))
    ic = ind("ic_reanalysis", PSO.InitialCondition, "state of the atmosphere at the start of the forecast")
    g.add((ic, PSO.isAbout, atm))
    g.add((ic, TC.dataItem, Literal("ERA5 daily mean of 00/06/12/18 UTC (WeatherBench2)")))
    bc = ind("bc_top", PSO.BoundaryCondition, "no vertical motion through the top of the atmosphere")
    for x in (atm, TC.surf_top, TC.prop_omega):
        g.add((bc, PSO.isAbout, x))
    g.add((bc, TC.value, _lit(0.0)))
    Q = o.quantities()
    for name, q in Q.items():
        n = TC[f"q_{name}"]
        base = q.slice_of or name
        if base not in QUANTITIES:  # a symbol of another layer (ontocore.theory) keeps its own records
            continue
        if base in VARIABLES:
            g.add((n, PSO.isAbout, TC[f"prop_{base}"]))
            if q.slice_of:
                g.add((n, PSO.isAbout, TC[f"layer_{q.level}"]))
                g.add((n, TC.implementedBy, Literal("level_slice")))
                g.add((n, TC.inputs, Literal(f"q_{q.slice_of}")))
                g.add((n, TC.derivedFrom, TC[f"q_{q.slice_of}"]))
                continue
        else:
            for x in PARAMETER_ABOUT[name]:
                g.add((n, PSO.isAbout, TC[x]))
        routine, inputs = BINDINGS[name]
        g.add((n, TC.implementedBy, Literal(routine)))
        g.add((n, TC.inputs, Literal(" ".join(inputs))))
        for i in inputs:
            if i.startswith("q_") and i != f"q_{name}":
                g.add((n, TC.derivedFrom, TC[i]))
            if i.startswith("channel:"):
                g.add((n, TC.dataItem, Literal(ERA5_NAME[i.split(":")[1]])))
    if (TC.q_nu, TC.value, None) not in g:
        g.add((TC.q_nu, TC.value, _lit(1.0e6)))
    for name, impl in OPERATOR_IMPL.items():
        g.add((TC[f"op_{name}"], TC.implementedBy, Literal(impl)))
    for name, (_, _, eqs) in BEHAVIOURS.items():
        for eq in eqs:
            g.add((TC[f"eq_{eq}"], PSO.isAbout, TC[f"beh_{name}"]))
            g.add((TC[f"eq_{eq}"], PSO.isAbout, TC[f"prop_{eq}"]))
    o._q = None
    sync(o)
    return o


def is_extended(o: Onto) -> bool:
    return (TC.proc_atmospheric_flow, RDF.type, BFO.Process) in o.g


# ------------------------------------------------------------------------------------------------ derived knowledge
MECHANISM_HOOKS = []  # f(o, eq, factors) -> name or None; rules of other layers, asked first


def mechanism_of(o: Onto, eq, factors) -> str:
    """The mechanism a term represents, from its factors (no data): the first rule that applies."""
    for hook in MECHANISM_HOOKS:
        m = hook(o, eq, factors)
        if m:
            return m
    Q = o.quantities()
    base = lambda q: Q[q].slice_of or q  # noqa: E731
    fac = [(op, base(q)) for op, q, _ in canon(factors)]
    ops = {op for op, _ in fac}
    qs = {q for _, q in fac}
    der = [(op, q) for op, q in fac if op in ("ddlam", "ddphi", "ddp")]
    wind = any(op == "id" and q in ("u", "v") for op, q in fac)
    if "dlag" in ops:
        return "memory"
    if "anom" in ops:
        return "relaxation"
    if "lap" in ops:
        return "diffusion"
    if "f" in qs:
        return "coriolis"
    if "tanphi_over_a" in qs:
        return "metric"
    if any(op == "ddp" for op, _ in der) and ("id", "omega") in fac:
        return "vertical_advection"
    if ("id", "omega") in fac and qs & {"kappa_over_p", "Rd_over_p"}:
        return "adiabatic"
    if der and wind:
        return "horizontal_advection"
    if der and der[0][1] in ("Phi", "sp", "msl") and eq in ("u", "v"):
        return "pressure_gradient"
    if der and der[0][1] == eq:
        return "propagation"
    if der:
        return "gradient_forcing"
    if "div" in qs:
        return "convergence"
    return "coupling"


def sync(o: Onto):
    """Bring the derived links up to date after the terms changed:
    every term represents its mechanism, and every pair of properties that an accepted term couples without a
    known law between them is recorded as tc:relatedByEvidence. Returns the list of learned relations."""
    g, Q = o.g, o.quantities()
    for t in o.terms(status=None):
        n = TC[t.tid]
        g.remove((n, TC.represents, None))
        g.add((n, TC.represents, TC["mech_" + mechanism_of(o, t.eq, t.factors)]))
    rels = [r for r in g.subjects(RDFS.subPropertyOf, PSO.physicallyRelatedTo) if r != TC.relatedByEvidence]
    known = set()
    for r in rels:
        for a, b in g.subject_objects(r):
            known.add(frozenset((a, b)))
    g.remove((None, TC.relatedByEvidence, None))
    learned = set()
    for t in o.terms():
        a = TC[f"prop_{t.eq}"]
        for _, q, _ in t.factors:
            b0 = Q[q].slice_of or q
            b = TC[f"prop_{b0}"]
            if b0 == t.eq or (b, RDF.type, PSO.PhysicalProperty) not in g:
                continue
            if frozenset((a, b)) not in known:
                learned.add((t.eq, b0))
    for a, b in sorted(learned):
        g.add((TC[f"prop_{a}"], TC.relatedByEvidence, TC[f"prop_{b}"]))
    return sorted(learned)


# ------------------------------------------------------------------------------------------------ implementation
def bindings(o: Onto):
    """{symbol: (routine, [inputs])} as recorded in the ontology."""
    out = {}
    for n, r in o.g.subject_objects(TC.implementedBy):
        name = o.g.value(n, TC.name)
        if name is not None and (n, TC.shape, None) in o.g:
            out[str(name)] = (str(r), str(o.g.value(n, TC.inputs) or "").split())
    return out


def values(o: Onto):
    """{entity local name: value} of every entity that carries tc:value."""
    return {str(n).split("#")[1]: float(v) for n, v in o.g.subject_objects(TC.value)}


class PsoContext(Context):
    """Context whose symbols are evaluated the way the ontology says: routine and inputs from tc:implementedBy
    and tc:inputs, numbers from the physics layer. Same interface and (tested) same numbers as compile.Context."""

    def __init__(self, o: Onto, grid, x, x_prev=None, clim=None):
        super().__init__(grid, o.quantities(), x, x_prev, clim)
        self.o, self.bind, self.val = o, bindings(o), values(o)

    def channel(self, arr, ch):
        if ch in C.UPPER:
            return arr[:, C.lev(ch)]
        return arr[:, C.IDX[ch]:C.IDX[ch] + 1]

    def grid_op(self, op, x):
        """Operators that need a constant take it from the entity the ontology names (tc:inputs)."""
        inputs = str(self.o.g.value(TC[f"op_{op}"], TC.inputs) or "").split()
        return getattr(self.g, op)(x, *[self.val[i] for i in inputs])

    def _arg(self, token):
        if token.startswith("channel:"):
            return token.split(":")[1]
        if token.startswith("q_") and token[2:] in self.Q and token not in self.val:
            return self.quantity(token[2:])
        return self.val[token]

    def quantity(self, name):
        if name in self._c:
            return self._c[name]
        routine, inputs = self.bind[name]
        if routine == "level_slice":
            q = self.Q[name]
            out = self.quantity(q.slice_of)[:, C.LEVELS_HPA.index(q.level):C.LEVELS_HPA.index(q.level) + 1]
        else:
            out = ROUTINES[routine](self, *[self._arg(i) for i in inputs])
        self._c[name] = out
        return out


def context_factory(o: Onto):
    """make_ctx for compile.tendency / learn.gram / forecast.direct: contexts that evaluate through the ontology."""
    return lambda grid, Q, x, x_prev=None, clim=None: PsoContext(o, grid, x, x_prev, clim)


def tendency(o: Onto, terms_by_eq, grid, x, x_prev=None, clim=None):
    """dx/dt from the accepted terms, every symbol evaluated through the ontology's implementation records."""
    from .compile import eq_channels
    ctx = PsoContext(o, grid, x, x_prev, clim)
    out = np.zeros_like(x)
    for eq, terms in terms_by_eq.items():
        acc = np.zeros(ctx.target_shape(eq), np.float32)
        for factors, coef in terms:
            acc += np.asarray(coef, np.float32)[None, :, None, None] * ctx.term(factors)
        out[:, eq_channels(eq)] = acc
    return out


# ------------------------------------------------------------------------------------------------ checks
def check(o: Onto, shacl=True):
    """Competency of the PSO model: problems (list, empty = pass) and notes (things that are open, not wrong)."""
    g, problems, notes = o.g, [], []

    def inst(cls):
        return set(g.subjects(RDF.type, cls))

    for cls in (PSO.PhysicalProperty, PSO.MaterialProperty, PSO.Shape, PSO.Field, PSO.Contact):
        for n in inst(cls):
            if (n, BFO.sDependsOn, None) not in g:
                problems.append(f"{n} depends on no bearer")
    for cls in (PSO.PhysicalBehaviour, TC.Mechanism):
        for n in inst(cls):
            if (n, BFO.processProfileOf, None) not in g or (n, TC.followsLaw, None) not in g:
                problems.append(f"{n} is no profile of a process or follows no law")
    for n in inst(BFO.Process):
        if (n, BFO.hasParticipant, None) not in g or (n, BFO.occupiesTemporalRegion, None) not in g:
            problems.append(f"{n} has no participant or no temporal region")
    for cls in (BFO.FiatObjectPart, PSO.FiatObjectSurface):
        for n in inst(cls):
            if (n, BFO.continuantPartOf, None) not in g:
                problems.append(f"{n} is part of nothing")
    for cls in (PSO.Domain, PSO.Mesh, PSO.TimeStep, PSO.InitialCondition, PSO.BoundaryCondition, TC.Equation):
        for n in inst(cls):
            if (n, PSO.isAbout, None) not in g:
                problems.append(f"{n} is about nothing")
    Q, bind, val = o.quantities(), bindings(o), values(o)
    for name in Q:
        n = TC[f"q_{name}"]
        if (n, PSO.isAbout, None) not in g:
            problems.append(f"symbol {name} is about nothing")
        if name not in bind:
            problems.append(f"symbol {name} has no implementation")
            continue
        routine, inputs = bind[name]
        if routine != "level_slice" and routine not in ROUTINES:
            problems.append(f"symbol {name}: unknown routine {routine}")
        for i in inputs:
            ok = i.startswith("channel:") and i.split(":")[1] in C.UPPER + C.SURFACE or \
                (i.startswith("q_") and i[2:] in Q) or i in val
            if not ok:
                problems.append(f"symbol {name}: input {i} cannot be resolved")
    for t in o.terms(status=None):
        m = list(g.objects(TC[t.tid], TC.represents))
        if len(m) != 1 or (m[0], RDF.type, TC.Mechanism) not in g:
            problems.append(f"term {t.eq} {t.sig} represents no single mechanism")
    for name in o.operators():
        if (TC[f"op_{name}"], TC.implementedBy, None) not in g:
            problems.append(f"operator {name} has no implementation")
    # every surface of the domain should carry a boundary condition (paper, section 3.1); open ones are notes
    about = set(g.objects(None, PSO.isAbout))
    for n in inst(PSO.FiatObjectSurface):
        if (n, BFO.continuantPartOf, TC.obj_atmosphere) in g and not any(
                (bc, PSO.isAbout, n) in g for bc in inst(PSO.BoundaryCondition)):
            notes.append(f"no boundary condition on {str(n).split('#')[1]}")
    used = about | {TC[i] for _, inputs in bind.values() for i in inputs if not i.startswith("channel:")}
    for n in inst(PSO.PhysicalProperty) | inst(PSO.MaterialProperty) | inst(PSO.Shape) | inst(PSO.Field):
        if n not in used:
            notes.append(f"{str(n).split('#')[1]} is used by no symbol or condition")
    if shacl and os.path.exists(SHAPES):
        import pyshacl
        ok, _, text = pyshacl.validate(g, shacl_graph=Graph().parse(SHAPES, format="turtle"), inference="none")
        if not ok:
            problems.append("shacl: " + text[:2000])
    return problems, notes


# ------------------------------------------------------------------------------------------------ tables
def mapping_table(o: Onto):
    """Rows (PSO class, instance, equation symbol, implementation) as in Tables 3-5 of the paper."""
    g, rows = o.g, []
    Q, bind, val = o.quantities(), bindings(o), values(o)

    def cls_of(n):
        c = [str(c).split("#")[1] for c in g.objects(n, RDF.type)]
        return c[0] if c else ""

    for name, q in Q.items():
        if q.slice_of:
            continue
        n = TC[f"q_{name}"]
        about = sorted(str(a).split("#")[1] for a in g.objects(n, PSO.isAbout))
        routine, inputs = bind[name]
        item = g.value(n, TC.dataItem)
        impl = f"{routine}({', '.join(inputs)})" + (f" [ERA5 {item}]" if item else "")
        for a in about:
            v = f" = {val[a]:g} {g.value(TC[a], TC.unit) or ''}".rstrip() if a in val else ""
            rows.append((cls_of(TC[a]), f"{a} ({g.value(TC[a], RDFS.label)}){v}", name, impl))
    for kind in ("domain_atmosphere", "mesh_latlon", "timestep_day", "ic_reanalysis", "bc_top"):
        n = TC[kind]
        about = ", ".join(sorted(str(a).split("#")[1] for a in g.objects(n, PSO.isAbout)))
        rows.append((cls_of(n), f"{kind} that is about ({about})", "", str(g.value(n, RDFS.label))))
    return rows


# ------------------------------------------------------------------------------------------------ text for the LLM
def _n(x):
    """Prefixed name of an IRI of the three namespaces."""
    s = str(x)
    for ns, p in ((str(TC), "tc"), (str(PSO), "pso"), (str(BFO), "bfo")):
        if s.startswith(ns):
            return f"{p}:{s[len(ns):]}"
    return {str(OWL.Class): "owl:Class", str(OWL.ObjectProperty): "owl:ObjectProperty"}.get(s, f"<{s}>")


# What another layer (ontocore.theory) adds to the text; every entry is written only if the graph holds it.
EXTRA = {"classes": [], "relations": [], "laws": {}, "props": [], "sections": []}


def _obj(x):
    return _n(x) if not isinstance(x, Literal) else '"' + str(x).replace('"', "'") + '"'


HEAD = f"""@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix bfo: <{BFO}> .
@prefix pso: <{PSO}> .
@prefix tc: <{TC}> .
"""


def llm_text(o: Onto, with_terms=True, with_physics=True):
    """The Turtle the LLM reads: PSO-Physics, then PSO-Sim, then the equations with their accepted terms.
    Everything before the terms is a subset of the stored graph (tested); terms are inlined as blank nodes."""
    g, Q = o.g, o.quantities()
    L = [HEAD]

    def lab(n):
        return f'rdfs:label "{g.value(n, RDFS.label)}"'

    def objs(n, p):
        return " , ".join(sorted(_obj(x) for x in g.objects(n, p)))

    def more(n):
        return "".join(f" ; {_n(p)} {objs(n, p)}" for p in EXTRA["props"] if (n, p, None) in g)

    laws = {**REL_OF_LAW, **{k: r for k, r in EXTRA["laws"].items() if (TC[f"law_{k}"], RDF.type, TC.PhysicalLaw) in g}}

    if with_physics:
        L.append("# PSO-Physics: classes and relations")
        sub = [(TC[c], TC.Quantity, None) for c in ("PrognosticVariable", "DiagnosticVariable", "CoordinateField",
                                                    "Constant")]
        for c, parent, _ in CLASSES + sub + [x for x in EXTRA["classes"] if (x[0], RDF.type, OWL.Class) in g]:
            L.append(f"{_n(c)} a owl:Class" + (f" ; rdfs:subClassOf {_n(parent)}" if parent is not None else "") + " .")
        for p, dom, ran, sup in RELATIONS + [x for x in EXTRA["relations"] if (x[0], RDF.type, OWL.ObjectProperty) in g]:
            L.append(f"{_n(p)} a owl:ObjectProperty" + (f" ; rdfs:subPropertyOf {_n(sup)}" if sup is not None else "")
                     + (f" ; rdfs:domain {_n(dom)}" if dom is not None else "")
                     + (f" ; rdfs:range {_n(ran)}" if ran is not None else "") + " .")
        for law in laws:
            n = TC[f"law_{law}"]
            L.append(f"{_n(n)} a tc:PhysicalLaw ; {lab(n)}{more(n)} .")
            L.append(f"tc:{laws[law]} rdfs:subPropertyOf pso:physicallyRelatedTo ; tc:underLaw {_n(n)} .")
        L.append("\n# PSO-Physics: the phenomenon")
        n = TC.proc_atmospheric_flow
        L.append(f"{_n(n)} a bfo:Process ; {lab(n)} ; bfo:occupiesTemporalRegion {objs(n, BFO.occupiesTemporalRegion)}"
                 f" ; bfo:hasParticipant {objs(n, BFO.hasParticipant)} .")
        for cls in (BFO.OneDimensionalTemporalRegion, BFO.ObjectAggregate, BFO.Object, PSO.MaterialSubstance,
                    BFO.FiatObjectPart, PSO.FiatObjectSurface, PSO.Contact, PSO.Shape, PSO.Field,
                    PSO.MaterialProperty, PSO.PhysicalProperty, PSO.PhysicalBehaviour, TC.Mechanism):
            for n in sorted(g.subjects(RDF.type, cls)):
                s = f"{_n(n)} a {_n(cls)} ; {lab(n)}"
                for p in (BFO.continuantPartOf, PSO.madeOf, BFO.sDependsOn, BFO.processProfileOf, TC.followsLaw):
                    if (n, p, None) in g:
                        s += f" ; {_n(p)} {objs(n, p)}"
                L.append(s + more(n) + " .")
        for law, r in laws.items():
            for n in sorted(set(g.subjects(TC[r], None))):
                L.append(f"{_n(n)} tc:{r} {objs(n, TC[r])} .")
    L.append("\n# PSO-Sim: information about the phenomenon that the solver uses")
    sim = ["domain_atmosphere", "mesh_latlon", "timestep_day", "ic_reanalysis", "bc_top"]
    sim += sorted(str(n).split("#")[1] for n in g.subjects(RDF.type, PSO.BoundaryCondition) if n != TC.bc_top)
    for name in sim:
        n = TC[name]
        cls = [c for c in g.objects(n, RDF.type)][0]
        L.append(f"{_n(n)} a {_n(cls)} ; {lab(n)}" + (f" ; pso:isAbout {objs(n, PSO.isAbout)}" if with_physics else "")
                 + (more(n) if with_physics else "") + " .")
    for name, q in sorted(Q.items()):
        n = TC[f"q_{name}"]
        s = f"{_n(n)} a tc:{q.cls} ; {lab(n)}"
        if with_physics:
            s += f" ; pso:isAbout {objs(n, PSO.isAbout)}"
            if (n, TC.derivedFrom, None) in g:
                s += f" ; tc:derivedFrom {objs(n, TC.derivedFrom)}"
            s += more(n)
        L.append(s + " .")
    for name in list(OPERATORS) + sorted(set(o.operators()) - set(OPERATORS)):
        n = TC[f"op_{name}"]
        L.append(f"{_n(n)} a tc:Operator ; {lab(n)}{more(n) if with_physics else ''} .")
    for section in EXTRA["sections"]:
        L += section(o) if with_physics else []
    L.append("\n# governing equations: tendency = sum of terms, a term = product of factors")
    for eq in EQUATION_VARS:
        n = TC[f"eq_{eq}"]
        L.append(f"{_n(n)} a tc:Equation ; {lab(n)} ; tc:tendencyOf tc:q_{eq}"
                 + (f" ; pso:isAbout {objs(n, PSO.isAbout)}" if with_physics else "") + " .")
    s = "\n".join(L) + "\n"
    if with_terms:
        for eq in EQUATION_VARS:
            for t in o.terms(eq):
                s += term_text(o, eq, t.factors, with_physics)
    return s


def term_text(o: Onto, eq, factors, with_physics=True):
    """One term as a Turtle fragment: the mechanism it represents, then its factors."""
    facs = " ,\n        ".join(f"[ tc:hasOperator tc:op_{op} ; tc:ofQuantity tc:q_{q}"
                               + (f" ; tc:power {p}" if p != 1 else "") + " ]" for op, q, p in canon(factors))
    mech = f" tc:represents tc:mech_{mechanism_of(o, eq, factors)} ;" if with_physics else ""
    return f"tc:eq_{eq} tc:hasTerm [ a tc:Term ;{mech}\n    tc:hasFactor {facs} ] .\n"
