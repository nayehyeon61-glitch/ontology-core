"""Dynamics layer: what changes in time by its own law, and how that change reaches the other properties.

The layers below describe the state at one time: terms are evaluated on the initial day and every lead has its own
coefficients, so nothing in the ontology says that the state of day 1 is where day 2 starts. This layer adds the two
things that were missing (asked for by the user on 2026-11-30):

    the change of an entity     tc:Transition: one physical property is moved over a short step by one law; the step
                                can be repeated (its Courant number is below the bound of the solver), and a forecast
                                for day L is that step repeated, each time from the state the step before left
    dynamical relations         tc:steers (which level's flow carries the vorticity of which level, with a learned
                                weight), a time scale and a deformation length per level, and tc:BalanceRelation:
                                relations that hold at every time and hand the change over to wind, geopotential,
                                temperature and the surface

    processes (entities)        tc:Forcing: a process that adds to the tendency of the transition (orography,
                                heating of the thickness between levels, friction, ...), each an individual with
                                learned numbers of its own. They are not written in by hand: a candidate enters
                                only if the composed forecast of the development year gets better with it
                                (ontocore.processes, scripts/grow_dynamics.py). tc:LatitudeBelt: parts of the
                                atmosphere whose return time is learned apart

The numbers are learned by scripts/train_transition.py from the error of the composed forecast and stored here, in
the ontology: core_of(o, grid) builds the model from the graph alone.

    o = dynamics.extend(theory.extend(pso.extend(Onto.v000())))
    dynamics.store(o, core.describe(), handover)        # after training
    core = dynamics.core_of(o, grid)                     # ontology -> model
"""
import json

import numpy as np
from rdflib import OWL, RDF, RDFS, XSD, Literal

from . import contract as C
from . import processes as PR
from . import pso, theory
from .onto import TC, Onto
from .pso import BFO, PSO

STABLE_BELOW = 2.8  # four-stage Runge-Kutta with centred differences: stable while Courant number < 2.83
LEVELS = C.LEVELS_HPA
BALANCE = {  # name: (label, from, to, law, source, routine)
    "rotational_wind": ("the wind that belongs to a stream function", ["psi"], ["u", "v"], "kinematic",
                        "Satoh eq. 20.2.34", "ontocore.transition.handover: (-d psi/d phi / a, d psi/d lambda / (a cos phi))"),
    "linear": ("geostrophic balance of the rotational flow and the geopotential (linear balance equation)",
               ["psi"], ["Phi"], "geostrophic", "Satoh eq. 2.2.1",
               "ontocore.transition.handover: lap(dPhi) = div(f grad(d psi))"),
    "hydrostatic": ("hydrostatic balance of geopotential and temperature", ["Phi"], ["T"], "hydrostatic",
                    "Satoh eq. 3.3.43", "ontocore.transition.handover: dT = -(p / R) d(dPhi)/dp"),
    "surface": ("the lowest level stands for the surface", ["Phi", "T"], ["msl", "sp", "t2m"], "empirical", "",
                "ontocore.transition.increments: the change at 1000 hPa"),
}
DEFAULT = {"n_sub": 12, "nu4": 2.0e16, "mu_km": 2000.0, "relax_days": 30.0}


def is_dynamic(o: Onto) -> bool:
    return (TC.trans_vorticity, RDF.type, TC.Transition) in o.g


def _lev(p):
    return TC[f"prop_psi_{p}"]


def _dec(x):
    """A number as an xsd:decimal with five significant digits (the form the text for the model is written in)."""
    from decimal import Decimal
    s = format(Decimal(repr(float(f"{float(x):.5g}"))), "f")
    return Literal(s if "." in s else s + ".0", datatype=XSD.decimal)


# how a forecast is composed: from the daily mean, or from 18 UTC of the initial day with the mean of the four times
START_18 = ("a forecast for day L is the substep repeated L days long, each substep from the state the one before "
            "left; nothing is fitted per lead",
            "a forecast for day L starts from the state at 18 UTC of the initial day and is the mean of the states "
            "at 00, 06, 12 and 18 UTC of day L, each substep from the state the one before left; nothing is fitted "
            "per lead")


def extend(o: Onto, n_sub=DEFAULT["n_sub"], nu4=DEFAULT["nu4"]) -> Onto:
    """Add the dynamics layer to an ontology with the theory layer (idempotent; learned numbers are kept)."""
    if not theory.is_theory(o):
        theory.extend(o)
    g = o.g
    g.add((TC.Transition, RDF.type, OWL.Class))
    g.add((TC.Transition, RDFS.subClassOf, PSO.PhysicalBehaviour))
    g.add((TC.BalanceRelation, RDF.type, OWL.Class))
    g.add((TC.BalanceRelation, RDFS.subClassOf, PSO.InformationContentEntity))
    g.add((TC.Forcing, RDF.type, OWL.Class))
    g.add((TC.Forcing, RDFS.subClassOf, PSO.PhysicalBehaviour))
    g.add((TC.LatitudeBelt, RDF.type, OWL.Class))
    g.add((TC.LatitudeBelt, RDFS.subClassOf, BFO.FiatObjectPart))
    for p, dom, ran, sup in RELATIONS:
        g.add((p, RDF.type, OWL.ObjectProperty))
        g.add((p, RDFS.domain, dom))
        g.add((p, RDFS.range, ran))
        if sup is not None:
            g.add((p, RDFS.subPropertyOf, sup))
    # the property that is moved, as a whole and level by level
    psi = TC.prop_psi
    g.add((psi, RDF.type, PSO.PhysicalProperty))
    g.add((psi, RDFS.label, Literal("stream function of the rotational flow")))
    g.add((psi, BFO.sDependsOn, TC.obj_atmosphere))
    g.add((psi, TC.relatedByKinematics, TC.prop_vort))
    g.add((psi, TC.statedIn, Literal("Satoh eq. 20.2.34")))
    for p in LEVELS:
        n = _lev(p)
        g.add((n, RDF.type, PSO.PhysicalProperty))
        g.add((n, RDFS.label, Literal(f"stream function at {p} hPa")))
        g.add((n, BFO.sDependsOn, TC.obj_atmosphere))
        g.add((n, TC.levelOf, psi))
        g.add((n, TC.level, Literal(p, datatype=XSD.integer)))
    # the transition
    t = TC.trans_vorticity
    g.add((t, RDF.type, TC.Transition))
    g.add((t, RDFS.label, Literal("the stream function is moved by the transport of absolute vorticity with the "
                                  "rotational flow")))
    g.add((t, BFO.processProfileOf, TC.proc_atmospheric_flow))
    g.add((t, TC.followsLaw, TC.law_momentum))
    g.add((t, TC.moves, psi))
    g.add((t, TC.pdeType, TC.pde_transport))
    g.add((t, TC.statedIn, Literal("Satoh eq. 20.2.41")))
    g.add((t, TC.implementedBy, Literal("ontocore.transition_learn.Core")))
    dx = C.A_EARTH * np.cos(np.deg2rad(60.0)) * 2 * np.pi / int(g.value(TC.mesh_latlon, TC.nlon))
    g.set((t, TC.substepSeconds, _dec(C.DAY / n_sub)))
    g.set((t, TC.courantNumber, Literal(f"{theory.REFERENCE_SPEED * C.DAY / n_sub / dx:.2f}")))
    g.set((t, TC.stableBelow, Literal(f"{STABLE_BELOW:.1f}")))
    g.set((t, TC.hyperdiffusion, _double(nu4)))
    g.set((t, TC.composition, Literal(START_18[0])))
    # what ties the levels: potential vorticity with the stretching term, weighted by the static stability
    law = TC.law_potential_vorticity
    g.add((law, RDF.type, TC.PhysicalLaw))
    g.add((law, RDFS.label, Literal(PV_LAW[0])))
    g.add((law, TC.statedIn, Literal(PV_LAW[1])))
    g.add((TC.coupledByStretching, TC.underLaw, law))
    st = TC.prop_static_stability
    g.add((st, RDF.type, PSO.PhysicalProperty))
    g.add((st, RDFS.label, Literal(STABILITY[0])))
    g.add((st, BFO.sDependsOn, TC.obj_atmosphere))
    g.add((st, TC.relatedByHydrostatics, TC.prop_T))
    g.add((st, TC.statedIn, Literal(STABILITY[1])))
    # relations that hold at every time and hand the change over
    for name, (label, src, dst, law, source, routine) in BALANCE.items():
        n = TC[f"bal_{name}"]
        g.add((n, RDF.type, TC.BalanceRelation))
        g.add((n, RDFS.label, Literal(label)))
        g.add((n, TC.underLaw, TC[f"law_{law}"]))
        g.add((n, TC.implementedBy, Literal(routine)))
        if source:
            g.add((n, TC.statedIn, Literal(source)))
        for a in src:
            g.add((n, TC.fromProperty, TC[f"prop_{a}"]))
            g.add((n, PSO.isAbout, TC[f"prop_{a}"]))
        for b in dst:
            g.add((n, TC.toProperty, TC[f"prop_{b}"]))
            g.add((n, PSO.isAbout, TC[f"prop_{b}"]))
    if (t, TC.steering, None) not in g:  # before learning: every level is carried by its own flow
        store(o, {"levels_hPa": LEVELS, "deformation_length_km": [DEFAULT["mu_km"]] * len(LEVELS),
                  "relaxation_time_days": [DEFAULT["relax_days"]] * len(LEVELS),
                  "steering": np.eye(len(LEVELS)).tolist()}, learned=False)
    return o


RELATIONS = [  # (property, domain, range, super-property)
    (TC.moves, TC.Transition, PSO.PhysicalProperty, None),
    (TC.levelOf, PSO.PhysicalProperty, PSO.PhysicalProperty, None),
    (TC.steers, PSO.PhysicalProperty, PSO.PhysicalProperty, PSO.physicallyRelatedTo),
    (TC.fromProperty, TC.BalanceRelation, PSO.PhysicalProperty, None),
    (TC.toProperty, TC.BalanceRelation, PSO.PhysicalProperty, None),
    (TC.coupledByStretching, PSO.PhysicalProperty, PSO.PhysicalProperty, PSO.physicallyRelatedTo),
    (TC.addsTo, TC.Forcing, TC.Transition, None),
    (TC.actsOn, TC.Forcing, PSO.PhysicalProperty, None),
    (TC.forcedBy, TC.Forcing, BFO.SpecificallyDependentContinuant, None),
    (TC.distinguishes, TC.Forcing, TC.LatitudeBelt, None),
    (TC.correctsStartOf, TC.Forcing, TC.Transition, None),
]
PV_LAW = ("conservation of quasi-geostrophic potential vorticity", "Satoh eq. 3.2.32, 5.5.100")
STABILITY = ("static stability between two pressure levels, -(R T / (p theta)) d(theta)/dp", "Satoh eq. 5.5.100")


def store(o: Onto, numbers, handover=None, learned=True, threshold=0.1, coupled_from=0.05):
    """Write the numbers of the transition into the graph. numbers: Core.describe(). handover: {variable: {lead:
    [weight per level]}} of the balance relations (the weights of scripts/transition_test.py), optional.
    A level steers another one (tc:steers) if the weight is at least `threshold` of the largest in its row.
    Two neighbouring levels are tc:coupledByStretching if the learned factor on their physical coupling
    (f0^2 / static stability) is at least `coupled_from`."""
    g, t = o.g, TC.trans_vorticity
    S = np.asarray(numbers["steering"], float)
    g.set((t, TC.steering, Literal(json.dumps([[float(f"{x:.4g}") for x in row] for row in S]))))
    g.set((t, TC.numbers, Literal("learned from the error of the composed forecast" if learned else "initial")))
    g.remove((None, TC.steers, None))
    for i, p in enumerate(LEVELS):
        n = _lev(p)
        g.set((n, TC.deformationLengthKm, _dec(numbers["deformation_length_km"][i])))
        g.set((n, TC.relaxationTimeDays, _dec(numbers["relaxation_time_days"][i])))
        top = np.abs(S[i]).max()
        for j, q in enumerate(LEVELS):
            if top > 0 and abs(S[i, j]) >= threshold * top:
                g.add((_lev(q), TC.steers, n))  # the flow of level q carries the vorticity of level p
    g.remove((None, TC.coupledByStretching, None))
    g.remove((t, TC.stretchingFactor, None))
    g.remove((t, TC.staticStability, None))
    if numbers.get("stretching_factor"):
        fac = [float(f"{x:.4g}") for x in numbers["stretching_factor"]]
        g.set((t, TC.stretchingFactor, Literal(json.dumps(fac))))
        g.set((t, TC.staticStability, Literal(json.dumps([float(f"{x:.4g}") for x in numbers["static_stability"]]))))
        g.set((t, TC.followsLaw, TC.law_potential_vorticity))  # one law: it holds the vorticity equation
        for i, x in enumerate(fac):  # neighbouring levels whose thickness the flow carries
            if x >= coupled_from:
                g.add((_lev(LEVELS[i]), TC.coupledByStretching, _lev(LEVELS[i + 1])))
    else:
        g.set((t, TC.followsLaw, TC.law_momentum))
    if handover is not None:
        g.set((t, TC.handoverWeights, Literal(json.dumps(handover))))
    g.remove((t, TC.startsAtHourUTC, None))
    g.remove((t, TC.forecastsMeanOfHoursUTC, None))
    if numbers.get("start_hour_utc"):  # the start and the output of the transition within a day
        g.set((t, TC.startsAtHourUTC, Literal(int(numbers["start_hour_utc"]), datatype=XSD.integer)))
        g.set((t, TC.forecastsMeanOfHoursUTC, Literal(json.dumps([0, 6, 12, 18]))))
        g.set((t, TC.composition, Literal(START_18[1])))
    else:
        g.set((t, TC.composition, Literal(START_18[0])))
    store_processes(o, numbers.get("processes") or {})
    store_layer_classes(o, numbers.get("layer_classes"))
    return o


def _layer(k):
    return TC[f"LayerClass_{k + 1}"]


def store_layer_classes(o: Onto, lc):
    """Classes of layers: levels that share their deformation length and return time. A class is a subclass of
    pso:PhysicalProperty whose members are the stream functions of its levels; the pressures where a class ends
    were learned. lc: Core.describe()["layer_classes"], or None to take the classes back."""
    g = o.g
    for c in list(g.subjects(RDFS.subClassOf, TC.LayerClass)):
        g.remove((None, RDF.type, c))
        g.remove((c, None, None))
    g.remove((TC.LayerClass, None, None))
    if not lc:
        return o
    g.add((TC.LayerClass, RDF.type, OWL.Class))
    g.add((TC.LayerClass, RDFS.subClassOf, PSO.PhysicalProperty))
    g.add((TC.LayerClass, RDFS.label, Literal("the stream function of a layer whose levels share their numbers")))
    edge = [0.0] + [float(x) for x in lc["edges_hPa"]] + [1100.0]
    for k, members in enumerate(lc["members"]):
        c = _layer(k)
        g.add((c, RDF.type, OWL.Class))
        g.add((c, RDFS.subClassOf, TC.LayerClass))
        g.add((c, RDFS.label, Literal(f"stream function of the levels between {edge[k]:.0f} and {edge[k + 1]:.0f} hPa")))
        g.add((c, TC.pressureFrom, _dec(edge[k])))
        g.add((c, TC.pressureTo, _dec(edge[k + 1])))
        g.add((c, TC.deformationLengthKm, _dec(lc["deformation_length_km"][k])))
        g.add((c, TC.relaxationTimeDays, _dec(lc["relaxation_time_days"][k])))
        for p in members:
            g.add((_lev(p), RDF.type, c))
    return o


def layer_classes(o: Onto):
    """The classes of layers in the graph: [(class, [levels], deformation length km, return time days)]."""
    g, out = o.g, []
    for c in sorted(g.subjects(RDFS.subClassOf, TC.LayerClass), key=str):
        out.append((str(c).split("#")[1], sorted(int(g.value(n, TC.level)) for n in g.subjects(RDF.type, c)),
                    float(g.value(c, TC.deformationLengthKm)), float(g.value(c, TC.relaxationTimeDays))))
    return out


def _belt(name):
    return TC[f"belt_{name}"]


def _json(xs):
    def r(x):  # four significant digits; a list of lists keeps its shape
        return [r(y) for y in x] if isinstance(x, (list, tuple, np.ndarray)) else float(f"{float(x):.4g}")
    return Literal(json.dumps(r(xs)))


def store_processes(o: Onto, procs):
    """The processes that add to the transition, as individuals with their learned numbers (the format of
    Core.describe_processes). What was there before is taken back: the graph holds exactly `procs`."""
    g, t = o.g, TC.trans_vorticity
    for cls in (TC.Forcing, TC.LatitudeBelt):
        for n in list(g.subjects(RDF.type, cls)):
            g.remove((n, None, None))
            g.remove((None, None, n))
    g.remove((TC.shape_orography, None, None))
    for c in PR.CLASSES:  # a class of processes is there only while it has a member
        g.remove((TC[c], None, None))
    for name, n in procs.items():
        label, law, source, uses = PR.CATALOG[name]
        f, c = TC[f"forc_{name}"], TC[PR.CLASS_OF[name]]
        g.add((c, RDF.type, OWL.Class))
        g.add((c, RDFS.subClassOf, TC.Forcing))
        g.add((c, RDFS.label, Literal(PR.CLASSES[PR.CLASS_OF[name]])))
        g.add((f, RDF.type, c))
        g.add((f, RDF.type, TC.Forcing))
        g.add((f, RDFS.label, Literal(label)))
        g.add((f, BFO.processProfileOf, TC.proc_atmospheric_flow))
        g.add((f, TC.followsLaw, TC[f"law_{law}"]))
        g.add((f, TC.addsTo, t))
        if source:
            g.add((f, TC.statedIn, Literal(source)))
        for p in PR.levels_of(name):
            g.add((f, TC.actsOn, _lev(p)))
        if uses == "shape_orography":
            g.add((TC.shape_orography, RDF.type, PSO.Shape))
            g.add((TC.shape_orography, RDFS.label, Literal("height of the surface of the Earth above the sphere")))
            g.add((TC.shape_orography, BFO.sDependsOn, TC.obj_earth))
        if uses:
            g.add((f, TC.forcedBy, TC[uses]))
        if name in PR.CORRECTS:  # it reads the error of this transition over the day before the forecast starts
            g.add((f, TC.correctsStartOf, TC[PR.CORRECTS[name]]))
        if name == "orography":
            g.add((f, TC.strength, _json(n["strength"])))
            g.add((f, TC.depthM, _dec(n["depth_m"])))
        elif name in ("thermal", "friction"):
            g.add((f, TC.ratePerDay, _json(n["rate_per_day"])))
        elif name in ("diffusion", "cooling"):
            g.add((f, TC.factor, _json(n["factor"])))
        elif name == "waves":  # one speed per level and band of zonal wavenumbers (first and last wavenumber)
            g.add((f, TC.zonalWavenumbers, _json(n["bands"])))
            g.add((f, TC.speedDegPerDay, _json(n["speed_deg_per_day"])))
        elif name == "regions":
            fac = np.asarray(n["factor"], float)  # (levels, belts)
            edge = [-90.0] + [float(x) for x in n["edges"]] + [90.0]  # where a belt ends is learned
            for k, (belt, _, _) in enumerate(PR.REGIONS):
                b, lo, hi = _belt(belt), edge[k], edge[k + 1]
                g.add((b, RDF.type, TC.LatitudeBelt))
                g.add((b, RDFS.label, Literal(f"the atmosphere of the latitude belt {belt.replace('_', ' ')}")))
                g.add((b, BFO.continuantPartOf, TC.obj_atmosphere))
                g.add((b, TC.latitudeFrom, _dec(lo)))
                g.add((b, TC.latitudeTo, _dec(hi)))
                g.add((b, TC.relaxationFactor, _json(fac[:, k])))
                g.add((f, TC.distinguishes, b))
        else:
            g.add((f, TC.strength, _json(n["strength"])))
            g.add((f, TC.fadingDays, _dec(n["fading_days"])))
    return o


def candidate_text(name):
    """Turtle of a candidate process as it would be written into the ontology, before it has numbers: what a
    proposer reads (and what the LLM is asked to find likely or not after the ontology)."""
    label, law, source, uses = PR.CATALOG[name]
    c = PR.CLASS_OF[name]
    acts = " , ".join(pso._n(_lev(p)) for p in PR.levels_of(name))
    return (f'tc:{c} a owl:Class ; rdfs:subClassOf tc:Forcing ; rdfs:label "{PR.CLASSES[c]}" .\n'
            f'tc:forc_{name} a tc:Forcing , tc:{c} ; rdfs:label "{label}" ; bfo:processProfileOf '
            f'tc:proc_atmospheric_flow ; tc:followsLaw tc:law_{law} ; tc:addsTo tc:trans_vorticity ; tc:actsOn {acts}'
            + (f' ; tc:forcedBy tc:{uses}' if uses else "")
            + (f' ; tc:correctsStartOf tc:{PR.CORRECTS[name]}' if name in PR.CORRECTS else "")
            + (f' ; tc:statedIn "{source}"' if source else "") + " .")


def processes(o: Onto):
    """The processes stored in the graph, in the format of Core.describe_processes."""
    g, out = o.g, {}
    for name in PR.PROCESSES:
        f = TC[f"forc_{name}"]
        if (f, RDF.type, TC.Forcing) not in g:
            continue
        J = lambda p, n=f: json.loads(str(g.value(n, p)))  # noqa: E731
        if name == "orography":
            out[name] = {"levels_hPa": PR.levels_of(name), "strength": J(TC.strength), "depth_m": float(g.value(f, TC.depthM))}
        elif name == "thermal":
            out[name] = {"rate_per_day": J(TC.ratePerDay)}
        elif name == "friction":
            out[name] = {"levels_hPa": PR.levels_of(name), "rate_per_day": J(TC.ratePerDay)}
        elif name in ("diffusion", "cooling"):
            out[name] = {"factor": J(TC.factor)}
        elif name == "waves":
            out[name] = {"bands": J(TC.zonalWavenumbers), "speed_deg_per_day": J(TC.speedDegPerDay)}
        elif name == "regions":
            cols = [J(TC.relaxationFactor, _belt(belt)) for belt, _, _ in PR.REGIONS]
            out[name] = {"names": [r[0] for r in PR.REGIONS], "factor": np.asarray(cols).T.tolist(),
                         "edges": [float(g.value(_belt(belt), TC.latitudeTo)) for belt, _, _ in PR.REGIONS[:-1]]}
        else:
            out[name] = {"source": PR.SOURCES.get(name, "day_before"), "strength": J(TC.strength),
                         "fading_days": float(g.value(f, TC.fadingDays))}
    return out


def numbers(o: Onto):
    """The numbers of the transition as stored in the graph (the format of Core.describe())."""
    g, t = o.g, TC.trans_vorticity
    return {"levels_hPa": LEVELS,
            "deformation_length_km": [float(g.value(_lev(p), TC.deformationLengthKm)) for p in LEVELS],
            "relaxation_time_days": [float(g.value(_lev(p), TC.relaxationTimeDays)) for p in LEVELS],
            "steering": json.loads(str(g.value(t, TC.steering))),
            "n_sub": int(round(C.DAY / float(g.value(t, TC.substepSeconds)))),
            "nu4": float(g.value(t, TC.hyperdiffusion)),
            **({"stretching_factor": json.loads(str(g.value(t, TC.stretchingFactor))),
                "static_stability": json.loads(str(g.value(t, TC.staticStability)))}
               if (t, TC.stretchingFactor, None) in g else {}),
            **({"processes": processes(o)} if (None, RDF.type, TC.Forcing) in g else {}),
            **({"start_hour_utc": int(g.value(t, TC.startsAtHourUTC))} if (t, TC.startsAtHourUTC, None) in g else {})}


def stamp(o: Onto, version, record) -> Onto:
    """Mark the ontology as a version of the forecast model: tc:modelVersion on the ontology, and what it was
    trained and scored on (record: {"grid_deg", "train_years", "dev_year", "test_year", "parent"}) as literals."""
    g, node = o.g, TC[""]
    g.set((node, TC.modelVersion, Literal(str(version))))
    for key, prop in (("grid_deg", TC.gridSpacingDeg), ("train_years", TC.trainingYears), ("dev_year", TC.devYear),
                      ("test_year", TC.testYear), ("parent", TC.parentVersion)):
        if record.get(key) is not None:
            v = record[key]
            g.set((node, prop, Literal(" ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v))))
    return o


def _double(x):
    """A double with six significant digits: rdflib writes seven in Turtle, so the number reads back the same."""
    return Literal(float(f"{float(x):.6g}"), datatype=XSD.double)


def on_grid(n_sub, nu4, nlon_from, nlon_to):
    """(n_sub, nu4) of a transition moved from a grid of nlon_from longitudes to one of nlon_to: the substep shrinks
    with the grid spacing (the same Courant number; a multiple of 4 for the four times of a day) and the
    hyperdiffusion with its fourth power (the same damping time at the shortest wave the grid holds)."""
    if nlon_from == nlon_to:
        return int(n_sub), float(nu4)
    r = nlon_to / nlon_from
    # six significant digits: what the Turtle of rdflib writes of a double, so the stored number reads back the same
    return int(4 * np.ceil(n_sub * r / 4 - 1e-9)), float(f"{float(nu4) / r ** 4:.6g}")


def regrid(o: Onto, nlat, nlon) -> dict:
    """Move the ontology to another grid: the mesh, and the substep, its Courant number and the hyperdiffusion of
    the transition (on_grid). The learned numbers are physical (km, days, steering, degrees per day) and stay.
    Returns {"n_sub": (before, after), "nu4": (before, after)}, empty if the grid is the same."""
    old = pso.mesh(o)
    if old == (int(nlat), int(nlon)):
        return {}
    g, t = o.g, TC.trans_vorticity
    pso.set_mesh(o, nlat, nlon)
    g.set((TC.timestep_day, TC.courantNumber, Literal(f"{theory.courant(o):.1f}")))
    if (t, TC.substepSeconds, None) not in g:
        return {"mesh": (old, (int(nlat), int(nlon)))}
    n0, nu0 = int(round(C.DAY / float(g.value(t, TC.substepSeconds)))), float(g.value(t, TC.hyperdiffusion))
    n1, nu1 = on_grid(n0, nu0, old[1], int(nlon))
    dx = C.A_EARTH * np.cos(np.deg2rad(60.0)) * 2 * np.pi / int(nlon)
    g.set((t, TC.substepSeconds, _dec(C.DAY / n1)))
    g.set((t, TC.courantNumber, Literal(f"{theory.REFERENCE_SPEED * C.DAY / n1 / dx:.2f}")))
    g.set((t, TC.hyperdiffusion, _double(nu1)))
    return {"mesh": (old, (int(nlat), int(nlon))), "n_sub": (n0, n1), "nu4": (nu0, nu1)}


def core_of(o: Onto, grid, orog=None, n_sub=None, nu4=None):
    """The model compiled from the ontology: a Core whose numbers are those of the graph.
    orog: (H, W) height of the surface in m, needed if the graph holds the process orography (a field of the data).
    On a grid other than the ontology's mesh the substep and the hyperdiffusion follow the grid (on_grid); n_sub and
    nu4 set them by hand."""
    import torch

    from . import transition_learn as TL
    n = numbers(o)
    m = pso.mesh(o)
    ns, nu = on_grid(n["n_sub"], n["nu4"], m[1] if m else grid.W, grid.W)
    fac, procs = n.get("stretching_factor"), n.get("processes", {})
    core = TL.Core(grid, n_sub=n_sub or ns, nu4=nu4 or nu, processes=list(procs), orog=orog,
                   start_hour=n.get("start_hour_utc", 0),
                   **({"couple": 1.0, "stab": n["static_stability"]} if fac else {}))
    core.set_processes(procs)
    with torch.no_grad():
        if fac:
            core.raw_k.copy_(torch.as_tensor(np.log(np.expm1(np.maximum(np.array(fac), 1e-6))), dtype=torch.float32))
        core.S.copy_(torch.as_tensor(np.asarray(n["steering"], np.float32)))
        mu2 = np.array([1.0 / (x * 1e3) ** 2 / core.lam_scale for x in n["deformation_length_km"]])
        r = np.array([1.0 / x for x in n["relaxation_time_days"]])
        core.raw_mu2.copy_(torch.as_tensor(np.log(np.expm1(mu2)), dtype=torch.float32))
        core.raw_r.copy_(torch.as_tensor(np.log(np.expm1(r)), dtype=torch.float32))
    return core.eval()


def check(o: Onto):
    """(problems, notes) of the layer."""
    g, problems, notes = o.g, [], []
    t = TC.trans_vorticity
    for p in (TC.moves, TC.followsLaw, TC.substepSeconds, TC.courantNumber, TC.stableBelow, TC.composition, TC.steering):
        if (t, p, None) not in g:
            problems.append(f"the transition states no {str(p).split('#')[1]}")
    if not problems and float(g.value(t, TC.courantNumber)) >= float(g.value(t, TC.stableBelow)):
        problems.append("the substep of the transition is too long to be repeated (Courant number above the bound)")
    reached = {str(x).split("#prop_")[1] for x in g.objects(None, TC.toProperty)}
    for v in ("u", "v", "Phi", "T"):
        if v not in reached:
            problems.append(f"no balance relation hands the change over to {v}")
    for p in LEVELS:
        for q in (TC.deformationLengthKm, TC.relaxationTimeDays):
            v = g.value(_lev(p), q)
            if v is None or not float(v) > 0:
                problems.append(f"level {p}: {str(q).split('#')[1]} is missing or not positive")
        if (None, TC.steers, _lev(p)) not in g:
            problems.append(f"level {p}: no level carries its vorticity")
    for name, members, km, days in layer_classes(o):
        if not members:
            problems.append(f"{name}: a class of layers without a level")
        for p in members:
            if abs(float(g.value(_lev(p), TC.deformationLengthKm)) / km - 1) > 1e-3 or \
                    abs(float(g.value(_lev(p), TC.relaxationTimeDays)) / days - 1) > 1e-3:
                problems.append(f"{name}: level {p} does not carry the numbers of its class")
    in_class = [p for _, members, _, _ in layer_classes(o) for p in members]
    if in_class and sorted(in_class) != sorted(LEVELS):
        problems.append("the classes of layers do not hold every level exactly once")
    procs = processes(o)
    for name in procs:
        f = TC[f"forc_{name}"]
        if (f, TC.addsTo, t) not in g or (f, TC.actsOn, None) not in g:
            problems.append(f"process {name}: it does not say which transition it adds to, or on which levels")
        if PR.CATALOG[name][3] and (f, TC.forcedBy, None) not in g:
            problems.append(f"process {name}: it does not say what forces it")
        if name in PR.CORRECTS and (f, TC.correctsStartOf, None) not in g:
            problems.append(f"process {name}: it does not say the start of which transition it corrects")
    if procs and not problems:
        problems += PR.signs(procs, [1.0 / float(g.value(_lev(p), TC.relaxationTimeDays)) for p in LEVELS])
    notes.append("the transition moves the rotational flow only; q, tcwv are not reached" if procs else
                 "each level is moved on its own law: no divergence, no heating; q, tcwv are not reached")
    if procs:
        notes.append("processes added to the transition: " + ", ".join(procs))
    if str(g.value(t, TC.numbers)) == "initial":
        notes.append("the numbers of the transition are the initial ones (not learned yet)")
    return problems, notes


def _section(o: Onto):
    if not is_dynamic(o):
        return []
    g, n_ = o.g, pso._n

    def objs(n, p):
        return " , ".join(sorted(pso._obj(x) for x in g.objects(n, p)))
    L = ["\n# dynamics: what is moved in time by its own law, and how the change reaches the other properties"]
    t = TC.trans_vorticity
    L.append(f'{n_(t)} a tc:Transition ; rdfs:label "{g.value(t, RDFS.label)}" ; bfo:processProfileOf '
             f'{objs(t, BFO.processProfileOf)} ; tc:followsLaw {objs(t, TC.followsLaw)} ; tc:moves {objs(t, TC.moves)} ; '
             f'tc:pdeType {objs(t, TC.pdeType)} ; tc:statedIn {objs(t, TC.statedIn)} ; tc:substepSeconds '
             f'{g.value(t, TC.substepSeconds)} ; tc:courantNumber {objs(t, TC.courantNumber)} ; '
             f'tc:stableBelow {objs(t, TC.stableBelow)} ; tc:composition {objs(t, TC.composition)} ; '
             f'tc:numbers {objs(t, TC.numbers)}'
             + (f' ; tc:startsAtHourUTC {g.value(t, TC.startsAtHourUTC)} ; tc:forecastsMeanOfHoursUTC '
                f'"{g.value(t, TC.forecastsMeanOfHoursUTC)}"' if (t, TC.startsAtHourUTC, None) in g else "") + " .")
    L.append(f'{n_(TC.prop_psi)} tc:relatedByKinematics {objs(TC.prop_psi, TC.relatedByKinematics)} .')
    for p in LEVELS:
        n = _lev(p)
        L.append(f'{n_(n)} tc:levelOf tc:prop_psi ; tc:level {p} ; tc:deformationLengthKm '
                 f'{g.value(n, TC.deformationLengthKm)} ; tc:relaxationTimeDays '
                 f'{g.value(n, TC.relaxationTimeDays)}'
                 + (f' ; tc:steers {objs(n, TC.steers)}' if (n, TC.steers, None) in g else "") + " .")
    if (t, TC.stretchingFactor, None) in g:
        L.append(f'tc:law_potential_vorticity a tc:PhysicalLaw ; rdfs:label "{PV_LAW[0]}" ; tc:statedIn "{PV_LAW[1]}" .')
        L.append(f'tc:prop_static_stability a pso:PhysicalProperty ; rdfs:label "{STABILITY[0]}" ; '
                 f'tc:relatedByHydrostatics tc:prop_T .')
        L.append(f'{n_(t)} tc:stretchingFactor {objs(t, TC.stretchingFactor)} ; '
                 f'tc:staticStability {objs(t, TC.staticStability)} .')
        for p in LEVELS:
            if (_lev(p), TC.coupledByStretching, None) in g:
                L.append(f'{n_(_lev(p))} tc:coupledByStretching {objs(_lev(p), TC.coupledByStretching)} .')
    if (TC.LayerClass, RDF.type, OWL.Class) in g:
        L.append(f'tc:LayerClass a owl:Class ; rdfs:subClassOf pso:PhysicalProperty ; rdfs:label '
                 f'"{g.value(TC.LayerClass, RDFS.label)}" .')
        for c in sorted(g.subjects(RDFS.subClassOf, TC.LayerClass), key=str):
            L.append(f'{n_(c)} a owl:Class ; rdfs:subClassOf tc:LayerClass ; rdfs:label "{g.value(c, RDFS.label)}" ; '
                     f'tc:pressureFrom {g.value(c, TC.pressureFrom)} ; tc:pressureTo {g.value(c, TC.pressureTo)} ; '
                     f'tc:deformationLengthKm {g.value(c, TC.deformationLengthKm)} ; tc:relaxationTimeDays '
                     f'{g.value(c, TC.relaxationTimeDays)} .')
            L.append(" ".join(f"{n_(x)} a {n_(c)} ." for x in sorted(g.subjects(RDF.type, c), key=str)))
    for c in PR.CLASSES:
        if (TC[c], RDF.type, OWL.Class) in g:
            L.append(f'tc:{c} a owl:Class ; rdfs:subClassOf tc:Forcing ; rdfs:label "{PR.CLASSES[c]}" .')
    for name in processes(o):
        f = TC[f"forc_{name}"]
        if name == "orography":
            L.append(f'tc:shape_orography a pso:Shape ; rdfs:label "{g.value(TC.shape_orography, RDFS.label)}" ; '
                     f'bfo:sDependsOn tc:obj_earth .')
        num = " ; ".join(f"tc:{k} {objs(f, TC[k]) if k not in ('depthM', 'fadingDays') else g.value(f, TC[k])}"
                         for k in ("strength", "ratePerDay", "factor", "zonalWavenumbers", "speedDegPerDay", "depthM", "fadingDays")
                         if (f, TC[k], None) in g)
        L.append(f'{n_(f)} a tc:Forcing , tc:{PR.CLASS_OF[name]} ; rdfs:label "{g.value(f, RDFS.label)}" ; bfo:processProfileOf '
                 f'{objs(f, BFO.processProfileOf)} ; tc:followsLaw {objs(f, TC.followsLaw)} ; tc:addsTo '
                 f'{objs(f, TC.addsTo)} ; tc:actsOn {objs(f, TC.actsOn)}'
                 + (f' ; tc:forcedBy {objs(f, TC.forcedBy)}' if (f, TC.forcedBy, None) in g else "")
                 + (f' ; tc:correctsStartOf {objs(f, TC.correctsStartOf)}' if (f, TC.correctsStartOf, None) in g else "")
                 + (f' ; tc:statedIn {objs(f, TC.statedIn)}' if (f, TC.statedIn, None) in g else "")
                 + (f' ; tc:distinguishes {objs(f, TC.distinguishes)}' if (f, TC.distinguishes, None) in g else "")
                 + (f' ; {num}' if num else "") + " .")
        for belt, _, _ in (PR.REGIONS if name == "regions" else ()):
            b = _belt(belt)
            L.append(f'{n_(b)} a tc:LatitudeBelt ; rdfs:label "{g.value(b, RDFS.label)}" ; bfo:continuantPartOf '
                     f'tc:obj_atmosphere ; tc:latitudeFrom {g.value(b, TC.latitudeFrom)} ; tc:latitudeTo '
                     f'{g.value(b, TC.latitudeTo)} ; tc:relaxationFactor {objs(b, TC.relaxationFactor)} .')
    for name in BALANCE:
        n = TC[f"bal_{name}"]
        L.append(f'{n_(n)} a tc:BalanceRelation ; rdfs:label "{g.value(n, RDFS.label)}" ; tc:underLaw '
                 f'{objs(n, TC.underLaw)} ; tc:fromProperty {objs(n, TC.fromProperty)} ; tc:toProperty '
                 f'{objs(n, TC.toProperty)}'
                 + (f' ; tc:statedIn {objs(n, TC.statedIn)}' if (n, TC.statedIn, None) in g else "") + " .")
    return L


pso.EXTRA["classes"] += [(TC.Transition, PSO.PhysicalBehaviour, None),
                         (TC.BalanceRelation, PSO.InformationContentEntity, None),
                         (TC.Forcing, PSO.PhysicalBehaviour, None), (TC.LatitudeBelt, BFO.FiatObjectPart, None)]
pso.EXTRA["relations"] += RELATIONS
pso.EXTRA["sections"].append(_section)


# ---- the second transition: the primitive equations of v000 with a learned factor per term and level
PRIMITIVE_LAW = ("the primitive equations on pressure levels: momentum, thermodynamic energy and moisture moved in "
                 "time, continuity and hydrostatic balance holding at every time", "Satoh eqs. 3.2.13-3.2.16")
PRIMITIVE_TEXT = ("u, v, T, q of the twelve levels and the geopotential of the lowest level are moved by the terms "
                  "of the primitive equations of v000, each with a learned factor per level; omega from continuity "
                  "(zero at the top and, after O'Brien, at the ground), the geopotential of the levels from the "
                  "hydrostatic thickness, the lowest one from the mass convergence of the column")
PRIMITIVE_SOURCE = "tendency-core ontology v000; Satoh eqs. 3.2.13-3.2.16; O'Brien (1970) for omega"
# the schema of the transition's relations: how a change of one property becomes a change of another within a
# substep. name: (label, changed properties (cause), properties they change (effect), law, schemata of the terms that
# do it). Together the links close a cycle: wind -> convergence -> vertical motion -> temperature -> geopotential
# -> wind.
CHANGES = {
    "wind_to_convergence": ("the wind converges or diverges", ("u", "v"), ("div",), "kinematic", ()),
    "convergence_to_vertical_motion": ("convergence in the column above forces vertical motion", ("div",),
                                       ("omega",), "continuity", ()),
    "vertical_motion_to_temperature": ("vertical motion warms or cools the air and carries it across the levels",
                                       ("omega",), ("T",), "thermodynamic", ("static_stability",)),
    "temperature_to_geopotential": ("warmer air is thicker: the geopotential of the levels above rises", ("T", "q"),
                                    ("Phi",), "hydrostatic", ()),
    "vertical_motion_to_surface": ("mass converging in the column raises the geopotential of the lowest level",
                                   ("omega",), ("Phi",), "continuity", ()),
    "geopotential_to_wind": ("the slope of the geopotential accelerates the wind", ("Phi",), ("u", "v"), "momentum",
                             ("pressure_gradient",)),
    "wind_turns": ("the rotation of the Earth and the curvature of the sphere turn the wind", ("u", "v"), ("u", "v"),
                   "momentum", ("coriolis", "metric")),
    "wind_carries": ("the wind carries momentum, temperature and moisture along the pressure surface", ("u", "v"),
                     ("u", "v", "T", "q"), "transport", ("advection",)),
}
SLOTS = {"carried_property": "the property whose change the relation gives (the equation of the term)",
         "level": "the pressure level at which the relation acts"}


_V000_TERMS = []


def _primitive_terms(o: Onto = None):
    """{(equation, term name of ontocore.primitive): term node}: the primitive-equation terms of v000. The nodes are
    those of v000 whatever the status of the term in o (the direct forecast may have dropped or re-proposed a term;
    the transition integrates the equations as written)."""
    if not _V000_TERMS:
        _V000_TERMS.extend(Onto.v000().terms())
    out = {}
    for t in _V000_TERMS:
        if t.proposed_by != "primitive_equations":
            continue
        name = t.kind
        if t.kind == "advection":
            op = next(f[0] for f in t.factors if f[1] == t.eq and f[0] in ("ddlam", "ddphi"))
            name = "advection_lam" if op == "ddlam" else "advection_phi"
        out[(t.eq, name)] = (TC[t.tid], t)
    return out


def store_primitive(o: Onto, numbers, learned=True):
    """Write the primitive-equation transition (ontocore.primitive.Primitive.describe()) into the graph: the
    transition, the terms it integrates (tc:integratesTerm) with their factor per level, the return times."""
    from . import primitive as P
    if not is_dynamic(o):
        extend(o)
    g, t = o.g, TC.trans_primitive
    g.add((t, RDF.type, TC.Transition))
    g.set((t, RDFS.label, Literal(PRIMITIVE_TEXT)))
    g.set((t, BFO.processProfileOf, TC.proc_atmospheric_flow))
    law = TC.law_primitive_equations  # one law per transition: the system of the five
    g.add((law, RDF.type, TC.PhysicalLaw))
    g.set((law, RDFS.label, Literal(PRIMITIVE_LAW[0])))
    g.set((law, TC.statedIn, Literal(PRIMITIVE_LAW[1])))
    g.set((t, TC.followsLaw, law))
    for v in ("u", "v", "T", "q", "Phi"):
        g.add((t, TC.moves, TC[f"prop_{v}"]))
    g.set((t, TC.statedIn, Literal(PRIMITIVE_SOURCE)))
    g.set((t, TC.implementedBy, Literal("ontocore.primitive.Primitive")))
    g.set((t, TC.substepSeconds, _dec(C.DAY / numbers["n_sub"])))
    g.set((t, TC.hyperdiffusion, _double(numbers["nu4"])))
    g.set((t, TC.numbers, Literal("learned from the error of the composed forecast" if learned else "initial")))
    # return times to the climatology per level, one row per variable in the order u, v, T, q (no quotes: the text
    # for the model writes a literal as it is)
    g.set((t, TC.returnTimeDays, Literal(json.dumps([[float(f"{x:.4g}") for x in numbers["return_time_days"][v]]
                                                      for v in P.VARS]))))
    g.set((t, TC.returnTimeDaysLowest, _dec(numbers["return_time_days_low"])))
    g.set((t, TC.surfaceMassFactor, _dec(numbers["mass"])))
    g.remove((t, TC.startsAtHourUTC, None))
    g.remove((t, TC.forecastsMeanOfHoursUTC, None))
    if numbers.get("start_hour_utc"):
        g.set((t, TC.startsAtHourUTC, Literal(int(numbers["start_hour_utc"]), datatype=XSD.integer)))
        g.set((t, TC.forecastsMeanOfHoursUTC, Literal(json.dumps([0, 6, 12, 18]))))
    g.set((t, TC.composition, Literal(START_18[1 if numbers.get("start_hour_utc") else 0])))
    # the schemata: a relation that repeats over the equations, with its slots and its shared factor
    for c, sup, label in ((TC.RelationSchema, PSO.InformationContentEntity, "a relation between properties that "
                           "repeats over equations and levels, with slots that each use fills"),
                          (TC.SchemaSlot, PSO.InformationContentEntity, "a place of a schema that each use fills"),
                          (TC.ChangeRelation, PSO.InformationContentEntity, "how a change of some properties "
                           "becomes a change of others within a substep of a transition")):
        g.add((c, RDF.type, OWL.Class))
        g.add((c, RDFS.subClassOf, sup))
        g.set((c, RDFS.label, Literal(label)))
    for p_, dom, ran, _ in PRIMITIVE_RELATIONS:
        g.add((p_, RDF.type, OWL.ObjectProperty))
        g.add((p_, RDFS.domain, dom))
        g.add((p_, RDFS.range, ran))
    for name, label in SLOTS.items():
        g.add((TC[f"slot_{name}"], RDF.type, TC.SchemaSlot))
        g.set((TC[f"slot_{name}"], RDFS.label, Literal(label)))
    shared = numbers.get("schemata") or {k: 1.0 for k in P.SCHEMATA}
    by_eq = numbers.get("detail_by_equation") or {eq: {name: 0.0 for name in names} for eq, names in P.TERMS.items()}
    for k, label in P.SCHEMATA.items():
        n = TC[f"schema_{k}"]
        g.add((n, RDF.type, TC.RelationSchema))
        g.set((n, RDFS.label, Literal(label)))
        g.set((n, TC.sharedFactor, _dec(shared[k])))
        for name in SLOTS:
            g.add((n, TC.hasSlot, TC[f"slot_{name}"]))
    g.set((t, TC.detailsLearned, Literal({"schema": "none: every use of a schema has its shared factor",
                                          "equation": "per term of an equation",
                                          "level": "per term of an equation and per level"}[numbers.get("share", "level")])))
    nodes = _primitive_terms()
    g.remove((t, TC.integratesTerm, None))
    for eq, names in P.TERMS.items():
        for name in names:
            n, term = nodes[(eq, name)]
            if (n, RDF.type, TC.Term) not in g:  # a term the graph no longer holds: the equation's own one
                o.add_term(term)
            g.add((t, TC.integratesTerm, n))
            g.remove((n, TC.instantiates, None))
            g.add((n, TC.instantiates, TC[f"schema_{P.schema_of(eq, name)}"]))
            g.set((n, TC.carries, TC[f"prop_{eq}"]))  # what fills the slot "carried property"
            g.set((n, TC.detailOfEquation, _dec(by_eq[eq][name])))
            g.set((n, TC.factorByLevel, Literal(json.dumps([float(f"{x:.4g}") for x in numbers["factors"][eq][name]]))))
    # the relations of change of the transition
    for name, (label, cause, effect, law, schemata) in CHANGES.items():
        n = TC[f"chg_{name}"]
        g.add((n, RDF.type, TC.ChangeRelation))
        g.set((n, RDFS.label, Literal(label)))
        g.set((n, TC.underLaw, TC[f"law_{law}"]))
        g.add((n, TC.changeWithin, t))
        for a in cause:
            g.add((n, TC.changeOf, TC[f"prop_{a}"]))
        for b in effect:
            g.add((n, TC.changes, TC[f"prop_{b}"]))
        for k in schemata:
            g.add((n, TC.throughSchema, TC[f"schema_{k}"]))
    return o


def change_cycle(o: Onto, start="u"):
    """The properties reached from a change of `start` by following the change relations of the primitive-equation
    transition, in the order they are reached: [(property, relation that reached it)]. The transition's schema of
    change is closed if `start` itself is reached again."""
    g, t = o.g, TC.trans_primitive
    links = [(n, {str(x).split("#prop_")[1] for x in g.objects(n, TC.changeOf)},
              sorted(str(x).split("#prop_")[1] for x in g.objects(n, TC.changes)))
             for n in sorted(g.subjects(TC.changeWithin, t), key=str)]
    seen, order, frontier = set(), [], [start]
    while frontier:
        nxt = []
        for a in frontier:
            for n, cause, effect in links:
                if a in cause:
                    for b in effect:
                        if b not in seen:
                            seen.add(b)
                            order.append((b, str(n).split("#chg_")[1]))
                            nxt.append(b)
        frontier = nxt
    return order


def is_primitive(o: Onto) -> bool:
    return (TC.trans_primitive, RDF.type, TC.Transition) in o.g


def primitive_numbers(o: Onto):
    """The numbers of the primitive-equation transition as stored (the format of Primitive.describe())."""
    from . import primitive as P
    g, t = o.g, TC.trans_primitive
    nodes = {k: n for k, (n, _) in _primitive_terms().items()}
    return {"levels_hPa": LEVELS, "n_sub": int(round(C.DAY / float(g.value(t, TC.substepSeconds)))),
            "nu4": float(g.value(t, TC.hyperdiffusion)),
            "start_hour_utc": int(g.value(t, TC.startsAtHourUTC)) if (t, TC.startsAtHourUTC, None) in g else 0,
            "factors": {eq: {name: json.loads(str(g.value(nodes[(eq, name)], TC.factorByLevel))) for name in names}
                        for eq, names in P.TERMS.items()},
            "schemata": {k: float(g.value(TC[f"schema_{k}"], TC.sharedFactor)
                                  or g.value(TC.schema_adiabatic, TC.sharedFactor)) for k in P.SCHEMATA},
            "detail_by_equation": {eq: {name: float(g.value(nodes[(eq, name)], TC.detailOfEquation)) for name in names}
                                   for eq, names in P.TERMS.items()},
            "mass": float(g.value(t, TC.surfaceMassFactor)),
            "return_time_days": dict(zip(P.VARS, json.loads(str(g.value(t, TC.returnTimeDays))))),
            "return_time_days_low": float(g.value(t, TC.returnTimeDaysLowest))}


def primitive_of(o: Onto, data):
    """The primitive-equation transition built from the graph alone, on the mesh of data."""
    import torch

    from . import primitive as P
    n = primitive_numbers(o)
    m = P.build(data, n_sub=n["n_sub"], nu4=n["nu4"], start_hour=n["start_hour_utc"])
    with torch.no_grad():
        for k in P.SCHEMATA:
            m.schema[k].fill_(n["schemata"][k])
        for eq, names in P.TERMS.items():
            for i, name in enumerate(names):  # the detail of the level is what the shared parts leave
                m.detail_eq[eq][i] = n["detail_by_equation"][eq][name]
                m.detail[eq][i].copy_(torch.as_tensor(n["factors"][eq][name], dtype=torch.float32)
                                      - n["schemata"][P.schema_of(eq, name)] - n["detail_by_equation"][eq][name])
        m.mass.fill_(n["mass"])
        inv = lambda days: np.log(np.expm1(1.0 / np.asarray(days, np.float64)))  # noqa: E731
        raw = np.stack([inv(n["return_time_days"][v]) for v in P.VARS]
                       + [np.full(len(LEVELS), float(inv(n["return_time_days_low"])))])
        m.raw_r0.fill_(float(raw.mean()))
        m.raw_r_var.zero_()
        m.raw_r_lev.copy_(torch.as_tensor(raw - raw.mean(), dtype=torch.float32))
    return m.eval()


def check_primitive(o: Onto):
    """Problems of the primitive-equation transition, if the graph holds one."""
    from . import primitive as P
    if not is_primitive(o):
        return []
    g, t, problems = o.g, TC.trans_primitive, []
    for p in (TC.moves, TC.followsLaw, TC.substepSeconds, TC.composition, TC.returnTimeDays, TC.surfaceMassFactor):
        if (t, p, None) not in g:
            problems.append(f"the primitive-equation transition states no {str(p).split('#')[1]}")
    nodes = {k: n for k, (n, _) in _primitive_terms().items()}
    for eq, names in P.TERMS.items():
        for name in names:
            n = nodes.get((eq, name))
            if n is None or (t, TC.integratesTerm, n) not in g:
                problems.append(f"the primitive-equation transition does not integrate the {name} term of {eq}")
            elif len(json.loads(str(g.value(n, TC.factorByLevel) or "[]"))) != len(LEVELS):
                problems.append(f"the {name} term of {eq}: no factor for every level")
            elif g.value(g.value(n, TC.instantiates), TC.sharedFactor) is None:
                problems.append(f"the {name} term of {eq}: it instantiates no schema with a shared factor")
    for n in g.subjects(TC.changeWithin, t):
        for p in (TC.changeOf, TC.changes, TC.underLaw):
            if (n, p, None) not in g:
                problems.append(f"change relation {str(n).split('#chg_')[1]}: no {str(p).split('#')[1]}")
    if (None, TC.changeWithin, t) in g:
        for v in ("u", "T"):  # a change comes back to where it started: the relations close a cycle
            if v not in [x for x, _ in change_cycle(o, v)]:
                problems.append(f"the change relations do not lead from a change of {v} back to {v}")
    if not problems:
        rt = json.loads(str(g.value(t, TC.returnTimeDays)))
        if len(rt) != len(P.VARS) or any(not x > 0 for row in rt for x in row):
            problems.append("the primitive-equation transition has a return time that is not positive")
    return problems


def _section_primitive(o: Onto):
    if not is_primitive(o):
        return []
    g, n_, t = o.g, pso._n, TC.trans_primitive

    def objs(n, p):
        return " , ".join(sorted(pso._obj(x) for x in g.objects(n, p)))
    L = ["\n# the primitive-equation transition: the terms it integrates and their learned factor per level "
         f"({', '.join(str(p) for p in LEVELS)} hPa); return times per level, rows u, v, T, q"]
    L.append(f'{n_(t)} a tc:Transition ; rdfs:label "{g.value(t, RDFS.label)}" ; tc:followsLaw {objs(t, TC.followsLaw)} ; '
             f'tc:moves {objs(t, TC.moves)} ; tc:substepSeconds {g.value(t, TC.substepSeconds)} ; tc:composition '
             f'{objs(t, TC.composition)} ; tc:numbers {objs(t, TC.numbers)} ; tc:surfaceMassFactor '
             f'{g.value(t, TC.surfaceMassFactor)} ; tc:returnTimeDays {objs(t, TC.returnTimeDays)}'
             + (f' ; tc:startsAtHourUTC {g.value(t, TC.startsAtHourUTC)}' if (t, TC.startsAtHourUTC, None) in g else "")
             + " .")
    L.append("# schemata: relations that repeat over the equations; a term fills the slots of the schema it "
             "instantiates. factor of a term at a level = shared factor of the schema + detail of the equation + "
             "detail of the level")
    L.append(f'{n_(t)} tc:detailsLearned {objs(t, TC.detailsLearned)} .')
    for k in sorted(g.subjects(RDF.type, TC.RelationSchema), key=str):
        L.append(f'{n_(k)} a tc:RelationSchema ; rdfs:label "{g.value(k, RDFS.label)}" ; tc:hasSlot '
                 f'{objs(k, TC.hasSlot)} ; tc:sharedFactor {g.value(k, TC.sharedFactor)} .')
    for n in sorted(g.objects(t, TC.integratesTerm), key=str):
        L.append(f'{n_(t)} tc:integratesTerm {n_(n)} . {n_(n)} tc:instantiates {objs(n, TC.instantiates)} ; tc:carries '
                 f'{objs(n, TC.carries)} ; tc:detailOfEquation {g.value(n, TC.detailOfEquation)} ; tc:factorByLevel '
                 f'{objs(n, TC.factorByLevel)} .')
    L.append("# the schema of change: how a change of one property becomes a change of another within a substep")
    for n in sorted(g.subjects(TC.changeWithin, t), key=str):
        L.append(f'{n_(n)} a tc:ChangeRelation ; rdfs:label "{g.value(n, RDFS.label)}" ; tc:changeWithin {n_(t)} ; '
                 f'tc:changeOf {objs(n, TC.changeOf)} ; tc:changes {objs(n, TC.changes)} ; tc:underLaw '
                 f'{objs(n, TC.underLaw)}'
                 + (f' ; tc:throughSchema {objs(n, TC.throughSchema)}' if (n, TC.throughSchema, None) in g else "") + " .")
    return L


PRIMITIVE_RELATIONS = [(TC.integratesTerm, TC.Transition, TC.Term, None),
                       (TC.instantiates, TC.Term, TC.RelationSchema, None),
                       (TC.hasSlot, TC.RelationSchema, TC.SchemaSlot, None),
                       (TC.carries, TC.Term, PSO.PhysicalProperty, None),
                       (TC.changeOf, TC.ChangeRelation, PSO.PhysicalProperty, None),
                       (TC.changes, TC.ChangeRelation, PSO.PhysicalProperty, None),
                       (TC.throughSchema, TC.ChangeRelation, TC.RelationSchema, None),
                       (TC.changeWithin, TC.ChangeRelation, TC.Transition, None)]
pso.EXTRA["classes"] += [(TC.RelationSchema, PSO.InformationContentEntity, None),
                         (TC.SchemaSlot, PSO.InformationContentEntity, None),
                         (TC.ChangeRelation, PSO.InformationContentEntity, None)]
pso.EXTRA["relations"] += PRIMITIVE_RELATIONS
pso.EXTRA["sections"].append(_section_primitive)
