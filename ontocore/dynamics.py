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


def extend(o: Onto, n_sub=DEFAULT["n_sub"], nu4=DEFAULT["nu4"]) -> Onto:
    """Add the dynamics layer to an ontology with the theory layer (idempotent; learned numbers are kept)."""
    if not theory.is_theory(o):
        theory.extend(o)
    g = o.g
    g.add((TC.Transition, RDF.type, OWL.Class))
    g.add((TC.Transition, RDFS.subClassOf, PSO.PhysicalBehaviour))
    g.add((TC.BalanceRelation, RDF.type, OWL.Class))
    g.add((TC.BalanceRelation, RDFS.subClassOf, PSO.InformationContentEntity))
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
    g.set((t, TC.hyperdiffusion, Literal(float(nu4), datatype=XSD.double)))
    g.set((t, TC.composition, Literal("a forecast for day L is the substep repeated L days long, each substep from "
                                      "the state the one before left; nothing is fitted per lead")))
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
        g.add((t, TC.followsLaw, TC.law_potential_vorticity))
        for i, x in enumerate(fac):  # neighbouring levels whose thickness the flow carries
            if x >= coupled_from:
                g.add((_lev(LEVELS[i]), TC.coupledByStretching, _lev(LEVELS[i + 1])))
    else:
        g.remove((t, TC.followsLaw, TC.law_potential_vorticity))
    if handover is not None:
        g.set((t, TC.handoverWeights, Literal(json.dumps(handover))))
    return o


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
               if (t, TC.stretchingFactor, None) in g else {})}


def core_of(o: Onto, grid):
    """The model compiled from the ontology: a Core whose numbers are those of the graph."""
    import torch

    from . import transition_learn as TL
    n = numbers(o)
    fac = n.get("stretching_factor")
    core = TL.Core(grid, n_sub=n["n_sub"], nu4=n["nu4"], **({"couple": 1.0, "stab": n["static_stability"]} if fac else {}))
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
    notes.append("each level is moved on its own law: no divergence, no heating; q, tcwv are not reached")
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
             f'tc:numbers {objs(t, TC.numbers)} .')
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
        L.append(f'{n_(t)} tc:followsLaw tc:law_potential_vorticity ; tc:stretchingFactor {objs(t, TC.stretchingFactor)} ; '
                 f'tc:staticStability {objs(t, TC.staticStability)} .')
        for p in LEVELS:
            if (_lev(p), TC.coupledByStretching, None) in g:
                L.append(f'{n_(_lev(p))} tc:coupledByStretching {objs(_lev(p), TC.coupledByStretching)} .')
    for name in BALANCE:
        n = TC[f"bal_{name}"]
        L.append(f'{n_(n)} a tc:BalanceRelation ; rdfs:label "{g.value(n, RDFS.label)}" ; tc:underLaw '
                 f'{objs(n, TC.underLaw)} ; tc:fromProperty {objs(n, TC.fromProperty)} ; tc:toProperty '
                 f'{objs(n, TC.toProperty)}'
                 + (f' ; tc:statedIn {objs(n, TC.statedIn)}' if (n, TC.statedIn, None) in g else "") + " .")
    return L


pso.EXTRA["classes"] += [(TC.Transition, PSO.PhysicalBehaviour, None),
                         (TC.BalanceRelation, PSO.InformationContentEntity, None)]
pso.EXTRA["relations"] += RELATIONS
pso.EXTRA["sections"].append(_section)
