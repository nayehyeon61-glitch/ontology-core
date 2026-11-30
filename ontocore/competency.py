"""Competency questions: what the ontology must be able to answer, each as a SPARQL query over the stored graph.

The idea is from the LLM-supported ontology and knowledge-graph pipeline of Kommineni, Koenig-Ries and Samuel
(2024, arXiv:2403.08345; github.com/fusion-jena/automatic-KG-creation-with-LLM): competency questions are written
first, the ontology is built to answer them, and a version is judged by whether it does. Here the questions are
fixed and every version the learning commits must still answer them (a gate next to the type, dimension, parity
and evidence checks). A question belongs to a layer: "pso" for every ontology with the PSO layers, "theory" for
the ones that also hold the textbook layer, "dynamics" for the ones that hold a transition (what is moved in time
and how the change reaches the other properties).

    problems, answers = check(o)        # problems: questions the version cannot answer as required
"""
from rdflib import RDF

from . import dynamics, pso, theory
from .onto import TC, Onto

PREFIX = f"""PREFIX tc: <{TC}>
PREFIX pso: <{pso.PSO}>
PREFIX bfo: <{pso.BFO}>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
"""


def _n_terms(o, status="Accepted"):
    return len(o.terms(status=status))


# id: (layer, question, SPARQL SELECT, requirement on the rows: f(o, rows) -> None or what is wrong)
QUESTIONS = {
    "CQ01": ("pso", "Which physical property is each prognostic symbol about, and what bears that property?",
             "SELECT ?q ?prop ?bearer WHERE { ?q a tc:PrognosticVariable ; pso:isAbout ?prop . "
             "?prop a pso:PhysicalProperty ; bfo:sDependsOn ?bearer }",
             lambda o, r: None if len({x[0] for x in r}) == 9 else "not every prognostic symbol has a property"),
    "CQ02": ("pso", "Which routine computes the vertical velocity omega, and from which symbols?",
             "SELECT ?routine ?inputs WHERE { tc:q_omega tc:implementedBy ?routine ; tc:inputs ?inputs }",
             lambda o, r: None if [tuple(map(str, x)) for x in r] == [("continuity_integral", "q_u q_v")]
             else "omega is not computed from continuity"),
    "CQ03": ("pso", "Which numbers of the physics layer does the Coriolis parameter depend on?",
             "SELECT ?entity ?value WHERE { tc:q_f pso:isAbout ?entity . ?entity tc:value ?value }",
             lambda o, r: None if len(r) == 1 and str(r[0][0]).endswith("prop_rotation") else "no rotation rate"),
    "CQ04": ("pso", "Which mechanism does each accepted term represent, and which law does that mechanism follow?",
             "SELECT ?term ?mechanism ?law WHERE { ?eq tc:hasTerm ?term . ?term tc:represents ?mechanism . "
             "?mechanism tc:followsLaw ?law }",
             lambda o, r: None if len(r) == _n_terms(o) else f"{len(r)} answers for {_n_terms(o)} accepted terms"),
    "CQ05": ("pso", "Which boundary conditions are there, and on which surfaces of the atmosphere?",
             "SELECT ?bc ?surface WHERE { ?bc a pso:BoundaryCondition ; pso:isAbout ?surface . "
             "?surface a pso:FiatObjectSurface }",
             lambda o, r: None if len(r) >= (2 if theory.is_theory(o) else 1) else "a surface has no condition"),
    "CQ06": ("pso", "Which relations between properties were learned from data rather than taken from a law?",
             "SELECT ?a ?b WHERE { ?a tc:relatedByEvidence ?b }", lambda o, r: None),
    "CQ07": ("pso", "Who proposed each term, in which round, and what did the gate decide?",
             "SELECT ?term ?by ?status ?round WHERE { ?term a tc:Term ; tc:proposedBy ?by ; tc:status ?status ; "
             "tc:round ?round }",
             lambda o, r: None if len(r) == _n_terms(o, None) else "a term has no record of its proposal"),
    "CQ08": ("pso", "From which data channels is each derived symbol computed in the end?",
             "SELECT DISTINCT ?symbol WHERE { ?symbol a tc:DiagnosticVariable . "
             "FILTER NOT EXISTS { ?symbol tc:derivedFrom+ ?source . ?source tc:dataItem ?item } }",
             lambda o, r: None if not r else f"{len(r)} derived symbols do not reach the data: {sorted(map(str, (x[0] for x in r)))[:3]}"),
    "CQ09": ("theory", "Where in the book is each law stated?",
             "SELECT ?law ?source WHERE { ?law a tc:PhysicalLaw ; tc:statedIn ?source }",
             lambda o, r: None if len({x[0] for x in r}) == len(set(o.g.subjects(RDF.type, TC.PhysicalLaw))) - 1
             else "a first-principle law cites no equation"),
    "CQ10": ("theory", "Of which type of partial differential equation is each mechanism, and when is a term of "
                       "that type well posed?",
             "SELECT ?mechanism ?type ?condition WHERE { ?mechanism a tc:Mechanism ; tc:pdeType ?type . "
             "?type tc:wellPosedIf ?condition }",
             lambda o, r: None if len(r) == len(set(o.g.subjects(RDF.type, TC.Mechanism))) else
             "a mechanism has no PDE type"),
    "CQ11": ("theory", "Which terms come from the book, where are they stated, and which did the data keep?",
             "SELECT ?term ?source ?status WHERE { ?term a tc:Term ; tc:statedIn ?source ; tc:status ?status }",
             lambda o, r: None if len(r) >= 46 else "terms of the book are missing"),
    "CQ12": ("theory", "What implements the boundary condition at the ground?",
             "SELECT ?how WHERE { tc:bc_ground tc:implementedBy ?how }",
             lambda o, r: None if len(r) == 1 else "the ground condition has no implementation"),
    "CQ13": ("theory", "Can the one-day step be iterated, and how are forecasts made instead?",
             "SELECT ?courant ?integration WHERE { tc:timestep_day tc:courantNumber ?courant ; "
             "tc:integration ?integration }",
             lambda o, r: None if len(r) == 1 else "the time step states no Courant number"),
    "CQ14": ("theory", "Which symbols may only be positive (so that a diffusion coefficient built from them is)?",
             "SELECT ?symbol WHERE { ?symbol tc:sign \"positive\" }",
             lambda o, r: None if len(r) >= 10 else "sign information is missing"),
    "CQ15": ("dynamics", "Which property is moved in time by its own law, by which law, and where is that stated?",
             "SELECT ?transition ?property ?law ?source WHERE { ?transition a tc:Transition ; tc:moves ?property ; "
             "tc:followsLaw ?law ; tc:statedIn ?source }",
             lambda o, r: None if len(r) >= 1 else "no transition names what it moves and by which law"),
    "CQ16": ("dynamics", "Can the step of the transition be repeated (Courant number below the bound of the solver)?",
             "SELECT ?transition ?courant ?bound WHERE { ?transition a tc:Transition ; tc:courantNumber ?courant ; "
             "tc:stableBelow ?bound }",
             lambda o, r: None if r and all(float(x[1]) < float(x[2]) for x in r) else
             "the step of the transition cannot be repeated"),
    "CQ17": ("dynamics", "Through which relations does a change of the stream function reach the temperature?",
             "SELECT ?first ?through ?second WHERE { ?first a tc:BalanceRelation ; tc:fromProperty tc:prop_psi ; "
             "tc:toProperty ?through . ?second a tc:BalanceRelation ; tc:fromProperty ?through ; "
             "tc:toProperty tc:prop_T }",
             lambda o, r: None if len(r) >= 1 else "the change of the flow does not reach the temperature"),
    "CQ18": ("dynamics", "The flow of which levels carries the vorticity of 500 hPa?",
             "SELECT ?level WHERE { ?p tc:steers tc:prop_psi_500 ; tc:level ?level }",
             lambda o, r: None if len(r) >= 1 else "no level carries the vorticity of 500 hPa"),
    "CQ19": ("dynamics", "How long does each level take to return to its seasonal state, and what is its "
                         "deformation length?",
             "SELECT ?level ?days ?km WHERE { ?p tc:levelOf tc:prop_psi ; tc:level ?level ; "
             "tc:relaxationTimeDays ?days ; tc:deformationLengthKm ?km }",
             lambda o, r: None if len(r) == len(dynamics.LEVELS) else "a level has no time scale or length"),
    "CQ20": ("dynamics", "Which properties of the state does the transition not reach?",
             "SELECT DISTINCT ?property WHERE { ?q a tc:PrognosticVariable ; pso:isAbout ?property . "
             "?property a pso:PhysicalProperty . FILTER NOT EXISTS { ?r a tc:BalanceRelation ; "
             "tc:toProperty ?property } }",
             lambda o, r: None if {str(x[0]).split("#prop_")[1] for x in r} == {"q", "tcwv"} else
             "the properties the transition does not reach are not the moisture ones"),
    "CQ21": ("dynamics", "Which neighbouring levels are tied by the stretching of the layer between them, and "
                         "under which law?",
             "SELECT ?upper ?lower ?law WHERE { ?a tc:coupledByStretching ?b . ?a tc:level ?upper . ?b tc:level ?lower . "
             "tc:coupledByStretching tc:underLaw ?law }",
             lambda o, r: None),
    "CQ22": ("dynamics", "Which processes add to the tendency of the transition, under which law, and on how many "
                         "levels?",
             "SELECT ?process ?law (COUNT(?level) AS ?levels) WHERE { ?process a tc:Forcing ; tc:addsTo ?t ; "
             "tc:followsLaw ?law ; tc:actsOn ?level . ?t a tc:Transition } GROUP BY ?process ?law",
             lambda o, r: None),
    "CQ24": ("dynamics", "Which classes of layers were formed, between which pressures, and which levels are their "
                         "members?",
             "SELECT ?class ?from ?to (GROUP_CONCAT(STR(?p); separator=' ') AS ?levels) WHERE { ?class rdfs:subClassOf "
             "tc:LayerClass ; tc:pressureFrom ?from ; tc:pressureTo ?to . ?m a ?class ; tc:level ?p } "
             "GROUP BY ?class ?from ?to",
             lambda o, r: None),
    "CQ25": ("dynamics", "Which classes of processes have a member that was admitted?",
             "SELECT ?class (COUNT(?process) AS ?members) WHERE { ?class rdfs:subClassOf tc:Forcing . "
             "?process a ?class } GROUP BY ?class",
             lambda o, r: None),
    "CQ23": ("dynamics", "Which properties force the flow without being moved by a transition?",
             "SELECT ?process ?property WHERE { ?process a tc:Forcing ; tc:forcedBy ?property . "
             "FILTER NOT EXISTS { ?t a tc:Transition ; tc:moves ?property } }",
             lambda o, r: None),
    "CQ26": ("dynamics", "Which processes correct the start of a forecast from the error of the day before, and "
                         "over how many days does the correction fade?",
             "SELECT ?process ?transition ?days WHERE { ?process a tc:Forcing ; tc:correctsStartOf ?transition ; "
             "tc:fadingDays ?days }",
             lambda o, r: None),
}


def ask(o: Onto, qid):
    """Rows (tuples of rdflib terms) that answer one question."""
    return [tuple(row) for row in o.g.query(PREFIX + QUESTIONS[qid][2])]


def check(o: Onto):
    """(problems, {question id: number of answers}) for the questions of the layers the ontology holds."""
    layers = {"pso"} if pso.is_extended(o) else set()
    if theory.is_theory(o):
        layers.add("theory")
    if dynamics.is_dynamic(o):
        layers.add("dynamics")
    problems, answers = [], {}
    for qid, (layer, question, _, need) in QUESTIONS.items():
        if layer not in layers:
            continue
        rows = ask(o, qid)
        answers[qid] = len(rows)
        bad = need(o, rows)
        if bad:
            problems.append(f"{qid} ({question}): {bad}")
    return problems, answers


def report(o: Onto, limit=3):
    """Markdown table of the questions, the number of answers and the first answers."""
    def short(x):
        s = str(x)
        return s.split("#")[1] if "#" in s else s
    out = ["| id | question | answers | first answers |", "|---|---|---|---|"]
    for qid, (layer, question, _, _) in QUESTIONS.items():
        if (layer == "theory" and not theory.is_theory(o)) or (layer == "dynamics" and not dynamics.is_dynamic(o)):
            continue
        rows = sorted(ask(o, qid), key=lambda r: [str(x) for x in r])
        first = "; ".join(" / ".join(short(x) for x in r) for r in rows[:limit])
        out.append(f"| {qid} | {question} | {len(rows)} | {first} |")
    return "\n".join(out)
