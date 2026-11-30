"""Processes that can be added to the transition: the candidate entities of the dynamics layer.

A transition moves a property by its law. A process adds to that tendency and has numbers of its own, which are
learned from the error of the composed forecast like every other number of the transition. Which processes exist
is not written by hand into the ontology: each one is a candidate, tried in the model, and admitted by the gate
only if the forecast of the development year gets better (scripts/grow_dynamics.py). This module holds what both
the model (ontocore.transition_learn) and the ontology (ontocore.dynamics) need to know about them.
"""
from . import contract as C

PROCESSES = ("orography", "thermal", "friction", "diffusion", "regions", "moisture", "surface", "memory", "cooling",
             "waves")
ACTS_ON = {"orography": [850, 925, 1000], "friction": [925, 1000]}  # levels (hPa); the others act on every level
SOURCES = {"moisture": "tcwv", "surface": "t2m"}  # the state property whose initial anomaly forces the flow
CORRECTS = {"memory": "trans_vorticity"}  # the transition whose error over the day before the start is read
FADING = tuple(SOURCES) + tuple(CORRECTS)  # processes that act from the initial day on and fade
# bands of zonal wavenumber whose waves get an angular speed of their own (the process waves): name, first, last
WAVE_BANDS = (("planetary", 1, 3), ("synoptic", 4, 7))
REGIONS = (("south_polar", -90.0, -60.0), ("south_midlat", -60.0, -20.0), ("tropics", -20.0, 20.0),
           ("north_midlat", 20.0, 60.0), ("north_polar", 60.0, 90.0))

# classes of processes: a class is written into the ontology only when one of its members has been admitted
CLASSES = {"BoundaryForcing": "a process by which the lower boundary acts on the flow",
           "ThermalForcing": "a process by which heating or cooling acts on the flow",
           "ScaleSelectiveDamping": "a process that removes the smallest scales",
           "RegionalRelaxation": "a return to the seasonal state whose time depends on where the anomaly is",
           "InitialCorrection": "a process that corrects the start of a forecast from what the transition got "
                                "wrong on the day before",
           "WavePropagation": "a process that changes how fast the waves of a zonal scale move along a latitude circle"}
CLASS_OF = {"orography": "BoundaryForcing", "friction": "BoundaryForcing", "thermal": "ThermalForcing",
            "moisture": "ThermalForcing", "surface": "ThermalForcing", "diffusion": "ScaleSelectiveDamping",
            "regions": "RegionalRelaxation", "memory": "InitialCorrection", "cooling": "ThermalForcing",
            "waves": "WavePropagation"}
BELT_EDGES = [r[2] for r in REGIONS[:-1]]  # first values of the latitudes where one belt ends (they are learned)
# first values of the pressures where one class of layers ends, hPa (they are learned)
LAYER_EDGES = {2: [150.0], 3: [150.0, 775.0], 4: [150.0, 350.0, 775.0], 6: [75.0, 150.0, 350.0, 550.0, 775.0]}

# name: (label, law, source in the textbooks or "", what it uses besides the flow or None)
CATALOG = {
    "orography": ("flow over mountains squeezes the lowest layers: the vorticity that is carried gains f h / H",
                  "potential_vorticity", "", "shape_orography"),
    "thermal": ("an anomaly of the thickness between levels (temperature) returns to the seasonal state at a rate "
                "of its own (radiative relaxation, Newtonian cooling)", "thermodynamic", "Satoh eq. 14.3.35", "prop_T"),
    "friction": ("the relative vorticity of the lowest levels is spun down by the surface (Rayleigh friction)",
                 "momentum", "Satoh eq. 17.2.7", None),
    "diffusion": ("the scale-selective damping of the smallest scales has a strength per level", "empirical", "", None),
    "regions": ("the time an anomaly takes to return to the seasonal state depends on the latitude belt",
                "empirical", "", None),
    "moisture": ("an anomaly of the column water vapour of the initial day forces the flow while it fades "
                 "(latent heating)", "thermodynamic", "", "prop_tcwv"),
    "surface": ("an anomaly of the 2 m temperature of the initial day forces the flow while it fades (heating "
                "from the surface)", "thermodynamic", "", "prop_t2m"),
    "memory": ("what the transition got wrong over the day before the initial day (the initial state minus the "
               "forecast for it that started a day earlier) keeps acting on the flow while it fades", "empirical",
               "", None),
    "cooling": ("an anomaly of the thickness between levels (temperature) returns to the seasonal state at a rate of "
                "its own, a positive multiple of the return rate of the level: it never grows by itself (radiative "
                "relaxation, Newtonian cooling)", "thermodynamic", "Satoh eq. 14.3.35", "prop_T"),
    "waves": ("the waves of the planetary scale (zonal wavenumbers 1 to 3) and of the synoptic scale (4 to 7) move "
              "along the latitude circle at an angular speed of their own, on top of what the flow carries (the "
              "speed of a Rossby wave depends on its scale)", "empirical", "", None),
}


def levels_of(name):
    return list(ACTS_ON.get(name, C.LEVELS_HPA))


def signs(numbers, relaxation_per_day=None):
    """Problems with the learned numbers of the processes (the format of Core.describe_processes): a number whose
    sign has no physical meaning. relaxation_per_day: the return rate of each level (for the process thermal)."""
    out = []
    for name, n in numbers.items():
        if name == "orography" and min(n["strength"]) < 0:
            out.append("orography: a negative strength (a mountain would stretch the column it squeezes)")
        if name == "friction" and min(n["rate_per_day"]) < 0:
            out.append("friction: a negative rate (the surface would spin the flow up)")
        if name == "thermal" and relaxation_per_day is not None and \
                min(a + b for a, b in zip(n["rate_per_day"], relaxation_per_day)) < 0:
            out.append("thermal: the thickness anomaly of a level would grow by itself")
        if name == "diffusion" and min(n["factor"]) <= 0:
            out.append("diffusion: a factor that is not positive")
        if name == "cooling" and min(n["factor"]) <= 0:
            out.append("cooling: a factor that is not positive (the thickness anomaly would grow by itself)")
        if name == "regions" and min(min(row) for row in n["factor"]) <= 0:
            out.append("regions: a factor that is not positive")
        if name == "regions" and list(n["edges"]) != sorted(n["edges"]):
            out.append("regions: the latitude belts are out of order")
        if name in FADING and n["fading_days"] <= 0:
            out.append(f"{name}: a fading time that is not positive")
    return out
