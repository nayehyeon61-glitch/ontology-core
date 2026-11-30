"""Data contract: channels, grid, constants. Same order as the earlier tendency-core work (KAI contract),
minus skt and tisr, which the public WeatherBench2 5.625 deg ERA5 archive does not hold."""
import numpy as np

LEVELS_HPA = [50, 100, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]
LEVELS_PA = np.array(LEVELS_HPA, dtype=np.float64) * 100.0
NLEV = len(LEVELS_HPA)
UPPER = ["z", "q", "t", "u", "v"]
SURFACE = ["t2m", "sp", "tcwv", "msl"]
CHANNELS = [f"{v}{p}" for v in UPPER for p in LEVELS_HPA] + SURFACE
NCH = len(CHANNELS)  # 64
IDX = {n: i for i, n in enumerate(CHANNELS)}
HEADLINE = ["z500", "t850", "u850", "t2m", "msl"]
LEADS = [1, 3, 5, 10]

A_EARTH = 6.371e6
OMEGA = 7.292e-5
G0 = 9.80665
R_DRY = 287.05
CP_DRY = 1004.6
VIRT = 0.608
DAY = 86400.0


def lev(var):
    k = UPPER.index(var)
    return slice(k * NLEV, (k + 1) * NLEV)


def var_of(ch):
    """Channel name -> (variable, level index or None)."""
    for s in SURFACE:
        if ch == s:
            return s, None
    v = ch[0]
    return v, LEVELS_HPA.index(int(ch[1:]))
