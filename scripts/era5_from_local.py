"""ERA5 on a local disk (0.25 deg or any regular lat-lon grid) -> the 1.5 deg files that fetch_era5.py writes.

The output is the same as `fetch_era5.py --grid 1p5`: <out>/<year>.npy (days, 64, 119, 240) float32 daily means,
<out>/<year>_6h.npy (days, 4, 64, 119, 240) for the years that need the four times of a day, and static.npz
(lat S->N without the poles, lon 0..358.5, orography as geopotential, land-sea mask). The grid is the
WeatherBench2 240 x 121 grid with the two pole rows left out, and the coarsening is first-order conservative
(area weighted overlap of the cells, separable in latitude and longitude), the same method WeatherBench2 used for
its 240 x 121 archive. On the 0.25 deg grid a 1.5 deg cell is a 7 x 7 block whose edge points count half.

The folder layout is found, not assumed: every *.nc / *.nc4 / *.h5 / *.grib / *.grb / *.grib2 file and *.zarr
store under --src is opened once (header only) and listed in <out>/local_inventory.json: its variables (by many
names: z / geopotential / var129, t2m / 2m_temperature / var167 / 2t, ...), levels, grid and time span. One file per
variable and year, one per day, one per year with all variables: all work. Units are made SI (hPa -> Pa, geopotential
height in m -> geopotential, deg C -> K, g/kg -> kg/kg).

Times: if the files hold the times of a day (hourly or 6-hourly), the daily mean is the mean of 00/06/12/18 UTC,
as fetch_era5.py does, and <year>_6h.npy can be written. If they hold one value a day, that value is the daily mean
and <year>_6h.npy cannot be made: the script says which years still need it (run.sh then downloads only those).

    python scripts/era5_from_local.py --src /path/ERA5_0p25 --inventory            # what is there (no output yet)
    python scripts/era5_from_local.py --src /path/ERA5_0p25 --out data/era5_1p5 \\
        --years $(seq 1980 2017) --six-years $(seq 2004 2011) 2016 2017 --workers 4
    python scripts/era5_from_local.py --src /path/ERA5_0p25 --out data/era5_1p5_check --years 2017 --days 3 \\
        --compare-wb2                                                              # against the WB2 1.5 deg archive
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import sys
import time
from multiprocessing import get_context

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ontocore import contract as C  # noqa: E402

G0 = 9.80665
WB2_1P5 = ("https://storage.googleapis.com/weatherbench2/datasets/era5/"
           "1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr")
# names a variable goes by (lower case): ERA5 short names, CDS / WeatherBench2 long names, GRIB codes, CMIP names
ALIASES = {
    "z": ["z", "geopotential", "var129", "zg", "gh", "geopotential_height", "hgt", "var156", "phi"],
    "q": ["q", "specific_humidity", "var133", "hus", "shum"],
    "t": ["t", "temperature", "var130", "ta", "air_temperature", "air"],
    "u": ["u", "u_component_of_wind", "var131", "ua", "eastward_wind", "uwnd"],
    "v": ["v", "v_component_of_wind", "var132", "va", "northward_wind", "vwnd"],
    "t2m": ["t2m", "2t", "2m_temperature", "var167", "tas", "air_temperature_2m", "t2"],
    "sp": ["sp", "surface_pressure", "var134", "ps", "pres"],
    "tcwv": ["tcwv", "total_column_water_vapour", "total_column_water_vapor", "var137", "prw", "pwat"],
    "msl": ["msl", "mean_sea_level_pressure", "var151", "psl", "mslp", "slp", "prmsl"],
    "orog": ["geopotential_at_surface", "orography", "orog", "z_sfc", "zs", "surface_geopotential", "var129"],
    "lsm": ["lsm", "land_sea_mask", "var172", "sftlf", "landsea", "land"],
}
UPPER, SURF, STATIC = set(C.UPPER), set(C.SURFACE), {"orog", "lsm"}
LEVEL_DIMS = ["level", "pressure_level", "isobaricinhpa", "plev", "lev", "levels", "pressure", "air_pressure"]
TIME_DIMS = ["time", "valid_time", "date", "t"]
LAT_DIMS = ["latitude", "lat", "y", "nav_lat"]
LON_DIMS = ["longitude", "lon", "x", "nav_lon"]
EXT = (".nc", ".nc4", ".netcdf", ".h5", ".hdf5", ".grib", ".grb", ".grib2", ".grb2")


# ---------------------------------------------------------------------------------------------------- the 1.5 grid
def target_grid():
    lat = np.arange(-90.0, 90.0 + 1e-9, 1.5)
    lat = lat[np.abs(lat) < 89.9]  # 119 rows, the poles left out (as fetch_era5.py)
    lon = np.arange(0.0, 360.0 - 1e-9, 1.5)  # 240
    return lat, lon  # float64, as the WeatherBench2 coordinates fetch_era5.py stores


def _edges(c, lo, hi):
    """Cell edges of sorted, regular centres c, the outer ones clipped to [lo, hi]."""
    e = np.concatenate([[c[0] - (c[1] - c[0]) / 2], (c[1:] + c[:-1]) / 2, [c[-1] + (c[-1] - c[-2]) / 2]])
    return np.clip(e, lo, hi)


def lat_weights(src, dst, half=0.75):
    """(len(dst), len(src)) area weights: overlap in sin(latitude), rows summing to 1."""
    se = np.sin(np.deg2rad(_edges(src, -90, 90)))
    de = np.sin(np.deg2rad(np.clip(np.stack([dst - half, dst + half], 1), -90, 90)))
    lo = np.maximum(de[:, :1], se[None, :-1])
    hi = np.minimum(de[:, 1:], se[None, 1:])
    w = np.clip(hi - lo, 0, None)
    return w / w.sum(1, keepdims=True)


def lon_weights(src, dst, half=0.75):
    """(len(dst), len(src)) overlap in longitude on the circle, rows summing to 1."""
    se = _edges(src, -1e9, 1e9)
    w = np.zeros((len(dst), len(src)))
    for shift in (-360.0, 0.0, 360.0):
        lo = np.maximum((dst - half)[:, None], se[None, :-1] + shift)
        hi = np.minimum((dst + half)[:, None], se[None, 1:] + shift)
        w += np.clip(hi - lo, 0, None)
    return w / w.sum(1, keepdims=True)


class Regrid:
    def __init__(self, slat, slon):
        self.lat, self.lon = target_grid()
        self.wy = lat_weights(np.asarray(slat, np.float64), self.lat.astype(np.float64))
        self.wx = lon_weights(np.asarray(slon, np.float64), self.lon.astype(np.float64)).T.copy()

    def __call__(self, x):
        """(..., H, W) on the source grid (lat S->N, lon 0..360) -> (..., 119, 240) float32."""
        x = np.asarray(x, np.float64)
        return (self.wy @ (x @ self.wx)).astype(np.float32)


# ------------------------------------------------------------------------------------------------------ inventory
def _find(names, options):
    low = {n.lower(): n for n in names}
    for o in options:
        if o in low:
            return low[o]
    return None


def _open(path):
    if path.endswith(".zarr") or os.path.isdir(path):
        return xr.open_zarr(path, consolidated=None)
    if path.endswith((".grib", ".grb", ".grib2", ".grb2")):
        return xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
    try:
        return xr.open_dataset(path, cache=False)
    except Exception:  # noqa: BLE001
        return xr.open_dataset(path, engine="h5netcdf", cache=False)


def _kind_of(name, da, level_dim):
    """Which of our variables (or None) a data variable is."""
    cands = [name.lower(), str(da.attrs.get("GRIB_shortName", "")).lower(), str(da.attrs.get("standard_name", "")).lower(),
             str(da.attrs.get("long_name", "")).lower().replace(" ", "_"), str(da.attrs.get("GRIB_paramId", ""))]
    cands += ["var" + c for c in cands if c.isdigit()]
    for k, al in ALIASES.items():
        if not any(c in al for c in cands if c):
            continue
        has_lev = level_dim is not None and level_dim in da.dims
        if k == "z" and not has_lev:
            return "orog"  # a z without levels is the surface geopotential
        if k == "orog" and has_lev:
            continue
        if k in ("t", "q", "u", "v") and not has_lev:
            continue  # e.g. a 2D "t" is no pressure-level field; t2m has its own names
        return k
    return None


def describe(path):
    ds = _open(path)
    dims = list(ds.dims)
    tdim, ldim = _find(dims + list(ds.coords), TIME_DIMS), _find(dims + list(ds.coords), LEVEL_DIMS)
    lat, lon = _find(dims + list(ds.coords), LAT_DIMS), _find(dims + list(ds.coords), LON_DIMS)
    out = {"path": path, "vars": {}}
    if lat is None or lon is None:
        return out
    if tdim is not None and tdim in ds.coords and ds[tdim].size:
        t = np.atleast_1d(ds[tdim].values).astype("datetime64[s]")
        out["time"] = {"dim": tdim, "first": str(t.min()), "last": str(t.max()), "n": int(t.size)}
        if t.size > 1:
            out["time"]["step_h"] = float(np.median(np.diff(np.sort(t))).astype(np.int64) / 3600)
    if ldim is not None and ldim in ds.coords:
        out["levels"] = {"dim": ldim, "values": [float(v) for v in np.atleast_1d(ds[ldim].values)],
                         "units": str(ds[ldim].attrs.get("units", ""))}
    out["lat"] = {"dim": lat, "n": int(ds[lat].size), "first": float(ds[lat].values.ravel()[0]),
                  "last": float(ds[lat].values.ravel()[-1])}
    out["lon"] = {"dim": lon, "n": int(ds[lon].size), "first": float(ds[lon].values.ravel()[0]),
                  "last": float(ds[lon].values.ravel()[-1])}
    for name, da in ds.data_vars.items():
        if lat not in da.dims or lon not in da.dims:
            continue
        k = _kind_of(name, da, ldim)
        if k is not None:
            out["vars"][k] = {"name": name, "units": str(da.attrs.get("units", "")), "dims": list(da.dims),
                              "dtype": str(da.dtype)}
    ds.close()
    return out


def inventory(src, cache, log=print, workers=1):
    files = sorted(glob.glob(os.path.join(src, "**", "*.zarr"), recursive=True))
    for e in EXT:
        files += sorted(glob.glob(os.path.join(src, "**", "*" + e), recursive=True))
    files = [f for f in files if not any(f.startswith(z + os.sep) for z in files if z.endswith(".zarr"))]
    if os.path.isdir(src) and src.rstrip("/").endswith(".zarr"):
        files = [src]
    old = {}
    if cache and os.path.exists(cache):
        with open(cache) as f:
            old = {d["path"]: d for d in json.load(f)["files"] if "error" not in d}
    todo = [f for f in files if f not in old]
    log(f"{len(files)} files under {src}; {len(todo)} to read")
    t0, got = time.time(), []
    if workers > 1 and len(todo) > 8:
        with get_context("spawn").Pool(workers) as p:
            got = p.map(_describe_safe, todo, chunksize=8)
    else:
        for i, f in enumerate(todo):
            got.append(_describe_safe(f))
            if (i + 1) % 200 == 0:
                log(f"  {i + 1}/{len(todo)} ({time.time() - t0:.0f}s)")
    got = {g["path"]: g for g in got}
    rows = [old.get(f) or got[f] for f in files]
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        with open(cache, "w") as f:
            json.dump({"src": src, "files": rows}, f, indent=1)
    return rows


def _describe_safe(f):
    try:
        return describe(f)
    except Exception as e:  # noqa: BLE001
        return {"path": f, "vars": {}, "error": f"{type(e).__name__}: {e}"}


def summary(rows):
    """Per variable: files, years, time step, levels, grid."""
    s = {}
    for r in rows:
        for k, v in r["vars"].items():
            d = s.setdefault(k, {"files": 0, "years": set(), "step_h": set(), "grid": set(), "names": set(),
                                 "units": set(), "levels": None})
            d["files"] += 1
            d["names"].add(v["name"])
            d["units"].add(v["units"])
            d["grid"].add(f"{r['lat']['n']}x{r['lon']['n']}")
            if "time" in r:
                y0, y1 = int(r["time"]["first"][:4]), int(r["time"]["last"][:4])
                d["years"].update(range(y0, y1 + 1))
                d["step_h"].add(r["time"].get("step_h", "one time"))
            if "levels" in r and k in UPPER:
                d["levels"] = r["levels"]["values"]
    return s


def print_summary(rows, log=print):
    bad = [r for r in rows if "error" in r]
    for r in bad[:5]:
        log(f"cannot read {r['path']}: {r['error']}")
    s = summary(rows)
    for k in C.UPPER + C.SURFACE + ["orog", "lsm"]:
        if k not in s:
            log(f"  {k:5s} NOT FOUND")
            continue
        d = s[k]
        ys = sorted(d["years"])
        span = f"{ys[0]}-{ys[-1]} ({len(ys)} years)" if ys else "no time"
        log(f"  {k:5s} {d['files']:5d} files, {span}, step {sorted(map(str, d['step_h']))} h, grid {sorted(d['grid'])},"
            f" names {sorted(d['names'])}, units {sorted(d['units'])}"
            + (f", levels {d['levels']}" if d["levels"] else ""))
    found = {r["path"] for r in rows if r["vars"]}
    other = [r["path"] for r in rows if r["path"] not in found and "error" not in r]
    if other:
        log(f"  {len(other)} files hold none of the variables, e.g. {other[:3]}")
    return s


# -------------------------------------------------------------------------------------------------------- reading
def _si(k, x, units):
    u = units.lower().replace(" ", "")
    if k == "z" and (u in ("m", "gpm", "metres", "meters", "m**1") or (u == "" and np.nanmax(x) < 6e4)):
        x = x * G0  # geopotential height -> geopotential
    elif k in ("sp", "msl") and (u in ("hpa", "mb", "mbar", "millibars") or np.nanmax(x) < 2000):
        x = x * 100.0
    elif k in ("t", "t2m") and (u in ("c", "degc", "°c", "celsius", "degreesc") or np.nanmax(x) < 150):
        x = x + 273.15
    elif k == "q" and (u in ("g/kg", "gkg-1", "gkg**-1") or np.nanmax(x) > 0.5):
        x = x / 1000.0
    elif k == "orog" and u in ("m", "metres", "meters"):
        x = x * G0
    elif k == "lsm" and np.nanmax(x) > 1.5:
        x = x / 100.0  # percent
    return x


class Source:
    """The files of one variable that cover a year, read a span of times at a time on the source grid."""

    def __init__(self, k, rows, y):
        self.k = k
        t0, t1 = np.datetime64(f"{y}-01-01T00"), np.datetime64(f"{y}-12-31T23:59")
        self.parts = []
        for r in rows:
            if k not in r["vars"] or "time" not in r:
                continue
            a, b = np.datetime64(r["time"]["first"]), np.datetime64(r["time"]["last"])
            if b < t0 or a > t1:
                continue
            self.parts.append(r)
        self.parts.sort(key=lambda r: r["time"]["first"])
        self._open, self.times = {}, []
        for i, r in enumerate(self.parts):
            ds = self._ds(i)
            t = np.atleast_1d(ds[r["time"]["dim"]].values).astype("datetime64[s]")
            for j, tt in enumerate(t):
                if t0 <= tt <= t1:
                    self.times.append((tt, i, j))
            if len(self.parts) > 64:  # many small files: do not keep them all open
                self._close(i)
        self.times.sort()

    def _ds(self, i):
        if i not in self._open:
            self._open[i] = _open(self.parts[i]["path"])
        return self._open[i]

    def _close(self, i):
        ds = self._open.pop(i, None)
        if ds is not None:
            ds.close()

    def read(self, entries):
        """entries: list of (time, part, index) -> (n, [levels,] H, W) float64, SI, lat S->N, lon 0..360."""
        out, by_part = [None] * len(entries), {}
        for n, (_, i, j) in enumerate(entries):
            by_part.setdefault(i, []).append((n, j))
        for i, nj in by_part.items():
            r = self.parts[i]
            v = r["vars"][self.k]
            da = self._ds(i)[v["name"]]
            tdim, lat, lon = r["time"]["dim"], r["lat"]["dim"], r["lon"]["dim"]
            if tdim not in da.dims:
                da = da.expand_dims(tdim)
            if self.k in UPPER:
                ldim = r["levels"]["dim"]
                lv = np.asarray(r["levels"]["values"], float)
                hpa = lv / 100.0 if (lv.max() > 2000 or r["levels"]["units"].lower() == "pa") else lv
                idx = [int(np.argmin(np.abs(hpa - p))) for p in C.LEVELS_HPA]
                miss = [p for p, ii in zip(C.LEVELS_HPA, idx) if abs(hpa[ii] - p) > 0.5]
                assert not miss, f"{r['path']}: levels {miss} hPa missing (has {sorted(hpa)})"
                da = da.isel({ldim: idx}).transpose(tdim, ldim, lat, lon)
            else:
                extra = [d for d in da.dims if d not in (tdim, lat, lon)]
                da = da.isel({d: 0 for d in extra}).transpose(tdim, lat, lon)
            js = [j for _, j in nj]
            x = np.asarray(da.isel({tdim: js}).values, np.float64)
            x = _si(self.k, x, v["units"])
            for (n, _), xx in zip(nj, x):
                out[n] = xx
            if len(self.parts) > 64:
                self._close(i)
        return np.stack(out)


def grid_of(rows, k):
    """Source latitudes (S->N) and longitudes (0..360) and how to put a field in that order."""
    r = next(r for r in rows if k in r["vars"])
    ds = _open(r["path"])
    lat, lon = np.asarray(ds[r["lat"]["dim"]].values, np.float64), np.asarray(ds[r["lon"]["dim"]].values, np.float64)
    ds.close()
    assert lat.ndim == 1 and lon.ndim == 1, "2D (curvilinear) coordinates: not a regular lat-lon grid"
    lon360 = np.mod(lon, 360.0)
    oy, ox = np.argsort(lat), np.argsort(lon360, kind="stable")
    return lat[oy], lon360[ox], oy, ox


def daily_entries(src, y, days, need_six):
    """For every day of the year: the four times 00/06/12/18 (or the one daily value), per variable."""
    nd = (dt.date(y, 12, 31) - dt.date(y, 1, 1)).days + 1
    if days:
        nd = min(nd, days)
    by_day = {}
    for tt, i, j in src.times:
        by_day.setdefault(str(tt)[:10], []).append((tt, i, j))
    dates = [str(np.datetime64(f"{y}-01-01") + np.timedelta64(d, "D")) for d in range(nd)]
    miss = [d for d in dates if d not in by_day]
    if miss:
        raise SystemExit(f"{src.k} {y}: {len(miss)} days missing, e.g. {miss[:5]}")
    hours = {str(tt)[11:13] for tt, _, _ in src.times[:48]}
    sub_daily = len(by_day[dates[0]]) > 1
    plan = []
    for d in dates:
        e = by_day[d]
        if sub_daily:
            four = [x for x in e if str(x[0])[11:13] in ("00", "06", "12", "18") and str(x[0])[14:16] == "00"]
            if len(four) != 4:
                raise SystemExit(f"{src.k} {d}: the times {[str(x[0])[11:16] for x in e]} do not hold 00/06/12/18 UTC")
            plan.append(sorted(four))
        else:
            if need_six:
                return None, hours
            plan.append(e[:1])
    return plan, ("sub-daily" if sub_daily else "daily")


# ---------------------------------------------------------------------------------------------------- one year
def convert_year(rows, y, out_dir, six, days=0, chunk_days=8, log=print):
    """Writes <y>.npy (and <y>_6h.npy if six); returns what it did."""
    files = {"daily": os.path.join(out_dir, f"{y}.npy")}
    if six:
        files["six"] = os.path.join(out_dir, f"{y}_6h.npy")
    files = {k: f for k, f in files.items() if not os.path.exists(f)}
    if not files:
        return {"year": y, "skipped": "exists"}
    srcs = {k: Source(k, rows, y) for k in C.UPPER + C.SURFACE}
    nope = [k for k, s in srcs.items() if not s.times]
    if nope:
        return {"year": y, "missing": nope}
    plans, kind = {}, set()
    for k, s in srcs.items():
        p, kd = daily_entries(s, y, days, "six" in files)
        if p is None:
            return {"year": y, "missing_six": True, "note": f"{k} has one value a day"}
        plans[k] = p
        kind.add(kd)
    assert len(kind) == 1, f"{y}: some variables are daily, some are not: {kind}"
    kind = kind.pop()
    slat, slon, oy, ox = grid_of(rows, "z")
    for k, s in srcs.items():
        for r in s.parts:
            assert (r["lat"]["n"], r["lon"]["n"]) == (len(slat), len(slon)), \
                f"{r['path']}: grid {r['lat']['n']}x{r['lon']['n']}, not {len(slat)}x{len(slon)} as z"
    rg = Regrid(slat, slon)
    chunk_days = max(1, chunk_days // (4 if kind == "sub-daily" else 1))  # 0.25 deg, four times: ~1 GB a variable
    H, W = len(rg.lat), len(rg.lon)
    nd, nt = len(plans["z"]), (4 if kind == "sub-daily" else 1)
    shape = {"daily": (nd, C.NCH, H, W), "six": (nd, 4, C.NCH, H, W)}
    mm = {k: np.lib.format.open_memmap(f + ".tmp.npy", mode="w+", dtype=np.float32, shape=shape[k])
          for k, f in files.items()}
    t0 = time.time()
    for d0 in range(0, nd, chunk_days):
        d1 = min(nd, d0 + chunk_days)
        x = np.empty((d1 - d0, nt, C.NCH, H, W), np.float32)
        for k, s in srcs.items():
            ent = [e for day in plans[k][d0:d1] for e in day]
            a = s.read(ent)  # (n, [lev,] h, w)
            a = a[..., oy, :][..., ox]
            a = rg(a).reshape((d1 - d0, nt) + a.shape[1:-2] + (H, W))
            if k in UPPER:
                x[:, :, C.lev(k)] = a
            else:
                x[:, :, C.IDX[k]] = a
        assert np.isfinite(x).all(), f"{y}: non-finite values in days {d0}-{d1}"
        if "six" in mm:
            mm["six"][d0:d1] = x
        if "daily" in mm:
            mm["daily"][d0:d1] = x.mean(1)
        log(f"{y}: {d1}/{nd} days ({time.time() - t0:.0f}s)")
    for k, f in files.items():
        mm[k].flush()
        del mm[k]
        os.replace(f + ".tmp.npy", f)
    return {"year": y, "times": kind, "wrote": [os.path.basename(f) for f in files.values()],
            "source_grid": f"{len(slat)}x{len(slon)}", "seconds": round(time.time() - t0)}


def _year_job(args):
    rows, y, out, six, days, chunk = args
    log = lambda s: print(s, flush=True)  # noqa: E731
    try:
        return convert_year(rows, y, out, six, days, chunk, log)
    except SystemExit as e:
        return {"year": y, "error": str(e)}


# --------------------------------------------------------------------------------------------------------- static
def write_static(rows, out_dir, log=print):
    st = os.path.join(out_dir, "static.npz")
    if os.path.exists(st):
        return "exists"
    lat, lon = target_grid()
    have = {k: next((r for r in rows if k in r["vars"]), None) for k in ("orog", "lsm")}
    if all(have.values()):
        f = {}
        for k, r in have.items():
            ds = _open(r["path"])
            da = ds[r["vars"][k]["name"]]
            extra = [d for d in da.dims if d not in (r["lat"]["dim"], r["lon"]["dim"])]
            a = np.asarray(da.isel({d: 0 for d in extra}).transpose(r["lat"]["dim"], r["lon"]["dim"]).values, np.float64)
            slat = np.asarray(ds[r["lat"]["dim"]].values, np.float64)
            slon = np.mod(np.asarray(ds[r["lon"]["dim"]].values, np.float64), 360)
            ds.close()
            oy, ox = np.argsort(slat), np.argsort(slon, kind="stable")
            f[k] = Regrid(slat[oy], slon[ox])(_si(k, a, r["vars"][k]["units"])[oy][:, ox])
        np.savez(st, lat=lat, lon=lon, orog=f["orog"], lsm=f["lsm"])
        return "local"
    log("orography / land-sea mask not in the local files: taking them from WeatherBench2 (two small fields)")
    ds = xr.open_zarr(WB2_1P5, storage_options={"client_kwargs": {"trust_env": True}}).sortby("latitude")
    keep = np.nonzero(np.abs(ds.latitude.values) < 89.9)[0]
    ds = ds.isel(latitude=keep)
    np.savez(st, lat=lat, lon=lon,
             orog=ds["geopotential_at_surface"].transpose("latitude", "longitude").values,
             lsm=ds["land_sea_mask"].transpose("latitude", "longitude").values)
    return "weatherbench2"


# ------------------------------------------------------------------------------------------------------- checking
def compare_wb2(out_dir, y, days, log=print):
    """RMSE of the written daily means against the WeatherBench2 1.5 deg archive (mean of its four times)."""
    ds = xr.open_zarr(WB2_1P5, storage_options={"client_kwargs": {"trust_env": True}}).sortby("latitude")
    ds = ds.isel(latitude=np.nonzero(np.abs(ds.latitude.values) < 89.9)[0])
    sel = ds.sel(time=slice(f"{y}-01-01", f"{y}-12-31T18")).isel(time=slice(0, 4 * days))
    mine = np.load(os.path.join(out_dir, f"{y}.npy"), mmap_mode="r")[:days]
    w = np.cos(np.deg2rad(target_grid()[0]))[:, None] * np.ones((1, 240))
    w /= w.sum()
    up = {"z": "geopotential", "q": "specific_humidity", "t": "temperature", "u": "u_component_of_wind",
          "v": "v_component_of_wind"}
    sf = {"t2m": "2m_temperature", "sp": "surface_pressure", "tcwv": "total_column_water_vapour",
          "msl": "mean_sea_level_pressure"}
    res = {}
    for ch in ["z500", "z850", "t850", "t200", "u850", "v500", "q700", "t2m", "msl", "sp", "tcwv"]:
        v, li = C.var_of(ch)
        name = up.get(v) or sf[v]
        da = sel[name] if li is None else sel[name].sel(level=C.LEVELS_HPA[li])
        ref = da.transpose("time", "latitude", "longitude").values.reshape(days, 4, 119, 240).mean(1)
        x = mine[:, C.IDX[ch]]
        rmse = float(np.sqrt((w * (x - ref) ** 2).sum((1, 2)).mean()))
        sd = float(np.sqrt((w * (ref - (w * ref).sum((1, 2), keepdims=True)) ** 2).sum((1, 2)).mean()))
        res[ch] = {"rmse": rmse, "rmse_over_spatial_std": rmse / sd}
        log(f"  {ch:5s} RMSE {rmse:.4g}  (spatial std {sd:.4g}, ratio {rmse / sd:.2e})")
    return res


# ----------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="the local ERA5 folder (searched recursively), or one .zarr store")
    ap.add_argument("--out", default="data/era5_1p5")
    ap.add_argument("--years", type=int, nargs="*", default=[])
    ap.add_argument("--six-years", type=int, nargs="*", default=[],
                    help="years that also need <year>_6h.npy (the four times of a day)")
    ap.add_argument("--inventory", action="store_true", help="only list what the folder holds")
    ap.add_argument("--rescan", action="store_true", help="read the file headers again (else the cached inventory)")
    ap.add_argument("--days", type=int, default=0, help="only the first days of every year (a quick check)")
    ap.add_argument("--chunk-days", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4, help="years converted at the same time")
    ap.add_argument("--compare-wb2", action="store_true",
                    help="after converting, compare the first days of the first year with the WeatherBench2 archive")
    ap.add_argument("--missing-out", default=None,
                    help="write the years whose daily means / four times could not be made here (for run.sh)")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)  # noqa: E731
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(a.out, "local_inventory.json")
    if a.rescan and os.path.exists(cache):
        os.remove(cache)
    rows = inventory(a.src, cache, log, workers=a.workers)
    log("found:")
    print_summary(rows, log)
    if a.inventory:
        log(f"inventory: {cache}")
        return
    log("static: " + write_static(rows, a.out, log))
    six = set(a.six_years)
    jobs = [(rows, y, a.out, y in six, a.days, a.chunk_days) for y in a.years]
    if a.workers > 1 and len(jobs) > 1:
        with get_context("spawn").Pool(min(a.workers, len(jobs))) as p:
            done = p.map(_year_job, jobs, chunksize=1)
    else:
        done = [_year_job(j) for j in jobs]
    need_daily = [d["year"] for d in done if "missing" in d or "error" in d]
    for d in done:
        if "missing" in d or "error" in d:
            log(f"{d['year']}: not made here: {d.get('missing') or d.get('error')}")
    six_left = [y for y in six if y in a.years and not os.path.exists(os.path.join(a.out, f"{y}_6h.npy"))]
    # a year that needs the four times but whose files hold one value a day: left whole to fetch_era5.py --both,
    # so that its daily means and its four times come from the same data (the local correction reads both)
    for d in done:
        if d.get("missing_six"):
            log(f"{d['year']}: {d['note']}: left to the download (daily means and four times together)")
            need_daily.append(d["year"])
    for d in done:
        log(f"  {d}")
    with open(os.path.join(a.out, "local_source.json"), "w") as f:
        json.dump({"src": a.src, "years": done,
                   "method": "first-order conservative (area-weighted overlap) onto the WB2 240x121 grid, poles left "
                             "out; daily mean = mean of 00/06/12/18 UTC where the files hold the times of a day"},
                  f, indent=1)
    if need_daily:
        log(f"NOT made here (daily means): {need_daily}")
    if six_left:
        log(f"NOT made here (four times, <year>_6h.npy): {sorted(six_left)}")
    if a.missing_out:
        with open(a.missing_out, "w") as f:
            f.write("daily " + " ".join(map(str, need_daily)) + "\n")
            f.write("six " + " ".join(map(str, sorted(six_left))) + "\n")
    if a.compare_wb2 and a.years:
        y = next((y for y in a.years if os.path.exists(os.path.join(a.out, f"{y}.npy"))), None)
        if y is not None:
            n = min(a.days or 5, 5)
            log(f"compare with WeatherBench2 1.5 deg, {y}, first {n} days:")
            try:
                res = compare_wb2(a.out, y, n, log)
                with open(os.path.join(a.out, "local_vs_wb2.json"), "w") as f:
                    json.dump({"year": y, "days": n, "channels": res}, f, indent=1)
            except Exception as e:  # noqa: BLE001
                log(f"  no comparison (WeatherBench2 not reachable?): {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
