"""ERA5 from the public WeatherBench2 archive, as daily means and as the four times of a day.

Daily mean = mean of 00/06/12/18 UTC, as in the earlier tendency-core experiments.
Writes <out>/<year>.npy (days, 64 channels, lat S->N, lon) float32, <out>/<year>_6h.npy (days, 4, 64, lat, lon)
and static.npz (lat, lon, orography as geopotential, land-sea mask).

Grids (--grid):
    5p625   64 x 32, no poles (the grid of v1.0)                               data/era5_5p625
    1p5     240 x 121 with poles; the two pole rows are left out: 240 x 119    data/era5_1p5

The year is read a few days at a time (--chunk-days) and written into a memory-mapped file, so a year at 1.5 deg
(2.7 GB of daily means, 10.7 GB with the four times) never sits in memory whole. --both writes the daily means and
the four times from one download.

    python scripts/fetch_era5.py --years 2012 2013 2014 2015 2016 2017
    python scripts/fetch_era5.py --years 2012 2013 2014 2015 2016 2017 --six-hourly   # the four times kept apart
    python scripts/fetch_era5.py --grid 1p5 --years $(seq 1980 2011) 2016 2017 --both
    python scripts/fetch_era5.py --grid 1p5 --years 2015 2016 2017 --both --days 30 --out data/era5_1p5_smoke
"""
import argparse
import os
import sys
import time

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ontocore import contract as C  # noqa: E402

BASE = "https://storage.googleapis.com/weatherbench2/datasets/era5/"
GRIDS = {"5p625": (BASE + "1959-2023_01_10-6h-64x32_equiangular_conservative.zarr", "data/era5_5p625"),
         "1p5": (BASE + "1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr", "data/era5_1p5")}
UP = {"z": "geopotential", "q": "specific_humidity", "t": "temperature",
      "u": "u_component_of_wind", "v": "v_component_of_wind"}
SF = {"t2m": "2m_temperature", "sp": "surface_pressure", "tcwv": "total_column_water_vapour",
      "msl": "mean_sea_level_pressure"}


def open_archive(grid):
    ds = xr.open_zarr(GRIDS[grid][0], storage_options={"client_kwargs": {"trust_env": True}})
    ds = ds.sortby("latitude")
    keep = np.abs(ds.latitude.values) < 89.9  # rows at a pole have no zonal direction: left out
    return ds.isel(latitude=np.nonzero(keep)[0]) if not keep.all() else ds


def read_chunk(sel, H, W):
    """(times, channels, H, W) float32 of a slice of the archive."""
    nt = sel.sizes["time"]
    out = np.empty((nt, C.NCH, H, W), np.float32)
    for v, name in UP.items():
        out[:, C.lev(v)] = sel[name].sel(level=C.LEVELS_HPA).transpose("time", "level", "latitude", "longitude").values
    for v, name in SF.items():
        out[:, C.IDX[v]] = sel[name].transpose("time", "latitude", "longitude").values
    return out


def fetch_year(ds, y, out_dir, daily, six, days=0, chunk_days=16, log=print):
    sel = ds.sel(time=slice(f"{y}-01-01", f"{y}-12-31T18"))
    if days:
        sel = sel.isel(time=slice(0, 4 * days))
    nt = sel.sizes["time"]
    assert nt % 4 == 0 and nt > 0, f"{y}: {nt} times, not whole days"
    nd, H, W = nt // 4, sel.sizes["latitude"], sel.sizes["longitude"]
    files = {}
    if daily:
        files["daily"] = (os.path.join(out_dir, f"{y}.npy"), (nd, C.NCH, H, W))
    if six:
        files["six"] = (os.path.join(out_dir, f"{y}_6h.npy"), (nd, 4, C.NCH, H, W))
    files = {k: v for k, v in files.items() if not os.path.exists(v[0])}
    if not files:
        return
    mm = {k: np.lib.format.open_memmap(f + ".tmp.npy", mode="w+", dtype=np.float32, shape=s)
          for k, (f, s) in files.items()}
    t0 = time.time()
    for d0 in range(0, nd, chunk_days):
        d1 = min(nd, d0 + chunk_days)
        x = read_chunk(sel.isel(time=slice(4 * d0, 4 * d1)), H, W).reshape(d1 - d0, 4, C.NCH, H, W)
        assert np.isfinite(x).all(), f"{y}: non-finite values in days {d0}-{d1}"
        if "six" in mm:
            mm["six"][d0:d1] = x
        if "daily" in mm:
            mm["daily"][d0:d1] = x.mean(1)
        log(f"{y}: {d1}/{nd} days ({time.time() - t0:.0f}s)")
    for k, (f, _) in files.items():
        mm[k].flush()
        del mm[k]
        os.replace(f + ".tmp.npy", f)
    log(f"{y} done: " + ", ".join(os.path.basename(f) for f, _ in files.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--grid", default="5p625", choices=sorted(GRIDS))
    ap.add_argument("--out", default=None, help="default: data/era5_<grid>")
    ap.add_argument("--six-hourly", action="store_true",
                    help="only the four times of a day apart: <year>_6h.npy (days, 4, channels, lat, lon)")
    ap.add_argument("--both", action="store_true", help="the daily means and the four times from one download")
    ap.add_argument("--days", type=int, default=0, help="only the first days of every year (a quick check)")
    ap.add_argument("--chunk-days", type=int, default=16)
    a = ap.parse_args()
    out = a.out or GRIDS[a.grid][1]
    os.makedirs(out, exist_ok=True)
    st = os.path.join(out, "static.npz")
    want = [f"{y}.npy" for y in a.years if a.both or not a.six_hourly] + \
        [f"{y}_6h.npy" for y in a.years if a.both or a.six_hourly]
    if os.path.exists(st) and all(os.path.exists(os.path.join(out, f)) for f in want):
        print(f"all {len(want)} files already in {out} (e.g. made by era5_from_local.py): nothing to download")
        return
    ds = open_archive(a.grid)
    if not os.path.exists(st):
        np.savez(st, lat=ds.latitude.values, lon=ds.longitude.values,
                 orog=ds["geopotential_at_surface"].transpose("latitude", "longitude").values,
                 lsm=ds["land_sea_mask"].transpose("latitude", "longitude").values)
    log = lambda s: print(s, flush=True)  # noqa: E731
    for y in a.years:
        fetch_year(ds, y, out, daily=a.both or not a.six_hourly, six=a.both or a.six_hourly, days=a.days,
                   chunk_days=a.chunk_days, log=log)


if __name__ == "__main__":
    main()
