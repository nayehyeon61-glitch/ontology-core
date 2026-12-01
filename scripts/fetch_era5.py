"""ERA5 daily means at 5.625 deg (64 x 32, no poles) from the public WeatherBench2 archive.

Daily mean = mean of 00/06/12/18 UTC, as in the earlier tendency-core experiments.
Writes data/era5_5p625/<year>.npy (days, 64 channels, 32 lat S->N, 64 lon) float32 and static.npz.

    python scripts/fetch_era5.py --years 2012 2013 2014 2015 2016 2017
    python scripts/fetch_era5.py --years 2012 2013 2014 2015 2016 2017 --six-hourly   # the four times kept apart
"""
import argparse
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ontocore import contract as C  # noqa: E402

URL = ("https://storage.googleapis.com/weatherbench2/datasets/era5/"
       "1959-2023_01_10-6h-64x32_equiangular_conservative.zarr")
UP = {"z": "geopotential", "q": "specific_humidity", "t": "temperature",
      "u": "u_component_of_wind", "v": "v_component_of_wind"}
SF = {"t2m": "2m_temperature", "sp": "surface_pressure", "tcwv": "total_column_water_vapour",
      "msl": "mean_sea_level_pressure"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", required=True)
    ap.add_argument("--out", default="data/era5_5p625")
    ap.add_argument("--six-hourly", action="store_true",
                    help="keep the four times of a day apart: <year>_6h.npy (days, 4, channels, lat, lon)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ds = xr.open_zarr(URL, storage_options={"client_kwargs": {"trust_env": True}})
    ds = ds.sortby("latitude")
    st = os.path.join(a.out, "static.npz")
    if not os.path.exists(st):
        np.savez(st, lat=ds.latitude.values, lon=ds.longitude.values,
                 orog=ds["geopotential_at_surface"].transpose("latitude", "longitude").values,
                 lsm=ds["land_sea_mask"].transpose("latitude", "longitude").values)
    for y in a.years:
        f = os.path.join(a.out, f"{y}_6h.npy" if a.six_hourly else f"{y}.npy")
        if os.path.exists(f):
            continue
        sel = ds.sel(time=slice(f"{y}-01-01", f"{y}-12-31T18"))
        nt = sel.sizes["time"]
        assert nt % 4 == 0
        out = np.empty((nt // 4, 4, C.NCH, 32, 64), np.float32)
        for v, name in UP.items():
            x = sel[name].sel(level=C.LEVELS_HPA).transpose("time", "level", "latitude", "longitude").values
            out[:, :, C.lev(v)] = x.reshape(nt // 4, 4, C.NLEV, 32, 64)
            print(y, v, flush=True)
        for v, name in SF.items():
            x = sel[name].transpose("time", "latitude", "longitude").values
            out[:, :, C.IDX[v]] = x.reshape(nt // 4, 4, 32, 64)
        if not a.six_hourly:
            out = out.mean(1)
        assert np.isfinite(out).all(), "non-finite values"
        np.save(f + ".tmp.npy", out)
        os.replace(f + ".tmp.npy", f)
        print(y, "done", out.shape, flush=True)


if __name__ == "__main__":
    main()
