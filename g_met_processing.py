#!/usr/bin/env python3
"""Gault meteorological statistics in 8-minute bins (set FREQ for another bin length).

Output (Met_Gault.nc) is an xarray Dataset with dims (site, time, met_var), where site has the single value
"Gault" so it can be concatenated with other sites later (xr.concat([...], dim="site")):
    binned_mean, binned_std, n_samples, alpha (= std / sqrt(count)), relative_alpha (= alpha / mean)
(The names avoid `mean`, `std` and `count`, which are xarray Dataset methods and would shadow them.)
Times are left-edge labelled (the bin [t, t+8 min) is stamped t), tz-naive UTC, on the same
midnight-anchored lattice as the AERI and ceilometer bins.

The Burnside processing and the Burnside - Gault difference are separate scripts; they can reuse
`binned_stats`, `to_dataset` and `relative_alpha` from here.

Requires: numpy, pandas, xarray, netCDF4 (plus aeri_utils.py and aeri_config.py alongside).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aeri_config import names_and_aesthetics
from aeri_utils import get_q_from_alt_rh_t

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
GAULT_DIR = Path(r"/Volumes/Luke Martin's Hard Drive/gault_met_data")
DIR_SAVE = Path(".")
OUT_NAME = "met_gault.nc"
SITE = "Gault"

FREQ = "60min"                  # bin length; "8min" matches the AERI and ceilometer bins
ALTITUDE_M = 132              # FILL IN: Gault altitude in metres (needed for specific humidity)

TEMP_UNITS = "C"               # units of the logger's temperature columns: "C" or "K"
LOGGER_TO_UTC = pd.Timedelta(hours=0)   # ADD this to logger timestamps to get UTC (MATLAB version assumed 0)
TEMP_COLS = slice(14, 22)      # 0-based positions of the 8 temperature levels (MATLAB 15:22)
RH_COLS = slice(22, 30)        # 0-based positions of the 8 RH levels          (MATLAB 23:30)

# Screening, applied in the logger's raw units, exactly as in the MATLAB script.
# CHECK: if TEMP_UNITS is "C", a 10 minimum removes every sample below 10 degC.
TEMP_MIN_RAW = 10.0
RH_MIN = 10.0

cfg = names_and_aesthetics(apply_plot_defaults=False)
MET_VARS = list(cfg.met_var_titles)            # Wind, WindMax, WindDir, WindDirSD, MeanTemp, MeanRH
ALL_VARS = MET_VARS + ["MeanSH"]


# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------
def read_gault_met(path: Path) -> pd.DataFrame:
    """Read one logger .dat file into a DataFrame indexed by TIMESTAMP.

    Handles plain CSV with one header row, and Campbell TOA5 (4 header lines, of which
    the 1st is metadata and the 3rd/4th hold units/processing).
    """
    with open(path, "r", errors="replace") as fh:
        first = fh.readline()
    skip = [0, 2, 3] if "TOA5" in first[:8] else None
    df = pd.read_csv(path, skiprows=skip, na_values=["NAN"], low_memory=False)
    df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"], errors="coerce")
    return df.dropna(subset=["TIMESTAMP"]).set_index("TIMESTAMP").sort_index()


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def level_means(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce one file to the six variables, averaging over the measurement heights."""
    # skipna=False: if any level is missing the mean is NaN (as in MATLAB), rather than a
    # mean of the remaining heights that would be biased by the vertical gradient.
    temp = df.iloc[:, TEMP_COLS].apply(pd.to_numeric, errors="coerce").mean(axis=1, skipna=False)
    rh = df.iloc[:, RH_COLS].apply(pd.to_numeric, errors="coerce").mean(axis=1, skipna=False)
    return pd.DataFrame({
        "Wind": _num(df["WS_ms"]),
        "WindMax": _num(df["WS_ms_Max"]),
        "WindDir": _num(df["Mean_WindDir"]),
        "WindDirSD": _num(df["WindDir_SD"]),
        "MeanTemp": temp,
        "MeanRH": rh,
    })


def load_site_raw(paths, reader) -> pd.DataFrame:
    """Read all files, concatenate, then screen. Statistics are computed once afterwards,
    so a bin that spans two files is not split into two partial rows."""
    parts = []
    for p in paths:
        try:
            parts.append(reader(p))
        except Exception as exc:
            warnings.warn(f"Skipped {p}: {exc}")
    if not parts:
        raise RuntimeError("No files could be read")
    raw = pd.concat(parts).sort_index()
    raw = raw[~raw.index.duplicated(keep="first")]           # overlapping files
    raw.index = raw.index + LOGGER_TO_UTC

    # Screen unphysical values. (The MATLAB version screened every file except the first, and
    # wrote the RH screen to a non-existent MeanSH column instead of MeanRH.)
    raw.loc[raw["MeanTemp"] < TEMP_MIN_RAW, "MeanTemp"] = np.nan
    raw.loc[raw["MeanRH"] < RH_MIN, "MeanRH"] = np.nan
    return raw


# ----------------------------------------------------------------------------
# Binned statistics
# ----------------------------------------------------------------------------
def _q(alt, rh, t_c):
    return get_q_from_alt_rh_t(alt, rh, t_c)


def propagate_q(alt, t_c, rh, s_t, s_rh):
    """Uncertainty in specific humidity (g/kg) from uncertainties in T and RH.

    First-order propagation with numerical derivatives; assumes the T and RH errors are
    independent. (They are usually anticorrelated, so this tends to overestimate.)
    """
    dT, dRH = 0.01, 0.01
    dq_dT = (_q(alt, rh, t_c + dT) - _q(alt, rh, t_c - dT)) / (2 * dT)
    dq_dRH = (_q(alt, rh + dRH, t_c) - _q(alt, rh - dRH, t_c)) / (2 * dRH)
    return np.sqrt((dq_dT * np.asarray(s_t)) ** 2 + (dq_dRH * np.asarray(s_rh)) ** 2)


def binned_stats(raw: pd.DataFrame, altitude_m, temp_units="C", freq=FREQ) -> dict:
    """Mean, std, count and alpha (std/sqrt(count)) per bin for the met variables plus MeanSH."""
    if altitude_m is None:
        raise ValueError("Altitude is needed for specific humidity: set ALTITUDE_M.")

    # origin="epoch" anchors the bins at midnight UTC (1970-01-01 00:00), so 8-minute bins fall on the same
    # lattice as the AERI and ceilometer bins whatever time the first sample was taken.
    r = raw.resample(freq, origin="epoch")
    mean, std, count = r.mean(), r.std(), r.count()          # std uses N-1, NaNs skipped

    # Wind direction is circular: 359 deg and 1 deg must average to 0 deg, not 180 deg.
    rad = np.deg2rad(raw["WindDir"])
    ms = np.sin(rad).resample(freq, origin="epoch").mean()
    mc = np.cos(rad).resample(freq, origin="epoch").mean()
    R = np.hypot(ms, mc)                                      # mean resultant length, 0..1
    with np.errstate(divide="ignore", invalid="ignore"):
        mean["WindDir"] = np.rad2deg(np.arctan2(ms, mc)) % 360
        std["WindDir"] = np.rad2deg(np.sqrt(-2.0 * np.log(R)))   # circular standard deviation

    # alpha = standard error of the bin mean. N is the number of valid samples in the bin.
    # (The MATLAB version multiplied the count by height(TT), the number of rows in the file.)
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = std / np.sqrt(count.where(count > 0))

    # Specific humidity from the bin-mean T and RH, with propagated spread and uncertainty
    t_c = mean["MeanTemp"] - 273.15 if temp_units == "K" else mean["MeanTemp"]
    rh = mean["MeanRH"]
    mean["MeanSH"] = _q(altitude_m, rh.to_numpy(), t_c.to_numpy())
    std["MeanSH"] = propagate_q(altitude_m, t_c.to_numpy(), rh.to_numpy(),
                                std["MeanTemp"], std["MeanRH"])
    alpha["MeanSH"] = propagate_q(altitude_m, t_c.to_numpy(), rh.to_numpy(),
                                  alpha["MeanTemp"], alpha["MeanRH"])
    count["MeanSH"] = np.minimum(count["MeanTemp"], count["MeanRH"])

    return {k: v[ALL_VARS] for k, v in
            {"mean": mean, "std": std, "count": count, "alpha": alpha}.items()}


def relative_alpha(stats: dict) -> pd.DataFrame:
    """alpha / mean. Not meaningful for temperature in degC or for wind direction."""
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = stats["alpha"] / stats["mean"]
    return rel.replace([np.inf, -np.inf], np.nan)


# ----------------------------------------------------------------------------
# Assemble and save
# ----------------------------------------------------------------------------
def to_dataset(stats_by_site: dict) -> xr.Dataset:
    """{site: stats} -> Dataset with dims (site, time, met_var). Works for one site or several."""
    sites = list(stats_by_site)
    names = {"mean": "binned_mean", "std": "binned_std", "count": "n_samples",
             "alpha": "alpha", "relative_alpha": "relative_alpha"}
    out = {}
    for name, out_name in names.items():
        arrays = []
        for s in sites:
            df = relative_alpha(stats_by_site[s]) if name == "relative_alpha" else stats_by_site[s][name]
            arrays.append(xr.DataArray(df.to_numpy(float), dims=("time", "met_var"),
                                       coords={"time": df.index.to_numpy(), "met_var": list(df.columns)}))
        out[out_name] = xr.concat(arrays, dim=pd.Index(sites, name="site"), join="outer")
    ds = xr.Dataset(out)
    ds.attrs["description"] = ("Meteorological statistics in left-edge time bins (UTC), midnight-anchored. "
                               "alpha = std/sqrt(count).")
    return ds


def main(paths, gault_dir=None, dir_save=None, altitude_m=None) -> xr.Dataset:
    """Run the whole step. Arguments override GAULT_DIR / DIR_SAVE / ALTITUDE_M."""
    gault_dir = GAULT_DIR if gault_dir is None else Path(gault_dir)
    dir_save = DIR_SAVE if dir_save is None else Path(dir_save)
    altitude_m = ALTITUDE_M if altitude_m is None else altitude_m

    #paths = sorted(gault_dir.rglob("*.dat"))
    #if not paths:
    #    raise FileNotFoundError(f"No .dat files found in {gault_dir}")
    raw = load_site_raw(paths, lambda p: level_means(read_gault_met(p)))
    stats = binned_stats(raw, altitude_m, TEMP_UNITS)

    ds = to_dataset({SITE: stats})
    dir_save.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(dir_save / OUT_NAME)
    return ds


if __name__ == "__main__":
    main()
