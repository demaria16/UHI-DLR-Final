#!/usr/bin/env python3
"""
Convert one or more weather-station CSV files into a single NetCDF file laid
out like the other met-statistics files (dims: site, time, met_var).

Usage:
    python csv_to_netcdf.py file1.csv file2.csv ... -o output.nc --hourly
    python csv_to_netcdf.py data/*.csv -o output.nc --hourly --hourly-closed left
    python csv_to_netcdf.py data/*.csv -o output.nc --hourly --alpha-mode quadrature
    python csv_to_netcdf.py data/*.csv -o output.nc --hourly --pool-by year
    python csv_to_netcdf.py data/*.csv -o output.nc --no-qc

From Python:
    import csv_to_netcdf as uqam
    ds = uqam.main(paths, output="output.nc")      # paths: one path or a list
    ds = uqam.main(paths)                           # no output file, just returns the Dataset

Processing order:
    read + concatenate -> sort/de-duplicate -> QC -> fill 30-min gaps
    -> add specific humidity -> hourly statistics -> uncertainty (alpha)

Output variables, each (site, time, met_var):
    binned_mean, binned_std, n_samples, alpha, relative_alpha
    pooled_sigma (extra), dims (pool_group, met_var)

Uncertainty (alpha):
    pooled     : alpha = sigma_pooled / sqrt(n)
    quadrature : alpha = sqrt(sensor^2 + (sigma_pooled / sqrt(n))^2)
    where sigma_pooled is the typical within-hour standard deviation, pooled
    over all hours in the same calendar month (default), year, or the whole
    record. Rain is a sum, so its alpha is sigma_pooled * sqrt(n) instead.

Requires: pandas, numpy, xarray, netCDF4 (or scipy)
"""
import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr

BASE_FREQ = "30min"
SITE = "UQAM"

# CSV column -> (internal name, units, long_name, valid_min, valid_max)
VARIABLES = {
    "TBRG_Rain_mm":         ("rain_mm",        "mm",      "Tipping bucket rain gauge, rainfall per interval", 0, 100),
    "HMP_AirTemp":          ("air_temp",       "degC",    "Air temperature (HMP probe)",                      -50, 50),
    "HMP_RH":               ("rh",             "percent", "Relative humidity (HMP probe)",                    0, 100),
    "RM_WindSpeed_avg":     ("wind_speed_avg", "m s-1",   "Average wind speed",                               0, 75),
    "RM_WindDir_avg":       ("wind_dir_avg",   "degree",  "Average wind direction",                           0, 360),
    "RM_WindDir_SD":        ("wind_dir_sd",    "degree",  "Standard deviation of wind direction",             0, 180),
    "Baro_Press_corrected": ("pressure",       "hPa",     "Barometric pressure (corrected)",                  800, 1100),
}

# Internal column -> met_var label. The ORDER here is the order of the met_var axis.
# wind_max has no CSV source (stays NaN); specific_humidity is computed below.
COL_TO_MET = {
    "wind_speed_avg":    "Wind",
    "wind_max":          "WindMax",
    "wind_dir_avg":      "WindDir",
    "wind_dir_sd":       "WindDirSD",
    "air_temp":          "MeanTemp",
    "rh":                "MeanRH",
    "specific_humidity": "MeanSH",
    "rain_mm":           "Rain",
    "pressure":          "Pressure",
}
COLS = list(COL_TO_MET)

# Sensor accuracy used ONLY by --alpha-mode quadrature.
# !!! PLACEHOLDER VALUES: replace with the specs of your own instruments. !!!
# Units are the same as each variable. MeanSH is propagated from air_temp, rh
# and pressure, so it needs no entry here.
SENSOR_ACCURACY = {
    "wind_speed_avg": 0.3,   # m/s
    "wind_max":       0.3,   # m/s
    "wind_dir_avg":   3.0,   # degrees
    "wind_dir_sd":    0.0,   # derived statistic, no separate sensor accuracy
    "air_temp":       0.2,   # degC
    "rh":             1.0,   # percent
    "rain_mm":        0.2,   # mm (one tip)
    "pressure":       0.3,   # hPa
}


# ----------------------------------------------------------------------------
# Reading, QC, gap filling (unchanged from the original script)
# ----------------------------------------------------------------------------
def read_files(paths):
    """Read and concatenate all input CSVs into one DataFrame indexed by time."""
    frames = []
    for p in paths:
        d = pd.read_csv(p, na_values=["NAN", "NaN", "nan"])
        d["Timestamp"] = pd.to_datetime(d["Timestamp"])
        d = d[["Timestamp"] + list(VARIABLES)]
        print(f"Read {p}: {len(d)} rows, {d['Timestamp'].min()} to {d['Timestamp'].max()}")
        frames.append(d)

    df = pd.concat(frames, ignore_index=True)
    n_in = len(df)
    df = df.sort_values("Timestamp", kind="stable").drop_duplicates("Timestamp", keep="first")
    if len(df) < n_in:
        print(f"Dropped {n_in - len(df)} duplicate timestamps (first occurrence kept)")

    df = df.set_index("Timestamp")
    df.index.name = "time"
    df = df.rename(columns={k: v[0] for k, v in VARIABLES.items()})
    return df


def apply_qc(df):
    """Set out-of-range / no-data values to NaN."""
    n_before = df.notna().sum()

    for _, (name, _, _, vmin, vmax) in VARIABLES.items():
        bad = (df[name] < vmin) | (df[name] > vmax)
        df.loc[bad, name] = np.nan

    # Logger writes dir = 0 and SD = 0 when the sonic returns no data
    no_data = (df["wind_dir_avg"] == 0) & (df["wind_dir_sd"] == 0)
    df.loc[no_data, ["wind_dir_avg", "wind_dir_sd"]] = np.nan

    n_masked = n_before - df.notna().sum()
    print("Values masked by QC:")
    for col, n in n_masked.items():
        if n:
            print(f"  {col:16s} {n}")
    return df


def fill_gaps(df):
    """Reindex onto a regular 30-minute grid; missing times become NaN rows."""
    off_grid = (df.index != df.index.round(BASE_FREQ)).sum()
    if off_grid:
        print(f"Rounded {off_grid} off-grid timestamps to nearest {BASE_FREQ}")
        df.index = df.index.round(BASE_FREQ)
        df = df[~df.index.duplicated(keep="first")]

    full = pd.date_range(df.index.min(), df.index.max(), freq=BASE_FREQ, name="time")
    n_added = len(full) - len(df)
    print(f"Filled {n_added} missing {BASE_FREQ} time steps with NaN")
    return df.reindex(full)


# ----------------------------------------------------------------------------
# Derived quantities
# ----------------------------------------------------------------------------
def sat_vap_from_temp(t_celsius, over_ice_below_zero=True):
    """Saturation vapour pressure in Pa (not kPa) from temperature in deg C (Huang 2018).

    Above 0 C: over liquid water. At or below 0 C: over ice (set
    over_ice_below_zero=False to use the liquid-water formula everywhere,
    which is what the MATLAB version did).
    """
    t = np.asarray(t_celsius, float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        liquid = np.exp(34.494 - 4924.99 / (t + 237.1)) / (t + 105.0) ** 1.57
        if not over_ice_below_zero:
            return liquid
        ice = np.exp(43.494 - 6545.8 / (t + 278.0)) / (t + 868.0) ** 2
    return np.where(t > 0, liquid, ice)


def spec_humid_from_vap(avp, p):
    """Specific humidity in g/kg from actual vapour pressure and pressure (both Pa)."""
    c1 = 0.622
    return (avp * c1) / (p - (1.0 - c1) * avp) * 1000.0


def pressure_from_alt(alt):
    """Pressure in Pa from altitude in m (isothermal atmosphere, scale height 8500 m)."""
    return 101325.0 * np.exp(-np.asarray(alt, float) / 8500.0)


def avp_from_rh(rh, svp):
    """Actual vapour pressure (Pa) from relative humidity (%) and saturation vapour pressure (Pa)."""
    return np.asarray(rh, float) * np.asarray(svp, float) / 100.0


def get_q_from_alt_rh_t(alt, rh, t_celsius):
    """Specific humidity (g/kg) from altitude (m), RH (%) and temperature (deg C)."""
    p = pressure_from_alt(alt)
    svp = sat_vap_from_temp(t_celsius)
    avp = avp_from_rh(rh, svp)
    return spec_humid_from_vap(avp, p)


def specific_humidity(t, rh, p_hpa):
    """Specific humidity (g/kg) from temperature (degC), RH (%) and the MEASURED
    station pressure (hPa), using the functions above.

    Same chain as get_q_from_alt_rh_t, but with the barometer pressure
    (converted hPa -> Pa) instead of a pressure estimated from altitude.
    """
    avp = avp_from_rh(rh, sat_vap_from_temp(t))
    return spec_humid_from_vap(avp, np.asarray(p_hpa, float) * 100.0)


def add_derived(df):
    """Add the columns that don't come straight from the CSV."""
    df["specific_humidity"] = specific_humidity(df["air_temp"], df["rh"], df["pressure"])
    df["wind_max"] = np.nan   # no gust column in the CSVs
    return df


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def hourly_stats(df, closed):
    """Hourly mean, within-hour variance and sample count from 30-min data.

    Bins are labelled by their LEFT edge (HH:00), midnight-anchored.
    closed='right': stamp HH:00 is the END of its interval -> hour HH:00 holds the
                    stamps (HH:00, HH+1:00]  (default)
    closed='left' : stamp HH:00 is the START of its interval -> [HH:00, HH+1:00)

    An hour needs BOTH half-hour values; otherwise mean and variance are NaN.
    n is the number of valid half-hour values actually found (0, 1 or 2).
    """
    kw = dict(closed=closed, label="left", origin="start_day")
    g = df[COLS].resample("1h", **kw)
    n = g.count()
    mean = g.mean()
    var = g.var()                          # ddof=1: (a - b)^2 / 2 for two values

    # Wind direction: vector (circular) mean of the half-hour directions
    rad = np.deg2rad(df["wind_dir_avg"])
    sc = pd.DataFrame({"s": np.sin(rad), "c": np.cos(rad)}).resample("1h", **kw).mean()
    mean["wind_dir_avg"] = (np.rad2deg(np.arctan2(sc["s"], sc["c"])) % 360).where(sc["s"].notna())

    # Wind direction spread: use the instrument's own SD (RMS of the two records)
    sd2 = (df["wind_dir_sd"] ** 2).resample("1h", **kw).mean()
    var["wind_dir_avg"] = sd2.where(n["wind_dir_sd"] >= 2)

    # Rain: hourly TOTAL (sum of the two half-hour amounts)
    mean["rain_mm"] = df["rain_mm"].resample("1h", **kw).sum(min_count=1)

    # Hours with only one half-hour value are NaN
    full = n >= 2
    return mean.where(full), var.where(full), n


def native_stats(df):
    """No hourly averaging: keep the 30-min values (n = 1 where valid)."""
    mean = df[COLS].copy()
    n = df[COLS].notna().astype(float)
    std = pd.DataFrame(np.nan, index=df.index, columns=COLS)   # one value -> no SD
    std["wind_dir_avg"] = df["wind_dir_sd"]                     # instrument SD
    return mean, std, n


def pool_key(index, pool):
    """Group label for each timestamp: calendar month, year, or one group."""
    if pool == "month":
        return index.month.to_numpy()
    if pool == "year":
        return index.year.to_numpy()
    return np.zeros(len(index), dtype=int)


def pooled_sigma(var_hourly, pool):
    """Typical within-hour std per group: sqrt of the mean within-hour variance."""
    sigma = np.sqrt(var_hourly.groupby(pool_key(var_hourly.index, pool)).mean())
    sigma.index.name = "pool_group"
    return sigma.dropna(how="all")   # drop groups with no complete hours


def sensor_sh_uncertainty(t, rh, p):
    """Sensor-driven uncertainty of specific humidity, by perturbing each input."""
    q0 = specific_humidity(t, rh, p)
    dq_t = specific_humidity(t + SENSOR_ACCURACY["air_temp"], rh, p) - q0
    dq_rh = specific_humidity(t, rh + SENSOR_ACCURACY["rh"], p) - q0
    dq_p = specific_humidity(t, rh, p + SENSOR_ACCURACY["pressure"]) - q0
    return np.sqrt(dq_t ** 2 + dq_rh ** 2 + dq_p ** 2)


def compute_alpha(mean, n, sigma, mode, pool):
    """Uncertainty of each binned mean (see module docstring)."""
    # Look up the pooled sigma for each output time step
    sig = sigma.reindex(pool_key(mean.index, pool)).set_axis(mean.index)
    n_eff = n.where(mean.notna())

    alpha = sig / np.sqrt(n_eff)                    # standard error of the mean
    alpha["rain_mm"] = sig["rain_mm"] * np.sqrt(n_eff["rain_mm"])   # error of a sum

    if mode == "quadrature":
        sens = pd.DataFrame({c: SENSOR_ACCURACY.get(c, 0.0) for c in COLS}, index=mean.index)
        sens["specific_humidity"] = sensor_sh_uncertainty(
            mean["air_temp"], mean["rh"], mean["pressure"])
        alpha = np.sqrt(sens ** 2 + alpha ** 2)

    return alpha.where(mean.notna())


# ----------------------------------------------------------------------------
def main(paths, output=None, no_qc=False, hourly=True, hourly_closed="right",
         alpha_mode="pooled", pool_by="month"):
    """Build the met-statistics Dataset from one or more weather-station CSVs.

    Parameters (same options as the command line)
    ----------
    paths : a single path or a list/tuple/generator of paths to the CSV files
    output : path of the .nc file to write. If None, nothing is written and the
        Dataset is just returned.
    no_qc : skip the range-check QC
    hourly : retime to hourly, left-edge labels (default True here; the command
        line needs --hourly). False keeps the 30-min values with n_samples = 1.
    hourly_closed : "right" (stamps mark the END of the interval) or "left"
    alpha_mode : "pooled" or "quadrature"
    pool_by : "month", "year" or "all"

    Returns
    -------
    xarray.Dataset

    Example
    -------
        import csv_to_netcdf as uqam
        ds = uqam.main(paths, output="uqam_met.nc")
    """
    # Accept one path or many
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    paths = [str(p) for p in paths]
    if not paths:
        raise ValueError("No input files given.")
    if hourly_closed not in ("right", "left"):
        raise ValueError("hourly_closed must be 'right' or 'left'")
    if alpha_mode not in ("pooled", "quadrature"):
        raise ValueError("alpha_mode must be 'pooled' or 'quadrature'")
    if pool_by not in ("month", "year", "all"):
        raise ValueError("pool_by must be 'month', 'year' or 'all'")

    df = read_files(paths)
    if not no_qc:
        df = apply_qc(df)
    df = fill_gaps(df)
    df = add_derived(df)

    # Pooled sigma always comes from the hourly pairs of half-hour values
    mean_h, var_h, n_h = hourly_stats(df, hourly_closed)
    sigma = pooled_sigma(var_h, pool_by)
    print(f"\nPooled within-hour sigma by {pool_by} "
          f"({int((n_h['air_temp'] >= 2).sum())} complete hours):")
    print(sigma.rename(columns=COL_TO_MET).round(3).to_string())

    if hourly:
        mean, n = mean_h, n_h
        std = np.sqrt(var_h)
        print(f"\nHourly ({hourly_closed}-closed, left-edge labels): {len(mean)} time steps")
    else:
        print("\nNOTE: --hourly not given; keeping 30-min values (n_samples = 1).")
        mean, std, n = native_stats(df)

    if alpha_mode == "quadrature":
        print("NOTE: quadrature mode uses the PLACEHOLDER SENSOR_ACCURACY values; "
              "edit them for your instruments.")
    alpha = compute_alpha(mean, n, sigma, alpha_mode, pool_by)
    rel = (alpha / mean.abs()).where(mean != 0)

    # --- Build Dataset (same layout as the reference files) -----------------
    def arr(d):
        return d[COLS].to_numpy(dtype="float64")[np.newaxis, :, :]   # (site, time, met_var)

    dims = ("site", "time", "met_var")
    ds = xr.Dataset(
        {
            "binned_mean": (dims, arr(mean), {"long_name": "Mean of the valid samples in each time bin"}),
            "binned_std": (dims, arr(std), {"long_name": "Standard deviation of the samples in each bin"}),
            "n_samples": (dims, arr(n), {"long_name": "Number of valid half-hour records in each bin"}),
            "alpha": (dims, arr(alpha), {"long_name": "Uncertainty of binned_mean"}),
            "relative_alpha": (dims, arr(rel), {"long_name": "alpha / |binned_mean|"}),
            "pooled_sigma": (("pool_group", "met_var"),
                             sigma[COLS].to_numpy(dtype="float64"),
                             {"long_name": f"Within-hour sigma pooled by {pool_by}"}),
        },
        coords={
            "time": mean.index.values.astype("datetime64[us]"),
            "met_var": np.array(list(COL_TO_MET.values())),
            "site": np.array([SITE]),
            "pool_group": sigma.index.to_numpy(),
        },
    )
    ds["time"].attrs["long_name"] = "Left edge of time bin"
    ds["met_var"].attrs["units_note"] = (
        "Wind m/s, WindDir deg, WindDirSD deg, MeanTemp degC, MeanRH %, "
        "MeanSH g/kg, Rain mm (hourly total), Pressure hPa. WindMax is NaN (no gust data).")
    ds.attrs.update(
        description=("Meteorological statistics in left-edge time bins, midnight-anchored. "
                     "alpha = sigma_pooled/sqrt(n) (pooled mode) or "
                     "sqrt(sensor^2 + (sigma_pooled/sqrt(n))^2) (quadrature mode); "
                     "Rain alpha = sigma_pooled*sqrt(n) because it is a sum. "
                     "WindDir binned_std is the instrument's own direction SD."),
        source=", ".join(paths),
        history=f"Created {pd.Timestamp.now():%Y-%m-%d %H:%M} by csv_to_netcdf.py",
        qc_applied="none" if no_qc else "range checks + sonic no-data masking",
        time_resolution="1 hour (left-edge labels)" if hourly else "30 minutes",
        alpha_mode=alpha_mode,
        pool_by=pool_by,
        hourly_closed=hourly_closed,
    )

    encoding = {v: {"_FillValue": np.float64(np.nan), "zlib": True, "complevel": 4}
                for v in ["binned_mean", "binned_std", "n_samples", "alpha",
                          "relative_alpha", "pooled_sigma"]}
    encoding["time"] = {"units": "seconds since 1970-01-01 00:00:00",
                        "calendar": "proleptic_gregorian", "dtype": "float64"}

    if output is None:
        print(f"\nBuilt dataset in memory: {ds.sizes['time']} time steps (not written; pass output=...)")
        return ds

    try:
        ds.to_netcdf(output, encoding=encoding)
    except (ValueError, ImportError):
        # netCDF4 not installed: fall back to scipy (no compression)
        for v in encoding:
            encoding[v].pop("zlib", None)
            encoding[v].pop("complevel", None)
        ds.to_netcdf(output, engine="scipy", encoding=encoding)

    print(f"\nWrote {output}: {ds.sizes['time']} time steps, "
          f"{ds.time.values[0]} to {ds.time.values[-1]}")
    return ds


def cli():
    """Command-line entry point (parses arguments, then calls main())."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="One or more input CSV files")
    ap.add_argument("-o", "--output", required=True, help="Output .nc file")
    ap.add_argument("--no-qc", action="store_true",
                    help="Skip range-check QC (otherwise out-of-range values -> NaN)")
    ap.add_argument("--hourly", action="store_true",
                    help="Retime to hourly values (left-edge labels, midnight-anchored). "
                         "Without it the 30-min values are kept with n_samples = 1.")
    ap.add_argument("--hourly-closed", choices=["right", "left"], default="right",
                    help="Which side of the hour the 30-min records belong to "
                         "(default: right = timestamps mark the END of the interval)")
    ap.add_argument("--alpha-mode", choices=["pooled", "quadrature"], default="pooled",
                    help="pooled: sigma_pooled/sqrt(n). quadrature: also adds sensor "
                         "accuracy (SENSOR_ACCURACY placeholders, edit them first)")
    ap.add_argument("--pool-by", choices=["month", "year", "all"], default="month",
                    help="Group over which within-hour variability is pooled "
                         "(default: calendar month across all years)")
    args = ap.parse_args()
    main(args.inputs, output=args.output, no_qc=args.no_qc, hourly=args.hourly,
         hourly_closed=args.hourly_closed, alpha_mode=args.alpha_mode,
         pool_by=args.pool_by)


if __name__ == "__main__":
    cli()
