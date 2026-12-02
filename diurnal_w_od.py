"""
diurnal.py
==========
Diurnal-cycle heatmaps of AERI data: local time of day (y) vs wavenumber (x),
one row per local calendar year (or all years pooled).

Contents
--------
* diurnal_mask, normalize_diurnal, plot_diurnal_heatmaps : your original
  functions (signatures unchanged). Changes: diurnal_mask gained a
  `bin_closed` option (default "left" = old behaviour) and
  plot_diurnal_heatmaps now really uses `weights` (the weighted mean was
  being overwritten by a plain mean) and accepts weights=None.
* diurnal_cycles(...) : memory-lean engine returning an xarray.Dataset with
  the diurnal mean, std, observation count and day count per bin.
* _line_profile(...)  : mean/sum of the diurnal cycle over a wavenumber range
  (single wavenumber ... whole spectrum) with its uncertainty envelope.
* _load_od_mask(...)  : optical-depth screening mask (copied from
  met_var_regressions.py), see "OD SCREENING" below.
* main(...)          : calls diurnal_cycles and draws the figure
  (met strips | diurnal mean | std | line chart | count strip, shared bottom
  colorbars for the heatmap columns).

Accepted inputs
---------------
raw radiance files (`radiance`), difference files (`radiance_difference`,
with `cloud_type`, `sky_mismatch`, `cloud_class_file1`), and already
normalized Datasets from normalize_diurnal (`*_normalized`).

METHOD (the methodological decisions, in one place)
---------------------------------------------------
1. Local time.  Timestamps are UTC and converted to `tz` (default
   America/Montreal, DST aware). Local calendar day / month / year define
   the days, months and rows.
2. Bins.  Time-of-day bins of width `timestep` (default 1h). With
   bin_closed="right" (default) bins are (T, T+dt] labelled by the left edge
   T, as in the met files, so a sample exactly on hh:00 belongs to the
   previous bin (and a sample at exactly local midnight to the previous
   day). "left" gives [T, T+dt). NOTE: for 8-minute data with an 8-minute
   timestep every sample sits on a bin edge, so the convention matters.
3. Masks.  Observations are used only if they pass `months`, the requested
   local years and the sky filter. Skies: "all", "clear", "cloudy"; for
   difference files also "mismatch" (sky_mismatch == 1, which includes
   unclassified samples). Difference-file clear/cloudy also require
   sky_mismatch == 0 and cloud_class_file1 == 0/1.
4. Normalization (`normalize`).
     "zscore"  : (x - daily mean) / daily std      (default)
     "anomaly" : x - daily mean, in radiance units
     "none"    : absolute values
   Daily statistics are per wavenumber, per local day, from the masked-in
   observations only, UNWEIGHTED, with ddof = 1 (same as normalize_diurnal).
   Days with fewer than `min_per_day` observations at that wavenumber become
   NaN (default 25 % of a full day's bins, at least 2; lower it for
   sky-filtered data).
5. Averaging across days.  Every normalized observation is an observation
   in its time-of-day bin. Mean = weighted mean with weights
        anomaly / none : 1 / noise_uncertainty**2
        zscore         : (daily std / noise_uncertainty)**2
   (`weighting="unweighted"` uses equal weights.) Std panel = weighted std
   of the same observations in the bin (reliability-weights estimator, equals
   ddof=1 for equal weights); it contains both day-to-day and within-bin
   variability. Bins/wavenumbers with fewer than `min_count` valid
   observations are blank (std needs at least 2).
6. Count strip (`count`).  "days" (default): number of distinct local days
   contributing to each time-of-day bin (wavenumber independent; a day counts
   if it has >= 1 masked-in sample in the bin and, for normalized modes,
   >= min_per_day masked-in samples). "qc": sum of qc_b + qc_g of the masked
   samples in the bin (difference files only).
7. Met strips (`met_paths`, `met_var`).  Same machinery for the hourly met
   variable: same masks (a met hour is used only if the AERI has masked-in
   data in that hour), same normalization, weights 1/alpha**2 (zscore:
   (daily std/alpha)**2). Two met files give first - second with alpha added
   in quadrature. Never finer than 1 h (sub-hourly timesteps warn and show
   hourly values). With several variables the FIRST is drawn to the right of
   the second. WindDir is not supported (circular).
8. Line chart (`line_range`, `line_type`, `line_envelope`).  A narrow column
   (width `met_width`) to the right of std showing, per row, the mean or sum
   over the chosen wavenumbers of the diurnal-mean panel (single wavenumber
   -> nearest one; (lo, hi) -> nearest ends; "all" -> whole spectrum). The
   envelope is +-1 standard error (std/sqrt(n_obs)) or +-1 std per
   wavenumber, combined over the range like the line itself. Neighbouring
   wavenumbers are correlated, so this is an upper bound on the uncertainty
   of the band mean/sum. Sum = (number of wavenumbers) x (mean of the valid
   ones), so bins with a missing wavenumber are not biased low.
9. OD SCREENING (`od_id`, `od_id_var`).  `od_id` is a CSV path (or array)
   with one True/False (1/0) per wavenumber of the files' FULL axis. False
   wavenumbers are blanked in the outputs named by `od_id_var`: "radiance"
   (the mean heatmap), "std" (the std panel), "line" (the line chart: they
   are left out of its mean/sum, and a sum scales with the number of KEPT
   wavenumbers), "all", or a list of these. Default None; if od_id is given
   without od_id_var it means "all". The computation itself is unchanged:
   the mask is applied to the results (diurnal_cycles stores it as `od_ok`).

MEMORY
------
Files are read lazily in small blocks of whole local days (`block_days`,
default 2 -> a few MB per array); daily normalization happens inside the
block and only small per-bin sums are kept (about 5 arrays of
groups x bins x wavenumbers; 1 h bins: ~10 MB, 8 min bins: ~75 MB for 4
years). normalize_diurnal is unchanged and still loads everything.
"""

import re
import warnings
from contextlib import ExitStack

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy import sparse

try:                       # met strips reuse the loader from the regressions
    from met_var_regressions import (MET_UNITS, UNSUPPORTED_MET_VARS,
                                     UnsupportedMetVarError, _load_met)
except ImportError:        # only needed if met strips are requested
    _load_met = None
    MET_UNITS, UNSUPPORTED_MET_VARS = {}, ("WindDir",)

SECONDS_PER_DAY = 86400
VALID_SKY = ("all", "clear", "cloudy", "mismatch")
VALID_NORM = ("zscore", "anomaly", "none")
VALID_WEIGHTING = ("weighted", "unweighted")
VALID_LAYOUT = ("years", "variables")
VALID_OD_VARS = ("radiance", "line", "std", "all")


# =========================================================================== #
# 0. Optical-depth screening (copied from met_var_regressions.py)
# =========================================================================== #
def _load_od_mask(od_id, nwn):
    """Wavenumber screening mask from `od_id` (True/1 = keep, False/0 = drop).

    od_id : path to a CSV, or an array/list/Series. It holds one value per
    wavenumber of the AERI files' FULL wavenumber axis (same order), as a
    single column or a single row, as True/False or 1/0. One header cell is
    tolerated (detected because it makes the length nwn + 1). The mask is applied before any
    wavenumber cropping (wnum_range).
    """
    if isinstance(od_id, (str, bytes)) or hasattr(od_id, "__fspath__"):
        raw = pd.read_csv(od_id, header=None)
        if min(raw.shape) != 1:
            raise ValueError(
                f"od_id CSV must be a single column or row (got shape "
                f"{raw.shape}); expected one True/False or 1/0 per wavenumber")
        vals = raw.to_numpy().ravel()
    else:
        vals = np.asarray(od_id).ravel()
    lut = {"true": True, "false": False, "t": True, "f": False,
           "1": True, "0": False, "1.0": True, "0.0": False}
    if vals.dtype == bool:
        ok = vals
    else:
        mapped = pd.Series(vals).astype(str).str.strip().str.lower().map(lut)
        if len(mapped) == nwn + 1:                   # one extra cell = header
            mapped = mapped.iloc[1:]
        if mapped.isna().any():
            raise ValueError("od_id contains entries that are not "
                             "True/False or 1/0")
        ok = mapped.to_numpy(dtype=bool)
    if ok.size != nwn:
        raise ValueError(f"od_id has {ok.size} values but the AERI files "
                         f"have {nwn} wavenumbers")
    return ok


def _od_vars(od_id, od_id_var):
    """Set of outputs to screen: subset of {"radiance", "line", "std"}.
    od_id_var is a string or a sequence of strings from VALID_OD_VARS;
    "all" means all three. None with an od_id given also means all."""
    if od_id is None:
        if od_id_var is not None:
            raise ValueError("od_id_var needs od_id")
        return set()
    if od_id_var is None:
        return {"radiance", "line", "std"}
    vs = [od_id_var] if isinstance(od_id_var, str) else list(od_id_var)
    bad = [v for v in vs if v not in VALID_OD_VARS]
    if bad:
        raise ValueError(f"od_id_var entries must be in {VALID_OD_VARS}, "
                         f"got {bad}")
    return ({"radiance", "line", "std"} if "all" in vs else set(vs))


# =========================================================================== #
# 1. Your original functions
# =========================================================================== #
def _step_seconds(timescale):
    """Bin width in whole seconds; must divide a day evenly."""
    step = int(pd.Timedelta(timescale).total_seconds())
    if step <= 0 or SECONDS_PER_DAY % step:
        raise ValueError(f"timescale {timescale!r} ({step} s) must divide 24 h evenly "
                         "(e.g. '8min', '30min', '1h').")
    return step


def diurnal_mask(time, timescale="8min", months=None, tz="America/Montreal",
                 cloud_class=None, sky=None, bin_closed="left"):
    """Label every timestamp by month and time-of-day bin, and build a keep-mask.

    Parameters
    ----------
    time : array-like of datetimes (numpy, pandas, or an xarray DataArray/coordinate).
        Assumed to be UTC if `tz` is set.
    timescale : bin width as a pandas frequency string: "8min", "30min", "1h", ...
    months : optional list of months to keep, e.g. [6, 7, 8]. None keeps all.
    tz : time zone used for the local time of day and local calendar day.
        "America/Montreal" follows daylight saving (UTC-4 summer, UTC-5 winter).
        Use "Etc/GMT+4" for a fixed UTC-4 offset (note the inverted sign), or
        None to use the timestamps as they are.
    cloud_class : optional array (same length as `time`): 0 = clear, 1 = cloudy,
        NaN = not classified. Needed only when `sky` is set.
    sky : None / "all" (no filter), "clear" or "cloudy". Unclassified (NaN)
        times are excluded when a filter is set.
    bin_closed : "left" (default, original behaviour): bins are [T, T+dt).
        "right": bins are (T, T+dt], so a timestamp exactly on a bin edge
        (e.g. hh:00, or local midnight) belongs to the PREVIOUS bin / day.

    Returns
    -------
    xarray.Dataset along `time` with
        mask     : bool, True = keep (valid time, requested month, requested sky)
        diurnal  : local time-of-day bin START in decimal hours
                   (0.0, 0.133..., ... for 8 min; 0, 1, ..., 23 for 1 h)
        month    : local calendar month (1-12)
        year     : local calendar year
        day      : local calendar date (datetime64[D]), used for daily normalization
    The labels are filled for every timestamp (also where mask is False), so the
    mask is applied with e.g. `ds.where(m["mask"], drop=True)`.
    """
    t = np.asarray(getattr(time, "values", time))
    idx = pd.DatetimeIndex(t)
    valid = ~idx.isna()
    step = _step_seconds(timescale)

    # Right-closed bins (T, T+dt] are identical to left-closed bins [T, T+dt)
    # of timestamps shifted back by 1 ns; labels (day, month, year) follow.
    if bin_closed == "right":
        idx = idx - pd.Timedelta(1, "ns")
    elif bin_closed != "left":
        raise ValueError('bin_closed must be "left" or "right"')

    if tz is not None:
        idx = idx.tz_localize("UTC").tz_convert(tz)

    # Wall-clock seconds since local midnight -> bin start
    sod = (idx.hour.fillna(0) * 3600 + idx.minute.fillna(0) * 60 + idx.second.fillna(0)).to_numpy()
    diurnal = (sod // step) * step / 3600.0

    month = idx.month.fillna(0).to_numpy().astype(int)
    year = idx.year.fillna(0).to_numpy().astype(int)
    day = idx.tz_localize(None).normalize().values.astype("datetime64[D]")

    keep = valid.copy()
    if months is not None:
        keep &= np.isin(month, list(months))

    if sky not in (None, "all"):
        if sky not in ("clear", "cloudy"):
            raise ValueError("sky must be None, 'all', 'clear' or 'cloudy'")
        if cloud_class is None:
            raise ValueError("A sky filter needs cloud_class (0 = clear, 1 = cloudy).")
        cc = np.asarray(getattr(cloud_class, "values", cloud_class), float)
        keep &= (cc == (0 if sky == "clear" else 1))   # NaN compares False -> excluded

    return xr.Dataset(
        {
            "mask": ("time", keep),
            "diurnal": ("time", diurnal, {"units": "hours", "long_name": "Local time-of-day bin start"}),
            "month": ("time", month),
            "year": ("time", year),
            "day": ("time", day),
        },
        coords={"time": t},
        attrs={"timescale": str(timescale), "tz": str(tz)},
    )


# ----------------------------------------------------------------------------
# 2. Normalized dataset
# ----------------------------------------------------------------------------
def _site_label(ds, fallback):
    """Site name: `site` coordinate if present, else the letter in source_aeri_file."""
    if "site" in ds.coords and ds["site"].ndim == 0:
        return str(ds["site"].values)
    m = re.search(r"_([A-Za-z])_\d{4}", str(ds.attrs.get("source_aeri_file", "")))
    return m.group(1).lower() if m else fallback


def _open(item):
    """Accept a Dataset or a path to a NetCDF file."""
    if isinstance(item, xr.Dataset):
        return item
    try:
        return xr.open_dataset(item, chunks={"time": 2000})   # lazy if dask is installed
    except (ImportError, ValueError):
        return xr.open_dataset(item)


def normalize_diurnal(data, timescale="8min", months=None, tz="America/Montreal",
                      cloud_class=None, variable=None, sites=None,
                      min_per_day=None, sel=None):
    """Normalize observations by their local-day mean and std; label by diurnal bin.

    For each (site, local calendar day) and each wavenumber (or met variable):
        normalized = (x - mean_of_that_day) / std_of_that_day
    where the daily mean and std use only the observations that pass the mask
    (months, sky filter), with ddof = 1. Several files/sites are concatenated
    along `time`, so a whole multi-year record can be fitted at once.

    Parameters
    ----------
    data : Dataset, path, or a list of either. AERI files (variable `radiance`,
        dims time x wavenumber) and met files (`binned_mean`, dims site x time x
        met_var) both work; AERI and met files shouldn't be mixed in one call.
    timescale, months, tz : see diurnal_mask.
    cloud_class : None / "all", "clear" or "cloudy". Uses each file's
        `cloud_class` (0 = clear, 1 = cloudy); AERI files only.
    variable : variable to normalize. Default: "radiance" if present, else "binned_mean".
    sites : site label(s). A str applies to all inputs; a list gives one per input.
        Default: the `site` coordinate, else the letter parsed from
        `source_aeri_file` (e.g. 8_minute_B_2022.nc -> "b").
    min_per_day : minimum number of masked-in observations a day needs to be
        normalized (others become NaN). Default: 25% of a full day's bins
        (45 at 8 min, 12 at 30 min, 6 at 1 h), and never fewer than 2.
        Lower it for sky-filtered data, where days have fewer observations.
    sel : optional dict of feature selections applied BEFORE loading to save
        memory, e.g. {"wavenumber": slice(900, 1100)}.

    Returns
    -------
    xarray.Dataset with `<variable>_normalized` (time, feature) and these
    coordinates along `time`: diurnal (hours, bin start), month, year, day,
    site, n_day (observations used for that day's statistics), and
    cloud_class when available. With several sites `time` can repeat; select
    one with e.g. `ds.where(ds.site == "b", drop=True)`.
    The wind direction (`WindDir`) is skipped for met files: a mean/std
    normalization is not meaningful for a circular quantity.
    """
    items = data if isinstance(data, (list, tuple)) else [data]
    if isinstance(sites, str) or sites is None:
        sites = [sites] * len(items)
    if len(sites) != len(items):
        raise ValueError("`sites` must be a single label or one label per input.")

    pieces = []   # one entry per (file, site)
    for item, site_in in zip(items, sites):
        ds = _open(item)
        var = variable or ("radiance" if "radiance" in ds else "binned_mean")
        da = ds[var]
        label_default = _site_label(ds, "unknown")

        # Met files carry a `site` dimension: treat each site as its own piece
        if "site" in da.dims:
            subs = [(str(s), da.isel(site=i)) for i, s in enumerate(ds["site"].values)]
        else:
            subs = [(site_in or label_default, da)]

        cc = ds["cloud_class"] if "cloud_class" in ds else None
        for site, d in subs:
            d = d.drop_vars("site", errors="ignore")
            feat_dim = [x for x in d.dims if x != "time"][0]      # wavenumber or met_var

            if feat_dim == "met_var" and "WindDir" in d["met_var"].values:
                print("NOTE: skipping WindDir (circular quantity, mean/std normalization not meaningful).")
                d = d.sel(met_var=[v for v in d["met_var"].values if v != "WindDir"])
            if sel:
                d = d.sel(sel)

            # Build the mask from the time axis (cheap), then subset BEFORE loading
            m = diurnal_mask(ds["time"], timescale, months, tz,
                             cloud_class=cc, sky=cloud_class)
            keep = np.flatnonzero(m["mask"].values)
            print(f"{site}: {len(keep)} of {m.sizes['time']} time steps pass the mask")
            d = d.isel(time=keep)
            lab = m.isel(time=keep)

            d = d.assign_coords(
                diurnal=("time", lab["diurnal"].values),
                month=("time", lab["month"].values),
                year=("time", lab["year"].values),
                day=("time", lab["day"].values),
                site=("time", np.full(len(keep), site)),
            )
            if cc is not None:
                d = d.assign_coords(cloud_class=("time", np.asarray(cc.values, float)[keep]))
            pieces.append(d)

    if not pieces:
        raise ValueError("No input data.")
    # join="exact": every piece must share the same wavenumbers / met_var
    da = xr.concat(pieces, dim="time", join="exact", coords="minimal", compat="override").load()
    feat_dim = [x for x in da.dims if x != "time"][0]

    # ---- daily normalization -------------------------------------------------
    step = _step_seconds(timescale)
    min_n = max(2, int(min_per_day) if min_per_day is not None
                else int(0.25 * SECONDS_PER_DAY / step))

    # One integer id per (site, local day)
    keys = pd.Series(da["site"].values.astype(str)) + "|" + pd.Series(da["day"].values.astype(str))
    codes, _ = pd.factorize(keys)
    da = da.assign_coords(day_id=("time", codes))

    g = da.groupby("day_id")
    mean = g.mean("time", skipna=True)
    std = g.std("time", skipna=True, ddof=1)
    n_day = np.bincount(codes)[codes]

    pick = xr.DataArray(codes, dims="time")
    norm = (da - mean.sel(day_id=pick)) / std.sel(day_id=pick)
    norm = norm.where(np.isfinite(norm))                       # std == 0 -> NaN
    too_few = xr.DataArray(n_day < min_n, dims="time")
    norm = norm.where(~too_few)
    print(f"Days normalized: {int((np.bincount(codes) >= min_n).sum())} of {len(np.unique(codes))} "
          f"(need >= {min_n} observations)")

    name = f"{da.name or 'value'}_normalized"
    out = norm.rename(name).drop_vars("day_id").to_dataset()
    out = out.assign_coords(n_day=("time", n_day))
    out[name].attrs["description"] = "(x - daily mean) / daily std, per site, local day and feature"
    out.attrs.update(timescale=str(timescale), tz=str(tz), min_per_day=min_n,
                     months="all" if months is None else str(list(months)),
                     sky="all" if cloud_class in (None, "all") else cloud_class)
    return out


# ----------------------------------------------------------------------------
# 3. Your plotting function (weights now actually used; weights=None allowed)
# ----------------------------------------------------------------------------
def plot_diurnal_heatmaps(da, years, weights, step=1, coarsen=False, vlim=None, cmap="RdBu_r",
                          figsize=None, save_path=None):
    """One heatmap per year: local time of day (y) vs wavenumber (x).

    da : normalized DataArray (time, wavenumber) with `diurnal` and `year`
         coordinates along time, e.g. norm["radiance_normalized"].
    weights: DataArray (time, wavenumber), same time/wavenumber coordinates as `da`,
            non-negative and without NaN. (Replace with zeroes before taking means.)
            None gives a plain (unweighted) mean.
    years : years to plot, one panel each.
    step : plot every `step`-th wavenumber (1 = all). With coarsen=True the
        wavenumbers are instead averaged in blocks of `step` (smoother, less noisy).
    vlim : symmetric colour limit; default = 98th percentile of |value|.
    """
    # Mean of all observations in each time-of-day bin, per year
    cycles = {}
    for year in years:
        sel_t = (da["year"].values == int(year))
        yr = da.isel(time=sel_t)
        if yr.sizes["time"] == 0:
            print(f"{year}: no data")
            continue

        if weights is None:
            c = yr.groupby("diurnal").mean("time")               # (diurnal, wavenumber)
        else:
            w = weights.isel(time=sel_t)                          # same subset as yr
            num = (yr * w).groupby("diurnal").sum("time")         # sum of w * x per bin
            den = w.where(yr.notnull()).groupby("diurnal").sum("time")   # sum of w, only where x is valid
            c = num / den.where(den > 0)                          # weighted mean (NaN if no weight)
            # (the former plain-mean line that overwrote this result was removed)

        if step > 1:
            c = (c.coarsen(wavenumber=step, boundary="trim").mean() if coarsen
                 else c.isel(wavenumber=slice(None, None, step)))
        cycles[year] = c
    if not cycles:
        raise ValueError("None of the requested years has data.")

    # One shared, symmetric colour scale so years are comparable (0 = daily mean)
    if vlim is None:
        vlim = float(np.nanpercentile(np.abs(np.concatenate(
            [c.values.ravel() for c in cycles.values()])), 98))

    n = len(cycles)
    fig, axes = plt.subplots(n, 1, figsize=figsize or (10, 2.6 * n + 1),
                             sharex=True, sharey=True, squeeze=False,
                             constrained_layout=True)
    for ax, (year, c) in zip(axes.ravel(), cycles.items()):
        mesh = ax.pcolormesh(c["wavenumber"], c["diurnal"], c.values,
                             cmap=cmap, vmin=-vlim, vmax=vlim,
                             shading="nearest", rasterized=True)
        ax.set_title(str(year), loc="left", fontsize=10)
        ax.set_yticks(range(0, 25, 6))
        ax.set_ylim(24, 0)                                    # midnight at the top

    fig.colorbar(mesh, ax=axes.ravel().tolist(), label="Deviation from daily mean (daily std)")
    fig.supxlabel("Wavenumber (cm$^{-1}$)")
    fig.supylabel("Local time of day (h)")
    if save_path:
        fig.savefig(save_path, dpi=200)
    return fig


# =========================================================================== #
# 4. Streaming engine
# =========================================================================== #
def _as_list(x):
    """Accept a single path/Dataset or an iterable; always return a list."""
    if isinstance(x, (str, bytes, xr.Dataset)) or hasattr(x, "__fspath__"):
        return [x]
    return list(x)


def _prepare(stack, item, timescale, months, tz, bin_closed, sky):
    """Open one input lazily and compute everything that is cheap and does
    not depend on wavenumber (time labels, sky mask, kind of data)."""
    ds = (item if isinstance(item, xr.Dataset)
          else stack.enter_context(xr.open_dataset(item)))
    norm_var = next((v for v in ds.data_vars if str(v).endswith("_normalized")),
                    None)
    if norm_var is not None:
        kind = "norm"
    elif "radiance_difference" in ds:
        kind = "diff"
    elif "radiance" in ds:
        kind = "raw"
    else:
        raise ValueError("Input has none of radiance, radiance_difference or "
                         "*_normalized")
    t = ds["time"].values
    sm = None
    if kind == "norm":
        # Labels were already computed by normalize_diurnal.
        if "wavenumber" not in ds[norm_var].dims:
            raise ValueError("Normalized input must be AERI data "
                             "(wavenumber dimension)")
        diurnal = ds["diurnal"].values.astype(float)
        year = ds["year"].values.astype(int)
        day = ds["day"].values
        keep = np.isfinite(diurnal)
        if months is not None:
            keep &= np.isin(ds["month"].values, list(months))
        cc = ds["cloud_class"].values if "cloud_class" in ds.coords else None
    else:
        if np.any(np.diff(t.astype("datetime64[ns]").astype(np.int64)) < 0):
            raise ValueError("time must be sorted in ascending order")
        m = diurnal_mask(t, timescale, months, tz, bin_closed=bin_closed)
        diurnal, year = m["diurnal"].values, m["year"].values
        day, keep = m["day"].values, m["mask"].values
        if kind == "diff":
            cc = ds["cloud_class_file1"].values
            sm = ds["sky_mismatch"].values
        else:
            cc = ds["cloud_class"].values if "cloud_class" in ds else None

    # ---- sky mask over all samples (applied as a data mask later) ----------
    if sky == "all":
        sky_ok = np.ones(len(t), bool)
    elif sky == "mismatch":
        if kind != "diff":
            raise ValueError('sky="mismatch" only exists for difference files')
        sky_ok = sm == 1
    else:
        if cc is None:
            raise ValueError("A sky filter needs cloud_class in the file")
        sky_ok = np.asarray(cc, float) == (0 if sky == "clear" else 1)
        if kind == "diff":
            sky_ok &= sm == 0
    return dict(ds=ds, kind=kind, norm_var=norm_var, t=t, diurnal=diurnal,
                year=year, day=day.astype("datetime64[D]").astype(np.int64),
                keep=keep, sky_ok=sky_ok, wn=ds["wavenumber"].values)


def _make_blocks(keep_idx, day_k, block_days):
    """Blocks of whole local days, each a contiguous range of the file."""
    nk = len(day_k)
    if nk == 0:
        return []
    starts = np.concatenate([[0], np.flatnonzero(np.diff(day_k) != 0) + 1])
    ends = np.concatenate([starts[1:], [nk]])
    blocks, cur0, ndays = [], int(starts[0]), 1
    for s in range(1, len(starts)):
        contiguous = keep_idx[starts[s]] == keep_idx[ends[s - 1] - 1] + 1
        if ndays >= block_days or not contiguous:
            blocks.append((cur0, int(ends[s - 1])))
            cur0, ndays = int(starts[s]), 1
        else:
            ndays += 1
    blocks.append((cur0, int(ends[-1])))
    return blocks


def _finalize(f, ymap, nb, step, normalize, min_n, count, block_days, want_met):
    """Per-file arrays restricted to the kept samples/years, day blocks,
    day-count keys and (optionally) the hours that have AERI data."""
    keep_idx = np.flatnonzero(f["keep"])
    ys = np.array(sorted(ymap))
    yg = np.array([ymap[y] for y in ys])
    yk = f["year"][keep_idx]
    pos = np.clip(np.searchsorted(ys, yk), 0, len(ys) - 1)
    g = np.where(ys[pos] == yk, yg[pos], -1)
    keep_idx, g = keep_idx[g >= 0], g[g >= 0]

    bin_k = np.clip(np.rint(f["diurnal"][keep_idx] * 3600 / step).astype(int),
                    0, nb - 1)
    row_k = g * nb + bin_k                            # (group, bin) row index
    day_k = f["day"][keep_idx]
    sky_k = f["sky_ok"][keep_idx]

    # Days that have enough masked-in samples (time-level approximation).
    _, dinv = np.unique(day_k, return_inverse=True)
    n_mask = np.bincount(dinv, weights=sky_k.astype(float))
    eligible = (n_mask[dinv] >= min_n) if normalize != "none" else np.ones(
        len(day_k), bool)
    use = sky_k & eligible

    out = dict(keep_idx=keep_idx, row_k=row_k, day_k=day_k, sky_k=sky_k,
               blocks=_make_blocks(keep_idx, day_k, block_days))
    out["day_keys"] = np.unique(row_k[use] * 100000 + day_k[use])
    if count == "qc":
        ds = f["ds"]
        if f["kind"] != "diff" or "qc_b" not in ds or "qc_g" not in ds:
            raise ValueError('count="qc" needs difference files with '
                             "qc_b and qc_g")
        qc = (np.nan_to_num(ds["qc_b"].values[keep_idx])
              + np.nan_to_num(ds["qc_g"].values[keep_idx]))
        out["qc_row"] = (row_k[use], qc[use])
    if want_met:
        lab = (pd.DatetimeIndex(f["t"][keep_idx][use]).ceil("1h")
               - pd.Timedelta("1h"))
        out["supported"] = pd.DatetimeIndex(np.unique(lab))
    return out


def _read(f, kind, a, b, wsl, weights):
    """Read one contiguous block (rows a:b) for the selected wavenumbers."""
    ds = f["ds"]
    if kind == "norm":
        v = ds[f["norm_var"]].isel(time=slice(a, b), wavenumber=wsl).values
        if weights is None:
            w = np.ones_like(v, dtype=float)
        else:
            w = np.asarray(weights.isel(time=slice(a, b),
                                        wavenumber=wsl).values, float)
        return np.asarray(v, float), w
    name = "radiance_difference" if kind == "diff" else "radiance"
    out = []
    for var in (name, "noise_uncertainty"):
        da = ds[var]
        if kind == "diff":
            da = da.sel(cloud_type=f["slice"])
        da = da.transpose("time", "wavenumber").isel(
            time=slice(a, b), wavenumber=wsl)
        out.append(np.asarray(da.values, dtype=float))
    return out


def _accumulate(f, fin, acc, wsl, normalize, weighting, min_n, weights):
    """Normalize block by block and add sums into the per-bin accumulators."""
    kind = f["kind"]
    for i0, i1 in fin["blocks"]:
        nbk = i1 - i0
        a, b = int(fin["keep_idx"][i0]), int(fin["keep_idx"][i1 - 1]) + 1
        sky_ok = fin["sky_k"][i0:i1]
        if kind == "norm":
            v, w_in = _read(f, kind, a, b, wsl, weights)
            valid = np.isfinite(v) & sky_ok[:, None]
            v0 = np.where(valid, v, 0.0)
            w = np.where(valid, w_in, 0.0) if weighting == "weighted" \
                else valid.astype(float)
            del v, w_in
        else:
            d, s = _read(f, kind, a, b, wsl, None)
            valid = (np.isfinite(d) & np.isfinite(s) & (s > 0)
                     & sky_ok[:, None])
            d0 = np.where(valid, d, 0.0)
            del d
            if normalize == "none":
                v0, sd = d0, None
            else:
                # Daily statistics (per wavenumber) from masked-in samples.
                _, dinv = np.unique(fin["day_k"][i0:i1], return_inverse=True)
                Md = sparse.csr_matrix(
                    (np.ones(nbk), (dinv, np.arange(nbk))),
                    shape=(dinv.max() + 1, nbk))
                n = Md @ valid.astype(float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    mean = (Md @ d0) / n
                mean[~(n > 0)] = 0.0
                anom = np.where(valid, d0 - mean[dinv], 0.0)
                good = n >= min_n                       # enough data that day
                if normalize == "zscore":
                    with np.errstate(divide="ignore", invalid="ignore"):
                        sd = np.sqrt((Md @ (anom * anom)) / (n - 1.0))
                    good &= np.isfinite(sd) & (sd > 0)
                    sd[~good] = 1.0
                    v0 = anom / sd[dinv]
                else:
                    sd, v0 = None, anom
                valid &= good[dinv]
                v0 = np.where(valid, v0, 0.0)
                del anom
            if weighting == "weighted":
                w = np.where(valid, 1.0 / np.where(valid, s, 1.0) ** 2, 0.0)
                if normalize == "zscore":
                    w = w * sd[dinv] ** 2               # (daily std/noise)^2
            else:
                w = valid.astype(float)
            del s, d0

        # Add to (group, bin) rows; only the rows present in this block.
        rows_u, rinv = np.unique(fin["row_k"][i0:i1], return_inverse=True)
        B = sparse.csr_matrix((np.ones(nbk), (rinv, np.arange(nbk))),
                              shape=(rows_u.size, nbk))
        wv = w * v0
        acc["S0"][rows_u] += B @ w
        acc["S1"][rows_u] += B @ wv
        acc["S2"][rows_u] += B @ (wv * v0)
        acc["W2"][rows_u] += B @ (w * w)
        acc["N"][rows_u] += B @ valid.astype(float)
        del w, wv, v0, valid


def _met_profile(met, supported, years_map, ng, nbm, met_step, timescale_td,
                 months, tz, normalize, weighting, min_n_met, acc):
    """Add one AERI file's contribution to the met diurnal profile."""
    index, x, sx, valid = met
    use = valid & np.asarray(index.isin(supported))   # hours with AERI data
    if not use.any():
        return
    lab = diurnal_mask(index[use], pd.Timedelta(seconds=met_step), months, tz,
                       bin_closed="left")        # met labels are left edges
    xv, sv = x[use], sx[use]
    ys = np.array(sorted(years_map))
    yg = np.array([years_map[y] for y in ys])
    yk = lab["year"].values
    pos = np.clip(np.searchsorted(ys, yk), 0, len(ys) - 1)
    g = np.where(ys[pos] == yk, yg[pos], -1)
    ok = lab["mask"].values & (g >= 0)
    if not ok.any():
        return
    xv, sv, g = xv[ok], sv[ok], g[ok]
    bn = np.rint(lab["diurnal"].values[ok] * 3600 / met_step).astype(int)
    day = lab["day"].values[ok].astype("datetime64[D]").astype(np.int64)
    if normalize != "none":                    # same daily normalization
        _, dinv = np.unique(day, return_inverse=True)
        n = np.bincount(dinv).astype(float)
        mean = np.bincount(dinv, weights=xv) / n
        with np.errstate(divide="ignore", invalid="ignore"):
            sd = np.sqrt(np.bincount(dinv, weights=(xv - mean[dinv]) ** 2)
                         / (n - 1))
        good = (n >= min_n_met) & np.isfinite(sd) & (sd > 0)
        gm = good[dinv]
        if normalize == "zscore":
            val = (xv - mean[dinv]) / np.where(gm, sd[dinv], 1.0)
        else:
            val = xv - mean[dinv]
    else:
        val, gm, sd, dinv = xv, np.ones(len(xv), bool), None, None
    if weighting == "weighted":
        w = 1.0 / sv ** 2                       # weights 1/alpha^2
        if normalize == "zscore":
            w = w * np.where(gm, sd[dinv], 0.0) ** 2   # (daily std/alpha)^2
    else:
        w = np.ones(len(xv))
    w = np.where(gm, w, 0.0)
    rows = g[gm] * nbm + bn[gm]
    acc["S0"] += np.bincount(rows, weights=w[gm], minlength=ng * nbm)
    acc["S1"] += np.bincount(rows, weights=(w * val)[gm], minlength=ng * nbm)


def diurnal_cycles(paths, sky="all", timestep="1h", normalize="zscore",
                   weighting="weighted", min_count=1, min_per_day=None,
                   wnum_range=None, months=None, years=None,
                   tz="America/Montreal", bin_closed="right", count="days",
                   weights=None, met_paths=None, met_var=None,
                   met_time_offset_hours=0.0, site=None, block_days=2,
                   verbose=False, od_id=None):
    """Diurnal cycle (mean, std, counts) per local year and wavenumber.

    Parameters
    ----------
    paths : path/Dataset or list (raw radiance, difference, or normalized).
    sky : "all", "clear", "cloudy" or "mismatch" (differences only).
    timestep : time-of-day bin width (divides 24 h; default "1h").
    normalize : "zscore" (default), "anomaly" or "none" (see module doc).
    weighting : "weighted" (1/noise^2 based) or "unweighted".
    min_count : minimum valid observations in a (bin, wavenumber).
    min_per_day : minimum observations per local day (default 25 % of bins).
    wnum_range : (lo, hi) in cm^-1 or None.
    months : months (local) to include, or None.
    years : None (one group per local year found), "all" (one pooled group)
        or a list of years.
    tz, bin_closed : see diurnal_mask. bin_closed default is "right".
    count : "days" (default) or "qc" (qc_b + qc_g, difference files only).
    weights : DataArray (time, wavenumber) used only for already-normalized
        Dataset inputs (default: equal weights).
    met_paths, met_var, met_time_offset_hours, site : optional met strips.
    block_days : local days read at a time (memory/speed trade-off).
    od_id : path / array / None. One True/False (1/0) per wavenumber of the
        files' FULL axis (see _load_od_mask). Not applied inside diurnal_cycles
        (results are complete); the mask, cropped to the output wavenumbers,
        is returned as the variable `od_ok` so main (or you) can screen.

    Returns
    -------
    xarray.Dataset: mean, std, n_obs (group, tod, wavenumber); count
    (group, tod); met_<var> (group, tod_met) when requested; od_ok
    (wavenumber) when od_id is given.
    """
    items = _as_list(paths)
    if sky not in VALID_SKY:
        raise ValueError(f"sky must be one of {VALID_SKY}")
    if normalize not in VALID_NORM:
        raise ValueError(f"normalize must be one of {VALID_NORM}")
    if weighting not in VALID_WEIGHTING:
        raise ValueError(f"weighting must be one of {VALID_WEIGHTING}")
    if count not in ("days", "qc"):
        raise ValueError('count must be "days" or "qc"')
    if months is not None:
        months = (months,) if np.isscalar(months) else tuple(months)
    step = _step_seconds(timestep)
    nb = SECONDS_PER_DAY // step
    min_n = max(2, int(min_per_day) if min_per_day is not None
                else int(0.25 * SECONDS_PER_DAY / step))

    # ---- met strips: validate and load first (cheap) -----------------------
    met_vars, met_data, met_step = [], {}, max(step, 3600)
    if met_paths is not None or met_var is not None:
        if met_paths is None or met_var is None:
            raise ValueError("met_paths and met_var must be given together")
        if _load_met is None:
            raise ImportError("met strips need met_var_regressions.py in the "
                              "same folder")
        met_vars = [met_var] if isinstance(met_var, str) else list(met_var)
        for v in met_vars:
            if v in UNSUPPORTED_MET_VARS:
                raise UnsupportedMetVarError(
                    f"met_var '{v}' is not supported: it is an angle with a "
                    "0/360 degree wrap-around, so it cannot be averaged or "
                    "differenced linearly.")
        if step < 3600:
            warnings.warn("timestep is shorter than the 1 h met resolution: "
                          "the met strips show hourly values.")
        elif step % 3600:
            raise ValueError("with met strips, timestep must be a whole "
                             "number of hours (or shorter than 1 h)")
        mp = _as_list(met_paths)
        met_data = {v: _load_met(mp, v, site, met_time_offset_hours)
                    for v in met_vars}
    nbm = SECONDS_PER_DAY // met_step

    with ExitStack() as stack:
        files = [_prepare(stack, it, timescale=timestep, months=months,
                          tz=tz, bin_closed=bin_closed, sky=sky)
                 for it in items]
        kinds = {f["kind"] for f in files}
        if len(kinds) > 1:
            raise ValueError(f"Cannot mix input kinds {sorted(kinds)}")
        kind = kinds.pop()
        for f in files:                       # cloud_type slice (diff files)
            f["slice"] = "all" if sky in ("all", "mismatch") else sky
            if kind == "diff" and f["slice"] not in f["ds"]["cloud_type"].values:
                raise ValueError(f"cloud_type '{f['slice']}' missing")
        wn = files[0]["wn"]
        for f in files[1:]:
            if len(f["wn"]) != len(wn) or not np.allclose(f["wn"], wn):
                raise ValueError("Inputs have different wavenumber grids")
        # od mask on the FULL wavenumber axis, before any cropping
        od_ok = None if od_id is None else _load_od_mask(od_id, len(wn))
        if wnum_range is None:
            wsl = slice(0, len(wn))
        else:
            idx = np.where((wn >= wnum_range[0]) & (wn <= wnum_range[1]))[0]
            if idx.size == 0:
                raise ValueError(f"No wavenumbers within {wnum_range}")
            wsl = slice(int(idx[0]), int(idx[-1]) + 1)
        wn_sel = wn[wsl]

        # ---- which local years become rows --------------------------------
        present = sorted({int(y) for f in files
                          for y in np.unique(f["year"][f["keep"] & f["sky_ok"]])})
        if not present:
            raise ValueError("No data passes the masks")
        if years == "all":
            ymap = {y: 0 for y in present}
            labels = [str(present[0]) if len(present) == 1
                      else f"{present[0]}\u2013{present[-1]}"]
        else:
            ylist = present if years is None else [int(y) for y in _as_list(years)]
            ylist = [y for y in ylist if y in present]
            if not ylist:
                raise ValueError("None of the requested years has data")
            ymap = {y: i for i, y in enumerate(ylist)}
            labels = [str(y) for y in ylist]
        ng = len(labels)
        R = ng * nb

        fins = [_finalize(f, ymap, nb, step, normalize, min_n, count,
                          block_days, bool(met_vars)) for f in files]
        acc = {k: np.zeros((R, wn_sel.size)) for k in
               ("S0", "S1", "S2", "W2", "N")}
        for fi, (f, fin) in enumerate(zip(files, fins)):
            if verbose:
                print(f"file {fi + 1}/{len(files)}: {len(fin['blocks'])} blocks")
            w_item = (weights if not isinstance(weights, (list, tuple))
                      else weights[fi])
            _accumulate(f, fin, acc, wsl, normalize, weighting, min_n, w_item)

        # ---- finalize mean / std -------------------------------------------
        with np.errstate(divide="ignore", invalid="ignore"):
            S0, S1 = acc["S0"], acc["S1"]
            mean = S1 / S0
            var = (acc["S2"] - S1 * S1 / S0) / (S0 - acc["W2"] / S0)
            denom_ok = (S0 - acc["W2"] / S0) > 1e-9 * S0
            enough = acc["N"] >= min_count
            mean = np.where(enough & (S0 > 0), mean, np.nan)
            std = np.where(enough & (acc["N"] >= 2) & denom_ok,
                           np.sqrt(np.clip(var, 0, None)), np.nan)
        n_obs = acc["N"]
        del acc

        # ---- count strip ----------------------------------------------------
        if count == "days":
            keys = np.unique(np.concatenate([fn["day_keys"] for fn in fins]))
            cnt = np.bincount(keys // 100000, minlength=R).astype(float)
        else:
            cnt = np.zeros(R)
            for fn in fins:
                cnt += np.bincount(fn["qc_row"][0], weights=fn["qc_row"][1],
                                   minlength=R)
        tod = np.arange(nb) * step / 3600.0
        res = xr.Dataset(
            {"mean": (("group", "tod", "wavenumber"), mean.reshape(ng, nb, -1)),
             "std": (("group", "tod", "wavenumber"), std.reshape(ng, nb, -1)),
             "n_obs": (("group", "tod", "wavenumber"), n_obs.reshape(ng, nb, -1)),
             "count": (("group", "tod"), cnt.reshape(ng, nb))},
            coords={"group": labels, "tod": tod, "wavenumber": wn_sel},
            attrs={"kind": kind, "sky": sky, "timestep": str(timestep),
                   "normalize": normalize, "weighting": weighting,
                   "count_mode": count, "tz": str(tz),
                   "bin_closed": bin_closed, "min_count": min_count,
                   "min_per_day": min_n, "met_vars": ",".join(met_vars),
                   "met_two_files": int(len(_as_list(met_paths)) == 2)
                   if met_vars else 0})
        if od_ok is not None:
            res["od_ok"] = (("wavenumber",), od_ok[wsl].astype(np.int8))
            res.attrs["od_screened"] = int((~od_ok[wsl]).sum())

        # ---- met strips (same masks / normalization) -----------------------
        if met_vars:
            min_n_met = max(2, int(min_per_day) if min_per_day is not None
                            else int(0.25 * SECONDS_PER_DAY / met_step))
            for v in met_vars:
                macc = {"S0": np.zeros(ng * nbm), "S1": np.zeros(ng * nbm)}
                for fin in fins:
                    _met_profile(met_data[v], fin["supported"], ymap, ng, nbm,
                                 met_step, pd.Timedelta(timestep), months, tz,
                                 normalize, weighting, min_n_met, macc)
                with np.errstate(divide="ignore", invalid="ignore"):
                    prof = np.where(macc["S0"] > 0,
                                    macc["S1"] / macc["S0"], np.nan)
                res[f"met_{v}"] = (("group", "tod_met"), prof.reshape(ng, nbm))
            res = res.assign_coords(tod_met=np.arange(nbm) * met_step / 3600.0)
    return res


# =========================================================================== #
# 5. Plotting + main
# =========================================================================== #
def _edges_from_centres(c):
    c = np.asarray(c, dtype=float)
    if c.size == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5])
    mid = 0.5 * (c[1:] + c[:-1])
    return np.concatenate([[c[0] - (c[1] - c[0]) / 2], mid,
                           [c[-1] + (c[-1] - c[-2]) / 2]])


def _lim(vals, percentile, centered):
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return (-1.0, 1.0) if centered else (0.0, 1.0)
    if centered:                                   # symmetric about zero
        v = np.percentile(np.abs(vals), percentile)
        return (-v, v) if v > 0 else (-1.0, 1.0)
    lo, hi = np.percentile(vals, [100 - percentile, percentile])
    return (lo, hi) if hi > lo else (lo - 1.0, hi + 1.0)


def _per_var(param, n, name):
    """Expand a scalar/str or a per-variable list to a list of length n."""
    if param is None:
        return [None] * n
    if isinstance(param, str):
        return [param] * n
    arr = list(param)
    if name == "lim" and len(arr) == 2 and all(np.isscalar(a) for a in arr):
        return [tuple(arr)] * n
    if len(arr) != n:
        raise ValueError("met_cmap/met_vlim must be one value or one per met_var")
    return arr


def _line_profile(res, line_range, line_type="mean", envelope="sem",
                  keep=None):
    """Diurnal line over a wavenumber range, from the diurnal-mean cube.

    line_range : number (single wavenumber, snapped to the nearest one),
        (lo, hi) pair (snapped to the nearest wavenumbers at both ends) or
        "all" (every wavenumber in `res`).
    line_type : "mean" or "sum" over the selected wavenumbers.
    envelope : "sem" -> +-1 standard error, std/sqrt(n_obs), per wavenumber
        "std" -> +-1 std of the observations in the bin, per wavenumber
        and then combined over the range exactly like the line itself.
        Neighbouring wavenumbers are strongly correlated, so averaging the
        per-wavenumber widths is the (conservative) fully-correlated case:
        an upper bound on the true uncertainty of the band mean/sum.
    keep : optional bool array over the wavenumbers of `res` (od_id
        screening): False wavenumbers are excluded from the line; a sum then
        scales with the number of kept wavenumbers.

    Returns val, unc (group, tod), a text description of the range and the
    number of wavenumbers used.
    """
    if line_type not in ("mean", "sum"):
        raise ValueError("line_type must be 'mean' or 'sum'")
    if envelope not in ("sem", "std"):
        raise ValueError("line_envelope must be 'sem' or 'std'")
    wn = res["wavenumber"].values
    tol = np.median(np.diff(wn)) if wn.size > 1 else 1.0
    nearest = lambda v: int(np.abs(wn - v).argmin())
    if isinstance(line_range, str):
        if line_range != "all":
            raise ValueError("line_range must be a number, (lo, hi) or 'all'")
        i0, i1 = 0, wn.size - 1
    else:
        vals = [float(line_range)] if np.isscalar(line_range) else \
            sorted(float(v) for v in line_range)
        if len(vals) not in (1, 2):
            raise ValueError("line_range must be a number, (lo, hi) or 'all'")
        if any(v < wn[0] - tol or v > wn[-1] + tol for v in vals):
            warnings.warn(f"line_range {line_range} lies (partly) outside the "
                          f"computed wavenumbers ({wn[0]:.1f}-{wn[-1]:.1f}; "
                          "see wnum_range): snapped to the nearest edge.")
        i0, i1 = nearest(vals[0]), nearest(vals[-1])
    sl = slice(i0, i1 + 1)
    nsel = i1 - i0 + 1

    m = res["mean"].values[:, :, sl]
    sd = res["std"].values[:, :, sl]
    n = res["n_obs"].values[:, :, sl]
    if keep is not None:                      # od_id screening of the line
        kk = np.asarray(keep, bool)[sl]
        m = np.where(kk[None, None, :], m, np.nan)
        sd = np.where(kk[None, None, :], sd, np.nan)
        nsel = int(kk.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        unc_k = sd / np.sqrt(n) if envelope == "sem" else sd
    unc_k = np.where(n > 0, unc_k, np.nan)

    # sum = nsel x mean of the valid wavenumbers (a missing wavenumber in a
    # bin is filled with the band mean instead of silently lowering the sum)
    scale = nsel if line_type == "sum" else 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN slices
        val = np.nanmean(m, axis=2) * scale
        unc = np.nanmean(unc_k, axis=2) * scale
    text = (f"{wn[i0]:.1f} cm$^{{-1}}$" if i0 == i1
            else f"{wn[i0]:.0f}\u2013{wn[i1]:.0f} cm$^{{-1}}$")
    return val, unc, text, nsel


def main(paths, std=False, num_obs=False, line_range=None, line_type='mean', sky="all", cmap=None, timestep="1h",
         layout="years", weighting="weighted", normalize="zscore",
         min_count=1, min_per_day=None, wnum_range=None, months=None,
         years=None, tz="America/Montreal", bin_closed="right", vlim=None,
         std_vlim=None, std_cmap="viridis", count="days", count_vlim=None,
         count_cmap="cividis", percentile=98, units="RU", weights=None,
         met_paths=None, met_var=None, met_cmap=None, met_vlim=None,
         met_time_offset_hours=0.0, site=None, met_width=0.2, block_days=2,
         figsize=None, dpi=300, save_path=None, show=False, verbose=False,
         line_envelope="sem", od_id=None, od_id_var=None):
    """Diurnal heatmaps: local time of day (y) vs wavenumber (x).

    One row per local year (or one pooled row with years="all"); columns, left
    to right: met strip(s) | diurnal mean | (std) | (diurnal line chart) |
    (count strip), with one shared colorbar per heatmap column at the bottom.
    All computation options are documented in diurnal_cycles and in the
    module docstring.

    Parameters
    ----------
    paths : raw radiance / difference files, or normalized Datasets.
    std : add the std panel to the right of the mean panel.
    num_obs : add the count strip at the far right.
    line_range : None (no line chart), a single wavenumber (snapped to the
        nearest one), a (lo, hi) pair in cm^-1 (snapped to the nearest
        wavenumbers) or "all" (whole spectrum). Must lie inside wnum_range.
    line_type : "mean" or "sum" of the diurnal-mean panel over line_range.
        Drawn in a narrow column (width = met_width) to the right of std:
        negative values left, positive right, purple line, grey-purple band.
    line_envelope : band around the line, "sem" (default, +-1 standard
        error std/sqrt(n_obs)) or "std" (+-1 std of the observations).
        Wavenumbers are correlated, so the band is an upper bound (see
        _line_profile).
    od_id : path | array | None
        Optical-depth screening: one True/False (or 1/0) per wavenumber of the
        files' FULL axis (CSV path, single column or row, one header cell
        tolerated; or an array). False/0 wavenumbers are blanked in the
        outputs chosen by od_id_var. Applied before wnum_range cropping.
    od_id_var : None | "radiance" | "line" | "std" | "all" | sequence
        Which outputs are screened: the mean heatmap ("radiance"), the line
        chart ("line": screened wavenumbers are left out of the mean/sum and
        a sum scales with the number of kept wavenumbers) and/or the std
        panel ("std"); "all" = all three. Default None: if od_id is given,
        behaves like "all". Giving od_id_var without od_id raises an error.
    sky : "all", "clear", "cloudy", "mismatch" (differences only).
    cmap : colormap of the mean panel. None: RdBu_r for centered quantities
        (zscore, anomaly, differences), viridis for raw radiance with
        normalize="none".
    layout : "years" (rows = years) or "variables" (single row; requires one
        year or years="all").
    vlim, std_vlim, count_vlim : colour limits (default: symmetric/percentile
        shared across rows; std from 0; count from 0).
    years : None (each local year), "all" (pooled) or a list of years.
    met_paths, met_var, met_cmap, met_vlim, met_time_offset_hours, site,
    met_width : met strips (see module docstring). met_cmap/met_vlim may be
        one value or a list in met_var order.
    figsize, dpi, save_path, show : usual matplotlib options.

    Returns
    -------
    matplotlib.figure.Figure (the data are available from diurnal_cycles).
    """
    if layout not in VALID_LAYOUT:
        raise ValueError(f"layout must be one of {VALID_LAYOUT}")
    if line_type not in ("mean", "sum"):
        raise ValueError("line_type must be 'mean' or 'sum'")
    line_on = line_range is not None
    od_vars = _od_vars(od_id, od_id_var)
    res = diurnal_cycles(
        paths, sky=sky, timestep=timestep, normalize=normalize,
        weighting=weighting, min_count=min_count, min_per_day=min_per_day,
        wnum_range=wnum_range, months=months, years=years, tz=tz,
        bin_closed=bin_closed, count=count, weights=weights,
        met_paths=met_paths, met_var=met_var,
        met_time_offset_hours=met_time_offset_hours, site=site,
        block_days=block_days, verbose=verbose, od_id=od_id)
    ng = res.sizes["group"]
    if layout == "variables" and ng != 1:
        raise ValueError('layout="variables" needs a single row: give one '
                         'year in `years` or years="all"')

    # ---- od_id screening ------------------------------------------------------
    res_full = res.copy()                     # unscreened (used by the line)
    od_keep = (res["od_ok"].values.astype(bool) if od_id is not None
               else None)
    if od_keep is not None:
        okda = xr.DataArray(od_keep, dims="wavenumber",
                            coords={"wavenumber": res["wavenumber"].values})
        if "radiance" in od_vars:
            res["mean"] = res["mean"].where(okda)
        if "std" in od_vars:
            res["std"] = res["std"].where(okda)

    kind, norm = res.attrs["kind"], res.attrs["normalize"]
    centered = (norm != "none") or kind != "raw"
    if cmap is None:
        cmap = "RdBu_r" if centered else "viridis"
    if vlim is None:
        vlim = _lim(res["mean"].values, percentile, centered)
    if std and std_vlim is None:
        std_vlim = _lim(res["std"].values, percentile, False)
        std_vlim = (0.0, std_vlim[1])
    if count_vlim is None:
        cm = float(np.nanmax(res["count"].values)) if res["count"].size else 1.0
        count_vlim = (0.0, cm if cm > 0 else 1.0)

    if norm == "zscore":
        rad_label = "Deviation from daily mean (daily std)"
        std_label = "Std of normalized values"
    elif norm == "anomaly":
        rad_label = f"Deviation from daily mean ({units})"
        std_label = f"Std ({units})"
    else:
        rad_label = ("Radiance difference" if kind == "diff" else "Radiance"
                     ) + f" ({units})"
        std_label = f"Std ({units})"
    if kind == "norm":
        rad_label, std_label = "Normalized value", "Std of normalized values"
    count_label = ("Days in bin" if res.attrs["count_mode"] == "days"
                   else "QC-passing obs.\n(qc_b + qc_g)")
    sky_txt = {"all": "all skies", "clear": "clear sky",
               "cloudy": "cloudy sky", "mismatch": "mismatched skies"}[sky]

    # ---- diurnal line chart: values, envelope and shared x-limits ----------
    if line_on:
        line_keep = od_keep if (od_keep is not None
                                and "line" in od_vars) else None
        line_val, line_unc, line_wn_txt, line_nwn = _line_profile(
            res_full, line_range, line_type, line_envelope, line_keep)
        lo_all = np.where(np.isfinite(line_unc), line_val - line_unc, line_val)
        hi_all = np.where(np.isfinite(line_unc), line_val + line_unc, line_val)
        if centered:                              # negative left, positive right
            a = np.nanmax(np.abs(np.concatenate([lo_all.ravel(), hi_all.ravel()])))
            a = a if np.isfinite(a) and a > 0 else 1.0
            line_xlim = (-1.05 * a, 1.05 * a)
        else:
            lo, hi = np.nanmin(lo_all), np.nanmax(hi_all)
            pad = 0.05 * (hi - lo if hi > lo else 1.0)
            line_xlim = (lo - pad, hi + pad)
        line_title = line_type.capitalize()
        line_xlabel = f"{line_type.capitalize()}, {line_wn_txt}"

    # ---- met strips: limits / colormaps shared across rows -----------------
    met_vars = [v for v in res.attrs["met_vars"].split(",") if v]
    two_files = bool(res.attrs["met_two_files"])
    met_order = list(reversed(met_vars))      # second var left of the first
    n_met = len(met_vars)
    mcm = _per_var(met_cmap, n_met, "cmap")[::-1]
    mlm = _per_var(met_vlim, n_met, "lim")[::-1]
    met_cm, met_lm = {}, {}
    for i, v in enumerate(met_order):
        mvals = res[f"met_{v}"].values
        met_centered = two_files or norm != "none"
        met_cm[v] = mcm[i] or ("RdBu_r" if met_centered else "viridis")
        met_lm[v] = mlm[i] or _lim(mvals, percentile, met_centered)
    unit = {v: MET_UNITS.get(v, "") for v in met_order}
    pre = "\u0394" if two_files else ""
    def met_title(v):
        return pre + v
    def met_label(v):
        if norm == "zscore":
            return f"{pre}{v} (z-score)"
        u = f" ({unit[v]})" if unit[v] else ""
        return f"{pre}{v}{' anomaly' if norm == 'anomaly' else ''}{u}"

    # ---- figure ---------------------------------------------------------------
    # columns: met | mean | (std) | (line) | (count)
    ncols = n_met + 1 + int(std) + int(line_on) + int(num_obs)
    ratios = ([met_width] * n_met + [1.0] + ([1.0] if std else [])
              + ([met_width] if line_on else []) + ([0.1] if num_obs else []))
    if figsize is None:
        figsize = (6.5 * (1 + int(std)) + 3.0 + 1.8 * n_met + 1.8 * int(line_on),
                   2.8 * ng + 1.8)
    fig, axes = plt.subplots(ng, ncols, figsize=figsize, dpi=dpi,
                             sharey=True, squeeze=False,
                             layout="constrained",
                             gridspec_kw={"width_ratios": ratios})
    wn_edges = _edges_from_centres(res["wavenumber"].values)
    dt = float(res["tod"].values[1] - res["tod"].values[0]) if res.sizes["tod"] > 1 else 24.0
    y_edges = np.append(res["tod"].values, 24.0)
    ym_edges = (np.append(res["tod_met"].values, 24.0) if n_met else None)
    mesh_met = {}
    for i in range(ng):
        for m, v in enumerate(met_order):
            ax = axes[i, m]
            mesh_met[v] = ax.pcolormesh(
                [0, 1], ym_edges,
                np.ma.masked_invalid(res[f"met_{v}"].values[i][:, None]),
                cmap=met_cm[v], vmin=met_lm[v][0], vmax=met_lm[v][1],
                shading="flat", rasterized=True)
            ax.set_xticks([])
            ax.set_title(met_title(v), fontsize=8)
        k = n_met
        mesh_mean = axes[i, k].pcolormesh(
            wn_edges, y_edges, np.ma.masked_invalid(res["mean"].values[i]),
            cmap=cmap, vmin=vlim[0], vmax=vlim[1], shading="flat",
            rasterized=True)
        axes[i, k].set_title(
            f"{res['group'].values[i]} \u2013 {sky_txt}, {timestep} bins",
            fontsize=10)
        if std:
            k += 1
            mesh_std = axes[i, k].pcolormesh(
                wn_edges, y_edges, np.ma.masked_invalid(res["std"].values[i]),
                cmap=std_cmap, vmin=std_vlim[0], vmax=std_vlim[1],
                shading="flat", rasterized=True)
            axes[i, k].set_title("Std", fontsize=10)
        if line_on:
            k += 1
            k_line = k
            plot_line = line_val[i]      # mean (or sum) over the selected range
            plot_unc = line_unc[i]       # its envelope half-width
            y_mid = res["tod"].values + dt / 2          # bin centres
            axl = axes[i, k]
            if centered:
                axl.axvline(0, color="0.55", lw=0.6, zorder=0)
            axl.fill_betweenx(y_mid, plot_line - plot_unc, plot_line + plot_unc,
                              color="#8e84a3", alpha=0.45, linewidth=0,
                              zorder=1)
            axl.plot(plot_line, y_mid, color="purple", lw=1.4, zorder=2)
            axl.set_xlim(line_xlim)
            axl.tick_params(axis="x", labelsize=7)
            axl.set_title(line_title, fontsize=8)
        if num_obs:
            k += 1
            mesh_cnt = axes[i, k].pcolormesh(
                [0, 1], y_edges, np.ma.masked_invalid(res["count"].values[i][:, None]),
                cmap=count_cmap, vmin=count_vlim[0], vmax=count_vlim[1],
                shading="flat", rasterized=True)
            axes[i, k].set_xticks([])
            axes[i, k].set_title("Count", fontsize=10)
        axes[i, 0].set_ylabel(f"Local time of day (h, {tz})" if tz else
                              "Time of day (h)")
        for ax in axes[i]:
            ax.set_yticks(range(0, 25, 6))
        axes[i, 0].set_ylim(24, 0)                    # midnight at the top
        for ax in axes[i, 1:]:
            ax.tick_params(labelleft=False)
        if i == ng - 1:
            for j in range(n_met, n_met + 1 + int(std)):
                axes[i, j].set_xlabel("Wavenumber (cm$^{-1}$)")
            if line_on:
                axes[i, k_line].set_xlabel(line_xlabel, fontsize=7)
            if num_obs:
                axes[i, -1].set_xlabel("Count")

    # Shared colorbars, one per column, at the bottom.
    for m, v in enumerate(met_order):
        cb = fig.colorbar(mesh_met[v], ax=axes[:, m], location="bottom",
                          pad=0.02)
        cb.set_label(met_label(v), fontsize=7)
        cb.ax.tick_params(labelsize=7)
    k = n_met
    fig.colorbar(mesh_mean, ax=axes[:, k], label=rad_label,
                 location="bottom", pad=0.02)
    if std:
        k += 1
        fig.colorbar(mesh_std, ax=axes[:, k], label=std_label,
                     location="bottom", pad=0.02)
    if line_on:
        k += 1                                   # line chart: its own x axis
    if num_obs:
        k += 1
        cb = fig.colorbar(mesh_cnt, ax=axes[:, k], label=count_label,
                          location="bottom", pad=0.02)
        cb.ax.tick_params(labelsize=7)

    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    return fig
