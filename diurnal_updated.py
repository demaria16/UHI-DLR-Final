"""Diurnal-cycle helpers for AERI radiance files and the met-station files.

    import diurnal

    # 1) Labels / mask for any time vector (8-min AERI, 30-min or hourly met, ...)
    m = diurnal.diurnal_mask(ds["time"], timescale="8min", months=[6, 7, 8])
    sub = ds.where(m["mask"], drop=True)          # keep only the masked-in times
    sub.groupby(m["diurnal"])                      # group by time-of-day bin (needs the same times)

    # 2) Normalized dataset with `diurnal` (and month, year, site, ...) as coordinates
    norm = diurnal.normalize_diurnal([f2022, f2023], timescale="8min", months=[6, 7, 8],
                                     cloud_class="clear")
    norm["radiance_normalized"]                    # (time, wavenumber)
    norm.diurnal, norm.month                       # labels along time, ready for plotting / fitting

Every timestamp is treated as an independent observation: nothing is averaged
within a bin. Local time (default America/Montreal, daylight-saving aware) is
used for the time of day and for the calendar day.

Requires: numpy, pandas, xarray (dask optional, used for lazy opening of files)
"""
import re

import numpy as np
import pandas as pd
import xarray as xr

SECONDS_PER_DAY = 86400


# ----------------------------------------------------------------------------
# 1. The mask / labels
# ----------------------------------------------------------------------------
def _step_seconds(timescale):
    """Bin width in whole seconds; must divide a day evenly."""
    step = int(pd.Timedelta(timescale).total_seconds())
    if step <= 0 or SECONDS_PER_DAY % step:
        raise ValueError(f"timescale {timescale!r} ({step} s) must divide 24 h evenly "
                         "(e.g. '8min', '30min', '1h').")
    return step


def diurnal_mask(time, timescale="8min", months=None, tz="America/Montreal",
                 cloud_class=None, sky=None):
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
# 3. Heatmaps of the diurnal cycle
# ----------------------------------------------------------------------------
def _binned_mean(da, w=None):
    """Mean and uncertainty of the observations in each diurnal bin.

    Without weights: plain mean, uncertainty = standard error (std / sqrt(n),
    NaN for n < 2).
    With inverse-variance weights w = 1/sigma^2: weighted mean, and the formal
    uncertainty of that weighted mean, 1 / sqrt(sum of w).
    Both are (diurnal, wavenumber). Bins with no valid data are NaN.
    """
    import warnings

    g = da.groupby("diurnal")
    if w is None:
        n = da.notnull().groupby("diurnal").sum("time")
        mean = g.mean("time", skipna=True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Degrees of freedom")
            std = g.std("time", skipna=True, ddof=1)
        sigma = (std / np.sqrt(n)).where(n > 1)
    else:
        w = w.where(np.isfinite(w), 0.0)                       # NaN / inf weights -> 0
        num = (da * w).groupby("diurnal").sum("time")           # sum of w * x (NaN x skipped)
        den = w.where(da.notnull()).groupby("diurnal").sum("time")   # sum of w over valid x
        den = den.where(den > 0)
        mean = num / den
        sigma = 1.0 / np.sqrt(den)
    return mean, sigma


def _combine_year_means(cycles):
    """Equal-weight mean of the yearly cycles, with the yearly uncertainties propagated:
    sigma = sqrt(sum of sigma_year^2) / N_years (per bin, over the years that have data)."""
    mus = xr.concat([m for m, _ in cycles], dim="year")
    sig = xr.concat([s for _, s in cycles], dim="year")
    n = mus.notnull().sum("year").where(lambda x: x > 0)
    mean = mus.mean("year", skipna=True)
    sigma = np.sqrt((sig ** 2).sum("year", skipna=True)) / n
    # a year with a mean but no uncertainty would make sigma too small -> NaN instead
    sigma = sigma.where(~(mus.notnull() & sig.isnull()).any("year"))
    return mean, sigma


def _reduce_wavenumbers(mean, sigma, step, coarsen):
    """Plot every `step`-th wavenumber, or average blocks of `step` (uncertainty of a block
    mean assumes independent wavenumbers, which understates it for correlated neighbours)."""
    if step <= 1:
        return mean, sigma
    if not coarsen:
        sl = slice(None, None, step)
        return mean.isel(wavenumber=sl), sigma.isel(wavenumber=sl)
    kw = dict(wavenumber=step, boundary="trim")
    n = sigma.notnull().coarsen(**kw).sum().where(lambda x: x > 0)
    return mean.coarsen(**kw).mean(), np.sqrt((sigma ** 2).coarsen(**kw).sum()) / n


def plot_diurnal_heatmaps(da, years=None, step=1, coarsen=False, vlim=None, cmap="RdBu_r",
                          figsize=None, save_path=None, weights=None, average=None,
                          show_years=True, output="radiance", ucmap="Purples", ulim=None):
    """Heatmaps of the diurnal cycle: local time of day (y) vs wavenumber (x).

    Parameters
    ----------
    da : normalized DataArray (time, wavenumber) with `diurnal` and `year` coordinates
        along time, e.g. norm["radiance_normalized"].
    years : years to plot as individual panels and to include in the averages.
        Default: every year found in `da`.
    step : plot every `step`-th wavenumber (1 = all). With coarsen=True, blocks of
        `step` wavenumbers are averaged instead (smoother).
    weights : optional INVERSE-VARIANCE weights (1/sigma^2), a DataArray with the same
        time and wavenumber axes (same order) as `da`. Bin means become weighted means
        and the uncertainty is the formal 1/sqrt(sum of weights). Without weights the
        uncertainty is the standard error std/sqrt(n). For the uncertainty to be in the
        units of `da`, the weights should be the inverse variance of the NORMALIZED values.
    average : extra panel(s) combining the years:
        None          : none
        "pooled"      : (weighted) mean of ALL observations at the same time of day,
                        pooled over every year
        "year_means"  : (weighted) mean of each year first, then the yearly cycles
                        averaged with equal weight per year (uncertainties propagated)
        "both"        : both of the above
    show_years : draw a panel for each individual year (False = only the average panels).
    output : "radiance" (the mean cycle), "uncertainty", or "both" (two columns).
    cmap, vlim : colour map / symmetric limit of the radiance panels (default: 98th
        percentile of |value|, shared by all panels).
    ucmap, ulim : same for the uncertainty panels (default "Purples", from 0 to the
        98th percentile of the uncertainty).

    Returns the Figure. `fig.diurnal_cycles` is a dict {panel label: (mean, uncertainty)}
    of the plotted DataArrays (after any wavenumber step/coarsening).
    """
    import matplotlib.pyplot as plt

    if output not in ("radiance", "uncertainty", "both"):
        raise ValueError("output must be 'radiance', 'uncertainty' or 'both'")
    if average not in (None, "pooled", "year_means", "both"):
        raise ValueError("average must be None, 'pooled', 'year_means' or 'both'")
    if weights is not None:
        if weights.sizes != da.sizes or not np.array_equal(weights["time"].values, da["time"].values):
            raise ValueError("weights must have the same time and wavenumber axes (same order) as da.")

    if years is None:
        years = sorted(int(y) for y in np.unique(da["year"].values) if y > 0)
    year_vals = da["year"].values

    # ---- per-year weighted means -------------------------------------------
    per_year = {}
    for year in years:
        sel = year_vals == int(year)
        if not sel.any():
            print(f"{year}: no data")
            continue
        per_year[year] = _binned_mean(da.isel(time=sel),
                                      None if weights is None else weights.isel(time=sel))
    if not per_year:
        raise ValueError("None of the requested years has data.")

    # ---- assemble the panels --------------------------------------------------
    panels = {}
    if show_years:
        panels.update({str(y): v for y, v in per_year.items()})
    if average in ("pooled", "both"):
        keep = np.isin(year_vals, [int(y) for y in per_year])
        panels["Pooled, all years"] = _binned_mean(
            da.isel(time=keep), None if weights is None else weights.isel(time=keep))
    if average in ("year_means", "both"):
        panels["Mean of yearly means"] = _combine_year_means(list(per_year.values()))
    if not panels:
        raise ValueError("Nothing to plot: show_years=False and average=None.")

    panels = {k: _reduce_wavenumbers(m, s, step, coarsen) for k, (m, s) in panels.items()}

    # ---- colour scales (shared across panels) -----------------------------------
    def pct98(arrs):
        v = np.concatenate([np.asarray(a).ravel() for a in arrs])
        v = v[np.isfinite(v)]
        return float(np.percentile(v, 98)) if v.size else 1.0

    if vlim is None:
        vlim = pct98([np.abs(m.values) for m, _ in panels.values()])
    if ulim is None:
        ulim = pct98([s.values for _, s in panels.values()])

    # ---- figure ------------------------------------------------------------------
    columns = ["radiance", "uncertainty"] if output == "both" else [output]
    n = len(panels)
    fig, axes = plt.subplots(n, len(columns), sharex=True, sharey=True, squeeze=False,
                             figsize=figsize or (10 * len(columns) * 0.85, 2.6 * n + 1),
                             constrained_layout=True)
    for j, col in enumerate(columns):
        for ax, (label, (m, s)) in zip(axes[:, j], panels.items()):
            if col == "radiance":
                mesh = ax.pcolormesh(m["wavenumber"], m["diurnal"], m.values, cmap=cmap,
                                     vmin=-vlim, vmax=vlim, shading="nearest", rasterized=True)
                ax.set_title(label, loc="left", fontsize=10)
            else:
                mesh = ax.pcolormesh(s["wavenumber"], s["diurnal"], s.values, cmap=ucmap,
                                     vmin=0, vmax=ulim, shading="nearest", rasterized=True)
                ax.set_title(f"{label} (uncertainty)", loc="left", fontsize=10)
            ax.set_yticks(range(0, 25, 6))
            ax.set_ylim(24, 0)                                  # midnight at the top
        fig.colorbar(mesh, ax=axes[:, j].tolist(),
                     label=("Deviation from daily mean (daily std)" if col == "radiance"
                            else "Uncertainty of the mean (same units)"))

    fig.supxlabel("Wavenumber (cm$^{-1}$)")
    fig.supylabel("Local time of day (h)")
    fig.diurnal_cycles = panels
    if save_path:
        fig.savefig(save_path, dpi=200)
    return fig
