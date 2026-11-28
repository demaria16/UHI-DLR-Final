#!/usr/bin/env python3
"""
aeri_diff_heatmap.py
====================
Heatmaps of AERI radiance differences (file1 - file2) as a function of
wavenumber (x-axis) and date (y-axis), averaged into time bins.

* Mean per bin: weighted mean with weights = 1 / noise_uncertainty**2
  (or a plain mean if ``weighting="unweighted"``).
* Optional second panel (to the right): standard deviation of the differences
  per wavenumber per time bin.
* Optional QC panel: sum of qc_b + qc_g inside each time bin.
* Bin size is set with ``timestep`` ("1h" default, e.g. "4h", "30min", "1d").

Only ``radiance_difference``, ``noise_uncertainty`` (and ``qc_b``/``qc_g``) are
read; ``systematic_uncertainty`` is never touched.

Usage from Python
-----------------
    from aeri_diff_heatmap import main
    fig = main("diffs_2023.nc", std=True, sky="clear", timestep="4h")
    fig = main(["diffs_2023.nc", "diffs_2024.nc"], std=True)         # one row per year
    fig = main("diffs_2023.nc", std=True, layout="variables")         # radiance | std | QC

Usage from the command line
---------------------------
    python aeri_diff_heatmap.py diffs_2023.nc --std --sky clear --timestep 4h -o out.png

Weighted standard deviation
---------------------------
Uses the reliability-weights estimator
    var = sum(w (x - mu)^2) / (sum(w) - sum(w^2) / sum(w)),
which reduces to the usual ddof=1 sample variance when all weights are equal,
so the weighted and unweighted panels are directly comparable. Bins with fewer
than 2 valid samples have no standard deviation (shown blank).
"""

import argparse

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy import sparse

VALID_SKY = ("all", "clear", "cloudy")
VALID_WEIGHTING = ("weighted", "unweighted")
VALID_LAYOUT = ("years", "variables")
VALID_DATE_TICKS = ("month", "10d")


# --------------------------------------------------------------------------- #
# Binning / statistics
# --------------------------------------------------------------------------- #
def _bin_stats(d_da, s_da, bin_idx, nbins, weighted, want_std, min_count,
               chunk=256):
    """Per-bin (weighted) mean and std for every wavenumber.

    d_da, s_da : DataArrays with dims (time, wavenumber) (lazy is fine).
    Processed in wavenumber chunks to keep memory low.
    """
    nt, nwn = d_da.shape
    # Sparse indicator matrix: (nbins x nt); M @ x sums x over each time bin.
    M = sparse.csr_matrix((np.ones(nt), (bin_idx, np.arange(nt))),
                          shape=(nbins, nt))
    mean = np.full((nbins, nwn), np.nan)
    std = np.full((nbins, nwn), np.nan) if want_std else None

    for j0 in range(0, nwn, chunk):
        j1 = min(j0 + chunk, nwn)
        d = d_da.isel(wavenumber=slice(j0, j1)).values.astype(float)
        valid = np.isfinite(d)
        if weighted:
            s = s_da.isel(wavenumber=slice(j0, j1)).values.astype(float)
            valid &= np.isfinite(s) & (s > 0)
            w = np.zeros_like(d)
            w[valid] = 1.0 / s[valid] ** 2
        else:
            w = valid.astype(float)
        d0 = np.where(valid, d, 0.0)

        S0 = M @ w                      # sum of weights
        S1 = M @ (w * d0)               # sum of weight * value
        n = M @ valid.astype(float)     # number of valid samples
        with np.errstate(invalid="ignore", divide="ignore"):
            m_raw = np.where(S0 > 0, S1 / S0, np.nan)
        mean[:, j0:j1] = np.where(n >= min_count, m_raw, np.nan)

        if want_std:
            S2 = M @ (w * w)
            resid = d0 - np.nan_to_num(m_raw)[bin_idx]
            Sres = M @ (w * resid ** 2)
            with np.errstate(invalid="ignore", divide="ignore"):
                denom = S0 - S2 / S0
                var = np.where(denom > 1e-9 * S0, Sres / denom, np.nan)
            sd = np.sqrt(np.clip(var, 0, None))
            sd[(n < max(min_count, 2))] = np.nan
            std[:, j0:j1] = sd
    return mean, std


def _edges_from_centres(c):
    c = np.asarray(c, dtype=float)
    if c.size == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5])
    mid = 0.5 * (c[1:] + c[:-1])
    return np.concatenate([[c[0] - (c[1] - c[0]) / 2], mid,
                           [c[-1] + (c[-1] - c[-2]) / 2]])


def _process_file(path, sky, timestep, weighting, want_std, want_qc,
                  min_count, wnum_range, months=None):
    """Load one file lazily and return binned arrays + axes."""
    td = pd.Timedelta(timestep)
    with xr.open_dataset(path) as ds:
        if sky not in ds["cloud_type"].values:
            raise ValueError(f"sky='{sky}' not found in {path}")
        # Only the variables we need (systematic_uncertainty is never read).
        sub = ds[["radiance_difference", "noise_uncertainty"]].sel(
            cloud_type=sky)

        wn = ds["wavenumber"].values
        if wnum_range is not None:
            lo, hi = wnum_range
            idx = np.where((wn >= lo) & (wn <= hi))[0]
            if idx.size == 0:
                raise ValueError(f"No wavenumbers within {wnum_range}")
            sl = slice(int(idx[0]), int(idx[-1]) + 1)
            sub = sub.isel(wavenumber=sl)
            wn = wn[sl]

        time = pd.DatetimeIndex(ds["time"].values)
        keep = np.asarray(~time.isna())
        if months is not None:
            keep &= np.asarray(time.month.isin(months))
            if not keep.any():
                raise ValueError(f"No data in months {tuple(months)} in {path}")
        if not keep.all():
            sub = sub.isel(time=np.where(keep)[0])
            time = time[keep]

        origin = time.min().floor(td)
        nbins = int((time.max() - origin) // td) + 1
        bin_idx = ((time - origin) // td).to_numpy().astype(int)
        edges = pd.date_range(origin, periods=nbins + 1, freq=td)

        mean, std = _bin_stats(
            sub["radiance_difference"], sub["noise_uncertainty"], bin_idx,
            nbins, weighted=(weighting == "weighted"), want_std=want_std,
            min_count=min_count)

        qc = None
        if want_qc:
            qb = ds["qc_b"].values.astype(float)[keep]
            qg = ds["qc_g"].values.astype(float)[keep]
            tot = np.nansum(np.vstack([qb, qg]), axis=0)
            fin = (np.isfinite(qb) | np.isfinite(qg)).astype(float)
            M = sparse.csr_matrix(
                (np.ones(len(time)), (bin_idx, np.arange(len(time)))),
                shape=(nbins, len(time)))
            qsum, qcnt = M @ tot, M @ fin
            qc = np.where(qcnt > 0, qsum, np.nan)

    years = sorted(set(time.year))
    label = str(years[0]) if len(years) == 1 else f"{years[0]}–{years[-1]}"
    return dict(mean=mean, std=std, qc=qc, wn_edges=_edges_from_centres(wn),
                t_edges=mdates.date2num(edges.to_pydatetime()), label=label,
                path=str(path))


# --------------------------------------------------------------------------- #
# Plot helpers
# --------------------------------------------------------------------------- #
def _auto_lim(arrays, percentile, symmetric):
    vals = np.concatenate([a[np.isfinite(a)].ravel() for a in arrays
                           if a is not None])
    if vals.size == 0:
        return (-1.0, 1.0) if symmetric else (0.0, 1.0)
    if symmetric:
        v = np.percentile(np.abs(vals), percentile)
        v = v if v > 0 else 1.0
        return (-v, v)
    v = np.percentile(vals, percentile)
    return (0.0, v if v > 0 else 1.0)


def _format_date_axis(ax, date_ticks, invert):
    ax.yaxis_date()
    if date_ticks == "month":
        ax.yaxis.set_major_locator(mdates.MonthLocator())
        ax.yaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    else:
        ax.yaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 11, 21]))
        ax.yaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    lo, hi = ax.get_ylim()
    lo, hi = min(lo, hi), max(lo, hi)
    ax.set_ylim((hi, lo) if invert else (lo, hi))


def _panel(ax, res, key, cmap, lim, date_ticks, invert):
    data = np.ma.masked_invalid(res[key])
    mesh = ax.pcolormesh(res["wn_edges"], res["t_edges"], data, cmap=cmap,
                         vmin=lim[0], vmax=lim[1], shading="flat",
                         rasterized=True)
    ax.set_ylim(res["t_edges"][0], res["t_edges"][-1])
    ax.set_xlim(res["wn_edges"][0], res["wn_edges"][-1])
    _format_date_axis(ax, date_ticks, invert)
    return mesh


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(paths=None, std=False, sky="all", cmap="RdBu_r", timestep="1h",
         layout="years", weighting="weighted", std_weighting="weighted",
         min_count=1, wnum_range=None, months=None, date_ticks="month", vlim=None,
         std_vlim=None, qc_vlim=None, qc=True, std_cmap="viridis", qc_cmap="cividis", percentile=98,
         units="RU", invert_time=True, figsize=None, dpi=300,
         save_path=None, show=False):
    """Create the radiance-difference heatmap figure.

    Parameters
    ----------
    paths : str | path | list
        One or more NetCDF files (one row/panel set per file in the "years"
        layout). If None, command-line arguments are parsed instead.
    std : bool
        Add a panel (right of the radiance panel) with the std of differences
        per wavenumber per time bin. Default False.
    sky : {"all", "clear", "cloudy"}
        Which ``cloud_type`` slice to use.
    cmap : str
        Colormap for the mean-difference panel (diverging, centred on zero
        unless ``vlim`` is given).
    timestep : str | pandas.Timedelta
        Bin width, e.g. "1h" (default), "4h", "30min", "1d".
    layout : {"years", "variables"}
        Every row has the same structure, radiance | std | QC strip, sharing
        the date axis, with ONE colorbar per column, shared across all rows
        and placed at the bottom of the figure.
        "years": one row per file (any number of paths).
        "variables": a single file (requires exactly one path); identical
        look to "years" with one file.
    weighting : {"weighted", "unweighted"}
        Weighting of the mean (weights = 1/noise_uncertainty**2).
    std_weighting : {"weighted", "unweighted"}
        Weighting of the std (same 1/noise_uncertainty**2 weights).
    min_count : int
        Minimum number of valid 8-minute samples in a bin for it to be shown.
        Empty/sparse bins are left blank.
    wnum_range : (float, float) | None
        Wavenumber range (cm^-1) to display, e.g. (600, 1400).
    months : int | sequence of int | None
        Calendar months (1-12) to include, e.g. (6, 7, 8). Applied to every
        file before binning. None (default) uses all data. Non-adjacent
        months leave a blank gap on the date axis.
    date_ticks : {"month", "10d"}
        Y-axis tick spacing (month starts, or the 1st/11th/21st of each month).
    qc : bool
        Add the narrow QC strip (qc_b + qc_g summed per time bin) to every
        row. Default True.
    qc_vlim : (float, float) | None
        Colour limits of the QC strip (default 0 to the maximum, shared).
    vlim, std_vlim : (float, float) | None
        Colour limits; default is a symmetric (mean) / zero-based (std)
        range from the ``percentile``-th percentile, shared across years.
    std_cmap, qc_cmap : str
        Colormaps for the std and QC panels.
    percentile : float
        Percentile used for automatic colour limits.
    units : str
        Radiance units for colorbar labels (1 RU = 1 mW / (m^2 sr cm^-1)).
    invert_time : bool
        If True (default) the earliest date is at the top.
    figsize : (w, h) | None
        Figure size in inches (automatic if None).
    dpi : int
        Resolution for the figure and saved file (default 300).
    save_path : str | None
        If given, the figure is saved here.
    show : bool
        Call plt.show().

    Returns
    -------
    matplotlib.figure.Figure
    """
    if paths is None:
        return _cli()
    if isinstance(paths, (str, bytes)) or hasattr(paths, "__fspath__"):
        paths = [paths]
    paths = list(paths)

    if sky not in VALID_SKY:
        raise ValueError(f"sky must be one of {VALID_SKY}")
    if layout not in VALID_LAYOUT:
        raise ValueError(f"layout must be one of {VALID_LAYOUT}")
    if date_ticks not in VALID_DATE_TICKS:
        raise ValueError(f"date_ticks must be one of {VALID_DATE_TICKS}")
    for w in (weighting, std_weighting):
        if w not in VALID_WEIGHTING:
            raise ValueError(f"weighting must be one of {VALID_WEIGHTING}")
    if months is not None:
        months = (months,) if np.isscalar(months) else tuple(months)
        if not all(isinstance(m, (int, np.integer)) and 1 <= m <= 12
                   for m in months):
            raise ValueError("months must be integers between 1 and 12")
    if layout == "variables" and len(paths) != 1:
        raise ValueError('layout="variables" needs exactly one path')

    want_qc = qc
    results = []
    for p in paths:
        r = _process_file(p, sky, timestep, weighting, std, want_qc,
                          min_count, wnum_range, months)
        # If a different weighting is requested for the std, recompute it.
        if std and std_weighting != weighting:
            _, r["std"] = _bin_stats_for(p, r, sky, timestep, std_weighting,
                                         min_count, wnum_range, months)
        results.append(r)

    if vlim is None:
        vlim = _auto_lim([r["mean"] for r in results], percentile, True)
    if qc and qc_vlim is None:
        qmax = max([np.nanmax(r["qc"]) for r in results
                    if np.isfinite(r["qc"]).any()] or [1.0])
        qc_vlim = (0.0, qmax if qmax > 0 else 1.0)
    if std and std_vlim is None:
        std_vlim = _auto_lim([r["std"] for r in results], percentile, False)

    rad_label = f"Radiance difference ({units})"
    std_label = f"Std of radiance difference ({units})"
    sky_txt = {"all": "all skies", "clear": "clear sky",
               "cloudy": "cloudy sky"}[sky]
    ts_txt = str(timestep)

    # Same panel structure for every row: radiance | (std) | (QC strip).
    nrows = len(results)
    ncols = 1 + int(std) + int(qc)
    ratios = [1.0] + ([1.0] if std else []) + ([0.1] if qc else [])
    if figsize is None:
        figsize = (6.5 * (1 + int(std)) + (3.0 if qc else 1.5),
                   3.8 * nrows + 1.8)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, dpi=dpi,
                             sharey="row", squeeze=False,
                             layout="constrained",
                             gridspec_kw={"width_ratios": ratios})
    for i, r in enumerate(results):
        k = 0
        mesh_mean = _panel(axes[i, k], r, "mean", cmap, vlim, date_ticks,
                           invert_time)
        axes[i, k].set_title(f"{r['label']} – {sky_txt}, {ts_txt} bins",
                             fontsize=10)
        axes[i, k].set_ylabel("Date")
        if std:
            k += 1
            mesh_std = _panel(axes[i, k], r, "std", std_cmap, std_vlim,
                              date_ticks, invert_time)
            axes[i, k].set_title("Std", fontsize=10)
        if qc:
            k += 1
            qax = axes[i, k]
            mesh_qc = qax.pcolormesh(
                [0, 1], r["t_edges"], np.ma.masked_invalid(r["qc"][:, None]),
                cmap=qc_cmap, vmin=qc_vlim[0], vmax=qc_vlim[1],
                shading="flat", rasterized=True)
            qax.set_xticks([])
            qax.set_ylim(r["t_edges"][0], r["t_edges"][-1])
            _format_date_axis(qax, date_ticks, invert_time)
            qax.set_title("QC", fontsize=10)
        for ax in axes[i, 1:]:
            ax.tick_params(labelleft=False)
        if i == nrows - 1:
            for j in range(ncols - int(qc)):
                axes[i, j].set_xlabel("Wavenumber (cm$^{-1}$)")
            if qc:
                axes[i, -1].set_xlabel("QC")

    # Shared colorbars: one per column, spanning all rows, at the bottom.
    k = 0
    fig.colorbar(mesh_mean, ax=axes[:, k], label=rad_label,
                 location="bottom", pad=0.02)
    if std:
        k += 1
        fig.colorbar(mesh_std, ax=axes[:, k], label=std_label,
                     location="bottom", pad=0.02)
    if qc:
        k += 1
        fig.colorbar(mesh_qc, ax=axes[:, k], location="bottom", pad=0.02,
                     label="QC-passing obs.\n(qc_b + qc_g)")

    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def _bin_stats_for(path, r, sky, timestep, weighting, min_count, wnum_range,
                   months=None):
    """Recompute std with a different weighting than the mean."""
    rr = _process_file(path, sky, timestep, weighting, True, False,
                       min_count, wnum_range, months)
    return rr["mean"], rr["std"]


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def _cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="NetCDF difference file(s)")
    ap.add_argument("--std", action="store_true", help="add std panel")
    ap.add_argument("--sky", default="all", choices=VALID_SKY)
    ap.add_argument("--cmap", default="RdBu_r")
    ap.add_argument("--timestep", default="1h")
    ap.add_argument("--layout", default="years", choices=VALID_LAYOUT)
    ap.add_argument("--weighting", default="weighted",
                    choices=VALID_WEIGHTING)
    ap.add_argument("--std-weighting", default="weighted",
                    choices=VALID_WEIGHTING)
    ap.add_argument("--min-count", type=int, default=1)
    ap.add_argument("--wnum-range", type=float, nargs=2, metavar=("LO", "HI"))
    ap.add_argument("--months", type=int, nargs="+", help="e.g. --months 6 7 8")
    ap.add_argument("--date-ticks", default="month", choices=VALID_DATE_TICKS)
    ap.add_argument("--vlim", type=float, nargs=2)
    ap.add_argument("--std-vlim", type=float, nargs=2)
    ap.add_argument("--no-qc", action="store_true", help="omit QC strip")
    ap.add_argument("--units", default="RU")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("-o", "--save-path")
    a = ap.parse_args(argv)
    return main(a.paths, std=a.std, sky=a.sky, cmap=a.cmap,
                timestep=a.timestep, layout=a.layout, weighting=a.weighting,
                std_weighting=a.std_weighting, min_count=a.min_count,
                wnum_range=tuple(a.wnum_range) if a.wnum_range else None,
                months=a.months, date_ticks=a.date_ticks,
                vlim=tuple(a.vlim) if a.vlim else None,
                std_vlim=tuple(a.std_vlim) if a.std_vlim else None,
                qc=not a.no_qc, units=a.units, dpi=a.dpi, save_path=a.save_path,
                show=a.save_path is None)


if __name__ == "__main__":
    _cli()
