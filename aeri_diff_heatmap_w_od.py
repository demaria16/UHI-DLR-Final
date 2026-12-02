"""
aeri_diff_heatmap.py
====================
Heatmaps of AERI radiance differences (file1 - file2) as a function of
wavenumber (x-axis) and date (y-axis), averaged into time bins.

* Mean per bin: weighted mean with weights = 1 / noise_uncertainty**2
  (or a plain mean if ``weighting="unweighted"``).
* Optional second panel (to the right): standard deviation of the differences
  per wavenumber per time bin.
* Optional LINE PROFILE (``line_range``, ``line_type``, ``line_envelope``):
  a narrow column (width ``met_width``) to the right of std showing, for every
  time bin, the mean or sum over the chosen wavenumbers of the mean panel,
  with an uncertainty band (same look as in diurnal.py).
* Optional QC panel: sum of qc_b + qc_g inside each time bin.
* Optional OPTICAL-DEPTH SCREENING (``od_id``, ``od_id_var``): a CSV (or
  array) with one True/False (1/0) per wavenumber of the files' full axis;
  False wavenumbers are blanked in the chosen outputs ("radiance", "line",
  "std" or "all").
* Optional METEOROLOGICAL strips, to the LEFT of everything else
  (``met_paths`` + ``met_var``): one narrow strip per met variable, binned
  with the same time bins (never finer than the hourly met resolution) as a
  weighted mean with weights 1/alpha**2. With several variables the first
  one is drawn to the right of the second. Two met files give first - second
  (alpha added in quadrature). Needs met_var_regressions.py in the same
  folder. WindDir is not supported (circular variable).
* Bin convention (``bin_closed``): "right" (default) bins are (T, T+dt]
  labelled by their left edge T, as in the met files, so a sample at exactly
  hh:00 belongs to the previous bin; "left" gives [T, T+dt).
* Bin size is set with ``timestep`` ("1h" default, e.g. "4h", "30min", "1d").

Only ``radiance_difference``, ``noise_uncertainty`` (and ``qc_b``/``qc_g``) are
read; ``systematic_uncertainty`` is never touched.

Usage from Python
-----------------
    from aeri_diff_heatmap import main
    fig = main("diffs_2023.nc", std=True, sky="clear", timestep="4h")
    fig = main(["diffs_2023.nc", "diffs_2024.nc"], std=True)         # one row per year
    fig = main("diffs_2023.nc", std=True, layout="variables")         # radiance | std | QC
    fig = main("diffs_2023.nc", std=True, line_range=(900, 1100),
               od_id="od_mask.csv", od_id_var=["radiance", "line"])

Usage from the command line
---------------------------
    python aeri_diff_heatmap.py diffs_2023.nc --std --sky clear --timestep 4h -o out.png
    python aeri_diff_heatmap.py diffs_2023.nc --line-range 900 1100 --line-type mean \\
        --od-id od_mask.csv --od-id-var radiance line -o out.png

Weighted standard deviation
---------------------------
Uses the reliability-weights estimator
    var = sum(w (x - mu)^2) / (sum(w) - sum(w^2) / sum(w)),
which reduces to the usual ddof=1 sample variance when all weights are equal,
so the weighted and unweighted panels are directly comparable. Bins with fewer
than 2 valid samples have no standard deviation (shown blank).
"""

import argparse
import warnings
from contextlib import ExitStack

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy import sparse

try:                       # met strips reuse the loader from the regressions
    from met_var_regressions import (MET_UNITS, UNSUPPORTED_MET_VARS,
                                     UnsupportedMetVarError, _load_met,
                                     met_unit_label)
except ImportError:        # only needed if met strips are requested
    _load_met = met_unit_label = None

try:                       # difference of two raw files (aeri_pairs.py)
    from aeri_pairs import AeriPair
except ImportError:
    class AeriPair:        # placeholder when aeri_pairs.py is missing
        pass

VALID_SKY = ("all", "clear", "cloudy")
VALID_WEIGHTING = ("weighted", "unweighted")
VALID_LAYOUT = ("years", "variables")
VALID_DATE_TICKS = ("month", "10d")
VALID_OD_VARS = ("radiance", "line", "std", "all")


# --------------------------------------------------------------------------- #
# Optical-depth screening (copied from met_var_regressions.py)
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# Binning / statistics
# --------------------------------------------------------------------------- #
def _bin_stats(d_da, s_da, bin_idx, nbins, weighted, want_std, min_count,
               chunk=256):
    """Per-bin (weighted) mean, std and number of valid samples for every
    wavenumber.

    d_da, s_da : DataArrays with dims (time, wavenumber) (lazy is fine).
    Processed in wavenumber chunks to keep memory low.
    """
    nt, nwn = d_da.shape
    # Sparse indicator matrix: (nbins x nt); M @ x sums x over each time bin.
    M = sparse.csr_matrix((np.ones(nt), (bin_idx, np.arange(nt))),
                          shape=(nbins, nt))
    mean = np.full((nbins, nwn), np.nan)
    std = np.full((nbins, nwn), np.nan) if want_std else None
    nobs = np.zeros((nbins, nwn))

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
        nobs[:, j0:j1] = n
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
    return mean, std, nobs


def _edges_from_centres(c):
    c = np.asarray(c, dtype=float)
    if c.size == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5])
    mid = 0.5 * (c[1:] + c[:-1])
    return np.concatenate([[c[0] - (c[1] - c[0]) / 2], mid,
                           [c[-1] + (c[-1] - c[-2]) / 2]])


def _process_file(path, sky, timestep, weighting, want_std, want_qc,
                  min_count, wnum_range, months=None, bin_closed="right",
                  brightness_temp=False, od_id=None):
    """Load one file lazily and return binned arrays + axes."""
    if isinstance(path, AeriPair):
        return _process_pair(path, sky, timestep, weighting, want_std,
                             want_qc, min_count, wnum_range, months,
                             bin_closed, brightness_temp, od_id)
    td = pd.Timedelta(timestep)
    with xr.open_dataset(path) as ds:
        if sky not in ds["cloud_type"].values:
            raise ValueError(f"sky='{sky}' not found in {path}")
        # Only the variables we need (systematic_uncertainty is never read).
        sub = ds[["radiance_difference", "noise_uncertainty"]].sel(
            cloud_type=sky)

        wn = ds["wavenumber"].values
        # od mask on the FULL axis, before any cropping
        od_ok = None if od_id is None else _load_od_mask(od_id, len(wn))
        if wnum_range is not None:
            lo, hi = wnum_range
            idx = np.where((wn >= lo) & (wn <= hi))[0]
            if idx.size == 0:
                raise ValueError(f"No wavenumbers within {wnum_range}")
            sl = slice(int(idx[0]), int(idx[-1]) + 1)
            sub = sub.isel(wavenumber=sl)
            wn = wn[sl]
            if od_ok is not None:
                od_ok = od_ok[sl]

        time = pd.DatetimeIndex(ds["time"].values)
        keep = np.asarray(~time.isna())
        if months is not None:
            keep &= np.asarray(time.month.isin(months))
            if not keep.any():
                raise ValueError(f"No data in months {tuple(months)} in {path}")
        if not keep.all():
            sub = sub.isel(time=np.where(keep)[0])
            time = time[keep]

        # Bin k is labelled by its left edge origin + k*td.
        #  "right": (T, T+td]  -> a sample exactly on T+td goes to bin T
        #                         (same convention as the met files).
        #  "left" : [T, T+td)
        td_ns = td.value
        if bin_closed == "right":
            origin = (time.min() - pd.Timedelta(1, "ns")).floor(td)
        else:
            origin = time.min().floor(td)
        delta = (time - origin).to_numpy().astype(
            "timedelta64[ns]").astype(np.int64)
        if bin_closed == "right":
            bin_idx = (delta + td_ns - 1) // td_ns - 1      # ceil(delta/td)-1
        else:
            bin_idx = delta // td_ns
        nbins = int(bin_idx.max()) + 1
        edges = pd.date_range(origin, periods=nbins + 1, freq=td)

        mean, std, nobs = _bin_stats(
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
    return dict(mean=mean, std=std, n=nobs, wn=wn, od_ok=od_ok, qc=qc,
                wn_edges=_edges_from_centres(wn),
                t_edges=mdates.date2num(edges.to_pydatetime()), label=label,
                path=str(path), origin=origin, nbins=nbins, td=td)


# --------------------------------------------------------------------------- #
# Plot helpers
# --------------------------------------------------------------------------- #
def _process_pair(spec, sky, timestep, weighting, want_std, want_qc,
                  min_count, wnum_range, months, bin_closed, brightness_temp,
                  od_id=None):
    """Like _process_file for an AeriPair: difference of two RAW files
    (file1 - file2), optionally in brightness temperature (each file converted
    first). Rows are read in small wavenumber chunks (64) to keep memory low."""
    td = pd.Timedelta(timestep)
    with ExitStack() as stack:
        pr = spec.open(stack)
        wn = pr.wn
        od_ok = None if od_id is None else _load_od_mask(od_id, len(wn))
        if wnum_range is None:
            sl = slice(0, len(wn))
        else:
            idx = np.where((wn >= wnum_range[0]) & (wn <= wnum_range[1]))[0]
            if idx.size == 0:
                raise ValueError(f"No wavenumbers within {wnum_range}")
            sl = slice(int(idx[0]), int(idx[-1]) + 1)
        wn = wn[sl]
        if od_ok is not None:
            od_ok = od_ok[sl]

        time = pd.DatetimeIndex(pr.t)
        keep = np.asarray(~time.isna())
        if months is not None:
            keep &= np.asarray(time.month.isin(months))
            if not keep.any():
                raise ValueError(f"No data in months {tuple(months)}")
        rows = np.where(keep)[0]
        time = time[keep]

        # Same bin convention as _process_file.
        td_ns = td.value
        if bin_closed == "right":
            origin = (time.min() - pd.Timedelta(1, "ns")).floor(td)
        else:
            origin = time.min().floor(td)
        delta = (time - origin).to_numpy().astype(
            "timedelta64[ns]").astype(np.int64)
        bin_idx = ((delta + td_ns - 1) // td_ns - 1 if bin_closed == "right"
                   else delta // td_ns)
        nbins = int(bin_idx.max()) + 1
        edges = pd.date_range(origin, periods=nbins + 1, freq=td)

        mask = pr.sky_mask(sky)[rows]            # sky filter as a data mask
        d_view, s_view = pr.views(rows, sl, mask, brightness_temp)
        mean, std, nobs = _bin_stats(
            d_view, s_view, bin_idx, nbins, weighted=(weighting == "weighted"),
            want_std=want_std, min_count=min_count, chunk=64)

        qc = None
        if want_qc:
            tot = pr.qc_sum()[rows]
            fin = (np.isfinite(pr.qc1[rows]) | np.isfinite(pr.qc2[rows])
                   ).astype(float)
            M = sparse.csr_matrix(
                (np.ones(len(time)), (bin_idx, np.arange(len(time)))),
                shape=(nbins, len(time)))
            qsum, qcnt = M @ tot, M @ fin
            qc = np.where(qcnt > 0, qsum, np.nan)

    years = sorted(set(time.year))
    label = str(years[0]) if len(years) == 1 else f"{years[0]}\u2013{years[-1]}"
    return dict(mean=mean, std=std, n=nobs, wn=wn, od_ok=od_ok, qc=qc,
                wn_edges=_edges_from_centres(wn),
                t_edges=mdates.date2num(edges.to_pydatetime()), label=label,
                path=str(spec), origin=origin, nbins=nbins, td=td)


def _bin_index(time, td, bin_closed):
    """(origin, nbins, bin_idx) with the same bin convention as _process_file."""
    td_ns = td.value
    if bin_closed == "right":
        origin = (time.min() - pd.Timedelta(1, "ns")).floor(td)
    else:
        origin = time.min().floor(td)
    delta = (time - origin).to_numpy().astype("timedelta64[ns]").astype(np.int64)
    bin_idx = ((delta + td_ns - 1) // td_ns - 1 if bin_closed == "right"
               else delta // td_ns)
    return origin, int(bin_idx.max()) + 1, bin_idx


def _ref_index(origin, nbins, td, step):
    """Index of every bin on a reference LEAP year (2000): same calendar date
    and time of day, whatever the year. `step` (td in s) divides 24 h."""
    starts = pd.date_range(origin, periods=nbins, freq=td)
    ref = pd.to_datetime(pd.DataFrame({
        "year": 2000, "month": starts.month, "day": starts.day,
        "hour": starts.hour, "minute": starts.minute,
        "second": starts.second}))
    return np.asarray((ref - pd.Timestamp("2000-01-01")) // td, dtype=np.int64)


def _open_source(stack, path, sky, timestep, months, wnum_range, bin_closed,
                 brightness_temp, want_qc, od_id=None):
    """Lazy source for pooling (plain difference file or AeriPair): lazy
    d / sigma arrays, the time bins and the QC sums per sample."""
    td = pd.Timedelta(timestep)
    if isinstance(path, AeriPair):
        pr = path.open(stack)
        wn = pr.wn
        time = pd.DatetimeIndex(pr.t)
    else:
        ds = stack.enter_context(xr.open_dataset(path))
        wn = ds["wavenumber"].values
        time = pd.DatetimeIndex(ds["time"].values)
    od_ok = None if od_id is None else _load_od_mask(od_id, len(wn))
    if wnum_range is None:
        sl = slice(0, len(wn))
    else:
        idx = np.where((wn >= wnum_range[0]) & (wn <= wnum_range[1]))[0]
        if idx.size == 0:
            raise ValueError(f"No wavenumbers within {wnum_range}")
        sl = slice(int(idx[0]), int(idx[-1]) + 1)
    if od_ok is not None:
        od_ok = od_ok[sl]
    keep = np.asarray(~time.isna())
    if months is not None:
        keep &= np.asarray(time.month.isin(months))
        if not keep.any():
            raise ValueError(f"No data in months {tuple(months)}")
    rows = np.where(keep)[0]
    time = time[keep]
    origin, nbins, bin_idx = _bin_index(time, td, bin_closed)
    if isinstance(path, AeriPair):
        d_da, s_da = pr.views(rows, sl, pr.sky_mask(sky)[rows], brightness_temp)
        qc = ((pr.qc_sum()[rows], (np.isfinite(pr.qc1[rows])
               | np.isfinite(pr.qc2[rows])).astype(float)) if want_qc else None)
    else:
        sub = ds[["radiance_difference", "noise_uncertainty"]].sel(
            cloud_type=sky).isel(wavenumber=sl)
        if not keep.all():
            sub = sub.isel(time=rows)
        d_da, s_da = sub["radiance_difference"], sub["noise_uncertainty"]
        qc = None
        if want_qc:
            qb = ds["qc_b"].values.astype(float)[keep]
            qg = ds["qc_g"].values.astype(float)[keep]
            qc = (np.nansum(np.vstack([qb, qg]), axis=0),
                  (np.isfinite(qb) | np.isfinite(qg)).astype(float))
    return dict(d_da=d_da, s_da=s_da, bin_idx=bin_idx, nbins=nbins,
                origin=origin, td=td, wn=wn[sl], time=time, qc=qc, od=od_ok)


def _sums(d, s, bin_idx, nbins, weighted):
    """Additive per-bin sums (S0, S1, S2, W2, N) for one wavenumber chunk."""
    valid = np.isfinite(d)
    if weighted:
        valid &= np.isfinite(s) & (s > 0)
    w = np.zeros_like(d)
    w[valid] = 1.0 / s[valid] ** 2 if weighted else 1.0
    d0 = np.where(valid, d, 0.0)
    M = sparse.csr_matrix((np.ones(d.shape[0]), (bin_idx, np.arange(d.shape[0]))),
                          shape=(nbins, d.shape[0]))
    return (M @ w, M @ (w * d0), M @ (w * d0 * d0), M @ (w * w),
            M @ valid.astype(float))


def _process_pooled(paths, sky, timestep, weighting, want_std, want_qc,
                    min_count, wnum_range, months, bin_closed, brightness_temp,
                    pool_weighting, met_data=None, chunk=32, od_id=None):
    """All years pooled onto ONE reference year (date x wavenumber).

    Every bin is mapped to the same calendar date / time of day of the
    reference leap year 2000. pool_weighting "hours": each observation counts
    by its own weight (years with more data weigh more). "equal_years": the
    weights of each file (year) are rescaled per cell so all years have the
    same total weight (factor S0_total / (F * S0_year)); the QC strip is the
    sum over years and a met strip the mean of the yearly values."""
    td = pd.Timedelta(timestep)
    step = int(td.total_seconds())
    if step <= 0 or 86400 % step:
        raise ValueError("pool_years needs a timestep that divides 24 h "
                         "evenly (e.g. '1h', '30min', '4h')")
    nref = 366 * 86400 // step
    weighted = weighting == "weighted"
    with ExitStack() as stack:
        srcs = [_open_source(stack, p, sky, timestep, months, wnum_range,
                             bin_closed, brightness_temp, want_qc, od_id)
                for p in paths]
        wn = srcs[0]["wn"]
        for s_ in srcs[1:]:
            if len(s_["wn"]) != len(wn) or not np.allclose(s_["wn"], wn):
                raise ValueError("Files have different wavenumber grids")
        for s_ in srcs:
            s_["ref"] = _ref_index(s_["origin"], s_["nbins"], td, step)
        nw = wn.size
        mean = np.full((nref, nw), np.nan)
        std = np.full((nref, nw), np.nan)
        n_obs = np.zeros((nref, nw))
        for j0 in range(0, nw, chunk):
            j1 = min(j0 + chunk, nw)
            c = j1 - j0
            acc = ([np.zeros((nref, c)) for _ in range(5)]
                   if pool_weighting == "hours" else None)
            per = []
            for s_ in srcs:
                d = np.asarray(s_["d_da"].isel(wavenumber=slice(j0, j1)).values,
                               float)
                sg = (np.asarray(s_["s_da"].isel(wavenumber=slice(j0, j1)).values,
                                 float) if weighted else d)
                parts = _sums(d, sg, s_["bin_idx"], s_["nbins"], weighted)
                if acc is not None:
                    for a_, x_ in zip(acc, parts):
                        np.add.at(a_, s_["ref"], x_)
                else:
                    yr = [np.zeros((nref, c)) for _ in range(5)]
                    for a_, x_ in zip(yr, parts):
                        np.add.at(a_, s_["ref"], x_)
                    per.append(yr)
            if acc is None:                        # equal weight per year
                S = [np.stack([p_[i] for p_ in per]) for i in range(5)]
                with np.errstate(all="ignore"):
                    has = S[0] > 0
                    k = np.where(has, S[0].sum(0) / np.maximum(has.sum(0), 1)
                                 / np.where(has, S[0], 1.0), 0.0)
                acc = [(k * S[0]).sum(0), (k * S[1]).sum(0), (k * S[2]).sum(0),
                       (k * k * S[3]).sum(0), S[4].sum(0)]
                del S, per
            S0, S1, S2, W2, N = acc
            n_obs[:, j0:j1] = N
            with np.errstate(all="ignore"):
                m_ = S1 / S0
                den = S0 - W2 / S0
                v_ = (S2 - S1 * S1 / S0) / den
            ok = (N >= min_count) & (S0 > 0)
            mean[:, j0:j1] = np.where(ok, m_, np.nan)
            std[:, j0:j1] = np.where(ok & (N >= 2) & (den > 1e-9 * S0),
                                     np.sqrt(np.clip(v_, 0, None)), np.nan)

        qc = None
        if want_qc:
            qsum, qcnt = np.zeros(nref), np.zeros(nref)
            for s_ in srcs:
                tot, fin = s_["qc"]
                M = sparse.csr_matrix(
                    (np.ones(len(tot)), (s_["bin_idx"], np.arange(len(tot)))),
                    shape=(s_["nbins"], len(tot)))
                np.add.at(qsum, s_["ref"], M @ tot)
                np.add.at(qcnt, s_["ref"], M @ fin)
            qc = np.where(qcnt > 0, qsum, np.nan)

        # Met strips: binned per year (never finer than 1 h), then pooled.
        met_out = {}
        if met_data:
            met_td = max(td, pd.Timedelta("1h"))
            met_step = int(met_td.total_seconds())
            nref_m = 366 * 86400 // met_step
            met_edges = mdates.date2num(pd.date_range(
                "2000-01-01", periods=nref_m + 1, freq=met_td).to_pydatetime())
            for v, md in met_data.items():
                S0m, S1m = np.zeros(nref_m), np.zeros(nref_m)
                sm, cm = np.zeros(nref_m), np.zeros(nref_m)
                for s_ in srcs:
                    _, mv, w0, m_org = _bin_met(md, s_["origin"], s_["nbins"],
                                                td, months, return_weight=True)
                    rm = _ref_index(m_org, mv.size, met_td, met_step)
                    okm = np.isfinite(mv)
                    np.add.at(S0m, rm[okm], w0[okm])
                    np.add.at(S1m, rm[okm], (w0 * mv)[okm])
                    np.add.at(sm, rm[okm], mv[okm])
                    np.add.at(cm, rm[okm], 1.0)
                with np.errstate(all="ignore"):
                    pooled = (np.where(S0m > 0, S1m / S0m, np.nan)
                              if pool_weighting == "hours"
                              else np.where(cm > 0, sm / cm, np.nan))
                met_out[v] = (met_edges, pooled)

        yrs = sorted({int(y) for s_ in srcs for y in s_["time"].year.unique()})
        label = (f"{yrs[0]}–{yrs[-1]}" if len(yrs) > 1 else str(yrs[0])
                 ) + (" pooled (equal years)" if pool_weighting == "equal_years"
                      else " pooled")
        t_edges = mdates.date2num(pd.date_range(
            "2000-01-01", periods=nref + 1, freq=td).to_pydatetime())
        od_ok = srcs[0]["od"]
    return dict(mean=mean, std=std, n=n_obs, wn=wn, od_ok=od_ok, qc=qc,
                wn_edges=_edges_from_centres(wn),
                t_edges=t_edges, label=label, path="pooled",
                origin=pd.Timestamp("2000-01-01"), nbins=nref, td=td,
                met=met_out, pooled=True)


def _line_profile(r, line_range, line_type="mean", envelope="sem", keep=None):
    """Line over a wavenumber range, per time bin, from the UNSCREENED mean
    cube of one result `r` (same method as diurnal.py).

    line_range : number (single wavenumber, snapped to the nearest one),
        (lo, hi) pair (snapped to the nearest wavenumbers at both ends) or
        "all" (every wavenumber in `r`).
    line_type : "mean" or "sum" over the selected wavenumbers.
    envelope : "sem" -> +-1 standard error, std/sqrt(n_obs), per wavenumber
        "std" -> +-1 std of the observations in the bin, per wavenumber
        and then combined over the range exactly like the line itself.
        Neighbouring wavenumbers are strongly correlated, so averaging the
        per-wavenumber widths is the (conservative) fully-correlated case:
        an upper bound on the true uncertainty of the band mean/sum.
    keep : optional bool array over the wavenumbers of `r` (od_id screening):
        False wavenumbers are excluded; a sum then scales with the number of
        kept wavenumbers.

    Returns val, unc (nbins,), a text description of the range and the
    number of wavenumbers used.
    """
    if line_type not in ("mean", "sum"):
        raise ValueError("line_type must be 'mean' or 'sum'")
    if envelope not in ("sem", "std"):
        raise ValueError("line_envelope must be 'sem' or 'std'")
    wn = r["wn"]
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

    m = r["mean_full"][:, sl]
    sd = r["std_env"][:, sl]
    n = r["n"][:, sl]
    if keep is not None:                      # od_id screening of the line
        kk = np.asarray(keep, bool)[sl]
        m = np.where(kk[None, :], m, np.nan)
        sd = np.where(kk[None, :], sd, np.nan)
        nsel = int(kk.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        unc_k = sd / np.sqrt(n) if envelope == "sem" else sd
    unc_k = np.where(n > 0, unc_k, np.nan)

    # sum = nsel x mean of the valid wavenumbers (a missing wavenumber in a
    # bin is filled with the band mean instead of silently lowering the sum)
    scale = nsel if line_type == "sum" else 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN slices
        val = np.nanmean(m, axis=1) * scale
        unc = np.nanmean(unc_k, axis=1) * scale
    text = (f"{wn[i0]:.1f} cm$^{{-1}}$" if i0 == i1
            else f"{wn[i0]:.0f}\u2013{wn[i1]:.0f} cm$^{{-1}}$")
    return val, unc, text, nsel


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


def _format_date_axis(ax, date_ticks, invert, pooled=False):
    ax.yaxis_date()
    if date_ticks == "month":
        ax.yaxis.set_major_locator(mdates.MonthLocator())
        ax.yaxis.set_major_formatter(
            mdates.DateFormatter("%b" if pooled else "%b %Y"))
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
    _format_date_axis(ax, date_ticks, invert, res.get("pooled", False))
    return mesh


def _bin_met(met, origin, nbins, td, months, return_weight=False):
    """Bin hourly met values onto the heatmap's time bins.

    Weighted mean with weights 1/alpha**2 (alpha = uncertainty of each hourly
    value). Bins are never finer than the 1 h met resolution: for td < 1 h
    the strip simply shows the hourly values (1 h bins). Each hourly value is
    assigned to the bin containing its left-edge label, which matches the
    met files' (T, T+1h] convention. Returns (bin edges as date numbers,
    binned values with NaN where there is no valid met data).
    """
    index, x, sx, valid = met
    met_td = max(td, pd.Timedelta("1h"))
    met_origin = origin.floor(met_td)
    nb = int(np.ceil((origin + nbins * td - met_origin) / met_td))
    idx = np.asarray((index - met_origin) // met_td, dtype=np.int64)
    ok = valid & (idx >= 0) & (idx < nb)
    if months is not None:
        ok &= np.asarray(index.month.isin(months))
    w = 1.0 / sx[ok] ** 2
    S0 = np.bincount(idx[ok], weights=w, minlength=nb)
    S1 = np.bincount(idx[ok], weights=w * x[ok], minlength=nb)
    mean = np.where(S0 > 0, S1 / np.where(S0 > 0, S0, 1.0), np.nan)
    edges = pd.date_range(met_origin, periods=nb + 1, freq=met_td)
    if return_weight:        # also the summed weights and the bin origin
        return (mdates.date2num(edges.to_pydatetime()), mean, S0,
                met_origin)
    return mdates.date2num(edges.to_pydatetime()), mean


def _met_cmaps(param, n, two_files):
    """One colormap per met var: None -> viridis (one file) or diverging
    RdBu_r (two files, first - second); a str applies to all; a list gives
    one per variable (in the order the variables were given)."""
    if param is None:
        return [("RdBu_r" if two_files else "viridis")] * n
    if isinstance(param, str):
        return [param] * n
    param = list(param)
    if len(param) != n:
        raise ValueError("met_cmap must be a string or one entry per met_var")
    return param


def _met_limits(param, n, binned, two_files, percentile):
    """One (vmin, vmax) per met var, shared across years. Automatic limits:
    2nd-98th percentile (one file) or symmetric about zero (two files)."""
    if param is not None:
        arr = list(param)
        if len(arr) == 2 and all(np.isscalar(a) for a in arr):
            return [tuple(arr)] * n                  # same limits for all
        if len(arr) != n:
            raise ValueError("met_vlim must be (vmin, vmax) or one pair per var")
        return [tuple(a) for a in arr]
    lims = []
    for vals in binned:
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            lims.append((-1.0, 1.0)); continue
        if two_files:
            v = np.percentile(np.abs(vals), percentile)
            v = v if v > 0 else 1.0
            lims.append((-v, v))
        else:
            lo, hi = np.percentile(vals, [100 - percentile, percentile])
            if hi <= lo:                              # constant field
                lo, hi = lo - 1.0, hi + 1.0
            lims.append((lo, hi))
    return lims


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(paths=None, std=False, qc=False, sky="all", cmap="RdBu_r", timestep="1h",
         layout="years", weighting="weighted", std_weighting="weighted",
         min_count=1, wnum_range=None, months=None, date_ticks="month", vlim=None,
         std_vlim=None, qc_vlim=None, std_cmap="viridis", qc_cmap="cividis", percentile=98,
         units="RU", invert_time=True, figsize=None, dpi=300,
         save_path=None, show=False, met_paths=None, met_var=None,
         met_cmap=None, met_vlim=None, met_time_offset_hours=0.0, site=None,
         bin_closed="right", met_width=0.2, met_kelvin=False,
         brightness_temp=False, pool_years=False, pool_weighting="hours",
         line_range=None, line_type="mean", line_envelope="sem",
         od_id=None, od_id_var=None):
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
        Every row has the same structure, radiance | std | line | QC strip,
        sharing the date axis, with ONE colorbar per column, shared across all
        rows and placed at the bottom of the figure.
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
        row. Default False.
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
    line_range : None | number | (lo, hi) | "all"
        None (default): no line chart. A single wavenumber (snapped to the
        nearest one), a (lo, hi) pair in cm^-1 (snapped to the nearest
        wavenumbers) or "all" (whole spectrum). Should lie inside wnum_range.
    line_type : {"mean", "sum"}
        Mean or sum of the mean panel over line_range, for every time bin.
        Drawn in a narrow column (width = met_width) to the right of std:
        negative values left, positive right, purple line, grey-purple band.
    line_envelope : {"sem", "std"}
        Band around the line: "sem" (default, +-1 standard error,
        std/sqrt(n_obs)) or "std" (+-1 std of the observations). Wavenumbers
        are correlated, so the band is an upper bound (see _line_profile).
        The band always uses the std of the main ``weighting``.
    od_id : path | array | None
        Optical-depth screening: one True/False (or 1/0) per wavenumber of the
        files' FULL axis (CSV path, single column or row, one header cell
        tolerated; or an array). False/0 wavenumbers are blanked in the
        outputs chosen by od_id_var. Applied before wnum_range cropping.
    od_id_var : None | "radiance" | "line" | "std" | "all" | sequence
        Which outputs are screened: the mean heatmap ("radiance"), the line
        profile ("line": screened wavenumbers are left out of the mean/sum,
        and a sum scales with the number of kept wavenumbers) and/or the std
        panel ("std"); "all" = all three. Default None: if od_id is given,
        behaves like "all". Giving od_id_var without od_id raises an error.
    met_paths : path or [path1, path2] or None
        Met file(s) (Gault or UQAM format). One file: the variable itself;
        two files: first - second. None (default): no met strips.
    met_var : str or list of str
        Met variable(s) to show, e.g. "MeanTemp" or ["MeanTemp", "MeanSH"].
        One narrow strip per variable at the far left; the FIRST variable is
        drawn to the right of the second. "WindDir" is not supported.
    met_cmap : str or list or None
        Colormap(s) for the met strips (None: viridis for one file,
        diverging RdBu_r for two). A list gives one entry per met_var.
    met_vlim : (vmin, vmax) or list of pairs or None
        Colour limits of the met strips (None: 2nd-98th percentile, or
        symmetric about zero for two files; shared across years).
    met_time_offset_hours : float
        Shift added to met times if they are not UTC (default 0).
    site : str or None
        Met-file site (only needed if a file contains several).
    bin_closed : {"right", "left"}
        "right" (default): bins are (T, T+dt] labelled by left edge T, like
        the met files, so a sample at exactly hh:00 belongs to the previous
        bin. "left": [T, T+dt). Applies to the whole heatmap.
    met_width : float
        Width of each met strip (and of the line chart) relative to the
        radiance panel (default 0.2).
    met_kelvin : bool
        Show MeanTemp in K (adds 273.15; no effect on a two-file difference).
    brightness_temp : bool
        Plot the brightness temperature difference of two RAW files: pass
        AeriPair(file1, file2) objects (aeri_pairs.py) as `paths`; each file
        is converted to brightness temperature first, then differenced.
    pool_years : bool
        Pool all files (years) into ONE panel on a common calendar-year axis
        (date, month ticks, no year): every bin is mapped to the same date and
        time of day of a reference leap year. timestep must divide 24 h.
        std_weighting must equal weighting in this mode.
    pool_weighting : {"hours", "equal_years"}
        How the years are combined when pool_years=True. "hours" (default):
        each observation counts by its own weight (years with more data
        weigh more). "equal_years": each file (year) gets the same total
        weight in every (date, wavenumber) cell; QC counts are summed and a
        met strip is the mean of the yearly values.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if paths is None:
        return _cli()
    if isinstance(paths, (str, bytes, AeriPair)) or hasattr(paths, "__fspath__"):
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
    if layout == "variables" and len(paths) != 1 and not pool_years:
        raise ValueError('layout="variables" needs exactly one path')

    if bin_closed not in ("right", "left"):
        raise ValueError('bin_closed must be "right" or "left"')
    if pool_weighting not in ("hours", "equal_years"):
        raise ValueError('pool_weighting must be "hours" or "equal_years"')
    if line_type not in ("mean", "sum"):
        raise ValueError("line_type must be 'mean' or 'sum'")
    if line_envelope not in ("sem", "std"):
        raise ValueError("line_envelope must be 'sem' or 'std'")
    line_on = line_range is not None
    od_vars = _od_vars(od_id, od_id_var)
    if pool_years and std and std_weighting != weighting:
        raise ValueError("pool_years needs std_weighting == weighting")
    if brightness_temp:
        if not all(isinstance(p, AeriPair) for p in paths):
            raise ValueError(
                "brightness_temp needs AeriPair(file1, file2) inputs (two raw "
                "files): a brightness temperature difference cannot be "
                "computed from a prebuilt radiance difference file.")
        units = "K"                          # shown in the colorbar labels

    # ---- optional met strips: validate and load before the heavy work ------
    met_vars, met_data, two_files = [], {}, False
    td = pd.Timedelta(timestep)
    if met_paths is not None or met_var is not None:
        if met_paths is None or met_var is None:
            raise ValueError("met_paths and met_var must be given together")
        if _load_met is None:
            raise ImportError("met strips need met_var_regressions.py in the "
                              "same folder as this script")
        met_vars = [met_var] if isinstance(met_var, str) else list(met_var)
        for v in met_vars:
            if v in UNSUPPORTED_MET_VARS:
                raise UnsupportedMetVarError(
                    f"met_var '{v}' is not supported: it is an angle with a "
                    "0/360 degree wrap-around, so it cannot be averaged or "
                    "differenced linearly.")
        mp = ([met_paths] if isinstance(met_paths, (str, bytes))
              or hasattr(met_paths, "__fspath__") else list(met_paths))
        two_files = len(mp) == 2
        if td < pd.Timedelta("1h"):
            warnings.warn("timestep is shorter than the 1 h met resolution: "
                          "the met strips show the hourly values.")
        elif (td % pd.Timedelta("1h")) != pd.Timedelta(0):
            raise ValueError("with met strips, timestep must be a whole "
                             "number of hours (or shorter than 1 h)")
        met_data = {v: _load_met(mp, v, site, met_time_offset_hours,
                                 met_kelvin)
                    for v in met_vars}

    want_qc = qc
    need_std = std or line_on                 # the line band needs the std
    results = []
    if pool_years:
        results.append(_process_pooled(
            paths, sky, timestep, weighting, need_std, want_qc, min_count,
            wnum_range, months, bin_closed, brightness_temp, pool_weighting,
            met_data if met_vars else None, od_id=od_id))
    for p in ([] if pool_years else paths):
        r = _process_file(p, sky, timestep, weighting, need_std, want_qc,
                          min_count, wnum_range, months, bin_closed,
                          brightness_temp, od_id)
        r["std_env"] = r["std"]               # std of the main weighting
        # If a different weighting is requested for the std, recompute it.
        if std and std_weighting != weighting:
            _, r["std"] = _bin_stats_for(p, r, sky, timestep, std_weighting,
                                         min_count, wnum_range, months,
                                         bin_closed, brightness_temp)
        # Bin each met variable onto this file's time grid.
        r["met"] = {v: _bin_met(met_data[v], r["origin"], r["nbins"], td,
                                months) for v in met_vars}
        results.append(r)

    # ---- od_id screening of the displayed arrays ----------------------------
    for r in results:
        r.setdefault("std_env", r["std"])
        r["mean_full"] = r["mean"]            # unscreened (used by the line)
        ok = r.get("od_ok")
        if ok is not None:
            if "radiance" in od_vars:
                r["mean"] = np.where(ok[None, :], r["mean"], np.nan)
            if "std" in od_vars and r["std"] is not None:
                r["std"] = np.where(ok[None, :], r["std"], np.nan)

    if vlim is None:
        vlim = _auto_lim([r["mean"] for r in results], percentile, True)
    if qc and qc_vlim is None:
        qmax = max([np.nanmax(r["qc"]) for r in results
                    if np.isfinite(r["qc"]).any()] or [1.0])
        qc_vlim = (0.0, qmax if qmax > 0 else 1.0)
    if std and std_vlim is None:
        std_vlim = _auto_lim([r["std"] for r in results], percentile, False)

    # ---- line chart: values, envelope and shared x-limits ------------------
    if line_on:
        for r in results:
            keep = r["od_ok"] if ("line" in od_vars
                                  and r.get("od_ok") is not None) else None
            r["line"] = _line_profile(r, line_range, line_type, line_envelope,
                                      keep)
        allv = np.concatenate([np.concatenate([
            np.where(np.isfinite(r["line"][1]), r["line"][0] - r["line"][1],
                     r["line"][0]),
            np.where(np.isfinite(r["line"][1]), r["line"][0] + r["line"][1],
                     r["line"][0])]) for r in results])
        allv = allv[np.isfinite(allv)]
        a = np.abs(allv).max() if allv.size else 1.0
        a = a if np.isfinite(a) and a > 0 else 1.0
        line_xlim = (-1.05 * a, 1.05 * a)     # negative left, positive right
        line_title = line_type.capitalize()
        line_xlabel = f"{line_type.capitalize()}, {results[0]['line'][2]}"

    qn = ("Brightness temperature difference" if brightness_temp
          else "Radiance difference")
    rad_label = f"{qn} ({units})"
    std_label = f"Std of {qn.lower()} ({units})"
    sky_txt = {"all": "all skies", "clear": "clear sky",
               "cloudy": "cloudy sky"}[sky]
    ts_txt = str(timestep)

    # Panel structure of every row (left -> right):
    #   met strip(s) | radiance | (std) | (line) | (QC strip)
    # The first met_var is drawn to the RIGHT of the second one.
    n_met = len(met_vars)
    met_order = list(reversed(met_vars))
    met_cm = dict(zip(met_order, _met_cmaps(
        None if met_cmap is None else (met_cmap if isinstance(met_cmap, str)
                                       else list(met_cmap)[::-1]),
        n_met, two_files)))
    met_lim = dict(zip(met_order, _met_limits(
        None if met_vlim is None else (
            met_vlim if (len(met_vlim) == 2 and all(
                np.isscalar(a_) for a_ in met_vlim)) else list(met_vlim)[::-1]),
        n_met, [np.concatenate([r["met"][v][1] for r in results])
                for v in met_order], two_files, percentile)))
    met_unit = {v: met_unit_label(v, met_kelvin) for v in met_order}
    met_name = {v: (f"\u0394{v}" if two_files else v) for v in met_order}

    nrows = len(results)
    ncols = n_met + 1 + int(std) + int(line_on) + int(qc)
    ratios = ([met_width] * n_met + [1.0] + ([1.0] if std else [])
              + ([met_width] if line_on else []) + ([0.1] if qc else []))
    if figsize is None:
        figsize = (6.5 * (1 + int(std)) + (3.0 if qc else 1.5) + 1.8 * n_met
                   + 1.8 * int(line_on), 3.8 * nrows + 1.8)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, dpi=dpi,
                             sharey="row", squeeze=False,
                             layout="constrained",
                             gridspec_kw={"width_ratios": ratios})
    mesh_met = {}
    for i, r in enumerate(results):
        for m, v in enumerate(met_order):             # narrow met strips
            ax = axes[i, m]
            te, mv = r["met"][v]
            mesh_met[v] = ax.pcolormesh(
                [0, 1], te, np.ma.masked_invalid(mv[:, None]),
                cmap=met_cm[v], vmin=met_lim[v][0], vmax=met_lim[v][1],
                shading="flat", rasterized=True)
            ax.set_xticks([])
            ax.set_ylim(r["t_edges"][0], r["t_edges"][-1])
            _format_date_axis(ax, date_ticks, invert_time, pool_years)
            ax.set_title(met_name[v], fontsize=8)
        k = n_met
        mesh_mean = _panel(axes[i, k], r, "mean", cmap, vlim, date_ticks,
                           invert_time)
        axes[i, k].set_title(f"{r['label']} \u2013 {sky_txt}, {ts_txt} bins",
                             fontsize=10)
        axes[i, 0].set_ylabel("Date")                 # leftmost panel
        if std:
            k += 1
            mesh_std = _panel(axes[i, k], r, "std", std_cmap, std_vlim,
                              date_ticks, invert_time)
            axes[i, k].set_title("Std", fontsize=10)
        if line_on:
            k += 1
            k_line = k
            line_val, line_unc = r["line"][0], r["line"][1]
            t_mid = 0.5 * (r["t_edges"][:-1] + r["t_edges"][1:])  # bin centres
            axl = axes[i, k]
            axl.axvline(0, color="0.55", lw=0.6, zorder=0)
            axl.fill_betweenx(t_mid, line_val - line_unc, line_val + line_unc,
                              color="#8e84a3", alpha=0.45, linewidth=0,
                              zorder=1)
            axl.plot(line_val, t_mid, color="purple", lw=1.4, zorder=2)
            axl.set_xlim(line_xlim)
            axl.tick_params(axis="x", labelsize=7)
            axl.set_ylim(r["t_edges"][0], r["t_edges"][-1])
            _format_date_axis(axl, date_ticks, invert_time, pool_years)
            axl.set_title(line_title, fontsize=8)
        if qc:
            k += 1
            qax = axes[i, k]
            mesh_qc = qax.pcolormesh(
                [0, 1], r["t_edges"], np.ma.masked_invalid(r["qc"][:, None]),
                cmap=qc_cmap, vmin=qc_vlim[0], vmax=qc_vlim[1],
                shading="flat", rasterized=True)
            qax.set_xticks([])
            qax.set_ylim(r["t_edges"][0], r["t_edges"][-1])
            _format_date_axis(qax, date_ticks, invert_time, pool_years)
            qax.set_title("QC", fontsize=10)
        for ax in axes[i, 1:]:
            ax.tick_params(labelleft=False)
        if i == nrows - 1:
            for j in range(n_met, n_met + 1 + int(std)):
                axes[i, j].set_xlabel("Wavenumber (cm$^{-1}$)")
            if line_on:
                axes[i, k_line].set_xlabel(line_xlabel, fontsize=7)
            if qc:
                axes[i, -1].set_xlabel("QC")

    # Shared colorbars: one per column, spanning all rows, at the bottom.
    for m, v in enumerate(met_order):
        lab = f"{met_name[v]} ({met_unit[v]})" if met_unit[v] else met_name[v]
        cb = fig.colorbar(mesh_met[v], ax=axes[:, m], location="bottom",
                          pad=0.02)
        cb.set_label(lab, fontsize=7)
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
                   months=None, bin_closed="right", brightness_temp=False):
    """Recompute std with a different weighting than the mean."""
    rr = _process_file(path, sky, timestep, weighting, True, False,
                       min_count, wnum_range, months, bin_closed,
                       brightness_temp)
    return rr["mean"], rr["std"]


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def _parse_line_range(tokens):
    """--line-range: 'all', one wavenumber, or LO HI."""
    if tokens is None:
        return None
    if len(tokens) == 1:
        return "all" if tokens[0].lower() == "all" else float(tokens[0])
    if len(tokens) == 2:
        return (float(tokens[0]), float(tokens[1]))
    raise SystemExit("--line-range takes 'all', one number, or LO HI")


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
    ap.add_argument("--line-range", nargs="+", metavar="V",
                    help="line chart over 'all', one wavenumber, or LO HI")
    ap.add_argument("--line-type", default="mean", choices=("mean", "sum"))
    ap.add_argument("--line-envelope", default="sem", choices=("sem", "std"))
    ap.add_argument("--od-id", help="CSV of True/False (1/0) per wavenumber")
    ap.add_argument("--od-id-var", nargs="+", choices=VALID_OD_VARS,
                    help="outputs to screen: radiance line std all")
    ap.add_argument("--met-paths", nargs="+", help="one or two met files")
    ap.add_argument("--met-var", nargs="+", help="e.g. MeanTemp MeanSH")
    ap.add_argument("--bin-closed", default="right", choices=("right", "left"))
    ap.add_argument("--met-width", type=float, default=0.2)
    ap.add_argument("--met-kelvin", action="store_true", help="MeanTemp in K")
    ap.add_argument("--pool-years", action="store_true",
                    help="pool all files into one calendar-year panel")
    ap.add_argument("--pool-weighting", default="hours",
                    choices=("hours", "equal_years"))
    ap.add_argument("--met-time-offset-hours", type=float, default=0.0)
    ap.add_argument("--site")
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
                line_range=_parse_line_range(a.line_range),
                line_type=a.line_type, line_envelope=a.line_envelope,
                od_id=a.od_id, od_id_var=a.od_id_var,
                met_paths=a.met_paths, met_var=a.met_var,
                bin_closed=a.bin_closed, met_width=a.met_width,
                met_kelvin=a.met_kelvin, pool_years=a.pool_years,
                pool_weighting=a.pool_weighting,
                met_time_offset_hours=a.met_time_offset_hours, site=a.site,
                qc=not a.no_qc, units=a.units, dpi=a.dpi, save_path=a.save_path,
                show=a.save_path is None)


if __name__ == "__main__":
    _cli()
