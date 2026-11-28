#!/usr/bin/env python3
"""
met_var_regressions.py
======================
Orthogonal distance regression (ODR) of AERI radiance differences (or plain
radiance) against a meteorological variable, separately for every wavenumber
and every sky type.

Two public functions
--------------------
fit_met_regression(...)
    Performs the regressions and returns an xarray.Dataset (dims: group, sky,
    wavenumber) with slope, slope_err, intercept, gof and n.

plot_met_slopes(...)
    Calls the fit once and draws (1) slope vs wavenumber per sky with an
    uncertainty envelope, (2) optionally the goodness of fit, (3) optionally
    the number of hours in each regression, and (4) optionally sample
    regression "insets" at chosen wavenumbers, linked to the slope curve by
    connector lines. Returns (fig, results).

METHOD (the methodological decisions, in one place)
---------------------------------------------------
1. Time bins.  AERI 8-minute data are averaged into HOURLY bins that follow
   the met-file convention: bins are labelled by their LEFT edge and are
   CLOSED ON THE RIGHT, i.e. the bin labelled T covers (T, T+1h]. A sample at
   exactly hh:00 therefore belongs to the previous hour. All times are
   assumed to be UTC (use `met_time_offset_hours` if a met file is not).
2. Hourly y (radiance / difference).
      y_hour       = inverse-variance weighted mean of the 8-min values,
                     weights w = 1 / noise_uncertainty**2
      sigma_noise  = 1 / sqrt(sum(w))            (uncertainty of that mean)
      std_hour     = weighted within-hour standard deviation (reliability-
                     weights estimator; equals the usual ddof=1 std if all
                     weights are equal). NOT divided by sqrt(n): it is the
                     real variability of the field inside the hour.
      sigma_y      = sqrt(sigma_noise**2 + std_hour**2)
   Hours with a single 8-min sample have no std_hour. Policy
   `single_sample_std`: "drop" (default) removes those hours; "noise_only"
   keeps them using sigma_noise alone (this over-weights them).
3. Hourly x (met variable).  x = `binned_mean` of the chosen met_var and
   sigma_x = `alpha` (the uncertainty of the hourly mean). With TWO met files
   x = file1 - file2 over their common hours and
   sigma_x = sqrt(alpha1**2 + alpha2**2).
4. Fit.  y = slope * x + intercept by scipy ODR (both slope and intercept
   free) with errors in x AND y. scipy.odr takes the standard deviations
   `sx`, `sy` and internally uses weights 1/sx**2 and 1/sy**2, so we pass
   sigma_x and sigma_y themselves (NOT pre-squared weights).
5. Slope uncertainty.  By default (`scale_errors=True`) the ODR covariance is
   multiplied by the reduced chi-square (residual variance), so the quoted
   uncertainty reflects the actual scatter even if sigma_x/sigma_y are
   mis-estimated. With False, the "stated errors only" uncertainty is used.
6. Goodness of fit.  `gof_metric="chi2_r"` (default): reduced chi-square of
   the ODR fit, sum of weighted squared orthogonal residuals / (N - 2).
   `"rmse"`: root-mean-square of the Y-residuals about the fitted line, in
   radiance units (orthogonal distances would mix radiance and met units).
7. Skies.  "all", "clear", "cloudy"; and "mismatch" = 8-min samples where
   `sky_mismatch == 1` (this includes unclassified/missing, per the flag
   meaning in the difference files). In difference files the cloud_type
   slice is used; "clear"/"cloudy" are additionally restricted to samples
   with sky_mismatch == 0 and cloud_class_file1 == 0/1 (harmless if already
   NaN there). In plain-radiance files skies come from `cloud_class`
   (0 clear, 1 cloudy, NaN unclassified) and "mismatch" is not available.
8. Pooling.  `pool="pooled"` (default): one regression per sky using the
   hours of ALL AERI files together. `pool="per_file"`: one regression per
   AERI file (the figure then has one column per file).
9. Minimum data.  `min_samples_per_hour` (default 1) 8-min samples needed for
   an hour to count; `min_points` (default 10) hours needed for a regression.
   `n` is always the number of candidate hours, even when it is below
   `min_points` (the fit is then NaN), which helps diagnosing gaps.
10. WindDir is circular (0/360 wrap) and is NOT supported: raises
    UnsupportedMetVarError.

MEMORY
------
Only radiance(_difference) and noise_uncertainty are read (never
systematic_uncertainty), lazily, in wavenumber chunks (`chunk`, default 100
columns). Samples whose hour has no valid met value are discarded up front.
Only the small result arrays and the sample points of the inset wavenumbers
are kept. Lower `chunk` if memory is still tight.

Note: scipy.odr is flagged as deprecated in recent SciPy versions but still
works; a deprecation warning may appear.
"""

import warnings
from contextlib import ExitStack
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.patches import ConnectionPatch
from scipy import sparse

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from scipy import odr  # noqa: E402  (deprecated in new SciPy, still fine)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
VALID_SKIES = ("all", "clear", "cloudy", "mismatch")
VALID_QUANTITY = ("difference", "radiance")
VALID_GOF = ("chi2_r", "rmse")
VALID_POOL = ("pooled", "per_file")
VALID_SINGLE = ("drop", "noise_only")
UNSUPPORTED_MET_VARS = ("WindDir",)          # circular variable

# Units (from the met files' units_note), only used for axis labels.
MET_UNITS = {"Wind": "m/s", "WindMax": "m/s", "WindDirSD": "deg",
             "MeanTemp": "°C", "MeanRH": "%", "MeanSH": "g/kg",
             "Rain": "mm", "Pressure": "hPa"}
SKY_COLORS = {"all": "k", "clear": "tab:blue", "cloudy": "tab:orange",
              "mismatch": "tab:red"}


class UnsupportedMetVarError(ValueError):
    """Raised for met variables that cannot be regressed linearly."""


# --------------------------------------------------------------------------- #
# Input checking / met data
# --------------------------------------------------------------------------- #
def _as_list(x):
    """Accept a single path/string or an iterable; always return a list."""
    if isinstance(x, (str, bytes)) or hasattr(x, "__fspath__"):
        return [x]
    return list(x)


def _check_inputs(met_var, quantity, skies, gof_metric, pool,
                  single_sample_std, min_points):
    # WindDir is circular -> linear regression is meaningless across 0/360.
    if met_var in UNSUPPORTED_MET_VARS:
        raise UnsupportedMetVarError(
            f"met_var '{met_var}' is not supported: it is an angle with a "
            "0/360 degree wrap-around, so a linear fit is not meaningful.")
    if quantity not in VALID_QUANTITY:
        raise ValueError(f"quantity must be one of {VALID_QUANTITY}")
    for s in skies:
        if s not in VALID_SKIES:
            raise ValueError(f"sky '{s}' not in {VALID_SKIES}")
    if quantity == "radiance" and "mismatch" in skies:
        raise ValueError("sky 'mismatch' only exists for difference files "
                         "(it compares the two instruments' cloud classes); "
                         "it is not available for plain radiance.")
    if gof_metric not in VALID_GOF:
        raise ValueError(f"gof_metric must be one of {VALID_GOF}")
    if pool not in VALID_POOL:
        raise ValueError(f"pool must be one of {VALID_POOL}")
    if single_sample_std not in VALID_SINGLE:
        raise ValueError(f"single_sample_std must be one of {VALID_SINGLE}")
    if min_points < 3:
        raise ValueError("min_points must be >= 3 (2 free parameters)")


def _load_met(met_paths, met_var, site, offset_hours):
    """Load the hourly met variable and its uncertainty.

    One file : x = binned_mean,  sigma_x = alpha.
    Two files: x = file1 - file2 on the COMMON hours,
               sigma_x = sqrt(alpha1^2 + alpha2^2).
    Returns (DatetimeIndex of bin labels, x, sigma_x, valid mask).
    """
    met_paths = _as_list(met_paths)
    if len(met_paths) not in (1, 2):
        raise ValueError("Give one or two met files")
    xs, als = [], []
    for p in met_paths:
        with xr.open_dataset(p) as ds:
            if met_var not in ds["met_var"].values:
                raise ValueError(f"met_var '{met_var}' not in {p}; available:"
                                 f" {list(ds['met_var'].values)}")
            sub = ds[["binned_mean", "alpha"]].sel(met_var=met_var)
            if "site" in sub.dims:               # both formats have 1 site
                if site is None:
                    if sub.sizes["site"] != 1:
                        raise ValueError(f"{p} has several sites; pass site=")
                    sub = sub.isel(site=0)
                else:
                    sub = sub.sel(site=site)
            # Left-edge hourly labels; optional shift if not in UTC.
            t = pd.DatetimeIndex(sub["time"].values) + pd.Timedelta(
                hours=offset_hours)
            xs.append(pd.Series(sub["binned_mean"].values.astype(float),
                                index=t))
            als.append(pd.Series(sub["alpha"].values.astype(float), index=t))
    if len(xs) == 1:
        x, sx = xs[0], als[0]
    else:
        idx = xs[0].index.intersection(xs[1].index)     # common hours only
        x = xs[0].reindex(idx) - xs[1].reindex(idx)
        sx = np.sqrt(als[0].reindex(idx) ** 2 + als[1].reindex(idx) ** 2)
    # x needs a finite value and a finite, positive uncertainty to be usable.
    valid = np.isfinite(x.values) & np.isfinite(sx.values) & (sx.values > 0)
    return x.index, x.values, sx.values, valid


# --------------------------------------------------------------------------- #
# AERI file preparation (cheap, once per file) and chunk loading
# --------------------------------------------------------------------------- #
def _prepare_file(stack, path, quantity, skies, met, months):
    """Open one AERI file lazily and precompute everything that does not
    depend on wavenumber: hour mapping, sky masks, sparse binning matrix."""
    met_index, met_x, met_sx, met_valid = met
    ds = stack.enter_context(xr.open_dataset(path))
    yvar = "radiance_difference" if quantity == "difference" else "radiance"
    if yvar not in ds:
        raise ValueError(f"{path} has no '{yvar}' (quantity='{quantity}')")

    time = pd.DatetimeIndex(ds["time"].values)
    # Right-closed hourly bins labelled by left edge: ceil(t) - 1h.
    # (t exactly on the hour -> previous hour; otherwise the floor.)
    label = time.ceil("1h") - pd.Timedelta("1h")
    ok = ~label.isna()
    pos = np.full(len(time), -1, dtype=np.int64)       # index into met arrays
    pos[ok] = met_index.get_indexer(label[ok])
    keep = pos >= 0
    keep[keep] = met_valid[pos[keep]]                  # met value usable
    if months is not None:
        keep &= np.asarray(label.month.isin(months))
    keep_idx = np.where(keep)[0]                       # samples we will use
    if keep_idx.size == 0:
        raise ValueError(f"No AERI/met overlap in {path}")

    # Compact hour index: hours (with data) -> 0..nh-1; sample -> hour.
    hours, inv = np.unique(pos[keep_idx], return_inverse=True)
    nk, nh = keep_idx.size, hours.size
    # Sparse indicator matrix: M @ v sums v over each hour (fast binning).
    M = sparse.csr_matrix((np.ones(nk), (inv, np.arange(nk))), shape=(nh, nk))

    # ---- sky masks (over the kept samples only) ----------------------------
    masks, slices = {}, {}
    if quantity == "difference":
        sm = ds["sky_mismatch"].values[keep_idx]
        cc = ds["cloud_class_file1"].values[keep_idx]
        avail = list(ds["cloud_type"].values)
        for sky in skies:
            if sky == "all":
                masks[sky] = np.ones(nk, bool)
            elif sky == "clear":
                masks[sky] = (sm == 0) & (cc == 0)
            elif sky == "cloudy":
                masks[sky] = (sm == 0) & (cc == 1)
            else:                                       # mismatch
                masks[sky] = sm == 1
            # which cloud_type slice holds the data for this sky
            sl = "all" if sky == "mismatch" else sky
            if sl not in avail:
                raise ValueError(f"cloud_type '{sl}' missing in {path}")
            slices.setdefault(sl, []).append(sky)
    else:                                               # plain radiance
        cc = ds["cloud_class"].values[keep_idx]
        for sky in skies:
            masks[sky] = {"all": np.ones(nk, bool), "clear": cc == 0,
                          "cloudy": cc == 1}[sky]
        slices[None] = list(skies)                      # one slice, all skies

    return dict(ds=ds, yvar=yvar, keep_idx=keep_idx, inv=inv, M=M,
                masks=masks, slices=slices, x=met_x[hours],
                sx=met_sx[hours], wn=ds["wavenumber"].values, path=str(path))


def _load_chunk(f, slice_name, sl):
    """Load (samples x wavenumbers) radiance and noise for one chunk, only
    for the kept samples. Peak memory ~ 2 x n_samples x chunk x 8 bytes."""
    out = []
    for name in (f["yvar"], "noise_uncertainty"):
        da = f["ds"][name]
        if slice_name is not None:
            da = da.sel(cloud_type=slice_name)
        arr = da.transpose("time", "wavenumber").isel(wavenumber=sl).values
        out.append(np.asarray(arr, dtype=float)[f["keep_idx"]])
    return out


# --------------------------------------------------------------------------- #
# Hourly statistics and ODR fit
# --------------------------------------------------------------------------- #
def _hourly_stats(d, s, M, inv, mask, min_samples, single_policy):
    """Hourly weighted mean and total y-uncertainty for each wavenumber.

    d, s : (n_samples, n_wn) values and noise_uncertainty
    mask : (n_samples,) bool, which samples belong to the requested sky
    Returns ybar (n_hours, n_wn) and sigma_y (n_hours, n_wn); NaN where the
    hour is unusable.
    """
    valid = np.isfinite(d) & np.isfinite(s) & (s > 0) & mask[:, None]
    w = np.zeros_like(d)
    w[valid] = 1.0 / s[valid] ** 2                 # weights = 1/noise^2
    d0 = np.where(valid, d, 0.0)

    S0 = M @ w                                      # sum of weights
    S1 = M @ (w * d0)                               # sum of w*d
    S2 = M @ (w * w)                                # sum of w^2
    n = M @ valid.astype(float)                     # valid samples per hour

    with np.errstate(divide="ignore", invalid="ignore"):
        ybar = S1 / S0                              # weighted hourly mean
        # Weighted within-hour variance (reliability weights, = ddof=1 for
        # equal weights): sum w (d-ybar)^2 / (S0 - S2/S0).
        resid = d0 - np.nan_to_num(ybar)[inv]
        Sres = M @ (w * resid * resid)
        denom = S0 - S2 / S0
        var = Sres / denom
        var[~(denom > 1e-9 * S0)] = np.nan
        var[n < 2] = np.nan                          # undefined for n < 2
        if single_policy == "noise_only":
            var[n == 1] = 0.0                        # keep, noise term only
        # sigma_y^2 = noise of the mean (1/S0) + within-hour variance.
        sy = np.sqrt(1.0 / S0 + var)
    bad = (n < min_samples) | ~(S0 > 0)
    ybar[bad] = np.nan
    sy[bad] = np.nan
    return ybar, sy


def _fit_odr(x, sx, y, sy, scale_errors):
    """Linear ODR fit y = slope*x + intercept with errors in x and y.
    Returns slope, slope_err, intercept, chi2_r, rmse (NaN on failure)."""
    nan5 = (np.nan,) * 5
    if np.ptp(x) == 0:                               # no leverage in x
        return nan5
    try:
        # Starting guess: weighted ordinary least squares.
        s0, i0 = np.polyfit(x, y, 1, w=1.0 / sy)
        model = odr.Model(lambda B, xx: B[0] * xx + B[1])
        # RealData takes standard deviations and weights by 1/sd^2 itself.
        data = odr.RealData(x, y, sx=sx, sy=sy)
        out = odr.ODR(data, model, beta0=[s0, i0]).run()
    except Exception:
        return nan5
    if out.info >= 5:                                # ODRPACK failure codes
        return nan5
    slope, icpt = out.beta
    # ODRPACK's sd_beta already includes sqrt(res_var) (the scaling);
    # divide it out when the user wants the stated-errors-only version.
    err = out.sd_beta[0]
    if not scale_errors and out.res_var > 0:
        err = err / np.sqrt(out.res_var)
    chi2_r = out.res_var                             # sum_sq / (N - 2)
    rmse = np.sqrt(np.mean((y - (slope * x + icpt)) ** 2))
    return slope, err, icpt, chi2_r, rmse


# --------------------------------------------------------------------------- #
# Core driver (shared by both public functions)
# --------------------------------------------------------------------------- #
def _run(aeri_paths, met_paths, met_var, quantity, skies, gof_metric, pool,
         scale_errors, min_points, min_samples_per_hour, single_sample_std,
         wnum_range, months, met_time_offset_hours, site, chunk, ex_wn,
         verbose):
    aeri_paths = _as_list(aeri_paths)
    skies = _as_list(skies)
    _check_inputs(met_var, quantity, skies, gof_metric, pool,
                  single_sample_std, min_points)
    if months is not None:
        months = (months,) if np.isscalar(months) else tuple(months)

    met = _load_met(met_paths, met_var, site, met_time_offset_hours)

    with ExitStack() as stack:                      # closes all files at end
        files = [_prepare_file(stack, p, quantity, skies, met, months)
                 for p in aeri_paths]
        wn = files[0]["wn"]
        for f in files[1:]:
            if len(f["wn"]) != len(wn) or not np.allclose(f["wn"], wn):
                raise ValueError("AERI files have different wavenumber grids")

        # Wavenumber columns to process (contiguous range in the file grid).
        if wnum_range is None:
            cols_all = np.arange(len(wn))
        else:
            cols_all = np.where((wn >= wnum_range[0])
                                & (wn <= wnum_range[1]))[0]
            if cols_all.size == 0:
                raise ValueError(f"No wavenumbers within {wnum_range}")
        # Inset wavenumbers -> nearest grid columns (must be inside range).
        ex_idx = []
        for e in (ex_wn or []):
            j = cols_all[np.argmin(np.abs(wn[cols_all] - e))]
            if abs(wn[j] - e) > 2 * np.median(np.diff(wn)):
                raise ValueError(f"ex_wn={e} is outside the wavenumber range")
            ex_idx.append(int(j))

        # Groups of files that share one regression (pooled / per file).
        groups = ([list(range(len(files)))] if pool == "pooled"
                  else [[i] for i in range(len(files))])
        labels = (["pooled"] if pool == "pooled"
                  else [Path(f["path"]).stem for f in files])

        ng, ns, nc = len(groups), len(skies), cols_all.size
        slope = np.full((ng, ns, nc), np.nan)
        slope_err, icpt, gof = slope.copy(), slope.copy(), slope.copy()
        npts = np.full((ng, ns, nc), np.nan)
        points = {}              # (group, sky, column) -> x, sx, y, sy

        for c0 in range(0, nc, chunk):
            cols = cols_all[c0:c0 + chunk]
            sl = slice(int(cols[0]), int(cols[-1]) + 1)
            if verbose:
                print(f"wavenumbers {wn[cols[0]]:.1f}-{wn[cols[-1]]:.1f}")

            # Hourly stats for every file and sky in this chunk. Each raw
            # chunk is loaded once per cloud_type slice, then discarded.
            stats = {sky: [None] * len(files) for sky in skies}
            for fi, f in enumerate(files):
                for slice_name, sky_list in f["slices"].items():
                    d, s = _load_chunk(f, slice_name, sl)
                    for sky in sky_list:
                        stats[sky][fi] = _hourly_stats(
                            d, s, f["M"], f["inv"], f["masks"][sky],
                            min_samples_per_hour, single_sample_std)
                    del d, s

            # Regressions: one per (group, sky, wavenumber).
            for gi, fis in enumerate(groups):
                X = np.concatenate([files[i]["x"] for i in fis])
                SX = np.concatenate([files[i]["sx"] for i in fis])
                for si, sky in enumerate(skies):
                    Y = np.concatenate([stats[sky][i][0] for i in fis])
                    SY = np.concatenate([stats[sky][i][1] for i in fis])
                    for j, col in enumerate(cols):
                        ok = np.isfinite(Y[:, j]) & np.isfinite(SY[:, j])
                        ok &= SY[:, j] > 0
                        N = int(ok.sum())
                        k = c0 + j
                        npts[gi, si, k] = N
                        if N < min_points:
                            continue
                        x, sx, y, sy = X[ok], SX[ok], Y[ok, j], SY[ok, j]
                        r = _fit_odr(x, sx, y, sy, scale_errors)
                        slope[gi, si, k], slope_err[gi, si, k] = r[0], r[1]
                        icpt[gi, si, k] = r[2]
                        gof[gi, si, k] = r[3] if gof_metric == "chi2_r" else r[4]
                        if int(col) in ex_idx:          # keep inset points
                            points[(gi, sky, int(col))] = (x, sx, y, sy)
            del stats

        res = xr.Dataset(
            {"slope": (("group", "sky", "wavenumber"), slope),
             "slope_err": (("group", "sky", "wavenumber"), slope_err),
             "intercept": (("group", "sky", "wavenumber"), icpt),
             "gof": (("group", "sky", "wavenumber"), gof),
             "n": (("group", "sky", "wavenumber"), npts)},
            coords={"group": labels, "sky": skies,
                    "wavenumber": wn[cols_all]},
            attrs={"met_var": met_var, "quantity": quantity, "pool": pool,
                   "gof_metric": gof_metric,
                   "scale_errors": int(scale_errors),
                   "min_points": min_points,
                   "min_samples_per_hour": min_samples_per_hour,
                   "single_sample_std": single_sample_std,
                   "x_uncertainty": "alpha (weights 1/alpha^2)",
                   "y_uncertainty": "sqrt(noise_hour^2 + std_hour^2)"})
    # Also hand back the inset columns (file-grid index) and their values.
    return res, points, ex_idx, [float(wn[j]) for j in ex_idx]


# --------------------------------------------------------------------------- #
# Public function 1: fit
# --------------------------------------------------------------------------- #
def fit_met_regression(aeri_paths, met_paths, met_var, sky="all",
                       quantity="difference", gof_metric="chi2_r",
                       pool="pooled", scale_errors=True, min_points=10,
                       min_samples_per_hour=1, single_sample_std="drop",
                       wnum_range=None, months=None,
                       met_time_offset_hours=0.0, site=None, chunk=100,
                       verbose=False):
    """ODR of AERI radiance (difference) vs a met variable, per wavenumber.

    Parameters
    ----------
    aeri_paths : path or list of paths
        AERI NetCDF file(s): difference files (quantity="difference") or
        plain radiance files (quantity="radiance").
    met_paths : path or [path1, path2]
        One met file (Gault or UQAM format) or two (x = file1 - file2).
    met_var : str
        Met variable name (e.g. "MeanTemp"). "WindDir" is not supported.
    sky : str or list
        "all", "clear", "cloudy", "mismatch" (differences only).
    quantity : {"difference", "radiance"}
    gof_metric : {"chi2_r", "rmse"}
        Reduced chi-square (default) or y-residual RMSE.
    pool : {"pooled", "per_file"}
        One regression using all AERI files, or one per file.
    scale_errors : bool
        Scale slope uncertainty by sqrt(reduced chi-square) (default True).
    min_points : int
        Minimum number of hours for a regression (default 10).
    min_samples_per_hour : int
        Minimum 8-min samples for an hour to count (default 1).
    single_sample_std : {"drop", "noise_only"}
        Treatment of hours with one 8-min sample (no within-hour std).
    wnum_range : (lo, hi) or None
        Wavenumber range (cm^-1) to fit.
    months : int / sequence / None
        Calendar months (of the hourly bin) to include.
    met_time_offset_hours : float
        Shift added to met times if they are not UTC (default 0).
    site : str or None
        Met-file site to use (only needed if a file has several).
    chunk : int
        Wavenumbers processed at once (memory vs speed).

    Returns
    -------
    xarray.Dataset with dims (group, sky, wavenumber) and variables
    slope, slope_err, intercept, gof, n (hours per regression).
    """
    res, _, _, _ = _run(aeri_paths, met_paths, met_var, quantity, sky,
                     gof_metric, pool, scale_errors, min_points,
                     min_samples_per_hour, single_sample_std, wnum_range,
                     months, met_time_offset_hours, site, chunk, None,
                     verbose)
    return res


# --------------------------------------------------------------------------- #
# Plot helpers
# --------------------------------------------------------------------------- #
def _draw_inset(ax, pts, res_g, skies, wn_idx, wn_val, uncertainties,
                max_points, units, met_var, quantity, first):
    """Sample regression at one wavenumber: points with error bars, ODR line
    and (optionally) the slope-uncertainty envelope, for every sky."""
    rng = np.random.default_rng(0)          # reproducible display subsample
    xmin, xmax = np.inf, -np.inf
    for sky in skies:                        # common x-range for the lines
        if (sky in pts):
            xmin, xmax = min(xmin, pts[sky][0].min()), max(xmax, pts[sky][0].max())
    xx = np.linspace(xmin, xmax, 50)
    wn_pos = int(np.argmin(np.abs(res_g["wavenumber"].values - wn_val)))
    for sky in skies:
        if sky not in pts:
            continue
        x, sx, y, sy = pts[sky]
        c = SKY_COLORS[sky]
        # Display only: subsample very large point clouds (fit used all).
        sel = (np.arange(len(x)) if len(x) <= max_points
               else rng.choice(len(x), max_points, replace=False))
        ax.errorbar(x[sel], y[sel], xerr=sx[sel], yerr=sy[sel], fmt="o",
                    ms=1.5, color=c, elinewidth=0.3, alpha=0.35, capsize=0,
                    label=sky if first else None)
        b = float(res_g["slope"].sel(sky=sky).values[wn_pos])
        a = float(res_g["intercept"].sel(sky=sky).values[wn_pos])
        be = float(res_g["slope_err"].sel(sky=sky).values[wn_pos])
        ax.plot(xx, b * xx + a, color=c, lw=1.2)
        if uncertainties and np.isfinite(be):
            # Envelope: lines with slope b +/- be pivoting about the centroid
            # of x (the point where slope and intercept errors decouple).
            x0 = np.mean(x)
            y0 = b * x0 + a
            ax.fill_between(xx, (b - be) * (xx - x0) + y0,
                            (b + be) * (xx - x0) + y0, color=c, alpha=0.2,
                            lw=0)
    ax.set_title(rf"$\nu$ = {wn_val:.1f} cm$^{{-1}}$", fontsize=8)
    ax.set_xlabel(f"{met_var} ({MET_UNITS.get(met_var, '')})", fontsize=7)
    ax.set_ylabel(f"{quantity} ({units})", fontsize=7)
    ax.tick_params(labelsize=7)


# --------------------------------------------------------------------------- #
# Public function 2: plot
# --------------------------------------------------------------------------- #
def plot_met_slopes(aeri_paths, met_paths, met_var, quantity="difference",
                    skies=("all", "clear", "cloudy"), mismatched_sky=False,
                    uncertainties=True, gof=False, gof_metric="chi2_r",
                    n_panel=True, ex_wn=None, pool="pooled",
                    scale_errors=True, min_points=10, min_samples_per_hour=1,
                    single_sample_std="drop", wnum_range=None, months=None,
                    met_time_offset_hours=0.0, site=None, chunk=100,
                    units="RU", max_inset_points=400, figsize=None, dpi=300,
                    save_path=None, show=False, verbose=False):
    """Slope of radiance (difference) vs a met variable, vs wavenumber.

    Panels (top to bottom, sharing the wavenumber axis):
      * [optional insets] sample regressions at each wavenumber in `ex_wn`,
        all skies overlaid, joined by connector lines (from the inset's two
        lower corners) to the point on each sky's slope curve;
      * slope per sky with an uncertainty envelope (`uncertainties`) and the
        median number of hours per sky in the legend;
      * [`gof`] goodness of fit (reduced chi-square, or RMSE);
      * [`n_panel`] number of hours (timestamps) in each regression.

    Parameters (beyond those of fit_met_regression)
    ----------------------------------------------
    skies : sequence
        Skies to show (default all, clear, cloudy).
    mismatched_sky : bool
        Also show the mismatched-sky observations (differences only).
    uncertainties : bool
        Draw slope +/- slope_err envelopes (curve and insets).
    gof, gof_metric : bool, {"chi2_r","rmse"}
        Add the goodness-of-fit panel and choose its metric.
    n_panel : bool
        Add the panel with number of hours per regression.
    ex_wn : sequence of float or None
        Wavenumbers (cm^-1) for sample-regression insets.
    pool : {"pooled", "per_file"}
        "per_file" draws one column of panels per AERI file.
    units : str
        Radiance units for labels (default "RU").
    max_inset_points : int
        Max points drawn per sky in an inset (display only).
    figsize, dpi, save_path, show : usual matplotlib options.

    Returns
    -------
    (fig, results) : the figure and the fit Dataset from fit_met_regression.
    """
    skies = list(skies)
    if mismatched_sky and "mismatch" not in skies:
        skies.append("mismatch")
    ex_wn = list(ex_wn) if ex_wn is not None else []

    res, points, ex_idx, ex_vals = _run(
        aeri_paths, met_paths, met_var, quantity, skies, gof_metric, pool,
        scale_errors, min_points, min_samples_per_hour, single_sample_std,
        wnum_range, months, met_time_offset_hours, site, chunk, ex_wn,
        verbose)
    wn = res["wavenumber"].values
    ng, n_ex = res.sizes["group"], len(ex_vals)

    # ---- figure layout ------------------------------------------------------
    rows, ratios = [], []
    if n_ex:
        rows.append("inset"); ratios.append(1.2)
    rows.append("slope"); ratios.append(1.4)
    if gof:
        rows.append("gof"); ratios.append(0.8)
    if n_panel:
        rows.append("n"); ratios.append(0.8)
    if figsize is None:
        figsize = (6.8 * ng + 1.0, 2.5 * sum(ratios) + 0.8)
    fig = plt.figure(figsize=figsize, dpi=dpi, layout="constrained")
    gs = fig.add_gridspec(len(rows), ng, height_ratios=ratios)
    met_u = MET_UNITS.get(met_var, "")
    ref = {}                                  # first-column axes for sharey

    for gi in range(ng):
        rg = res.isel(group=gi)
        axes = {}
        for ri, name in enumerate(rows):
            if name == "inset":
                continue
            ax = fig.add_subplot(gs[ri, gi], sharey=ref.get(name),
                                 sharex=axes.get("slope"))
            axes[name] = ax
            ref.setdefault(name, ax)
        axs = axes["slope"]

        for sky in skies:
            c = SKY_COLORS[sky]
            b = rg["slope"].sel(sky=sky).values
            be = rg["slope_err"].sel(sky=sky).values
            n = rg["n"].sel(sky=sky).values
            nmed = int(np.nanmedian(n)) if np.isfinite(n).any() else 0
            lab = f"{sky} (median N = {nmed})"
            axs.plot(wn, b, color=c, lw=1.0, label=lab)
            if uncertainties:
                axs.fill_between(wn, b - be, b + be, color=c, alpha=0.25,
                                 lw=0)
            if "gof" in axes:
                axes["gof"].plot(wn, rg["gof"].sel(sky=sky).values,
                                 color=c, lw=0.9)
            if "n" in axes:
                axes["n"].plot(wn, n, color=c, lw=0.9)
        axs.axhline(0, color="0.5", lw=0.6, ls=":")
        axs.set_ylabel(f"Slope ({units} / {met_u})" if met_u
                       else f"Slope ({units} / {met_var} unit)")
        axs.legend(fontsize=7, loc="best")
        if ng > 1 or pool == "per_file":
            axs.set_title(str(rg["group"].values), fontsize=9)
        if "gof" in axes:
            axes["gof"].set_ylabel("Reduced $\\chi^2$" if gof_metric ==
                                   "chi2_r" else f"RMSE ({units})")
            if gof_metric == "chi2_r":
                axes["gof"].axhline(1, color="0.5", lw=0.6, ls=":")
        if "n" in axes:
            axes["n"].set_ylabel("Hours in fit")
        last = rows[-1]
        for name, ax in axes.items():
            ax.tick_params(labelbottom=(name == last))
        axes[last].set_xlabel("Wavenumber (cm$^{-1}$)")

        # ---- insets with connector lines ------------------------------------
        if n_ex:
            sub = gs[0, gi].subgridspec(1, n_ex, wspace=0.45)
            for k, wv in enumerate(ex_vals):
                axi = fig.add_subplot(sub[0, k])
                # sample points stored during the fit, keyed by file-grid col
                pts = {sky: points[(gi, sky, ex_idx[k])] for sky in skies
                       if (gi, sky, ex_idx[k]) in points}
                _draw_inset(axi, pts, rg, skies, k, wv, uncertainties,
                            max_inset_points, units, met_var, quantity,
                            first=(k == 0))
                if k == 0 and pts:
                    axi.legend(fontsize=6, loc="best", markerscale=3)
                # connectors from both lower corners to each sky's point
                jj = int(np.argmin(np.abs(wn - wv)))
                for sky in skies:
                    bv = rg["slope"].sel(sky=sky).values[jj]
                    if not np.isfinite(bv):
                        continue
                    for corner in ((0, 0), (1, 0)):
                        fig.add_artist(ConnectionPatch(
                            xyA=corner, coordsA=axi.transAxes,
                            xyB=(wn[jj], bv), coordsB=axs.transData,
                            color=SKY_COLORS[sky], lw=0.6, alpha=0.7))
                    axs.plot(wn[jj], bv, "o", ms=3, color=SKY_COLORS[sky])

    qname = "radiance difference" if quantity == "difference" else "radiance"
    fig.suptitle(f"ODR slope of {qname} vs {met_var} "
                 f"({'pooled' if pool == 'pooled' else 'per file'})",
                 fontsize=10)
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    return fig, res
