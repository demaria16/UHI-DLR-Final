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
UPDATE: the default fit is now York's exact solution (Wehr & Saleska 2017)
instead of scipy ODR (fit_method="odr" still available), files are read in
contiguous row blocks, scale_errors defaults to False, and slope_ylim /
gof_ylim mask values in plot_met_slopes. Items 4-6 below describe the same
weighted orthogonal least-squares problem.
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

try:                       # brightness temperature (your aeri_utils.py)
    from aeri_utils import brightness_temp_uncertainty, inverse_planck
except ImportError:        # only needed if brightness_temp=True
    inverse_planck = brightness_temp_uncertainty = None

try:                       # difference of two raw files (aeri_pairs.py)
    from aeri_pairs import AeriPair
except ImportError:
    class AeriPair:        # placeholder when aeri_pairs.py is missing
        pass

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


def _as_float_list(x):
    """Coerce ex_wn to a list of floats. Accepts None, a single number, a
    numeric string ("667"), or a list/array of any of these."""
    if x is None:
        return []
    if isinstance(x, (str, bytes, int, float, np.number)):
        x = [x]
    try:
        return [float(v) for v in x]
    except (TypeError, ValueError):
        raise ValueError(f"ex_wn must be numbers (cm^-1), got {x!r}")


def met_unit_label(met_var, kelvin=False):
    """Axis-label unit of a met variable (MeanTemp is K when kelvin=True)."""
    if kelvin and met_var == "MeanTemp":
        return "K"
    return MET_UNITS.get(met_var, "")


class UnsupportedMetVarError(ValueError):
    """Raised for met variables that cannot be regressed linearly."""


# --------------------------------------------------------------------------- #
# Input checking / met data
# --------------------------------------------------------------------------- #
def _as_list(x):
    """Accept a single path/string or an iterable; always return a list."""
    if isinstance(x, (str, bytes, AeriPair)) or hasattr(x, "__fspath__"):
        return [x]
    return list(x)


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


def _check_inputs(met_var, quantity, skies, gof_metric, pool,
                  single_sample_std, min_points, brightness_temp=False,
                  has_pairs=False):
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
    if quantity == "radiance" and "mismatch" in skies and not has_pairs:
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
    if brightness_temp:
        if quantity != "radiance" and not has_pairs:
            raise ValueError(
                "brightness_temp needs quantity='radiance' or AeriPair "
                "inputs (two raw files): a brightness "
                "temperature DIFFERENCE cannot be computed from a radiance "
                "difference alone (it also needs the reference radiance).")
        if inverse_planck is None:
            raise ImportError("brightness_temp needs aeri_utils.py "
                              "(inverse_planck) in the same folder")


def _load_met(met_paths, met_var, site, offset_hours, kelvin=False):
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
            vals = sub["binned_mean"].values.astype(float)
            if kelvin and met_var == "MeanTemp":
                vals = vals + 273.15       # degC -> K (a 2-file difference
            xs.append(pd.Series(vals, index=t))   # is unaffected by the shift)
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
    if isinstance(path, AeriPair):
        return _prepare_pair_file(stack, path, skies, met, months)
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


def _prepare_pair_file(stack, spec, skies, met, months):
    """Like _prepare_file, for an AeriPair (difference of two raw files):
    hour mapping, sky masks and binning matrix; data are read later."""
    met_index, met_x, met_sx, met_valid = met
    pr = spec.open(stack)
    time = pd.DatetimeIndex(pr.t)
    label = time.ceil("1h") - pd.Timedelta("1h")      # right-closed hours
    ok = ~label.isna()
    pos = np.full(len(time), -1, dtype=np.int64)
    pos[ok] = met_index.get_indexer(label[ok])
    keep = pos >= 0
    keep[keep] = met_valid[pos[keep]]
    if months is not None:
        keep &= np.asarray(label.month.isin(months))
    keep_idx = np.where(keep)[0]
    if keep_idx.size == 0:
        raise ValueError(f"No AERI/met overlap in {spec}")
    hours, inv = np.unique(pos[keep_idx], return_inverse=True)
    nk, nh = keep_idx.size, hours.size
    M = sparse.csr_matrix((np.ones(nk), (inv, np.arange(nk))), shape=(nh, nk))
    masks = {sky: pr.sky_mask(sky)[keep_idx] for sky in skies}
    return dict(ds=None, pair=pr, yvar=None, keep_idx=keep_idx, inv=inv, M=M,
                masks=masks, slices={None: list(skies)}, x=met_x[hours],
                sx=met_sx[hours], wn=pr.wn, path=str(spec))


def _load_chunk(f, slice_name, sl):
    """Load (samples x wavenumbers) radiance and noise for one chunk, only
    for the kept samples. Peak memory ~ 2 x n_samples x chunk x 8 bytes."""
    if f.get("pair") is not None:        # difference of two raw files
        d, s = f["pair"].load_idx(f["keep_idx"], sl, f.get("bt", False))
        return [d, s]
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
def _york_fit(x, sx, Y, SY, scale_errors, maxit=200, tol=1e-12, kw=None):
    """York et al. straight-line fit, vectorised over wavenumbers.

    Implements the corrected algorithm of Wehr & Saleska (2017, Biogeosciences
    14, 17-29; corrigendum 2017) for INDEPENDENT x and y errors (r = 0).
    x, sx : (N,) hourly met values and their standard deviations (alpha)
    Y, SY : (N, C) hourly y values / standard deviations, NaN = missing
    (missing points get zero weight, so every column can have its own gaps).
    Returns slope, slope_err, intercept, chi2_r, rmse (arrays of length C;
    NaN where a column has too few points or does not converge).
    """
    with np.errstate(all="ignore"):
        ok = np.isfinite(Y) & np.isfinite(SY) & (SY > 0)
        wy = np.where(ok, 1.0 / np.where(ok, SY, 1.0) ** 2, 0.0)   # omega_Y
        Y0 = np.where(ok, Y, 0.0)
        wx = (1.0 / sx ** 2)[:, None]                              # omega_X
        if kw is not None:        # per-point weight factor (equal_years):
            wx = wx * kw          # scales omega_X and omega_Y together
            wy = wy * kw
        X = x[:, None]
        N = ok.sum(0)
        # Starting slope: weighted ordinary least squares of y on x.
        sw = wy.sum(0)
        xb, yb = (wy * X).sum(0) / sw, (wy * Y0).sum(0) / sw
        b = (wy * (X - xb) * (Y0 - yb)).sum(0) / (wy * (X - xb) ** 2).sum(0)
        conv = ~np.isfinite(b)
        for _ in range(maxit):
            den = wx + b * b * wy
            W = wx * wy / den                    # W_i (no correlation term)
            sW = W.sum(0)
            Xb, Yb = (W * X).sum(0) / sW, (W * Y0).sum(0) / sW
            U, V = X - Xb, Y0 - Yb
            beta = (wx * U + b * wy * V) / den   # W*(U/wy + b*V/wx)
            bn = (W * beta * V).sum(0) / (W * beta * U).sum(0)
            conv = ~np.isfinite(bn) | (np.abs(bn - b) <= tol * np.abs(bn))
            b = bn
            if conv.all():
                break
        # Final quantities with the converged slope.
        den = wx + b * b * wy
        W = wx * wy / den
        sW = W.sum(0)
        Xb, Yb = (W * X).sum(0) / sW, (W * Y0).sum(0) / sW
        a = Yb - b * Xb
        U, V = X - Xb, Y0 - Yb
        beta = (wx * U + b * wy * V) / den
        xa = Xb + beta                                   # adjusted x_i
        xab = (W * xa).sum(0) / sW
        sb = np.sqrt(1.0 / (W * (xa - xab) ** 2).sum(0))   # sigma_b
        res = Y0 - b * X - a
        chi = (W * res ** 2).sum(0) / (N - 2)             # reduced chi-square
        rmse = np.sqrt((np.where(ok, res, 0.0) ** 2).sum(0) / N)
        if scale_errors:                                  # optional scaling
            sb = sb * np.sqrt(chi)
        bad = ~conv | ~np.isfinite(b) | (N < 3)
        out = [b, sb, a, chi, rmse]
        for arr in out:
            arr[bad] = np.nan
    return tuple(out)


def _make_row_blocks(keep_idx, inv, block_hours=48, max_waste=3.0):
    """Blocks of whole hours made of nearby rows of the file.

    Returns (i0, i1, h0, h1): kept samples i0:i1 belong to the compact hours
    h0:h1. A block is closed early if reading its span of rows would waste
    more than `max_waste` times the rows actually needed (gaps in the data).
    """
    nk = len(inv)
    hb = np.flatnonzero(np.diff(inv)) + 1
    starts, ends = np.concatenate([[0], hb]), np.concatenate([hb, [nk]])
    blocks, i = [], 0
    while i < len(starts):
        j = i + 1
        while j < len(starts) and (j - i) < block_hours:
            span = keep_idx[ends[j] - 1] - keep_idx[starts[i]] + 1
            if span > max_waste * (ends[j] - starts[i]) + 200:
                break
            j += 1
        blocks.append((int(starts[i]), int(ends[j - 1]),
                       int(inv[starts[i]]), int(inv[ends[j - 1] - 1]) + 1))
        i = j
    return blocks


def _read_rows(f, slice_name, i0, i1, c_lo, c_hi, csel, wcols):
    """Rows i0:i1 of the kept samples, wavenumber columns csel (relative to
    c_lo). One contiguous read of the covering span of rows."""
    rows = f["keep_idx"][i0:i1]
    if f.get("pair") is not None:            # difference of two raw files
        d, s = f["pair"].load_idx(rows, slice(c_lo, c_hi), f.get("bt", False))
        return d[:, csel], s[:, csel]
    a, b = int(rows[0]), int(rows[-1]) + 1
    out = []
    for name in (f["yvar"], "noise_uncertainty"):
        da = f["ds"][name]
        if slice_name is not None:
            da = da.sel(cloud_type=slice_name)
        arr = da.transpose("time", "wavenumber").isel(
            time=slice(a, b), wavenumber=slice(c_lo, c_hi)).values
        out.append(np.asarray(arr, dtype=float)[np.ix_(rows - a, csel)])
    d, s = out
    if f.get("bt"):                          # raw radiance -> brightness temp
        s = brightness_temp_uncertainty(wcols, d, s)   # uses the raw radiance
        d = inverse_planck(wcols, d)
    return d, s


def _run(aeri_paths, met_paths, met_var, quantity, skies, gof_metric, pool,
         scale_errors, min_points, min_samples_per_hour, single_sample_std,
         wnum_range, months, met_time_offset_hours, site, chunk, ex_wn,
         verbose, od_id=None, brightness_temp=False, met_kelvin=False,
         fit_method="york", pool_weighting="hours"):
    """Core driver. Stage A streams each file in ROW BLOCKS (whole hours,
    contiguous rows, all wavenumbers) and stores the hourly mean / sigma_y as
    float32 arrays (hours x wavenumbers); stage B fits `chunk` wavenumbers at
    a time. Skies sharing a cloud_type slice are handled in one pass, and only
    one slice's arrays are held in memory at once."""
    aeri_paths = _as_list(aeri_paths)
    skies = _as_list(skies)
    n_pairs = sum(isinstance(p, AeriPair) for p in aeri_paths)
    has_pairs = n_pairs > 0
    if has_pairs and n_pairs != len(aeri_paths):
        raise ValueError("Do not mix AeriPair and plain files in one call")
    _check_inputs(met_var, quantity, skies, gof_metric, pool,
                  single_sample_std, min_points, brightness_temp, has_pairs)
    if fit_method not in ("york", "odr"):
        raise ValueError('fit_method must be "york" or "odr"')
    if pool_weighting not in ("hours", "equal_years"):
        raise ValueError('pool_weighting must be "hours" or "equal_years"')
    if months is not None:
        months = (months,) if np.isscalar(months) else tuple(months)

    met = _load_met(met_paths, met_var, site, met_time_offset_hours,
                    met_kelvin)

    with ExitStack() as stack:                      # closes all files at end
        files = [_prepare_file(stack, p, quantity, skies, met, months)
                 for p in aeri_paths]
        for f in files:
            f["bt"] = brightness_temp and f.get("pair") is None
            if f.get("pair") is not None:
                f["bt"] = brightness_temp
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
        # Optical-depth screening: od_id == 0/False wavenumbers are dropped,
        # so no regression is run for them (results stay NaN; curves break).
        od_ok = None if od_id is None else _load_od_mask(od_id, len(wn))
        pos_all = np.arange(cols_all.size)          # position in the outputs
        pos_run = pos_all if od_ok is None else pos_all[od_ok[cols_all]]
        if pos_run.size == 0:
            raise ValueError("od_id screens out every wavenumber in range")
        od_flag = (np.ones(cols_all.size) if od_ok is None
                   else od_ok[cols_all]).astype(np.int8)
        cols_run = cols_all[pos_run]                # file-grid columns to fit
        c_lo, c_hi = int(cols_run[0]), int(cols_run[-1]) + 1
        csel, wcols = cols_run - c_lo, wn[cols_run]
        nr = cols_run.size

        # Inset wavenumbers -> nearest grid columns (must be inside range).
        ex_idx = []
        for e in _as_float_list(ex_wn):
            j = cols_all[np.argmin(np.abs(wn[cols_all] - e))]
            if abs(wn[j] - e) > 2 * np.median(np.diff(wn)):
                raise ValueError(f"ex_wn={e} is outside the wavenumber range")
            if od_ok is not None and not od_ok[j]:
                raise ValueError(f"ex_wn={e} (nearest {wn[j]:.2f} cm^-1) is "
                                 "screened out by od_id; choose another")
            ex_idx.append(int(j))

        # Groups of files that share one regression (pooled / per file).
        groups = ([list(range(len(files)))] if pool == "pooled"
                  else [[i] for i in range(len(files))])
        labels = (["pooled"] if pool == "pooled"
                  else [Path(f["path"]).stem for f in files])
        ng, ns, nc = len(groups), len(skies), cols_all.size
        # Row of each file inside its group's hour axis, and x per group.
        file_group, off = {}, {}
        gnh, X_g, SX_g = [], [], []
        segs = [[] for _ in groups]     # (first hour, n hours) of each file
        for gi, fis in enumerate(groups):
            o = 0
            for fi in fis:
                file_group[fi], off[fi] = gi, o
                segs[gi].append((o, files[fi]["x"].size))
                o += files[fi]["x"].size
            gnh.append(o)
            X_g.append(np.concatenate([files[i]["x"] for i in fis]))
            SX_g.append(np.concatenate([files[i]["sx"] for i in fis]))
        for f in files:
            f["blocks"] = _make_row_blocks(f["keep_idx"], f["inv"])

        slope = np.full((ng, ns, nc), np.nan)
        slope_err, icpt, gof, chi_sig = (slope.copy(), slope.copy(),
                                         slope.copy(), slope.copy())
        npts = slope.copy()
        points = {}              # (group, sky, column) -> x, sx, y, sy

        for slice_name, sky_list in files[0]["slices"].items():
            # ---- Stage A: hourly stats from contiguous row blocks ----------
            YB = {(g, k): np.full((gnh[g], nr), np.nan, np.float32)
                  for g in range(ng) for k in sky_list}
            SB = {key: arr.copy() for key, arr in YB.items()}
            for fi, f in enumerate(files):
                gi = file_group[fi]
                if verbose:
                    print(f"reading {f['path']} ({slice_name}): "
                          f"{len(f['blocks'])} blocks")
                for i0, i1, h0, h1 in f["blocks"]:
                    d, s = _read_rows(f, slice_name, i0, i1, c_lo, c_hi,
                                      csel, wcols)
                    invb = f["inv"][i0:i1] - h0
                    Mb = sparse.csr_matrix(
                        (np.ones(i1 - i0), (invb, np.arange(i1 - i0))),
                        shape=(h1 - h0, i1 - i0))
                    for sky in sky_list:
                        yb, sy = _hourly_stats(
                            d, s, Mb, invb, f["masks"][sky][i0:i1],
                            min_samples_per_hour, single_sample_std)
                        r0 = off[fi] + h0
                        YB[(gi, sky)][r0:r0 + h1 - h0] = yb
                        SB[(gi, sky)][r0:r0 + h1 - h0] = sy
                    del d, s

            # ---- Stage B: fit `chunk` wavenumbers at a time -----------------
            for gi in range(ng):
                X, SX = X_g[gi], SX_g[gi]
                for sky in sky_list:
                    si = skies.index(sky)
                    for c0 in range(0, nr, chunk):
                        c1 = min(c0 + chunk, nr)
                        Y = YB[(gi, sky)][:, c0:c1].astype(np.float64)
                        S = SB[(gi, sky)][:, c0:c1].astype(np.float64)
                        ok = np.isfinite(Y) & np.isfinite(S) & (S > 0)
                        N = ok.sum(0)
                        pp = pos_run[c0:c1]
                        npts[gi, si, pp] = N
                        good = N >= min_points
                        if not good.any():
                            continue
                        kw = None
                        if pool_weighting == "equal_years" and len(segs[gi]) > 1:
                            # Every file (year) gets the same TOTAL weight in
                            # each wavenumber's fit: the weights of file f are
                            # multiplied by N / (F * N_f), with N_f its valid
                            # hours, F the number of files with data and
                            # N = sum N_f (so the average factor is 1).
                            kw = np.ones(ok.shape)
                            Nf = [ok[o_:o_ + n_].sum(0) for o_, n_ in segs[gi]]
                            Fe = np.maximum(sum((q > 0) for q in Nf), 1)
                            with np.errstate(all="ignore"):
                                for (o_, n_), q in zip(segs[gi], Nf):
                                    kw[o_:o_ + n_] = np.where(
                                        q > 0, N / (Fe * q), 0.0)[None, :]
                        if fit_method == "york":
                            r = _york_fit(X, SX, np.where(good[None, :], Y,
                                                          np.nan), S,
                                          scale_errors, kw=kw)
                        else:                       # scipy ODR, per column
                            r = [np.full(c1 - c0, np.nan) for _ in range(5)]
                            for jj in np.flatnonzero(good):
                                m_ = ok[:, jj]
                                sc = (1.0 if kw is None
                                      else np.sqrt(kw[m_, jj]))
                                v = _fit_odr(X[m_], SX[m_] / sc, Y[m_, jj],
                                             S[m_, jj] / sc, scale_errors)
                                for q in range(5):
                                    r[q][jj] = v[q]
                        slope[gi, si, pp], slope_err[gi, si, pp] = r[0], r[1]
                        icpt[gi, si, pp] = r[2]
                        gof[gi, si, pp] = r[3] if gof_metric == "chi2_r" else r[4]
                        with np.errstate(all="ignore"):
                            chi_sig[gi, si, pp] = np.where(
                                N > 2, np.sqrt(2.0 / (N - 2)), np.nan)
                        for k, col in enumerate(cols_run[c0:c1]):
                            if int(col) in ex_idx and good[k]:
                                m_ = ok[:, k]            # keep inset points
                                points[(gi, sky, int(col))] = (
                                    X[m_], SX[m_], Y[m_, k], S[m_, k])
            del YB, SB

        res = xr.Dataset(
            {"slope": (("group", "sky", "wavenumber"), slope),
             "slope_err": (("group", "sky", "wavenumber"), slope_err),
             "intercept": (("group", "sky", "wavenumber"), icpt),
             "gof": (("group", "sky", "wavenumber"), gof),
             "chi2_sigma": (("group", "sky", "wavenumber"), chi_sig),
             "n": (("group", "sky", "wavenumber"), npts),
             "od_ok": (("wavenumber",), od_flag)},
            coords={"group": labels, "sky": skies,
                    "wavenumber": wn[cols_all]},
            attrs={"met_var": met_var, "quantity": quantity, "pool": pool,
                   "gof_metric": gof_metric, "fit_method": fit_method,
                   "pool_weighting": pool_weighting,
                   "scale_errors": int(scale_errors),
                   "min_points": min_points,
                   "min_samples_per_hour": min_samples_per_hour,
                   "single_sample_std": single_sample_std,
                   "x_uncertainty": "alpha (weights 1/alpha^2)",
                   "y_uncertainty": "sqrt(noise_hour^2 + std_hour^2)",
                   "chi2_sigma": "expected std of reduced chi2 = sqrt(2/(N-2))"})
    res.attrs["od_screened"] = int((od_flag == 0).sum())
    res.attrs["brightness_temp"] = int(brightness_temp)
    res.attrs["met_kelvin"] = int(met_kelvin)
    return res, points, ex_idx, [float(wn[j]) for j in ex_idx]


# --------------------------------------------------------------------------- #
# Public function 1: fit
# --------------------------------------------------------------------------- #
def fit_met_regression(aeri_paths, met_paths, met_var, sky="all",
                       quantity="difference", gof_metric="chi2_r",
                       pool="pooled", scale_errors=False, min_points=10,
                       min_samples_per_hour=1, single_sample_std="drop",
                       wnum_range=None, months=None,
                       met_time_offset_hours=0.0, site=None, chunk=100,
                       verbose=False, od_id=None, brightness_temp=False,
                       met_kelvin=False, fit_method="york",
                       pool_weighting="hours"):
    """ODR of AERI radiance (difference) vs a met variable, per wavenumber.

    Parameters
    ----------
    aeri_paths : path or list of paths
        AERI NetCDF file(s): difference files (quantity="difference") or
        plain radiance files (quantity="radiance"), or AeriPair(file1, file2)
        objects (aeri_pairs.py) to difference two raw files, optionally in
        brightness temperature.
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
        Multiply the slope uncertainty by sqrt(reduced chi-square). Default
        False: the unscaled York uncertainty (Wehr & Saleska 2017).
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
    od_id : path / array / None
        Optical-depth screening: one True/False (or 1/0) per wavenumber of
        the AERI files' full axis (CSV path or array). Wavenumbers with
        False/0 get no regression (slope, uncertainty, gof, n are NaN).
    brightness_temp : bool
        Regress brightness temperature (K) instead of radiance. Needs
        quantity="radiance" and aeri_utils.py. Each 8-min radiance is
        converted first (noise via brightness_temp_uncertainty), then
        averaged hourly with the same weights/method.
    met_kelvin : bool
        Express MeanTemp in K (adds 273.15; no effect on a two-file
        difference or on slopes, only on intercepts and labels).
    fit_method : {"york", "odr"}
        "york" (default): the York et al. exact straight-line solution
        (corrected algorithm of Wehr & Saleska 2017), vectorised over
        wavenumbers; "odr": scipy.odr, one wavenumber at a time (slow, kept
        as a cross-check). `chunk` = wavenumbers fitted at once.
    pool_weighting : {"hours", "equal_years"}
        Only for pool="pooled" with several files. "hours" (default): every
        hour counts according to its own uncertainties, so files with more
        valid hours weigh more. "equal_years": the weights of each file
        (year) are rescaled, per wavenumber, so every file has the same total
        weight (factor N / (F * N_file)). gof and uncertainties are then
        computed with these rescaled weights; scale_errors=True is advised.

    Returns
    -------
    xarray.Dataset with dims (group, sky, wavenumber) and variables
    slope, slope_err, intercept, gof, n (hours per regression).
    """
    res, _, _, _ = _run(aeri_paths, met_paths, met_var, quantity, sky,
                     gof_metric, pool, scale_errors, min_points,
                     min_samples_per_hour, single_sample_std, wnum_range,
                     months, met_time_offset_hours, site, chunk, None,
                     verbose, od_id, brightness_temp, met_kelvin, fit_method,
                     pool_weighting)
    return res


# --------------------------------------------------------------------------- #
# Plot helpers
# --------------------------------------------------------------------------- #
def _lim_tuple(lim, lo_default=None):
    """None -> None; L -> (-L, L) (or (lo_default, L)); (lo, hi) unchanged."""
    if lim is None:
        return None
    if np.isscalar(lim):
        L = abs(float(lim))
        return (-L, L) if lo_default is None else (lo_default, L)
    return (float(lim[0]), float(lim[1]))


def _masked_fit(rg, sky, slope_lim, gof_lim, gof_masks_slopes, max_gof=None):
    """Slope, slope_err and gof for one sky with out-of-limit values -> NaN."""
    b = rg["slope"].sel(sky=sky).values.copy()
    be = rg["slope_err"].sel(sky=sky).values.copy()
    g = rg["gof"].sel(sky=sky).values.copy()
    if max_gof is not None:                  # hide poor fits entirely
        bad = rg["gof"].sel(sky=sky).values > max_gof
        b[bad], be[bad] = np.nan, np.nan
    if slope_lim is not None:
        m = (b < slope_lim[0]) | (b > slope_lim[1])
        b[m], be[m] = np.nan, np.nan
    if gof_lim is not None:
        mg = (g < gof_lim[0]) | (g > gof_lim[1])
        g[mg] = np.nan
        if gof_masks_slopes:                # also hide the fits themselves
            b[mg], be[mg] = np.nan, np.nan
    return b, be, g


def _draw_inset(ax, pts, res_g, skies, wn_idx, wn_val, uncertainties,
                max_points, units, met_var, quantity, first, met_u=None,
                qlabel=None):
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
    mu = MET_UNITS.get(met_var, "") if met_u is None else met_u
    ax.set_xlabel(f"{met_var} ({mu})", fontsize=7)
    ax.set_ylabel(f"{qlabel or quantity} ({units})", fontsize=7)
    ax.tick_params(labelsize=7)


# --------------------------------------------------------------------------- #
# Public function 2: plot
# --------------------------------------------------------------------------- #
def plot_met_slopes(aeri_paths, met_paths, met_var, od_id=None,
                    quantity="difference",
                    skies=("all", "clear", "cloudy"), mismatched_sky=False,
                    uncertainties=True, gof=False, gof_metric="chi2_r",
                    n_panel=True, ex_wn=None, pool="pooled",
                    scale_errors=False, min_points=10, min_samples_per_hour=1,
                    single_sample_std="drop", wnum_range=None, months=None,
                    met_time_offset_hours=0.0, site=None, chunk=100,
                    units="RU", max_inset_points=400, figsize=None, dpi=300,
                    save_path=None, show=False, verbose=False,
                    brightness_temp=False, met_kelvin=False, fit_method="york",
                    slope_ylim=None, gof_ylim=None, gof_masks_slopes=False,
                    pool_weighting="hours", max_gof=None):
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
    od_id : path / array / None
        Optical-depth screening: one True/False (or 1/0) per wavenumber of
        the AERI files' full axis, as a CSV path or an array. Wavenumbers
        with False/0 are filtered out: no regression is run for them and
        every panel shows a gap there. ex_wn must avoid screened values.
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
        Radiance units for labels (default "RU"; "K" is used automatically
        with brightness_temp).
    brightness_temp, met_kelvin : bool
        Plot brightness temperature (needs quantity="radiance") and/or give
        MeanTemp in K; see fit_met_regression.
    max_inset_points : int
        Max points drawn per sky in an inset (display only).
    fit_method : {"york", "odr"}
        Straight-line solver (see fit_met_regression). scale_errors defaults
        to False here as well.
    slope_ylim, gof_ylim : float or (lo, hi) or None
        Mask for the plot: slope (or gof) values outside the limits are not
        drawn (their uncertainty envelopes too) and the axis is set to the
        limits. A single number L means (-L, L) for the slope and (0, L)
        for gof, so values above the limit are hidden.
    pool_weighting : {"hours", "equal_years"}
        "equal_years" gives every file (year) the same total weight in a
        pooled fit (see fit_met_regression).
    max_gof : float or None
        Do not plot the slopes (curve, envelope, connectors) of wavenumbers
        whose gof (reduced chi-square, or RMSE if gof_metric='rmse') is above
        this value. Works alongside slope_ylim / gof_ylim; the gof panel still
        shows the values unless gof_ylim hides them.
    gof_masks_slopes : bool
        If True, wavenumbers whose gof is outside gof_ylim are also hidden in
        the slope panel (and the connectors).
    figsize, dpi, save_path, show : usual matplotlib options.

    Returns
    -------
    (fig, results) : the figure and the fit Dataset from fit_met_regression.
    """
    if brightness_temp:
        units = "K"                  # y quantity is brightness temperature
    is_pair = any(isinstance(p, AeriPair) for p in _as_list(aeri_paths))
    qlabel = ("Brightness temperature" if brightness_temp else "Radiance") + (
        " difference" if (is_pair or quantity == "difference") else "")
    slope_lim = _lim_tuple(slope_ylim)           # mask + axis limits
    gof_lim = _lim_tuple(gof_ylim, 0.0)
    skies = list(skies)
    if mismatched_sky and "mismatch" not in skies:
        skies.append("mismatch")
    ex_wn = _as_float_list(ex_wn)

    res, points, ex_idx, ex_vals = _run(
        aeri_paths, met_paths, met_var, quantity, skies, gof_metric, pool,
        scale_errors, min_points, min_samples_per_hour, single_sample_std,
        wnum_range, months, met_time_offset_hours, site, chunk, ex_wn,
        verbose, od_id, brightness_temp, met_kelvin, fit_method,
        pool_weighting)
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
    met_u = met_unit_label(met_var, met_kelvin)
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
        bm = {}                       # masked slopes (for the connectors)

        for sky in skies:
            c = SKY_COLORS[sky]
            b, be, gv = _masked_fit(rg, sky, slope_lim, gof_lim,
                                    gof_masks_slopes, max_gof)
            bm[sky] = b
            n = rg["n"].sel(sky=sky).values
            nmed = int(np.nanmedian(n)) if np.isfinite(n).any() else 0
            lab = f"{sky} (N = {nmed})"
            axs.plot(wn, b, color=c, lw=1.0, label=lab)
            if uncertainties:
                axs.fill_between(wn, b - be, b + be, color=c, alpha=0.25,
                                 lw=0)
            if "gof" in axes:
                axes["gof"].plot(wn, gv,
                                 color=c, lw=0.9)
            if "n" in axes:
                axes["n"].plot(wn, n, color=c, lw=0.9)
        axs.axhline(0, color="0.5", lw=0.6, ls=":")
        if slope_lim is not None:
            axs.set_ylim(*slope_lim)
        if gof_lim is not None and "gof" in axes:
            axes["gof"].set_ylim(*gof_lim)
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
            sub = gs[0, gi].subgridspec(1, n_ex, wspace=0.1)
            for k, wv in enumerate(ex_vals):
                axi = fig.add_subplot(sub[0, k])
                # sample points stored during the fit, keyed by file-grid col
                pts = {sky: points[(gi, sky, ex_idx[k])] for sky in skies
                       if (gi, sky, ex_idx[k]) in points}
                _draw_inset(axi, pts, rg, skies, k, wv, uncertainties,
                            max_inset_points, units, met_var, quantity,
                            first=(k == 0), met_u=met_u, qlabel=qlabel)
                if k == 0 and pts:
                    axi.legend(fontsize=6, loc="best", markerscale=3)
                # connectors from both lower corners to each sky's point
                jj = int(np.argmin(np.abs(wn - wv)))
                for sky in skies:
                    bv = bm[sky][jj]
                    if not np.isfinite(bv):
                        continue
                    for corner in ((0, 0), (1, 0)):
                        fig.add_artist(ConnectionPatch(
                            xyA=corner, coordsA=axi.transAxes,
                            xyB=(wn[jj], bv), coordsB=axs.transData,
                            color=SKY_COLORS[sky], lw=0.6, alpha=0.7))
                    axs.plot(wn[jj], bv, "o", ms=3, color=SKY_COLORS[sky])

    qname = qlabel.lower()
    #fig.suptitle(f"ODR slope of {qname} vs {met_var} "
    #             f"({'pooled' if pool == 'pooled' else 'per file'})",
    #             fontsize=10)
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    return fig, res


def _cli(argv=None):
    """Command line: python met_var_regressions.py aeri.nc --met-paths met.nc
    --met-var MeanTemp --slope-ylim 0.2 --gof-ylim 0 5 -o out.png"""
    import argparse
    ap = argparse.ArgumentParser(description=_cli.__doc__)
    ap.add_argument("aeri_paths", nargs="+")
    ap.add_argument("--met-paths", nargs="+", required=True)
    ap.add_argument("--met-var", required=True)
    ap.add_argument("--od-id")
    ap.add_argument("--quantity", default="difference", choices=VALID_QUANTITY)
    ap.add_argument("--skies", nargs="+", default=["all", "clear", "cloudy"])
    ap.add_argument("--mismatched-sky", action="store_true")
    ap.add_argument("--no-uncertainties", action="store_true")
    ap.add_argument("--gof", action="store_true")
    ap.add_argument("--gof-metric", default="chi2_r", choices=VALID_GOF)
    ap.add_argument("--ex-wn", nargs="+", type=float)
    ap.add_argument("--pool", default="pooled", choices=VALID_POOL)
    ap.add_argument("--pool-weighting", default="hours",
                    choices=("hours", "equal_years"))
    ap.add_argument("--scale-errors", action="store_true")
    ap.add_argument("--fit-method", default="york", choices=("york", "odr"))
    ap.add_argument("--min-points", type=int, default=10)
    ap.add_argument("--wnum-range", nargs=2, type=float)
    ap.add_argument("--months", nargs="+", type=int)
    ap.add_argument("--brightness-temp", action="store_true")
    ap.add_argument("--met-kelvin", action="store_true")
    ap.add_argument("--slope-ylim", nargs="+", type=float, help="L or LO HI")
    ap.add_argument("--gof-ylim", nargs="+", type=float, help="L or LO HI")
    ap.add_argument("--gof-masks-slopes", action="store_true")
    ap.add_argument("--max-gof", type=float, help="hide slopes with gof above")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("-o", "--save-path")
    a = ap.parse_args(argv)
    lim = lambda v: None if v is None else (v[0] if len(v) == 1 else tuple(v))
    return plot_met_slopes(
        a.aeri_paths, a.met_paths, a.met_var, od_id=a.od_id,
        quantity=a.quantity, skies=a.skies, mismatched_sky=a.mismatched_sky,
        uncertainties=not a.no_uncertainties, gof=a.gof,
        pool_weighting=a.pool_weighting,
        gof_metric=a.gof_metric, ex_wn=a.ex_wn, pool=a.pool,
        scale_errors=a.scale_errors, fit_method=a.fit_method,
        min_points=a.min_points,
        wnum_range=tuple(a.wnum_range) if a.wnum_range else None,
        months=a.months, brightness_temp=a.brightness_temp,
        met_kelvin=a.met_kelvin, slope_ylim=lim(a.slope_ylim),
        gof_ylim=lim(a.gof_ylim), gof_masks_slopes=a.gof_masks_slopes,
        max_gof=a.max_gof,
        dpi=a.dpi, save_path=a.save_path, show=a.save_path is None)


if __name__ == "__main__":
    _cli()
