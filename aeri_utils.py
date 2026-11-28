"""Helper functions for AERI / ceilometer analysis (Python port of the MATLAB utilities).

Requires: numpy, pandas.
Arrays are NumPy arrays; for spectra, time is axis 0 and wavenumber is the last axis.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# ----------------------------------------------------------------------------
# Time and generic uncertainty helpers
# ----------------------------------------------------------------------------
DATETIME_EPOCH = np.datetime64("2000-01-01T00:00:00", "ns")  # MJD 51544


def mjd_to_dt(x) -> np.ndarray:
    """File DATETIME (days since 2000-01-01, i.e. MJD - 51544) -> datetime64[ns].

    Same result as MATLAB: datetime(x + 51544, 'ConvertFrom', 'modifiedjuliandate').
    NaN inputs become NaT.
    """
    x = np.asarray(x, dtype=float)
    ns = np.round(x * 86400e9)
    out = DATETIME_EPOCH + np.where(np.isfinite(ns), ns, 0).astype("int64").astype("timedelta64[ns]")
    return np.where(np.isfinite(ns), out, np.datetime64("NaT"))


def quadrature(sigma1, sigma2):
    """Combine independent uncertainties of a SUM or DIFFERENCE: sqrt(s1^2 + s2^2)."""
    return np.sqrt(np.square(sigma1) + np.square(sigma2))


def product_uncertainty(x, y, del_x, del_y, z):
    """Uncertainty of z = x*y or z = x/y from relative uncertainties.

    (Your MATLAB `additive_uncertainty`; it is really the multiplicative rule.
    For z = x + y or x - y use `quadrature(del_x, del_y)` instead.)
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(z) * np.sqrt((del_x / x) ** 2 + (del_y / y) ** 2)

def keep_summer_months(ds: xr.Dataset, months=(6, 7, 8)) -> xr.Dataset:
    """Return a new Dataset containing only times that fall in the given months.

    Defaults to June, July, August (JJA). Keeps those months from every year
    present in the data. The original Dataset is not modified.
    """
    mask = ds["time"].dt.month.isin(months)
    return ds.isel(time=mask.values)


# ----------------------------------------------------------------------------
# AERI-specific functions
# ----------------------------------------------------------------------------
_C1 = 1.191066e-8   # W / (m^2 sr cm^-4)
_C2 = 1.438833      # K cm

def inverse_planck(wn, rad):
    """Brightness temperature (K) from radiance.

    wn  : wavenumbers in cm^-1, shape (nwn,)
    rad : radiance in RU = mW / (m^2 sr cm^-1), shape (..., nwn)

    Radiances <= 0 return NaN. (The MATLAB version used real(), which turned
    negative radiances into plausible-looking but meaningless temperatures.)
    """
    wn = np.asarray(wn, float)
    rad = np.asarray(rad, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        B = np.where(rad > 0, rad / 1000.0, np.nan)          # W / (m^2 sr cm^-1)
        return _C2 * wn / np.log1p(_C1 * wn**3 / B)


def brightness_temp_uncertainty(wn, rad, rad_err):
    """First-order uncertainty in brightness temperature (K) from a radiance uncertainty (RU).

    Use this instead of inverse_planck(wn, rad_err): the brightness temperature
    *of* an error radiance is not the error *in* brightness temperature.
    """
    wn = np.asarray(wn, float)
    rad = np.asarray(rad, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        B = np.where(rad > 0, rad / 1000.0, np.nan)
        a = _C1 * wn**3
        L = np.log1p(a / B)
        dT_dB = _C2 * wn * a / (L**2 * B * (B + a))
        return dT_dB * np.asarray(rad_err, float) / 1000.0


# ----------------------------------------------------------------------------
# Basic meteorological conversions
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


# ----------------------------------------------------------------------------
# Huang et al., TCWV decomposition
# ----------------------------------------------------------------------------
def TOqRH(sat_vap, delta_rh, p=101325.0):
    """Humidity component of the specific-humidity change, in kg/kg.

    sat_vap  : saturation vapour pressure in Pa
    delta_rh : change in RH as a FRACTION (percent / 100)
    p        : pressure in Pa (defaults to 101325, as in the MATLAB version)
    Multiply by 1000 to compare with the g/kg output of spec_humid_from_vap.
    """
    q_sat = 0.622 * np.asarray(sat_vap, float) / p
    return q_sat * np.asarray(delta_rh, float)


def TOqT(q0, T0, delta_T):
    """Temperature component of the specific-humidity change (same units as q0).

    T0 must be in KELVIN; delta_T may be in K or deg C (it is a difference).
    """
    Lv = 2.5e6      # J/kg
    Rv = 461.5      # J/(kg K)
    return (Lv * np.asarray(q0, float) * np.asarray(delta_T, float)) / (Rv * np.asarray(T0, float) ** 2)


# ----------------------------------------------------------------------------
# Band means with inverse-variance weights
# ----------------------------------------------------------------------------
def weighted_mean_unc(x, sigma, axis=-1, rho=0.0):
    """Inverse-variance weighted mean and its uncertainty along `axis`.

    Weights are w = 1/sigma^2. NaN or non-positive sigma values are ignored.

    rho is the assumed constant correlation between the errors of the averaged
    channels:
        rho = 0 : independent errors,  sigma_mean = 1 / sqrt(sum w)
        rho = 1 : fully correlated,    sigma_mean = sum(1/sigma) / sum(w)
    Neighbouring AERI channels are strongly correlated, so the truth is closer
    to rho = 1 than rho = 0 for a band average; report both if unsure.
    """
    x = np.asarray(x, float)
    sigma = np.asarray(sigma, float)
    ok = np.isfinite(x) & np.isfinite(sigma) & (sigma > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(ok, 1.0 / sigma**2, 0.0)
        inv_s = np.where(ok, 1.0 / sigma, 0.0)
    sum_w = w.sum(axis=axis)
    sum_inv = inv_s.sum(axis=axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(ok, w * x, 0.0).sum(axis=axis) / sum_w
        var = ((1.0 - rho) * sum_w + rho * sum_inv**2) / sum_w**2
    unc = np.sqrt(var)
    mean = np.where(sum_w > 0, mean, np.nan)
    unc = np.where(sum_w > 0, unc, np.nan)
    return mean, unc


def band_mean(wavenumbers, diffs, band_limits, rho=0.0):
    """Weighted band means for several sky types.

    wavenumbers : (nwn,)
    diffs       : list over sky types of (values, sigma), each (ntime, nwn)
    band_limits : list of (lo, hi) wavenumber limits
    rho         : assumed channel-to-channel error correlation (see weighted_mean_unc)

    Returns result[sky][band] = (mean (ntime,), uncertainty (ntime,)).
    """
    wavenumbers = np.asarray(wavenumbers, float)
    result = []
    for values, sigma in diffs:
        per_band = []
        for lo, hi in band_limits:
            idx = np.flatnonzero((wavenumbers >= lo) & (wavenumbers <= hi))
            per_band.append(weighted_mean_unc(np.asarray(values)[:, idx],
                                              np.asarray(sigma)[:, idx], axis=1, rho=rho))
        result.append(per_band)
    return result


# ----------------------------------------------------------------------------
# UQAM ceilometer (SkyVUE PRO / CS135 CS-messages)
# ----------------------------------------------------------------------------
_TS_PAT = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) UTC$")
_HDR_PAT = re.compile(r"^CS.\d{6}$")


def read_ceilometer_cbh(filename, no_cloud_as_nan=False) -> pd.DataFrame:
    """First cloud base height from CS135 CS-messages.

    Returns a DataFrame indexed by UTC time with columns
      cbh      : lowest cloud base height in metres, or -1 if no cloud base
                 detected (NaN instead if no_cloud_as_nan=True)
      obscured : True if status 5 (full obscuration, no cloud base)
      precip   : True if the instrument's precipitation flag is set
    """
    with open(filename, "r", errors="replace") as fh:
        text = fh.read()
    lines = [re.sub(r"[\x01-\x04\r]", "", ln) for ln in re.split(r"\r\n|\r|\n", text)]

    times, cbh, obscured, precip = [], [], [], []
    last_t = pd.NaT

    for i in range(len(lines) - 1):
        ln = lines[i].strip()

        # logger timestamp line
        m = _TS_PAT.match(ln)
        if m:
            last_t = pd.Timestamp(m.group(1), tz="UTC")
            continue

        # message header, e.g. CS0014006
        if not _HDR_PAT.match(ln):
            continue

        # detection line: status+W/A, tr, h1, h2, h3, h4, flags
        f = lines[i + 1].split()
        if len(f) != 7:
            continue

        status = f[0][0]
        try:
            flag_word1 = int(f[6][:4], 16)      # most significant alarm word
        except ValueError:
            continue

        if status in "1234" and "/" not in f[2]:
            try:
                h = float(f[2])
            except ValueError:
                h = np.nan
            if not flag_word1 & 0x8000:         # bit set = metres, clear = feet
                h *= 0.3048
        else:
            h = -1.0                             # status 0, 5, 6 or '/' -> no cloud base

        times.append(last_t)
        cbh.append(h)
        obscured.append(status == "5")
        precip.append(bool(flag_word1 & 0x4000))  # bit 0x4000 = precipitation

    df = pd.DataFrame(
        {"cbh": cbh, "obscured": obscured, "precip": precip},
        index=pd.DatetimeIndex(pd.to_datetime(times, utc=True), name="time"),
    )
    if no_cloud_as_nan:
        df.loc[df["cbh"] == -1, "cbh"] = np.nan
    return df


# ----------------------------------------------------------------------------
# Misclassification variance for the cloud classifier
# ----------------------------------------------------------------------------
def alpha_knn(p, s, f, var_11, var_01, mu_11, mu_01):
    """Variance of radiances in the 'classified positive' group due to a mixture of
    true positives and false positives.

    p     : probability an observation is positive in the truth (ceilometer) data
    s     : sensitivity (true positive rate) from the confusion matrix
    f     : false positive rate from the confusion matrix
    var_11, var_01 : variances (RU^2, per wavenumber) of the true-positive and
                     false-positive observations
    mu_11, mu_01   : means (RU, per wavenumber) of the same two groups
    """
    # Bayes' rule: probability that a positive classification is a true positive
    w = s * p / (s * p + f * (1.0 - p))
    # Law of total variance for a two-component mixture
    return w * var_11 + (1.0 - w) * var_01 + w * (1.0 - w) * (np.asarray(mu_11) - np.asarray(mu_01)) ** 2


# ----------------------------------------------------------------------------
# Reading the 8-minute AERI output, whether it is one file or one file per period
# ----------------------------------------------------------------------------
def aeri_output_files(spec) -> list:
    """A folder, one file, a list of files, or a glob pattern such as 'out/all_8_minute_Gault_*.nc' -> sorted Paths."""
    if isinstance(spec, (list, tuple)):
        files = [Path(p) for p in spec]
    elif Path(spec).is_dir():
        files = list(Path(spec).glob("*.nc"))
    else:
        s = str(spec)
        if any(c in s for c in "*?["):
            p = Path(s)
            files = list(p.parent.glob(p.name))
        else:
            files = [Path(s)]
    if not files:
        raise FileNotFoundError(f"No AERI output files match {spec!r}")
    return sorted(files)


def read_aeri_times(spec, step=np.timedelta64(8, "m")) -> np.ndarray:
    """The time grid covered by the AERI output file(s), as a regular grid (any gap between files is filled)."""
    import xarray as xr
    parts = []
    for f in aeri_output_files(spec):
        with xr.open_dataset(f) as ds:
            parts.append(ds["time"].values.astype("datetime64[ns]"))
    t = np.unique(np.concatenate(parts))
    return np.arange(t[0], t[-1] + step, step)


def load_aeri(spec, wn_range=None, time_range=None, variables=("radiance",)):
    """Read 8-minute AERI output (a folder of .nc files, one file, a list, or a glob) into one Dataset.

    wn_range   (lo, hi) in cm^-1, e.g. (500, 1250): only those channels are kept
    time_range (start, end), e.g. ("2024-06-01", "2024-08-31"): only those bins are kept
    variables  time-dependent variables to load, e.g. ("radiance", "noise_uncertainty", "n_spectra_qc").
               (Not flag_totals: it has no time axis.)

    Each file is cut down before it is loaded, so memory is set by what you ask for, not by the size of the files.
    """
    import warnings
    import xarray as xr
    parts = []
    for f in aeri_output_files(spec):
        with xr.open_dataset(f) as ds:
            sub = ds[list(variables)]
            if time_range is not None:
                sub = sub.sel(time=slice(*time_range))
            if wn_range is not None:
                sub = sub.sel(wavenumber=slice(*wn_range))
            if sub.sizes["time"]:
                parts.append(sub.load())
    if not parts:
        raise ValueError("No AERI data in the requested range")
    out = xr.concat(parts, dim="time")
    t = out["time"].values
    if ((t - t.astype("datetime64[D]")) % np.timedelta64(8, "m") != np.timedelta64(0, "ns")).any():
        warnings.warn("These bins are not on the midnight-anchored 8-minute lattice (they were made by an older "
                      "version of the AERI step). Re-run it before matching them with the ceilometer data.")
    return out
