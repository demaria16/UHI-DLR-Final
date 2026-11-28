#!/usr/bin/env python3
"""Ceilometer truth labels at the AERI feature times, for every site and summer, in one combined NetCDF.

Input
    A folder of KNN feature files, one per site per summer, named  Features_<site>_<year>.nc
    (e.g. Features_Gault_2024.nc, Features_Burnside_2022.nc). Each file has `features(time, feature)`.
    One ceilometer record per site (see SITES), which may span several years.

For every feature row the site's ceilometer gives:
    Clouds = 1 (any cloud among the bin's samples), 0 (clear), NaN (unknown)
    CBH    = cloud base height (m): mean lowest cloud base over the bin's cloudy samples.
             Only defined where Clouds = 1; NaN for clear and for unknown rows.
    CloudFraction = fraction of the bin's ceilometer samples that saw a cloud (0-1). NaN where Clouds is NaN.

Grid checks
    The ceilometer files are expected to be in 8-minute bins already. Both the ceilometer and the feature
    times are checked to sit on the midnight-anchored 8-minute lattice, the ceilometer's median step is
    checked to be 8 minutes, and a per-site, per-year summary shows how many feature rows fall inside the
    ceilometer record (a summer with no overlap usually means the wrong ceilometer file).

Outputs (out_dir)
    Ceilometer Truth <site> (with times).csv   Time, Clouds, CBH, CloudFraction, QCCounts, note (all years)
    Truth_and_Features.nc                      all sites and summers together, dims (site, time, feature):
        features(site, time, feature)    NaN where the site has no feature row at that time
        truth(site, time)                1 / 0 / NaN
        cbh(site, time)                  cloud base height (m) where truth = 1, else NaN
        cloud_fraction(site, time)       fraction of ceilometer samples with a cloud
        truth_n_samples(site, time)      ceilometer samples behind each label
        has_features(site, time)         True where the site has a feature row
        coords: site, time, feature, ceilometer(site) = which ceilometer labelled the site

NaN truth means "no usable ceilometer data for that feature row". Drop those rows (from the features and
the truth together) before training or scoring.

Usage
    python ceilometer_truth.py "KNN features" [--out-dir DIR]

Requires: numpy, pandas, xarray, netCDF4.
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
FEATURES_DIR = Path("/Volumes/Luke Martin's Hard Drive/KNN Features/")        # folder of Features_<site>_<year>.nc (used if none is given)

# One entry per site. The site decides everything about its ceilometer file:
#   ceilometer : path, glob pattern (e.g. "gault/Ceilometer_*.nc") or list of either; all matches are concatenated
#   cbh_var    : variable holding the cloud base height in that file
#   count_var  : variable holding the number of QC-passing samples per bin
#   source     : label stored in the output's `ceilometer` coordinate
SITES = {
    "G": {"ceilometer": "gault_ceilometer.nc", "cbh_var": "height1", "count_var": "n_samples_qc",
              "source": "Ceilometer (netCDF)"},
    "B": {"ceilometer": "uqam_ceilometer.nc", "cbh_var": "cbh", "count_var": "n_samples",
                 "source": "UQAM CS135"},
}
OUT_NC = "Truth_and_Features.nc"
WRITE_CSV = False        # per-site "(with times)" CSV
MIN_QC_SAMPLES = 1      # a bin needs at least this many ceilometer samples to be labelled
STEP = pd.Timedelta(minutes=8)
FEATURE_FILE_RE = re.compile(r"^Features_(?P<site>.+)_(?P<year>\d{4})\.nc$", re.IGNORECASE)


# ----------------------------------------------------------------------------
# Grid checks
# ----------------------------------------------------------------------------
def check_lattice(times, name=""):
    """All times must sit on the midnight-anchored 8-minute lattice."""
    t = pd.DatetimeIndex(times).values.astype("datetime64[ns]")
    off = (t - t.astype("datetime64[D]")) % STEP.to_timedelta64()
    bad = off != np.timedelta64(0, "ns")
    if bad.any():
        raise ValueError(f"{name}: {bad.sum()} of {len(t)} times are not on the midnight-anchored 8-minute "
                         f"lattice (first: {pd.Timestamp(t[bad][0])}). The data must be binned into 8-minute "
                         "bins starting at 00:00 UTC.")


def check_ceilometer_grid(site, ceil: pd.DataFrame):
    """The ceilometer record must already be in 8-minute bins on the same lattice as the AERI features."""
    check_lattice(ceil.index, f"{site} ceilometer")
    steps = ceil.index.to_series().diff().dropna()
    if len(steps) and steps.median() != STEP:
        raise ValueError(f"{site} ceilometer: median time step is {steps.median()}, expected {STEP}. "
                         "The ceilometer data does not look like it is in 8-minute bins.")


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_features(path) -> pd.DataFrame:
    """One Features_<site>_<year>.nc -> DataFrame indexed by Time, one column per feature."""
    with xr.open_dataset(path) as ds:
        return pd.DataFrame(ds["features"].values,
                            index=pd.DatetimeIndex(ds["time"].values.astype("datetime64[ns]"), name="Time"),
                            columns=[str(f) for f in ds["feature"].values])


def find_feature_files(features_dir, sites) -> dict:
    """Scan the folder -> {site: [(year, path), ...]} sorted by year. Site names match case-insensitively."""
    features_dir = Path(features_dir)
    if not features_dir.is_dir():
        raise FileNotFoundError(f"Features folder not found: {features_dir}")
    canon = {s.lower(): s for s in sites}
    found: dict = {}
    for path in sorted(features_dir.glob("*.nc")):
        m = FEATURE_FILE_RE.match(path.name)
        if m is None:
            print(f"  skipping {path.name}: does not match Features_<site>_<year>.nc")
            continue
        site = canon.get(m["site"].lower())
        if site is None:
            raise ValueError(f"{path.name}: site '{m['site']}' is not one of the configured sites "
                             f"({', '.join(sites)}).")
        year = int(m["year"])
        if any(y == year for y, _ in found.get(site, [])):
            raise ValueError(f"More than one feature file for {site} {year}.")
        found.setdefault(site, []).append((year, path))
    return {s: sorted(v) for s, v in found.items()}


def load_site_features(site, files) -> pd.DataFrame:
    """Load and stack all summers of one site, checking each file on the way."""
    frames = []
    for year, path in files:
        df = load_features(path)
        check_lattice(df.index, path.name)
        if df.index.duplicated().any():
            raise ValueError(f"{path.name}: duplicate times.")
        stray = df.index.year != year
        if stray.any():
            print(f"  WARNING {path.name}: {stray.sum()} times are not in {year} "
                  f"(first: {df.index[stray][0]}).")
        frames.append(df)
    columns = list(frames[0].columns)
    for (_, path), df in zip(files, frames):
        if list(df.columns) != columns:
            raise ValueError(f"{path.name}: feature columns differ from {files[0][1].name}.")
    out = pd.concat(frames).sort_index()
    if out.index.duplicated().any():
        raise ValueError(f"{site}: feature files overlap in time.")
    return out


def load_ceilometer(site, cfg):
    """The site's ceilometer file(s) -> (DataFrame indexed by Time with Clouds, CBH, CloudFraction, QCCounts, paths)."""
    spec = cfg["ceilometer"]
    specs = [spec] if isinstance(spec, (str, Path)) else list(spec)
    paths = sorted({Path(p) for s in specs for p in glob.glob(str(s))})
    if not paths:
        raise FileNotFoundError(f"{site}: no ceilometer file matches {spec}")
    frames = []
    for path in paths:
        with xr.open_dataset(path) as ds:
            frames.append(pd.DataFrame(
                {"Clouds": ds["cloud"].values.astype(float),
                 "CBH": ds[cfg["cbh_var"]].values.astype(float),
                 "CloudFraction": ds["cloud_fraction"].values.astype(float),
                 "QCCounts": ds[cfg["count_var"]].values.astype(float)},
                index=pd.DatetimeIndex(ds["time"].values.astype("datetime64[ns]"), name="Time")))
    out = pd.concat(frames).sort_index()
    if out.index.duplicated().any():
        raise ValueError(f"{site} ceilometer: duplicate times (overlapping files?).")
    return out, paths


# ----------------------------------------------------------------------------
# Labelling
# ----------------------------------------------------------------------------
def sync(ceil: pd.DataFrame, feature_times: pd.DatetimeIndex, min_qc_samples=MIN_QC_SAMPLES) -> pd.DataFrame:
    """Label each feature time: Clouds = 1 (any cloud), 0 (clear), or NaN (unknown), with the cloud base height.

    Both grids have already been checked against the 8-minute lattice, so a plain reindex lines them up.
    """
    # Feature times outside the ceilometer's period (e.g. a summer the ceilometer did not run) are unknown.
    in_period = feature_times.isin(ceil.index)
    sel = ceil.reindex(feature_times)
    n_qc = sel["QCCounts"].fillna(0)
    label = sel["Clouds"].astype(float)
    # Bins with no ceilometer data (gaps, all samples flagged) are unknown, not cloudy.
    label[n_qc < min_qc_samples] = np.nan
    reason = np.select(
        [~in_period, n_qc == 0, n_qc < min_qc_samples, label.isna()],
        ["outside ceilometer period", "no QC-passing samples", "too few samples",
         "no label (obscured, or no valid cloud height)"],
        default="",
    )
    # A cloud base only exists where a cloud was seen: NaN for clear and unknown rows.
    cbh = sel["CBH"].astype(float)
    cbh[label != 1] = np.nan
    # Cloud fraction follows the label: unknown rows stay NaN, so it never contradicts it.
    frac = sel["CloudFraction"].astype(float)
    frac[label.isna()] = np.nan
    return pd.DataFrame({"Clouds": label, "CBH": cbh, "CloudFraction": frac, "QCCounts": n_qc, "note": reason},
                        index=feature_times)


def print_year_summary(site, truth: pd.DataFrame, ceil: pd.DataFrame):
    """Per-summer check of how the AERI feature times line up with the ceilometer record."""
    for year, t in truth.groupby(truth.index.year):
        on_record = int(t.index.isin(ceil.index).sum())
        print(f"  {site} {year}: {len(t)} feature rows, {on_record} inside the ceilometer record -> "
              f"{int((t.Clouds == 1).sum())} cloudy, {int((t.Clouds == 0).sum())} clear, "
              f"{int(t.Clouds.isna().sum())} unknown")
        #if on_record == 0:
        #    print(f"  WARNING {site} {year}: the ceilometer record does not cover any of these feature times.")


# ----------------------------------------------------------------------------
# Combined dataset
# ----------------------------------------------------------------------------
def build_dataset(results: dict) -> xr.Dataset:
    """results[site] = {"features": DataFrame, "truth": DataFrame from sync(), "source": str}."""
    sites = list(results)
    columns = list(results[sites[0]]["features"].columns)
    for s in sites:
        if list(results[s]["features"].columns) != columns:
            raise ValueError(f"Feature columns differ between sites ({s})")

    idx = results[sites[0]]["features"].index
    for s in sites[1:]:
        idx = idx.union(results[s]["features"].index)

    def stack(frame_key, col=None):
        return np.stack([(results[s][frame_key] if col is None else results[s][frame_key][col])
                         .reindex(idx).to_numpy(float) for s in sites])

    has = np.stack([idx.isin(results[s]["features"].index) for s in sites])
    ds = xr.Dataset(
        {
            "features": (("site", "time", "feature"), stack("features")),
            "truth": (("site", "time"), stack("truth", "Clouds")),
            "cbh": (("site", "time"), stack("truth", "CBH")),
            "cloud_fraction": (("site", "time"), stack("truth", "CloudFraction")),
            "truth_n_samples": (("site", "time"), stack("truth", "QCCounts")),
            "has_features": (("site", "time"), has),
        },
        coords={"site": sites, "time": idx.to_numpy(), "feature": columns,
                "ceilometer": ("site", [results[s]["source"] for s in sites])},
    )
    ds["cbh"].attrs.update(units="m", long_name="lowest cloud base height, mean over the bin's cloudy samples "
                                               "(NaN unless truth = 1)")
    ds["cloud_fraction"].attrs.update(units="1", long_name="fraction of the bin's ceilometer samples with a cloud "
                                                           "(NaN where truth is NaN)")
    ds.attrs["description"] = ("AERI cloud-detection features and ceilometer truth labels per site, all summers, "
                               "on 8-minute left-edge bins (UTC). truth: 1 cloud, 0 clear, NaN unknown.")
    ds.attrs["feature_files"] = "; ".join(p.name for s in sites for p in results[s]["feature_paths"])
    return ds


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(features_dir=None, sites=None, out_dir=None, min_qc_samples=MIN_QC_SAMPLES) -> xr.Dataset:
    """Run the whole step on a folder of Features_<site>_<year>.nc files."""
    features_dir = FEATURES_DIR if features_dir is None else features_dir
    sites = SITES if sites is None else sites
    out_dir = Path(".") if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = find_feature_files(features_dir, sites)
    for site in sites:
        if site not in files:
            print(f"{site}: no feature files in {features_dir}, skipping")
    if not files:
        raise FileNotFoundError(f"No Features_<site>_<year>.nc files found in {features_dir}")

    results = {}
    for site in sites:
        if site not in files:
            continue
        print(f"{site}: {len(files[site])} summers ({', '.join(str(y) for y, _ in files[site])})")
        feats = load_site_features(site, files[site])
        ceil, ceil_paths = load_ceilometer(site, sites[site])
        check_ceilometer_grid(site, ceil)
        truth = sync(ceil, feats.index, min_qc_samples)

        print_year_summary(site, truth, ceil)
        print(f"  total: {len(truth)} feature rows: {int((truth.Clouds == 1).sum())} cloudy, "
              f"{int((truth.Clouds == 0).sum())} clear, {int(truth.Clouds.isna().sum())} unknown (NaN); "
              f"cloud base height for {int(truth.CBH.notna().sum())} (median {truth.CBH.median():.0f} m); "
              f"mean cloud fraction {truth.CloudFraction.mean():.2f}")
        if WRITE_CSV:
            truth.assign(Clouds=truth["Clouds"].astype("Int64")).to_csv(
                out_dir / f"Ceilometer Truth {site} (with times).csv", na_rep="NaN")
        results[site] = {"features": feats, "truth": truth, "source": sites[site].get("source", site),
                         "feature_paths": [p for _, p in files[site]]}

    ds = build_dataset(results)
    ds.to_netcdf(out_dir / OUT_NC)
    print(f"Wrote {out_dir / OUT_NC}: {dict(ds.sizes)}")
    return ds


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("features_dir", nargs="?", default=FEATURES_DIR,
                    help="folder of Features_<site>_<year>.nc files")
    ap.add_argument("--out-dir", default=".", help="where to write the outputs")
    ap.add_argument("--min-qc-samples", type=int, default=MIN_QC_SAMPLES)
    args = ap.parse_args()
    main(args.features_dir, out_dir=args.out_dir, min_qc_samples=args.min_qc_samples)
