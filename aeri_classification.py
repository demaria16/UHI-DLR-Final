#!/usr/bin/env python3
"""Apply a trained cloud classifier to Features files, copy the AERI files to new cloud_class_<site>_<year>.nc files with the result added, and
label test/train rows as TP / FP / TN / FN so the variance of each group can be taken.

Convention: positive class = 1 = Cloudy, negative class = 0 = Clear (the labels in Truth_and_Features.nc).

Requires: numpy, pandas, xarray, netCDF4, and ceilometer_truth.py in the same folder.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from KNN_full_features import FEATURE_FILE_RE, check_lattice, load_site_features


# ----------------------------------------------------------------------------
# 1. Run the model on Features_<site>_<year>.nc and write new AERI files with the classification added
# ----------------------------------------------------------------------------
def classify_features(model, feats: pd.DataFrame, feature_names) -> pd.Series:
    """1 = cloudy, 0 = clear, NaN = not classified (any feature missing). Indexed by feature time.

    `feature_names` must be the training columns, in training order (list(X_train.columns)).
    """
    missing = [c for c in feature_names if c not in feats.columns]
    if missing:
        raise ValueError(f"Feature files lack training columns: {missing}")
    F = feats[list(feature_names)]
    ok = F.notna().all(axis=1)
    out = pd.Series(np.nan, index=feats.index, name="cloud_class")
    if ok.any():
        out[ok] = model.predict(F[ok])
    print(f"classified {int(ok.sum())} of {len(F)} feature rows "
          f"({int((out == 1).sum())} cloudy, {int((out == 0).sum())} clear, "
          f"{int((~ok).sum())} left NaN because a feature was missing)")
    return out


def find_site_feature_files(features_dir, site) -> list:
    """[(year, path), ...] for Features_<site>_<year>.nc of THIS site only, sorted by year.

    Feature files of other sites and any other .nc file in the folder (ceilometer files etc.) are skipped silently.
    """
    features_dir = Path(features_dir)
    if not features_dir.is_dir():
        raise FileNotFoundError(f"Features folder not found: {features_dir}")
    mine, others = [], set()
    for path in sorted(features_dir.glob("*.nc")):
        m = FEATURE_FILE_RE.match(path.name)
        if m is None:
            continue
        if m["site"].lower() == site.lower():
            mine.append((int(m["year"]), path))
        else:
            others.add(m["site"])
    years = [y for y, _ in mine]
    if len(years) != len(set(years)):
        raise ValueError(f"More than one Features_{site}_<year>.nc file for the same year.")
    if not mine:
        raise FileNotFoundError(f"No Features_{site}_<year>.nc files in {features_dir}"
                                + (f" (other sites found there: {sorted(others)})" if others else ""))
    print(f"{site}: using {len(mine)} feature files ({', '.join(map(str, sorted(years)))}); "
          f"{len(others)} other site(s) ignored")
    return sorted(mine)


def classify_aeri_files(model, feature_names, features_dir, site, aeri_paths, out_dir="cloud_class",
                        var="cloud_class") -> list:
    """Write a NEW file per AERI file, cloud_class_<site>_<year>.nc, with everything in the AERI file
    plus a `cloud_class(time)` coordinate. The original AERI files are only read, never modified.

    cloud_class: 1 cloudy, 0 clear, NaN not classified (AERI time outside the feature summers, or a feature
    missing in that row). Features are matched to AERI times by timestamp. <year> is the 4-digit year at the
    end of the AERI filename (8_minute_B_2022.nc -> 2022); <site> is the `site` argument.
    """
    files = find_site_feature_files(features_dir, site)
    aeri_paths = [Path(aeri_paths)] if isinstance(aeri_paths, (str, Path)) else [Path(p) for p in aeri_paths]
    if not aeri_paths:
        raise FileNotFoundError("aeri_paths is empty: no AERI files were found. Is the drive mounted, and does the "
                                "glob pattern match the filenames? Check with print(aeri_paths).")
    missing = [p for p in aeri_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"AERI files not found: {missing}")
    cls = classify_features(model, load_site_features(site, files), feature_names)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for aeri_path in aeri_paths:
        with xr.open_dataset(aeri_path) as ds:
            t = pd.DatetimeIndex(ds["time"].values.astype("datetime64[ns]"))
            check_lattice(t, aeri_path.name)
            vals = cls.reindex(t).to_numpy(float)
            n_cls = int(np.isfinite(vals).sum())
            if n_cls == 0:
                print(f"  WARNING {aeri_path.name}: none of its {len(t)} times have a classification; skipped.")
                continue
            m = re.search(r"(\d{4})\.nc$", aeri_path.name)
            year = m.group(1) if m else str(t[0].year)
            out = out_dir / f"cloud_class_{site}_{year}.nc"
            if out.resolve() == aeri_path.resolve():
                raise ValueError(f"Output would overwrite the AERI file {aeri_path}")

            new = ds.assign_coords({var: ("time", vals)})
            new[var].attrs.update(long_name="AERI cloud classification (KNN)",
                                  comment="1 = cloudy, 0 = clear, NaN = not classified (no complete feature row)")
            new.attrs.update(source_aeri_file=aeri_path.name)
            tmp = out.with_name(out.name + ".tmp")          # write to a temp name so a failed run leaves no half file
            new.to_netcdf(tmp)
        tmp.replace(out)
        print(f"  {aeri_path.name} -> {out}  ({n_cls} of {len(t)} times classified)")
        written.append(out)
    print(f"Wrote {len(written)} of {len(aeri_paths)} files to {out_dir.resolve()}")
    return written


# ----------------------------------------------------------------------------
# 2. TP / FP / TN / FN labels and their variance
# ----------------------------------------------------------------------------
def confusion_labels(y_true: pd.Series, y_pred) -> pd.Series:
    """'TP'/'FP'/'TN'/'FN' per row, indexed like y_true (positive = cloudy = 1)."""
    t = np.asarray(y_true).astype(int)
    p = np.asarray(y_pred).astype(int)
    lab = np.select([(t == 1) & (p == 1), (t == 0) & (p == 1), (t == 0) & (p == 0), (t == 1) & (p == 0)],
                    ["TP", "FP", "TN", "FN"], default="")
    return pd.Series(lab, index=y_true.index, name="outcome")


def outcome_groups(labels: pd.Series) -> dict:
    """{'TP': DatetimeIndex, 'FP': ..., 'TN': ..., 'FN': ...} - the row indices of each outcome."""
    return {k: pd.DatetimeIndex(v) for k, v in labels.groupby(labels).groups.items()}


def radiance_variance(aeri_paths, groups: dict, var="radiance") -> xr.DataArray:
    """Variance of AERI radiance over the times of each outcome -> DataArray (outcome, wavenumber).

    Reads only the rows needed. Times that are not in a given AERI file are skipped for that file.
    """
    out = {}
    for k, idx in groups.items():
        parts = []
        for p in aeri_paths:
            with xr.open_dataset(p) as ds:
                t = idx.intersection(pd.DatetimeIndex(ds["time"].values.astype("datetime64[ns]")))
                if len(t):
                    parts.append(ds[var].sel(time=t).load())
        if parts:
            out[k] = xr.concat(parts, "time").var("time", ddof=1)
    return xr.concat(list(out.values()), pd.Index(list(out), name="outcome"))
