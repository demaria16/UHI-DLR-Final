#!/usr/bin/env python
"""Difference two AERI 8-minute files (file1 - file2) by cloud type.

Usage (command line):
    python aeri_difference.py file1.nc file2.nc --year 2022 [--outdir .]
        [--tolerance-min 3] [--rho 0 0.5 1] [--budget budget.nc] [--float32]
        [--site1 b] [--site2 g]

Usage (from Python):
    import aeri_difference as aeri
    ds = aeri.main(file1, file2, 2022, outdir="out")   # writes out/difference_2022.nc
    ds = aeri.main(file1, file2, 2022, outdir=None)    # no file written, just returns the Dataset

Output: difference_{year}.nc with a `cloud_type` dimension (all, clear, cloudy):
    all    -> every time step, including sky mismatches
    clear  -> NaN unless BOTH files have cloud_class == 0
    cloudy -> NaN unless BOTH files have cloud_class == 1

Spectra counts from each site (dims: time; NaN where that site has no matching time step):
    count_{site}  <- n_spectra of that site's file
    qc_{site}     <- n_spectra_qc of that site's file
    Site labels come from the `source_aeri_file` attribute (e.g. 8_minute_B_2022.nc -> "b"),
    falling back to the site1 / site2 arguments (default "b" for file1, "g" for file2).

Uncertainties (kept separate, nothing combined or averaged):
    noise_uncertainty      = sqrt(n1^2 + n2^2)
    systematic_uncertainty = sqrt(s1^2 + s2^2 - 2*rho*s1*s2), for each rho
    systematic_uncertainty_budget (optional, --budget):
        sqrt(s1^2 + s2^2 - 2*sc1*sc2), where sc1/sc2 are the shared parts of
        each instrument's systematic uncertainty (variables `sigma_common_1`
        and `sigma_common_2` in the budget file; scalar or function of wavenumber).
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
import xarray as xr

# Labels for the new `cloud_type` dimension in the output file
CLOUD_TYPES = ["all", "clear", "cloudy"]

# The only variables we need from each input file
VARS = ["radiance", "noise_uncertainty", "systematic_uncertainty", "cloud_class",
        "n_spectra", "n_spectra_qc"]


def load(path):
    """Open one AERI file lazily (dask chunks) and keep only the variables we need."""
    # chunks=... makes xarray load data lazily in blocks of 2000 time steps,
    # so the full ~2 GB is never held in memory at once
    ds = xr.open_dataset(path, chunks={"time": 2000})

    # In your files `cloud_class` is a non-index coordinate on `time`.
    # Turning it into a regular data variable lets us subset/reindex it
    # together with the radiance variables later on.
    if "cloud_class" in ds.coords:
        ds = ds.reset_coords("cloud_class")

    # Sort by time (the matching function below needs sorted times),
    # then drop everything we don't use (flag_totals, etc.)
    return ds.sortby("time")[VARS]


def match_times(t1, t2, tol_min):
    """One-to-one nearest-neighbour matching of two time axes within a tolerance.

    Parameters
    ----------
    t1, t2 : sorted numpy datetime64 arrays (file1 and file2 times)
    tol_min : maximum allowed gap (minutes) for two times to count as a pair

    Returns
    -------
    i1, i2   : integer index arrays into file1 / file2 for each output row.
               -1 means "this file has no partner for this row" (-> NaN later).
    time_out : the output time axis (file1's time for pairs, otherwise
               whichever file the lone timestamp came from), sorted
    offset_s : file2 time - file1 time in seconds (NaN where unpaired)
    """
    tol = np.timedelta64(int(round(tol_min * 60)), "s")

    # --- Step 1: for every file1 time, find the nearest file2 time ---
    # searchsorted gives the insertion position of each t1 in t2, so the
    # nearest neighbour is either the element just before ("left") or at
    # ("right") that position. np.clip keeps the indices inside the array.
    pos = np.searchsorted(t2, t1)
    left = np.clip(pos - 1, 0, len(t2) - 1)
    right = np.clip(pos, 0, len(t2) - 1)

    # Absolute time gap to each of the two candidates; keep the smaller one
    dl, dr = np.abs(t1 - t2[left]), np.abs(t1 - t2[right])
    nearest = np.where(dl <= dr, left, right)   # index into t2 of the closest time
    dt = np.minimum(dl, dr)                      # the gap to that closest time

    # Only accept pairs that are within the tolerance
    ok = dt <= tol

    # --- Step 2: enforce one-to-one pairing ---
    # Two file1 times could both pick the same file2 time. Sorting by gap and
    # dropping duplicate i2 values means the closest file1 time wins it.
    cand = pd.DataFrame({"i1": np.arange(len(t1))[ok], "i2": nearest[ok], "dt": dt[ok]})
    cand = cand.sort_values("dt").drop_duplicates("i2", keep="first").sort_values("i1")
    i1m, i2m = cand["i1"].to_numpy(), cand["i2"].to_numpy()  # matched pairs

    # Times left over with no partner in the other file
    only1 = np.setdiff1d(np.arange(len(t1)), i1m)
    only2 = np.setdiff1d(np.arange(len(t2)), i2m)

    # --- Step 3: report anything unexpected (timestamps should match exactly) ---
    offsets = (t2[i2m] - t1[i1m]) / np.timedelta64(1, "s")
    n_off = int(np.sum(offsets != 0))
    print(f"File 1: {len(t1)} time steps | File 2: {len(t2)} time steps")
    print(f"Paired: {len(i1m)} ({len(i1m) - n_off} exact, {n_off} within {tol_min} min)")
    if n_off:
        print(f"NOTE: {n_off} timestamps did not match exactly (this shouldn't happen). First few:")
        shown = 0
        for a, b, o in zip(i1m, i2m, offsets):
            if o != 0:
                print(f"   file1 {t1[a]}  file2 {t2[b]}  (offset {o:+.0f} s)")
                shown += 1
                if shown == 10:
                    break
    if len(only1):
        print(f"NOTE: {len(only1)} file1 timestamps have no partner in file2 (NaN). First few: "
              f"{[str(x) for x in t1[only1][:5]]}")
    if len(only2):
        print(f"NOTE: {len(only2)} file2 timestamps have no partner in file1 (NaN). First few: "
              f"{[str(x) for x in t2[only2][:5]]}")

    # --- Step 4: build the combined (outer-join style) index lists ---
    # Rows = matched pairs, then file1-only times (i2 = -1), then file2-only times (i1 = -1)
    i1 = np.concatenate([i1m, only1, -np.ones(len(only2), dtype=int)])
    i2 = np.concatenate([i2m, -np.ones(len(only1), dtype=int), only2])

    # Output time: use file1's time when file1 has the row, otherwise file2's
    time_out = np.where(i1 >= 0, t1[np.clip(i1, 0, None)], t2[np.clip(i2, 0, None)])

    # Sort everything chronologically (stable sort keeps ties in a fixed order)
    order = np.argsort(time_out, kind="stable")
    i1, i2, time_out = i1[order], i2[order], time_out[order]

    # Record the file2 - file1 time offset (in seconds) for the paired rows
    both = (i1 >= 0) & (i2 >= 0)
    offset_s = np.full(len(time_out), np.nan)
    offset_s[both] = (t2[i2[both]] - t1[i1[both]]) / np.timedelta64(1, "s")
    return i1, i2, time_out, offset_s


def gather(ds, idx, time_out):
    """Reindex `ds` onto the shared output time axis.

    idx[k] is the position in ds's own time axis that belongs in output row k.
    Where idx == -1 this file has no data for that row, so it becomes NaN.
    """
    valid = idx >= 0
    # Pull out the requested rows. Invalid (-1) entries temporarily use row 0
    # as a placeholder (we overwrite them with NaN on the next line).
    out = ds.isel(time=np.where(valid, idx, 0))
    out = out.where(xr.DataArray(valid, dims="time"))
    # Give both files the same time coordinate so they can be combined directly
    return out.assign_coords(time=time_out)


def load_budget(path, wavenumber):
    """Read the Option A calibration budget (shared systematic components).

    Expects variables `sigma_common_1` and `sigma_common_2`: the part of each
    instrument's systematic uncertainty that is shared between the two
    instruments. Each can be a scalar or a function of wavenumber.
    """
    b = xr.open_dataset(path)
    comps = []
    for name in ("sigma_common_1", "sigma_common_2"):
        da = b[name]
        # If the budget has its own wavenumber grid, interpolate to ours
        if "wavenumber" in da.dims:
            da = da.interp(wavenumber=wavenumber)
        comps.append(da)
    return comps


def site_label(ds, fallback):
    """Lower-case site letter for a file.

    Taken from the `source_aeri_file` attribute (e.g. "8_minute_B_2022.nc" -> "b");
    if that can't be parsed, the fallback is used.
    """
    m = re.search(r"_([A-Za-z])_\d{4}", str(ds.attrs.get("source_aeri_file", "")))
    return m.group(1).lower() if m else fallback


def main(file1, file2, year, outdir=".", tolerance_min=3.0, rho=(0.0, 0.5, 1.0),
         budget=None, float32=False, site1=None, site2=None):
    """Difference two AERI files (file1 - file2) by cloud type.

    Parameters (same options as the command line)
    ----------
    file1, file2 : paths to the two 8-minute AERI NetCDF files
    year : used for the output file name difference_{year}.nc
    outdir : folder to write into (created if needed). None = write nothing and
        just return the Dataset.
    tolerance_min : grace period (minutes) when matching timestamps
    rho : correlation values for the systematic-uncertainty bracketing (Option C)
    budget : optional NetCDF with sigma_common_1 / sigma_common_2 (Option A)
    float32 : store floating-point output as float32 to save space
    site1, site2 : labels for the count_{site} / qc_{site} variables. Default:
        parsed from each file's `source_aeri_file` attribute, else "b" / "g".

    Returns
    -------
    xarray.Dataset (the same contents as the file that was written)
    """
    # ------------------------------------------------------------------
    # 1. Basic argument handling
    # ------------------------------------------------------------------
    file1, file2, year = str(file1), str(file2), str(year)

    # ------------------------------------------------------------------
    # 2. Load both files and sanity-check the spectral grid
    # ------------------------------------------------------------------
    ds1, ds2 = load(file1), load(file2)
    if not np.allclose(ds1["wavenumber"].values, ds2["wavenumber"].values, rtol=0, atol=1e-6):
        raise ValueError("Wavenumber grids differ between the two files.")
    # Make the coordinates identical (removes tiny floating-point differences)
    ds2 = ds2.assign_coords(wavenumber=ds1["wavenumber"])

    # Site labels used in the count_/qc_ variable names (file1 -> site1, file2 -> site2)
    site1 = (site1 or site_label(ds1, "b")).lower()
    site2 = (site2 or site_label(ds2, "g")).lower()
    if site1 == site2:
        raise ValueError(f"Both files resolve to site '{site1}'; pass site1= and site2= explicitly.")
    print(f"Sites: file1 = {site1}, file2 = {site2}")

    # ------------------------------------------------------------------
    # 3. Match timestamps and put both files on one shared time axis
    # ------------------------------------------------------------------
    i1, i2, time_out, offset_s = match_times(ds1["time"].values, ds2["time"].values, tolerance_min)
    a, b = gather(ds1, i1, time_out), gather(ds2, i2, time_out)   # a = file1, b = file2

    # ------------------------------------------------------------------
    # 4. Work out where the two skies agree
    #    cloud_class: 0 = clear, 1 = cloudy, NaN = not classified
    # ------------------------------------------------------------------
    c1, c2 = a["cloud_class"], b["cloud_class"]

    # Mismatch if the classes differ OR either one is NaN (NaN counts as a
    # mismatch). Rows missing from one file are NaN there, so they also count.
    mismatch = ~(c1 == c2) | c1.isnull() | c2.isnull()

    # Boolean masks used to blank out values for each cloud type
    masks = {
        "all": xr.ones_like(c1, dtype=bool),   # keep everything, even mismatches
        "clear": (c1 == 0) & (c2 == 0),        # both sites clear
        "cloudy": (c1 == 1) & (c2 == 1),       # both sites cloudy
    }

    def by_class(da):
        """Stack three copies of `da` along a new `cloud_type` dimension,
        each with NaN wherever that cloud type's mask is False."""
        return xr.concat([da.where(masks[k]) for k in CLOUD_TYPES],
                         dim=pd.Index(CLOUD_TYPES, name="cloud_type"))

    # ------------------------------------------------------------------
    # 5. Differences and uncertainty propagation
    # ------------------------------------------------------------------
    # Sign convention: file1 - file2
    diff = a["radiance"] - b["radiance"]

    # Random (noise) term: independent between instruments -> add in quadrature
    noise = np.sqrt(a["noise_uncertainty"] ** 2 + b["noise_uncertainty"] ** 2)

    # Systematic term, Option C: partially correlated errors.
    #   sigma = sqrt(s1^2 + s2^2 - 2*rho*s1*s2)
    # Computed for each rho (bracketing: 0 = independent, 1 = fully correlated).
    # rho becomes a new dimension, so the result has one slice per rho value.
    s1, s2 = a["systematic_uncertainty"], b["systematic_uncertainty"]
    rho_list = [float(r) for r in rho]
    rho = xr.DataArray(rho_list, dims="rho", coords={"rho": rho_list})
    # .clip(min=0) guards against tiny negative values from rounding before sqrt
    sys_rho = np.sqrt((s1 ** 2 + s2 ** 2 - 2 * rho * s1 * s2).clip(min=0))

    # ------------------------------------------------------------------
    # 6. Assemble the output Dataset (uncertainties stay separate, no averaging)
    # ------------------------------------------------------------------
    out = xr.Dataset({
        "radiance_difference": by_class(diff),
        "noise_uncertainty": by_class(noise),
        "systematic_uncertainty": by_class(sys_rho),
        "sky_mismatch": mismatch.astype("int8"),    # 1 = skies differ/unclassified/missing
        "cloud_class_file1": c1,
        "cloud_class_file2": c2,
        "time_offset_s": xr.DataArray(offset_s, dims="time", coords={"time": time_out}),
        # Spectra counts per site (time only; NaN where that site has no matching time step)
        f"count_{site1}": a["n_spectra"],
        f"qc_{site1}": a["n_spectra_qc"],
        f"count_{site2}": b["n_spectra"],
        f"qc_{site2}": b["n_spectra_qc"],
    })

    # Option A (optional): correlation built from the shared part of each
    # instrument's systematic uncertainty. Equivalent to rho = sc1*sc2/(s1*s2).
    # Stored as a separate variable so it doesn't mix with the Option C slices.
    if budget:
        sc1, sc2 = load_budget(budget, ds1["wavenumber"])
        sys_b = np.sqrt((s1 ** 2 + s2 ** 2 - 2 * sc1 * sc2).clip(min=0))
        out["systematic_uncertainty_budget"] = by_class(sys_b)
        out["systematic_uncertainty_budget"].attrs["description"] = (
            "Option A: correlation from shared systematic components in budget file")

    # ------------------------------------------------------------------
    # 7. Metadata so the file documents itself
    # ------------------------------------------------------------------
    out["radiance_difference"].attrs["description"] = "file1 - file2"
    out["noise_uncertainty"].attrs["description"] = "sqrt(noise1^2 + noise2^2)"
    out["systematic_uncertainty"].attrs["description"] = (
        "sqrt(s1^2 + s2^2 - 2*rho*s1*s2); one slice per rho (bracketing, Option C)")
    out["sky_mismatch"].attrs.update(
        flag_values=[0, 1],
        flag_meanings="skies_agree skies_differ_or_unclassified_or_missing")
    for site, src in ((site1, "file1"), (site2, "file2")):
        out[f"count_{site}"].attrs["description"] = f"n_spectra from {src} (site {site})"
        out[f"qc_{site}"].attrs["description"] = f"n_spectra_qc from {src} (site {site})"
    out["time_offset_s"].attrs["description"] = "file2 time - file1 time (s); NaN if unpaired"
    out.attrs.update(
        description="AERI radiance difference (file1 - file2) by cloud type. "
                    "cloud_type 'all' keeps every time step; 'clear'/'cloudy' require both files to agree. "
                    "cloud_class: 0 = clear, 1 = cloudy, NaN = not classified.",
        source_file1=str(ds1.attrs.get("source_aeri_file", file1)),
        source_file2=str(ds2.attrs.get("source_aeri_file", file2)),
        time_tolerance_minutes=tolerance_min,
    )

    # ------------------------------------------------------------------
    # 8. Optional size reduction, then write to disk
    # ------------------------------------------------------------------
    if float32:
        for v in out.data_vars:
            if out[v].dtype == "float64":
                out[v] = out[v].astype("float32")

    print(f"Sky mismatches (incl. unclassified / missing): {int(mismatch.sum())} of {mismatch.size} time steps")
    if outdir is None:
        print("outdir=None: not writing a file, returning the (lazy) Dataset.")
        return out

    # zlib compression helps a lot because most of the array is NaN
    enc = {v: {"zlib": True, "complevel": 4} for v in out.data_vars}
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"difference_{year}.nc")
    print(f"Writing {path} ...")
    out.to_netcdf(path, encoding=enc)   # dask computes the lazy arrays here
    print("Done.")
    return out


def cli():
    """Command-line entry point (parses arguments, then calls main())."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file1")
    p.add_argument("file2")
    p.add_argument("--year", required=True)                 # used only for the output filename
    p.add_argument("--outdir", default=".")
    p.add_argument("--tolerance-min", type=float, default=3.0)       # time-matching grace period
    p.add_argument("--rho", type=float, nargs="+", default=[0.0, 0.5, 1.0])  # Option C values
    p.add_argument("--budget", default=None, help="NetCDF with sigma_common_1 / sigma_common_2 (Option A)")
    p.add_argument("--float32", action="store_true", help="store output as float32 to save space")
    p.add_argument("--site1", default=None, help="label for file1 counts (default: from file, else 'b')")
    p.add_argument("--site2", default=None, help="label for file2 counts (default: from file, else 'g')")
    args = p.parse_args()
    main(args.file1, args.file2, args.year, outdir=args.outdir,
         tolerance_min=args.tolerance_min, rho=args.rho, budget=args.budget,
         float32=args.float32, site1=args.site1, site2=args.site2)


if __name__ == "__main__":
    cli()
