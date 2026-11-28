"""Cloud QC figure: AERI brightness temperature vs. ceilometer cloud-base height,
split into confusion-matrix outcomes (TP / TN / FP / FN).

Usage:
    from cloud_qc_plot import plot_cloud_qc
    fig, counts = plot_cloud_qc(aeri_ds, feature_ds, save_path="Clouds vs. Height B.jpeg")
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from aeri_utils import inverse_planck  # brightness temperature from radiance


# Style for each confusion-matrix outcome: (label, colour, marker)
# Prediction = AERI KNN cloud_class, reference = ceilometer truth; cloudy = positive.
OUTCOMES = {
    "TP": ("True positive (both cloudy)", "tab:blue", "s"),
    "TN": ("True negative (both clear)", "tab:green", "o"),
    "FP": ("False positive (AERI cloudy, ceilometer clear)", "tab:red", "^"),
    "FN": ("False negative (AERI clear, ceilometer cloudy)", "tab:orange", "v"),
}


def _match_times(aeri_time, feat_time, tol_min):
    """For each feature time, find the index of the nearest AERI time within
    tol_min minutes (-1 where there is none). Prints a note about any
    timestamps that don't match exactly, since that shouldn't happen."""
    tol = pd.Timedelta(minutes=tol_min)
    idx = pd.Index(aeri_time).get_indexer(feat_time, method="nearest", tolerance=tol)

    found = idx >= 0
    offsets = np.full(len(feat_time), np.timedelta64(0, "s"))
    offsets[found] = aeri_time[idx[found]] - feat_time[found]
    n_inexact = int(np.sum(found & (offsets != np.timedelta64(0, "s"))))
    n_missing = int(np.sum(~found))

    print(f"Feature times: {len(feat_time)} | matched: {int(found.sum())} "
          f"({int(found.sum()) - n_inexact} exact, {n_inexact} within {tol_min} min)")
    if n_inexact:
        print(f"NOTE: {n_inexact} timestamps did not match exactly (this shouldn't happen).")
    if n_missing:
        print(f"NOTE: {n_missing} feature timestamps have no AERI time within "
              f"{tol_min} min (dropped). First few: "
              f"{[str(t) for t in feat_time[~found][:5]]}")
    return idx


def plot_cloud_qc(aeri_ds, feature_ds, wavenumber=985.0, tolerance_min=3.0,
                  nan_cbh_level=-500.0, fig=None, save_path=None, dpi=200):
    """Make the faceted cloud QC figure for ONE site.

    Parameters
    ----------
    aeri_ds : xarray.Dataset with `radiance` (time, wavenumber) and the
        `cloud_class` coordinate/variable (0 = clear, 1 = cloudy, NaN = unclassified).
    feature_ds : xarray.Dataset with `cbh` (cloud-base height, m) and `truth`
        (ceilometer label, assumed 1 = cloudy, 0 = clear, NaN = unknown).
    wavenumber : target wavenumber (cm^-1); the nearest grid point is used.
    tolerance_min : max gap (minutes) when matching feature times to AERI times.
    nan_cbh_level : y value (m) where points with NaN cloud-base height are drawn
        (e.g. clear sky). Keep it below zero so they sit under the real data.
    fig : optional existing matplotlib Figure to draw into (default: new figure).
    save_path : optional path to save the figure (e.g. "Clouds vs. Height.jpeg").

    Returns
    -------
    fig, counts : the Figure and a dict of TP/TN/FP/FN counts.
    """
    # ---- 1. nearest wavenumber -------------------------------------------
    wn = aeri_ds["wavenumber"].values
    iw = int(np.argmin(np.abs(wn - wavenumber)))
    wn_used = float(wn[iw])
    print(f"Using wavenumber {wn_used:.2f} cm^-1 (requested {wavenumber})")

    # ---- 2. sort AERI by time, drop duplicate timestamps ------------------
    aeri_ds = aeri_ds.sortby("time")
    aeri_time = aeri_ds["time"].values
    _, keep = np.unique(aeri_time, return_index=True)
    aeri_time = aeri_time[keep]
    # Only this one wavenumber column is read from disk (the file is ~2 GB)
    rad = aeri_ds["radiance"].isel(wavenumber=iw).values[keep]
    pred = aeri_ds["cloud_class"].values[keep]

    # ---- 3. match feature times to AERI times (3 min grace period) --------
    feat_time = feature_ds["time"].values
    idx = _match_times(aeri_time, feat_time, tolerance_min)
    ok = idx >= 0

    cbh = feature_ds["cbh"].values[ok]
    truth = feature_ds["truth"].values[ok]
    rad, pred = rad[idx[ok]], pred[idx[ok]]

    # ---- 4. brightness temperature ----------------------------------------
    bt = inverse_planck(wn_used, rad)  # NaN where radiance <= 0

    # ---- 5. confusion-matrix outcomes -------------------------------------
    # Need both labels and a valid brightness temperature to plot a point
    valid = ~np.isnan(pred) & ~np.isnan(truth) & ~np.isnan(bt)
    print(f"Plotted: {int(valid.sum())} | dropped (NaN class/truth/BT): "
          f"{int((~valid).sum())}")
    p, t = pred == 1, truth == 1
    masks = {
        "TP": valid & p & t,
        "TN": valid & ~p & ~t,
        "FP": valid & p & ~t,
        "FN": valid & ~p & t,
    }
    counts = {k: int(m.sum()) for k, m in masks.items()}
    print("Confusion matrix counts:", counts)

    # NaN cloud-base heights go to a fixed level below zero so they stay visible
    nan_cbh = np.isnan(cbh)
    y = np.where(nan_cbh, nan_cbh_level, cbh)
    n_nan_plotted = int((nan_cbh & valid).sum())
    print(f"{n_nan_plotted} plotted points have no cloud base (drawn at {nan_cbh_level:g} m)")

    # ---- 6. figure layout: big panel left, 2x2 small panels right ---------
    if fig is None:
        fig = plt.figure(figsize=(15, 7), constrained_layout=True)
    gs = GridSpec(2, 4, figure=fig)
    ax_main = fig.add_subplot(gs[:, :2])
    small_axes = {
        "TP": fig.add_subplot(gs[0, 2], sharex=ax_main, sharey=ax_main),
        "TN": fig.add_subplot(gs[0, 3], sharex=ax_main, sharey=ax_main),
        "FP": fig.add_subplot(gs[1, 2], sharex=ax_main, sharey=ax_main),
        "FN": fig.add_subplot(gs[1, 3], sharex=ax_main, sharey=ax_main),
    }

    # y-limits: room below the NaN level, headroom above the tallest cloud base
    top = np.nanmax(y[valid]) if valid.any() else 1000.0
    pad = 0.05 * (top - nan_cbh_level)
    ylim = (nan_cbh_level - pad, top + pad)

    # Main panel: all four outcomes together
    for k, (label, colour, marker) in OUTCOMES.items():
        m = masks[k]
        ax_main.scatter(bt[m], y[m], s=10, c=colour, marker=marker, alpha=0.7,
                        linewidths=0, label=f"{k}: {label} (n={counts[k]})",
                        rasterized=True)

    # Small panels: everything in muted grey, one outcome highlighted
    for k, ax in small_axes.items():
        _, colour, marker = OUTCOMES[k]
        ax.scatter(bt[valid], y[valid], s=4, c="lightgrey", alpha=0.3,
                   linewidths=0, rasterized=True)
        m = masks[k]
        ax.scatter(bt[m], y[m], s=10, c=colour, marker=marker, alpha=0.7,
                   linewidths=0, rasterized=True)
        ax.set_title(f"{k} (n={counts[k]})", fontsize=10, color=colour)

    # Reference lines and a labelled tick for the "no cloud base" level
    for ax in [ax_main, *small_axes.values()]:
        ax.axhline(0, color="k", lw=0.6, ls="--")
        ax.axhline(nan_cbh_level, color="grey", lw=0.6, ls=":")
        ax.set_ylim(*ylim)
    ticks = [nan_cbh_level] + [v for v in ax_main.get_yticks() if v >= 0 and v <= ylim[1]]
    ax_main.set_yticks(ticks)
    ax_main.set_yticklabels(["No CBH"] + [f"{v:g}" for v in ticks[1:]])

    # Labels and title
    ax_main.set_xlabel(f"{wn_used:.0f} cm$^{{-1}}$ Brightness Temperature (K)")
    ax_main.set_ylabel("Cloud-Base Height (m)")
    ax_main.legend(loc="upper left", fontsize=8, markerscale=2)
    for ax in small_axes.values():
        ax.tick_params(labelsize=8)
    try:
        site = str(feature_ds["site"].values)
        fig.suptitle(f"Cloud QC: AERI classification vs. ceilometer (site {site})")
    except (KeyError, ValueError):
        fig.suptitle("Cloud QC: AERI classification vs. ceilometer")

    if save_path:
        fig.savefig(save_path, dpi=dpi)
        print(f"Saved {save_path}")
    return fig, counts
