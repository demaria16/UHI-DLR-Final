#!/usr/bin/env python3
"""Stacked bar plot of the AERI quality flags: one bar per month, one panel per year.

The 8-minute output keeps, for each file, how many spectra raised each quality flag (`flag_totals`) and how many
spectra there were (`n_spectra`). With the default monthly files that gives one stacked bar per month.
(Flags are not stored per 8-minute bin, so a finer time axis would need the flag counts added to the AERI step.)

    from plot_flags import load_flag_totals, plot_flag_proportions
    df = load_flag_totals("/path/to/Gault")            # folder, file list or glob of 8-minute AERI files
    plot_flag_proportions(df, normalize="flags")       # share of the raised flags that each flag accounts for
    plot_flag_proportions(df, normalize="spectra")     # fraction of all spectra carrying each flag

Requires: numpy, pandas, xarray, matplotlib (plus aeri_utils.py alongside).
"""
from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from aeri_utils import aeri_output_files

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
QC_COLORS = list(plt.get_cmap("tab20").colors)          # one colour per flag; replace with your own list


def load_flag_totals(spec) -> pd.DataFrame:
    """Flag counts per calendar month: index = month (Period), one column per flag, plus `n_spectra`."""
    rows = []
    for f in aeri_output_files(spec):
        with xr.open_dataset(f) as ds:
            if "flag_totals" not in ds:
                warnings.warn(f"{f.name} has no flag_totals (made by an older version of the AERI step); skipped")
                continue
            # ds = standardize_time(ds, f.name)
            t = pd.DatetimeIndex(ds["time"].values)
            if (t[-1] - t[0]).days > 40:
                warnings.warn(f"{f.name} covers {(t[-1] - t[0]).days} days; its flags are counted in a single month. "
                              "Use one file per month (CHUNK = 'month') for a month-by-month plot.")
            n_flags = ds.sizes["flag"]
            names = [str(x) for x in ds["flag"].values] if "flag" in ds.coords else [f"Flag {i + 1}" for i in range(n_flags)]
            row = dict(zip(names, ds["flag_totals"].values.astype(float)))
            row.update(period=t[0].to_period("M"), n_spectra=float(ds["n_spectra"].sum()))
            rows.append(row)
    if not rows:
        raise ValueError("No files with flag_totals found")
    df = pd.DataFrame(rows).groupby("period").sum()          # weekly files, say, add up into their month
    return df


def plot_flag_proportions(df: pd.DataFrame, normalize="total", colors=None, savepath=None, title=None):
    """One panel per year, one stacked bar per month.

    normalize="flags":   each bar is split by the share of the raised flags that each flag accounts for (sums to 1).
    normalize="spectra": each flag's height is the fraction of ALL spectra that raised it. A spectrum can raise
                         several flags, so the stack can be taller than the fraction of spectra flagged.
    normalize="xxx":     each bar will give the total number of flags in each bin 
    """
    colors = QC_COLORS if colors is None else colors
    counts = df.drop(columns="n_spectra")
    counts = counts.loc[:, counts.sum() > 0]                 # leave out flags that never fired
    if normalize == "flags":
        frac = counts.div(counts.sum(axis=1), axis=0)
        ylabel = "Share of raised flags"
    elif normalize == "spectra":
        frac = counts.div(df["n_spectra"], axis=0)
        ylabel = "Fraction of spectra"
    else:
        frac = counts
        ylabel = "Total number of raised flags"

    years = sorted({p.year for p in frac.index})
    fig, axes = plt.subplots(1, len(years), figsize=(5.5 * len(years), 5), sharey=True, squeeze=False)
    ax_list = axes.flatten()

    for i, ax in enumerate(ax_list):
        year = years[i]
        data = frac[[p.year == year for p in frac.index]]
        x = np.array([p.month for p in data.index])
        bottom = np.zeros(len(data))
        for j, flag in enumerate(frac.columns):
            ax.bar(x, data[flag].values, bottom=bottom, width=0.8, color=colors[j % len(colors)],
                   label=flag if i == 0 else None)
            bottom += np.nan_to_num(data[flag].values)
        ax.set_title(str(year))
        #ax.set_xticks(0)
        #ax.set_xticklabels(1, rotation=45)
        ax.set_xlim(0.4, 12.6)
        ax.set_xlabel("Month")
        if i == 0:
            ax.set_ylabel(ylabel)

    if title:
        fig.suptitle(title)
    ax_list[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.18), ncol=2)
    plt.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=200, bbox_inches="tight")
    return fig, axes


if __name__ == "__main__":
    import sys
    plot_flag_proportions(load_flag_totals(sys.argv[1]), title=sys.argv[1])
    plt.show()
