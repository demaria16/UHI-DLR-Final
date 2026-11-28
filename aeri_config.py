"""Shared configuration and plot defaults (Python port of names_and_aesthetics.m).

Usage:
    from aeri_config import names_and_aesthetics
    cfg = names_and_aesthetics()
    ax.plot(x, y, color=cfg.met_colours[0])
    ax.set_title(cfg.band_titles[0])

Lists are zero-indexed here (MATLAB's cfg.bandTitles{1} is cfg.band_titles[0]).
Requires: numpy, matplotlib.
"""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class Config:
    # Sites and dates
    site: tuple
    month: tuple
    # Bands (parallel sequences: same length, same order)
    band_titles: tuple
    band_limits: tuple          # (lo, hi) in cm^-1
    band_colours: tuple         # RGB tuples
    # Meteorological plotting (parallel sequences)
    met_titles: tuple
    met_units: tuple
    met_colours: tuple
    # Kernels, met columns, classifier features
    kernel_limits: np.ndarray   # (n_kernels, 2) in cm^-1
    met_var_titles: tuple       # column names in the met tables
    feature_titles: tuple

    def __post_init__(self):
        # The MATLAB cfg had 6 band titles/colours but only 5 limits, so band_mean failed at
        # bandLimits{6}. Parallel sequences are now checked as soon as the config is built.
        for names in [("band_titles", "band_limits", "band_colours"),
                      ("met_titles", "met_units", "met_colours")]:
            lengths = {n: len(getattr(self, n)) for n in names}
            if len(set(lengths.values())) != 1:
                raise ValueError(f"Config sequences must have equal length: {lengths}")

    @property
    def bands(self) -> dict:
        """band title -> (lo, hi), so code can ask for 'Window' instead of index 3."""
        return dict(zip(self.band_titles, self.band_limits))

    @property
    def met(self) -> dict:
        """met title -> (unit, colour)."""
        return {t: (u, c) for t, u, c in zip(self.met_titles, self.met_units, self.met_colours)}


def set_plot_defaults():
    """Apply the plot aesthetics: default style, Times New Roman, inward ticks on all four sides, light grid."""
    plt.style.use("default")            # resets rcParams, so it must come before the overrides
    mpl.rcParams.update({
        "font.family": "Times New Roman",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": True,
        "grid.alpha": 0.7,
        "grid.major.linewidth": 0.3,
        "grid.minor.linewidth": 0.3,
    })


def names_and_aesthetics(apply_plot_defaults: bool = True) -> Config:
    """Return the shared config; also apply set_plot_defaults() unless apply_plot_defaults=False."""
    if apply_plot_defaults:
        set_plot_defaults()

    band_titles = ("Carbon", "Ozone", "Methane", "Window", "Water", "Total")
    band_limits = [(500, 800), (990, 1080), (1250, 1350), (800, 1200), (1200, 2000)]
    # ASSUMPTION: "Total" had no limits in the MATLAB cfg. Taken here as the full span of the
    # other bands. Replace with your intended range if different.
    band_limits.append((min(lo for lo, _ in band_limits), max(hi for _, hi in band_limits)))

    # MATLAB's parula is proprietary; viridis is used as a stand-in.
    band_colours = tuple(tuple(c[:3]) for c in plt.get_cmap("viridis")(np.linspace(0, 1, len(band_titles))))

    return Config(
        site=("Burnside", "Gault", "Difference"),
        month=("June", "July", "August", "Summer"),
        band_titles=band_titles,
        band_limits=tuple(band_limits),
        band_colours=band_colours,
        met_titles=("Temperature", "Specific Humidity", "Relative Humidity", "Wind", "dqT", "dqRH"),
        met_units=("K", "g/kg", "%", "m/s", "g/kg", "g/kg"),
        met_colours=("#007B6B", "#B40007", "#DA5D00", "#95390F", "#3F30B9", "#580480"),
        kernel_limits=np.array([[500, 630], [630, 700], [700, 820], [820, 980], [980, 1080],
                                [1080, 1180], [1180, 1390], [1390, 1480], [1480, 1800]]),
        met_var_titles=("Wind", "WindMax", "WindDir", "WindDirSD", "MeanTemp", "MeanRH"),
        feature_titles=tuple([f"F{i}" for i in range(1, 13)] + [f"B{i}" for i in range(1, 16)]),
    )


if __name__ == "__main__":
    cfg = names_and_aesthetics()
    print(cfg.bands)
    print(len(cfg.feature_titles), "features")
