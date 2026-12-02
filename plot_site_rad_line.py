import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


def unc_variance(path):
    """noise^2 + systematic^2 for one file (lazy)."""
    ds = xr.open_dataset(path, chunks={"time": 2000})
    return ds["noise_uncertainty"] ** 2 #+ ds["systematic_uncertainty"] ** 2

def plot_site_rad(files, qc=False, ncols=1):
    
    QC_NUM = 1000
    CLS = ["Clear", "Cloudy"]
    files = sorted(files)  # assumes sorting by filename gives chronological order

    # First pass: collect all cloud classes (cheap, cloud_class is a small coordinate)
    all_classes = set()
    for f in files:
        with xr.open_dataset(f) as ds:
            all_classes |= set(np.unique(ds.cloud_class.dropna("time").values))
    all_classes = sorted(all_classes)
    colors = {c: plt.cm.tab10(i % 10) for i, c in enumerate(all_classes)}

    print(all_classes)

    nrows = int(np.ceil(len(files) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11 * ncols / ncols + 2, 2.8 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    axes = axes.ravel()

    for ax, f in zip(axes, files):
        with xr.open_dataset(f) as ds:
            if qc:
                ds = ds.where(ds.n_spectra_qc < QC_NUM, drop=True)

            rad = ds.radiance.load()
            year = str(ds.time.dt.year.values[0])

            # Set up the mean 
            var = unc_variance(f)
            w = (1.0 / var).sel(time=rad["time"])

            #for cls, sub, weights in zip(rad.groupby("cloud_class"), w.groupby('cloud_class')):
            for cls in all_classes:
                sub = rad.where(rad.cloud_class == cls, drop=True)
                weights = w.sel(time=sub.time)
                
                cls1 = CLS[int(cls)]
        
                num = (sub * weights).sum("time")                 # sum of w * x per bin
                den = weights.where(sub.notnull()).sum("time")    # sum of w, only where x is valid

                mean = num/den
                p10, p90 = sub.quantile([0.10, 0.90], dim="time")
                ax.plot(sub.wavenumber, mean, lw=0.8, color=colors[cls],
                        label=f"class {cls1} (n={sub.sizes['time']})")
                ax.fill_between(sub.wavenumber, p10, p90, color=colors[cls], alpha=0.2)

            num = (rad * w).sum("time")                 # sum of w * x per bin
            den = w.where(rad.notnull()).sum("time")    # sum of w, only where x is valid
            mean = num/den
            # p10, p90 = rad.quantile([0.10, 0.90], dim="time")
            ax.plot(rad.wavenumber, mean, lw=0.8, color='purple',
                    label=f"class all (n={rad.sizes['time']})")
            # ax.fill_between(rad.wavenumber, p10, p90, color='purple', alpha=0.2)

        ax.set_title(year, loc="left", fontsize=10)
        ax.legend(fontsize=7, loc="upper right", ncol=2)

    # Hide any unused panels
    for ax in axes[len(files):]:
        ax.set_visible(False)

    for ax in axes[-ncols:]:
        ax.set_xlabel("Wavenumber (cm$^{-1}$)")
    for ax in axes[::ncols]:
        ax.set_ylabel("Radiance (RU)")

    # fig.suptitle(f"{site_name}: AERI mean radiance by cloud class", y=1.0)
    plt.tight_layout()
    return fig
