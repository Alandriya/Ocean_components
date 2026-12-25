"""Plot a completed stationary_maps experiment without PyTorch."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def render(root, split, lead, methods, sample_index=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    root = Path(root)
    out = root/split/"plots"
    out.mkdir(exist_ok=True)
    with (root/"metrics.csv").open(newline="",encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with np.load(root/split/"rmse_maps.npz",allow_pickle=False) as z:
        names = list(z["methods"])
        rmse = z["rmse"]
        mask = z["mask"]
    if not 1 <= lead <= rmse.shape[1]:
        raise ValueError(f"--lead must be in [1,{rmse.shape[1]}]")
    methods = methods or ["seasonal_ar1","ridge_var","fp_relaxation","fp_semigroup",
                         "sp_fp_semigroup","np_fp_semigroup"]
    methods = [m for m in methods if m in names]
    if not methods:
        raise ValueError("No requested methods are available")
    label = ("Явный тепловой поток","Скрытый тепловой поток")
    channel = ("sensible","latent")
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#e0e0e0")
    fig,ax = plt.subplots(1,2,figsize=(11,4.4),constrained_layout=True)
    for c in range(2):
        for method in methods:
            select = sorted((r for r in rows if r["split"]==split and r["method"]==method
                             and r["channel"]==channel[c] and r["horizon"]!="all"),
                            key=lambda r:int(r["horizon"]))
            ax[c].plot([int(r["horizon"]) for r in select],
                       [float(r["rmse"]) for r in select],marker="o",ms=3,label=method)
        ax[c].set(title=label[c],xlabel="Сутки прогноза",ylabel="RMSE, Вт/м²")
        ax[c].grid(alpha=.25)
    ax[1].legend(fontsize=8,loc="best")
    fig.savefig(out/"rmse_by_lead.png",dpi=160)
    plt.close(fig)

    base = rmse[names.index("seasonal_ar1"),lead-1]
    chosen = [m for m in methods if m!="seasonal_ar1"]
    if chosen:
        skill = []
        for method in chosen:
            p = rmse[names.index(method),lead-1]
            skill.append(100*np.divide(base-p,base,out=np.full_like(base,np.nan),where=base>0))
        values = np.asarray(skill)
        good = np.abs(values[np.isfinite(values)])
        vmax = max(5.,float(np.percentile(good,98))) if good.size else 5.
        fig,ax = plt.subplots(len(chosen),2,figsize=(10,3.8*len(chosen)),
                              squeeze=False,constrained_layout=True)
        for j,method in enumerate(chosen):
            for c in range(2):
                im = ax[j,c].imshow(np.where(mask,values[j,c],np.nan),cmap=cmap,
                                    norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax))
                ax[j,c].set_title(f"{method} | {label[c]}",fontsize=10)
                ax[j,c].set_axis_off()
        fig.colorbar(im,ax=ax.ravel().tolist(),label="Снижение RMSE относительно SAR, %",shrink=.8,extend="both")
        fig.suptitle(f"{lead}-е сутки, {split}")
        fig.savefig(out/f"skill_maps_day{lead}.png",dpi=150)
        plt.close(fig)

    with np.load(root/split/"forecast_samples.npz",allow_pickle=False) as z:
        truth = z["truth"][sample_index,lead-1]
        fields = [truth]+[z[m][sample_index,lead-1] for m in methods]
        fig,ax = plt.subplots(len(fields),2,figsize=(10,3.8*len(fields)),
                              squeeze=False,constrained_layout=True)
        for c in range(2):
            v = np.concatenate([f[c][mask] for f in fields])
            lim = max(1.,float(np.max(np.abs(v))))
            for j,(method,field) in enumerate(zip(["ERA5",*methods],fields)):
                im = ax[j,c].imshow(np.where(mask,field[c],np.nan),cmap=cmap,vmin=-lim,vmax=lim)
                ax[j,c].set_title(f"{method} | {label[c]}",fontsize=10)
                ax[j,c].set_axis_off()
            fig.colorbar(im,ax=ax[:,c].tolist(),label="Вт/м²",shrink=.7)
        fig.suptitle(f"Пример прогноза, {lead}-е сутки")
        fig.savefig(out/f"forecast_maps_sample{sample_index}_day{lead}.png",dpi=150)
        plt.close(fig)
    print(f"[plots] {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--split",choices=("val","test"),default="val")
    p.add_argument("--lead",type=int,default=1)
    p.add_argument("--methods",nargs="+",default=None)
    p.add_argument("--sample-index",type=int,default=0)
    a = p.parse_args()
    render(a.results,a.split,a.lead,a.methods,a.sample_index)


if __name__ == "__main__":
    main()
