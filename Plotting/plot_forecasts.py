"""Visualize probabilistic forecasts and stationary-map comparisons."""

import argparse
import csv
import datetime
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable

from Plotting.video import get_continuous_cmap
from Plotting.language import get_plot_language, set_plot_language
from Forecast_nn.source_paths import experiment_path, experiment_plot_path
from project_paths import DATA_ROOT

def plot_probabilistic_forecast_compare(files_path_prefix: str,
                                actual_array: np.ndarray,
                                prediction: np.ndarray,
                                time_start: int,
                                time_end: int,
                                flux_type: str,
                                offset: int = 0,
                                 *, video_frames=False):
    """Plot probabilistic forecast compare for the plot forecasts workflow."""
    if not os.path.exists(files_path_prefix + f'videos/Forecast/Probabilistic'):
        os.mkdir(files_path_prefix + f'videos/Forecast/Probabilistic')
    amount = time_end-time_start

    fig = plt.figure(figsize=(6*(time_end-time_start), 15), constrained_layout=True)
    # fig = plt.figure(figsize=(6 * (time_end - time_start), 15))
    day_start = datetime.datetime(1979, 1, 1) + datetime.timedelta(days=offset + time_start)
    day_end = day_start + datetime.timedelta(days=amount)
    # fig.suptitle(f'Predictions {flux_type}\n days {day_start.strftime("%d.%m.%Y")} - {day_end.strftime("%d.%m.%Y")}\n',
    #              fontsize=28, fontweight='bold')

    if flux_type == 'sensible':
        flux_type_rus = 'явного'
    else:
        flux_type_rus = 'скрытого'
    if video_frames:
        fig.suptitle(f"{day_start:%d.%m.%Y} – {day_end - datetime.timedelta(days=1):%d.%m.%Y}", fontsize=20)

    # create 3x1 subfigs
    subfigs = fig.subfigures(nrows=3, ncols=1)
    if video_frames:
        subfigs[0].suptitle(f'Реальные значения', fontsize=18, fontweight='bold')
    if video_frames:
        subfigs[1].suptitle(f'Прогноз', fontsize=18, fontweight='bold')
    if video_frames:
        subfigs[2].suptitle(f'Абсолютная разность', fontsize=18, fontweight='bold')

    coeff_max = np.max([np.nanmax(actual_array), np.nanmax(prediction)])
    coeff_min = np.min([np.nanmin(actual_array), np.nanmin(prediction)])
    cmap = get_continuous_cmap(['#000080', '#ffffff', '#ff0000'],
                               [0, (1.0 - coeff_min) / (coeff_max - coeff_min), 1])
    cmap2 = get_continuous_cmap(['#ffffff', '#ff0000'],
                               [0, 1])
    cmap.set_bad('lightgreen', 1.0)
    cmap2.set_bad('lightgreen', 1.0)

    axes_list = []
    for row in range(3):
        axs = subfigs[row].subplots(nrows=1, ncols=amount)
        axes_list.append(axs)

    img = [[None for _ in range(amount)] for _ in range(3)]
    cax  = [[None for _ in range(amount)] for _ in range(3)]
    for j in range(3):
        for i in range(5):
            divider = make_axes_locatable(axes_list[j][i])
            cax[j][i] = divider.append_axes('right', size='5%', pad=0.3)

    for i in range(amount):
        img[0][i] = axes_list[0][i].imshow(actual_array[i],
                       interpolation='none',
                       cmap=cmap,
                       vmin=coeff_min,
                       vmax=coeff_max)
        img[1][i] = axes_list[1][i].imshow(prediction[i],
                       interpolation='none',
                       cmap=cmap,
                       vmin=coeff_min,
                       vmax=coeff_max)
        img[2][i] = axes_list[2][i].imshow(np.abs(actual_array[i] - prediction[i]),
                       interpolation='none',
                       cmap=cmap2,
                       vmin=0,
                       vmax=abs(coeff_max) + abs(coeff_min))

    for j in range(3):
        for i in range(5):
            fig.colorbar(img[j][i], cax=cax[j][i], orientation='vertical')
    # fig.tight_layout()
    fig.savefig(files_path_prefix + f'videos/Forecast/Probabilistic/{flux_type}_{time_start}-{time_end}.png')
    return

def plot_probabilistic_forecast(files_path_prefix: str,
                                prediction: np.ndarray,
                                pred_q05: np.ndarray,
                                pred_q95: np.ndarray,
                                time_start: int,
                                time_end: int,
                                flux_type: str,
                                offset: int = 0,
                                 *, video_frames=False):
    """Plot probabilistic forecast for the plot forecasts workflow."""
    if not os.path.exists(files_path_prefix + f'videos/Forecast/Probabilistic'):
        os.mkdir(files_path_prefix + f'videos/Forecast/Probabilistic')
    amount = time_end-time_start

    fig = plt.figure(figsize=(6*(time_end-time_start), 15), constrained_layout=True)
    # fig = plt.figure(figsize=(6 * (time_end - time_start), 15))
    day_start = datetime.datetime(1979, 1, 1) + datetime.timedelta(days=offset + time_start)
    day_end = day_start + datetime.timedelta(days=amount)
    # fig.suptitle(f'Predictions {flux_type}\n days {day_start.strftime("%d.%m.%Y")} - {day_end.strftime("%d.%m.%Y")}\n',
    #              fontsize=28, fontweight='bold')
    if flux_type == 'sensible':
        flux_type_rus = 'явного'
    else:
        flux_type_rus = 'скрытого'
    if video_frames:
        fig.suptitle(f"{day_start:%d.%m.%Y} – {day_end - datetime.timedelta(days=1):%d.%m.%Y}", fontsize=20)

    # create 3x1 subfigs
    subfigs = fig.subfigures(nrows=3, ncols=1)
    if video_frames:
        subfigs[0].suptitle(f'Граница дов. интервала уровня 0.05', fontsize=18, fontweight='bold')
    if video_frames:
        subfigs[1].suptitle(f'Прогноз', fontsize=18, fontweight='bold')
    if video_frames:
        subfigs[2].suptitle(f'Граница дов. интервала уровня 0.95', fontsize=18, fontweight='bold')

    coeff_max = np.max([np.nanmax(pred_q95), np.nanmax(prediction)])
    coeff_min = np.min([np.nanmin(pred_q05), np.nanmin(prediction)])
    cmap = get_continuous_cmap(['#000080', '#ffffff', '#ff0000'],
                               [0, (1.0 - coeff_min) / (coeff_max - coeff_min), 1])
    cmap.set_bad('lightgreen', 1.0)

    axes_list = []
    for row in range(3):
        axs = subfigs[row].subplots(nrows=1, ncols=amount)
        axes_list.append(axs)

    img = [[None for _ in range(amount)] for _ in range(3)]
    cax  = [[None for _ in range(amount)] for _ in range(3)]
    for j in range(3):
        for i in range(5):
            divider = make_axes_locatable(axes_list[j][i])
            cax[j][i] = divider.append_axes('right', size='5%', pad=0.3)

    for i in range(amount):
        img[0][i] = axes_list[0][i].imshow(pred_q05[i],
                       interpolation='none',
                       cmap=cmap,
                       vmin=coeff_min,
                       vmax=coeff_max)
        img[1][i] = axes_list[1][i].imshow(prediction[i],
                       interpolation='none',
                       cmap=cmap,
                       vmin=coeff_min,
                       vmax=coeff_max)
        img[2][i] = axes_list[2][i].imshow(pred_q95[i],
                       interpolation='none',
                       cmap=cmap,
                       vmin=coeff_min,
                       vmax=coeff_max)

    for j in range(3):
        for i in range(5):
            fig.colorbar(img[j][i], cax=cax[j][i], orientation='vertical')

    # fig.tight_layout()
    fig.savefig(files_path_prefix + f'videos/Forecast/Probabilistic/{flux_type}_{time_start}-{time_end}_interval.png')
    return


def plot_stationary_forecasts(root, split="val", lead=3, methods=None,
                              sample_index=0, *, data_root=DATA_ROOT):
    """Render cached forecast metrics and maps for both flux channels.

    An experiment name is resolved below DATA_ROOT/Forecast/experiments.
    Figures are saved separately below DATA_ROOT/Plots/Forecast/experiments.
    No coefficient estimation or forecasting is performed.
    """

    root = experiment_path(data_root, root)
    out = experiment_plot_path(data_root, root, split)
    print(f"[results] {root}",flush=True)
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
    out.mkdir(parents=True,exist_ok=True)
    russian = get_plot_language() == "ru"
    label = (("Явный тепловой поток", "Скрытый тепловой поток") if russian
             else ("Sensible heat flux", "Latent heat flux"))
    lead_label = "Сутки прогноза" if russian else "Forecast day"
    units = "Вт/м²" if russian else "W/m²"
    skill_label = ("Снижение RMSE относительно SAR, %" if russian
                   else "RMSE reduction relative to SAR, %")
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
        ax[c].set(title=label[c],xlabel=lead_label,ylabel=f"RMSE, {units}")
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
        fig.colorbar(im,ax=ax.ravel().tolist(),label=skill_label,shrink=.8,extend="both")
        fig.suptitle(f"{lead}-е сутки, {split}" if russian else f"Day {lead}, {split}")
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
            fig.colorbar(im,ax=ax[:,c].tolist(),label=units,shrink=.7)
        fig.suptitle(f"Пример прогноза, {lead}-е сутки" if russian else f"Forecast example, day {lead}")
        fig.savefig(out/f"forecast_maps_sample{sample_index}_day{lead}.png",dpi=150)
        plt.close(fig)
    print(f"[plots] {out}")
    return out


def main():
    """Parse plotting options and render stationary-map experiment figures."""
    p = argparse.ArgumentParser(description="Plot cached stationary-map forecasts")
    p.add_argument("--root",type=Path,default=DATA_ROOT,help="Data root (default: project_paths.DATA_ROOT)")
    p.add_argument("--results",type=Path,required=True,help="Experiment name under DATA_ROOT/Forecast/experiments (or absolute path)")
    p.add_argument("--split",choices=("val","test"),default="val")
    p.add_argument("--lead",type=int,default=1)
    p.add_argument("--methods",nargs="+",default=None)
    p.add_argument("--sample-index",type=int,default=0)
    p.add_argument("--language",choices=("en","ru"),default=None)
    a = p.parse_args()
    if a.language is not None:
        set_plot_language(a.language)
    plt.switch_backend("Agg")
    plot_stationary_forecasts(a.results,a.split,a.lead,a.methods,a.sample_index,data_root=a.root)


if __name__ == "__main__":
    main()
