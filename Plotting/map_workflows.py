"""Map-based plotting workflows for cached oceanographic arrays.

Coefficient A frames default to a fixed, signed nonlinear colour scale,
physical-value isolines and shared limits across the requested time interval.
The video_frames option adds localized panel captions and actual observation dates.
Climatological maps use shared physical-value limits; source arrays are unchanged.
"""

from __future__ import annotations

from datetime import date, timedelta
from functools import partial
from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

from Data_processing.io import BASE_DATE, load_field, start_label
from Data_processing.mean_year import mean_year_parts, mean_year_paths
from Plotting.paths import plot_path
from Plotting.language import get_plot_language
from Plotting.video import frame_date, frame_directory, resolution_folder, map_frame_prefix


NAMES_EN = {
    "sensible": "Sensible heat flux",
    "latent": "Latent heat flux",
    "Flux": "Total heat flux",
    "SST": "Sea surface temperature",
    "Pressure": "Atmospheric pressure",
    "A": "Coefficient A",
    "B": "Coefficient B",
    "C": "Coefficient C",
    "F": "Coefficient F",
    "FS": "Coefficient FS",
    "B_with_reg": "Coefficient B (regularized)",
}

NAMES_RU = {
    "sensible": "Явный поток",
    "latent": "Скрытый поток",
    "Flux": "Суммарный поток",
    "SST": "Температура поверхности моря",
    "Pressure": "Атмосферное давление",
    "A": "Коэффициент A",
    "B": "Коэффициент B",
    "C": "Коэффициент C",
    "F": "Коэффициент F",
    "FS": "Коэффициент FS",
    "B_with_reg": "Коэффициент B (с регуляризацией)",
}

VARIABLE_NAMES_RU = {
    **NAMES_RU,
    "sensible": "Явный тепловой поток",
    "latent": "Скрытый тепловой поток",
    "Flux": "Суммарный тепловой поток",
}

LON_BOUNDS = (-90.0, 0.0)
LAT_BOUNDS = (0.0, 80.0)
LON_TICKS = [-90, -60, -30, 0]
LAT_TICKS = [0, 30, 60, 80]
LON_LABELS_RU = ["90° з. д.", "60° з. д.", "30° з. д.", "0"]
LAT_LABELS_RU = ["0", "30° с. ш.", "60° с. ш.", "80° с. ш."]
DIVERGING_NAMES = {"sensible", "latent", "Flux", "A", "C", "F", "FS"}
POSITIVE_RED_NAMES = {"B", "B_with_reg"}
BLUE_WHITE_RED = LinearSegmentedColormap.from_list(
    "blue_white_red", ["#1f3a93", "#ffffff", "#c1121f"], N=256
)
WHITE_RED = LinearSegmentedColormap.from_list(
    "white_red", ["#fff5f0", "#c1121f"], N=256
)
B_SIGNED = LinearSegmentedColormap.from_list(
    "B_signed", ["#08306b", "#4292c6", "#ffffff", "#fb6a4a", "#67000d"], N=1025
)
INTEGER_COLORBAR_NAMES = {"A", "B", "B_with_reg"}
RU_MONTHS_GENITIVE = [
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
]


def save_figure(figure, filename, *args, **kwargs):
    """Save figures without Plotting.paths automatic translation side effects."""
    destination = Path(filename)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(str(destination), *args, **kwargs)
    return destination


def _format_geo_axis(ax, *, show_x_labels=True, show_y_labels=True):
    """Format geo axis for the map workflows workflow."""
    ax.set_xlim(*LON_BOUNDS)
    ax.set_ylim(*LAT_BOUNDS)
    ax.set_xticks(LON_TICKS)
    ax.set_yticks(LAT_TICKS)
    ax.set_xticklabels(LON_LABELS_RU if show_x_labels else [])
    ax.set_yticklabels(LAT_LABELS_RU if show_y_labels else [])
    ax.tick_params(axis="both", labelsize=9, pad=2)
    ax.grid(True, color="#bcbcbc", alpha=0.45, linewidth=0.7)


def _calendar_label(day_index: int) -> str:
    """Return a day-month label in a no-leap 365-day climatological year."""
    if not 0 <= int(day_index) < 365:
        raise ValueError(f"Expected a climatological day in 0..364, got {day_index}")
    stamp = date(2001, 1, 1) + timedelta(days=int(day_index))
    return f"{stamp.day} {RU_MONTHS_GENITIVE[stamp.month - 1]}"


def _data_norm(data, name, *, vmin=None, vmax=None):
    """Build a normalization, optionally using explicit fixed color limits."""
    if vmin is not None or vmax is not None:
        if vmin is None or vmax is None or not vmin < vmax:
            raise ValueError("Both vmin and vmax must be provided with vmin < vmax")
        if vmin < 0.0 < vmax:
            return mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
        return mcolors.Normalize(vmin=vmin, vmax=vmax)

    finite = np.asarray(data, dtype=float)[np.isfinite(data)]
    if finite.size == 0:
        return mcolors.Normalize(vmin=0.0, vmax=1.0)
    data_min = float(np.min(finite))
    data_max = float(np.max(finite))
    if data_min == data_max:
        delta = 1.0 if data_min == 0.0 else 0.01 * abs(data_min)
        data_min -= delta
        data_max += delta
    if name in POSITIVE_RED_NAMES:
        vmax = data_max if data_max > 0.0 else 1.0
        return mcolors.PowerNorm(gamma=0.35, vmin=0.0, vmax=vmax)
    if name in DIVERGING_NAMES and data_min < 0.0 < data_max:
        limit = max(abs(data_min), abs(data_max))
        return mcolors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    return mcolors.Normalize(vmin=data_min, vmax=data_max)


def _map_cmap(name=""):
    """Choose a variable-specific palette for map plots."""
    if name in DIVERGING_NAMES:
        return BLUE_WHITE_RED
    if name in POSITIVE_RED_NAMES:
        return WHITE_RED
    if name == "SST":
        return "YlOrBr"
    if name == "Pressure":
        return "RdYlBu_r"
    return "viridis"


def _pressure_norm(data):
    """Expand daily pressure contrast using finite 2nd and 98th percentiles (Pa)."""
    values = np.asarray(np.ma.masked_invalid(data).compressed(), dtype=float)
    if values.size:
        low, high = map(float, np.percentile(values, [2, 98]))
        if low < high:
            return mcolors.Normalize(vmin=low, vmax=high)
    return _data_norm(values, "Pressure")


def _mean_year_norm(data, name, day_indices):
    """Use exact finite extrema of the displayed climatological dates."""
    if name == "C":
        return mcolors.TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    lo, hi = np.inf, -np.inf
    for index in day_indices:
        field = np.asarray(data[index])
        finite = field[np.isfinite(field)]
        if finite.size:
            lo = min(lo, float(finite.min()))
            hi = max(hi, float(finite.max()))
    if not np.isfinite(lo):
        return _data_norm(np.array([lo, hi]), name)
    if lo == hi:
        if name not in POSITIVE_RED_NAMES:
            return _data_norm(np.array([lo, hi]), name)
        # Keep a finite, non-singular scale for constant diffusion fields.
        if lo == 0:
            hi = 1.0
        else:
            delta = 0.01 * abs(lo)
            lo, hi = lo - delta, hi + delta
    if name in POSITIVE_RED_NAMES:
        # Keep the exact common extrema. A signed range needs separate color
        # contrast on either side of zero, rather than a red midpoint at zero.
        if lo < 0 < hi:
            norm, _, _ = _coefficient_a_signed_scale(lo, hi, 0.5, 0.5)
            return norm
        if lo >= 0:
            return mcolors.PowerNorm(gamma=0.5, vmin=lo, vmax=hi)
        # Negative-only cross terms: apply the same power to their magnitude,
        # without expanding the common physical limits to include zero.
        def forward(x):
            """Transform negative physical values monotonically."""
            return -np.sqrt(np.maximum(-np.asarray(x, dtype=float), 0.0))

        def inverse(y):
            """Invert the negative square-root transform."""
            return -np.square(np.asarray(y, dtype=float))

        return mcolors.FuncNorm((forward, inverse), vmin=lo, vmax=hi, clip=True)
    return _data_norm(None, name, vmin=lo, vmax=hi)


def _mean_year_cmap(name, norm):
    """Match the diffusion palette to the actual sign range of its common norm."""
    if name in POSITIVE_RED_NAMES:
        if norm.vmin < 0 < norm.vmax:
            return B_SIGNED
        if norm.vmax <= 0:
            return "Blues_r"
        return "Reds"
    return _map_cmap(name)


def _mean_year_norms(data, name, day_indices, pair=None):
    """Share limits across comparable channels, never across different physical units."""
    if data.ndim != 4:
        return [_mean_year_norm(data, name, day_indices)]
    same_units = pair is None or pair[0] == pair[1] or set(pair) <= {"sensible", "latent", "Flux"}
    if same_units or name not in {"A", "B", "B_with_reg", "FS"}:
        return [_mean_year_norm(data, name, day_indices)] * data.shape[1]
    if name in POSITIVE_RED_NAMES and data.shape[1] == 4:
        # B12 and B21 share product units even for unlike variables.
        cross = _mean_year_norm(data[:, 2:4], name, day_indices)
        return [_mean_year_norm(data[:, i], name, day_indices) for i in (0, 1)] + [cross, cross]
    return [_mean_year_norm(data[:, channel], name, day_indices)
            for channel in range(data.shape[1])]


def _draw_map(ax, data, title, *, name="", cmap=None, vmin=None, vmax=None,
              show_x_labels=True, show_y_labels=True, video_frames=False, norm=None):
    """Draw one geographic grid with coordinate axes and matching colorbar."""
    masked = np.ma.masked_invalid(data)
    image = ax.imshow(
        masked,
        cmap=_map_cmap(name) if cmap is None else cmap,
        norm=_data_norm(masked, name, vmin=vmin, vmax=vmax) if norm is None else norm,
        origin="upper",
        extent=(*LON_BOUNDS, *LAT_BOUNDS),
        interpolation="none",
        aspect="auto",
    )
    image.cmap.set_bad("lightgreen")
    if video_frames:
        ax.set_title(title, fontsize=13, pad=7)
    _format_geo_axis(ax, show_x_labels=show_x_labels, show_y_labels=show_y_labels)
    return image


def _set_integer_colorbar(colorbar, norm, count=7):
    """Place approximately uniform colorbar ticks at integer data values."""
    raw_ticks = np.asarray(
        norm.inverse(np.linspace(0.0, 1.0, count)),
        dtype=float,
    )

    lo = np.ceil(norm.vmin)
    hi = np.floor(norm.vmax)

    if lo <= hi:
        ticks = np.unique(
            np.clip(np.round(raw_ticks), lo, hi)
        )

        if len(ticks) >= 2:
            colorbar.set_ticks(ticks)
            colorbar.formatter = (
                plt.matplotlib.ticker.StrMethodFormatter("{x:.0f}")
            )
            colorbar.update_ticks()
            return

    colorbar.set_ticks(raw_ticks)
    _set_decimal_colorbar(colorbar)


def _add_colorbar(fig, ax, image, *, extend="neither", integer_ticks=False):
    """Add a colorbar with readable ticks for linear and nonlinear norms."""
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3.0%", pad=0.035)

    colorbar = fig.colorbar(image, cax=cax, extend=extend)
    colorbar.ax.tick_params(labelsize=9, pad=2)

    if integer_ticks or isinstance(image.norm, mcolors.PowerNorm):
        _set_integer_colorbar(colorbar, image.norm)
    else:
        _set_decimal_colorbar(colorbar)

    return colorbar


def _decimal_tick(value, position=None, *, significant_digits=3):
    """Format colorbar ticks with significant digits but never an exponent."""
    if value == 0:
        return "0"
    return np.format_float_positional(float(value), precision=significant_digits, unique=False,
                                      fractional=False, trim="-")


def _set_decimal_colorbar(colorbar, *, significant_digits=6):
    """Use fixed decimal labels, retaining enough digits to distinguish every tick."""
    ticks = np.asarray(colorbar.get_ticks(), dtype=float)
    lo, hi = float(colorbar.vmin), float(colorbar.vmax)
    # Locators may round just outside float32 extrema, where a TwoSlopeNorm
    # cannot transform the tick to a finite screen coordinate.
    tolerance = (hi - lo) * 1e-7
    ticks = np.unique(np.clip(ticks[(ticks >= lo - tolerance) & (ticks <= hi + tolerance)], lo, hi))
    if len(ticks) < 2:
        ticks = np.linspace(lo, hi, 5)
    colorbar.set_ticks(ticks)
    precision = significant_digits
    while precision < 17 and len({_decimal_tick(t, significant_digits=precision) for t in ticks}) < len(ticks):
        precision += 1
    colorbar.formatter = plt.matplotlib.ticker.FuncFormatter(
        partial(_decimal_tick, significant_digits=precision))
    colorbar.update_ticks()


def _fit_colorbar_layout(fig, layout):
    """Reserve space for all colorbar labels without changing the saved canvas size.

    Call once for the first frame; fixed color limits keep tick widths stable
    across the sequence. Return the subplot parameters for reuse on later frames.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bars = [ax for ax in fig.axes if getattr(ax, "_colorbar", None) is not None]
    widths = [label.get_window_extent(renderer).width for ax in bars
              for label in ax.get_yticklabels() if label.get_visible()]
    widths = [width for width in widths if np.isfinite(width)]
    if not widths:
        return {}
    width = fig.bbox.width
    # Include the tick marks, label padding and a small outer margin.
    gap = (max(widths) + 14) / width
    current = fig.subplotpars
    right = min(max(current.right, 0.935), 1 - gap)
    ncols = layout["ncols"]
    available = right - current.left
    if ncols > 1 and available > (ncols - 1) * gap:
        wspace = max(current.wspace, ncols * gap / (available - (ncols - 1) * gap))
    else:
        wspace = current.wspace
    settings = dict(right=right, wspace=wspace)
    fig.subplots_adjust(**settings)
    return settings


def _mean_year_context(category, name, *, pair=None, method=None,
                       n_bins_2d=None, variable=None, n_bins_1d=None):
    """Compute mean year context for map workflows from ``category``, ``name``, ``pair``, ``method``, ``n_bins_2d``."""
    if category == "Coefficients_1d":
        return (f"{NAMES_RU.get(name, name)} — {NAMES_RU.get(variable, variable)} "
                f"({method.upper()}, {n_bins_1d} групп)")
    if category in ("Coefficients", "Derived"):
        return (f"{NAMES_RU.get(name, name)} — {NAMES_RU.get(pair[0], pair[0])}-"
                f"{NAMES_RU.get(pair[1], pair[1])} ({method.upper()}, {n_bins_2d} групп)")
    if category == "Eigenvalues":
        return (f"{NAMES_RU.get(name, name)} — {NAMES_RU.get(pair[0], pair[0])}-"
                f"{NAMES_RU.get(pair[1], pair[1])}")
    return NAMES_RU.get(name, name)


def _plot_six_maps(data_cube, name, title, *, saved_to, dpi=300,
                   cmap=None, vmin=None, vmax=None, norm=None, video_frames=False,
                   day_indices=(45, 104, 165, 226, 287, 348)):
    """Render six climatological snapshots in the lambdas/eigenvalues style."""
    if norm is None:
        norm = (_mean_year_norm(data_cube, name, day_indices)
                if vmin is None and vmax is None else _data_norm(None, name, vmin=vmin, vmax=vmax))
    if cmap is None:
        cmap = _mean_year_cmap(name, norm)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), squeeze=False,
                             constrained_layout=False)
    fig.subplots_adjust(left=0.04, right=0.968, bottom=0.065, top=0.90,
                        wspace=0.17, hspace=0.14)
    for i, (ax, index) in enumerate(zip(axes.flat, day_indices)):
        row, col = divmod(i, 3)
        image = _draw_map(
            ax,
            data_cube[index],
            _calendar_label(index),
            name=name, video_frames=video_frames,
            cmap=cmap,
            norm=norm,
            show_x_labels=(row == 1),
            show_y_labels=(col == 0),
        )
        _add_colorbar(fig, ax, image, integer_ticks=name in INTEGER_COLORBAR_NAMES)
    if video_frames:
        fig.suptitle(f"{_calendar_label(day_indices[0])} – {_calendar_label(day_indices[-1])}", fontsize=17, y=0.965)
        for ax in axes.flat:
            ax.set_title(f"{NAMES_RU.get(name, name) if get_plot_language() == 'ru' else NAMES_EN.get(name, name)} — {ax.get_title()}", fontsize=12)
    _fit_colorbar_layout(fig, {"ncols": 3})
    output = save_figure(fig, saved_to, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return output


def plot_variables(files_path_prefix, start_year, end_year, *, start=0, stop=1, video_frames=False,
                   samples_per_day=1, step=1, image_format="png"):
    """Create paired heat-flux and three-variable maps for requested days.

    Parameters
    ----------
    files_path_prefix : str or Path
        Root data directory.
    start_year, end_year : int
        Period label used by raw field filenames.
    start, stop : int
        Zero-based half-open local observation interval.
    video_frames : bool
        Add an observation-date suptitle and preserve video-sequence filenames.
    image_format : str
        Publication image format ("png" or "webp"); video frames remain PNG.
    """
    if samples_per_day == 24:
        return plot_hourly_fluxes(files_path_prefix, start_year, end_year,
                                  start=start, stop=stop, step=step, video_frames=video_frames)
    if samples_per_day != 1:
        raise ValueError("samples_per_day must be 1 or 24")
    if image_format not in ("png", "webp"):
        raise ValueError("image_format must be 'png' or 'webp'")
    if not isinstance(step, int) or step < 1:
        raise ValueError("step must be a positive integer")
    root = Path(files_path_prefix)
    outputs = []
    labels = VARIABLE_NAMES_RU if get_plot_language() == "ru" else NAMES_EN
    if start < 0 or stop < start:
        raise ValueError("Expected 0 <= start <= stop")
    for group, folder in (("sensible latent", "Sensible-Latent"),
                          ("Flux SST Pressure", "Flux-SST-Pressure")):
        names = group.split()
        fields = [load_field(root, name, start_year, end_year) for name in names]
        if any(stop > len(field) for field in fields):
            raise IndexError("Requested day interval is outside the available input files")
        for day in range(start, stop, step):
            fig, axes = plt.subplots(1, len(names), figsize=(6.8 * len(names), 5.6), squeeze=False,
                                     constrained_layout=False)
            fig.subplots_adjust(left=0.055, right=0.935, bottom=0.075,
                                top=0.86 if video_frames else 0.91, wspace=0.19)
            for ax, name, array in zip(axes[0], names, fields):
                field = array[day]
                norm = _pressure_norm(field) if name == "Pressure" else None
                image = _draw_map(ax, field, labels[name], name=name, video_frames=video_frames,
                                  norm=norm, show_y_labels=(ax is axes[0][0]))
                if not video_frames:
                    ax.set_title(labels[name], fontsize=13, pad=7)
                if name == "Pressure":
                    finite = np.asarray(field)[np.isfinite(field)]
                    low = finite.size and finite.min() < norm.vmin
                    high = finite.size and finite.max() > norm.vmax
                    extend = "both" if low and high else "min" if low else "max" if high else "neither"
                    _add_colorbar(fig, ax, image, extend=extend)
                else:
                    _add_colorbar(fig, ax, image)
            timestamp = BASE_DATE + timedelta(days=start_label(start_year) - 1 + day)
            if video_frames:
                fig.suptitle(frame_date(timestamp))
            _fit_colorbar_layout(fig, {"ncols": len(names)})
            if video_frames:
                filename = f"{map_frame_prefix(True, period=(start_year, end_year))}{day:05d}.png"
            else:
                day_of_year = (timestamp - date(timestamp.year, 1, 1)).days
                filename = f"{timestamp.year}_{day_of_year:05d}_{len(names)}d.{image_format}"
            save_options = {"pil_kwargs": {"lossless": True}} if filename.endswith(".webp") else {}
            outputs.append(save_figure(
                fig, plot_path(root, "Variables", folder, resolution_folder(1), filename),
                dpi=200 if video_frames else 300, **save_options,
            ))
            plt.close(fig)
    return outputs


def plot_hourly_fluxes(files_path_prefix, start_year, end_year, *, start=0, stop=1,
                       step=1, video_frames=False):
    """Render sensible, latent and total flux with fixed per-variable limits."""
    from Data_processing.hourly_maps import hourly_flux_blocks, hour_timestamp, hour_bounds

    if not isinstance(step, int) or step < 1:
        raise ValueError("step must be a positive integer")
    root = Path(files_path_prefix)
    lo, _ = hour_bounds(start_year, end_year, start, stop)
    base, _ = hour_bounds(start_year, end_year)
    blocks = hourly_flux_blocks(root, start_year, end_year, start=start, stop=stop)
    prefix = map_frame_prefix(video_frames, period=(start_year, end_year))
    names = ("sensible", "latent", "Flux")
    labels = NAMES_RU if get_plot_language() == "ru" else NAMES_EN
    minima, maxima = np.full(3, np.inf), np.full(3, -np.inf)
    # Scan all selected hours in bounded chunks, even when frames are skipped.
    for _, sensible, latent in blocks:
        for left in range(0, len(sensible), 12):
            a, b = sensible[left:left+12], latent[left:left+12]
            for j, field in enumerate((a, b, a + b)):
                finite = field[np.isfinite(field)]
                if finite.size:
                    minima[j] = min(minima[j], float(finite.min()))
                    maxima[j] = max(maxima[j], float(finite.max()))
    norms = [_data_norm(np.array([low, high]), name)
             for low, high, name in zip(minima, maxima, names)]
    outputs = []
    fitted_layout = None
    for first, sensible, latent in blocks:
        for i in range(len(sensible)):
            label = first + i
            if (label - lo) % step:
                continue
            a, b = sensible[i], latent[i]
            fig, axes = plt.subplots(1, 3, figsize=(6.8*3, 5.6), squeeze=False,
                                     constrained_layout=False)
            adjust = dict(left=0.055, right=0.935, bottom=0.075,
                          top=0.86 if video_frames else 0.965, wspace=0.19)
            if fitted_layout is not None:
                adjust.update(fitted_layout)
            fig.subplots_adjust(**adjust)
            try:
                for j, (ax, name, field) in enumerate(zip(axes[0], names, (a, b, a+b))):
                    image = _draw_map(ax, field, labels[name], name=name, norm=norms[j],
                                      video_frames=video_frames, show_y_labels=j == 0)
                    _add_colorbar(fig, ax, image)
                if video_frames:
                    fig.suptitle(frame_date(hour_timestamp(label), hourly=True))
                if fitted_layout is None:
                    fitted_layout = _fit_colorbar_layout(fig, {"ncols": 3})
                outputs.append(save_figure(fig, plot_path(root, "Variables", "Heat-fluxes",
                    resolution_folder(24), f"{prefix}{label-base:05d}.png"), dpi=200))
            finally:
                plt.close(fig)
    return outputs


def plot_mean_year(files_path_prefix, category, name, start_year, end_year,
                   *, day_indices=(45, 104, 165, 226, 287, 348),
                   pair=None, method=None, n_bins_2d=None,
                   variable=None, n_bins_1d=None, video_frames=False):
    """Display six representative climatological dates; optionally label maps.

    The video title is a calendar-day range, not a fabricated observation date.
    """
    root = Path(files_path_prefix)
    identity = dict(pair=pair, method=method, n_bins_2d=n_bins_2d,
                    variable=variable, n_bins_1d=n_bins_1d)
    parts = mean_year_parts(category, **identity)
    source, _ = mean_year_paths(root, category, name,
                                years=(start_year, end_year), **identity)
    if not source.is_file():
        raise FileNotFoundError(
            f"Missing annual climatology: {source}. Run mean_year in main.py "
            "with matching period, name, pair, method and bin count."
        )
    data = np.load(source, mmap_mode="r", allow_pickle=False)
    title = f"Средний год: {_mean_year_context(category, name, pair=pair, method=method, n_bins_2d=n_bins_2d, variable=variable, n_bins_1d=n_bins_1d)}"
    outputs = []
    if data.ndim < 3:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(np.arange(len(data)), data)
        ax.set_xlabel("День климатологического года")
        ax.set_ylabel("Среднее значение")
        if video_frames:
            fig.suptitle(title)
        fig.tight_layout()
        outputs.append(save_figure(fig, plot_path(root, "Mean Year", *parts,
                                                   f"{name}_{start_year}-{end_year}.png")))
        plt.close(fig)
    else:
        norms = _mean_year_norms(data, name, day_indices, pair)
        if data.ndim == 4:
            for channel_number in range(data.shape[1]):
                channel = data[:, channel_number]
                channel_title = f"{title} — компонента {channel_number + 1}"
                suffix = f"_ch{channel_number + 1}"
                outputs.append(_plot_six_maps(
                    channel,
                    name,
                    channel_title,
                    saved_to=plot_path(root, "Mean Year", *parts, *frame_directory(video_frames),
                                       f"{name}_{start_year}-{end_year}{suffix}.png"),
                    norm=norms[channel_number],
                    video_frames=video_frames, day_indices=day_indices,
                ))
        else:
            outputs.append(_plot_six_maps(
                data,
                name,
                title,
                saved_to=plot_path(root, "Mean Year", *parts, *frame_directory(video_frames),
                                   f"{name}_{start_year}-{end_year}.png"),
                norm=norms[0],
                video_frames=video_frames, day_indices=day_indices,
            ))
    return outputs


# -----------------------------------------------------------------------------
# Coefficient A: interval-wide limits and sign-separated nonlinear colors.
# Functions are private helpers inside the existing plotting module.
# -----------------------------------------------------------------------------


def _coefficient_a_extrema(data, start: int, stop: int, water_mask=None,
                           chunk_days: int = 12):
    """Exact min/max for each channel over ALL selected days and ocean pixels.

    The 'step' used for frame rendering is intentionally NOT used here.
    Chunked access allows the collected .npy array to remain memory mapped.
    """
    nch = data.shape[1] if data.ndim == 4 else 1
    lo = np.full(nch, np.inf, dtype=float)
    hi = np.full(nch, -np.inf, dtype=float)
    for left in range(start, stop, chunk_days):
        arr = np.asarray(data[left:min(left + chunk_days, stop)], dtype=np.float64)
        if data.ndim == 3:
            arr = arr[:, None, :, :]
        if water_mask is not None:
            arr = np.where(water_mask[None, None, :, :], arr, np.nan)
        for j in range(nch):
            vals = arr[:, j]
            finite = vals[np.isfinite(vals)]
            if finite.size:
                lo[j] = min(lo[j], float(finite.min()))
                hi[j] = max(hi[j], float(finite.max()))
    if not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)):
        raise ValueError("No finite coefficient A values in the selected interval")
    return [(float(lo[j]), float(hi[j])) for j in range(nch)]


def _coefficient_a_signed_scale(lo: float, hi: float,
                                gamma_negative: float = 0.5,
                                gamma_positive: float = 0.5):
    """Map signed physical values nonlinearly to blue/white/red display colors.

    Each side is scaled by its OWN global extreme. 0 is always white.
    Gamma < 1 allocates more color distance to small absolute coefficients.
    Both forward and inverse are supplied, so Matplotlib's colorbar is truthful.
    """
    for label, gamma in (("gamma_negative", gamma_negative),
                         ("gamma_positive", gamma_positive)):
        if not (np.isfinite(gamma) and gamma > 0):
            raise ValueError(f"{label} must be a finite positive number")
    if not np.isfinite(lo) or not np.isfinite(hi) or lo > hi:
        raise ValueError(f"Bad coefficient A range {lo}..{hi}")

    # Handle one-signed channels explicitly: zero is the white color anchor.
    if lo < 0 < hi:
        neg, pos = -lo, hi
        palette = mcolors.LinearSegmentedColormap.from_list(
            "A_signed", ["#224f93", "#ffffff", "#b52e38"], N=1025
        )

        def forward(x):
            """Apply the model transformation to the input tensors."""
            x = np.asarray(x, dtype=float)
            y = np.empty_like(x)
            mask = x < 0
            y[mask] = 0.5 * (1.0 - (np.maximum(-x[mask], 0) / neg) ** gamma_negative)
            y[~mask] = 0.5 * (1.0 + (np.maximum(x[~mask], 0) / pos) ** gamma_positive)
            return y

        def inverse(y):
            """Transform values between the data and display coordinates."""
            y = np.asarray(y, dtype=float)
            x = np.empty_like(y)
            mask = y < 0.5
            x[mask] = -neg * (np.maximum(1.0 - 2.0 * y[mask], 0)) ** (1.0 / gamma_negative)
            x[~mask] = pos * (np.maximum(2.0 * y[~mask] - 1.0, 0)) ** (1.0 / gamma_positive)
            return x

        minimum, maximum = lo, hi
    elif hi > 0:
        pos = hi
        palette = mcolors.LinearSegmentedColormap.from_list(
            "A_positive", ["#ffffff", "#b52e38"], N=513
        )

        def forward(x):
            """Apply the model transformation to the input tensors."""
            return (np.maximum(np.asarray(x, dtype=float), 0.0) / pos) ** gamma_positive

        def inverse(y):
            """Transform values between the data and display coordinates."""
            return pos * np.maximum(np.asarray(y, dtype=float), 0.0) ** (1.0 / gamma_positive)

        minimum, maximum = 0.0, hi
    elif lo < 0:
        neg = -lo
        palette = mcolors.LinearSegmentedColormap.from_list(
            "A_negative", ["#224f93", "#ffffff"], N=513
        )

        def forward(x):
            """Apply the model transformation to the input tensors."""
            return 1.0 - (np.maximum(-np.asarray(x, dtype=float), 0.0) / neg) ** gamma_negative

        def inverse(y):
            """Transform values between the data and display coordinates."""
            return -neg * np.maximum(1.0 - np.asarray(y, dtype=float), 0.0) ** (1.0 / gamma_negative)

        minimum, maximum = lo, 0.0
    else:
        palette = mcolors.LinearSegmentedColormap.from_list(
            "A_zero", ["#224f93", "#ffffff", "#b52e38"], N=1025
        )
        return mcolors.Normalize(vmin=-1.0, vmax=1.0), palette, (-1.0, 1.0)

    palette.set_bad("#dbe8cf")  # land / masked pixels: soft light green
    norm = mcolors.FuncNorm((forward, inverse), vmin=minimum, vmax=maximum, clip=True)
    return norm, palette, (minimum, maximum)


def _coefficient_a_contour_levels(lo: float, hi: float,
                                  gamma_negative: float, gamma_positive: float,
                                  levels_per_side: int):
    """Contours denote actual A values, with more levels near zero."""
    if levels_per_side < 0:
        raise ValueError("levels_per_side must be >= 0")
    if levels_per_side == 0:
        return np.empty(0, dtype=float)
    fractions = np.linspace(0.22, 0.92, levels_per_side)
    vals = []
    if lo < 0:
        vals.extend((-abs(lo) * fractions ** (1.0 / gamma_negative)).tolist())
    if hi > 0:
        vals.extend((hi * fractions ** (1.0 / gamma_positive)).tolist())
    return np.asarray(sorted(vals), dtype=float)


def _coefficient_a_smooth(field: np.ndarray, sigma: float):
    """Optional NaN-aware smoothing for presentation, not stored estimates."""
    if sigma <= 0:
        return field
    from scipy.ndimage import gaussian_filter  # imported only when requested
    good = np.isfinite(field)
    numerator = gaussian_filter(np.where(good, field, 0), sigma, mode="nearest")
    denominator = gaussian_filter(good.astype(float), sigma, mode="nearest")
    return np.where(good, numerator / np.maximum(denominator, 1e-12), np.nan)


def _coefficient_a_water_mask(root: Path, shape):
    """Use the project mask if available; otherwise rely on NaNs in coefficients."""
    mask_file = root / "DATA" / "mask"
    if not mask_file.is_file():
        mask_file = root / "mask"
    if not mask_file.is_file():
        return None
    size = int(np.prod(shape))
    raw = mask_file.read_bytes()
    if len(raw) < size:
        raise ValueError(f"Ocean mask too short: {mask_file}")
    return np.frombuffer(raw[:size], dtype=np.bool_).reshape(shape).copy()


def _coefficient_a_colorbar(fig, ax, image, norm):
    """Add a nonlinear coefficient A colorbar with integer ticks."""
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3.0%", pad=0.035)

    colorbar = fig.colorbar(image, cax=cax)
    colorbar.ax.tick_params(labelsize=8, pad=1)

    _set_integer_colorbar(colorbar, norm)

    return colorbar


def _coefficient_frame_norms(data, start, stop, coefficient, norm_builder=_data_norm):
    """Build one fixed normalization per channel across the selected interval.

    Scan all days, including those skipped during rendering, in bounded chunks.
    Ignore non-finite values and retain the existing normalization rules.
    """
    channels = data.shape[1] if data.ndim == 4 else 1
    minima = np.full(channels, np.inf)
    maxima = np.full(channels, -np.inf)
    for left in range(start, stop, 12):
        block = data[left:min(left + 12, stop)]
        for j in range(channels):
            values = block[:, j] if data.ndim == 4 else block
            finite = values[np.isfinite(values)]
            if finite.size:
                minima[j] = min(minima[j], float(finite.min()))
                maxima[j] = max(maxima[j], float(finite.max()))
    return [norm_builder(np.array([lo, hi]), coefficient)
            for lo, hi in zip(minima, maxima)]


def _coefficient_layout(coefficient: str, channels_num: int):
    """Return figure layout and axis order for coefficient frame maps."""
    if coefficient in ("B", "B_with_reg") and channels_num == 4:
        return dict(nrows=2, ncols=2, figsize=(12.4, 10.2),
                    axis_order=((0, 0), (1, 1), (0, 1), (1, 0)),
                    adjust=dict(left=0.055, right=0.935, bottom=0.075,
                                top=None, wspace=0.19, hspace=0.16))
    return dict(nrows=1, ncols=channels_num, figsize=(6.55 * channels_num, 5.6),
                axis_order=tuple((0, idx) for idx in range(channels_num)),
                adjust=dict(left=0.055, right=0.935, bottom=0.075,
                            top=None, wspace=0.19, hspace=0.0))


def _axis_label_flags(layout, position):
    """Return whether a subplot should show longitude and latitude labels."""
    nrows = layout["nrows"]
    ncols = layout["ncols"]
    row, col = position
    return row == nrows - 1, col == 0


def coefficient_frames(files_path_prefix, names, n_bins_2d, method, coefficient,
                       *, start=None, stop=None, step=1,
                       style="auto", gamma_negative=0.2, gamma_positive=0.2,
                       show_contours=False, contours_per_side=3, smooth_sigma=0.65,
                       video_frames=False, samples_per_day=1, start_year=None, end_year=None):
    """Generate PNG maps for precomputed coefficient sequences.

    For coefficient A, by default use:
      - exact finite ocean min/max per channel from every day in [start, stop),
      - the same limits for all frames (even with step > 1),
      - nonlinear signed gamma colors, centered on white at zero,
      - NO coefficient isolines by default (calmer video),
      - optional real-value isolines and a highlighted zero line with
        show_contours=True or style="nonlinear_contours",
      - gamma=0.35 gives higher contrast for small absolute values.

    The existing color styles are preserved for B/C/F/FS and style='original',
    with fixed per-channel color limits across [start, stop).
    video_frames : bool
        Add localized map titles and the endpoint observation date. Use distinct
        filenames for labeled and plain PNGs in the same resolution directory.
    """
    root = Path(files_path_prefix)
    hourly = samples_per_day == 24
    if hourly:
        from Data_processing.hourly_maps import coefficient_source, hour_timestamp, hour_bounds
        if start_year is None or end_year is None:
            raise ValueError("Hourly coefficient frames require start_year and end_year")
        requested_lo, _ = hour_bounds(start_year, end_year, start, stop)
        base_label, _ = hour_bounds(start_year, end_year)
        _, data, first_label, start, stop = coefficient_source(
            root, names, n_bins_2d, method, coefficient, start_year, end_year,
            start=start, stop=stop)
        period = (start_year, end_year)
    elif samples_per_day == 1:
        folder = "Nonparametric_2d" if method == "np" else "Semiparametric_2d"
        parent = root / "Coefficients" / "continuous" / f"2d_bins_{n_bins_2d}" / f"{names[0]}_{names[1]}" / folder
        # Match the complete coefficient name, excluding variants such as B_with_reg.
        files = sorted(path for path in parent.glob("*.npy")
                       if path.is_file()
                       and path.stem.rpartition("_")[0] == coefficient
                       and re.fullmatch(r"[0-9]+-[0-9]+", path.stem.rpartition("_")[2]))
        if len(files) != 1:
            raise FileNotFoundError(f"Expected one collected {coefficient} array under {parent}; found {files}")
        data = np.load(files[0], mmap_mode="r", allow_pickle=False)
        first_label = int(files[0].stem.rsplit("_", 1)[-1].split("-")[0]) if video_frames else None
        stop = len(data) if stop is None else min(int(stop), len(data))
        start = 0 if start is None else int(start)
        period = None
    else:
        raise ValueError("samples_per_day must be 1 or 24")
    prefix = map_frame_prefix(video_frames, period=period, n_bins_2d=n_bins_2d)
    labels = NAMES_RU if get_plot_language() == "ru" else NAMES_EN
    if not (0 <= start < stop <= len(data)) or not isinstance(step, (int, np.integer)) or step <= 0:
        raise ValueError(f"Bad frame interval start={start}, stop={stop}, step={step}, length={len(data)}")
    if style not in ("auto", "original", "nonlinear_contours"):
        raise ValueError("style must be 'auto', 'original' or 'nonlinear_contours'")
    alternative = coefficient == "A" and style != "original"
    draw_contours = show_contours or style == "nonlinear_contours"
    if style == "nonlinear_contours" and coefficient != "A":
        raise ValueError("Nonlinear contour style currently supports coefficient A only")

    if alternative:
        if data.ndim not in (3, 4):
            raise ValueError(f"Expected A array [T,H,W] or [T,C,H,W], got {data.shape}")
        channels_num = data.shape[1] if data.ndim == 4 else 1
        grid_shape = data.shape[-2:]
        water_mask = _coefficient_a_water_mask(root, grid_shape)
        bounds = _coefficient_a_extrema(data, start, stop, water_mask)
        styles = [_coefficient_a_signed_scale(lo, hi, gamma_negative, gamma_positive)
                  for lo, hi in bounds]
        if draw_contours:
            iso_levels = [_coefficient_a_contour_levels(lo, hi, gamma_negative,
                                                       gamma_positive, contours_per_side)
                          for lo, hi in bounds]
            lon = np.linspace(*LON_BOUNDS, grid_shape[1])
            lat = np.linspace(LAT_BOUNDS[1], LAT_BOUNDS[0], grid_shape[0])
        print(f"Coefficient A fixed bounds for [{start}, {stop}), including skipped frames:")
        for ch, (lo, hi) in enumerate(bounds):
            print(f"  component {ch + 1}: {lo:.7g} .. {hi:.7g}; gamma-={gamma_negative:g}, gamma+={gamma_positive:g}")

    if not alternative:
        norms = _coefficient_frame_norms(data, start, stop, coefficient)

    frames = []
    fitted_layout = None
    render_start = start + ((requested_lo - first_label - start) % step) if hourly else start
    for i in range(render_start, stop, step):
        channels = data[i] if data.ndim == 4 else data[i][None, ...]
        layout = _coefficient_layout(coefficient, len(channels))
        fig, axes = plt.subplots(layout["nrows"], layout["ncols"], figsize=layout["figsize"], squeeze=False,
                                 constrained_layout=False)
        adjust = dict(layout["adjust"])
        adjust["top"] = 0.90 if (video_frames and layout["nrows"] > 1) else (0.86 if video_frames else 0.965)
        if fitted_layout is not None:
            adjust.update(fitted_layout)
        fig.subplots_adjust(**adjust)
        try:
            for j, (position, field) in enumerate(zip(layout["axis_order"], channels)):
                ax = axes[position]
                show_x_labels, show_y_labels = _axis_label_flags(layout, position)
                if coefficient in ("B", "B_with_reg") and len(channels) == 4 and len(names) == 2:
                    row, col = ((0, 0), (1, 1), (0, 1), (1, 0))[j]
                    detail = f"{labels.get(names[row], names[row])} / {labels.get(names[col], names[col])}"
                elif coefficient in ("A", "FS") and j < len(names):
                    detail = labels.get(names[j], names[j])
                elif coefficient == "C" and len(channels) == 2:
                    detail = ("A1–A2", "B11–B22")[j]
                else:
                    detail = ("компонента" if get_plot_language() == "ru" else "component") + f" {j+1}"
                if get_plot_language() == "ru":
                    detail = detail[:1].lower() + detail[1:]
                title = f"{labels.get(coefficient, coefficient)} — {detail}"
                if not alternative:
                    image = _draw_map(ax, field,
                                      title, video_frames=video_frames,
                                      name=coefficient, show_x_labels=show_x_labels,
                                      show_y_labels=show_y_labels, norm=norms[j])
                    _add_colorbar(fig, ax, image)
                    continue

                norm, cmap, _ = styles[j]
                z = np.asarray(field, dtype=float)
                if water_mask is not None:
                    z = np.where(water_mask, z, np.nan)
                z = _coefficient_a_smooth(z, smooth_sigma)
                ax.set_facecolor("#dbe8cf")  # also covers fully masked patches
                image = ax.imshow(np.ma.masked_invalid(z), cmap=cmap, norm=norm,
                                  extent=(*LON_BOUNDS, *LAT_BOUNDS), origin="upper",
                                  interpolation="bilinear", aspect="auto")
                _format_geo_axis(ax, show_x_labels=show_x_labels, show_y_labels=show_y_labels)
                if video_frames:
                    ax.set_title(title, fontsize=13, pad=7)
                valid = z[np.isfinite(z)]
                if draw_contours and valid.size and contours_per_side > 0:
                    current_levels = iso_levels[j]
                    current_levels = current_levels[(current_levels > valid.min()) & (current_levels < valid.max())]
                    if current_levels.size:
                        ax.contour(lon, lat, z, levels=current_levels,
                                   colors="#5f6770", linestyles="solid",
                                   linewidths=0.38, alpha=0.52)
                        # No contour labels in animation: their positions jump between frames.
                    if valid.min() < 0 < valid.max():
                        ax.contour(lon, lat, z, levels=[0],
                                   colors="#2f343a", linewidths=0.8, alpha=0.75)
                if water_mask is not None and water_mask.any() and not water_mask.all():
                    # This is only the coastline, not an isoline of coefficient A.
                    ax.contour(np.linspace(*LON_BOUNDS, grid_shape[1]),
                               np.linspace(LAT_BOUNDS[1], LAT_BOUNDS[0], grid_shape[0]),
                               water_mask.astype(float), levels=[0.5],
                               colors="#718579", linewidths=0.30, alpha=0.48)
                _coefficient_a_colorbar(fig, ax, image, norm)

            if video_frames:
                stamp = (hour_timestamp(first_label + i) if hourly else
                         BASE_DATE + timedelta(days=first_label + i - 1))
                fig.suptitle(frame_date(stamp, hourly=hourly), fontsize=17, y=0.98)
            if fitted_layout is None:
                fitted_layout = _fit_colorbar_layout(fig, layout)
            saved = save_figure(fig, plot_path(root, "Coefficients", coefficient,
                                               f"{names[0]}-{names[1]}", method,
                                               resolution_folder(samples_per_day),
                                               f"{prefix}{first_label + i - base_label if hourly else i:05d}.png"))
            frames.append(saved)
        finally:
            plt.close(fig)
    return frames
