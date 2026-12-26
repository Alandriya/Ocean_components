"""Render cached ocean-analysis results and stationary spatial diagnostics.

Visualization tasks use cached numerical results. No refitting is performed.
"""

from __future__ import annotations

import datetime

from project_paths import files_path_prefix as SHARED_DATA_PREFIX
from Plotting.language import set_plot_language

from Plotting.workflows import (
    plot_spectral_modes, coefficient_video, flux_video,
)
from Plotting.map_workflows import (
    plot_variables, plot_mean_year, coefficient_frames,
)
from Plotting.stationary_plots import plot_stationary_distributions
from Plotting.hybrid_stationary_plots import plot_hybrid_stationary_distributions
from Plotting.hybrid_stationary_plots import plot_hybrid_fp2d_marginal_overlay
from Plotting.functional_fit_plots import plot_functional_fits
from Plotting.fokker_planck_2d_plots import (
    plot_fp2d_stationary_comparison,
    plot_fp2d_grid_convergence,
)
from Plotting.stationary_plots import plot_stationary_spatial
from Plotting.copula_plotting import plot_copula_results


def main():
    """Configure visualization workflows and run the selected plotting task."""
    # GLOBAL FIGURE LANGUAGE — choose one: "en" or "ru".
    # plot_language = "en"
    plot_language = "ru"
    set_plot_language(plot_language)

    # Add panel captions and an observation date to geographic video frames.
    video_frames = False
    samples_per_day = 1  # 1 = daily, 24 = hourly maps/videos
    hourly_end_year = 2027  # exclusive; must match the coefficient calculation period

    first_day = 0
    last_day = 30
    # first_day = (datetime.datetime(2025, 1, 1)-datetime.datetime(2019, 1, 1)).days
    # last_day = (datetime.datetime(2026, 1, 1)-datetime.datetime(2019, 1, 1)).days
    first_hour = 0  # offset from January 1 of start_year, UTC
    last_hour = 24*90  # exclusive (first 90 days); use None for all collected coefficients

    hour_step = 1  # render every hour; 6 = every sixth hour
    video_source = "coefficients"  # coefficients / fluxes (hourly only)

    # Monochrome for stationary maps/regions and individual copula contours.
    monochrome = False
    # monochrome = True  # Black-and-white versions for printing.

    files_path_prefix = SHARED_DATA_PREFIX
    start_year = 19792026  # Select the full saved 1979-2026 period.
    end_year = start_year + 10
    if start_year == 2019:
        end_year = 2026
    elif start_year == 19792026:
        start_year = 1979
        end_year = 2026

    names = ("sensible", "latent")
    # names = ("Flux", "Pressure")

    method = "sp"
    coefficient = "B"
    # --------------------------------------------------------------------------
    # NP/SP VALIDATION: render cached Monte Carlo and ERA5 comparison tables.
    task = "coefficient_validation"
    validation_plot_mode = "auto"  # auto / synthetic / era5 / both
    validation_run_tag = "em10_v2"  # match main.py
    validation_plot_dpi = 300

    # --------------------------------------------------------------------------
    # STATIONARY SPATIAL: render cached anomalies, PDF quintiles, classes.
    # task = "stationary_spatial"   # all three plot types
    # task = "stationary_isolines"
    # task = "stationary_regions"
    # task = "stationary_classes"
    # Match the numerical settings in main.py (task="stationary_spatial").
    spatial_regions_period = (1979, 2026)
    spatial_map_date = "2026-01-01"
    spatial_density_source = "auto"
    spatial_hybrid_reference = (1979, 2026)
    spatial_chunk_days = 32
    spatial_compute_frequencies = False
    spatial_dpi = 300
    spatial_isoline_levels = None
    spatial_second_anomaly_files = None  # optional {'sensible': 'file.npy'}

    # --------------------------------------------------------------------------
    # VARIABLES: maps of fluxes, sea-surface temperature and pressure.
    # task = "variables"
    variables_date = "2026-01-01"  # None = use first_day/last_day instead
    variables_image_format = "png"  # or "png" for publication maps or webp

    # --------------------------------------------------------------------------
    # EIGENVALUES: visualize saved eigenvalue and singular-value modes.
    # task = "eigenvalues"
    spectral_names = ("Flux", "Pressure")
    n_bins = None  # Auto-detect saved spectrum size; or set the original n_bins explicitly.
    # start_year/end_year must still match the spectral calculation period.
    n_modes = 3

    # --------------------------------------------------------------------------
    # MEAN YEAR: visualize the annual climatology of a selected variable.
    # task = "mean_year"
    # mean_year_source = "Variables"
    # mean_year_name = "Pressure"
    mean_year_source = "Coefficients"  # 2D A/B/B_with_reg
    # mean_year_source = "Derived"  # C/F/FS
    # mean_year_source = "Coefficients_1d"
    mean_year_name = "B"
    mean_year_variable = "Pressure"
    mean_year_bins_1d = 144
    # Coefficients_1d uses shared method; Coefficients/Derived use names, method, n_bins_2d below.
    # mean_year_source = "Eigenvalues"
    spectral_pair = ("SST", "SST")  # only for mean_year_source="Eigenvalues"

    # --------------------------------------------------------------------------
    # TRENDS: daily spatial extrema / linear regression over complete day blocks.
    # task = "trends"
    trend_sources = ("Variables", "Coefficients", "Eigenvalues")  # optional "Derived"
    trend_variables = ("Flux", "SST", "Pressure", "sensible", "latent")
    trend_coefficient_pairs = (("Flux", "SST"), ("SST", "Pressure"),
                               ("Flux", "Pressure"), ("sensible", "latent"))
    trend_coefficients = ("A", "B")
    trend_derived_pair = ("sensible", "latent")
    trend_derived = ("C", "F")
    trend_spectral_pairs = (("Flux", "Flux"), ("Flux", "SST"), ("Flux", "Pressure"),
                            ("SST", "SST"), ("SST", "Pressure"), ("Pressure", "Pressure"))
    trend_method = "sp"
    trend_windows = (30, 365)
    trend_mode_extrema = True  # False: only leading eigenvalues / singular values
    trend_dpi = 300

    # --------------------------------------------------------------------------
    # COMPONENTS: experimental scalar spatial mixtures, two components per rank.
    # task = "components"
    components_variable = "sensible"
    components_bins = 10
    components_window_days = 1
    components_step_days = 1
    components_first_date = "2019-01-01"
    components_last_date = "2019-03-31"
    components_spatial_stride = 1
    components_plot_first_date = None
    components_plot_last_date = None
    components_plot_diffusion = True
    components_corrected_diffusion = False
    components_supported_only = False
    components_drift_limit = None
    components_diffusion_limit = None
    components_track_group = 5
    components_dpi = 200
    components_progress = True

    # --------------------------------------------------------------------------
    # COMPONENT DIAGNOSTICS: empirical histograms and densities for saved K=2 fits.
    # task = "components_diagnostics"
    components_diag_variable = "sensible"
    components_diag_bins = (10,)  # or (6, 10, 12, 15, 20) to compare all tested resolutions
    components_diag_first_date = "2019-01-01"
    components_diag_last_date = "2019-03-31"
    components_diag_dates = ("2019-01-15", "2019-02-15", "2019-03-15")
    components_diag_groups = None  # None: lower, central and upper group for each bin count
    components_diag_hist_bins = 55
    components_diag_zoom_quantiles = (0.01, 0.99)
    components_diag_kde_points = 900
    components_diag_dpi = 220
    components_diag_progress = True

    # --------------------------------------------------------------------------
    # COEFFICIENT FRAMES: render A/B/C/F/FS maps for a selected time interval.
    # task = "coefficient_frames"
    n_bins_2d = 12

    # --------------------------------------------------------------------------
    # VIDEOS: combine previously generated coefficient frames into a video.
    # task = "videos"
    fps = 1.5

    # --------------------------------------------------------------------------
    # STATIONARY: draw saved stationary densities and observed histograms.
    # task = "stationary"
    histogram_bins = 100
    histogram_chunk_days = 128
    refresh_histograms = False

    # --------------------------------------------------------------------------
    # STATIONARY HYBRID: central FP density + smoothed empirical-GPD tails.
    # New PNG/NPZ outputs; never overwrites the old stationary density.
    # task = "stationary_hybrid"
    hybrid_tail_quantile = 0.975
    hybrid_transition_quantile = 0.90
    hybrid_reference_weight = 0.70
    hybrid_reference_period = (1979, 2026)
    hybrid_sample_days = 1600
    hybrid_pixels_per_day = 160
    hybrid_refresh_samples = False
    hybrid_refresh_hybrid = False
    hybrid_show_original = True

    # --------------------------------------------------------------------------
    # COPULAS: saved rank densities, individual/combined contours, joint densities and marginals.
    # task = "copulas"
    copula_plot_dpi = 300

    # --------------------------------------------------------------------------
    # FUNCTIONAL FITS: read exactly the grouped inputs used by stationary.
    # task = "functional_fits"
    functional_method = "sp"
    functional_b_type = "simple"
    functional_quantile_bins = 260
    functional_trim_bins = 5
    functional_chunk_days = 16
    functional_spatial_block_size = 5
    functional_sample_size = 400000
    functional_refresh_grouped = False
    functional_verify_stationary = True

    # --------------------------------------------------------------------------
    # FOKKER-PLANCK 2D COMPARISON:
    # empirical joint density, stationary FP density, differences and marginals.
    # task = "fokker_planck_2d_compare"
    # task = "copula_fp2d_compare"  # compare cached common-grid masses; run main.py first
    fp2d_plot_method = "sp"
    fp2d_plot_bins = (80, 80)
    fp2d_relative_floor = 0.01
    fp2d_plot_dpi = 300

    # --------------------------------------------------------------------------
    # FOKKER-PLANCK 2D GRID CONVERGENCE:
    # compare already solved 60x60, 80x80 and 100x100 stationary results.
    # task = "fokker_planck_2d_convergence"
    fp2d_convergence_resolutions = (60, 80, 100)
    fp2d_convergence_common_resolution = 800

    # --------------------------------------------------------------------------
    # HYBRID vs 2D FP MARGINALS (new upstream task).
    # task = "hybrid_fp2d_marginal_overlay"
    overlay_stationary_file = None
    overlay_dpi = 300

    # --------------------------------------------------------------------------
    # STATIONARY FORECASTS: render existing experiment maps and metrics.
    # task = "stationary_forecasts"
    forecast_experiment = "stationary_3d_val"
    forecast_split = "val"
    forecast_lead = 3
    forecast_sample_index = 0
    forecast_methods = None  # None selects the available default models.

    # ==========================================================================
    # SHARED SETTINGS: select both years explicitly, without implicit overrides.
    if samples_per_day == 24:
        if task not in ("variables", "coefficient_frames", "videos"):
            raise ValueError("Hourly plotting supports variables, coefficient_frames and videos")
        end_year = hourly_end_year

    if task == "coefficient_validation":
        from Plotting.plot_compare import plot_coefficient_validation
        return plot_coefficient_validation(
            files_path_prefix, names, (start_year, end_year),
            mode=validation_plot_mode, run_tag=validation_run_tag,
            language=plot_language, dpi=validation_plot_dpi)
    if task in ("stationary_spatial", "stationary_isolines",
                "stationary_regions", "stationary_classes"):
        chosen = {"stationary_isolines": ("isolines",),
                  "stationary_regions": ("regions",),
                  "stationary_classes": ("classes",)}.get(
            task, ("isolines", "regions", "classes"))
        return plot_stationary_spatial(
            files_path_prefix, names, start_year, end_year,
            regions_period=spatial_regions_period, map_date=spatial_map_date,
            density_source=spatial_density_source,
            hybrid_reference=spatial_hybrid_reference,
            chunk_days=spatial_chunk_days,
            language=plot_language, dpi=spatial_dpi,
            compute_frequencies=spatial_compute_frequencies,
            isoline_levels=spatial_isoline_levels,
            second_anomaly_files=spatial_second_anomaly_files,
            figures=chosen, monochrome=monochrome, video_frames=video_frames,
        )
    if task == "stationary_forecasts":
        from Plotting.plot_forecasts import plot_stationary_forecasts
        return plot_stationary_forecasts(
            forecast_experiment, split=forecast_split, lead=forecast_lead,
            methods=forecast_methods, sample_index=forecast_sample_index,
            data_root=files_path_prefix,
        )
    if task == "variables":
        # The saved daily 1979-2026 period label is nominal; actual data length
        # determines whether January 1, 2026 is present.
        if samples_per_day == 1 and variables_date is not None:
            observation = datetime.date.fromisoformat(variables_date)
            first_day = (observation - datetime.date(start_year, 1, 1)).days
            last_day = first_day + 1
        return plot_variables(
            files_path_prefix, start_year, end_year,
            start=first_hour if samples_per_day == 24 else first_day,
            stop=last_hour if samples_per_day == 24 else last_day,
            samples_per_day=samples_per_day, step=hour_step, video_frames=video_frames,
            image_format=variables_image_format,
        )
    if task == "eigenvalues":
        return plot_spectral_modes(
            files_path_prefix, start_year, end_year,
            names=spectral_names, first_day=first_day,
            last_day=last_day, n_bins=n_bins, n_modes=n_modes, video_frames=video_frames,
        )
    if task == "trends":
        from Plotting.trend_plots import plot_trends
        return plot_trends(files_path_prefix, start_year, end_year,
                           sources=trend_sources, variables=trend_variables,
                           coefficient_pairs=trend_coefficient_pairs, coefficients=trend_coefficients,
                           derived_pair=trend_derived_pair, derived=trend_derived,
                           spectral_pairs=trend_spectral_pairs, method=trend_method,
                           n_bins_2d=n_bins_2d, mode_extrema=trend_mode_extrema,
                           windows=trend_windows, language=plot_language, dpi=trend_dpi)
    if task == "mean_year":
        identity = {}
        if mean_year_source == "Coefficients_1d":
            identity = dict(variable=mean_year_variable, method=method, n_bins_1d=mean_year_bins_1d)
        elif mean_year_source in ("Coefficients", "Derived"):
            identity = dict(pair=names, method=method, n_bins_2d=n_bins_2d)
        elif mean_year_source == "Eigenvalues":
            identity = dict(pair=spectral_pair)
        return plot_mean_year(
            files_path_prefix, mean_year_source, mean_year_name,
            start_year, end_year, video_frames=video_frames, **identity,
        )
    if task == "components":
        from Plotting.component_plots import plot_components
        return plot_components(
            files_path_prefix, start_year, end_year, variable=components_variable,
            n_bins=components_bins, window_days=components_window_days, step_days=components_step_days,
            first_date=components_first_date, last_date=components_last_date, spatial_stride=components_spatial_stride,
            plot_first_date=components_plot_first_date, plot_last_date=components_plot_last_date,
            plot_diffusion=components_plot_diffusion, corrected_diffusion=components_corrected_diffusion,
            supported_only=components_supported_only, drift_limit=components_drift_limit,
            diffusion_limit=components_diffusion_limit, track_group=components_track_group,
            language=plot_language, dpi=components_dpi, progress=components_progress, video_frames=video_frames,
        )
    if task == "components_diagnostics":
        from Plotting.component_plots import plot_component_diagnostics
        return plot_component_diagnostics(
            files_path_prefix, start_year, end_year,
            variable=components_diag_variable,
            n_bins_values=components_diag_bins,
            first_date=components_diag_first_date,
            last_date=components_diag_last_date,
            dates=components_diag_dates,
            groups=components_diag_groups,
            hist_bins=components_diag_hist_bins,
            zoom_quantiles=components_diag_zoom_quantiles,
            kde_points=components_diag_kde_points,
            dpi=components_diag_dpi,
            progress=components_diag_progress,
        )
    if task == "coefficient_frames":
        return coefficient_frames(
            files_path_prefix, names, n_bins_2d, method,
            coefficient, start=first_hour if samples_per_day == 24 else first_day,
            stop=last_hour if samples_per_day == 24 else last_day,
            step=hour_step if samples_per_day == 24 else 1, video_frames=video_frames,
            samples_per_day=samples_per_day, start_year=start_year, end_year=end_year,
        )
    if task == "videos":
        if samples_per_day == 24 and video_source == "fluxes":
            return flux_video(files_path_prefix, start_year, end_year, fps=fps,
                              start=first_hour, stop=last_hour, step=hour_step,
                              video_frames=video_frames)
        if video_source != "coefficients":
            raise ValueError("Use video_source='coefficients' or hourly 'fluxes'")
        return coefficient_video(
            files_path_prefix, names, method, coefficient, fps=fps, video_frames=video_frames,
            samples_per_day=samples_per_day, start_year=start_year, end_year=end_year,
            n_bins_2d=n_bins_2d, start=first_hour if samples_per_day == 24 else None,
            stop=last_hour if samples_per_day == 24 else None,
            step=hour_step if samples_per_day == 24 else None,
        )
    if task == "stationary":
        return plot_stationary_distributions(
            files_path_prefix, names, start_year, end_year,
            histogram_bins=histogram_bins,
            histogram_chunk_days=histogram_chunk_days,
            refresh_histograms=refresh_histograms,
        )
    if task == "stationary_hybrid":
        return plot_hybrid_stationary_distributions(
            files_path_prefix, names, start_year, end_year,
            histogram_bins=histogram_bins,
            histogram_chunk_days=histogram_chunk_days,
            refresh_histograms=refresh_histograms,
            tail_quantile=hybrid_tail_quantile,
            transition_quantile=hybrid_transition_quantile,
            reference_weight=hybrid_reference_weight,
            reference_period=hybrid_reference_period,
            sample_days=hybrid_sample_days,
            pixels_per_day=hybrid_pixels_per_day,
            refresh_samples=hybrid_refresh_samples,
            refresh_hybrid=hybrid_refresh_hybrid,
            show_original=hybrid_show_original,
        )
    if task == "copulas":
        return plot_copula_results(
            files_path_prefix, names, start_year, end_year,
            language=plot_language, dpi=copula_plot_dpi, monochrome=monochrome,
        )
    if task == "functional_fits":
        return plot_functional_fits(
            files_path_prefix, start_year, end_year,
            names=names, method=functional_method, b_type=functional_b_type,
            quantile_bins=functional_quantile_bins,
            trim_bins=functional_trim_bins,
            chunk_days=functional_chunk_days,
            spatial_block_size=functional_spatial_block_size,
            sample_size=functional_sample_size,
            refresh_grouped=functional_refresh_grouped,
            verify_stationary=functional_verify_stationary,
        )
    if task == "copula_fp2d_compare":
        from Plotting.fokker_planck_2d_plots import plot_fp2d_copula_comparison
        return plot_fp2d_copula_comparison(
            files_path_prefix, start_year, end_year, names=names,
            method=fp2d_plot_method, bins=fp2d_plot_bins,
            language=plot_language, dpi=fp2d_plot_dpi, monochrome=monochrome,
            histogram_bins=histogram_bins, histogram_chunk_days=histogram_chunk_days,
            refresh_histograms=refresh_histograms,
            hybrid_options={
                "tail_quantile": hybrid_tail_quantile,
                "transition_quantile": hybrid_transition_quantile,
                "reference_weight": hybrid_reference_weight,
                "reference_period": hybrid_reference_period,
                "sample_days": hybrid_sample_days,
                "pixels_per_day": hybrid_pixels_per_day,
                "refresh_samples": hybrid_refresh_samples,
                "refresh_hybrid": hybrid_refresh_hybrid,
            },
        )
    if task == "fokker_planck_2d_compare":
        return plot_fp2d_stationary_comparison(
            files_path_prefix, start_year, end_year,
            names=names, method=fp2d_plot_method, bins=fp2d_plot_bins,
            relative_floor=fp2d_relative_floor, dpi=fp2d_plot_dpi,
        )
    if task == "fokker_planck_2d_convergence":
        return plot_fp2d_grid_convergence(
            files_path_prefix, start_year, end_year,
            names=names, method=fp2d_plot_method,
            resolutions=fp2d_convergence_resolutions,
            common_resolution=fp2d_convergence_common_resolution,
            dpi=fp2d_plot_dpi,
        )
    if task == "hybrid_fp2d_marginal_overlay":
        return plot_hybrid_fp2d_marginal_overlay(
            files_path_prefix, start_year, end_year,
            names=names, method=fp2d_plot_method, bins=fp2d_plot_bins,
            stationary_file=overlay_stationary_file,
            histogram_bins=histogram_bins,
            histogram_chunk_days=histogram_chunk_days,
            refresh_histograms=refresh_histograms,
            tail_quantile=hybrid_tail_quantile,
            transition_quantile=hybrid_transition_quantile,
            reference_weight=hybrid_reference_weight,
            reference_period=hybrid_reference_period,
            sample_days=hybrid_sample_days,
            pixels_per_day=hybrid_pixels_per_day,
            refresh_samples=hybrid_refresh_samples,
            dpi=overlay_dpi,
        )
    raise ValueError(f"Unsupported plotting task: {task}")


if __name__ == "__main__":
    main()
