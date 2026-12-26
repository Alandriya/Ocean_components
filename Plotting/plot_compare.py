"""Compare coefficient estimation methods, quantile resolutions and representative spatial points."""

import datetime
import math
import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import tqdm
import seaborn as sns
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

from Plotting.video import get_continuous_cmap


def plot_Kor_Bel_histograms(files_path_prefix: str,
                            time_start: int,
                            time_end: int,
                            data_raw: np.ndarray,
                            data_quantiles: np.ndarray,
                            flux_type: str,
                            point: tuple,
                            ):
    """Plot Kor Bel histograms for the plot compare workflow."""
    date_start = datetime.datetime(2019, 1, 1, 0, 0) + datetime.timedelta(days=time_start)
    date_end = datetime.datetime(2019, 1, 1, 0, 0) + datetime.timedelta(days=time_end)
    fig, axs = plt.subplots(figsize=(15, 15))
    # fig.suptitle(
        # f"{flux_type} data at ({point[0]}, {point[1]}): {date_start.strftime('%d.%m.%Y')}-{date_end.strftime('%d.%m.%Y')}",
        # fontsize=26, fontweight='bold')
    plt.hist(data_raw, bins=50, alpha=0.5, label="raw", density=True, color='b')
    plt.hist(data_quantiles, bins=10, alpha=0.5, label="quantiles", density=True, color='r')
    plt.legend(loc='upper right')
    fig.savefig(files_path_prefix + f'Components/{flux_type}/data_compare_hist_point({point[0]}, {point[1]}).png')
    plt.close(fig)
    return


def plot_typical_points_difference(files_path_prefix: str,
                                   mask: np.ndarray,
                                   time_start: int,
                                   time_end: int,
                                   flux_type: str,
                                   coeff_type: str,
                                   height: int = 100,
                                   width: int = 100,  *, video_frames=False):
    """Plot typical points difference for the plot compare workflow."""
    mask_map = np.array(mask, dtype=float).reshape((height, width))
    mask_map[mask_map == 0] = np.nan
    mask_map[mask_map == 1] = 0
    fig, axs = plt.subplots(figsize=(15, 15))

    # cmap = matplotlib.colors.ListedColormap(['green', 'white', 'red'])
    # norm = matplotlib.colors.BoundaryNorm([0, 1, 2, 3], cmap.N)

    points = [(15, 160), (15, 60), (40, 10), (40, 60), (45, 90), (40, 120), (40, 150), (60, 90), (60, 120), (60, 150),
              (90, 40), (90, 60), (90, 90), (90, 120), (90, 150), (110, 40), (110, 60), (110, 90), (110, 120),
              (110, 10), (130, 20), (150, 10), (130, 40), (130, 60), (130, 90), (130, 120), (150, 90), (150, 120)]

    for point in points:
        difference = np.load(
            files_path_prefix + f'Components/{flux_type}/difference/point_({point[0]}, {point[1]})-{coeff_type}.npy')
        mask_map[point[0] - 3:point[0] + 3, point[1] - 3: point[1] + 3] = np.mean(np.abs(difference))

    date_start = datetime.datetime(2019, 1, 1, 0, 0) + datetime.timedelta(days=time_start)
    date_end = datetime.datetime(2019, 1, 1, 0, 0) + datetime.timedelta(days=time_end)
    if video_frames:
        axs.set_title(f"{coeff_type} — {flux_type}: absolute difference")
        fig.suptitle(f"{date_start:%d.%m.%Y} – {date_end:%d.%m.%Y}", fontsize=20)

    cmap = get_continuous_cmap(['#ffffff', '#ff0000'], [0, 1])
    cmap.set_bad('darkgreen', 1.0)
    axs.imshow(mask_map, interpolation='none', cmap=cmap)
    fig.savefig(files_path_prefix + f'Components/{flux_type}/{coeff_type}-difference_points.png')
    plt.close(fig)
    return


def plot_difference_1d_synthetic(files_path_prefix: str,
                                 point: tuple,
                                 n_components: int = 3,
                                 time_start: int = 0,
                                 time_end: int = 98,
                                 coeff_type: str = 'A'):
    """
    Plots 1d difference in point for synthetic data coefficients estimates and real coefficient for time steps in
    (time_start, time_end) for both Korolev and Belyaev methods for coeff_type
    :param files_path_prefix: path to the working directory
    :param point: tuple with point coordinates
    :param n_components: amount of components for EM
    :param time_start: int counter of start day
    :param time_end: int counter of end day
    :param coeff_type: 'A' or 'B' or 'F'
    :return:
    """
    if not os.path.exists(files_path_prefix + f'Synthetic/Plots/Difference'):
        os.mkdir(files_path_prefix + f'Synthetic/Plots/Difference')

    Bel = np.load(files_path_prefix + f'Synthetic/Bel/points/point_({point[0]}, {point[1]})-{coeff_type}.npy')[
          time_start:time_end]
    Kor = np.load(files_path_prefix + f'Synthetic/Kor/points/point_({point[0]}, {point[1]})-{coeff_type}.npy')[
          time_start:time_end]
    Kor = np.nan_to_num(Kor)

    if coeff_type == 'A':
        a = np.load(f'{files_path_prefix}/Synthetic/A_full.npy')
        real = a[time_start:time_end, point[0], point[1]]
    else:
        b = np.load(f'{files_path_prefix}/Synthetic/B_full.npy')
        real = b[time_start:time_end, point[0], point[1]]
        real = np.sqrt(np.abs(real))

    rmse_Bel = math.sqrt(sum((Bel - real) ** 2))
    rmse_Kor = math.sqrt(sum((Kor - real) ** 2))

    fig, axs = plt.subplots(1, 1, figsize=(20, 10))
    # fig.suptitle(f'{coeff_type} coeff at point ({point[0]}, {point[1]}), n_components = {n_components}'
    #              f'\n RMSE Pointwise = {rmse_Bel:.2f}'
    #              f'\n RMSE ML = {rmse_Kor: .2f}',
    #              fontsize=20, fontweight='bold')
    print(f' {coeff_type} point ({point[0]}, {point[1]}) \n RMSE Pointwise = {rmse_Bel:.2f} \n RMSE ML = {rmse_Kor: .2f} \n')
    # fig.suptitle(f'{str.lower(coeff_type)}[{point[0]}, {point[1]}]', fontsize=30, fontweight='bold')

    plt.xlabel('Time', fontsize=26)
    plt.ylabel('Value', fontsize=26)
    axs.plot(Bel, c='b', label='NP')
    axs.plot(Kor, c='g', label='P')
    axs.plot(real, linestyle=(0, (5, 5)), c='r', label='Real')
    axs.legend(fontsize="26")
    fig.tight_layout()

    fig.savefig(
        files_path_prefix + f'Synthetic/Plots/Difference/{coeff_type}_difference_point_({point[0]}, {point[1]})-{coeff_type}.png')
    plt.close(fig)
    return


def plot_difference_1d(files_path_prefix: str,
                       point: tuple,
                       n_components: int = 3,
                       time_start: int = 0,
                       time_end: int = 98,
                       coeff_type: str = 'A',
                       flux_type: str = None,
                       start_index: int = 0):
    """
    Plots 1d difference in point for real data coefficients estimates for time steps in (time_start, time_end) with
    offset start_index for both Korolev and Belyaev methods for coeff_type
    :param files_path_prefix: path to the working directory
    :param point: tuple with point coordinates
    :param n_components: amount of components for EM
    :param time_start: int counter of start day
    :param time_end: int counter of end day
    :param coeff_type: 'A' or 'B' or 'F'
    :param flux_type: 'sensible' or 'latent'
    :param start_index: offset index when saving plots
    :return:
    """
    Bel = np.load(files_path_prefix + f'Synthetic/Bel/point_({point[0]}, {point[1]})-{coeff_type}.npy')[
          time_start:time_end]
    Kor = np.load(files_path_prefix + f'Components/{flux_type}/{coeff_type}_map.npy')[time_start:time_end, point[0],
          point[1]]
    Kor = np.nan_to_num(Kor)

    date_start = datetime.datetime(1979, 1, 1, 0, 0) + datetime.timedelta(days=time_start + start_index)
    date_end = datetime.datetime(1979, 1, 1, 0, 0) + datetime.timedelta(days=time_end + start_index)
    fig, axs = plt.subplots(1, 1, figsize=(20, 10))
    # fig.suptitle(f'{coeff_type} coeff at point ({point[0]}, {point[1]}), n_components = {n_components}'
                 # f'\n {date_start.strftime("%Y-%m-%d")} - {date_end.strftime("%Y-%m-%d")}')
    axs.xaxis.set_minor_locator(mdates.MonthLocator())
    axs.xaxis.set_major_formatter(mdates.ConciseDateFormatter(axs.xaxis.get_major_locator()))

    days = [date_start + datetime.timedelta(days=t) for t in range(time_end - time_start)]
    axs.plot(days, Bel, c='b', label='Pointwise')
    axs.plot(days, Kor, c='g', label='EM')
    axs.legend()
    fig.tight_layout()
    if not os.path.exists(files_path_prefix + f'Components/{flux_type}/plots'):
        os.mkdir(files_path_prefix + f'Components/{flux_type}/plots')
    fig.savefig(
        files_path_prefix + f'Components/{flux_type}/plots/difference_point_({point[0]}, {point[1]})-{coeff_type}.png')
    plt.close(fig)
    return


def plot_synthetic_flux(files_path_prefix: str,
                        flux: np.array,
                        time_start: int,
                        time_end: int,
                        a_array: np.ndarray = None,
                        b_array: np.ndarray = None, *, video_frames=False):
    """
    Plots 3 maps for synthetic flux X, A and B coefficients for erery time step in (time_start, time_end)
    :param files_path_prefix: path to the working directory
    :param flux: np.array with generated flux data with shape [time_steps, height, width]
    :param time_start: int counter of start day
    :param time_end: int counter of end day
    :param a_array: np.array with generated A coefficient data with shape [time_steps, height, width]
    :param b_array: np.array with generated B coefficient data with shape [time_steps, height, width]
    :return:
    """
    if not os.path.exists(files_path_prefix + 'Synthetic/Plots'):
        os.mkdir(files_path_prefix + 'Synthetic/Plots')
    if not os.path.exists(files_path_prefix + 'Synthetic/Plots/Flux'):
        os.mkdir(files_path_prefix + 'Synthetic/Plots/Flux')

    if a_array is None or b_array is None:
        fig, axs = plt.subplots(1, 1, figsize=(10, 10))
        img = None
        flux_max = np.nanmax(flux)
        flux_min = np.nanmin(flux)
        # cmap = plt.get_cmap('Reds')
        cmap = get_continuous_cmap(['#000080', '#ffffff', '#ff0000'],
                                   [0, (1.0 - flux_min) / (flux_max - flux_min), 1])
        cmap.set_bad('darkgreen', 1.0)
        divider = make_axes_locatable(axs)
        cax = divider.append_axes('right', size='5%', pad=0.3)

        for t in tqdm.tqdm(range(time_start, time_end)):
            if video_frames:
                axs.set_title("Synthetic field X")
                fig.suptitle(f"t = {t}", fontsize=20)
            if img is None:
                img = axs.imshow(flux[t],
                                 interpolation='none',
                                 cmap=cmap,
                                 vmin=flux_min,
                                 vmax=flux_max)
            else:
                img.set_data(flux[t])

            fig.colorbar(img, cax=cax, orientation='vertical')
            fig.savefig(files_path_prefix + f'Synthetic/Plots/Flux/Flux_{t:05d}.png')
    else:
        fig, axs = plt.subplots(1, 3, figsize=(15, 5))
        img_flux, img_a, img_b = None, None, None
        if video_frames:
            axs[0].set_title(f'X', fontsize=20)
        if video_frames:
            axs[1].set_title(f'a', fontsize=20)
        if video_frames:
            axs[2].set_title(f'b', fontsize=20)

        flux_max = np.nanmax(flux)
        flux_min = np.nanmin(flux)
        cmap_flux = get_continuous_cmap(['#000080', '#ffffff', '#ff0000'],
                                        [0, (1.0 - flux_min) / (flux_max - flux_min), 1])
        cmap_flux.set_bad('darkgreen', 1.0)
        divider = make_axes_locatable(axs[0])
        cax_flux = divider.append_axes('right', size='5%', pad=0.3)

        a_max = np.nanmax(a_array)
        a_min = np.nanmin(a_array)
        cmap_a = get_continuous_cmap(['#000080', '#ffffff', '#ff0000'], [0, (1.0 - a_min) / (a_max - a_min), 1])
        cmap_a.set_bad('darkgreen', 1.0)
        divider = make_axes_locatable(axs[1])
        cax_a = divider.append_axes('right', size='5%', pad=0.3)

        b_max = np.nanmax(b_array)
        b_min = np.nanmin(b_array)
        cmap_b = get_continuous_cmap(['#000080', '#ffffff', '#ff0000'], [0, (1.0 - b_min) / (b_max - b_min), 1])
        cmap_b.set_bad('darkgreen', 1.0)
        divider = make_axes_locatable(axs[2])
        cax_b = divider.append_axes('right', size='5%', pad=0.3)

        for t in tqdm.tqdm(range(time_start, time_end)):
            # fig.suptitle(f'Synthetic data, t = {t}', fontsize=30)
            if video_frames:
                fig.suptitle(f"t = {t}", fontsize=20)
            if img_flux is None:
                img_flux = axs[0].imshow(flux[t],
                                         interpolation='none',
                                         cmap=cmap_flux)
                img_a = axs[1].imshow(a_array[t],
                                      interpolation='none',
                                      cmap=cmap_flux)
                img_b = axs[2].imshow(b_array[t],
                                      interpolation='none',
                                      cmap=cmap_flux)
            else:
                img_flux.set_data(flux[t])
                img_a.set_data(a_array[t])
                img_b.set_data(b_array[t])

            fig.colorbar(img_flux, cax=cax_flux, orientation='vertical')
            fig.colorbar(img_a, cax=cax_a, orientation='vertical')
            fig.colorbar(img_b, cax=cax_b, orientation='vertical')
            fig.tight_layout()
            fig.savefig(files_path_prefix + f'Synthetic/Plots/Flux/Flux_composite_{t:05d}.png')
    return


# def plot_methods_compare_synthetic(files_path_prefix: str,
#                          time_start: int,
#                          time_end: int,
#                          coeff_array: np.array,
#                          coeff_type: str,):
#     if not os.path.exists(files_path_prefix + f'Synthetic/Plots/{coeff_type}'):
#         os.mkdir(files_path_prefix + f'Synthetic/Plots/{coeff_type}')
#
#     fig, axs = plt.subplots(2, 2, figsize=(20, 20))
#     img = [None for _ in range(4)]
#
#     coeff_max = np.nanmax(coeff_array)
#     coeff_min = np.nanmin(coeff_array)
#
#
#     cax = list()
#     for i in range(4):
#         divider = make_axes_locatable(axs[i // 2][i % 2])
#         cax.append(divider.append_axes('right', size='5%', pad=0.3))
#
#     if not os.path.exists(files_path_prefix + f'Synthetic/coeff_Kor/Components/{coeff_type}_map.npy'):
#         raise FileNotFoundError('No Korolev map!')
#     else:
#
#         coeff_Kor = np.load(files_path_prefix + f'Synthetic/coeff_Kor/Components/{coeff_type}_map.npy')
#         height, width = coeff_Kor.shape[1], coeff_Kor.shape[2]
#
#     coeff_max = np.nanmax((coeff_max, np.nanmax(coeff_Kor)))
#     coeff_min = np.nanmin((coeff_min, np.nanmin(coeff_Kor)))
#
#     for t in tqdm.tqdm(range(time_start + 1, time_end)):
#         coeff_string = f'{coeff_type}_{t}.npy'
#         if not os.path.exists(files_path_prefix + f'Synthetic/coeff_Bel/{coeff_string}'):
#             raise FileNotFoundError(f'No Belyaev map step {t}!')
#         else:
#             coeff_Bel = np.load(files_path_prefix + f'Synthetic/coeff_Bel/{coeff_string}')
#
#         fig.suptitle(f'{coeff_type}\n day {t}', fontsize=30)
#
#         diff_Bel = coeff_Bel - coeff_array[t]
#         rmse_Bel = math.sqrt(sum(diff_Bel.flatten() ** 2))
#
#         coeff_Kor[t] = np.nan_to_num(coeff_Kor[t])
#         diff_Kor = coeff_Kor[t] - coeff_array[t]
#         rmse_Kor = math.sqrt(sum(diff_Kor.flatten() ** 2))
#
#         coeff_max = np.nanmax((coeff_max, np.nanmax(coeff_Bel)))
#         coeff_min = np.nanmin((coeff_min, np.nanmin(coeff_Bel)))
#
#         cmap = plt.get_cmap('Reds')
#
#         for i in range(4):
#             if i == 0:
#                 axs[i // 2][i % 2].set_title(f'Pointwise, rmse = {rmse_Bel:.1f}', fontsize=20)
#             elif i == 1 or i == 3:
#                 axs[i // 2][i % 2].set_title(f'Real', fontsize=20)
#             elif i == 2:
#                 axs[i // 2][i % 2].set_title(f'EM, rmse = {rmse_Kor:.1f}', fontsize=20)
#
#         for i in [1, 3]:
#             if img[i] is None:
#                 img[i] = axs[i // 2][i % 2].imshow(coeff_array[t],
#                                                    interpolation='none',
#                                                    cmap=cmap)
#             else:
#                 img[i].set_data(coeff_array[t])
#
#         if img[0] is None:
#             img[0] = axs[0][0].imshow(coeff_Bel,
#                                       interpolation='none',
#                                       cmap=cmap,
#                                       vmin=coeff_min,
#                                       vmax=coeff_max)
#         else:
#             img[0].set_data(coeff_Bel)
#
#         if img[2] is None:
#             img[2] = axs[1][0].imshow(coeff_Kor[t],
#                                       interpolation='none',
#                                       cmap=cmap,
#                                       vmin=coeff_min,
#                                       vmax=coeff_max)
#         else:
#             img[2].set_data(coeff_Kor[t])
#
#         for i in range(4):
#             fig.colorbar(img[i], cax=cax[i], orientation='vertical')
#
#         fig.savefig(files_path_prefix + f'Synthetic/Plots/{coeff_type}/{t}.png')


def plot_methods_compare(files_path_prefix: str,
                         coeff_Bel: np.ndarray,
                         coeff_Kor: np.ndarray,
                         flux_type: str,
                         coeff_type: str,
                         start_index: int = 0, *, video_frames=False):
    """
    Plots maps for real data coefficients estimates with offset start_index
    for both Korolev and Belyaev methods for coeff_type
    :param files_path_prefix: path to the working directory
    :param coeff_Bel: calculated map-type coefficient
    :param coeff_Kor: calculated map-type coefficient
    :param flux_type: 'sensible' or 'latent' or 'pressure'
    :param coeff_type: 'A' or 'B' or 'F'
    :param start_index: offset index when saving plots
    :return:
    """

    fig, axs = plt.subplots(1, 2, figsize=(15, 8))
    img = [None for _ in range(2)]

    cax = list()
    for i in range(2):
        divider = make_axes_locatable(axs[i])
        cax.append(divider.append_axes('right', size='5%', pad=0.3))

    coeff_max = max(np.nanmax(coeff_Kor), np.nanmax(coeff_Kor))
    coeff_min = min(np.nanmin(coeff_Kor), np.nanmin(coeff_Bel))

    # fig.suptitle(f'{coeff_type} {flux_type}\n day {start_index}', fontsize=30)

    # coeff_Bel[coeff_Bel == 0] = np.nan
    if coeff_type == 'B':
        cmap = get_continuous_cmap(['#ffffff', '#ff0000'],
                                   [0, 1])
    else:
        cmap = get_continuous_cmap(['#000080', '#ffffff', '#ff0000'],
                                   [0, (1.0 - coeff_min) / (coeff_max - coeff_min), 1])

    cmap.set_bad('darkgreen', 1.0)

    img[0] = axs[0].imshow(coeff_Bel,
                           interpolation='none',
                           cmap=cmap,
                           vmin=coeff_min,
                           vmax=coeff_max)


    img[1] = axs[1].imshow(coeff_Kor,
                           interpolation='none',
                           cmap=cmap,
                           vmin=coeff_min,
                           vmax=coeff_max)

    if video_frames:
        axs[0].set_title(f'Непараметрический метод', fontsize=16)
    if video_frames:
        axs[1].set_title(f'Полупараметрический метод', fontsize=16)
    for i in range(2):
        fig.colorbar(img[i], cax=cax[i], orientation='vertical')
    fig.tight_layout()
    fig.savefig(files_path_prefix + f'videos/Compare/{coeff_type}_{flux_type}_{start_index}.png')
    return


def plot_synthetic_difference_compare(files_path_prefix: str,
                                      time_start: int,
                                      time_end: int,
                                      coeff_array: np.array,
                                      coeff_type: str, *, video_frames=False):
    """
    Plots 3 maps: 2 for absolute difference with real synthetic data for coefficients estimates for time steps in
    (time_start, time_end) for both Korolev and Belyaev methods for coeff_type and 1 for the absolute difference between
    the two methods
    :param files_path_prefix: path to the working directory
    :param time_start: int counter of start day
    :param time_end: int counter of end day
    :param coeff_array: array with real coeff data
    :param coeff_type: 'A' or 'B' or 'F'
    :return:
    """
    if not os.path.exists(files_path_prefix + f'Synthetic/Plots/{coeff_type}'):
        os.mkdir(files_path_prefix + f'Synthetic/Plots/{coeff_type}')

    height, width = coeff_array.shape[1], coeff_array.shape[2]

    coeff_max = np.nanmax(coeff_array)
    coeff_min = np.nanmin(coeff_array)

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    img = [None for _ in range(3)]

    cax = list()
    for i in range(3):
        divider = make_axes_locatable(axs[i])
        cax.append(divider.append_axes('right', size='5%', pad=0.3))

    if not os.path.exists(files_path_prefix + f'Synthetic/coeff_Kor/Components/{coeff_type}_map.npy'):
        coeff_Kor = np.zeros((time_end - time_start - 1, height, width))
    else:
        coeff_Kor = np.load(files_path_prefix + f'Synthetic/coeff_Kor/Components/{coeff_type}_map.npy')

    coeff_max = np.nanmax((coeff_max, np.nanmax(coeff_Kor)))
    coeff_min = np.nanmin((coeff_min, np.nanmin(coeff_Kor)))
    for t in tqdm.tqdm(range(time_start + 1, time_end)):
        coeff_string = f'{coeff_type}_{t}.npy'
        if not os.path.exists(files_path_prefix + f'Synthetic/coeff_Bel/{coeff_string}'):
            coeff_Bel = np.zeros((height, width))
        else:
            coeff_Bel = np.load(files_path_prefix + f'Synthetic/coeff_Bel/{coeff_string}')

        if video_frames:
            fig.suptitle(f"t = {t}", fontsize=20)

        diff_Bel = coeff_Bel - coeff_array[t]
        rmse_Bel = math.sqrt(sum(diff_Bel.flatten() ** 2))

        coeff_Kor[t] = np.nan_to_num(coeff_Kor[t])
        diff_Kor = coeff_Kor[t] - coeff_array[t]
        rmse_Kor = math.sqrt(sum(diff_Kor.flatten() ** 2))

        difference = coeff_Kor[t] - coeff_Bel
        rmse_diff = math.sqrt(sum(difference.flatten() ** 2))

        coeff_max = np.nanmax((coeff_max, np.nanmax(coeff_Bel)))
        coeff_min = np.nanmin((coeff_min, np.nanmin(coeff_Bel)))

        cmap = plt.get_cmap('Reds')
        if video_frames:
            axs[0].set_title(f'|Real - Pointwise|, rmse_pointwise = {rmse_Bel:.1f}', fontsize=15)
        if video_frames:
            axs[1].set_title(f'|Real - EM|, rmse_EM = {rmse_Kor:.1f}', fontsize=15)
        if video_frames:
            axs[2].set_title(f'|Pointwise - EM|, rmse_difference= {rmse_diff:.1f}', fontsize=15)

        if img[0] is None:
            img[0] = axs[0].imshow(np.abs(coeff_array[t] - coeff_Bel),
                                   interpolation='none',
                                   cmap=cmap)
        else:
            img[0].set_data(np.abs(coeff_array[t] - coeff_Bel))

        if img[1] is None:
            img[1] = axs[1].imshow(np.abs(coeff_array[t] - coeff_Kor[t]),
                                   interpolation='none',
                                   cmap=cmap)
        else:
            img[1].set_data(np.abs(coeff_array[t] - coeff_Kor[t]))

        if img[2] is None:
            img[2] = axs[2].imshow(np.abs(coeff_Bel - coeff_Kor[t]),
                                   interpolation='none',
                                   cmap=cmap)
        else:
            img[2].set_data(np.abs(coeff_Bel - coeff_Kor[t]))

        for i in range(3):
            fig.colorbar(img[i], cax=cax[i], orientation='vertical')

        fig.tight_layout()
        fig.savefig(files_path_prefix + f'Synthetic/Plots/{coeff_type}/difference_{t}.png')
    return

def plot_quantiles_amount_compare(files_path_prefix:str,
                                  coeff_type: str,
                                  quantiles: np.array,
                                  list_types: list):
    """Plot quantiles amount compare for the plot compare workflow."""
    if not os.path.exists(files_path_prefix + f'Synthetic/Plots'):
        os.mkdir(files_path_prefix + f'Synthetic/Plots')
    if not os.path.exists(files_path_prefix + f'Synthetic/Plots/Quantiles'):
        os.mkdir(files_path_prefix + f'Synthetic/Plots/Quantiles')
    sns.set_style("whitegrid")
    fig, axs = plt.subplots(1, 1, figsize=(10, 5))
    # print(f' {coeff_type} RMSE\n')
    # fig.suptitle(f'{coeff_type} RMSE', fontsize=20, fontweight='bold')

    # plt.xlabel('Quantiles amount', fontsize=14)
    plt.xlabel('Количество квантилей', fontsize=14)
    plt.ylabel('RMSE', fontsize=14)
    Bel = np.load(files_path_prefix + 'Synthetic/' + f'rmse_{coeff_type}_bel.npy')
    Kor = np.load(files_path_prefix + 'Synthetic/' + f'rmse_{coeff_type}_kor.npy')
    if 'Bel' in list_types:
        axs.plot(quantiles, Bel, '-o', c='b', label='NP')
    if 'Kor' in list_types:
        axs.plot(quantiles, Kor, '-o', c='r', label='SP')
    x_label_list = quantiles
    xticks = quantiles
    axs.set_xticks(xticks)
    axs.set_xticklabels(x_label_list)
    axs.legend(fontsize="16")
    fig.tight_layout()

    fig.savefig(
        files_path_prefix + f'Synthetic/Plots/Quantiles/{coeff_type}_{list_types}.png')
    plt.close(fig)
    return


def plot_map_compare(files_path_prefix: str,
                     time_start: int,
                     time_end: int,
                     flux_type: str,
                     coeff_type: str,
                     radius: int,
                     start_pic_num: int = 0, *, video_frames=False):
    """Plot map compare for the plot compare workflow."""
    fig, axs = plt.subplots(1, 2, figsize=(20, 10))
    img_values, img_difference = None, None

    data_array = np.load(files_path_prefix + f'Components/{flux_type}/{coeff_type}_{time_start}-{time_end}_Sum.npy')
    # diff_array = np.load(files_path_prefix + f'Components/{flux_type}/{coeff_type}_{time_start}-{time_end}_difference.npy')
    # data_array *= 2

    if video_frames:
        axs[0].set_title(f'{coeff_type} coeff Kor - {flux_type}', fontsize=20)
    divider = make_axes_locatable(axs[0])
    cax_values = divider.append_axes('right', size='5%', pad=0.3)

    if video_frames:
        axs[1].set_title(f'Bel-Kor difference', fontsize=20)
    divider = make_axes_locatable(axs[1])
    cax_difference = divider.append_axes('right', size='5%', pad=0.3)

    coeff_min = np.nanmin(data_array)
    coeff_max = np.nanmax(data_array)
    # print(coeff_min)
    # print(coeff_max)

    # diff_min = np.nanmin(diff_array)
    # diff_max = np.nanmax(diff_array)

    if coeff_type == 'A':
        cmap = get_continuous_cmap(['#000080', '#ffffff', '#ff0000'],
                                   [0, (1.0 - coeff_min) / (coeff_max - coeff_min), 1])
        cmap.set_bad('darkgreen', 1.0)
        # cmap_diff = get_continuous_cmap(['#000080', '#ffffff', '#ff0000'], [0, (1.0 - diff_min) / (diff_max - diff_min), 1])
        # cmap_diff.set_bad('darkgreen', 1.0)
    else:
        cmap = get_continuous_cmap(['#ffffff', '#ff0000'], [0, 1])
        cmap.set_bad('darkgreen', 1.0)
        # cmap_diff = get_continuous_cmap(['#000080', '#ffffff', '#ff0000'], [0, (1.0 - diff_min) / (diff_max - diff_min), 1])
        # cmap_diff.set_bad('darkgreen', 1.0)

    pic_num = start_pic_num
    for t in tqdm.tqdm(range(time_start, time_end - 1)):
        date = datetime.datetime(2019, 1, 1, 0, 0) + datetime.timedelta(days=start_pic_num + (t - time_start))
        if video_frames:
            fig.suptitle(date.strftime("%d.%m.%Y"), fontsize=20)

        if flux_type == 'sensible':
            a_arr = np.load(files_path_prefix + f'Coeff_data/{t}_A_sens.npy')
        else:
            a_arr = np.load(files_path_prefix + f'Coeff_data/{t}_A_lat.npy')

        if flux_type == 'sensible':
            b_arr = np.load(files_path_prefix + f'Coeff_data/{t}_B.npy')[0]
        else:
            b_arr = np.load(files_path_prefix + f'Coeff_data/{t}_B.npy')[3]

        if coeff_type == 'A':
            Bel_arr = a_arr
        else:
            Bel_arr = b_arr

        if img_values is None:
            img_values = axs[0].imshow(data_array[t],
                                       interpolation='none',
                                       cmap=cmap,
                                       vmin=coeff_min,
                                       vmax=coeff_max)
        else:
            img_values.set_data(data_array[t])

        fig.colorbar(img_values, cax=cax_values, orientation='vertical')

        diff_array = Bel_arr - data_array[t]
        diff_min = np.nanmin(diff_array)
        diff_max = np.nanmax(diff_array)
        cmap_diff = get_continuous_cmap(['#000080', '#ffffff', '#ff0000'],
                                        [0, (1.0 - diff_min) / (diff_max - diff_min), 1])
        cmap_diff.set_bad('darkgreen', 1.0)

        if img_difference is None:
            img_difference = axs[1].imshow(diff_array,
                                           interpolation='none',
                                           cmap=cmap_diff,
                                           vmin=diff_min,
                                           vmax=diff_max)
        else:
            img_difference.set_data(diff_array)

        fig.colorbar(img_difference, cax=cax_difference, orientation='vertical')
        fig.savefig(files_path_prefix + f'Components/plots/{coeff_type}_{flux_type}/{pic_num:05d}.png')
        pic_num += 1
    return


def plot_coefficient_validation(files_path_prefix, names, period, *,
                                mode="auto", run_tag="em10_v2", language="en", dpi=300):
    """Render compact estimator validation figures without refitting estimates.

    files_path_prefix, names, period and run_tag identify numerical results.
    mode selects auto/synthetic/era5/both; language is en or ru and dpi sets
    output resolution. Returns a list of saved paths.
    """
    import csv
    from pathlib import Path

    from Plotting.paths import plot_path
    from Plotting.language import plot_language_context

    if mode not in ("auto", "synthetic", "era5", "both"):
        raise ValueError("Invalid validation plot mode")
    source = (Path(files_path_prefix) / "Functional" / "Diagnostics" / "coefficient_validation" /
              f"{names[0]}-{names[1]}" / f"{period[0]}-{period[1]}" / run_tag)
    parts = ("Diagnostics", "coefficient_validation", f"{names[0]}-{names[1]}",
             f"{period[0]}-{period[1]}", run_tag)
    paths = []

    def read_rows(path):
        """Load a summary CSV at path, ordered by the quantile resolution."""
        with path.open(encoding="utf-8", newline="") as handle:
            return sorted(list(csv.DictReader(handle)), key=lambda row: int(row["N"]))

    def label(en, ru):
        """Select English or Russian axis and legend text."""
        return ru if language == "ru" else en

    def draw(ax, rows, key, text, *, style="-", sqrt=False):
        """Plot a summary metric against N using optional root transformation."""
        y = np.array([float(row[key]) for row in rows])
        if sqrt:
            y = np.sqrt(y)
        ax.plot([int(row["N"]) for row in rows], y, style, marker="o", label=text)
        ax.set_xticks([int(row["N"]) for row in rows])
        ax.set_xlabel(r"$N_G$")
        ax.grid(alpha=0.25)

    def save(fig, filename):
        """Save figure under the central Plots path and record its location."""
        target = plot_path(files_path_prefix, *parts, filename)
        fig.tight_layout()
        fig.savefig(target, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths.append(target)

    def synthetic_figure(rows, scenario):
        """Plot first-moment risk, drift, diagonal and cross-diffusion errors."""
        fig, grid = plt.subplots(2, 2, figsize=(11, 8.5))
        axes = grid.ravel()
        draw(axes[0], rows, "mse_first_moment", label("Monte Carlo", "Монте-Карло"))
        draw(axes[0], rows, "exact_conditional_mse", label("Exact conditional MSE", "Точная условная оценка"), style="--")
        draw(axes[0], rows, "theorem_bound", label("Theorem bound", "Оценка сверху"), style=":")
        axes[0].set_ylabel(label("First moment MSE", "Средняя квадратическая\nпогрешность первого момента"))
        for key, text, style in (("mse_NP_A_sp_subset", "NP", "-"), ("mse_SP_A_paired", "SP", "--"),
                                 ("mse_point_A_sp_subset", label("Point", "Точечный"), ":")):
            draw(axes[1], rows, key, text, style=style, sqrt=True)
        axes[1].set_ylabel(label("Drift RMSE", "СКО оценки сноса"))
        for key, text, style in (("mse_NP_D_diag_sp_subset", "NP", "-"), ("mse_SP_D_diag_paired", "SP", "--"),
                                 ("mse_point_D_sp_subset", label("Point (centered)", "Точечный (центр.)"), ":")):
            draw(axes[2], rows, key, text, style=style, sqrt=True)
        axes[2].set_ylabel(label("Diagonal D RMSE", "СКО диагонали D"))
        draw(axes[3], rows, "mse_NP_D12_sp_subset", "NP", sqrt=True)
        draw(axes[3], rows, "mse_SP_D12", "SP", style="--", sqrt=True)
        axes[3].set_ylabel(label(r"$D_{12}$ RMSE", r"СКО оценки $D_{12}$"))
        for ax in axes:
            ax.legend(fontsize=9)
        save(fig, f"synthetic_{scenario}_validation.png")

    def wasserstein_figure(datasets):
        """Plot sampled W2 and analytic coupling costs relative to the theorem bound."""
        fig, grid = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4.5), squeeze=False, sharey=True)
        for ax, (title, rows) in zip(grid[0], datasets):
            good = [row for row in rows if float(row["w2_squared_bound"]) > 0]
            for key, marker, offset, text in (
                    ("w2_squared_approx", "o", -0.12, label("Sampled OT", "Выборочная оценка")),
                    ("w2_squared_coupling_upper", "s", 0.12, label("Coupling upper bound", "Оценка по сопряжению"))):
                x = np.array([int(row["N"]) for row in good], float) + offset
                ratio = np.array([float(row[key]) / float(row["w2_squared_bound"]) for row in good])
                ax.scatter(x, ratio, marker=marker, alpha=0.7, s=24, label=text)
            ax.axhline(1, color="0.35", linestyle="--", linewidth=1)
            ax.set_title(title)
            ax.set_xlabel(r"$N_G$")
            ax.set_xticks(sorted({int(row["N"]) for row in rows}))
            ax.set_yscale("symlog", linthresh=0.01)
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
        grid[0, 0].set_ylabel(label("Ratio to the theorem bound", "Отношение к оценке сверху"))
        save(fig, "wasserstein_validation.png")

    datasets = []
    with plot_language_context(language):
        if mode in ("synthetic", "both", "auto"):
            found = False
            for scenario, title in (("separable", label("Separable model", "Раздельная зависимость")),
                                    ("coupled", label("Coupled model", "Совместная зависимость"))):
                directory = source / f"synthetic_{scenario}"
                summary = directory / "synthetic_summary.csv"
                if not summary.is_file():
                    continue
                found = True
                synthetic_figure(read_rows(summary), scenario)
                w2 = directory / "synthetic_w2.csv"
                if w2.is_file():
                    datasets.append((title, read_rows(w2)))
            if not found and mode in ("synthetic", "both"):
                raise FileNotFoundError(f"No synthetic validation summaries in {source}")
        era5 = source / "era5"
        if mode in ("era5", "both") or (mode == "auto" and (era5 / "era5_summary.csv").exists()):
            rows = read_rows(era5 / "era5_summary.csv")
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
            draw(axes[0], rows, "coverage", label("Retained nodes", "Сохраненные узлы"))
            ax_min = min(float(row["coverage"]) for row in rows)
            axes[0].set_ylim(max(0, ax_min - 0.002), 1.0)
            for line in axes[0].lines:
                line.set_clip_on(False)
            axes[0].set_ylabel(label("Fraction of valid nodes", "Доля допустимых узлов"))
            draw(axes[1], rows, "rmse_A_vs_point", label("Versus point", "С точечным"))
            draw(axes[1], rows, "rmse_A_vs_reference", label("Versus reference", "С опорным"), style="--")
            axes[1].set_ylabel(label("Drift RMS difference", "СКО разности сноса"))
            draw(axes[2], rows, "rmse_D_diag_vs_point_centered", label("Point (centered)", "Точечный (центр.)"))
            draw(axes[2], rows, "rmse_D_diag_vs_point_raw", label("Point (raw)", "Точечный (нецентр.)"), style="--")
            axes[2].set_ylabel(label("Diagonal D RMS difference", "СКО разности диагонали D"))
            for ax in axes:
                ax.legend(fontsize=9)
            save(fig, "era5_validation.png")
            if (era5 / "era5_w2.csv").is_file():
                datasets.append(("ERA5", read_rows(era5 / "era5_w2.csv")))
        if datasets:
            wasserstein_figure(datasets)
    if not paths:
        raise FileNotFoundError(f"No validation summaries in {source}; run main.py first")
    return paths
