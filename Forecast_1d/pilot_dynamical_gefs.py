"""Pilot: subset operational NOAA GEFS 0.5-degree forecast via dynamical.org.

This is a separate diagnostic module and does NOT modify the earlier GEFSv12
reforecast download. Saves the complete 161x181 Atlantic rectangle, not just
15 points. Measures system-wide received network bytes as a traffic estimate.

Requires Python >= 3.12, dynamical-catalog>=0.8, numpy, psutil.

From Ocean_components repository root:
    python -m Forecast_1d.pilot_dynamical_gefs --days 1 --mode flux
    python -m Forecast_1d.pilot_dynamical_gefs --days 14 --mode full
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np

DATASET_ID = "noaa-gefs-forecast-16-day-0-5-degree-virtual"
DATASET_URL = "https://dynamical.org/catalog/noaa-gefs-forecast-16-day-0-5-degree-virtual/"
GRID = (161, 181)
REGION_LAT = np.arange(80., -0.001, -0.5, dtype=np.float64)
REGION_LON = np.arange(-90., 0.001, 0.5, dtype=np.float64)
# The first two channels are the native NOAA upward-positive heat fluxes.
VARIABLES = (
    ("sensible", "sensible_heat_flux_surface", "W m-2"),
    ("latent", "latent_heat_flux_surface", "W m-2"),
    ("sp", "pressure_surface", "Pa"),
    ("u10", "wind_u_10m", "m s-1"),
    ("v10", "wind_v_10m", "m s-1"),
    ("t2m", "temperature_2m", "K"),
    ("q2", "specific_humidity_2m", "kg kg-1"),
)


def network_bytes_received() -> int | None:
    """Host-wide network RX counter; includes traffic from OTHER applications."""
    try:
        import psutil
        stats = psutil.net_io_counters()
        return int(stats.bytes_recv) if stats else None
    except (ImportError, OSError):
        return None


def difference(after: int | None, before: int | None) -> int | None:
    return max(0, after - before) if after is not None and before is not None else None


def mib(n: int | None) -> str:
    return f"{n / (1024**2):.2f} MiB" if n is not None else "not measured"


def estimated_dewpoint_k(q: np.ndarray, pressure_pa: np.ndarray) -> np.ndarray:
    """Daily-q and daily-pressure dewpoint proxy; not average instantaneous Td."""
    q64 = np.asarray(q, dtype=np.float64)
    p64 = np.asarray(pressure_pa, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        e = q64 * p64 / (0.622 + 0.378 * q64)
        z = np.log(e / 611.2)
        d2m = 273.15 + 243.5 * z / (17.67 - z)
    return d2m.astype(np.float32)


def select_regional_leads(da, issue: str, member: int, n_days: int) -> np.ndarray:
    """Select four nonoverlapping +6,+12,+18,+24h frames per forecast day."""
    leads = np.arange(6, 24 * n_days + 1, 6, dtype="int64").astype("timedelta64[h]")
    latitudes = np.asarray(da.latitude.values, dtype=np.float64)
    lat_slice = slice(80., 0.) if latitudes[0] > latitudes[-1] else slice(0., 80.)

    subset = (
        da.sel(init_time=np.datetime64(issue + "T00"), ensemble_member=member)
          .sel(lead_time=leads, latitude=lat_slice, longitude=slice(-90., 0.))
          .sortby("latitude", ascending=False)
          .transpose("lead_time", "latitude", "longitude")
    )
    if subset.shape != (4*n_days, *GRID):
        raise ValueError(f"Unexpected Atlantic selection: {subset.shape}; expected {(4*n_days, *GRID)}")
    if (not np.allclose(subset.latitude.values, REGION_LAT, atol=1e-6) or
            not np.allclose(subset.longitude.values, REGION_LON, atol=1e-6)):
        raise ValueError("Selected coordinates do not match ERA5 Atlantic 0.5-degree grid")
    actual_leads = np.asarray(subset.lead_time.values).astype("timedelta64[s]")
    if not np.array_equal(actual_leads, leads.astype("timedelta64[s]")):
        raise ValueError("Forecast lead times do not match +6,+12,...,+24h per day")

    # A virtual Zarr read happens here, AFTER slicing the spatial rectangle.
    values = np.asarray(subset.values, dtype=np.float32)
    units = str(da.attrs.get("units", "")).lower()
    if da.name in ("temperature_2m",):
        if units in ("degree_celsius", "degrees_celsius", "celsius", "degree_c"):
            values = values + np.float32(273.15)
        elif units not in ("k", "kelvin"):
            raise ValueError(f"Unexpected temperature units for {da.name}: {units!r}")
    result = values.reshape(n_days, 4, *GRID).mean(axis=1, dtype=np.float64).astype(np.float32)
    return result


def run(issue: str, member: int, n_days: int, mode: str, output_root: Path, data_root: Path) -> Path:
    from Data_processing.io import read_ocean_mask
    import dynamical_catalog

    date.fromisoformat(issue)
    if not 1 <= n_days <= 14:
        raise ValueError("Choose 1 <= --days <= 14 for this pilot")
    if not 0 <= member <= 30:
        raise ValueError("GEFS member index must be 0..30")
    if date.fromisoformat(issue) < date(2020, 10, 1):
        raise ValueError("Operational forecast dataset begins at 2020-10-01")
    output_root.mkdir(parents=True, exist_ok=True)
    ocean_mask = read_ocean_mask(data_root, spatial_shape=GRID)

    variables = VARIABLES[:2] if mode == "flux" else VARIABLES
    rx_at_start = network_bytes_received()
    started = time.perf_counter()
    print(f"OPEN  {DATASET_ID}", flush=True)
    ds = dynamical_catalog.open(DATASET_ID, chunks=None)
    after_open = network_bytes_received()
    print(f"OPEN  metadata RX: {mib(difference(after_open, rx_at_start))}", flush=True)

    forecasts: dict[str, np.ndarray] = {}
    source_stats = []
    for channel, source, expected_unit in variables:
        if source not in ds.data_vars:
            raise KeyError(f"{source!r} is unavailable; dataset has: {list(ds.data_vars)}")
        before = network_bytes_received()
        t0 = time.perf_counter()
        regional_daily = select_regional_leads(ds[source], issue, member, n_days)
        elapsed = time.perf_counter() - t0
        rx = difference(network_bytes_received(), before)
        missing_ocean = int((~np.isfinite(regional_daily) & ocean_mask[None, :, :]).sum())
        if missing_ocean:
            raise ValueError(f"{source}: {missing_ocean} nonfinite ocean values; archive incomplete or invalid")
        forecasts[channel] = regional_daily
        source_stats.append({
            "name": channel, "source": source, "native_units": ds[source].attrs.get("units"),
            "saved_units": expected_unit, "seconds": round(elapsed, 3),
            "system_network_rx_bytes": rx, "nonfinite_ocean": missing_ocean,
        })
        print(f"READ  {channel:8s} {regional_daily.shape} RX={mib(rx):>17s} "
              f"duration={elapsed:.1f}s", flush=True)

    names = [key for key, _, _ in variables]
    units = [unit for _, _, unit in variables]
    if mode == "full":
        forecasts["d2m_est"] = estimated_dewpoint_k(forecasts["q2"], forecasts["sp"])
        names.append("d2m_est")
        units.append("K")

    fields = np.stack([forecasts[name] for name in names], axis=-1)
    if fields.shape != (n_days, *GRID, len(names)):
        raise AssertionError(fields.shape)
    point_path = Path(__file__).with_name("points_15.json")
    point_desc = json.loads(point_path.read_text(encoding="utf-8"))["points"]
    yy = np.array([int(p["grid_y"]) for p in point_desc], dtype=np.intp)
    xx = np.array([int(p["grid_x"]) for p in point_desc], dtype=np.intp)
    for p, y, x in zip(point_desc, yy, xx):
        if not np.isclose(REGION_LAT[y], float(p["lat_deg"])) or not np.isclose(REGION_LON[x], float(p["lon_deg"])):
            raise ValueError(f"Point {p.get('id')} has incorrect coordinates")
    points = fields[:, yy, xx, :].copy()
    dates = np.array([(date.fromisoformat(issue) + timedelta(days=d)).isoformat()
                      for d in range(n_days)])
    stem = f"gefs_dynamical_{issue.replace('-', '')}00_m{member:02d}_{n_days:02d}d_{mode}"
    out = output_root / f"{stem}.npz"
    np.savez_compressed(
        out, fields=fields, points=points, ocean_mask=ocean_mask,
        field_names=np.asarray(names), field_units=np.asarray(units),
        dates=dates, issue_date=issue, member=member,
        latitudes=REGION_LAT, longitudes=REGION_LON,
        point_ids=np.array([p["id"] for p in point_desc]),
    )
    total_rx = difference(network_bytes_received(), rx_at_start)
    elapsed = time.perf_counter() - started
    report = {
        "dataset": DATASET_ID, "source_page": DATASET_URL,
        "issue_utc": issue + "T00:00:00Z", "member_index": member,
        "forecast_days": n_days, "mode": mode, "grid": [161, 181],
        "rectangle": {"north": 80, "south": 0, "west": -90, "east": 0, "resolution_degrees": 0.5},
        "date_definition": "day d uses forecast +6,+12,+18,+24 hours within d",
        "flux_aggregation": "mean of four nonoverlapping trailing-6-hour flux means",
        "met_aggregation": "arithmetic mean of +6,+12,+18,+24h forecast samples",
        "flux_sign": "native NOAA sign, not inverted",
        "network_metric": "psutil.net_io_counters().bytes_recv, system-wide, includes other applications",
        "system_network_rx_bytes": total_rx,
        "elapsed_seconds": round(elapsed, 3),
        "source_read_stats": source_stats,
        "npz_file": str(out), "npz_bytes": out.stat().st_size,
        "fields_shape": list(fields.shape),
        "fields_uncompressed_bytes": int(fields.nbytes),
        "notes": [
            "This dataset is a 0.5-degree virtual Zarr with global spatial chunks, so slicing the grid does not guarantee lower traffic.",
            "Traffic includes other network activity on the Windows machine; close other downloads for clean measurement.",
            "GEFSv12 reforecast 2017 comparison is between different forecast dates and model configurations; compare transfer and structure, not forecast RMSE.",
            "Dewpoint estimate is from DAILY q and pressure means; it is not an independent native dewpoint forecast.",
        ],
    }
    report_path = output_root / f"{stem}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVE  {out} ({mib(out.stat().st_size)})", flush=True)
    print(f"REPORT {report_path}", flush=True)
    print(f"RX    {mib(total_rx)} across {len(variables)} source variables; "
          f"elapsed {elapsed:.1f}s", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    from project_paths import DATA_ROOT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--issue", default="2025-01-01", help="YYYY-MM-DD, 00 UTC")
    ap.add_argument("--member", type=int, default=0, help="GEFS ensemble member 0..30")
    ap.add_argument("--days", type=int, default=1, help="Forecast days 1..14; default 1")
    ap.add_argument("--mode", choices=("flux", "full"), default="flux",
                    help="flux: only two fluxes; full: seven source fields and derived dewpoint")
    ap.add_argument("--data-root", type=Path, default=Path(DATA_ROOT))
    ap.add_argument("--output", type=Path, default=None, help="Destination directory")
    args = ap.parse_args(argv)
    root = args.data_root.expanduser().resolve()
    out = args.output or root / "DATA" / "Forecast_1d" / "GEFS" / "dynamical_pilot"
    run(args.issue, args.member, args.days, args.mode, out, root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
