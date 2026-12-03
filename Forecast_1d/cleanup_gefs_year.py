"""Safe year-based cleanup of GEFS download leftovers.

Neither operational GEFS nor GEFSv12 compressed 14d Atlantic maps are deleted.
A full audit of EVERY requested date/member MUST pass before any cleanup.

From the Ocean_components project root:
    python -m Forecast_1d.cleanup_gefs_year --source dynamical --year 2025
    python -m Forecast_1d.cleanup_gefs_year --source dynamical --year 2025 --delete
    python -m Forecast_1d.cleanup_gefs_year --source reforecast --year 2017 --delete

Use --through-date for an intentionally partial year, e.g. 2026-06-30.
"""
from __future__ import annotations

import argparse
import calendar
import json
import re
import sys
import time
import zipfile
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

CHANNELS = ("sensible", "latent", "sp", "u10", "v10", "t2m", "q2", "d2m_est")
RAW_VARIABLES = ("shtfl_sfc", "lhtfl_sfc", "pres_sfc", "ugrd_hgt", "vgrd_hgt", "tmp_2m", "spfh_2m")
GRID = (161, 181)
LAT = np.linspace(80, 0, GRID[0])
LON = np.linspace(-90, 0, GRID[1])
DYNAMICAL_MEMBERS = tuple(range(5))
REFORECAST_MEMBERS = ("c00", "p01", "p02", "p03", "p04")


@dataclass(frozen=True)
class Forecast:
    issue: date
    member: int | str
    npz: Path
    report: Path


class AuditError(ValueError):
    """A final compressed forecast cannot be trusted for cleanup."""


def mib(value: int) -> str:
    return f"{value / (1024 ** 2):,.2f} MiB"


def members_for(source: str, override: str | None) -> tuple[int | str, ...]:
    default = DYNAMICAL_MEMBERS if source == "dynamical" else REFORECAST_MEMBERS
    if override is None:
        return default
    raw = [piece.strip() for piece in override.split(",")]
    if not raw or any(not piece for piece in raw):
        raise ValueError("--members must be non-empty comma-separated values")
    if source == "dynamical":
        vals = tuple(int(x) for x in raw)
    else:
        vals = tuple(raw)
    if len(set(vals)) != len(vals) or any(x not in default for x in vals):
        raise ValueError(f"--members must be a subset of {default}")
    return vals


def requested_dates(source: str, year: int, through: str | None) -> list[date]:
    if source == "dynamical" and not 2020 <= year <= 2026:
        raise ValueError("Dynamical archive supports years 2020..2026 in this workflow")
    if source == "reforecast" and not 2000 <= year <= 2019:
        raise ValueError("Reforecast archive supports years 2000..2019")
    start = date(2020, 10, 1) if source == "dynamical" and year == 2020 else date(year, 1, 1)
    end = date(year, 12, 31)
    if through is not None:
        selected_end = date.fromisoformat(through)
        if not (start <= selected_end <= end):
            raise ValueError(f"--through-date must be inside {start}..{end}")
        end = selected_end
    elif year == date.today().year and date.today() < end:
        raise ValueError("Current year is incomplete. Specify --through-date YYYY-MM-DD to audit only the completed period")
    if end > date.today():
        raise ValueError("The requested interval extends into future dates")
    return [start + timedelta(days=k) for k in range((end - start).days + 1)]


def output_forecast(source: str, root: Path, issue: date, member: int | str) -> Forecast:
    stamp = issue.strftime("%Y%m%d00")
    if source == "dynamical":
        name = f"gefs_dynamical_{stamp}_m{int(member):02d}_14d_full"
        target = root / f"{name}.npz"
    else:
        target = root / str(issue.year) / stamp / str(member) / f"gefs_{stamp}_{member}_daily_0p5.npz"
    return Forecast(issue, member, target, target.with_suffix(".json"))


def check_final(forecast: Forecast, source: str, *, deep: bool = True) -> int:
    """Audit final metadata, ZIP integrity, dates, region, every channel, and 15 sites."""
    p, meta_path = forecast.npz, forecast.report
    if not p.is_file() or not meta_path.is_file():
        raise AuditError(f"Final NPZ or JSON missing: {p}")
    try:
        report = json.loads(meta_path.read_text(encoding="utf-8-sig"))
        if not isinstance(report, dict):
            raise AuditError(f"JSON must be an object: {meta_path}")
        if source == "dynamical":
            if (report.get("issue_utc") != forecast.issue.isoformat() + "T00:00:00Z" or
                    report.get("member_index") != forecast.member or
                    report.get("forecast_days") != 14 or report.get("mode") != "full" or
                    report.get("fields_shape") != [14, 161, 181, 8] or
                    report.get("npz_bytes") != p.stat().st_size):
                raise AuditError(f"JSON metadata mismatch: {meta_path}")
        else:
            if (report.get("issue_date_utc") != forecast.issue.isoformat() or
                    report.get("member") != forecast.member or
                    report.get("grid_shape") != [161, 181] or
                    list(report.get("field_names", ())) != list(CHANNELS)):
                raise AuditError(f"JSON metadata mismatch: {meta_path}")
        if p.stat().st_size <= 1_000_000:
            raise AuditError(f"Suspiciously small final NPZ: {p}")
        if not zipfile.is_zipfile(p):
            raise AuditError(f"Not a valid compressed NPZ archive: {p}")
        with zipfile.ZipFile(p) as archive:
            if not archive.infolist() or any(item.compress_type != zipfile.ZIP_DEFLATED for item in archive.infolist()):
                raise AuditError(f"NPZ is not ZIP-deflated as expected: {p}")
        # Deep inspection is mandatory before deletion. There is no size-only shortcut.
        if deep:
            with np.load(p, allow_pickle=False) as data:
                required = {"fields", "points", "ocean_mask", "field_names", "dates", "issue_date",
                            "member", "latitudes", "longitudes", "point_ids"}
                if not required.issubset(data.files):
                    raise AuditError(f"Missing NPZ keys {required - set(data.files)}: {p}")
                fields = data["fields"]  # ZIP CRC validated on decompression.
                points = data["points"]
                mask = data["ocean_mask"]
                field_names = tuple(str(v) for v in data["field_names"])
                dates = tuple(str(v) for v in data["dates"])
                latitude = data["latitudes"]
                longitude = data["longitudes"]
                point_ids = tuple(str(v) for v in data["point_ids"])
                issue = str(data["issue_date"].item())
                member = data["member"].item()
                # Also decompress optional units to expose truncated entries.
                units_key = "field_units" if source == "dynamical" else "units"
                if units_key not in data.files or len(data[units_key]) != 8:
                    raise AuditError(f"Units missing in {p}")
                if (fields.shape != (14, *GRID, 8) or fields.dtype != np.float32 or
                        points.shape != (14, 15, 8) or mask.shape != GRID or
                        field_names != CHANNELS or len(point_ids) != 15 or
                        len(set(point_ids)) != 15 or
                        issue != forecast.issue.isoformat() or member != forecast.member):
                    raise AuditError(f"Incorrect shapes, channels, member, issue or point IDs: {p}")
                expected_dates = tuple((forecast.issue + timedelta(days=k)).isoformat() for k in range(14))
                if dates != expected_dates:
                    raise AuditError(f"Incorrect forecast dates: {p}")
                if (not np.allclose(latitude, LAT, atol=1e-6) or
                        not np.allclose(longitude, LON, atol=1e-6)):
                    raise AuditError(f"Unexpected Atlantic coordinates: {p}")
                mask = mask.astype(bool)
                if not (0 < int(mask.sum()) < mask.size):
                    raise AuditError(f"Invalid ocean mask: {p}")
                if not np.isfinite(fields[:, mask, :]).all():
                    raise AuditError(f"Non-finite forecast over the ocean: {p}")
                if not np.isfinite(points).all():
                    raise AuditError(f"Non-finite values at selected sites: {p}")
                # These coordinates come from the canonical Forecast_1d/points_15.json.
                # If the project changes its points, reject rather than silently delete data.
                points_def = Path(__file__).with_name("points_15.json")
                defs = json.loads(points_def.read_text(encoding="utf-8"))["points"]
                if tuple(item["id"] for item in defs) != point_ids:
                    raise AuditError(f"Point IDs differ from project point definitions: {p}")
                y = np.asarray([int(item["grid_y"]) for item in defs])
                x = np.asarray([int(item["grid_x"]) for item in defs])
                if not np.array_equal(fields[:, y, x, :], points, equal_nan=True):
                    raise AuditError(f"Stored point values differ from full maps: {p}")
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, EOFError, RuntimeError) as exc:
        raise AuditError(f"Cannot verify {p}: {exc}") from exc
    return p.stat().st_size


def collect_dynamical_leftovers(root: Path, covered: set[tuple[str, int]],
                                 age_seconds: float) -> tuple[list[Path], list[Path]]:
    """Only known pilot duplicates and abandoned temporary suffixes, never main NPZ/JSON."""
    recognized = re.compile(r"^gefs_dynamical_(\d{8})00_m(\d{2})_(\d{2})d_(full|flux)\.(npz|json)(\.(?:tmp|part|partial))?$")
    candidates, unrecognized = [], []
    if not root.is_dir():
        return candidates, unrecognized
    for p in root.iterdir():
        if not p.is_file() or not p.name.startswith("gefs_dynamical_"):
            continue
        hit = recognized.fullmatch(p.name)
        if not hit:
            unrecognized.append(p)
            continue
        stamp, index, duration, mode, _, suffix = hit.groups()
        issue, member = stamp[:8], int(index)
        if (issue, member) not in covered:
            continue
        # Full 14-day archives and their JSON always stay. An abandoned .part/.tmp
        # for the SAME final archive may be removed only if sufficiently old.
        if int(duration) == 14 and mode == "full" and suffix is None:
            continue
        if suffix and time.time() - p.stat().st_mtime < age_seconds:
            continue
        candidates.append(p)
    return candidates, unrecognized


def collect_reforecast_leftovers(root: Path, dates: list[date], members: tuple[str, ...],
                                 age_seconds: float) -> tuple[list[Path], list[Path]]:
    """Recognize only raw GRIB files and adjacent raw sidecars in canonical cache directories."""
    candidates, unrecognized = [], []
    varpat = "(?:" + "|".join(RAW_VARIABLES) + ")"
    for issue in dates:
        stamp = issue.strftime("%Y%m%d00")
        for member in members:
            folder = root / str(issue.year) / stamp / member
            if not folder.is_dir():
                continue
            pattern = re.compile(rf"^{varpat}_{stamp}_{re.escape(member)}_days.*\.(?:grib2|json)(\.(?:part|tmp|partial))?$")
            for p in folder.iterdir():
                if not p.is_file():
                    continue
                hit = pattern.fullmatch(p.name)
                if not hit:
                    unrecognized.append(p)
                    continue
                suffix = hit.group(1)
                if suffix and time.time() - p.stat().st_mtime < age_seconds:
                    continue
                candidates.append(p)
    return candidates, unrecognized


def scan(source: str, year: int, *, data_root: Path, through: str | None = None,
         override_members: str | None = None, dynamical_root: Path | None = None,
         processed_root: Path | None = None, raw_root: Path | None = None,
         delete: bool = False, min_age_minutes: float = 30.0,
         verify_func=check_final) -> int:
    """Two-phase scan: abort on ANY invalid final before enumerating/deleting leftovers."""
    dates = requested_dates(source, year, through)
    members = members_for(source, override_members)
    if source == "dynamical":
        final_root = dynamical_root or data_root / "DATA" / "Forecast_1d" / "GEFS" / "dynamical_pilot"
    else:
        final_root = processed_root or data_root / "DATA" / "Forecast_1d" / "GEFS" / "processed"
    forecasts = [output_forecast(source, final_root, day, mem) for day in dates for mem in members]
    print(f"SOURCE={source} YEAR={year} DATES={dates[0]}..{dates[-1]} MEMBERS={members}", flush=True)
    print(f"FINAL ROOT: {final_root}", flush=True)
    print(f"Expected final NPZ+JSON pairs: {len(forecasts)}", flush=True)
    missing = [f for f in forecasts if not f.npz.is_file() or not f.report.is_file()]
    if missing:
        print(f"STOP: {len(missing)} forecast pairs are missing. NOTHING WAS DELETED.")
        for f in missing[:12]:
            print(f"  MISSING {f.issue} {f.member}: {f.npz.name}")
        if len(missing) > 12:
            print(f"  ... and {len(missing)-12} more")
        return 2
    print("All expected files exist. Deep-checking compressed data, CRC, grid, dates and point values...", flush=True)
    invalid = []
    total_final = 0
    for k, forecast in enumerate(forecasts, 1):
        try:
            total_final += verify_func(forecast, source)
        except (AuditError, OSError, ValueError) as exc:
            invalid.append(str(exc))
            if len(invalid) >= 12:
                break
        if k % 50 == 0 or k == len(forecasts):
            print(f"  Checked {k}/{len(forecasts)}", flush=True)
    if invalid:
        print(f"STOP: {len(invalid)} damaged/inconsistent files found (first failures below). NOTHING WAS DELETED.")
        for message in invalid:
            print("  INVALID " + message)
        return 3
    covered = {(f.issue.strftime("%Y%m%d"), int(f.member)) for f in forecasts} if source == "dynamical" else set()
    age_seconds = min_age_minutes * 60
    if source == "dynamical":
        candidates, other = collect_dynamical_leftovers(final_root, covered, age_seconds)
    else:
        raw = raw_root or data_root / "DATA" / "Forecast_1d" / "GEFS" / "raw"
        print(f"RAW ROOT:   {raw}", flush=True)
        candidates, other = collect_reforecast_leftovers(raw, dates, tuple(str(m) for m in members), age_seconds)
    reclaimable = sum(p.stat().st_size for p in candidates)
    print(f"VERIFIED: {len(forecasts)} complete forecasts, total NPZ={mib(total_final)}")
    print(f"CLEANUP CANDIDATES: {len(candidates)} files, {mib(reclaimable)} reclaimable")
    for p in candidates[:10]:
        print(f"  TEMP {p}")
    if len(candidates) > 10:
        print(f"  ... and {len(candidates)-10} more")
    if other:
        print(f"UNRECOGNIZED: {len(other)} files left untouched (first 5):")
        for p in other[:5]:
            print(f"  KEEP {p}")
    if not delete:
        print("DRY RUN: no files deleted. Add --delete to clean only the listed candidates.")
        return 0
    # Safety: only paths explicitly discovered after the WHOLE requested period passed validation.
    freed, removed, errors = 0, 0, []
    for p in candidates:
        try:
            length = p.stat().st_size
            p.unlink()
            freed += length
            removed += 1
        except OSError as exc:
            errors.append(f"{p}: {exc}")
    print(f"DELETED: {removed} temporary files, freed {mib(freed)}.")
    print("All verified final 14d_full NPZ and JSON are preserved.")
    if errors:
        print(f"ERRORS: {len(errors)} temp files could not be removed:")
        for msg in errors[:10]:
            print("  " + msg)
        return 4
    return 0


def main(argv: list[str] | None = None) -> int:
    from project_paths import DATA_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, required=True, help="The YEAR to audit and clean")
    parser.add_argument("--source", choices=("dynamical", "reforecast"), default="dynamical")
    parser.add_argument("--through-date", help="Explicit last included issue date for partial current year")
    parser.add_argument("--members", help="Optional subset; default ALL FIVE members")
    parser.add_argument("--data-root", type=Path, default=Path(DATA_ROOT))
    parser.add_argument("--dynamical-root", type=Path, help="Flat output directory for GEFS 2020+")
    parser.add_argument("--processed-root", type=Path, help="Processed GEFSv12 reforecast output root")
    parser.add_argument("--raw-root", type=Path, help="Raw GEFSv12 GRIB cache root (can be an OLD disk location)")
    parser.add_argument("--delete", action="store_true", help="Actually delete only verified redundant leftovers")
    parser.add_argument("--min-age-minutes", type=float, default=30.0, help="Protect recently modified .part/.tmp files")
    args = parser.parse_args(argv)
    if args.min_age_minutes < 0:
        parser.error("--min-age-minutes must not be negative")
    try:
        return scan(args.source, args.year, data_root=args.data_root.expanduser().resolve(),
                    through=args.through_date, override_members=args.members,
                    dynamical_root=args.dynamical_root, processed_root=args.processed_root,
                    raw_root=args.raw_root, delete=args.delete,
                    min_age_minutes=args.min_age_minutes)
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}; NOTHING WAS DELETED.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
