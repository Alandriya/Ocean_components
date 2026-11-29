"""Download selected GEFSv12 reforecast flux messages via NOAA HTTPS byte ranges.

The GEFSv12 retrospective archive stores *one variable per GRIB2 file* and one
forecast lead per GRIB2 message. A companion ``.grib2.idx`` index gives starting
byte offsets for each message. The monthly pipeline uses non-overlapping 6-hour
flux means and 6-hourly meteorology to produce 14 UTC daily maps. It needs no
AWS CLI or curl; conversion uses the existing rasterio dependency.

Pilot (Windows PowerShell, from the repository root)::

    C:\\Python\\python.exe -m Forecast_1d.download_gefs_reforecast --date 2017-03-14 --days 1
    C:\\Python\\python.exe -m Forecast_1d.download_gefs_reforecast --date 2017-03-14 --days 1 --execute

Default mode is inspection-only. Native GRIB2 signs are retained; the monthly
pipeline converts to 0.5-degree 161x181 Atlantic daily maps and 15 sites.
GEFS does not directly provide ERA5 SST, and GEFS flux sign conventions still
require explicit validation against ERA5 before scientific interpretation.

Official NOAA data specification:
https://noaa-gefs-retrospective.s3.amazonaws.com/Description_of_reforecast_data.pdf
"""
from __future__ import annotations

import argparse
import calendar
import hashlib
from datetime import date, timedelta
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Iterable

import numpy as np
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

BASE_URL = "https://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast"
# The seven directly archived NOAA variables used in the Atlantic pilot.
# spfh_2m is GEFS specific humidity, not ERA5 dewpoint temperature.
VARIABLES = ("shtfl_sfc", "lhtfl_sfc", "pres_sfc", "ugrd_hgt",
             "vgrd_hgt", "tmp_2m", "spfh_2m")
VAR_SHORT_NAMES = {"shtfl_sfc": "SHTFL", "lhtfl_sfc": "LHTFL",
                   "pres_sfc": "PRES", "ugrd_hgt": "UGRD", "vgrd_hgt": "VGRD",
                   "tmp_2m": "TMP", "spfh_2m": "SPFH"}
FLUX_VARIABLES = ("shtfl_sfc", "lhtfl_sfc")
MET_VARIABLES = tuple(v for v in VARIABLES if v not in FLUX_VARIABLES)
# The names of seven native variables plus one explicitly derived feature.
FIELD_NAMES = ("sensible", "latent", "sp", "u10", "v10", "t2m", "q2", "d2m_est")
FIELD_UNITS = ("W m-2", "W m-2", "Pa", "m s-1", "m s-1", "K", "kg kg-1", "K")
VAR_TO_FIELD = {"shtfl_sfc": "sensible", "lhtfl_sfc": "latent",
                "pres_sfc": "sp", "ugrd_hgt": "u10", "vgrd_hgt": "v10",
                "tmp_2m": "t2m", "spfh_2m": "q2"}
ATLANTIC_SHAPE = (161, 181)
MEMBERS = ("c00", "p01", "p02", "p03", "p04")
MAX_FORECAST_HOUR = 384
TIMEOUT_SECONDS = 45


def default_outdir() -> Path:
    """Return the NOAA GRIB cache beneath the configured project_paths.DATA_ROOT."""
    return default_data_root() / "DATA" / "Forecast_1d" / "GEFS" / "raw"


def parse_days(expression: str) -> list[int]:
    """Parse comma-separated one-based UTC forecast days (e.g. ``1,3,8-14``)."""
    values: set[int] = set()
    for part in expression.split(","):
        part = part.strip()
        if not part:
            raise ValueError("Empty day in --days")
        match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part)
        if not match:
            raise ValueError(f"Invalid day range: {part!r}")
        first = int(match.group(1))
        last = int(match.group(2) or match.group(1))
        if not (1 <= first <= last <= 14):
            raise ValueError("Requested forecast days must be within 1..14")
        values.update(range(first, last + 1))
    return sorted(values)


def forecast_hours(day: int) -> tuple[int, ...]:
    """Return endpoints of all interval means covering forecast UTC day 1..14.

    0.25-degree GEFSv12 fields are 3-hourly through +240 h; the 0.5-degree
    continuation is 6-hourly after +240 h. ``day`` is one-based, with day 1
    representing UTC [issue 00Z, issue+24h].
    """
    if not 1 <= day <= 14:
        raise ValueError("day must be 1..14")
    end = day * 24
    stride = 3 if day <= 10 else 6
    return tuple(range(end - 24 + stride, end + 1, stride))


def grib_urls(issue: date, variable: str, member: str, segment: str) -> tuple[str, str]:
    """Construct the NOAA public HTTPS GRIB2 and sidecar IDX URLs."""
    if variable not in VARIABLES:
        raise ValueError(f"Unsupported GEFS variable: {variable}")
    if not re.fullmatch(r"(?:c00|p(?:0[1-9]|10))", member):
        raise ValueError("member must be c00, p01..p10 (weekly members may be missing)")
    if segment not in ("Days:1-10", "Days:10-16"):
        raise ValueError(f"Unsupported segment {segment}")
    issue_tag = f"{issue:%Y%m%d}00"
    path = f"{issue.year:04d}/{issue_tag}/{member}/{quote(segment, safe='')}/{variable}_{issue_tag}_{member}.grib2"
    uri = f"{BASE_URL}/{path}"
    return uri, uri + ".idx"


def request_text(url: str, timeout: int = TIMEOUT_SECONDS) -> str:
    """Read a UTF-8/ASCII NOAA index, without any third-party dependency."""
    req = Request(url, headers={"User-Agent": "OceanComponents-GEFSv12-pilot/1.0"})
    for attempt in range(4):
        try:
            with urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Expected HTTP 200 for IDX, got {resp.status}: {url}")
                return resp.read().decode("utf-8-sig")
        except HTTPError as exc:
            if exc.code in (400, 401, 403, 404) or attempt == 3:
                raise
            time.sleep(2**attempt)
        except (URLError, TimeoutError, OSError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise AssertionError("Unreachable retry control")


def remote_size(url: str, timeout: int = TIMEOUT_SECONDS) -> int:
    """Read total GRIB2 length using HEAD; needed for the last IDX record."""
    req = Request(url, method="HEAD", headers={"User-Agent": "OceanComponents-GEFSv12-pilot/1.0"})
    for attempt in range(4):
        try:
            with urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Expected HTTP 200 for HEAD, got {resp.status}: {url}")
                length = resp.headers.get("Content-Length")
            if length is None or int(length) <= 0:
                raise ValueError(f"Missing/invalid HTTP Content-Length: {url}")
            return int(length)
        except HTTPError as exc:
            if exc.code in (400, 401, 403, 404) or attempt == 3:
                raise
            time.sleep(2**attempt)
        except (URLError, TimeoutError, OSError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise AssertionError("Unreachable retry control")


def parse_idx(text: str, file_size: int) -> list[dict]:
    """Return NOAA index rows enriched with exact inclusive HTTP byte ranges.

    Index rows have fields ``message_number:byte_offset:d=YYYYMMDDHH:...``.
    The next message start is the prior message end + 1; the last message is
    bounded by the object's HTTP Content-Length. The forecast *endpoint* is
    taken from the ``... hour ...`` range text (e.g. ``0-3 hour ave fcst``).
    """
    rows = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        parts = raw.strip().split(":")
        if len(parts) < 6 or not parts[0].isdigit() or not parts[1].isdigit():
            raise ValueError(f"Unexpected NOAA IDX record: {raw!r}")
        hour_matches = re.findall(r"(?:(\d+)\s*-\s*)?(\d+)\s+hour", raw, flags=re.IGNORECASE)
        if not hour_matches:
            raise ValueError(f"No forecast hour found in IDX row: {raw!r}")
        first, last = hour_matches[-1]
        lead_h = int(last)
        avg_start = int(first) if first else None
        rows.append({"number": int(parts[0]), "start": int(parts[1]),
                     "lead_h": lead_h, "avg_start": avg_start,
                     "parameter": parts[3].strip(), "raw": raw.strip()})
    if not rows or rows[0]["start"] != 0:
        raise ValueError("IDX must begin at GRIB byte offset zero")
    for i, item in enumerate(rows):
        end_exclusive = rows[i + 1]["start"] if i + 1 < len(rows) else file_size
        if item["start"] >= end_exclusive or end_exclusive > file_size:
            raise ValueError(f"Bad IDX offsets around message {item['number']}")
        if i and item["number"] != rows[i - 1]["number"] + 1:
            raise ValueError("Non-sequential IDX message numbers")
        item["end"] = end_exclusive - 1
        item["size"] = end_exclusive - item["start"]
    return rows


def _six_hourly_flux_hours(day: int) -> tuple[int, ...]:
    """Non-overlapping 6-hour flux means for UTC forecast day (1..14).

    GEFSv12 interleaves 3-hour means at +3,+9,... with 6-hour means at
    +6,+12,..., so averaging all eight first-ten-day records is incorrect.
    Use the four complete 6-hour intervals throughout the 14-day horizon.
    See NOAA Description_of_reforecast_data.pdf, table of surface fluxes.
    """
    if not 1 <= day <= 14:
        raise ValueError("day must be in 1..14")
    return tuple(range((day - 1) * 24 + 6, day * 24 + 1, 6))


def selection_for_days(rows: list[dict], days: Iterable[int], variable: str, segment: str) -> list[dict]:
    """Select the exact needed lead hours and levels for daily field production.

    Fluxes use four **non-overlapping** 6-hour means per UTC day; GEFSv12
    3-hour and 6-hour records overlap during the first ten days and must not
    be averaged together. Meteorology uses four instantaneous 6-hour samples.
    For ``ugrd_hgt`` and
    ``vgrd_hgt`` ONLY the 10-metre AGL field is accepted (not 100 m).
    """
    target_short_name = VAR_SHORT_NAMES[variable]
    wanted: set[int] = set()
    for day in days:
        if (day <= 10) != (segment == "Days:1-10"):
            continue
        wanted.update(_six_hourly_flux_hours(day))
    selected = []
    for hour in sorted(wanted):
        candidates = [r for r in rows if r["lead_h"] == hour and r["parameter"].upper() == target_short_name
                      and (variable not in ("ugrd_hgt", "vgrd_hgt")
                           or "10 m above ground" in r["raw"].lower())]
        if len(candidates) != 1:
            raise ValueError(f"{variable}, {segment}, +{hour}h: expected 1 record, found {len(candidates)}")
        item = candidates[0]
        is_average = bool(re.search(r"\b(?:ave|avg|average)\b", item["raw"], re.IGNORECASE))
        if variable in FLUX_VARIABLES and not is_average:
            raise ValueError(f"Expected time-averaged flux: {item['raw']!r}")
        if variable in MET_VARIABLES and is_average:
            raise ValueError(f"Expected instantaneous meteorology: {item['raw']!r}")
        selected.append(item)
    return selected




class MissingGEFSObject(FileNotFoundError):
    """One NOAA GRIB/IDX object does not exist for the selected forecast.

    A single missing field makes this issue/member unsuitable for training;
    callers must report the absence instead of creating partial archives.
    Unlike connection errors and HTTP 5xx, a genuine 404 may be skipped in
    a month-long batch, with an explicit missing-data manifest entry.
    """

    def __init__(self, issue: date, member: str, variable: str,
                 segment: str, url: str):
        self.issue = issue
        self.member = member
        self.variable = variable
        self.segment = segment
        self.url = url
        super().__init__(f"NOAA 404: issue={issue}, member={member}, "
                         f"variable={variable}, segment={segment}; URL={url}")


def _availability_manifest(root: Path, month: str) -> Path:
    """Return a persistent summary pathname without modifying existing outputs."""
    path = Path(root) / "availability" / f"GEFSv12_{month}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _update_availability(root: Path, month: str, issue: date, member: str,
                         status: str, details: dict | None = None) -> Path:
    """Atomically record verified, unavailable or downloaded forecast status.

    Each rerun queries NOAA again; previous 404s never permanently suppress
    an issue. The record is for auditing completeness, not for caching 404s.
    """
    path = _availability_manifest(root, month)
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("month") != month or not isinstance(data.get("items"), dict):
            raise ValueError(f"Unexpected GEFS availability manifest: {path}")
    else:
        data = {"dataset": "GEFSv12 reforecast", "month": month, "items": {}}
    key = f"{issue.isoformat()}:{member}"
    data["items"][key] = {"status": status, **(details or {})}
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path

def plan_download(issue: date, member: str, days: list[int], variables: tuple[str, ...]) -> list[dict]:
    """Inspect indices for selected days and estimate exact network byte volume."""
    specs = []
    for variable in variables:
        for segment in ("Days:1-10", "Days:10-16"):
            subdays = [d for d in days if (d <= 10) == (segment == "Days:1-10")]
            if not subdays:
                continue
            url, idx_url = grib_urls(issue, variable, member, segment)
            try:
                index = request_text(idx_url)
                size = remote_size(url)
            except HTTPError as exc:
                # Distinguish a missing NOAA object from connectivity failures.
                # Preserve the precise issue/member/variable/segment in errors.
                if exc.code == 404:
                    raise MissingGEFSObject(issue, member, variable, segment,
                                            exc.geturl() or idx_url) from exc
                raise RuntimeError(
                    f"NOAA HTTP {exc.code} for issue={issue}, member={member}, "
                    f"variable={variable}, segment={segment}: {exc.geturl() or idx_url}"
                ) from exc
            rows = parse_idx(index, size)
            selected = selection_for_days(rows, subdays, variable, segment)
            if not selected:
                raise ValueError(f"No messages found for {variable}/{segment}")
            specs.append({"variable": variable, "segment": segment, "url": url,
                          "idx_url": idx_url, "source_bytes": size,
                          "rows": selected, "download_bytes": sum(r["size"] for r in selected)})
    return specs


def validate_concatenated_grib2(path: Path, expected_messages: int) -> tuple[int, int]:
    """Check message boundaries, edition and ``7777`` trailer without ecCodes."""
    count = 0
    size = path.stat().st_size
    with path.open("rb") as f:
        while f.tell() < size:
            offset = f.tell()
            hdr = f.read(16)
            if len(hdr) != 16 or hdr[:4] != b"GRIB" or hdr[7] != 2:
                raise ValueError(f"Not GRIB2 at byte {offset}: {path}")
            n = int.from_bytes(hdr[8:16], "big")
            if n < 20 or offset + n > size:
                raise ValueError(f"Truncated GRIB2 message at byte {offset}: {path}")
            f.seek(offset + n - 4)
            if f.read(4) != b"7777":
                raise ValueError(f"Missing GRIB end marker at byte {offset}: {path}")
            count += 1
    if count != expected_messages:
        raise ValueError(f"Expected {expected_messages} messages, got {count}: {path}")
    return count, size


def append_range(output, url: str, start: int, end: int, timeout: int = TIMEOUT_SECONDS) -> int:
    """Stream exactly one selected GRIB message using HTTP 206 Partial Content.

    A server returning HTTP 200 instead of 206 is rejected so that a partial
    request can never accidentally download a huge whole-GRIB file.
    """
    req = Request(url, headers={"Range": f"bytes={start}-{end}",
                                "User-Agent": "OceanComponents-GEFSv12-pilot/1.0"})
    with urlopen(req, timeout=timeout) as response:
        if response.status != 206:
            raise RuntimeError(f"Server ignored Range ({start}-{end}), HTTP {response.status}")
        expected_header = f"bytes {start}-{end}/"
        actual_header = response.headers.get("Content-Range", "")
        if not actual_header.startswith(expected_header):
            raise RuntimeError(f"Wrong Content-Range: {actual_header!r}, expected {expected_header!r}")
        n = 0
        while True:
            block = response.read(1024 * 1024)
            if not block:
                break
            output.write(block)
            n += len(block)
    expected = end - start + 1
    if n != expected:
        raise IOError(f"Short range transfer: {n} bytes, expected {expected}")
    return n


def _reuse_cached_superset(spec: dict, folder: Path, target: Path, metadata: Path,
                           issue_tag: str, member: str) -> bool:
    """Repack required GRIB messages from an older 3-hour cached pilot offline.

    Previous downloader versions fetched both 3-hour and overlapping 6-hour
    GEFS flux means (80 fields for days 1-10). The corrected monthly pipeline
    needs only the 6-hour means (40 fields). Reuse them without NOAA traffic.
    Verify source GRIB boundaries, per-message sizes and source URL first.
    """
    hours = [int(row["lead_h"]) for row in spec["rows"]]
    pattern = f"{spec['variable']}_{issue_tag}_{member}_*.json"
    for candidate_json in sorted(folder.glob(pattern)):
        source = candidate_json.with_suffix(".grib2")
        if not source.is_file() or source == target:
            continue
        try:
            old = json.loads(candidate_json.read_text(encoding="utf-8"))
            old_hours = [int(h) for h in old["hours"]]
            if (old["source_url"] != spec["url"] or
                    not set(hours).issubset(set(old_hours)) or
                    len(old_hours) != len(set(old_hours))):
                continue
            validate_concatenated_grib2(source, len(old_hours))
            starts = {}
            pos = 0
            with source.open("rb") as stream:
                for hour in old_hours:
                    header = stream.read(16)
                    n = int.from_bytes(header[8:16], "big")
                    starts[hour] = (pos, n)
                    stream.seek(n - 16, 1)
                    pos += n
            if pos != source.stat().st_size:
                continue
            if any(starts[h][1] != row["size"] for h,row in zip(hours,spec["rows"])):
                continue
            part = target.with_name(target.name + ".part")
            try:
                with source.open("rb") as raw, part.open("wb") as out:
                    for h in hours:
                        offset, n = starts[h]
                        raw.seek(offset)
                        out.write(raw.read(n))
                validate_concatenated_grib2(part,len(hours))
                if part.stat().st_size != spec["download_bytes"]:
                    raise ValueError("Cached subset size mismatch")
                part.replace(target)
                print(f"REUSED cached supersets: {source.name} -> {target.name}", flush=True)
                return True
            finally:
                part.unlink(missing_ok=True)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            print(f"Ignoring invalid cached superset {source}: {exc}", file=sys.stderr)
    return False


def run_download(specs: list[dict], output_root: Path, issue: date, member: str,
                 *, retries: int = 2) -> list[Path]:
    """Save each variable/segment as an atomic concatenated GRIB2 and JSON inventory."""
    issue_tag = f"{issue:%Y%m%d}00"
    folder = output_root / str(issue.year) / issue_tag / member
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for spec in specs:
        segment_slug = "days01-10" if spec["segment"] == "Days:1-10" else "days11-16"
        # Selected forecast hours uniquely identify a file; avoids treating
        # a day-1 pilot as a completed 14-day data set.
        hours = [r["lead_h"] for r in spec["rows"]]
        tag = f"h{hours[0]:03d}-{hours[-1]:03d}_n{len(hours):02d}"
        stem = f"{spec['variable']}_{issue_tag}_{member}_{segment_slug}_{tag}"
        target = folder / f"{stem}.grib2"
        metadata = folder / f"{stem}.json"
        if target.is_file() and metadata.is_file():
            try:
                validate_concatenated_grib2(target, len(spec["rows"]))
                previous = json.loads(metadata.read_text(encoding="utf-8"))
                if (previous["source_url"] == spec["url"] and
                        previous["hours"] == hours and
                        target.stat().st_size == spec["download_bytes"]):
                    print(f"SKIP valid {target}")
                    paths.append(target)
                    continue
            except (ValueError, OSError, KeyError, json.JSONDecodeError):
                pass
        if _reuse_cached_superset(spec, folder, target, metadata, issue_tag, member):
            meta = {"source_url": spec["url"], "index_url": spec["idx_url"],
                    "issue_utc": issue_tag, "member": member, "segment": spec["segment"],
                    "variable": spec["variable"], "hours": hours,
                    "size_bytes": target.stat().st_size, "cache_reuse": True,
                    "rows": [{"hour": r["lead_h"], "byte_start": r["start"],
                              "byte_end": r["end"], "index_row": r["raw"]}
                             for r in spec["rows"]]}
            temporary_meta = metadata.with_suffix(".json.part")
            temporary_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary_meta.replace(metadata)
            paths.append(target)
            continue
        temp = target.with_name(target.name + ".part")
        success = False
        for attempt in range(retries + 1):
            try:
                temp.unlink(missing_ok=True)
                with temp.open("wb") as stream:
                    for row in spec["rows"]:
                        append_range(stream, spec["url"], row["start"], row["end"])
                validate_concatenated_grib2(temp, len(spec["rows"]))
                if temp.stat().st_size != spec["download_bytes"]:
                    raise IOError("Downloaded size differs from index estimate")
                temp.replace(target)
                meta = {"source_url": spec["url"], "index_url": spec["idx_url"],
                        "issue_utc": issue_tag, "member": member, "segment": spec["segment"],
                        "variable": spec["variable"], "hours": hours, "size_bytes": target.stat().st_size,
                        "rows": [{"hour": r["lead_h"], "byte_start": r["start"],
                                  "byte_end": r["end"], "index_row": r["raw"]}
                                 for r in spec["rows"]]}
                temporary_meta = metadata.with_suffix(".json.part")
                temporary_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                temporary_meta.replace(metadata)
                print(f"SAVED {target} ({len(hours)} fields, {target.stat().st_size:,} bytes)")
                paths.append(target)
                success = True
                break
            except (OSError, IOError, HTTPError, URLError, ValueError, RuntimeError) as e:
                temp.unlink(missing_ok=True)
                print(f"ERROR {spec['variable']} {spec['segment']}, attempt {attempt+1}: {e}", file=sys.stderr)
                if attempt < retries:
                    time.sleep(min(2 ** attempt * 2, 8))
        if not success:
            raise RuntimeError(f"Unable to download {spec['variable']} {spec['segment']} after {retries+1} tries")
    return paths


def _global_grid_indices(native_resolution: float, longitude_origin: float = 0.0
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Return exact ERA5 Atlantic nodes from NOAA's longitude convention.

    GDAL >= 3.4 may rewrap a 0..360 GRIB longitude axis into -180..180.
    The raw GRIB provided by the user actually opens with longitude -180,
    latitude +90. Accept either 0 or -180 as the first *cell center* and
    calculate indices using modular longitude arithmetic, without interpolation.
    """
    resolution = float(native_resolution)
    if not (np.isclose(resolution, 0.25) or np.isclose(resolution, 0.5)):
        raise ValueError(f"Unexpected GEFS resolution {native_resolution}")
    if not (abs(longitude_origin) < 1e-5 or abs(longitude_origin + 180.0) < 1e-5):
        raise ValueError(f"Unexpected GEFS longitude origin {longitude_origin}; expected 0 or -180")
    latitudes = np.linspace(80., 0., ATLANTIC_SHAPE[0])
    longitudes = np.linspace(-90., 0., ATLANTIC_SHAPE[1])
    row_indices = np.rint((90. - latitudes) / resolution).astype(int)
    col_indices = np.rint(np.mod(longitudes - longitude_origin, 360.) / resolution).astype(int)
    return row_indices, col_indices


def crop_global_to_atlantic(raster: np.ndarray, resolution: float,
                            longitude_origin: float = 0.0) -> np.ndarray:
    """Select the exact 161x181 Atlantic node grid from GEFS 0.25/0.5° data.

    The native GEFS/GDAL global longitudes may start at 0E or 180W. The chosen
    longitude convention must be taken from rasterio's pixel-center metadata.
    There is no interpolation, resampling or change in native values.
    """
    expected = (int(round(180.0 / resolution)) + 1,
                int(round(360.0 / resolution)))
    if raster.shape != expected:
        raise ValueError(f"Expected global GEFS grid {expected}, got {raster.shape}")
    rr, cc = _global_grid_indices(resolution, longitude_origin)
    if not (rr.min() >= 0 and rr.max() < raster.shape[0]
            and cc.min() >= 0 and cc.max() < raster.shape[1]):
        raise ValueError("Atlantic indices fall outside GEFS global grid")
    return np.asarray(raster[np.ix_(rr, cc)], dtype=np.float32)



def _decode_grib2_message(msg: bytes, variable: str, expected_hour: int, issue: date) -> np.ndarray:
    """Decode one original NOAA GRIB2 message and crop its 0.5-degree Atlantic grid.

    GDAL rasterio GRIB driver is used because it is already employed by the
    existing TIGGE converters. Check units, level, lead and issue date before
    accepting a field. Accumulations/averages use the validity time, not the
    potentially misleading GDAL GRIB_FORECAST_SECONDS key.
    """
    try:
        import rasterio
        from rasterio.io import MemoryFile
    except ImportError as exc:
        raise RuntimeError("Install rasterio: C:\\Python\\python.exe -m pip install -U rasterio") from exc
    with rasterio.Env(GRIB_NORMALIZE_UNITS="YES"):
        with MemoryFile(msg) as handle:
            with handle.open() as ds:
                if ds.driver != "GRIB" or ds.count != 1:
                    raise ValueError(f"Expected single-band GRIB2, got {ds.driver} {ds.count} bands")
                resolution = float(ds.res[0])
                if (not np.isclose(resolution, ds.res[1], atol=1e-6)
                        or resolution not in (0.25, 0.5)):
                    raise ValueError(f"Unsupported GEFS resolution {ds.res}")
                lon0, lat0 = (float(x) for x in ds.xy(0, 0))
                if (abs(lat0 - 90.0) > 1e-4 or
                        not (abs(lon0) < 1e-4 or abs(lon0 + 180.0) < 1e-4)):
                    raise ValueError(f"Unexpected GEFS global grid origin {(lon0, lat0)}")
                expected_shape = (int(round(180.0 / resolution)) + 1,
                                  int(round(360.0 / resolution)))
                if (ds.height, ds.width) != expected_shape:
                    raise ValueError(f"Unexpected GEFS global grid size {(ds.height, ds.width)}")
                rows, cols = _global_grid_indices(resolution, lon0)
                for row, col, exp_lat, exp_lon in (
                        (int(rows[0]), int(cols[0]), 80.0, -90.0),
                        (int(rows[-1]), int(cols[-1]), 0.0, 0.0)):
                    observed_lon, observed_lat = (float(x) for x in ds.xy(row, col))
                    delta_lon = ((observed_lon - exp_lon + 180.0) % 360.0) - 180.0
                    if abs(delta_lon) > 1e-4 or abs(observed_lat-exp_lat) > 1e-4:
                        raise ValueError(f"GEFS grid node {(row,col)} is "
                                         f"{(observed_lon,observed_lat)}, "
                                         f"expected {(exp_lon,exp_lat)}")
                info = ds.tags(1)
                name = info.get("GRIB_ELEMENT", "").upper()
                if name != VAR_SHORT_NAMES[variable]:
                    raise ValueError(f"Unexpected GRIB element {name!r}, expected {VAR_SHORT_NAMES[variable]}")
                expected_level = ("10-HTGL" if variable in ("ugrd_hgt", "vgrd_hgt")
                                  else "2-HTGL" if variable in ("tmp_2m", "spfh_2m")
                                  else "0-SFC")
                if info.get("GRIB_SHORT_NAME") != expected_level:
                    raise ValueError(f"Wrong GRIB level for {variable}: {info.get('GRIB_SHORT_NAME')!r}")
                from datetime import datetime, timezone
                ref_time = int(datetime(issue.year, issue.month, issue.day,
                                        tzinfo=timezone.utc).timestamp())
                if int(info.get("GRIB_REF_TIME", "-1")) != ref_time:
                    raise ValueError(f"GRIB initialization disagrees with issue {issue}: {info.get('GRIB_REF_TIME')}")
                if int(info.get("GRIB_VALID_TIME", "-1")) != ref_time + expected_hour * 3600:
                    raise ValueError(f"GRIB validity disagrees with forecast +{expected_hour}h")
                unit = info.get("GRIB_UNIT", "")
                if variable == "tmp_2m" and unit not in ("[C]", "[K]", "[deg C]"):
                    raise ValueError(f"Unexpected 2m temperature GRIB unit: {unit}")
                # Surface flux is ALREADY a time-averaged rate in W/m2.
                # It is NOT the accumulated J/m2 flux used by ERA5/TIGGE.
                if variable in FLUX_VARIABLES and "W" not in unit.upper():
                    raise ValueError(f"Unexpected flux unit {unit}")
                raster = ds.read(1, masked=True)
                raster = np.ma.filled(raster.astype(np.float32), np.nan)
                part = crop_global_to_atlantic(raster, resolution, lon0)
                if variable == "tmp_2m" and unit != "[K]":
                    part += np.float32(273.15)
                return part


def _iter_raw_messages(path: Path):
    """Yield one undecoded GRIB2 message at a time, with envelope validation."""
    with Path(path).open("rb") as fh:
        while True:
            hdr = fh.read(16)
            if not hdr:
                break
            if len(hdr) != 16 or hdr[:4] != b"GRIB" or hdr[7] != 2:
                raise ValueError(f"Bad GRIB2 message at {fh.tell() - len(hdr)} in {path}")
            length = int.from_bytes(hdr[8:16], "big")
            if length < 20:
                raise ValueError("Invalid GRIB2 message size")
            msg = hdr + fh.read(length - 16)
            if len(msg) != length or not msg.endswith(b"7777"):
                raise ValueError(f"Incomplete GRIB2 message in {path}")
            yield msg


def dewpoint_from_q2(q2: np.ndarray, pressure_pa: np.ndarray) -> np.ndarray:
    """Estimate 2m dewpoint in kelvin using q2 and forecast surface pressure.

    Treat q2 as mass specific humidity in kg/kg moist air (standard GRIB SPFH
    convention). e = p*q/(epsilon+(1-epsilon)*q); invert Bolton's approximate
    saturation vapour-pressure formula over water. This derived quantity is
    NOT a directly archived GEFS field and should be checked in the pilot.
    """
    q = np.asarray(q2, dtype=np.float64)
    p = np.asarray(pressure_pa, dtype=np.float64)
    valid = np.isfinite(q) & np.isfinite(p) & (q > 0) & (q < 0.15) & (p > 40000)
    e = np.where(valid, p * q / (0.622 + 0.378 * q), np.nan)
    ln = np.log(e / 611.2)
    result = 273.15 + 243.5 * ln / (17.67 - ln)
    return result.astype(np.float32)


def default_data_root() -> Path:
    """Read the project's canonical OceanFull DATA_ROOT (Windows or cluster)."""
    # Respect the single DATA_ROOT configuration shared by the entire project.
    # Do not derive this from the Git checkout directory or a machine-specific path.
    from project_paths import DATA_ROOT
    return Path(DATA_ROOT).expanduser()


def default_processed_dir() -> Path:
    """Return the persistent regional forecast folder under DATA_ROOT."""
    return default_outdir().parent / "processed"


def _output_path(root: Path, issue: date, member: str) -> Path:
    """Return the compressed daily atlas path for one issue and member."""
    tag = issue.strftime("%Y%m%d00")
    return Path(root) / str(issue.year) / tag / member / f"gefs_{tag}_{member}_daily_0p5.npz"


def _load_ocean_mask(data_root: Path) -> np.ndarray | None:
    """Read the project's binary mask when available; ocean is True."""
    for path in (data_root / "DATA" / "mask", data_root / "mask"):
        if path.exists():
            raw = path.read_bytes()
            size = int(np.prod(ATLANTIC_SHAPE))
            if len(raw) < size:
                raise ValueError(f"Too-short ERA5 ocean mask: {path}")
            return np.frombuffer(raw[:size], dtype=np.bool_).reshape(ATLANTIC_SHAPE).copy()
    return None


def _load_points(points_file: Path) -> list[dict]:
    """Load 15 research sites and prove that their ERA5-grid indices are exact."""
    obj = json.loads(Path(points_file).read_text(encoding="utf-8"))
    points = obj["points"]
    if len(points) != 15 or len({p["id"] for p in points}) != 15:
        raise ValueError("Expected exactly 15 distinct sites in points_15.json")
    for pt in points:
        y, x = int(pt["grid_y"]), int(pt["grid_x"])
        if not (0 <= y < 161 and 0 <= x < 181):
            raise ValueError(f"Point {pt['id']} has invalid grid index")
        if abs(float(pt["lat_deg"]) - (80. - y / 2)) > 1e-5:
            raise ValueError(f"Point {pt['id']} latitude differs from ERA5-grid coordinate")
        if abs(float(pt["lon_deg"]) - (-90. + x / 2)) > 1e-5:
            raise ValueError(f"Point {pt['id']} longitude differs from ERA5-grid coordinate")
    return points


def process_regional_fields(specs: list[dict], paths: list[Path], issue: date, member: str,
                            output_root: Path, points_file: Path, data_root: Path,
                            *, overwrite: bool = False) -> Path:
    """Aggregate seven NOAA variables to daily maps and 15 research points.

    Input is already restricted to the seven named variables and needed lead
    times. Fluxes use four non-overlapping 6h interval means per day, while
    atmospheric values are the mean of four instantaneous 6-hourly samples.
    No forecast uses future ERA5 observations. Native GEFS signs are preserved.

    Output fields shape: [14,161,181,8]; channels include 7 native fields
    and a derived dewpoint estimate, but NOT SST.
    """
    if {s["variable"] for s in specs} != set(VARIABLES) or sorted({r["lead_h"] for s in specs for r in s["rows"]})[-1] != 336:
        raise ValueError("Full 7-variable, 14-day forecast required for regional conversion")
    target = _output_path(output_root, issue, member)
    if target.is_file() and not overwrite:
        verify_regional_file(target, points_file)
        if not target.with_suffix(".json").is_file():
            raise ValueError(f"Forecast exists but provenance metadata is missing: {target}")
        return target
    points = _load_points(points_file)
    mask = _load_ocean_mask(data_root)
    partial = {k: np.zeros((14, *ATLANTIC_SHAPE), dtype=np.float64) for k in VARIABLES}
    counts = {k: np.zeros(14, dtype=np.int32) for k in VARIABLES}
    if len(paths) != len(specs):
        raise ValueError("Downloaded GRIB filenames do not match planned segments")
    for spec, source in zip(specs, paths):
        variable = spec["variable"]
        rows = spec["rows"]
        received = 0
        for grib, row in zip(_iter_raw_messages(source), rows):
            hour = int(row["lead_h"])
            day = (hour - 1) // 24
            if not 0 <= day < 14:
                raise ValueError(f"Lead hour +{hour} belongs outside 14-day horizon")
            if variable in FLUX_VARIABLES and hour % 6 != 0:
                # Compatibility: older cached pilots include interleaved 3h means.
                # Never average those overlapping means into daily 6h means.
                received += 1
                continue
            x = _decode_grib2_message(grib, variable, hour, issue)
            valid = np.isfinite(x)
            if mask is not None and np.any(~np.isfinite(x)[mask]):
                raise ValueError(f"Missing forecast ocean-grid values: {variable} +{hour}h")
            if not np.all(valid):
                # Land/ice masks are kept as NaN in final fields; we enforce
                # finite values only on research-ocean points and ocean mask.
                x = np.where(valid, x, np.nan)
            partial[variable][day] += x
            counts[variable][day] += 1
            received += 1
        if received != len(rows):
            raise ValueError(f"Expected {len(rows)} GRIB messages in {source}, got {received}")
        print(f"DECODED {variable} {spec['segment']}: {received} fields", flush=True)
    expected_flux = np.asarray([4] * 14)
    expected_met = np.asarray([4] * 14)
    fields = {}
    for variable in VARIABLES:
        expected = expected_flux if variable in FLUX_VARIABLES else expected_met
        if not np.array_equal(counts[variable], expected):
            raise ValueError(f"Wrong daily record counts for {variable}: {counts[variable]} vs {expected}")
        fields[VAR_TO_FIELD[variable]] = (partial[variable] / counts[variable][:, None, None]).astype(np.float32)
    fields["d2m_est"] = dewpoint_from_q2(fields["q2"], fields["sp"])
    data = np.stack([fields[k] for k in FIELD_NAMES], axis=-1)
    y = np.asarray([int(p["grid_y"]) for p in points], dtype=int)
    x = np.asarray([int(p["grid_x"]) for p in points], dtype=int)
    picked = data[:, y, x, :].copy()
    if not np.isfinite(picked).all():
        raise ValueError("Non-finite GEFS data at selected 15 points")
    if mask is not None and not mask[y, x].all():
        raise ValueError("One or more of the 15 research sites are outside ERA5 ocean mask")
    output_metadata = {
        "dataset": "NOAA GEFSv12 Reforecast", "issue_date_utc": issue.isoformat(),
        "issue_hour_utc": "00:00", "member": member,
        "field_names": FIELD_NAMES, "field_units": FIELD_UNITS,
        "grid_shape": ATLANTIC_SHAPE, "latitude": "80N..0N, step -0.5",
        "longitude": "90W..0E, step +0.5, last node from NOAA 0E wrap",
        "date_alignment": "forecast day 1=[issue00,issue+24h]; day14=[+312h,+336h]",
        "flux_method": "GEFS native W m-2 means: average of four non-overlapping 6h interval means per day; no 3h/6h overlap",
        "met_method": "arithmetic mean of +6,+12,+18,+24h samples in each UTC day",
        "flux_sign": "native NOAA convention, NOT automatically matched to downward-positive ERA5",
        "d2m_est": "derived from forecast q2/sp using saturation vapour pressure over water",
        "sst": "NOT PRESENT; GEFS skin temperature is not silently substituted for ERA5 SST",
        "raw_grib_file_count": len(paths), "raw_grib_bytes": sum(Path(x).stat().st_size for x in paths),
        "ocean_mask_available": mask is not None,
        "point_statistics": {name: {"minimum": float(np.min(picked[..., k])),
                                    "maximum": float(np.max(picked[..., k])),
                                    "mean": float(np.mean(picked[..., k]))}
                             for k, name in enumerate(FIELD_NAMES)},
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    temp.unlink(missing_ok=True)
    dates = np.asarray([(issue + timedelta(days=d)).isoformat() for d in range(14)])
    with temp.open("wb") as stream:
        np.savez_compressed(stream, fields=data, points=picked,
                            field_names=np.asarray(FIELD_NAMES), units=np.asarray(FIELD_UNITS),
                            dates=dates, issue_date=issue.isoformat(), member=member,
                            latitudes=np.linspace(80, 0, 161).astype(np.float32),
                            longitudes=np.linspace(-90, 0, 181).astype(np.float32),
                            point_ids=np.asarray([p["id"] for p in points]),
                            ocean_mask=mask if mask is not None else np.ones(ATLANTIC_SHAPE, dtype=bool))
    verify_regional_file(temp, points_file)
    temp.replace(target)
    metapath = target.with_suffix(".json")
    tmpmeta = metapath.with_suffix(".json.tmp")
    tmpmeta.write_text(json.dumps(output_metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    tmpmeta.replace(metapath)
    print(f"REGIONAL {target}: {target.stat().st_size / 1024**2:.2f} MiB", flush=True)
    return target


def verify_regional_file(path: Path, points_file: Path) -> dict:
    """Verify the compressed output has correct dimensions, points and dates."""
    p = Path(path)
    points = _load_points(points_file)
    with np.load(p, allow_pickle=False) as payload:
        fields = payload["fields"]
        points_array = payload["points"]
        keys = list(payload["field_names"])
        dates = list(payload["dates"])
        latitude = payload["latitudes"]
        longitude = payload["longitudes"]
        mask = payload["ocean_mask"]
        if fields.shape != (14, 161, 181, len(FIELD_NAMES)):
            raise ValueError(f"Incorrect forecast map dimensions: {fields.shape}")
        if points_array.shape != (14, 15, len(FIELD_NAMES)):
            raise ValueError(f"Incorrect point forecast dimensions: {points_array.shape}")
        if keys != list(FIELD_NAMES):
            raise ValueError(f"Wrong field names in regional archive: {keys}")
        if len(dates) != 14 or len(set(dates)) != 14:
            raise ValueError("Forecast dates are incomplete or duplicated")
        if mask.shape != ATLANTIC_SHAPE:
            raise ValueError("Invalid ocean mask")
        if not np.allclose(latitude, np.linspace(80, 0, 161), atol=1e-6):
            raise ValueError("Unexpected latitude axis")
        if not np.allclose(longitude, np.linspace(-90, 0, 181), atol=1e-6):
            raise ValueError("Unexpected longitude axis")
        y = np.asarray([int(p["grid_y"]) for p in points])
        x = np.asarray([int(p["grid_x"]) for p in points])
        if not np.allclose(fields[:, y, x, :], points_array, equal_nan=True, atol=1e-5):
            raise ValueError("Research-point arrays do not match stored forecast maps")
        if not np.isfinite(points_array).all():
            raise ValueError("Non-finite values in saved research-point forecasts")
        date_obj = date.fromisoformat(str(payload["issue_date"].item()))
        if dates != [(date_obj + timedelta(days=i)).isoformat() for i in range(14)]:
            raise ValueError("Forecast date array does not match issue time")
        return {"issue_date": str(date_obj), "member": str(payload["member"].item()),
                "bytes": p.stat().st_size,
                "flux_means_15_points": np.nanmean(points_array[..., :2], axis=(0, 1)).tolist(),
                "size_mib": p.stat().st_size / 1024**2}


def _all_issue_dates(month: str | None, day: str) -> list[date]:
    """Enumerate the requested daily 00UTC forecast initializations."""
    if month:
        hit = re.fullmatch(r"(20\d{2})-(\d{2})", month)
        if not hit:
            raise ValueError("--month must be YYYY-MM")
        year, mon = int(hit[1]), int(hit[2])
        if not 1 <= mon <= 12:
            raise ValueError("Invalid calendar month")
        return [date(year, mon, d) for d in range(1, calendar.monthrange(year, mon)[1]+1)]
    return [date.fromisoformat(day)]


def _parse_members(expression: str) -> tuple[str, ...]:
    """Parse and validate selected canonical control and perturbed members."""
    vals = tuple(dict.fromkeys(x.strip() for x in expression.split(",")))
    if not vals or any(not re.fullmatch(r"(?:c00|p0[1-4])", x) for x in vals):
        raise ValueError("Members must be c00,p01,p02,p03,p04 (comma-separated)")
    return vals


def _drop_verified_source_files(paths: list[Path]) -> None:
    """Remove only verified temporary source files after regional output exists."""
    for path in paths:
        Path(path).unlink(missing_ok=True)
        Path(path).with_suffix(".json").unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    """Run NOAA monthly pipeline; default is SAFE inspection of one example.

    --month 2017-03 --execute --max-issues 1 --members c00  tests one issue.
    --month 2017-03 --execute                             downloads entire month.
    --verify                                               audits regional outputs without downloading.
    Old --date/--days/--execute behaviour remains a flux-only download.
    """
    parser = argparse.ArgumentParser(description="GEFSv12 monthly 0.5deg Atlantic forecast archive")
    parser.add_argument("--date", default="2017-03-14", help="Single issue date; old pilot default")
    parser.add_argument("--month", default=None, help="All dates of a calendar month, e.g. 2017-03")
    parser.add_argument("--members", default=None, help="c00,p01,p02,p03,p04; default month=all five, date=c00")
    parser.add_argument("--member", default="c00", help="Deprecated single-issue member option")
    parser.add_argument("--days", default=None, help="UTC forecast days (month default 1-14)")
    parser.add_argument("--variables", nargs="+", choices=VARIABLES, default=None)
    parser.add_argument("--out", type=Path, default=default_outdir(), help="Raw GRIB cache")
    parser.add_argument("--processed", type=Path, default=default_processed_dir(), help="Persistent regional fields")
    parser.add_argument("--data-root", type=Path, default=default_data_root(),
                        help="Existing OceanFull data root, for DATA/mask")
    parser.add_argument("--points-json", type=Path,
                        default=Path(__file__).resolve().parent / "points_15.json")
    parser.add_argument("--execute", action="store_true", help="Allow actual HTTPS downloads")
    parser.add_argument("--verify", action="store_true", help="Audit regional outputs, offline")
    parser.add_argument("--keep-grib", action="store_true", help="Do not delete downloaded global GRIB2")
    parser.add_argument("--max-issues", type=int, default=0, help="Limit forecast dates (0=all)")
    parser.add_argument("--start-day", type=int, default=1,
                        help="For --month, first calendar day to consider (default 1); "
                             "use 14 to reproduce the previously working pilot date")
    parser.add_argument("--missing-policy", choices=("skip", "fail"), default="skip",
                        help="For --month, continue after an actual NOAA 404 (default skip), "
                             "or stop immediately (fail). Missing issues are always reported.")
    parser.add_argument("--retries", type=int, default=2)
    args = parser.parse_args(argv)
    if args.max_issues < 0 or args.retries < 0 or not 1 <= args.start_day <= 31:
        parser.error("--max-issues and --retries must be nonnegative; --start-day must be 1..31")
    if not args.month and args.start_day != 1:
        parser.error("--start-day requires --month")
    try:
        issues = _all_issue_dates(args.month, args.date)
        if args.month:
            issues = [issued for issued in issues if issued.day >= args.start_day]
        if args.max_issues:
            issues = issues[:args.max_issues]
        if not issues or issues[0] < date(2000,1,1) or issues[-1] > date(2019,12,31):
            raise ValueError("The NOAA GEFSv12 retrospective archive is 2000..2019")
        member_string = args.members or (",".join(MEMBERS) if args.month else args.member)
        members = _parse_members(member_string)
        days = parse_days(args.days or ("1-14" if args.month else "1"))
        variables = tuple(args.variables or (VARIABLES if args.month else FLUX_VARIABLES))
        if args.month and (days != list(range(1,15)) or set(variables) != set(VARIABLES)) and args.execute:
            raise ValueError("Month pipeline requires ALL seven variables and forecast days 1..14")
    except ValueError as exc:
        parser.error(str(exc))
    print(f"GEFSv12: {len(issues)} issue dates, members={members}; forecast days={days}")
    print(f"Variables={variables}; processed={args.processed}; raw cache={args.out}")
    if args.verify:
        successes, missing, total_bytes = 0, [], 0
        for issue in issues:
            for member in members:
                output = _output_path(args.processed, issue, member)
                if not output.exists():
                    missing.append(f"{issue}:{member}")
                    continue
                check = verify_regional_file(output, args.points_json)
                successes += 1
                total_bytes += check["bytes"]
        print(f"VERIFICATION: {successes}/{len(issues)*len(members)} complete; "
              f"compressed total={total_bytes/1024**3:.2f} GiB")
        if missing:
            print("MISSING: " + ", ".join(missing[:30]))
            if len(missing)>30: print(f"... and {len(missing)-30} more")
        return 1 if missing else 0
    if not args.execute:
        print("INSPECTION ONLY: search for the FIRST complete issue/member in the "
              "selected period; no GRIBs are downloaded.", flush=True)
        missing = []
        for issue in issues:
            try:
                specs = plan_download(issue, members[0], days, variables)
            except MissingGEFSObject as exc:
                print(f"MISSING {exc}", flush=True)
                missing.append(exc)
                if args.month:
                    _update_availability(args.processed, args.month, issue, members[0],
                                         "noaa_404", {"variable": exc.variable,
                                                      "segment": exc.segment, "url": exc.url})
                if args.missing_policy == "fail":
                    return 2
                continue
            except (HTTPError, URLError, TimeoutError, OSError) as exc:
                print(f"NETWORK/API ERROR {issue} {members[0]}: {exc}", file=sys.stderr)
                print("This is NOT evidence that NOAA lacks the issue. "
                      "Retry without deleting files.", file=sys.stderr)
                return 1
            except (ValueError, RuntimeError) as exc:
                print(f"INVALID NOAA FORMAT {issue} {members[0]}: {exc}", file=sys.stderr)
                return 1
            total = sum(s["download_bytes"] for s in specs)
            print(f"AVAILABLE complete sample: {issue} {members[0]}")
            for spec in specs:
                print(f"  {spec['variable']:10s} {spec['segment']:11s}: "
                      f"{len(spec['rows']):2d} fields, "
                      f"{spec['download_bytes']/1024**2:.2f} MiB")
            print(f"EXACT for this one issue/member: {total/1024**2:.2f} MiB; "
                  f"NAIVE MONTH EXTRAPOLATION (not measured): "
                  f"{total*len(issues)*len(members)/1024**3:.2f} GiB")
            if missing:
                print(f"WARNING: {len(missing)} earlier issue(s) unavailable; "
                      f"see availability manifest under {args.processed / 'availability'}")
            print("Add --execute to download and process. "
                  "For a known issue use --start-day 14 --max-issues 1 --members c00.")
            return 0
        print("ERROR: No complete example found in the requested period. "
              "See the missing URLs above and verify the NOAA archive.", file=sys.stderr)
        return 2

    full_pipeline = bool(args.month)
    completed, skipped, errors, network_bytes = 0, 0, 0, 0
    missing = []
    for index, issue in enumerate(issues, 1):
        for member in members:
            output = _output_path(args.processed, issue, member)
            if full_pipeline and output.is_file():
                try:
                    verify_regional_file(output, args.points_json)
                    if not output.with_suffix(".json").exists():
                        raise ValueError("Metadata JSON is missing")
                    print(f"SKIP completed regional forecast: {issue} {member}")
                    _update_availability(args.processed, args.month, issue, member,
                                         "verified_local", {"output": str(output)})
                    skipped += 1
                    continue
                except Exception as exc:
                    print(f"INVALID existing output {output}: {exc}", file=sys.stderr)
                    return 1  # fail closed, do not delete or overwrite data
            try:
                print(f"ISSUE {index}/{len(issues)} {issue} {member}", flush=True)
                specs = plan_download(issue, member, days, variables)
                paths = run_download(specs, args.out, issue, member, retries=args.retries)
                network_bytes += sum(s["download_bytes"] for s in specs)
                if full_pipeline:
                    saved = process_regional_fields(specs, paths, issue, member, args.processed,
                                                    args.points_json, args.data_root)
                    verify_regional_file(saved, args.points_json)
                    if not args.keep_grib:
                        _drop_verified_source_files(paths)
                    _update_availability(args.processed, args.month, issue, member,
                                         "complete", {"output": str(saved),
                                                      "bytes": saved.stat().st_size})
                completed += 1
            except MissingGEFSObject as exc:
                missing.append(exc)
                print(f"MISSING {exc}", file=sys.stderr, flush=True)
                if full_pipeline:
                    _update_availability(args.processed, args.month, issue, member,
                                         "noaa_404", {"variable": exc.variable,
                                                      "segment": exc.segment, "url": exc.url})
                if args.missing_policy == "fail" or not full_pipeline:
                    return 2
                continue
            except Exception as exc:
                errors += 1
                print(f"FAILED issue={issue}, member={member}: {exc}", file=sys.stderr)
                print("Other valid forecasts remain untouched. Network/decoder errors "
                      "are not treated as missing NOAA data.", file=sys.stderr)
                return 1
    print(f"SUMMARY: completed={completed}, skipped={skipped}, "
          f"missing_404={len(missing)}, errors={errors}; "
          f"planned bytes (including cache hits)={network_bytes:,}")
    if missing:
        print(f"INCOMPLETE MONTH: see manifest "
              f"{_availability_manifest(args.processed, args.month)}", flush=True)
    return 2 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
