# SPDX-FileCopyrightText: 2026 Alex Gee
# SPDX-License-Identifier: GPL-3.0-or-later
"""Embedded GPS extraction, COLMAP PosePrior writing, and metric Sim(3) alignment (issue #7).

Supports extracting GPS coordinates from:
  1. Image EXIF metadata (JPEG, TIFF, and Adobe DNG — pure-Python IFD parser
     with Pillow fallback; zero extra dependencies).
  2. Insta360 ``.insv`` / ``.mp4`` binary telemetry trailer (record type 0x04).
  3. External or embedded sidecar logs: GPX (``.gpx``), DJI/action-cam SRT
     (``.srt`` or embedded subtitle stream via ffmpeg), CSV (``.csv``), and
     QuickTime ISO-6709 ``location`` tags.

Uses extracted GPS fixes for:
  - Writing WGS84 ``PosePrior`` entries into COLMAP's ``database.db`` so
    ``pycolmap.match_spatial`` can pair spatially nearby views.
  - Robust RANSAC + Umeyama Sim(3) alignment of the solved COLMAP sparse
    reconstruction into a right-handed metric frame (1.0 unit = 1.0 real-world
    meter, aligned so LichtFeld Studio opens right-side up with +Y = Up,
    +X = East, -Z = North).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
import json
import logging
import math
import os
from pathlib import Path
import re
import struct
import subprocess
from typing import Callable, Iterable, Mapping, Optional, Sequence
import xml.etree.ElementTree as ET

import numpy as np

logger = logging.getLogger(__name__)

# WGS84 ellipsoid constants
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)

# Insta360 trailing metadata magic (32 ASCII hex bytes at end of .insv/.mp4)
_INSTA360_MAGIC = b"8db42d694ccc418790edff439fe026bf"
_INSTA360_GPS_RECORD_TYPE = 0x04
_INSTA360_GPS_STRUCT = struct.Struct("<dcdcdcddd")  # 53 bytes


@dataclass(frozen=True)
class GpsFix:
    """Single WGS84 geographic position fix."""

    latitude: float                 # Degrees (+North, -South)
    longitude: float                # Degrees (+East, -West)
    altitude: float = 0.0           # Meters above sea level / ellipsoid
    timestamp_sec: Optional[float] = None
    source: str = ""

    def is_valid(self) -> bool:
        if not (math.isfinite(self.latitude) and math.isfinite(self.longitude) and math.isfinite(self.altitude)):
            return False
        if not (-90.0 <= self.latitude <= 90.0 and -180.0 <= self.longitude <= 180.0):
            return False
        if abs(self.latitude) < 1e-7 and abs(self.longitude) < 1e-7:
            return False
        return True


@dataclass(frozen=True)
class GpsAlignmentReport:
    """Summary of metric Sim(3) GPS alignment applied to a reconstruction."""

    origin_lat: float
    origin_lon: float
    origin_alt: float
    matched_cameras: int
    inlier_cameras: int
    scale: float
    median_error_m: float
    rmse_error_m: float
    max_error_m: float
    rotation_3x3: list[list[float]]
    translation_3: list[float]

    def to_dict(self) -> dict:
        return {
            "origin_wgs84": {
                "latitude": self.origin_lat,
                "longitude": self.origin_lon,
                "altitude": self.origin_alt,
            },
            "coordinate_frame": "colmap_edn_meters (X=East, Y=Down, Z=North; OpenGL: X=East, Y=Up, -Z=North)",
            "matched_cameras": self.matched_cameras,
            "inlier_cameras": self.inlier_cameras,
            "scale_factor": self.scale,
            "median_error_m": self.median_error_m,
            "rmse_error_m": self.rmse_error_m,
            "max_error_m": self.max_error_m,
            "sim3": {
                "scale": self.scale,
                "rotation": self.rotation_3x3,
                "translation": self.translation_3,
            },
        }


# ---------------------------------------------------------------------------
# WGS84 Geodetic -> ECEF -> Metric Local ENU / COLMAP-EDN
# ---------------------------------------------------------------------------

def wgs84_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> np.ndarray:
    """Convert WGS84 geodetic (deg, deg, m) to ECEF (X, Y, Z) in meters."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lon = math.sin(lon)
    cos_lon = math.cos(lon)
    N = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    x = (N + alt_m) * cos_lat * cos_lon
    y = (N + alt_m) * cos_lat * sin_lon
    z = (N * (1.0 - _WGS84_E2) + alt_m) * sin_lat
    return np.array([x, y, z], dtype=np.float64)


def wgs84_to_enu(
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
    ref_lat: float,
    ref_lon: float,
    ref_alt: float,
) -> np.ndarray:
    """Convert WGS84 to local tangent-plane East-North-Up (meters)."""
    p = wgs84_to_ecef(lat_deg, lon_deg, alt_m)
    p0 = wgs84_to_ecef(ref_lat, ref_lon, ref_alt)
    d = p - p0

    lat0 = math.radians(ref_lat)
    lon0 = math.radians(ref_lon)
    slat, clat = math.sin(lat0), math.cos(lat0)
    slon, clon = math.sin(lon0), math.cos(lon0)

    e = -slon * d[0] + clon * d[1]
    n = -slat * clon * d[0] - slat * slon * d[1] + clat * d[2]
    u = clat * clon * d[0] + clat * slon * d[1] + slat * d[2]
    return np.array([e, n, u], dtype=np.float64)


def enu_to_colmap_metric(enu: np.ndarray) -> np.ndarray:
    """Map metric ENU (East, North, Up) -> right-handed COLMAP EDN (East, -Up, North).

    Proper rotation (det = +1) preserving exact meter distances. After
    ``transforms_writer`` applies ``diag(1, -1, -1)`` for LichtFeld Studio's
    OpenGL convention, this maps cleanly to ``(East, +Up, -North)`` so the
    scene loads right-side up and at 1:1 metric scale.
    """
    arr = np.asarray(enu, dtype=np.float64)
    if arr.ndim == 1:
        return np.array([arr[0], -arr[2], arr[1]], dtype=np.float64)
    out = np.empty_like(arr)
    out[:, 0] = arr[:, 0]
    out[:, 1] = -arr[:, 2]
    out[:, 2] = arr[:, 1]
    return out


# ---------------------------------------------------------------------------
# EXIF GPS Parser (JPEG, TIFF, Adobe DNG — pure Python + Pillow fallback)
# ---------------------------------------------------------------------------

def _dms_to_deg(dms: Sequence[float], ref: str) -> float:
    deg = float(dms[0]) + float(dms[1]) / 60.0 + float(dms[2]) / 3600.0
    if str(ref).strip().upper() in ("S", "W"):
        deg = -abs(deg)
    return deg


def _parse_tiff_gps_ifd(tiff_bytes: bytes) -> Optional[GpsFix]:
    """Parse GPSInfo IFD (tag 0x8825) directly from TIFF/EXIF/DNG header bytes."""
    if len(tiff_bytes) < 8:
        return None
    byte_order = tiff_bytes[:2]
    if byte_order == b"II":
        endian = "<"
    elif byte_order == b"MM":
        endian = ">"
    else:
        return None
    magic = struct.unpack_from(f"{endian}H", tiff_bytes, 2)[0]
    if magic != 42:
        return None
    ifd0_off = struct.unpack_from(f"{endian}I", tiff_bytes, 4)[0]

    def _read_ifd(offset: int) -> dict[int, tuple[int, int, bytes, int]]:
        if offset <= 0 or offset + 2 > len(tiff_bytes):
            return {}
        count = struct.unpack_from(f"{endian}H", tiff_bytes, offset)[0]
        entries: dict[int, tuple[int, int, bytes, int]] = {}
        pos = offset + 2
        for _ in range(count):
            if pos + 12 > len(tiff_bytes):
                break
            tag, typ, cnt = struct.unpack_from(f"{endian}HHI", tiff_bytes, pos)
            val_bytes = tiff_bytes[pos + 8:pos + 12]
            val_off = struct.unpack_from(f"{endian}I", tiff_bytes, pos + 8)[0]
            entries[tag] = (typ, cnt, val_bytes, val_off)
            pos += 12
        return entries

    ifd0 = _read_ifd(ifd0_off)
    if 0x8825 not in ifd0:
        return None
    gps_ifd_off = ifd0[0x8825][3]
    gps = _read_ifd(gps_ifd_off)
    if not gps:
        return None

    def _read_ascii(tag: int) -> str:
        if tag not in gps:
            return ""
        _typ, cnt, val_bytes, val_off = gps[tag]
        raw = val_bytes[:cnt] if cnt <= 4 else tiff_bytes[val_off:val_off + cnt]
        return raw.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()

    def _read_rationals(tag: int) -> list[float]:
        if tag not in gps:
            return []
        typ, cnt, _val_bytes, val_off = gps[tag]
        if typ not in (5, 10) or cnt <= 0:
            return []
        fmt = f"{endian}II" if typ == 5 else f"{endian}ii"
        vals: list[float] = []
        for i in range(cnt):
            off = val_off + i * 8
            if off + 8 > len(tiff_bytes):
                break
            num, den = struct.unpack_from(fmt, tiff_bytes, off)
            vals.append(float(num) / float(den) if den != 0 else 0.0)
        return vals

    lat_dms = _read_rationals(2)
    lon_dms = _read_rationals(4)
    if len(lat_dms) != 3 or len(lon_dms) != 3:
        return None
    lat_ref = _read_ascii(1) or "N"
    lon_ref = _read_ascii(3) or "E"
    lat = _dms_to_deg(lat_dms, lat_ref)
    lon = _dms_to_deg(lon_dms, lon_ref)

    alt = 0.0
    alt_vals = _read_rationals(6)
    if alt_vals:
        alt = alt_vals[0]
        if 5 in gps:
            alt_ref = gps[5][2][0]
            if alt_ref == 1:
                alt = -abs(alt)

    fix = GpsFix(latitude=lat, longitude=lon, altitude=alt, source="exif")
    return fix if fix.is_valid() else None


def _extract_jpeg_exif_bytes(path: Path) -> Optional[bytes]:
    with path.open("rb") as f:
        if f.read(2) != b"\xff\xd8":
            return None
        while True:
            hdr = f.read(2)
            if len(hdr) < 2 or hdr[0] != 0xFF:
                break
            marker = hdr[1]
            if marker == 0xDA or marker == 0xD9:  # SOS / EOI
                break
            if marker == 0xFF:
                f.seek(-1, os.SEEK_CUR)
                continue
            seg_len_bytes = f.read(2)
            if len(seg_len_bytes) < 2:
                break
            seg_len = struct.unpack(">H", seg_len_bytes)[0]
            if seg_len < 2:
                break
            if marker == 0xE1:  # APP1
                payload = f.read(seg_len - 2)
                if payload.startswith(b"Exif\x00\x00"):
                    return payload[6:]
            else:
                f.seek(seg_len - 2, os.SEEK_CUR)
    return None


def extract_exif_gps(path: str | Path) -> Optional[GpsFix]:
    """Extract WGS84 GPS coordinates from JPEG, TIFF, or DNG EXIF metadata."""
    p = Path(path)
    if not p.is_file():
        return None

    try:
        with p.open("rb") as f:
            head = f.read(4)
        if head[:2] == b"\xff\xd8":
            exif_bytes = _extract_jpeg_exif_bytes(p)
            if exif_bytes:
                fix = _parse_tiff_gps_ifd(exif_bytes)
                if fix is not None:
                    return fix
        elif head in (b"II*\x00", b"MM\x00*"):
            # TIFF / DNG: read up to 4 MiB header (covers all standard IFDs
            # without loading a 150 MB 16-bit raw image payload into RAM)
            with p.open("rb") as f:
                header_bytes = f.read(4 * 1024 * 1024)
            fix = _parse_tiff_gps_ifd(header_bytes)
            if fix is not None:
                return fix
    except Exception as exc:
        logger.debug("Binary EXIF GPS parse failed for %s: %s", p.name, exc)

    # Pillow fallback
    try:
        from PIL import Image
        with Image.open(p) as im:
            exif = im.getexif()
            gps_ifd = exif.get_ifd(0x8825) if exif else None
            if gps_ifd and 2 in gps_ifd and 4 in gps_ifd:
                lat = _dms_to_deg([float(v) for v in gps_ifd[2]], str(gps_ifd.get(1, "N")))
                lon = _dms_to_deg([float(v) for v in gps_ifd[4]], str(gps_ifd.get(3, "E")))
                alt = float(gps_ifd.get(6, 0.0))
                alt_ref = gps_ifd.get(5, 0)
                if isinstance(alt_ref, (bytes, bytearray)):
                    alt_ref = alt_ref[0] if alt_ref else 0
                if int(alt_ref) == 1:
                    alt = -abs(alt)
                fix = GpsFix(latitude=lat, longitude=lon, altitude=alt, source="exif")
                if fix.is_valid():
                    return fix
    except Exception:
        pass
    return None


def collect_folder_exif_gps(image_paths: Iterable[str | Path]) -> dict[str, GpsFix]:
    """Extract EXIF GPS from a collection of image paths, keyed by filename and stem."""
    found: dict[str, GpsFix] = {}
    for p in image_paths:
        path = Path(p)
        fix = extract_exif_gps(path)
        if fix is not None:
            found[path.name] = fix
            found.setdefault(path.stem, fix)
    return found


# ---------------------------------------------------------------------------
# Video & Sidecar GPS Parsers (Insta360 .insv, GPX, SRT, CSV, MP4/ffprobe)
# ---------------------------------------------------------------------------

def extract_insta360_gps(video_path: str | Path) -> list[GpsFix]:
    """Parse embedded GPS telemetry from an Insta360 ``.insv`` / ``.mp4`` trailer.

    Insta360 cameras append a trailing metadata section terminated by the
    32-byte ASCII magic ``8db42d694ccc418790edff439fe026bf``, preceded by
    a 4-byte version and 4-byte total trailer size, containing back-to-front
    tagged records where ``record_type == 0x04`` holds 53-byte GPS fixes:
    ``<d c d c d c d d d`` (timestamp, status, lat, N/S, lon, E/W, alt, speed, track).
    """
    p = Path(video_path)
    if not p.is_file():
        return []
    file_size = p.stat().st_size
    if file_size < 72:
        return []

    fixes: list[GpsFix] = []
    try:
        with p.open("rb") as f:
            f.seek(file_size - 72)
            tail = f.read(72)
            if not tail.endswith(_INSTA360_MAGIC):
                return []
            # Last 40 bytes before magic hold trailer_size (uint32) at -40..-36
            # (layout: ... [records] [extra_size:4][version:4][magic:32] or
            # [extra_size:4][magic:32] depending on camera generation).
            # Walk records backwards starting just before the 40-byte footer.
            footer_start = file_size - 72
            # Detect standard 32-byte magic + 4-byte version + 4-byte total_size = 40 bytes
            # or 32-byte magic + 4-byte total_size + 4-byte version (little-endian).
            meta_size_a, ver_a = struct.unpack_from("<II", tail, 32)
            # Standard Insta360 trailer: last 40 bytes = [total_size:4][version:4][magic:32]
            if 40 < meta_size_a <= file_size and ver_a <= 10:
                trailer_start = file_size - meta_size_a
                pos = file_size - 40
            else:
                # Fallback: check 36-byte footer [total_size:4][magic:32]
                meta_size_b = struct.unpack_from("<I", tail, 36)[0]
                if 36 < meta_size_b <= file_size:
                    trailer_start = file_size - meta_size_b
                    pos = file_size - 36
                else:
                    return []

            # Walk records backwards: each record ends with [format:1][id:1][size:4] (6 bytes)
            while pos - 6 >= trailer_start:
                f.seek(pos - 6)
                rec_hdr = f.read(6)
                if len(rec_hdr) < 6:
                    break
                rec_fmt, rec_id, rec_size = struct.unpack("<BBI", rec_hdr)
                rec_data_start = pos - 6 - rec_size
                if rec_size == 0 or rec_data_start < trailer_start:
                    break
                if rec_id == _INSTA360_GPS_RECORD_TYPE and rec_size >= _INSTA360_GPS_STRUCT.size:
                    f.seek(rec_data_start)
                    payload = f.read(rec_size)
                    step = _INSTA360_GPS_STRUCT.size
                    for off in range(0, len(payload) - step + 1, step):
                        ts, status, lat, ns, lon, ew, alt, _spd, _trk = (
                            _INSTA360_GPS_STRUCT.unpack_from(payload, off)
                        )
                        if status not in (b"A", b"\x01"):
                            continue
                        if ns.upper() == b"S":
                            lat = -abs(lat)
                        if ew.upper() == b"W":
                            lon = -abs(lon)
                        fix = GpsFix(
                            latitude=float(lat),
                            longitude=float(lon),
                            altitude=float(alt),
                            timestamp_sec=float(ts),
                            source="insta360_insv",
                        )
                        if fix.is_valid():
                            fixes.append(fix)
                pos = rec_data_start
    except Exception as exc:
        logger.debug("Insta360 GPS trailer parse failed for %s: %s", p.name, exc)
        return []

    if fixes:
        fixes.sort(key=lambda fx: fx.timestamp_sec or 0.0)
        # Normalize Unix epoch timestamps to relative seconds from start of clip
        t0 = fixes[0].timestamp_sec or 0.0
        if t0 > 1e8:
            fixes = [
                GpsFix(
                    latitude=fx.latitude,
                    longitude=fx.longitude,
                    altitude=fx.altitude,
                    timestamp_sec=(fx.timestamp_sec or t0) - t0,
                    source=fx.source,
                )
                for fx in fixes
            ]
    return fixes


def parse_gpx(path: str | Path) -> list[GpsFix]:
    """Parse GPS fixes from a standard GPX file (``trkpt``, ``wpt``, ``rtept``)."""
    p = Path(path)
    if not p.is_file():
        return []
    try:
        tree = ET.parse(p)
        root = tree.getroot()
    except Exception as exc:
        logger.warning("Failed to parse GPX %s: %s", p, exc)
        return []

    raw_fixes: list[tuple[Optional[float], float, float, float]] = []
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1].lower()
        if tag not in ("trkpt", "wpt", "rtept"):
            continue
        lat_s = elem.attrib.get("lat")
        lon_s = elem.attrib.get("lon")
        if lat_s is None or lon_s is None:
            continue
        try:
            lat = float(lat_s)
            lon = float(lon_s)
        except ValueError:
            continue
        alt = 0.0
        ts: Optional[float] = None
        for child in elem:
            ctag = child.tag.rsplit("}", 1)[-1].lower()
            text = (child.text or "").strip()
            if not text:
                continue
            if ctag == "ele":
                try:
                    alt = float(text)
                except ValueError:
                    pass
            elif ctag == "time":
                try:
                    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
                    ts = dt.timestamp()
                except ValueError:
                    pass
        raw_fixes.append((ts, lat, lon, alt))

    if not raw_fixes:
        return []

    t0 = next((r[0] for r in raw_fixes if r[0] is not None), None)
    fixes: list[GpsFix] = []
    for idx, (ts, lat, lon, alt) in enumerate(raw_fixes):
        rel_t = (ts - t0) if (ts is not None and t0 is not None) else float(idx)
        fix = GpsFix(latitude=lat, longitude=lon, altitude=alt, timestamp_sec=rel_t, source="gpx")
        if fix.is_valid():
            fixes.append(fix)
    return fixes


_RE_SRT_TIME = re.compile(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")
_RE_SRT_LAT = re.compile(r"latitude\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)
_RE_SRT_LON = re.compile(r"long(?:itude|titude)?\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)
_RE_SRT_ALT = re.compile(r"(?:abs_alt|altitude|rel_alt)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)
_RE_SRT_GPS_TUPLE = re.compile(
    r"GPS\s*\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*(?:,\s*([-+]?\d+(?:\.\d+)?))?\s*\)",
    re.IGNORECASE,
)


def parse_srt_text(text: str, source: str = "srt") -> list[GpsFix]:
    """Parse timed GPS fixes from DJI / action-camera SRT subtitle text."""
    fixes: list[GpsFix] = []
    blocks = re.split(r"\r?\n\s*\r?\n", text.strip())
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        ts: Optional[float] = None
        for ln in lines[:2]:
            m_t = _RE_SRT_TIME.search(ln)
            if m_t:
                h, m, s, ms = (int(x) for x in m_t.groups())
                ts = h * 3600.0 + m * 60.0 + s + ms / 1000.0
                break
        body = " ".join(lines)
        lat = lon = None
        alt = 0.0
        m_lat = _RE_SRT_LAT.search(body)
        m_lon = _RE_SRT_LON.search(body)
        if m_lat and m_lon:
            lat = float(m_lat.group(1))
            lon = float(m_lon.group(1))
            m_alt = _RE_SRT_ALT.search(body)
            if m_alt:
                alt = float(m_alt.group(1))
        else:
            m_g = _RE_SRT_GPS_TUPLE.search(body)
            if m_g:
                # DJI legacy SRT format is GPS(lon, lat, alt)
                lon = float(m_g.group(1))
                lat = float(m_g.group(2))
                if m_g.group(3) is not None:
                    alt = float(m_g.group(3))
        if lat is not None and lon is not None:
            fix = GpsFix(latitude=lat, longitude=lon, altitude=alt, timestamp_sec=ts, source=source)
            if fix.is_valid():
                fixes.append(fix)
    return fixes


def parse_srt_gps(path: str | Path) -> list[GpsFix]:
    p = Path(path)
    if not p.is_file():
        return []
    return parse_srt_text(p.read_text(encoding="utf-8", errors="replace"), source="srt")


def parse_csv_gps(path: str | Path) -> tuple[list[GpsFix], dict[str, GpsFix]]:
    """Parse GPS rows from a CSV file (by timestamp and/or image filename).

    Returns ``(timed_fixes, by_image_name)``.
    """
    p = Path(path)
    if not p.is_file():
        return [], {}
    timed: list[GpsFix] = []
    by_name: dict[str, GpsFix] = {}
    with p.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return [], {}
        cols = {c.strip().lower(): c for c in reader.fieldnames if c}
        lat_col = next((cols[k] for k in ("lat", "latitude") if k in cols), None)
        lon_col = next((cols[k] for k in ("lon", "lng", "longitude") if k in cols), None)
        alt_col = next((cols[k] for k in ("alt", "altitude", "ele", "elevation", "z") if k in cols), None)
        ts_col = next((cols[k] for k in ("timestamp", "timestamp_sec", "time", "time_sec", "t") if k in cols), None)
        name_col = next((cols[k] for k in ("filename", "image", "image_name", "file", "name") if k in cols), None)
        if not lat_col or not lon_col:
            return [], {}
        for row in reader:
            try:
                lat = float(row[lat_col])
                lon = float(row[lon_col])
                alt = float(row[alt_col]) if (alt_col and row.get(alt_col)) else 0.0
                ts = float(row[ts_col]) if (ts_col and row.get(ts_col)) else None
            except (TypeError, ValueError):
                continue
            fix = GpsFix(latitude=lat, longitude=lon, altitude=alt, timestamp_sec=ts, source="csv")
            if not fix.is_valid():
                continue
            if ts is not None:
                timed.append(fix)
            if name_col and row.get(name_col):
                nm = row[name_col].strip()
                by_name[nm] = fix
                by_name.setdefault(Path(nm).name, fix)
                by_name.setdefault(Path(nm).stem, fix)
    return timed, by_name


_RE_ISO6709 = re.compile(r"([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)?/?")


def _extract_ffmpeg_video_gps(video_path: Path) -> list[GpsFix]:
    """Fallback: extract embedded SRT subtitle track or container ISO-6709 location."""
    try:
        from .sharpest_extractor import _resolve_ffmpeg_binaries
        ffmpeg_bin, ffprobe_bin = _resolve_ffmpeg_binaries()
    except Exception:
        return []
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}

    # 1. Check embedded subtitle stream (DJI drones / action cameras)
    if ffmpeg_bin:
        try:
            proc = subprocess.run(
                [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-i", str(video_path),
                 "-map", "0:s:0", "-f", "srt", "-"],
                capture_output=True, text=True, timeout=30, **flags,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                fixes = parse_srt_text(proc.stdout, source="mp4_srt")
                if fixes:
                    return fixes
        except Exception:
            pass

    # 2. Check container-level ISO-6709 location tag (single static fix)
    if ffprobe_bin:
        try:
            proc = subprocess.run(
                [ffprobe_bin, "-v", "error", "-show_entries", "format_tags",
                 "-of", "json", str(video_path)],
                capture_output=True, text=True, timeout=15, **flags,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                tags = (json.loads(proc.stdout).get("format") or {}).get("tags") or {}
                for k, v in tags.items():
                    if "location" in k.lower() and isinstance(v, str):
                        m = _RE_ISO6709.match(v.strip())
                        if m:
                            lat = float(m.group(1))
                            lon = float(m.group(2))
                            alt = float(m.group(3)) if m.group(3) else 0.0
                            fix = GpsFix(latitude=lat, longitude=lon, altitude=alt,
                                         timestamp_sec=0.0, source="mp4_location")
                            if fix.is_valid():
                                return [fix]
        except Exception:
            pass
    return []


def find_gps_sidecar(source_path: str | Path) -> Optional[Path]:
    """Auto-discover a matching ``.gpx``, ``.srt``, or ``.csv`` next to *source_path*."""
    p = Path(source_path)
    if p.is_dir():
        for ext in (".gpx", ".srt", ".csv"):
            matches = sorted(p.glob(f"*{ext}"))
            if matches:
                return matches[0]
        return None
    for ext in (".gpx", ".srt", ".csv"):
        cand = p.with_suffix(ext)
        if cand.is_file():
            return cand
    return None


def extract_video_gps(
    video_path: str | Path,
    sidecar_path: Optional[str | Path] = None,
) -> tuple[list[GpsFix], dict[str, GpsFix]]:
    """Extract timed GPS fixes (and optional per-filename fixes) for a video.

    Checks in priority order:
      1. Explicit *sidecar_path* (``.gpx``, ``.srt``, ``.csv``)
      2. Auto-discovered sidecar next to *video_path*
      3. Insta360 binary trailer (``.insv`` / ``.mp4``)
      4. Embedded ffmpeg subtitle stream / ISO-6709 location tag
    """
    sidecar = Path(sidecar_path) if sidecar_path else find_gps_sidecar(video_path)
    if sidecar and sidecar.is_file():
        ext = sidecar.suffix.lower()
        if ext == ".gpx":
            fixes = parse_gpx(sidecar)
            if fixes:
                return fixes, {}
        elif ext == ".srt":
            fixes = parse_srt_gps(sidecar)
            if fixes:
                return fixes, {}
        elif ext == ".csv":
            fixes, by_name = parse_csv_gps(sidecar)
            if fixes or by_name:
                return fixes, by_name

    vp = Path(video_path)
    if vp.is_file():
        fixes = extract_insta360_gps(vp)
        if fixes:
            return fixes, {}
        fixes = _extract_ffmpeg_video_gps(vp)
        if fixes:
            return fixes, {}
    return [], {}


def interpolate_gps_for_timestamps(
    fixes: Sequence[GpsFix],
    timestamps_sec: Sequence[float],
    *,
    max_gap_sec: float = 10.0,
) -> dict[int, GpsFix]:
    """Linearly interpolate timed GPS fixes onto frame timestamps.

    Returns ``{frame_index: GpsFix}`` for every timestamp within *max_gap_sec*
    of valid GPS fixes.
    """
    timed = sorted(
        (f for f in fixes if f.timestamp_sec is not None and f.is_valid()),
        key=lambda f: float(f.timestamp_sec),
    )
    if not timed or not timestamps_sec:
        return {}

    ts_arr = np.array([float(f.timestamp_sec) for f in timed], dtype=np.float64)
    result: dict[int, GpsFix] = {}

    for idx, t in enumerate(timestamps_sec):
        pos = int(np.searchsorted(ts_arr, t))
        if pos == 0:
            if abs(t - ts_arr[0]) <= max_gap_sec:
                result[idx] = timed[0]
        elif pos >= len(timed):
            if abs(t - ts_arr[-1]) <= max_gap_sec:
                result[idx] = timed[-1]
        else:
            f0, f1 = timed[pos - 1], timed[pos]
            t0, t1 = ts_arr[pos - 1], ts_arr[pos]
            if (t1 - t0) > max_gap_sec * 2.0:
                nearest = f0 if abs(t - t0) <= abs(t1 - t) else f1
                if min(abs(t - t0), abs(t1 - t)) <= max_gap_sec:
                    result[idx] = nearest
                continue
            alpha = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            result[idx] = GpsFix(
                latitude=f0.latitude + alpha * (f1.latitude - f0.latitude),
                longitude=f0.longitude + alpha * (f1.longitude - f0.longitude),
                altitude=f0.altitude + alpha * (f1.altitude - f0.altitude),
                timestamp_sec=float(t),
                source=f0.source,
            )
    return result


# ---------------------------------------------------------------------------
# COLMAP Database PosePrior Writing
# ---------------------------------------------------------------------------

def _lookup_image_gps(image_name: str, image_gps: Mapping[str, GpsFix]) -> Optional[GpsFix]:
    """Match a COLMAP image name (e.g. ``front/000001.jpg`` or ``00_00/frame_001.jpg``) to a GpsFix."""
    norm = image_name.replace("\\", "/")
    if norm in image_gps:
        return image_gps[norm]
    base = norm.rsplit("/", 1)[-1]
    if base in image_gps:
        return image_gps[base]
    stem = Path(base).stem
    if stem in image_gps:
        return image_gps[stem]
    return None


def write_gps_priors_to_database(
    database_path: str | Path,
    image_gps: Mapping[str, GpsFix],
    log_fn: Callable[[str], None] = logger.info,
) -> int:
    """Write WGS84 ``PosePrior`` rows into COLMAP's ``database.db``.

    Returns the number of images that received a GPS pose prior.
    """
    if not image_gps:
        return 0
    import pycolmap

    db = pycolmap.Database.open(str(database_path))
    written = 0
    try:
        for img in db.read_all_images():
            fix = _lookup_image_gps(img.name, image_gps)
            if fix is None or not fix.is_valid():
                continue
            prior = pycolmap.PosePrior(
                corr_data_id=img.data_id,
                position=np.array([fix.latitude, fix.longitude, fix.altitude], dtype=np.float64),
                coordinate_system=pycolmap.PosePriorCoordinateSystem.WGS84,
            )
            db.write_pose_prior(prior)
            written += 1
    finally:
        db.close()

    if written > 0:
        log_fn(f"GPS: Wrote {written} WGS84 pose priors into COLMAP database")
    return written


# ---------------------------------------------------------------------------
# Umeyama + RANSAC Sim(3) Metric Alignment
# ---------------------------------------------------------------------------

def estimate_sim3_umeyama(
    src: np.ndarray,
    dst: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Closed-form Umeyama 3D similarity transform: ``dst ≈ scale * (R @ src) + t``.

    Guarantees a proper rotation ``det(R) = +1`` and positive scale ``scale > 0``.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or src.shape[0] < 3:
        raise ValueError(f"Umeyama requires (N>=3, 3) point arrays, got {src.shape} and {dst.shape}")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    xc = src - mu_src
    yc = dst - mu_dst

    var_src = float(np.sum(xc * xc) / len(src))
    if var_src < 1e-12:
        raise ValueError("Source points are degenerate (zero variance)")

    cov = (yc.T @ xc) / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0

    R = U @ S @ Vt
    scale = float(np.sum(D * np.diag(S)) / var_src)
    if scale <= 0:
        raise ValueError(f"Degenerate non-positive Umeyama scale: {scale}")
    t = mu_dst - scale * (R @ mu_src)
    return scale, R, t


def estimate_sim3_ransac(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    max_error_m: float = 3.0,
    iterations: int = 500,
    seed: int = 42,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Robust RANSAC Sim(3) estimation with least-squares Umeyama refit on inliers.

    Returns ``(scale, R, t, inlier_mask)``.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = len(src)
    if n < 3:
        raise ValueError(f"Need at least 3 correspondences for Sim(3), got {n}")

    if n == 3:
        scale, R, t = estimate_sim3_umeyama(src, dst)
        return scale, R, t, np.ones(n, dtype=bool)

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(n, dtype=bool)
    best_count = 0
    best_err = float("inf")

    # Always evaluate the all-points fit as a candidate
    try:
        s0, R0, t0 = estimate_sim3_umeyama(src, dst)
        errs0 = np.linalg.norm((s0 * (src @ R0.T) + t0) - dst, axis=1)
        inl0 = errs0 <= max_error_m
        best_inliers = inl0
        best_count = int(np.sum(inl0))
        best_err = float(np.median(errs0))
    except ValueError:
        pass

    for _ in range(iterations):
        idx = rng.choice(n, size=3, replace=False)
        try:
            s, R, t = estimate_sim3_umeyama(src[idx], dst[idx])
        except ValueError:
            continue
        pred = s * (src @ R.T) + t
        errs = np.linalg.norm(pred - dst, axis=1)
        inl = errs <= max_error_m
        cnt = int(np.sum(inl))
        med = float(np.median(errs[inl])) if cnt >= 3 else float("inf")
        if cnt > best_count or (cnt == best_count and med < best_err):
            best_count = cnt
            best_err = med
            best_inliers = inl

    if best_count >= 3:
        scale, R, t = estimate_sim3_umeyama(src[best_inliers], dst[best_inliers])
        errs = np.linalg.norm((scale * (src @ R.T) + t) - dst, axis=1)
        final_inliers = errs <= max_error_m
        if int(np.sum(final_inliers)) >= 3:
            scale, R, t = estimate_sim3_umeyama(src[final_inliers], dst[final_inliers])
            return scale, R, t, final_inliers
        return scale, R, t, best_inliers

    # Fallback: all-point Umeyama if GPS noise exceeded max_error_m everywhere
    scale, R, t = estimate_sim3_umeyama(src, dst)
    return scale, R, t, np.ones(n, dtype=bool)


def align_reconstruction_to_gps(
    sparse_dir: str | Path,
    image_gps: Mapping[str, GpsFix],
    *,
    max_error_m: float = 5.0,
    min_span_m: float = 1.0,
    report_path: Optional[str | Path] = None,
    log_fn: Callable[[str], None] = logger.info,
) -> Optional[GpsAlignmentReport]:
    """Align a solved COLMAP sparse reconstruction to real-world metric GPS coordinates.

    Transforms camera poses and 3D points in-place via ``recon.transform(Sim3d)``
    into a right-handed metric frame (1.0 unit = 1.0 meter; OpenGL +Y = Up) and
    rewrites ``sparse_dir`` in COLMAP binary format.

    Returns a :class:`GpsAlignmentReport` on success, or ``None`` if fewer than
    3 registered cameras have GPS fixes or if the GPS trajectory span is smaller
    than *min_span_m* (e.g. stationary camera).
    """
    if not image_gps:
        return None
    import pycolmap

    sparse_path = Path(sparse_dir)
    recon = pycolmap.Reconstruction(str(sparse_path))

    cam_centers: list[np.ndarray] = []
    gps_fixes: list[GpsFix] = []
    for img_id in sorted(recon.reg_image_ids()):
        img = recon.image(img_id)
        fix = _lookup_image_gps(img.name, image_gps)
        if fix is None or not fix.is_valid():
            continue
        cfw = img.cam_from_world()
        R_w2c = np.asarray(cfw.rotation.matrix(), dtype=np.float64)
        t_w2c = np.asarray(cfw.translation, dtype=np.float64)
        center = -R_w2c.T @ t_w2c
        cam_centers.append(center)
        gps_fixes.append(fix)

    if len(cam_centers) < 3:
        log_fn(
            f"GPS alignment skipped: only {len(cam_centers)} registered camera(s) "
            "have GPS fixes (need at least 3)."
        )
        return None

    ref = gps_fixes[0]
    enu_pts = np.array(
        [wgs84_to_enu(f.latitude, f.longitude, f.altitude, ref.latitude, ref.longitude, ref.altitude)
         for f in gps_fixes],
        dtype=np.float64,
    )
    span_m = float(np.max(np.linalg.norm(enu_pts - enu_pts.mean(axis=0), axis=1)) * 2.0)
    if span_m < min_span_m:
        log_fn(
            f"GPS alignment skipped: GPS trajectory span ({span_m:.2f}m) is below "
            f"minimum {min_span_m:.1f}m for reliable scale estimation."
        )
        return None

    src_pts = np.asarray(cam_centers, dtype=np.float64)
    dst_pts = enu_to_colmap_metric(enu_pts)

    try:
        scale, R, t, inliers = estimate_sim3_ransac(
            src_pts, dst_pts, max_error_m=max_error_m
        )
    except ValueError as exc:
        log_fn(f"GPS alignment skipped: {exc}")
        return None

    pred = scale * (src_pts @ R.T) + t
    errs = np.linalg.norm(pred - dst_pts, axis=1)
    inl_errs = errs[inliers] if np.any(inliers) else errs

    sim3 = pycolmap.Sim3d(scale, pycolmap.Rotation3d(R), t)
    recon.transform(sim3)
    recon.write_binary(str(sparse_path))

    report = GpsAlignmentReport(
        origin_lat=ref.latitude,
        origin_lon=ref.longitude,
        origin_alt=ref.altitude,
        matched_cameras=len(cam_centers),
        inlier_cameras=int(np.sum(inliers)),
        scale=float(scale),
        median_error_m=float(np.median(inl_errs)),
        rmse_error_m=float(np.sqrt(np.mean(inl_errs * inl_errs))),
        max_error_m=float(np.max(inl_errs)),
        rotation_3x3=R.tolist(),
        translation_3=t.tolist(),
    )
    if report_path is not None:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    log_fn(
        f"GPS alignment applied: {report.inlier_cameras}/{report.matched_cameras} cameras, "
        f"scale={report.scale:.4f}, median_err={report.median_error_m:.2f}m, "
        f"rmse={report.rmse_error_m:.2f}m (1 unit = 1 meter)"
    )
    return report
