# SPDX-FileCopyrightText: 2026 Alex Gee
# SPDX-License-Identifier: GPL-3.0-or-later
"""3D180 / VR180 side-by-side stereo fisheye & 16-bit DNG/TIFF support (issue #18).

Supports:
  - Splitting 2:1 side-by-side (SBS) stereo fisheye stills (JPEG, PNG, TIFF,
    16-bit DNG such as Qoocam 3 Ultra 13888x6944 stills) into matched
    ``front/`` (left eye) and ``back/`` (right eye) JPEG pairs for COLMAP's
    ``OPENCV_FISHEYE`` + stereo rig pipeline.
  - Extracting synchronized left/right lens frames from 2:1 SBS 3D180 video
    (e.g. Qoocam 3 Ultra 8K 10-bit 3D180 MP4/MOV) via bundled ffmpeg.
  - Converting 16-bit TIFF/DNG single-lens or paired images to 8-bit sRGB JPEG
    while preserving embedded EXIF GPS metadata before conversion.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

RAW_OR_TIFF_EXTENSIONS = frozenset((".dng", ".tif", ".tiff"))


def is_raw_or_tiff(path: str | Path) -> bool:
    """True if *path* is a DNG or TIFF file needing 8-bit sRGB conversion."""
    return Path(path).suffix.lower() in RAW_OR_TIFF_EXTENSIONS


def _to_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    """Normalize an image array (8-bit, 16-bit, or float) to uint8 RGB."""
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]

    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    if arr.dtype == np.uint16:
        # 16-bit linear/sRGB -> 8-bit (use 65535 full range; apply gentle
        # gamma 1/2.2 if values appear linear and dark, otherwise straight >>8)
        scaled = (arr.astype(np.float32) / 65535.0).clip(0.0, 1.0)
        return np.ascontiguousarray(np.round(scaled * 255.0).astype(np.uint8))
    if np.issubdtype(arr.dtype, np.integer):
        max_val = float(np.max(arr)) if arr.size else 1.0
        scale = 255.0 / max(max_val, 1.0)
        return np.ascontiguousarray(np.clip(arr.astype(np.float32) * scale, 0, 255).astype(np.uint8))
    # Float image assumed in [0, 1] (or [0, 255] if max > 1.5)
    f = arr.astype(np.float32)
    if f.size and float(np.nanmax(f)) <= 1.5:
        f = f * 255.0
    return np.ascontiguousarray(np.clip(np.nan_to_num(f), 0.0, 255.0).astype(np.uint8))


def _decode_via_rawpy(path: Path) -> Optional[np.ndarray]:
    try:
        import rawpy  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8)
        return _to_uint8_rgb(np.asarray(rgb))
    except Exception as exc:
        logger.debug("rawpy decode failed for %s: %s", path.name, exc)
        return None


def _decode_via_ffmpeg(path: Path) -> Optional[np.ndarray]:
    """Decode DNG / 16-bit TIFF via bundled ffmpeg into an 8-bit RGB array."""
    try:
        from .sharpest_extractor import _resolve_ffmpeg_binaries
        ffmpeg_bin, _ = _resolve_ffmpeg_binaries()
    except Exception:
        ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None

    with tempfile.TemporaryDirectory(prefix="lf360_dng_") as td:
        tmp_png = Path(td) / "decoded.png"
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        cmd = [
            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(path),
            "-frames:v", "1",
            "-pix_fmt", "rgb24",
            str(tmp_png),
        ]
        try:
            proc = subprocess.run(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                timeout=60, **flags,
            )
            if proc.returncode == 0 and tmp_png.is_file():
                from PIL import Image
                with Image.open(tmp_png) as im:
                    return _to_uint8_rgb(np.asarray(im.convert("RGB")))
        except Exception as exc:
            logger.debug("ffmpeg decode failed for %s: %s", path.name, exc)
    return None


def _decode_via_pillow(path: Path) -> Optional[np.ndarray]:
    try:
        from PIL import Image
        with Image.open(path) as im:
            # Handle 16-bit modes explicitly so Pillow doesn't clip to 255
            if im.mode in ("I;16", "I;16B", "I;16L", "I;16N"):
                arr = np.asarray(im, dtype=np.uint16)
                return _to_uint8_rgb(arr)
            if im.mode in ("I", "F"):
                arr = np.asarray(im)
                return _to_uint8_rgb(arr)
            return _to_uint8_rgb(np.asarray(im.convert("RGB")))
    except Exception as exc:
        logger.debug("Pillow decode failed for %s: %s", path.name, exc)
        return None


def decode_image_to_rgb8(path: str | Path) -> np.ndarray:
    """Decode JPEG/PNG/TIFF/DNG to an 8-bit RGB numpy array.

    For ``.dng`` files, tries ``rawpy`` (if installed) -> bundled ``ffmpeg`` ->
    ``Pillow`` (which handles linear/uncompressed DNGs and TIFFs).
    """
    p = Path(path)
    ext = p.suffix.lower()

    if ext == ".dng":
        for decoder in (_decode_via_rawpy, _decode_via_ffmpeg, _decode_via_pillow):
            img = decoder(p)
            if img is not None and img.size > 0:
                return img
        raise RuntimeError(
            f"Could not decode DNG file {p.name}. Install 'rawpy' or convert "
            "the DNG stills to 16-bit TIFF / JPEG."
        )

    if ext in (".tif", ".tiff"):
        for decoder in (_decode_via_pillow, _decode_via_ffmpeg):
            img = decoder(p)
            if img is not None and img.size > 0:
                return img
        raise RuntimeError(f"Could not decode TIFF file {p.name}")

    img = _decode_via_pillow(p)
    if img is None or img.size == 0:
        raise RuntimeError(f"Could not decode image file {p}")
    return img


def save_rgb8_image(rgb: np.ndarray, dest: str | Path, quality: int = 95) -> Path:
    """Save an 8-bit RGB numpy array to *dest* (Unicode-safe via Pillow)."""
    from PIL import Image

    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(rgb, mode="RGB")
    ext = out.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        im.save(out, format="JPEG", quality=int(quality), subsampling=0)
    else:
        im.save(out)
    return out


def convert_raw_or_tiff_to_jpeg(
    src: str | Path,
    dest: str | Path,
    quality: int = 95,
) -> Path:
    """Convert a DNG/TIFF image to an 8-bit JPEG at *dest*."""
    rgb = decode_image_to_rgb8(src)
    return save_rgb8_image(rgb, dest, quality=quality)


def split_sbs_image(
    image_path: str | Path,
    left_out: str | Path,
    right_out: str | Path,
    *,
    quality: int = 95,
) -> tuple[int, int]:
    """Split a 2:1 side-by-side stereo fisheye still into left & right halves.

    Returns ``(eye_width, eye_height)``.
    """
    rgb = decode_image_to_rgb8(image_path)
    h, w = rgb.shape[:2]
    if w < 2 or h < 1:
        raise ValueError(f"Invalid image dimensions {w}x{h} for {image_path}")
    aspect = w / float(h)
    if aspect < 1.5:
        raise ValueError(
            f"Image {Path(image_path).name} is {w}x{h} (aspect {aspect:.2f}:1), "
            "which does not look like a 2:1 side-by-side stereo frame."
        )
    mid = w // 2
    left = np.ascontiguousarray(rgb[:, :mid])
    right = np.ascontiguousarray(rgb[:, mid:mid * 2])
    save_rgb8_image(left, left_out, quality=quality)
    save_rgb8_image(right, right_out, quality=quality)
    return (mid, h)


def stage_sbs_fisheye_frames(
    source_dir: str | Path,
    images_root: str | Path,
    *,
    quality: int = 95,
    cancel_check: Optional[Callable[[], bool]] = None,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> tuple[int, dict[str, object]]:
    """Split a folder of 2:1 SBS 3D180 stills into ``front/`` (L) and ``back/`` (R).

    Extracts any embedded EXIF GPS from each source file (including 16-bit DNG
    stills) before converting/splitting to JPEG so GPS priors survive staging.

    Returns ``(num_pairs, gps_by_staged_name)`` where ``gps_by_staged_name``
    maps ``"front/000001.jpg"`` and ``"back/000001.jpg"`` to ``GpsFix``.
    """
    from .frame_source import list_images_natural
    from .gps_priors import extract_exif_gps

    src_dir = Path(source_dir)
    files, _warning = list_images_natural(src_dir)
    if not files:
        raise ValueError(f"No images found in {src_dir}")

    staged_root = Path(images_root)
    front_dest = staged_root / "front"
    back_dest = staged_root / "back"
    for d in (front_dest, back_dest):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    manifest_path = staged_root.parent / "paired_extraction_manifest.json"
    if manifest_path.exists():
        manifest_path.unlink()

    manifest = {
        "schema_version": 1,
        "dataset_type": "sbs_stereo_fisheye_frames",
        "rig_layout": "side_by_side",
        "source_dir": str(src_dir.resolve()),
        "mode": "sbs_image_folder",
        "pairs": [],
    }
    gps_by_image: dict[str, object] = {}

    total = len(files)
    for i, src_file in enumerate(files, start=1):
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Cancelled")

        name = f"{i:06d}.jpg"
        left_path = front_dest / name
        right_path = back_dest / name

        gps_fix = extract_exif_gps(src_file)
        eye_w, eye_h = split_sbs_image(src_file, left_path, right_path, quality=quality)

        pair_rec: dict = {
            "pair_index": i,
            "frame_id": f"{i:06d}",
            "front_image": f"front/{name}",
            "back_image": f"back/{name}",
            "original_sbs": src_file.name,
            "eye_width": eye_w,
            "eye_height": eye_h,
        }
        if gps_fix is not None:
            gps_by_image[f"front/{name}"] = gps_fix
            gps_by_image[f"back/{name}"] = gps_fix
            pair_rec["gps"] = {
                "latitude": gps_fix.latitude,
                "longitude": gps_fix.longitude,
                "altitude": gps_fix.altitude,
            }
        manifest["pairs"].append(pair_rec)

        if on_progress is not None:
            on_progress(i, total, src_file.name)

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return len(manifest["pairs"]), gps_by_image


def extract_sbs_fisheye_video(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    fps: float = 1.0,
    quality: int = 95,
    all_frames: bool = False,
    cancel_check: Optional[Callable[[], bool]] = None,
    on_progress: Optional[Callable[[float, str], None]] = None,
) -> tuple[int, list[float]]:
    """Extract synchronized left/right fisheye frames from a 2:1 SBS 3D180 video.

    Writes ``<output_dir>/front/000001.jpg`` (left eye) and
    ``<output_dir>/back/000001.jpg`` (right eye) plus
    ``paired_extraction_manifest.json`` with per-pair timestamps.

    Returns ``(num_pairs, timestamps_sec)``.
    """
    from .sharpest_extractor import _resolve_ffmpeg_binaries

    ffmpeg_bin, ffprobe_bin = _resolve_ffmpeg_binaries()
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found — cannot extract 3D180 SBS video")

    src = Path(video_path)
    out = Path(output_dir)
    front_dir = out / "front"
    back_dir = out / "back"
    for d in (front_dir, back_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    # Probe source FPS for timestamp computation when all_frames=True
    src_fps = 30.0
    if ffprobe_bin:
        try:
            flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
            probe = subprocess.run(
                [
                    ffprobe_bin, "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=r_frame_rate,width,height",
                    "-of", "json", str(src),
                ],
                capture_output=True, text=True, timeout=30, **flags,
            )
            if probe.returncode == 0:
                info = json.loads(probe.stdout)
                streams = info.get("streams") or []
                if streams:
                    rate = streams[0].get("r_frame_rate", "30/1")
                    if "/" in rate:
                        num, den = rate.split("/", 1)
                        if float(den) > 0:
                            src_fps = float(num) / float(den)
        except Exception:
            pass

    if on_progress:
        on_progress(0.1, "Splitting 3D180 side-by-side video into left/right frames...")

    # Map JPEG quality (50..100) to ffmpeg -q:v (10..2)
    qscale = max(2, min(10, int(round(2 + (100 - max(50, min(100, quality))) * 8 / 50))))

    fps_filter = "" if all_frames else f"fps={max(0.05, float(fps)):.6f},"
    filter_complex = (
        f"[0:v]{fps_filter}split[l][r];"
        "[l]crop=iw/2:ih:0:0[left];"
        "[r]crop=iw/2:ih:iw/2:0[right]"
    )
    cmd = [
        ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
        "-filter_complex", filter_complex,
        "-map", "[left]", "-q:v", str(qscale), str(front_dir / "%06d.jpg"),
        "-map", "[right]", "-q:v", str(qscale), str(back_dir / "%06d.jpg"),
    ]
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, **flags)
    try:
        while proc.poll() is None:
            if cancel_check and cancel_check():
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
                raise RuntimeError("Cancelled")
            try:
                proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if proc.poll() is None:
            proc.kill()

    if proc.returncode != 0:
        err = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg 3D180 SBS split failed (code {proc.returncode}): {err}")

    front_files = sorted(front_dir.glob("*.jpg"))
    back_files = sorted(back_dir.glob("*.jpg"))
    num_pairs = min(len(front_files), len(back_files))
    if num_pairs == 0:
        raise RuntimeError(f"No frames extracted from 3D180 SBS video: {src}")

    effective_fps = src_fps if all_frames else max(0.05, float(fps))
    timestamps = [idx / effective_fps for idx in range(num_pairs)]

    manifest = {
        "schema_version": 1,
        "dataset_type": "sbs_stereo_fisheye_video",
        "rig_layout": "side_by_side",
        "source_video": str(src.resolve()),
        "fps": effective_fps,
        "pairs": [
            {
                "pair_index": idx + 1,
                "frame_id": f"{idx + 1:06d}",
                "timestamp_sec": timestamps[idx],
                "front_image": f"front/{front_files[idx].name}",
                "back_image": f"back/{back_files[idx].name}",
            }
            for idx in range(num_pairs)
        ],
    }
    (out / "paired_extraction_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    if on_progress:
        on_progress(1.0, f"Extracted {num_pairs} 3D180 stereo frame pairs")
    return num_pairs, timestamps
