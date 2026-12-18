# SPDX-FileCopyrightText: 2026 Alex Gee
# SPDX-License-Identifier: GPL-3.0-or-later
"""Windows non-ASCII path compatibility helpers (issue #19).

Handles two Windows-specific failure modes when the user's profile or project
folder contains non-ASCII characters (e.g. ``C:\\Users\\张三\\...``):

1. Older LichtFeld Studio builds pass narrow strings to RmlUI's file loader,
   causing ``RmlUI: failed to load ...\\prep360_panel.rml`` when the plugin
   lives under a non-ASCII user directory. ``resolve_ascii_rml_template``
   resolves an ASCII-safe path via Windows 8.3 short paths or an ASCII mirror
   cache of the ``.rml`` + sibling ``.rcss`` files.
2. OpenCV's ``cv2.imread`` / ``cv2.imwrite`` use ANSI file APIs on Windows and
   silently fail on non-ASCII paths. ``imread_unicode`` / ``imwrite_unicode``
   fall back to ``np.fromfile`` + ``cv2.imdecode`` / ``cv2.imencode`` +
   ``Path.write_bytes`` for non-ASCII Windows paths while keeping the direct
   OpenCV fast path for ASCII paths.
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def win_short_path(path: str | Path) -> Optional[str]:
    """Return the Windows 8.3 short path for an existing path, or None.

    Returns None on non-Windows platforms, when the path does not exist, or
    when the Win32 call fails. Note that volumes with 8.3 name creation
    disabled will return the original (possibly non-ASCII) path.
    """
    if os.name != "nt":
        return None
    p = str(path)
    if not os.path.exists(p):
        return None
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        get_short = kernel32.GetShortPathNameW
        get_short.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
        get_short.restype = ctypes.c_uint32

        needed = get_short(p, None, 0)
        if needed == 0:
            return None
        buf = ctypes.create_unicode_buffer(needed)
        written = get_short(p, buf, needed)
        if written == 0 or written >= needed:
            return None
        return buf.value
    except Exception:
        return None


def _default_ascii_cache_roots() -> list[Path]:
    """Return candidate ASCII-only cache roots on Windows."""
    roots: list[Path] = []
    for env_var in ("ProgramData", "PUBLIC"):
        val = os.environ.get(env_var, "").strip()
        if val and val.isascii():
            roots.append(Path(val) / "lichtfeld-360-plugin" / "ui_cache")

    tmp = tempfile.gettempdir()
    if tmp:
        if tmp.isascii():
            roots.append(Path(tmp) / "lichtfeld-360-plugin-ui")
        else:
            short_tmp = win_short_path(tmp)
            if short_tmp and short_tmp.isascii():
                roots.append(Path(short_tmp) / "lichtfeld-360-plugin-ui")
    return roots


def _sync_file_if_changed(src: Path, dst: Path) -> None:
    data = src.read_bytes()
    try:
        if dst.is_file() and dst.read_bytes() == data:
            return
    except OSError:
        pass
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(dst.name + ".tmp")
    tmp_dst.write_bytes(data)
    os.replace(tmp_dst, dst)


def resolve_ascii_rml_template(
    rml_path: str | Path,
    *,
    extra_siblings: Sequence[str] = (),
    cache_roots: Optional[Iterable[Path]] = None,
    force_windows: bool = False,
) -> str:
    """Return an ASCII-safe path to an RML template (and its sibling RCSS).

    On non-Windows platforms or when ``rml_path`` is already pure ASCII,
    returns ``str(rml_path)`` unchanged.

    On Windows with non-ASCII characters in ``rml_path``:
      1. Try ``GetShortPathNameW`` (8.3 short path). If pure ASCII and exists,
         use it directly so relative links resolve inside the plugin folder.
      2. Otherwise, mirror the ``.rml`` file, its sibling ``.rcss`` (same stem),
         and any ``extra_siblings`` into an ASCII-only cache directory and
         return the mirrored ``.rml`` path.
    """
    src = Path(rml_path)
    src_str = str(src)
    if (os.name != "nt" and not force_windows) or src_str.isascii():
        return src_str

    if not force_windows:
        short = win_short_path(src)
        if short and short.isascii() and os.path.isfile(short):
            return short

    files_to_mirror: list[Path] = [src]
    sibling_rcss = src.with_suffix(".rcss")
    if sibling_rcss.is_file():
        files_to_mirror.append(sibling_rcss)
    for name in extra_siblings:
        cand = src.parent / name
        if cand.is_file():
            files_to_mirror.append(cand)

    roots = list(cache_roots) if cache_roots is not None else _default_ascii_cache_roots()
    for cache_dir in roots:
        if not str(cache_dir).isascii():
            continue
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            for f in files_to_mirror:
                _sync_file_if_changed(f, cache_dir / f.name)
            mirrored = cache_dir / src.name
            if mirrored.is_file() and str(mirrored).isascii():
                logger.info(
                    "Mirrored RML panel template to ASCII path %s (source had non-ASCII characters)",
                    mirrored,
                )
                return str(mirrored)
        except OSError as exc:
            logger.debug("Could not mirror RML template to %s: %s", cache_dir, exc)
            continue

    return src_str


def imread_unicode(
    path: str | Path,
    flags: Optional[int] = None,
    *,
    cv2_mod=None,
):
    """Unicode-safe replacement for ``cv2.imread`` on Windows."""
    cv2 = cv2_mod
    if cv2 is None:
        import cv2  # type: ignore[no-redef]
    if flags is None:
        flags = cv2.IMREAD_COLOR

    path_str = os.fspath(path)
    if os.name != "nt" or path_str.isascii():
        return cv2.imread(path_str, flags)

    try:
        buf = np.fromfile(path_str, dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, flags)
    except OSError:
        return None


def imwrite_unicode(
    path: str | Path,
    img: np.ndarray,
    params: Optional[Sequence[int]] = None,
    *,
    cv2_mod=None,
) -> bool:
    """Unicode-safe replacement for ``cv2.imwrite`` on Windows."""
    cv2 = cv2_mod
    if cv2 is None:
        import cv2  # type: ignore[no-redef]

    path_str = os.fspath(path)
    if os.name != "nt" or path_str.isascii():
        if params is None:
            return bool(cv2.imwrite(path_str, img))
        return bool(cv2.imwrite(path_str, img, list(params)))

    ext = Path(path_str).suffix or ".png"
    try:
        if params is None:
            ok, encoded = cv2.imencode(ext, img)
        else:
            ok, encoded = cv2.imencode(ext, img, list(params))
        if not ok:
            return False
        Path(path_str).write_bytes(encoded.tobytes())
        return True
    except OSError:
        return False
