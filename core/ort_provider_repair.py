# SPDX-FileCopyrightText: 2026 Alex Gee
# SPDX-License-Identifier: GPL-3.0-or-later
"""Repair the pycolmap CUDA wheel's missing ONNX Runtime provider DLLs.

The lyehe/build_gpu_colmap pycolmap 4.1.0 CUDA wheel ships the core
onnxruntime DLL but omits the two execution-provider DLLs it loads at
runtime. COLMAP appends the CUDA execution provider to every ONNX session
(ALIKED extraction, LightGlue/ALIKED matching) even with use_gpu off, so
the failed load escapes a COLMAP worker thread and aborts the subprocess
with exit code 3 (issue #11).

The matching DLLs live in the binary release zip produced by the same CI
run as the wheel. The version match with the embedded core is mandatory:
the same-named DLLs from the official onnxruntime-gpu packages fail with
WinError 1114 against it (verified 2026-08-19). Only the two members are
fetched from the 1.9 GB zip, via HTTP Range requests.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from .gpu_extraction_install import _emit, _url_to_zip

PLUGIN_ROOT = Path(__file__).resolve().parent.parent

_ZIP_URL = ("https://github.com/lyehe/build_gpu_colmap/releases/download/"
            "v4.1.0/COLMAP-4.1.0-windows-2022-CUDA-cuDSS-Caspar.zip")

_PROVIDER_DLLS = [
    {"name": "onnxruntime_providers_shared.dll",
     "size": 22040,
     "sha256": "1bcbad19d14bc8395c1422c752e9e4cdd79e316e2582cdcd767bb8f500cdae99"},
    {"name": "onnxruntime_providers_cuda.dll",
     "size": 275606552,
     "sha256": "ce1c698cae708fd4ed9ab36eddf256213df40779d0806d20f32132c5d422da72"},
]

# Unmangled CUDA 12 / cuDNN 9 runtime DLLs directly imported by
# onnxruntime_providers_cuda.dll. pycolmap.libs only ships delvewheel-hashed
# CUDA DLLs and omits cuDNN/cuFFT, so machines without a system CUDA Toolkit
# fail with Error 126 unless torch/lib (from the plugin's .venv) is on PATH
# (issue #15).
_REQUIRED_CUDA_DLLS = (
    "cublasLt64_12.dll",
    "cublas64_12.dll",
    "cufft64_11.dll",
    "cudart64_12.dll",
    "cudnn64_9.dll",
)

_MANUAL_FIX = ("see the manual fix on "
               "https://github.com/alexmgee/lichtfeld-360-plugin/issues/11")


def _dest_dir(root: Path) -> Path:
    return Path(root) / ".venv" / "Lib" / "site-packages" / "pycolmap.libs"


def collect_cuda_dll_dirs(root: Path = PLUGIN_ROOT) -> list[Path]:
    """Return existing plugin-local directories containing CUDA/cuDNN/ORT DLLs.

    On Windows, prepending these directories to PATH before spawning the COLMAP
    worker lets ``onnxruntime_providers_cuda.dll`` resolve its unmangled
    CUDA 12 / cuDNN 9 imports from the plugin's own ``.venv`` (PyTorch cu128
    wheels) without requiring a system-wide CUDA Toolkit installation.
    """
    root_path = Path(root)
    site_packages = root_path / ".venv" / "Lib" / "site-packages"
    candidates: list[Path] = [
        site_packages / "torch" / "lib",
        site_packages / "pycolmap.libs",
    ]
    nvidia_dir = site_packages / "nvidia"
    if nvidia_dir.is_dir():
        for bin_dir in sorted(nvidia_dir.glob("*/bin")):
            candidates.append(bin_dir)
    candidates.append(root_path / "lib")

    seen: set[str] = set()
    existing: list[Path] = []
    for cand in candidates:
        if not cand.is_dir():
            continue
        key = os.path.normcase(str(cand.resolve()))
        if key not in seen:
            seen.add(key)
            existing.append(cand)
    return existing


def missing_cuda_runtime_dlls(
    root: Path = PLUGIN_ROOT,
    search_path: str | None = None,
) -> list[str]:
    """Return required CUDA/cuDNN DLL names not found in plugin dirs or PATH."""
    if os.name != "nt":
        return []
    dirs: list[Path] = list(collect_cuda_dll_dirs(root))
    env_path = os.environ.get("PATH", "") if search_path is None else search_path
    for entry in env_path.split(os.pathsep):
        entry = entry.strip().strip('"')
        if entry:
            p = Path(entry)
            if p.is_dir():
                dirs.append(p)
    missing: list[str] = []
    for dll in _REQUIRED_CUDA_DLLS:
        if not any((d / dll).is_file() for d in dirs):
            missing.append(dll)
    return missing


def missing_provider_dlls(root: Path = PLUGIN_ROOT) -> list[dict]:
    """Provider DLL specs not yet present next to pycolmap's onnxruntime."""
    dest = _dest_dir(root)
    return [s for s in _PROVIDER_DLLS if not (dest / s["name"]).exists()]


def _fetch_member(zf, info, spec: dict, dest: Path, on_output) -> None:
    partial = dest / (spec["name"] + ".partial")
    digest = hashlib.sha256()
    got = 0
    next_pct = 25
    with zf.open(info) as src, open(partial, "wb") as out:
        while True:
            chunk = src.read(8 << 20)
            if not chunk:
                break
            out.write(chunk)
            digest.update(chunk)
            got += len(chunk)
            pct = got * 100 // spec["size"]
            if pct >= next_pct:
                _emit(on_output, "  %s %d%%" % (spec["name"], pct))
                next_pct = pct + 25
    if got != spec["size"] or digest.hexdigest() != spec["sha256"]:
        partial.unlink(missing_ok=True)
        raise ValueError("hash mismatch for %s" % spec["name"])
    os.replace(partial, dest / spec["name"])
    _emit(on_output, "  installed %s" % spec["name"])


def ensure_provider_dlls(on_output=None, root: Path = PLUGIN_ROOT) -> None:
    """Download any missing provider DLLs into pycolmap.libs.

    No-op on non-Windows platforms or when both provider DLLs and their
    CUDA/cuDNN runtime dependencies are present. Raises RuntimeError on
    failure so the run stops with a clear diagnostic instead of the
    exit-code-3 crash.
    """
    if os.name != "nt":
        return
    missing = missing_provider_dlls(root)
    if missing:
        dest = _dest_dir(root)
        if not dest.is_dir():
            raise RuntimeError(
                "pycolmap.libs not found at %s; is the CUDA pycolmap wheel "
                "installed? (%s)" % (dest, _MANUAL_FIX))
        total_mb = sum(s["size"] for s in missing) >> 20
        _emit(on_output,
              "One-time download of %d MB of ONNX Runtime files the COLMAP "
              "package is missing (needed for ALIKED/LightGlue)..." % total_mb)
        try:
            with _url_to_zip(_ZIP_URL) as zf:
                infos = {i.filename.rsplit("/", 1)[-1]: i for i in zf.infolist()}
                for spec in missing:
                    _fetch_member(zf, infos[spec["name"]], spec, dest, on_output)
        except Exception as exc:
            raise RuntimeError(
                "ALIKED/LightGlue need two ONNX Runtime files that the COLMAP "
                "package is missing, and the automatic download failed (%s); "
                "%s" % (exc, _MANUAL_FIX)) from exc

    missing_cuda = missing_cuda_runtime_dlls(root)
    if missing_cuda:
        raise RuntimeError(
            "ALIKED/LightGlue need CUDA 12 / cuDNN 9 runtime DLLs that were "
            "not found in the plugin's .venv (torch/lib) or system PATH: %s. "
            "Re-sync the plugin's Python environment (PyTorch CUDA wheels) or "
            "install CUDA 12 + cuDNN 9." % ", ".join(missing_cuda))
