# SPDX-FileCopyrightText: 2026 Alex Gee
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unified Output Layout & Deliverable policy for all pipeline tracks.

Every run — ERP or fisheye, video or image folder, single-lens or dual-lens —
follows one layout rule under ``<output>/``:

  - ``training_output == "native"``  -> 1 dataset at ``<output>/colmap/``
  - ``training_output == "pinhole"`` -> 1 dataset at ``<output>/colmap/``
                                        (native solve runs in ``colmap/_native_tmp/``,
                                        discarded after propagation succeeds)
  - ``training_output == "both"``    -> 2 datasets:
                                        ``<output>/colmap/native/`` +
                                        ``<output>/colmap/pinhole/``

Reusable Deliverables (source-projection frames and masks) land at
``<output>/images/`` and ``<output>/masks/`` when retention is enabled.

Deliberately stdlib-only so layout invariants and disk-safety rules are
unit-testable in-process on ``tmp_path`` without heavy dependencies.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .frame_source import graceful_delete_source

logger = logging.getLogger(__name__)

VALID_TRAINING_OUTPUTS = frozenset(("native", "pinhole", "both"))


@dataclass(frozen=True)
class OutputLayout:
    """Directory geometry, temp cleanup, deliverable promotion & source absorption."""

    output_root: Path
    training_output: str
    colmap_root: Path
    native_dataset_dir: Path
    pinhole_dataset_dir: Optional[Path]
    images_deliverable_dir: Path
    masks_deliverable_dir: Path

    @classmethod
    def for_run(
        cls,
        output_dir: str | Path,
        training_output: str = "native",
    ) -> "OutputLayout":
        training = (training_output or "native").lower()
        if training not in VALID_TRAINING_OUTPUTS:
            raise ValueError(f"Unknown training_output: {training_output!r}")

        out = Path(output_dir)
        colmap_root = out / "colmap"
        if training == "native":
            native_dir = colmap_root
            pinhole_dir = None
        elif training == "both":
            native_dir = colmap_root / "native"
            pinhole_dir = colmap_root / "pinhole"
        else:  # pinhole
            native_dir = colmap_root / "_native_tmp"
            pinhole_dir = colmap_root

        return cls(
            output_root=out,
            training_output=training,
            colmap_root=colmap_root,
            native_dataset_dir=native_dir,
            pinhole_dataset_dir=pinhole_dir,
            images_deliverable_dir=out / "images",
            masks_deliverable_dir=out / "masks",
        )

    @property
    def keep_native(self) -> bool:
        return self.training_output in ("native", "both")

    @property
    def needs_pinhole(self) -> bool:
        return self.training_output in ("pinhole", "both")

    @property
    def uses_native_tmp(self) -> bool:
        return self.training_output == "pinhole"

    def prepare_native_dir(self) -> Path:
        """Prepare the native solve directory, clearing stale temp dirs first."""
        self.output_root.mkdir(parents=True, exist_ok=True)
        if self.uses_native_tmp and self.native_dataset_dir.exists():
            shutil.rmtree(self.native_dataset_dir)
        self.native_dataset_dir.mkdir(parents=True, exist_ok=True)
        return self.native_dataset_dir

    def prepare_pinhole_dir(self) -> Path:
        if self.pinhole_dataset_dir is None:
            raise ValueError("pinhole_dataset_dir is not active for training_output='native'")
        self.pinhole_dataset_dir.mkdir(parents=True, exist_ok=True)
        return self.pinhole_dataset_dir

    def cleanup_native_tmp(self) -> None:
        """Delete ``colmap/_native_tmp/`` after a pinhole-only propagation run."""
        if self.uses_native_tmp and self.native_dataset_dir.exists():
            shutil.rmtree(self.native_dataset_dir, ignore_errors=True)

    def promote_dir(self, src: Optional[Path], dest: Path) -> bool:
        """Move *src* to *dest*, replacing any existing directory at *dest*."""
        if src is None or not src.is_dir():
            return False
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))
        return True

    def promote_deliverables(
        self,
        *,
        images_src: Optional[Path] = None,
        masks_src: Optional[Path] = None,
        keep: bool = True,
    ) -> None:
        """Promote extracted frames and/or masks to ``<output>/images`` & ``<output>/masks``."""
        if not keep:
            return
        self.promote_dir(images_src, self.images_deliverable_dir)
        self.promote_dir(masks_src, self.masks_deliverable_dir)

    def relocate_manifest(self, src_manifest: Path, dest_dir: Path) -> bool:
        """Move an extraction manifest beside the kept dataset directory."""
        if not src_manifest.is_file():
            return False
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / src_manifest.name
        if dest.exists():
            dest.unlink()
        shutil.move(str(src_manifest), str(dest))
        return True

    def cleanup_work_dir(
        self,
        work_dir: Path,
        *,
        keep_streams: bool = False,
        streams_root: Optional[Path] = None,
    ) -> None:
        """Remove temporary extraction workspace, optionally preserving demuxed streams."""
        if keep_streams and streams_root is not None:
            for stream_name in ("front.mp4", "back.mp4"):
                src = streams_root / stream_name
                if src.is_file():
                    dst = self.output_root / stream_name
                    if dst.exists():
                        dst.unlink()
                    shutil.move(str(src), str(dst))
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)

    def absorb_source(self, folder: str | Path, *, keep: bool = False) -> None:
        """Graceful-delete a source image folder once its frames live in the dataset.

        ``keep=True`` (``cfg.keep_source_images``) leaves the folder intact.
        A leftover sidecar/subfolder or guard refusal logs a WARNING rather
        than failing the already-completed reconstruction.
        """
        if keep:
            logger.info("Keeping source folder %s (keep_source_images)", folder)
            return
        try:
            _removed, folder_removed = graceful_delete_source(folder, self.output_root)
        except ValueError as exc:
            logger.warning("Source folder kept: %s", exc)
            return
        if not folder_removed:
            logger.warning(
                "Source folder %s not empty after removing its images; left in place.",
                folder,
            )

    def remove_emptied_parent(self, front_src: str | Path, back_src: str | Path) -> None:
        """Drop the shared parent of absorbed front/+back/ folders if completely empty."""
        try:
            fp = Path(front_src).resolve().parent
            bp = Path(back_src).resolve().parent
            out = self.output_root.resolve()
            if fp == bp and fp != out and not out.is_relative_to(fp):
                fp.rmdir()
        except OSError:
            pass
