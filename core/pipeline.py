# SPDX-FileCopyrightText: 2026 Alex Gee
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pipeline Orchestrator — composable stages over a unified Output Layout.

Deliberately free of heavy top-level imports (no cv2, torch, pycolmap, or
numpy): production stage implementations are resolved lazily behind
``PipelineAdapters``, allowing tests to exercise every pipeline track and
disk-safety invariant in-process with fake adapters on ``tmp_path``.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional

from .frame_source import (
    IMAGE_EXTENSIONS,
    assert_source_outside_output,
    assert_source_reads_safe,
    export_lens_mask_deliverable,
    list_images_natural,
    pair_fisheye_one_folder,
    pair_fisheye_two_folders,
    relocate_erp_frames_to_colmap,
    stage_fisheye_frames,
    stage_preexisting_lens_masks,
    stage_single_lens_frames,
    staged_frame_stats,
    validate_mask_pairing,
)
from .output_layout import OutputLayout
from .presets import (
    DEFAULT_PRESET,
    VIEW_PRESETS,
    ViewConfig,
    resolve_view_preset_name,
)
from .run_spec import PipelineConfig, detect_input_type  # noqa: F401 (re-export)

logger = logging.getLogger(__name__)

# Minimum fraction of the video's reported frame count that all-frames
# extraction must produce before we treat the run as valid.
_ALL_FRAMES_MIN_RATIO = 0.9

_FISHEYE_DEFAULT_FOCAL_FACTOR = 0.30

_COLMAP_BANDS = {          # weights within the alignment slice; sum to 1.0
    "features": (0.00, 0.15),
    "rig":      (0.15, 0.18),
    "matching": (0.18, 0.50),
    "mapping":  (0.50, 1.00),
}


def _colmap_band(stage: str, pct: float, base: float, top: float) -> float:
    lo, hi = _COLMAP_BANDS.get(stage, (0.0, 1.0))
    frac = lo + max(0.0, min(1.0, pct)) * (hi - lo)
    return base + frac * (top - base)


def _assert_all_frames_complete(
    all_frames: bool, expected_frame_count: int, extracted: int
) -> None:
    """Fail fast when all-frames extraction produced far fewer frames than reported."""
    if not all_frames or expected_frame_count <= 0:
        return
    if extracted < _ALL_FRAMES_MIN_RATIO * expected_frame_count:
        raise RuntimeError(
            f"Extracted {extracted} frames but the video reports about "
            f"{expected_frame_count}. The source video may be incomplete or "
            f"corrupt. If a copy or export was still in progress, wait for it "
            f"to finish and run again."
        )


# ---------------------------------------------------------------------------
# Result data class & pure helpers
# ---------------------------------------------------------------------------


@dataclass
class PipelineResult:
    """Result of a completed (or failed) pipeline run."""

    success: bool
    dataset_path: str = ""
    output_mode: str = ""
    num_source_frames: int = 0
    num_output_images: int = 0
    num_aligned_cameras: int = 0
    num_registered_frames: int = 0
    num_complete_frames: int = 0
    num_partial_frames: int = 0
    views_per_frame: int = 0
    expected_images_by_view: dict[str, int] = field(default_factory=dict)
    registered_images_by_view: dict[str, int] = field(default_factory=dict)
    partial_frame_examples: list[str] = field(default_factory=list)
    dropped_frame_examples: list[str] = field(default_factory=list)
    preset_signature: str = ""
    mask_backend_name: str = ""
    video_backend_name: str = ""
    used_fallback_video_backend: bool = False
    video_backend_error: str = ""
    mask_diagnostics_path: str = ""
    gpu_extraction: bool = False
    masking_timers: dict = field(default_factory=dict)
    elapsed_sec: float = 0.0
    error: str = ""


def _build_runtime_view_config(cfg: PipelineConfig) -> ViewConfig:
    """Resolve the active ViewConfig with output_size and jpeg_quality applied."""
    effective_preset = resolve_view_preset_name(cfg.preset_name, cfg.output_mode)
    base = VIEW_PRESETS.get(effective_preset, VIEW_PRESETS[DEFAULT_PRESET])
    return replace(
        base,
        rings=list(base.rings),
        views=list(base.views),
        output_size=cfg.output_size,
        jpeg_quality=cfg.jpeg_quality,
    )


def _format_preset_signature(preset_name: str, view_config: ViewConfig) -> str:
    """Format a compact geometry summary for timing reports and diagnostics."""
    ring_parts = [
        f"ring(pitch={ring.pitch:g},n={ring.count},fov={ring.fov:g})"
        for ring in view_config.rings
    ]
    free_parts = [
        f"free({view.name},yaw={view.yaw:g},pitch={view.pitch:g},fov={view.fov:g})"
        for view in view_config.views
    ]
    layout = ", ".join(ring_parts + free_parts)
    return (
        f"{preset_name} ({view_config.total_views()} views @ "
        f"{view_config.output_size}px: {layout})"
    )


def _flatten_view_folders(root: Path) -> int:
    """Flatten ``<root>/<view>/<stem>.<ext>`` into ``<root>/<view>_<stem>.<ext>``."""
    moved = 0
    for view_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        prefix = view_dir.name
        for f in sorted(view_dir.iterdir()):
            if f.is_file():
                f.rename(root / f"{prefix}_{f.name}")
                moved += 1
        try:
            view_dir.rmdir()
        except OSError:
            pass
    return moved


def resolve_image_folder_masking(cfg: PipelineConfig) -> str:
    """Resolve image-folder mask behaviour: ``"generate" | "preexisting" | "none"``."""
    mode = (cfg.mask_source or "generate").lower()
    if mode not in ("generate", "preexisting", "none"):
        raise ValueError(f"Unknown mask_source: {cfg.mask_source!r}")
    if mode == "preexisting":
        if cfg.output_mode not in ("pinhole", "erp_native", "fisheye"):
            raise ValueError(
                "Pre-existing masks require Pinhole, ERP Native, or Fisheye "
                f"input, not output_mode={cfg.output_mode!r}."
            )
        if not cfg.preexisting_mask_dir:
            raise ValueError(
                "mask_source='preexisting' requires preexisting_mask_dir to be set."
            )
    return mode


def _count_images_recursive(root: Path) -> int:
    if not root.is_dir():
        return 0
    return sum(
        1
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _resolve_sparse_dir(dataset_dir: Path) -> Path:
    sparse_0 = dataset_dir / "sparse" / "0"
    return sparse_0 if sparse_0.is_dir() else (dataset_dir / "sparse")


def build_colmap_config(
    cfg: PipelineConfig,
    *,
    camera_model: str = "PINHOLE",
    camera_mode: str = "PER_FOLDER",
    camera_params: Optional[str] = None,
    default_focal_length_factor: Optional[float] = None,
    refine_focal_length: bool = True,
    refine_principal_point: bool = False,
    refine_extra_params: bool = False,
    refine_sensor_from_rig: bool = False,
    mapper: Optional[str] = None,
    loop_detection: Optional[bool] = None,
    skip_image_pairs_in_same_frame: bool = False,
    gps_priors: Optional[dict] = None,
):
    """Single canonical factory mapping PipelineConfig -> ColmapConfig."""
    from .colmap_runner import ColmapConfig

    return ColmapConfig(
        camera_model=camera_model,
        camera_mode=camera_mode,
        camera_params=camera_params,
        default_focal_length_factor=default_focal_length_factor,
        matcher=cfg.colmap_matcher or "sequential",
        match_budget_tier=cfg.colmap_match_budget_tier,
        max_num_matches_override=cfg.colmap_max_num_matches,
        refine_focal_length=refine_focal_length,
        refine_principal_point=refine_principal_point,
        refine_extra_params=refine_extra_params,
        refine_sensor_from_rig=refine_sensor_from_rig,
        sift_max_num_features_override=cfg.sift_max_features,
        sift_max_image_size_override=cfg.sift_max_image_size,
        feature_type=cfg.colmap_feature_type,
        matcher_type=cfg.colmap_matcher_type,
        mapper=mapper if mapper is not None else cfg.colmap_mapper,
        ba_solver=cfg.colmap_ba_solver,
        vocab_tree_path=cfg.vocab_tree_path or None,
        loop_detection=cfg.loop_detection if loop_detection is None else loop_detection,
        sequential_overlap=cfg.colmap_sequential_overlap,
        guided_matching=cfg.colmap_guided_matching,
        skip_image_pairs_in_same_frame=skip_image_pairs_in_same_frame,
        gps_priors=gps_priors,
        use_gps_spatial_matching=bool(gps_priors),
        gps_max_distance_m=float(getattr(cfg, "gps_max_distance_m", 50.0)),
        align_to_gps=bool(gps_priors),
        sift_estimate_affine_shape=cfg.colmap_sift_affine_dsp,
        sift_domain_size_pooling=cfg.colmap_sift_affine_dsp,
    )


# ---------------------------------------------------------------------------
# Lazy production stage adapters (seam between PipelineJob and heavy runtimes)
# ---------------------------------------------------------------------------


def _prod_extract_sharpest(
    video_path: str,
    frames_dir: Path,
    cfg: PipelineConfig,
    progress_cb: Callable[[int, int, str], None],
    cancel_check: Callable[[], bool],
):
    from .sharpest_extractor import SharpestConfig, SharpestExtractor

    extract_config = SharpestConfig(
        interval=cfg.interval,
        extraction_sharpness=cfg.extraction_sharpness,
        blur_metric=cfg.blur_metric,
        scene_threshold=cfg.scene_threshold,
        scale_width=cfg.blur_scale_width,
        quality=cfg.quality,
        start_sec=cfg.start_sec,
        end_sec=cfg.end_sec,
        all_frames=cfg.all_frames,
    )
    return SharpestExtractor().extract(
        video_path,
        str(frames_dir),
        extract_config,
        progress_callback=progress_cb,
        cancel_check=cancel_check,
    )


def _prod_extract_paired(
    cfg: PipelineConfig,
    extracted_dir: Path,
    progress_cb: Callable[[int, int, str], None],
    update_fn: Callable[[str, float, str], None],
    cancel_check: Callable[[], bool],
) -> tuple[int, bool]:
    from .paired_extractor import PairedExtractor, PairedExtractorConfig, extract_dual_fisheye

    if cfg.extraction_sharpness == "none":
        extract_mode = "fixed"
        scene_detection = False
    else:
        extract_mode = "sharpest"
        scene_detection = cfg.extraction_sharpness in ("better", "best")

    extract_config = PairedExtractorConfig(
        mode=extract_mode,
        scoring_method=cfg.blur_metric,
        scene_detection=scene_detection,
        interval_sec=cfg.interval,
        quality=cfg.quality,
        scale_width=cfg.blur_scale_width,
        scene_threshold=cfg.scene_threshold,
        start_sec=cfg.start_sec,
        end_sec=cfg.end_sec,
        all_frames=cfg.all_frames,
    )

    rig_layout = getattr(cfg, "rig_layout", "back_to_back") or "back_to_back"
    is_sbs_video = (
        rig_layout == "side_by_side"
        and cfg.source_mode != "split"
        and Path(cfg.video_path).suffix.lower() not in (".osv", ".insv")
    )
    if is_sbs_video:
        from .sbs_fisheye import extract_sbs_fisheye_video

        num_pairs, _sbs_timestamps = extract_sbs_fisheye_video(
            cfg.video_path,
            extracted_dir,
            fps=1.0 / max(0.05, float(cfg.interval)),
            quality=cfg.quality,
            all_frames=cfg.all_frames,
            cancel_check=cancel_check,
            on_progress=lambda frac, msg: update_fn("extraction", frac * 50.0, msg),
        )
        return num_pairs, False

    log_cb = lambda m: (logger.info("[paired_extract] %s", m), print(f"[paired_extract] {m}"))
    if cfg.source_mode == "split":
        if not cfg.front_video_path or not cfg.back_video_path:
            raise RuntimeError(
                "source_mode='split' requires both front_video_path "
                "and back_video_path to be set"
            )
        extract_result = PairedExtractor().extract(
            front_video=cfg.front_video_path,
            back_video=cfg.back_video_path,
            output_dir=str(extracted_dir),
            config=extract_config,
            progress_callback=progress_cb,
            cancel_check=cancel_check,
            log=log_cb,
        )
    else:
        extract_result = extract_dual_fisheye(
            cfg.video_path,
            str(extracted_dir),
            config=extract_config,
            keep_streams=cfg.keep_streams,
            progress_callback=progress_cb,
            cancel_check=cancel_check,
            log=log_cb,
        )

    if not extract_result.success:
        raise RuntimeError(f"Paired fisheye extraction failed: {extract_result.error}")
    num_pairs = extract_result.pair_count
    _assert_all_frames_complete(cfg.all_frames, cfg.expected_frame_count, num_pairs)
    return num_pairs, bool(getattr(extract_result, "gpu_accelerated", False))


def _prod_run_erp_masking(
    cfg: PipelineConfig,
    frames_dir: Path,
    output_dir: Path,
    erp_mask_dir: Path,
    view_config: ViewConfig,
    write_per_view: bool,
    progress_cb: Callable[[int, int, str], None],
    update_fn: Callable[[str, float, str], None],
    progress_base: float,
):
    from .masker import MaskConfig, Masker, MaskResult, is_masking_available
    from .setup_checks import is_sam3_masking_ready

    if cfg.masking_method == "sam3_cubemap":
        if not is_sam3_masking_ready():
            raise RuntimeError(
                "SAM 3 masking requires sam3 + weights. "
                "Install SAM 3 via the plugin settings panel."
            )
        from .sam3_masker import Sam3CubemapMasker, Sam3MaskerConfig

        update_fn("masking", progress_base, "Initializing SAM 3 masker...")
        sam3_masker = Sam3CubemapMasker(
            Sam3MaskerConfig(
                prompts=cfg.mask_prompts,
                confidence_threshold=0.3,
                output_size=cfg.output_size,
                enable_diagnostics=cfg.enable_diagnostics,
            )
        )
        sam3_masker.initialize()
        try:
            sam3_result = sam3_masker.process_frames(
                frames_dir=str(frames_dir),
                output_dir=str(output_dir),
                view_config=view_config,
                erp_mask_dir=str(erp_mask_dir),
                progress_callback=progress_cb,
                write_per_view=write_per_view,
            )
        finally:
            sam3_masker.cleanup()

        if not sam3_result.success:
            error = getattr(sam3_result, "error", "") or "unknown error"
            raise RuntimeError(f"SAM 3 masking failed: {error}")

        return MaskResult(
            success=sam3_result.success,
            total_frames=sam3_result.total_frames,
            masked_frames=sam3_result.masked_frames,
            masks_dir=(
                sam3_result.mask_dir if write_per_view
                else (sam3_result.erp_mask_dir or str(erp_mask_dir))
            ),
            diagnostics_path=getattr(sam3_result, "diagnostics_path", ""),
            backend_name=getattr(sam3_result, "backend_name", "Sam3Backend"),
            masking_timers=getattr(sam3_result, "timers", {}),
        )

    if not is_masking_available():
        raise RuntimeError(
            "Operator masking requires the full masking stack, including "
            "SAM v2 video tracking. Install masking before enabling it."
        )

    update_fn("masking", progress_base, "Initializing masking backend...")
    masker = Masker(
        MaskConfig(
            targets=cfg.mask_prompts,
            output_size=cfg.output_size,
            backend_preference="yolo_sam1",
            views=view_config.get_all_views(),
            enable_diagnostics=cfg.enable_diagnostics,
        )
    )
    masker.initialize()
    try:
        return masker.process_frames(
            str(frames_dir),
            str(erp_mask_dir),
            progress_callback=progress_cb,
        )
    finally:
        masker.cleanup()


def _prod_run_cubemap_masking(
    cfg: PipelineConfig,
    images_dir: Path,
    masks_dir: Path,
    view_config: ViewConfig,
    progress_cb: Callable[[int, int, str], None],
):
    from .masker import MaskConfig, Masker, is_masking_available

    if not is_masking_available():
        raise RuntimeError(
            "Operator masking requires the full masking stack, including "
            "SAM v2 video tracking. Install masking before enabling it."
        )
    masker = Masker(
        MaskConfig(
            targets=cfg.mask_prompts,
            output_size=cfg.output_size,
            backend_preference="yolo_sam1",
            views=view_config.get_all_views(),
            enable_synthetic=False,
            enable_diagnostics=cfg.enable_diagnostics,
        )
    )
    masker.initialize()
    try:
        return masker.process_reframed_views(
            images_dir,
            masks_dir,
            views=view_config.get_all_views(),
            progress_callback=progress_cb,
        )
    finally:
        masker.cleanup()


def _prod_run_fisheye_masking(
    cfg: PipelineConfig,
    lens_frames_root: Path,
    masks_root: Path,
    lenses: tuple[str, ...],
    update_fn: Callable[[str, float, str], None],
    cancel_check: Callable[[], bool],
) -> int:
    """Shared SAM 3 + fisheye circle masking loop for single and dual fisheye."""
    import cv2
    import numpy as np

    from .backends import Sam3Backend
    from .fisheye_circle_mask import generate_fisheye_circle_mask
    from .win_paths import imread_unicode, imwrite_unicode

    update_fn("masking", 20.0, "Initializing SAM 3 for fisheye masking...")
    backend = Sam3Backend(confidence_threshold=0.3)
    backend.initialize()
    try:
        total_frames = sum(
            len([
                f for f in (lens_frames_root / lens).iterdir()
                if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png")
            ])
            for lens in lenses
            if (lens_frames_root / lens).is_dir()
        )
        frame_idx = 0
        circle_cache: dict[tuple[int, int], Any] = {}

        for lens in lenses:
            lens_frames_dir = lens_frames_root / lens
            if not lens_frames_dir.is_dir():
                continue
            lens_masks_dir = masks_root / lens
            lens_masks_dir.mkdir(parents=True, exist_ok=True)
            frame_files = sorted(
                f for f in lens_frames_dir.iterdir()
                if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png")
            )
            for frame_file in frame_files:
                if cancel_check():
                    raise RuntimeError("Cancelled")
                frame_idx += 1
                pct = 20.0 + (frame_idx / max(total_frames, 1)) * 25.0
                update_fn(
                    "masking",
                    pct,
                    f"SAM 3 masking {lens}/{frame_file.name} ({frame_idx}/{total_frames})",
                )
                image = imread_unicode(frame_file, cv2_mod=cv2)
                if image is None:
                    logger.warning("Could not read %s, skipping", frame_file)
                    continue

                h, w = image.shape[:2]
                detection = backend.detect_and_segment(image, cfg.mask_prompts)
                keep_mask = ((detection == 0).astype(np.uint8)) * 255

                cache_key = (w, h)
                if cache_key not in circle_cache:
                    circle = generate_fisheye_circle_mask(
                        w, h, margin_percent=cfg.fisheye_circle_margin,
                    )
                    circle_cache[cache_key] = (1 - circle).astype(np.uint8) * 255
                final_mask = cv2.bitwise_and(keep_mask, circle_cache[cache_key])
                imwrite_unicode(lens_masks_dir / f"{frame_file.stem}.png", final_mask, cv2_mod=cv2)

        logger.info("Fisheye masking complete: %d frames across %d lens(es)", frame_idx, len(lenses))
        return frame_idx
    finally:
        backend.cleanup()


def _prod_apply_overlap_masks(
    view_config: ViewConfig,
    output_size: int,
    operator_masks_dir: Path,
    dest_dir: Path,
) -> bool:
    """Combine per-view operator masks with Voronoi anti-overlap masks in *dest_dir*."""
    from .overlap_mask import compute_overlap_masks

    overlap_masks = compute_overlap_masks(view_config.get_all_views(), output_size)
    if overlap_masks is None:
        return False
    import cv2
    from .win_paths import imread_unicode, imwrite_unicode

    shutil.copytree(operator_masks_dir, dest_dir)
    for view_name, voronoi_mask in overlap_masks.items():
        view_mask_dir = dest_dir / view_name
        if not view_mask_dir.is_dir():
            continue
        for mask_file in view_mask_dir.iterdir():
            if mask_file.suffix.lower() != ".png":
                continue
            operator_mask = imread_unicode(mask_file, cv2.IMREAD_GRAYSCALE, cv2_mod=cv2)
            if operator_mask is None:
                continue
            combined = cv2.bitwise_and(operator_mask, voronoi_mask)
            imwrite_unicode(mask_file, combined, cv2_mod=cv2)
    return True


def _prod_reframe_batch(
    view_config: ViewConfig,
    input_dir: Path,
    output_dir: Path,
    mask_dir: Optional[str],
    progress_cb: Callable[[int, int, str], None],
):
    from .reframer import Reframer

    return Reframer(view_config).reframe_batch(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        mask_dir=mask_dir,
        progress_callback=progress_cb,
    )


def _prod_run_colmap(
    images_dir: Path,
    output_dir: Path,
    rig_config_path: Optional[str],
    mask_path: Optional[str],
    colmap_config: Any,
    progress_cb: Callable[[str, float, str], None],
    cancel_check: Callable[[], bool],
):
    from .colmap_runner import ColmapRunner

    return ColmapRunner(
        images_dir=str(images_dir),
        output_dir=str(output_dir),
        rig_config_path=rig_config_path,
        mask_path=mask_path,
        config=colmap_config,
        on_progress=progress_cb,
        cancel_check=cancel_check,
    ).run()


def _prod_probe_image_dimensions(image_path: str | Path) -> tuple[int, int]:
    from .frame_source import _image_dimensions

    try:
        return _image_dimensions(image_path)
    except Exception:
        import cv2
        from .win_paths import imread_unicode

        img = imread_unicode(image_path, cv2_mod=cv2)
        if img is None:
            return 0, 0
        h, w = img.shape[:2]
        return int(w), int(h)


@dataclass
class PipelineAdapters:
    """Injectable stage adapters for PipelineJob (defaults resolve lazily to production)."""

    extract_sharpest: Optional[Callable[..., Any]] = None
    extract_paired: Optional[Callable[..., tuple[int, bool]]] = None
    run_erp_masking: Optional[Callable[..., Any]] = None
    run_cubemap_masking: Optional[Callable[..., Any]] = None
    run_fisheye_masking: Optional[Callable[..., int]] = None
    apply_overlap_masks: Optional[Callable[..., bool]] = None
    reframe_batch: Optional[Callable[..., Any]] = None
    write_rig_config: Optional[Callable[..., Any]] = None
    write_dual_fisheye_rig_config: Optional[Callable[..., Any]] = None
    run_colmap: Optional[Callable[..., Any]] = None
    write_erp_native_transforms: Optional[Callable[..., Path]] = None
    write_erp_propagated_transforms: Optional[Callable[..., Path]] = None
    write_fisheye_transforms: Optional[Callable[..., Path]] = None
    write_native_propagated_transforms: Optional[Callable[..., Path]] = None
    infer_shared_pinhole_camera_params: Optional[Callable[..., tuple]] = None
    infer_fisheye_camera_params: Optional[Callable[..., Optional[str]]] = None
    fisheye_pinhole_preset: Optional[Callable[[], Any]] = None
    check_loaded_pycolmap: Optional[Callable[[], None]] = None
    probe_image_dimensions: Optional[Callable[[str | Path], tuple[int, int]]] = None

    def get_extract_sharpest(self):
        return self.extract_sharpest or _prod_extract_sharpest

    def get_extract_paired(self):
        return self.extract_paired or _prod_extract_paired

    def get_run_erp_masking(self):
        return self.run_erp_masking or _prod_run_erp_masking

    def get_run_cubemap_masking(self):
        return self.run_cubemap_masking or _prod_run_cubemap_masking

    def get_run_fisheye_masking(self):
        return self.run_fisheye_masking or _prod_run_fisheye_masking

    def get_apply_overlap_masks(self):
        return self.apply_overlap_masks or _prod_apply_overlap_masks

    def get_reframe_batch(self):
        return self.reframe_batch or _prod_reframe_batch

    def get_write_rig_config(self):
        if self.write_rig_config is not None:
            return self.write_rig_config
        from .rig_config import write_rig_config
        return write_rig_config

    def get_write_dual_fisheye_rig_config(self):
        if self.write_dual_fisheye_rig_config is not None:
            return self.write_dual_fisheye_rig_config
        from .rig_config import write_dual_fisheye_rig_config
        return write_dual_fisheye_rig_config

    def get_run_colmap(self):
        return self.run_colmap or _prod_run_colmap

    def get_write_erp_native_transforms(self):
        if self.write_erp_native_transforms is not None:
            return self.write_erp_native_transforms
        from .transforms_writer import write_erp_native_transforms
        return write_erp_native_transforms

    def get_write_erp_propagated_transforms(self):
        if self.write_erp_propagated_transforms is not None:
            return self.write_erp_propagated_transforms
        from .transforms_writer import write_erp_propagated_transforms
        return write_erp_propagated_transforms

    def get_write_fisheye_transforms(self):
        if self.write_fisheye_transforms is not None:
            return self.write_fisheye_transforms
        from .transforms_writer import write_fisheye_transforms
        return write_fisheye_transforms

    def get_write_native_propagated_transforms(self):
        if self.write_native_propagated_transforms is not None:
            return self.write_native_propagated_transforms
        from .transforms_writer import write_native_propagated_transforms
        return write_native_propagated_transforms

    def get_infer_shared_pinhole_camera_params(self):
        if self.infer_shared_pinhole_camera_params is not None:
            return self.infer_shared_pinhole_camera_params
        from .colmap_runner import infer_shared_pinhole_camera_params
        return infer_shared_pinhole_camera_params

    def get_infer_fisheye_camera_params(self):
        if self.infer_fisheye_camera_params is not None:
            return self.infer_fisheye_camera_params
        from .fisheye_priors import infer_fisheye_camera_params
        return infer_fisheye_camera_params

    def get_fisheye_pinhole_preset(self):
        if self.fisheye_pinhole_preset is not None:
            return self.fisheye_pinhole_preset()
        from .fisheye_reframer import FISHEYE_PINHOLE_PRESET
        return FISHEYE_PINHOLE_PRESET

    def run_pycolmap_guard(self) -> None:
        if self.check_loaded_pycolmap is not None:
            self.check_loaded_pycolmap()
            return
        from .pycolmap_guard import check_loaded_pycolmap
        check_loaded_pycolmap()

    def get_probe_image_dimensions(self):
        return self.probe_image_dimensions or _prod_probe_image_dimensions


# ---------------------------------------------------------------------------
# PipelineJob — background thread wrapper + composable flows
# ---------------------------------------------------------------------------


class PipelineJob:
    """Runs the 360° preparation pipeline on a background thread or synchronously."""

    def __init__(
        self,
        config: PipelineConfig,
        on_progress: Optional[Callable[[str, float, str], None]] = None,
        on_complete: Optional[Callable[[PipelineResult], None]] = None,
        *,
        adapters: Optional[PipelineAdapters] = None,
    ):
        self._config = config
        self._on_progress = on_progress
        self._on_complete = on_complete
        self._adapters = adapters or PipelineAdapters()
        self._cancel_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._lock = threading.Lock()
        self._stage = ""
        self._progress = 0.0
        self._status = ""

    # -- public controls ----------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> PipelineResult:
        """Run the pipeline synchronously and return its PipelineResult."""
        t0 = time.time()
        try:
            self._adapters.run_pycolmap_guard()
            return self._run_stages(self._config, t0)
        except Exception as exc:
            elapsed = time.time() - t0
            if self._check_cancel():
                logger.info("Pipeline cancelled after %.1fs", elapsed)
                return PipelineResult(
                    success=False, error="Cancelled", elapsed_sec=elapsed
                )
            logger.exception("Pipeline failed after %.1fs", elapsed)
            return PipelineResult(
                success=False, error=str(exc), elapsed_sec=elapsed
            )

    @property
    def stage(self) -> str:
        with self._lock:
            return self._stage

    @property
    def progress(self) -> float:
        with self._lock:
            return self._progress

    @property
    def status(self) -> str:
        with self._lock:
            return self._status

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # -- internal helpers ---------------------------------------------------

    def _check_cancel(self) -> bool:
        return self._cancel_event.is_set()

    def _update(self, stage: str, progress: float, status: str) -> None:
        with self._lock:
            self._stage = stage
            self._progress = progress
            self._status = status
        if self._on_progress:
            try:
                self._on_progress(stage, progress, status)
            except Exception:
                logger.exception("Pipeline progress callback failed")

    def _run(self) -> None:
        result = self.run()
        if self._on_complete:
            try:
                self._on_complete(result)
            except Exception:
                logger.exception("on_complete callback raised")

    @staticmethod
    def _make_result(
        cfg: PipelineConfig,
        *,
        dataset_path: str | Path,
        num_source_frames: int,
        num_output_images: int,
        colmap_result: Any,
        preset_signature: str,
        t0: float,
        mask_result: Any = None,
        gpu_extraction: bool = False,
    ) -> PipelineResult:
        return PipelineResult(
            success=True,
            dataset_path=str(dataset_path),
            output_mode=cfg.output_mode,
            num_source_frames=num_source_frames,
            num_output_images=num_output_images,
            num_aligned_cameras=getattr(colmap_result, "num_registered_images", 0),
            num_registered_frames=getattr(colmap_result, "num_registered_frames", 0),
            num_complete_frames=getattr(colmap_result, "num_complete_frames", 0),
            num_partial_frames=getattr(colmap_result, "num_partial_frames", 0),
            views_per_frame=getattr(colmap_result, "views_per_frame", 0),
            expected_images_by_view=getattr(colmap_result, "expected_images_by_view", {}) or {},
            registered_images_by_view=getattr(colmap_result, "registered_images_by_view", {}) or {},
            partial_frame_examples=getattr(colmap_result, "partial_frame_examples", []) or [],
            dropped_frame_examples=getattr(colmap_result, "dropped_frame_examples", []) or [],
            preset_signature=preset_signature,
            mask_backend_name=getattr(mask_result, "backend_name", "") if mask_result else "",
            video_backend_name=getattr(mask_result, "video_backend_name", "") if mask_result else "",
            used_fallback_video_backend=(
                getattr(mask_result, "used_fallback_video_backend", False) if mask_result else False
            ),
            video_backend_error=getattr(mask_result, "video_backend_error", "") if mask_result else "",
            mask_diagnostics_path=getattr(mask_result, "diagnostics_path", "") if mask_result else "",
            gpu_extraction=gpu_extraction,
            masking_timers=getattr(mask_result, "masking_timers", {}) if mask_result else {},
            elapsed_sec=time.time() - t0,
        )

    # -- GPS collection helpers (issue #7) ----------------------------------

    @staticmethod
    def _collect_folder_gps(cfg: PipelineConfig, source_dir: str | Path) -> Optional[dict]:
        from .gps_priors import collect_folder_exif_gps, find_gps_sidecar, parse_csv_gps

        src = Path(source_dir)
        gps_map: dict = {}
        if src.is_dir():
            files, _ = list_images_natural(src)
            gps_map.update(collect_folder_exif_gps(files))
        sidecar = getattr(cfg, "gps_file_path", "") or find_gps_sidecar(src)
        if sidecar and Path(sidecar).suffix.lower() == ".csv":
            _, by_name = parse_csv_gps(sidecar)
            for k, v in by_name.items():
                gps_map.setdefault(k, v)
        return gps_map or None

    @staticmethod
    def _collect_video_gps_for_frames(
        cfg: PipelineConfig,
        video_path: str | Path,
        frame_names: list[str],
        timestamps_sec: Optional[list[float]] = None,
    ) -> Optional[dict]:
        from .gps_priors import extract_video_gps, interpolate_gps_for_timestamps

        sidecar = getattr(cfg, "gps_file_path", "") or None
        fixes, by_name = extract_video_gps(video_path, sidecar_path=sidecar)
        gps_map: dict = dict(by_name)
        if fixes and frame_names:
            if not timestamps_sec or len(timestamps_sec) != len(frame_names):
                interval = max(0.05, float(cfg.interval))
                timestamps_sec = [idx * interval for idx in range(len(frame_names))]
            interp = interpolate_gps_for_timestamps(fixes, timestamps_sec)
            for idx, fix in interp.items():
                name = frame_names[idx]
                gps_map[name] = fix
                gps_map[Path(name).stem] = fix
        return gps_map or None

    @classmethod
    def _collect_paired_fisheye_gps(
        cls,
        cfg: PipelineConfig,
        manifest_path: Path,
        front_dir: Path,
    ) -> Optional[dict]:
        video_src = cfg.front_video_path if cfg.source_mode == "split" else cfg.video_path
        if not video_src:
            return None
        frame_names: list[str] = []
        timestamps: list[float] = []
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                for pair in manifest.get("pairs") or []:
                    fid = pair.get("frame_id") or Path(pair.get("front_image", "")).stem
                    if fid:
                        frame_names.append(str(fid))
                        ts = pair.get("timestamp_sec")
                        if ts is not None:
                            timestamps.append(float(ts))
            except Exception:
                frame_names = []
                timestamps = []
        if not frame_names and front_dir.is_dir():
            frame_names = sorted(p.stem for p in front_dir.iterdir() if p.is_file())
        return cls._collect_video_gps_for_frames(
            cfg,
            video_src,
            frame_names,
            timestamps if len(timestamps) == len(frame_names) else None,
        )

    @staticmethod
    def _collect_paired_folder_gps(
        cfg: PipelineConfig, pairs: list[tuple[Path, Path]], front_src: str | Path
    ) -> Optional[dict]:
        from .gps_priors import extract_exif_gps, find_gps_sidecar, parse_csv_gps

        gps_map: dict = {}
        sidecar = getattr(cfg, "gps_file_path", "") or find_gps_sidecar(front_src)
        csv_by_name: dict = {}
        if sidecar and Path(sidecar).suffix.lower() == ".csv":
            _, csv_by_name = parse_csv_gps(sidecar)
        for i, (fp, bp) in enumerate(pairs, start=1):
            fix = (
                extract_exif_gps(fp)
                or extract_exif_gps(bp)
                or csv_by_name.get(fp.name)
                or csv_by_name.get(fp.stem)
            )
            if fix is not None:
                gps_map[f"{i:06d}"] = fix
        return gps_map or None

    # -- Top-level dispatch -------------------------------------------------

    def _run_stages(self, cfg: PipelineConfig, t0: float) -> PipelineResult:
        if cfg.output_mode == "fisheye" or cfg.input_type in ("dual_fisheye", "single_fisheye"):
            return self._run_fisheye(cfg, t0)

        is_folder = bool(cfg.image_source_dir)
        if cfg.output_mode == "erp_native":
            return self._run_erp_native(cfg, t0, is_image_folder=is_folder)
        return self._run_erp_pinhole(cfg, t0, is_image_folder=is_folder)

    # ------------------------------------------------------------------
    # Flow A: ERP Pinhole (video AND image folder)
    # ------------------------------------------------------------------

    def _run_erp_pinhole(
        self, cfg: PipelineConfig, t0: float, *, is_image_folder: bool
    ) -> PipelineResult:
        out = Path(cfg.output_dir)
        if is_image_folder:
            assert_source_reads_safe(cfg.image_source_dir, cfg.output_dir)

        out.mkdir(parents=True, exist_ok=True)
        colmap_dir = out / "colmap"
        colmap_dir.mkdir(parents=True, exist_ok=True)
        images_dir = colmap_dir / "images"
        extracted_dir = out / "extracted"

        # Stage 1: Acquire ERP frames
        extract_result: Any = None
        gpu_accel = False
        if is_image_folder:
            mask_source = resolve_image_folder_masking(cfg)
            self._update("staging", 0.0, "Reading image folder...")
            frames_dir = Path(cfg.image_source_dir)
            num_source_frames, _w, _h = staged_frame_stats(frames_dir)
            _assert_all_frames_complete(cfg.all_frames, cfg.expected_frame_count, num_source_frames)
            erp_masks_dir = out / "masks"
        else:
            mask_source = "generate" if cfg.enable_masking else "none"
            frames_dir = extracted_dir / "frames"
            erp_masks_dir = extracted_dir / "masks"
            self._update(
                "extraction",
                0.0,
                "Extracting frames..." if cfg.extraction_sharpness == "none"
                else "Extracting sharpest frames...",
            )
            extract_result = self._adapters.get_extract_sharpest()(
                cfg.video_path,
                frames_dir,
                cfg,
                lambda cur, tot, msg: self._update("extraction", (cur / max(tot, 1)) * 20.0, msg),
                self._check_cancel,
            )
            if not extract_result.success:
                raise RuntimeError(f"Frame extraction failed: {extract_result.error}")
            num_source_frames = extract_result.frames_extracted
            _assert_all_frames_complete(cfg.all_frames, cfg.expected_frame_count, num_source_frames)
            gpu_accel = bool(getattr(extract_result, "gpu_accelerated", False))

        if self._check_cancel():
            raise RuntimeError("Cancelled")

        # Stage 2+3: Masking & Reframing
        effective_preset = resolve_view_preset_name(cfg.preset_name, cfg.output_mode)
        view_config = _build_runtime_view_config(cfg)
        preset_signature = _format_preset_signature(effective_preset, view_config)
        is_cubemap = effective_preset == "cubemap"
        mask_result: Any = None
        reframe_mask_dir: Optional[str] = None
        num_output_images = 0

        if is_image_folder and mask_source == "preexisting":
            self._update("masking", 20.0, "Validating pre-existing masks...")
            assert_source_outside_output(cfg.preexisting_mask_dir, cfg.output_dir)
            src_frames, _ = list_images_natural(frames_dir)
            user_masks, _ = list_images_natural(cfg.preexisting_mask_dir)
            validate_mask_pairing(src_frames, user_masks)
            erp_masks_dir.mkdir(parents=True, exist_ok=True)
            for m in user_masks:
                shutil.copy2(m, erp_masks_dir / m.name)
            reframe_mask_dir = str(erp_masks_dir)
            num_output_images = self._reframe_erp_pinhole(
                view_config, frames_dir, images_dir, reframe_mask_dir, base_pct=45.0, span_pct=10.0
            )
        elif mask_source == "generate" and cfg.enable_masking and cfg.masking_method == "sam3_cubemap":
            write_per_view = not is_image_folder
            erp_masks_dir.mkdir(parents=True, exist_ok=True)
            mask_result = self._adapters.get_run_erp_masking()(
                cfg,
                frames_dir,
                colmap_dir if write_per_view else out,
                erp_masks_dir,
                view_config,
                write_per_view,
                lambda cur, tot, msg: self._update("masking", 20.0 + (cur / max(tot, 1)) * 15.0, msg),
                self._update,
                20.0,
            )
            if self._check_cancel():
                raise RuntimeError("Cancelled")
            reframe_mask_dir = None if write_per_view else str(erp_masks_dir)
            num_output_images = self._reframe_erp_pinhole(
                view_config, frames_dir, images_dir, reframe_mask_dir, base_pct=35.0, span_pct=15.0
            )
        elif (not is_image_folder) and is_cubemap and cfg.enable_masking:
            num_output_images = self._reframe_erp_pinhole(
                view_config, frames_dir, images_dir, None, base_pct=20.0, span_pct=10.0
            )
            self._update("masking", 30.0, "Initializing masking backend...")
            mask_result = self._adapters.get_run_cubemap_masking()(
                cfg,
                images_dir,
                colmap_dir / "masks",
                view_config,
                lambda cur, tot, msg: self._update("masking", 30.0 + (cur / max(tot, 1)) * 15.0, msg),
            )
            if self._check_cancel():
                raise RuntimeError("Cancelled")
        else:
            if mask_source == "generate" and cfg.enable_masking:
                erp_masks_dir.mkdir(parents=True, exist_ok=True)
                mask_result = self._adapters.get_run_erp_masking()(
                    cfg,
                    frames_dir,
                    out,
                    erp_masks_dir,
                    view_config,
                    False,
                    lambda cur, tot, msg: self._update("masking", 20.0 + (cur / max(tot, 1)) * 25.0, msg),
                    self._update,
                    20.0,
                )
                if mask_result and mask_result.success and mask_result.masked_frames > 0:
                    reframe_mask_dir = str(erp_masks_dir)
                if self._check_cancel():
                    raise RuntimeError("Cancelled")
            num_output_images = self._reframe_erp_pinhole(
                view_config, frames_dir, images_dir, reframe_mask_dir, base_pct=45.0, span_pct=10.0
            )

        # Stage 3.5: Voronoi overlap masks
        operator_masks_dir = colmap_dir / "masks"
        overlap_masks_dir = (
            (colmap_dir / "colmap_masks") if is_image_folder else (extracted_dir / "colmap_masks")
        )
        if overlap_masks_dir.exists():
            shutil.rmtree(overlap_masks_dir, ignore_errors=True)
        if (
            cfg.enable_masking
            and cfg.enable_overlap_masks
            and mask_result
            and mask_result.success
            and operator_masks_dir.is_dir()
        ):
            self._update("overlap_masks", 55.0, "Computing overlap masks...")
            self._adapters.get_apply_overlap_masks()(
                view_config, cfg.output_size, operator_masks_dir, overlap_masks_dir
            )
            if self._check_cancel():
                raise RuntimeError("Cancelled")

        # Stage 4: Rig config
        self._update("rig_config", 56.0, "Generating rig configuration...")
        rig_config_path = str(colmap_dir / "rig_config.json")
        self._adapters.get_write_rig_config()(view_config, rig_config_path)

        # Stage 5: COLMAP alignment
        self._update("colmap", 57.0, "Running COLMAP alignment...")
        view_fovs = [fov for _yaw, _pitch, fov, _name, _flip in view_config.get_all_views()]
        camera_params, default_focal_length_factor, _shared_fov = (
            self._adapters.get_infer_shared_pinhole_camera_params()(view_fovs, cfg.output_size)
        )
        gps_priors = None
        if getattr(cfg, "use_gps", False):
            if is_image_folder:
                gps_priors = self._collect_folder_gps(cfg, frames_dir)
            else:
                frame_names = [Path(p).name for p in getattr(extract_result, "frame_paths", []) or []]
                frame_ts = getattr(extract_result, "timestamps", None)
                gps_priors = self._collect_video_gps_for_frames(cfg, cfg.video_path, frame_names, frame_ts)

        colmap_config = build_colmap_config(
            cfg,
            camera_params=camera_params,
            default_focal_length_factor=default_focal_length_factor,
            refine_focal_length=True,
            loop_detection=False,
            gps_priors=gps_priors,
        )
        effective_mask_path = overlap_masks_dir if overlap_masks_dir.is_dir() else operator_masks_dir
        try:
            colmap_result = self._adapters.get_run_colmap()(
                images_dir,
                colmap_dir,
                rig_config_path,
                str(effective_mask_path) if effective_mask_path.is_dir() else None,
                colmap_config,
                lambda stage, pct, msg: self._update("colmap", _colmap_band(stage, pct, 57.0, 85.0), msg),
                self._check_cancel,
            )
        finally:
            if overlap_masks_dir.is_dir():
                shutil.rmtree(overlap_masks_dir, ignore_errors=True)

        if not colmap_result.success:
            raise RuntimeError(f"COLMAP failed: {colmap_result.error}")

        # Stage 6: Deliverables & cleanup (video only; image folder left untouched)
        self._update("output", 85.0, "COLMAP dataset ready")
        if not is_image_folder:
            layout = OutputLayout.for_run(cfg.output_dir, "pinhole")
            if cfg.keep_extracted_data:
                layout.relocate_manifest(frames_dir / "extraction_manifest.json", out)
                relocate_erp_frames_to_colmap(frames_dir, out)
                if erp_masks_dir.is_dir():
                    dest_masks = layout.masks_deliverable_dir
                    dest_masks.mkdir(parents=True, exist_ok=True)
                    for m in sorted(erp_masks_dir.glob("*.png")):
                        shutil.move(str(m), str(dest_masks / m.name))
                for d in (erp_masks_dir, frames_dir, extracted_dir):
                    try:
                        d.rmdir()
                    except OSError:
                        pass
            else:
                layout.cleanup_work_dir(extracted_dir)

        self._update("complete", 100.0, "Pipeline complete")
        return self._make_result(
            cfg,
            dataset_path=colmap_result.reconstruction_path,
            num_source_frames=num_source_frames,
            num_output_images=num_output_images,
            colmap_result=colmap_result,
            preset_signature=preset_signature,
            t0=t0,
            mask_result=mask_result,
            gpu_extraction=gpu_accel,
        )

    def _reframe_erp_pinhole(
        self,
        view_config: ViewConfig,
        frames_dir: Path,
        images_dir: Path,
        mask_dir: Optional[str],
        *,
        base_pct: float,
        span_pct: float,
    ) -> int:
        self._update("reframe", base_pct, "Reframing to pinhole views...")
        reframe_result = self._adapters.get_reframe_batch()(
            view_config,
            frames_dir,
            images_dir,
            mask_dir,
            lambda cur, tot, fn: self._update(
                "reframe", base_pct + (cur / max(tot, 1)) * span_pct, f"Reframing {cur}/{tot}: {fn}"
            ),
        )
        if not reframe_result.success and reframe_result.output_count == 0:
            errors = "; ".join(reframe_result.errors) if reframe_result.errors else "unknown"
            raise RuntimeError(f"Reframing failed: {errors}")
        if self._check_cancel():
            raise RuntimeError("Cancelled")
        return reframe_result.output_count

    # ------------------------------------------------------------------
    # Flow B: ERP Native (video AND image folder, native / pinhole / both)
    # ------------------------------------------------------------------

    def _run_erp_native(
        self, cfg: PipelineConfig, t0: float, *, is_image_folder: bool = False
    ) -> PipelineResult:
        if is_image_folder:
            assert_source_reads_safe(cfg.image_source_dir, cfg.output_dir)

        layout = OutputLayout.for_run(cfg.output_dir, cfg.training_output)
        out = layout.output_root
        out.mkdir(parents=True, exist_ok=True)
        extracted_dir = out / "extracted"
        view_config = _build_runtime_view_config(cfg)

        # Mask destination under unified OutputLayout
        masks_dir = (
            layout.native_dataset_dir / "masks"
            if layout.keep_native
            else layout.masks_deliverable_dir
        )

        # Stage 1: Acquire ERP frames
        gpu_accel = False
        erp_width = 0
        erp_height = 0
        if is_image_folder:
            mask_source = resolve_image_folder_masking(cfg)
            self._update("staging", 0.0, "Reading image folder...")
            frames_dir = Path(cfg.image_source_dir)
            num_source_frames, erp_width, erp_height = staged_frame_stats(frames_dir)
            _assert_all_frames_complete(cfg.all_frames, cfg.expected_frame_count, num_source_frames)
        else:
            mask_source = "generate" if cfg.enable_masking else "none"
            frames_dir = extracted_dir / "frames"
            self._update(
                "extraction",
                0.0,
                "Extracting frames..." if cfg.extraction_sharpness == "none"
                else "Extracting sharpest frames...",
            )
            extract_result = self._adapters.get_extract_sharpest()(
                cfg.video_path,
                frames_dir,
                cfg,
                lambda cur, tot, msg: self._update("extraction", (cur / max(tot, 1)) * 30.0, msg),
                self._check_cancel,
            )
            if not extract_result.success:
                raise RuntimeError(f"Frame extraction failed: {extract_result.error}")
            num_source_frames = extract_result.frames_extracted
            _assert_all_frames_complete(cfg.all_frames, cfg.expected_frame_count, num_source_frames)
            gpu_accel = bool(getattr(extract_result, "gpu_accelerated", False))
            if getattr(extract_result, "frame_paths", None):
                erp_width, erp_height = self._adapters.get_probe_image_dimensions()(
                    extract_result.frame_paths[0]
                )

        if self._check_cancel():
            raise RuntimeError("Cancelled")

        # Stage 2: Masking (optional)
        mask_result: Any = None
        equirect_mask_dir: Optional[str] = None
        if is_image_folder and mask_source == "preexisting":
            self._update("masking", 20.0, "Validating pre-existing masks...")
            assert_source_outside_output(cfg.preexisting_mask_dir, cfg.output_dir)
            src_frames, _ = list_images_natural(frames_dir)
            user_masks, _ = list_images_natural(cfg.preexisting_mask_dir)
            validate_mask_pairing(src_frames, user_masks)
            masks_dir.mkdir(parents=True, exist_ok=True)
            for m in user_masks:
                shutil.copy2(m, masks_dir / m.name)
            equirect_mask_dir = str(masks_dir)
        elif mask_source == "generate" and cfg.enable_masking:
            masks_dir.mkdir(parents=True, exist_ok=True)
            base_pct = 20.0 if is_image_folder else 30.0
            mask_result = self._adapters.get_run_erp_masking()(
                cfg,
                frames_dir,
                out,
                masks_dir,
                view_config,
                False,
                lambda cur, tot, msg: self._update("masking", base_pct + (cur / max(tot, 1)) * 20.0, msg),
                self._update,
                base_pct,
            )
            if masks_dir.is_dir():
                equirect_mask_dir = str(masks_dir)
            if self._check_cancel():
                raise RuntimeError("Cancelled")

        # Stage 3: Native EQUIRECTANGULAR COLMAP solve
        native_dir = layout.prepare_native_dir()
        colmap_result, num_output_images = self._erp_native_solve(
            cfg,
            frames_dir,
            native_dir,
            equirect_mask_dir,
            move_frames=layout.keep_native,
            is_image_folder=is_image_folder,
        )
        if not colmap_result.success:
            raise RuntimeError(f"COLMAP failed: {colmap_result.error}")

        def _finalize_video_extracted(manifest_dest: Path) -> None:
            if is_image_folder:
                return
            layout.relocate_manifest(frames_dir / "extraction_manifest.json", manifest_dest)
            for d in (frames_dir, extracted_dir):
                try:
                    d.rmdir()
                except OSError:
                    pass

        sparse_dir = _resolve_sparse_dir(native_dir)

        # Stage 4: Export native transforms and/or propagated pinhole dataset
        if layout.keep_native:
            _finalize_video_extracted(native_dir)
            self._update("output", 90.0, "Writing native ERP transforms.json...")
            transforms_path = self._adapters.get_write_erp_native_transforms()(
                colmap_sparse_dir=sparse_dir,
                output_dir=native_dir,
                masks_dir=masks_dir if masks_dir.is_dir() else None,
                erp_width=erp_width,
                erp_height=erp_height,
                log_fn=logger.info,
            )
            if layout.needs_pinhole:
                pinhole_dir = layout.prepare_pinhole_dir()
                self._erp_propagate_pinhole(
                    cfg,
                    native_dir / "images",
                    sparse_dir,
                    pinhole_dir,
                    view_config,
                    str(masks_dir) if masks_dir.is_dir() else None,
                )
                self._update("complete", 100.0, "Native + propagated Pinhole export complete")
                sig = "EQUIRECTANGULAR native + propagated pinhole"
            else:
                self._update("complete", 100.0, "Native ERP export complete")
                sig = "native EQUIRECTANGULAR"
            return self._make_result(
                cfg,
                dataset_path=transforms_path,
                num_source_frames=num_source_frames,
                num_output_images=num_output_images,
                colmap_result=colmap_result,
                preset_signature=sig,
                t0=t0,
                mask_result=mask_result,
                gpu_extraction=gpu_accel,
            )

        # training_output == "pinhole": propagate from _native_tmp -> colmap/
        pinhole_dir = layout.prepare_pinhole_dir()
        num_crops = self._erp_propagate_pinhole(
            cfg, frames_dir, sparse_dir, pinhole_dir, view_config, equirect_mask_dir
        )
        if self._check_cancel():
            raise RuntimeError("Cancelled")
        layout.cleanup_native_tmp()
        if not is_image_folder:
            if cfg.keep_extracted_data:
                moved, _ = relocate_erp_frames_to_colmap(frames_dir, out)
                _finalize_video_extracted(out)
                logger.info("Kept %d extracted ERP frames at %s", moved, layout.images_deliverable_dir)
            else:
                layout.cleanup_work_dir(extracted_dir)
                if masks_dir.is_dir():
                    shutil.rmtree(masks_dir, ignore_errors=True)

        self._update("complete", 100.0, "Propagated Pinhole export complete")
        return self._make_result(
            cfg,
            dataset_path=pinhole_dir / "transforms.json",
            num_source_frames=num_source_frames,
            num_output_images=num_crops,
            colmap_result=colmap_result,
            preset_signature="propagated pinhole (EQUIRECTANGULAR native)",
            t0=t0,
            mask_result=mask_result,
            gpu_extraction=gpu_accel,
        )

    def _erp_native_solve(
        self,
        cfg: PipelineConfig,
        source: Path,
        dataset_dir: Path,
        equirect_mask_dir: Optional[str],
        *,
        move_frames: bool,
        is_image_folder: bool,
    ) -> tuple[Any, int]:
        dataset_dir.mkdir(parents=True, exist_ok=True)
        self._update("colmap", 55.0, "Running COLMAP (EQUIRECTANGULAR)...")
        gps_priors = None
        if getattr(cfg, "use_gps", False):
            gps_priors = self._collect_folder_gps(cfg, source)
            if not gps_priors and cfg.video_path:
                names = sorted(p.name for p in source.iterdir() if p.is_file())
                gps_priors = self._collect_video_gps_for_frames(cfg, cfg.video_path, names)

        colmap_config = build_colmap_config(
            cfg,
            camera_model="EQUIRECTANGULAR",
            camera_mode="SINGLE",
            refine_focal_length=False,
            refine_principal_point=False,
            refine_extra_params=False,
            mapper="incremental",
            gps_priors=gps_priors,
        )
        colmap_result = self._adapters.get_run_colmap()(
            source,
            dataset_dir,
            None,
            equirect_mask_dir,
            colmap_config,
            lambda stage, pct, msg: self._update("colmap", _colmap_band(stage, pct, 55.0, 85.0), msg),
            self._check_cancel,
        )
        if not colmap_result.success:
            return colmap_result, 0

        num_output_images = 0
        if move_frames:
            if self._check_cancel():
                raise RuntimeError("Cancelled")
            keep_source = is_image_folder and cfg.keep_source_images
            self._update(
                "output",
                88.0,
                "Copying frames into images..." if keep_source else "Moving frames into images...",
            )
            num_output_images, source_removed = relocate_erp_frames_to_colmap(
                source, dataset_dir, keep_source=keep_source
            )
            if keep_source:
                logger.info(
                    "Copied %d frames into %s; source %s kept (keep_source_images)",
                    num_output_images,
                    dataset_dir,
                    source,
                )
            elif not source_removed:
                logger.warning("Source folder %s not empty after moving frames; left in place.", source)
        return colmap_result, num_output_images

    def _erp_propagate_pinhole(
        self,
        cfg: PipelineConfig,
        reframe_input_dir: Path,
        native_sparse_dir: Path,
        pinhole_out_dir: Path,
        view_config: ViewConfig,
        equirect_mask_dir: Optional[str],
    ) -> int:
        images_dir = pinhole_out_dir / "images"
        self._update("reframe", 90.0, "Reframing to pinhole crops...")
        reframe_result = self._adapters.get_reframe_batch()(
            view_config,
            reframe_input_dir,
            images_dir,
            equirect_mask_dir,
            lambda cur, tot, fn: self._update(
                "reframe", 90.0 + (cur / max(tot, 1)) * 4.0, f"Reframing {cur}/{tot}: {fn}"
            ),
        )
        n_views = len(view_config.get_all_views())
        expected = n_views * reframe_result.input_count
        if reframe_result.output_count != expected:
            raise RuntimeError(
                f"Pinhole reframe incomplete: wrote {reframe_result.output_count} "
                f"crops, expected {expected} ({n_views} views x "
                f"{reframe_result.input_count} frames). Refusing to continue "
                "(no cleanup runs, no data deleted)."
            )

        pinhole_masks = pinhole_out_dir / "masks"
        _flatten_view_folders(images_dir)
        if pinhole_masks.is_dir():
            _flatten_view_folders(pinhole_masks)

        self._update("output", 95.0, "Writing propagated pinhole transforms.json...")
        self._adapters.get_write_erp_propagated_transforms()(
            colmap_sparse_dir=native_sparse_dir,
            output_dir=pinhole_out_dir,
            view_config=view_config,
            output_size=cfg.output_size,
            masks_dir=pinhole_masks if pinhole_masks.is_dir() else None,
            propagated_sparse_output_dir=pinhole_out_dir / "sparse" / "0",
            log_fn=logger.info,
        )
        return reframe_result.output_count

    # ------------------------------------------------------------------
    # Flow C: Unified Fisheye (dual & single, video & image folder)
    # ------------------------------------------------------------------

    def _run_fisheye(self, cfg: PipelineConfig, t0: float) -> PipelineResult:
        is_single = cfg.input_type == "single_fisheye"
        lenses: tuple[str, ...] = ("front",) if is_single else ("front", "back")
        is_folder = bool(cfg.image_source_dir or cfg.image_front_dir)
        two_folder = (not is_single) and bool(cfg.image_front_dir)
        rig_layout = getattr(cfg, "rig_layout", "back_to_back") or "back_to_back"

        layout = OutputLayout.for_run(cfg.output_dir, cfg.training_output)
        out = layout.output_root

        # Validate folder sources BEFORE creating any output directories
        pairs: list[tuple[Path, Path]] = []
        sbs_mode = False
        front_src = ""
        back_src = ""
        if is_folder:
            mask_source = resolve_image_folder_masking(cfg)
            if mask_source == "preexisting":
                assert_source_reads_safe(cfg.preexisting_mask_dir, cfg.output_dir)
            if is_single:
                assert_source_reads_safe(cfg.image_source_dir, cfg.output_dir)
            elif two_folder:
                if not cfg.image_back_dir:
                    raise ValueError("Two-folder fisheye input requires both image_front_dir and image_back_dir.")
                assert_source_reads_safe(cfg.image_front_dir, cfg.output_dir)
                assert_source_reads_safe(cfg.image_back_dir, cfg.output_dir)
                pairs = pair_fisheye_two_folders(cfg.image_front_dir, cfg.image_back_dir)
                front_src, back_src = cfg.image_front_dir, cfg.image_back_dir
            else:
                assert_source_reads_safe(cfg.image_source_dir, cfg.output_dir)
                files, _ = list_images_natural(cfg.image_source_dir)
                if rig_layout == "side_by_side":
                    try:
                        pairs = pair_fisheye_one_folder(files)
                    except ValueError:
                        sbs_mode = True
                else:
                    pairs = pair_fisheye_one_folder(files)
                front_src = back_src = cfg.image_source_dir
        else:
            mask_source = "generate" if cfg.enable_masking else "none"

        native_dir = layout.prepare_native_dir()
        images_root = native_dir / "images"
        masks_root = native_dir / "masks"
        extracted_dir = out / "extracted"

        # Stage 1: Acquire fisheye frames into native_dir/images/{lens}/
        gpu_accel = False
        gps_priors: Optional[dict] = None
        if is_folder:
            if is_single:
                self._update("staging", 0.0, "Reading fisheye image folder...")
                num_source_frames = stage_single_lens_frames(
                    cfg.image_source_dir,
                    images_root / "front",
                    cancel_check=self._check_cancel,
                    on_progress=lambda cur, tot, msg: self._update("staging", (cur / max(tot, 1)) * 20.0, msg),
                )
            elif sbs_mode:
                from .sbs_fisheye import stage_sbs_fisheye_frames

                self._update("staging", 0.0, "Splitting 3D180 side-by-side fisheye stills...")
                num_source_frames, sbs_gps = stage_sbs_fisheye_frames(
                    cfg.image_source_dir,
                    images_root,
                    quality=cfg.jpeg_quality,
                    cancel_check=self._check_cancel,
                    on_progress=lambda cur, tot, msg: self._update("staging", (cur / max(tot, 1)) * 20.0, msg),
                )
                if getattr(cfg, "use_gps", False) and sbs_gps:
                    gps_priors = sbs_gps
            else:
                self._update("staging", 0.0, "Staging paired fisheye images...")
                num_source_frames = stage_fisheye_frames(
                    pairs,
                    images_root,
                    front_source=front_src,
                    back_source=back_src,
                    cancel_check=self._check_cancel,
                    on_progress=lambda cur, tot, msg: self._update("staging", (cur / max(tot, 1)) * 20.0, msg),
                )
        elif is_single:
            self._update("extraction", 0.0, "Extracting fisheye frames...")
            extract_result = self._adapters.get_extract_sharpest()(
                cfg.video_path,
                extracted_dir / "front",
                cfg,
                lambda cur, tot, msg: self._update("extraction", (cur / max(tot, 1)) * 50.0, msg),
                self._check_cancel,
            )
            if not extract_result.success:
                raise RuntimeError(f"Single fisheye extraction failed: {extract_result.error}")
            num_source_frames = extract_result.frames_extracted
            _assert_all_frames_complete(cfg.all_frames, cfg.expected_frame_count, num_source_frames)
            gpu_accel = bool(getattr(extract_result, "gpu_accelerated", False))
            self._move_lens_dirs(extracted_dir, images_root, lenses)
        else:
            self._update("extraction", 0.0, "Extracting paired fisheye frames...")
            num_source_frames, gpu_accel = self._adapters.get_extract_paired()(
                cfg,
                extracted_dir,
                lambda cur, tot, msg: self._update("extraction", (cur / max(tot, 1)) * 50.0, msg),
                self._update,
                self._check_cancel,
            )
            self._move_lens_dirs(extracted_dir, images_root, lenses)
            layout.relocate_manifest(extracted_dir / "paired_extraction_manifest.json", native_dir)

        if self._check_cancel():
            raise RuntimeError("Cancelled")

        # Stage 2: Fisheye masks (pre-existing OR SAM 3 + circle)
        colmap_mask_path: Optional[str] = None
        if is_folder and mask_source == "preexisting":
            self._update("masking", 20.0, "Staging pre-existing fisheye masks...")
            if is_single:
                staged_frames, _ = list_images_natural(images_root / "front")
                user_masks, _ = list_images_natural(cfg.preexisting_mask_dir)
                validate_mask_pairing(staged_frames, user_masks)
                non_png = [m.name for m in user_masks if m.suffix.lower() != ".png"]
                if non_png:
                    raise ValueError(
                        f"Fisheye masks must be PNG: found {non_png[0]} in "
                        f"{cfg.preexisting_mask_dir}. COLMAP reads no other format."
                    )
                dest_front = masks_root / "front"
                dest_front.mkdir(parents=True, exist_ok=True)
                for m in user_masks:
                    shutil.copy2(m, dest_front / m.name)
            else:
                stage_preexisting_lens_masks(
                    pairs, cfg.preexisting_mask_dir, masks_root, two_folder=two_folder
                )
            colmap_mask_path = str(masks_root)
            if self._check_cancel():
                raise RuntimeError("Cancelled")
        elif mask_source == "generate" and cfg.enable_masking:
            self._adapters.get_run_fisheye_masking()(
                cfg, images_root, masks_root, lenses, self._update, self._check_cancel
            )
            colmap_mask_path = str(masks_root)
            if self._check_cancel():
                raise RuntimeError("Cancelled")

        # Stage 3: Rig config & GPS priors
        rig_config_path_str: Optional[str] = None
        if (not is_single) and cfg.use_rig:
            self._update("rig_config", 52.0, "Writing dual fisheye rig config...")
            rig_config_path_str = str(native_dir / "rig_config.json")
            baseline_m = max(0.001, float(getattr(cfg, "rig_baseline_mm", 25.0)) / 1000.0)
            self._adapters.get_write_dual_fisheye_rig_config()(
                rig_config_path_str, baseline_m=baseline_m, rig_layout=rig_layout
            )

        if getattr(cfg, "use_gps", False) and gps_priors is None:
            if is_folder and (not is_single) and pairs:
                gps_priors = self._collect_paired_folder_gps(cfg, pairs, front_src)
            elif is_single:
                gps_priors = self._collect_folder_gps(cfg, cfg.image_source_dir or (images_root / "front"))
                if not gps_priors and cfg.video_path:
                    names = sorted(p.name for p in (images_root / "front").iterdir() if p.is_file())
                    gps_priors = self._collect_video_gps_for_frames(cfg, cfg.video_path, names)
            else:
                gps_priors = self._collect_paired_fisheye_gps(
                    cfg, native_dir / "paired_extraction_manifest.json", images_root / "front"
                )

        # Stage 4: COLMAP OPENCV_FISHEYE alignment
        self._update("colmap", 55.0, "Running COLMAP (OPENCV_FISHEYE, PER_FOLDER)...")
        camera_params = self._adapters.get_infer_fisheye_camera_params()(cfg.camera_family)
        has_prior = camera_params is not None
        colmap_config = build_colmap_config(
            cfg,
            camera_model="OPENCV_FISHEYE",
            camera_mode="PER_FOLDER",
            camera_params=camera_params,
            default_focal_length_factor=None if has_prior else _FISHEYE_DEFAULT_FOCAL_FACTOR,
            refine_focal_length=True,
            refine_principal_point=has_prior,
            refine_extra_params=has_prior,
            refine_sensor_from_rig=True,
            skip_image_pairs_in_same_frame=(not is_single) and (rig_layout != "side_by_side"),
            gps_priors=gps_priors,
        )
        colmap_result = self._adapters.get_run_colmap()(
            images_root,
            native_dir,
            rig_config_path_str,
            colmap_mask_path,
            colmap_config,
            lambda stage, pct, msg: self._update("colmap", _colmap_band(stage, pct, 55.0, 90.0), msg),
            self._check_cancel,
        )
        if not colmap_result.success:
            raise RuntimeError(f"COLMAP failed: {colmap_result.error}")

        # Clean temporary video extraction work dir now that frames live in native_dir/images
        if not is_folder:
            layout.cleanup_work_dir(
                extracted_dir,
                keep_streams=cfg.keep_streams,
                streams_root=extracted_dir,
            )

        sparse_dir = _resolve_sparse_dir(native_dir)
        base_sig = (
            f"{'single_fisheye' if is_single else 'dual_fisheye'} | "
            f"family={cfg.camera_family or 'unknown'}"
        )

        # Stage 5: Native transforms & optional pinhole propagation
        native_transforms: Optional[Path] = None
        if layout.keep_native:
            self._update("output", 92.0, "Writing fisheye transforms.json...")
            try:
                native_transforms = self._adapters.get_write_fisheye_transforms()(
                    colmap_sparse_dir=sparse_dir,
                    images_root=images_root,
                    output_dir=native_dir,
                    masks_dir=masks_root if masks_root.is_dir() else None,
                    log_fn=logger.info,
                )
            except Exception as exc:
                logger.exception("Fisheye transforms output failed")
                raise RuntimeError(
                    f"COLMAP succeeded but transforms.json export failed: {exc}"
                ) from exc

        pinhole_transforms: Optional[Path] = None
        pinhole_frame_count = 0
        view_counts: dict[str, int] = {}
        active_views = None
        if layout.needs_pinhole:
            pinhole_dir = layout.prepare_pinhole_dir()
            preset = self._adapters.get_fisheye_pinhole_preset()
            active_views = [v for v in preset.views if v.lens in lenses]
            self._update("output", 95.0, "Exporting native-derived pinhole crops...")
            try:
                pinhole_transforms = self._adapters.get_write_native_propagated_transforms()(
                    colmap_sparse_dir=sparse_dir,
                    images_root=images_root,
                    output_dir=pinhole_dir,
                    view_config=preset,
                    masks_root=masks_root if masks_root.is_dir() else None,
                    propagated_sparse_output_dir=pinhole_dir / "sparse" / "0",
                    lenses=lenses,
                    log_fn=logger.info,
                )
            except Exception as exc:
                logger.exception("Native-derived pinhole export failed")
                raise RuntimeError(
                    f"Native reconstruction succeeded but pinhole export failed: {exc}"
                ) from exc

            try:
                pinhole_data = json.loads(Path(pinhole_transforms).read_text(encoding="utf-8"))
                pinhole_frames = pinhole_data.get("frames", [])
                pinhole_frame_count = len(pinhole_frames)
                for frame in pinhole_frames:
                    basename = Path(frame.get("file_path", "")).name
                    for view in active_views:
                        if basename.startswith(f"{view.name}_"):
                            view_counts[view.name] = view_counts.get(view.name, 0) + 1
                            break
            except Exception:
                pinhole_frame_count = _count_images_recursive(pinhole_dir / "images")

        # SM4: Cancel gate immediately before any destructive cleanup or source absorption
        if self._check_cancel():
            raise RuntimeError("Cancelled")

        # Stage 6: Post-solve cleanup, deliverable promotion & source absorption
        if layout.uses_native_tmp:
            assert layout.pinhole_dataset_dir is not None
            debug_log = native_dir / "colmap_debug.log"
            if debug_log.is_file():
                shutil.move(str(debug_log), str(layout.pinhole_dataset_dir / "colmap_debug.log"))

            if is_folder:
                if (not is_single) and pairs and mask_source == "generate" and masks_root.is_dir():
                    export_lens_mask_deliverable(
                        pairs, masks_root, layout.masks_deliverable_dir, two_folder=two_folder
                    )
            else:
                layout.promote_deliverables(
                    images_src=images_root,
                    masks_src=masks_root,
                    keep=cfg.keep_extracted_data,
                )

            layout.cleanup_native_tmp()
            self._update("complete", 100.0, "Fisheye output ready")
            result = self._make_result(
                cfg,
                dataset_path=pinhole_transforms or (layout.pinhole_dataset_dir / "transforms.json"),
                num_source_frames=num_source_frames,
                num_output_images=pinhole_frame_count,
                colmap_result=colmap_result,
                preset_signature=f"{base_sig} | training_output={layout.training_output}",
                t0=t0,
                gpu_extraction=gpu_accel,
            )
            if active_views:
                result.views_per_frame = len(active_views)
                result.expected_images_by_view = {v.name: num_source_frames for v in active_views}
                result.registered_images_by_view = {
                    v.name: view_counts.get(v.name, 0) for v in active_views
                }
            return result

        # Kept native dataset (training_output in {"native", "both"})
        if is_folder and (not is_single):
            if two_folder:
                layout.absorb_source(cfg.image_front_dir, keep=cfg.keep_source_images)
                layout.absorb_source(cfg.image_back_dir, keep=cfg.keep_source_images)
                if not cfg.keep_source_images:
                    layout.remove_emptied_parent(cfg.image_front_dir, cfg.image_back_dir)
            else:
                layout.absorb_source(cfg.image_source_dir, keep=cfg.keep_source_images)

        num_native_images = _count_images_recursive(images_root) or (len(lenses) * num_source_frames)
        total_out = num_native_images + (pinhole_frame_count if layout.needs_pinhole else 0)
        sig = (
            base_sig
            if layout.training_output == "native"
            else f"{base_sig} | training_output={layout.training_output}"
        )
        self._update("complete", 100.0, "Fisheye output ready")
        return self._make_result(
            cfg,
            dataset_path=native_transforms or (native_dir / "transforms.json"),
            num_source_frames=num_source_frames,
            num_output_images=total_out,
            colmap_result=colmap_result,
            preset_signature=sig,
            t0=t0,
            gpu_extraction=gpu_accel,
        )

    @staticmethod
    def _move_lens_dirs(src_root: Path, dst_root: Path, lenses: tuple[str, ...]) -> None:
        dst_root.mkdir(parents=True, exist_ok=True)
        for lens in lenses:
            src = src_root / lens
            dst = dst_root / lens
            if not src.is_dir():
                raise RuntimeError(f"Extraction did not produce {lens}/ subdirectory at {src}")
            if dst.exists():
                shutil.rmtree(dst, ignore_errors=True)
            src.rename(dst)
