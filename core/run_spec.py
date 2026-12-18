# SPDX-FileCopyrightText: 2026 Alex Gee
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run Specification & Mode Policy — single stdlib-only source of truth.

Owns the complete run-configuration domain model:
  - Projection ("erp" | "fisheye") and Source ("container" | "split" | "image_folder")
  - Alignment Mode ("erp_native" | "pinhole" | "fisheye") derivation
  - Unified Training Output ("native" | "pinhole" | "both")
  - Input-type detection and projection/aspect-ratio mismatch gates
  - SIFT/COLMAP preset snapping, mapper/BA/loop-closure capability rules, and notes
  - Pre-run validation and PipelineConfig construction

Deliberately stdlib-only (no cv2, torch, pycolmap, numpy, or lichtfeld) so
the UI panel can select inputs and validate runs even if a heavy runtime
dependency is broken (issues #6/#8), and tests can exercise the full mode
matrix in-process.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .frame_source import assert_source_reads_safe
from .presets import DEFAULT_PRESET, VIEW_PRESETS, resolve_view_preset_name

# ---------------------------------------------------------------------------
# Canonical domain tables & UI ordering
# ---------------------------------------------------------------------------

# Internal Alignment Mode strings, in a stable order. The retired
# "erp_scaffold" and "fisheye_pinhole" modes are intentionally absent.
OUTPUT_MODES: tuple[str, ...] = ("erp_native", "pinhole", "fisheye")
OUTPUT_MODE_LABELS: tuple[str, ...] = ("ERP", "ERP (Pinhole)", "Fisheye")

ERP_NATIVE_OUTPUT_MODE_IDX = OUTPUT_MODES.index("erp_native")
PINHOLE_OUTPUT_MODE_IDX = OUTPUT_MODES.index("pinhole")
FISHEYE_OUTPUT_MODE_IDX = OUTPUT_MODES.index("fisheye")

_MODE_BY_AXES: dict[tuple[str, str], str] = {
    ("erp", "native"): "erp_native",
    ("erp", "pinhole"): "pinhole",
    ("fisheye", "native"): "fisheye",
    # No ("fisheye", "pinhole") entry: fisheye's pinhole output is chosen by
    # Training Output (Native/Pinhole/Both), not the processing axis.
}

# Processing axis for ERP (the UI "Output Mode" dropdown: Native / Pinhole).
NATIVE_PROCESSING_IDX = 0
PINHOLE_PROCESSING_IDX = 1

# Unified Training Output (Native / Pinhole / Both) for all native solves.
TRAINING_OUTPUTS: tuple[str, ...] = ("native", "pinhole", "both")
TRAINING_OUTPUT_LABELS: tuple[str, ...] = ("Native", "Pinhole", "Both")

# Source modes (indices match panel flow)
SOURCE_MODES: tuple[str, ...] = ("container", "split", "image_folder")
SOURCE_MODE_LABELS: tuple[str, ...] = ("Single file", "Two files (split)")

# Camera families for dual-fisheye captures
CAMERA_FAMILIES: tuple[str, ...] = ("dji_osmo360", "insta360")
CAMERA_FAMILY_LABELS: tuple[str, ...] = ("DJI Osmo 360", "Insta360")

# Image-folder mask sources
MASK_SOURCES: tuple[str, ...] = ("generate", "preexisting", "none")

# View preset ordering — indices match <select> in RML
PRESET_NAMES: tuple[str, ...] = ("cubemap", "low", "medium", "high", "ultra")
PRESET_LABELS: tuple[str, ...] = (
    "Cubemap (6 views)",
    "Low (12 views)",
    "Medium (16 views)",
    "High (20 views)",
    "Ultra (24 views)",
)
COVERAGE_DESCRIPTIONS: dict[str, str] = {
    "cubemap": "4 horizon, 1 top, 1 bottom",
    "low": "12 Fibonacci-spiral views, poles to poles",
    "medium": "8+8 two-ring layout at ±35°, no poles",
    "high": "20 Fibonacci-spiral views, poles to poles",
    "ultra": "24 Fibonacci-spiral views, poles to poles",
}

OUTPUT_SIZES: tuple[int, ...] = (960, 1280, 1536, 1920, 2400, 3072, 3840)
COLMAP_MATCHERS: tuple[str, ...] = ("sequential", "exhaustive")

# COLMAP 4.1 feature controls
FEATURE_TYPES: tuple[str, ...] = ("sift", "aliked_n16rot", "aliked_n32")
MATCHER_TYPES: tuple[str, ...] = ("bruteforce", "lightglue")
MAPPERS: tuple[str, ...] = ("incremental", "global")
BA_SOLVERS: tuple[str, ...] = ("auto", "caspar", "ceres_gpu", "ceres")
MATCH_BUDGET_TIERS: tuple[str, ...] = ("fast", "balanced", "default", "high", "custom")
MATCH_BUDGETS: dict[str, int] = {
    "fast": 8192,
    "balanced": 16384,
    "default": 32768,
    "high": 65536,
}

# COLMAP / SIFT preset matrix: (alignment_mode, preset_name) ->
# (max_features, max_image_size, max_matches).
SIFT_PRESETS: tuple[str, ...] = ("normal", "high", "custom")
SIFT_PRESET_LABELS: tuple[str, ...] = ("Normal", "High", "Custom")
SIFT_NORMAL_IDX, SIFT_HIGH_IDX, SIFT_CUSTOM_IDX = 0, 1, 2
SIFT_PRESET_MATRIX: dict[tuple[str, str], tuple[int, int, int]] = {
    ("erp_native", "normal"): (8192, 3840, 32768),
    ("erp_native", "high"):   (16384, 5760, 65536),
    ("pinhole", "normal"):    (2048, 1664, 32768),
    ("pinhole", "high"):      (4096, 2432, 65536),
    ("fisheye", "normal"):    (8192, 3840, 32768),
    ("fisheye", "high"):      (16384, 3840, 65536),
}

# Default max_num_features per extractor type (from COLMAP docs).
FEATURE_MAX_DEFAULTS: dict[str, int] = {
    "sift": 8192,
    "aliked_n16rot": 2048,
    "aliked_n32": 2048,
}

# Extraction sharpness tiers
EXTRACT_SHARPNESS_MODES: tuple[str, ...] = ("none", "basic", "better", "best")
EXTRACT_SHARPNESS_PRESETS: tuple[dict[str, Any], ...] = (
    {"label": "None",   "scale_width": 0,   "scene_threshold": 0.0},
    {"label": "Basic",  "scale_width": 640, "scene_threshold": 0.3},
    {"label": "Better", "scale_width": 512, "scene_threshold": 0.3},
    {"label": "Best",   "scale_width": 640, "scene_threshold": 0.3},
)

BLUR_METRICS: tuple[dict[str, str], ...] = (
    {"label": "Tenengrad", "value": "tenengrad"},
    {"label": "Laplacian", "value": "laplacian"},
)

# Value bounds (shared by setters and scrub fields)
EXTRACT_FPS_MIN, EXTRACT_FPS_MAX = 0.1, 5.0
JPEG_QUALITY_MIN, JPEG_QUALITY_MAX = 50, 100
COLMAP_MAX_MATCHES_MIN, COLMAP_MAX_MATCHES_MAX = 1024, 80000
SIFT_MAX_FEATURES_MIN, SIFT_MAX_FEATURES_MAX = 1024, 32768
SIFT_MAX_IMAGE_SIZE_MIN, SIFT_MAX_IMAGE_SIZE_MAX = 1024, 8192
SEQUENTIAL_OVERLAP_MIN, SEQUENTIAL_OVERLAP_MAX = 2, 20
FISHEYE_CIRCLE_MARGIN_MIN, FISHEYE_CIRCLE_MARGIN_MAX = 0.0, 15.0
DUAL_FISHEYE_BASELINE_MM_MIN, DUAL_FISHEYE_BASELINE_MM_MAX = 5.0, 150.0
DUAL_FISHEYE_LAYOUTS: tuple[str, ...] = ("back_to_back", "side_by_side")
GPS_MAX_DISTANCE_MIN, GPS_MAX_DISTANCE_MAX = 5.0, 200.0


# ---------------------------------------------------------------------------
# Pure mapping & detection helpers
# ---------------------------------------------------------------------------


def output_mode_string(projection: str, processing: str) -> str:
    """Return the internal alignment-mode string for (projection, processing).

    Raises ValueError for any unknown or retired combination.
    """
    try:
        return _MODE_BY_AXES[(projection, processing)]
    except KeyError:
        raise ValueError(
            f"Invalid (projection, processing): ({projection!r}, {processing!r})"
        ) from None


def output_mode_index(projection: str, processing: str) -> int:
    """Return the index of the derived mode within OUTPUT_MODES."""
    return OUTPUT_MODES.index(output_mode_string(projection, processing))


def detect_input_type(video_path: str) -> tuple[str, Optional[str]]:
    """Auto-detect (input_type, camera_family) from file extension.

    Returns:
        ("dual_fisheye", "dji_osmo360") for .osv (DJI Osmo 360)
        ("dual_fisheye", "insta360") for .insv (file pair OR X4/X5 single-file)
        ("erp", None) for .mp4 / .mov / other single-stream video
    """
    suffix = Path(video_path).suffix.lower()
    if suffix == ".osv":
        return "dual_fisheye", "dji_osmo360"
    if suffix == ".insv":
        return "dual_fisheye", "insta360"
    return "erp", None


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).lower() in ("true", "1", "yes", "on")


def _format_duration(seconds: float) -> str:
    total = int(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _estimate_frame_count(duration_seconds: float, interval: float) -> int:
    if interval <= 0 or duration_seconds <= 0:
        return 0
    return max(1, int(duration_seconds / interval))


# ---------------------------------------------------------------------------
# Value types (stdlib-only PipelineConfig + VideoMetadata)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VideoMetadata:
    """Lightweight stdlib stand-in for core.analyzer.VideoInfo (duck-typed)."""

    width: int
    height: int
    fps: float
    duration_seconds: float
    frame_count: int = 0
    is_erp: bool = False
    recommended_interval: float = 1.0


@dataclass
class PipelineConfig:
    """Full configuration for the 360-camera pipeline."""

    video_path: str = ""
    output_dir: str = ""

    # Extraction
    interval: float = 2.0
    extraction_sharpness: str = "best"     # none, basic, better, best
    blur_metric: str = "tenengrad"         # tenengrad, laplacian
    scene_threshold: float = 0.3
    blur_scale_width: int = 640
    quality: int = 95
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    all_frames: bool = False               # extract every frame (no scoring/GPU)
    expected_frame_count: int = 0          # video metadata frame count; 0 = unknown

    # Masking
    enable_masking: bool = False
    masking_method: str = "fullcircle"     # "fullcircle" or "sam3_cubemap"
    mask_prompts: list[str] = field(default_factory=lambda: ["person"])
    mask_backend: Optional[str] = None     # "sam3", "yolo_sam1", or None (auto)
    enable_overlap_masks: bool = True      # Voronoi anti-overlap masks for COLMAP
    enable_diagnostics: bool = False       # Write masking_diagnostics.json alongside masks

    # Reframe
    preset_name: str = "default"
    output_size: int = 1920
    jpeg_quality: int = 95

    # COLMAP
    colmap_matcher: str = "sequential"     # "sequential", "exhaustive", "vocab_tree"
    colmap_match_budget_tier: str = "default"
    colmap_max_num_matches: Optional[int] = None

    # SIFT controls (UI-exposed via the COLMAP Preset dropdown + Advanced disclosure).
    sift_preset: str = "normal"
    sift_max_features: Optional[int] = None
    sift_max_image_size: Optional[int] = None

    # Alignment mode: "pinhole", "erp_native", or "fisheye".
    output_mode: str = "pinhole"
    # Training output for native solves ("erp_native" and "fisheye"):
    # "native" | "pinhole" | "both". Direct pinhole mode ignores it.
    training_output: str = "native"

    # Source topology
    # input_type: "erp" (default), "dual_fisheye", or "single_fisheye"
    # camera_family: "dji_osmo360" | "insta360" | None
    # source_mode: "container", "split", or "image_folder"
    input_type: str = "erp"
    camera_family: Optional[str] = None
    source_mode: str = "container"
    front_video_path: str = ""
    back_video_path: str = ""

    # Image folder source
    image_source_dir: str = ""   # ERP frames, single-lens fisheye, or one-folder dual fisheye
    image_front_dir: str = ""    # two-folder dual fisheye: front lens frames
    image_back_dir: str = ""     # two-folder dual fisheye: back lens frames
    mask_source: str = "generate"      # "generate" | "preexisting" | "none"
    preexisting_mask_dir: str = ""     # masks for mask_source == "preexisting"
    keep_streams: bool = False         # retain demuxed front.mp4/back.mp4 alongside output
    keep_extracted_data: bool = True   # retain extracted frames + masks beside pinhole dataset
    keep_source_images: bool = True    # image-folder: keep source folder intact instead of absorbing

    # Fisheye masking
    fisheye_circle_margin: float = 6.0  # Circle mask margin in percent

    # Dual-fisheye rig constraint
    use_rig: bool = False
    rig_baseline_mm: float = 25.0
    rig_layout: str = "back_to_back"         # "back_to_back" (360°) or "side_by_side" (3D180)

    # Embedded GPS priors (issue #7): spatial matching + real-world metric scaling
    use_gps: bool = False
    gps_file_path: str = ""                  # Optional .gpx / .srt / .csv sidecar
    gps_max_distance_m: float = 50.0         # Spatial matching radius (meters)

    # COLMAP 4.1 features (forwarded to ColmapConfig)
    colmap_feature_type: str = "sift"        # "sift", "aliked_n16rot", "aliked_n32"
    colmap_matcher_type: str = "bruteforce"  # "bruteforce", "lightglue"
    colmap_mapper: str = "incremental"       # "incremental", "global"
    colmap_ba_solver: str = "auto"           # "auto", "ceres", "ceres_gpu", "caspar"
    vocab_tree_path: str = ""                # path to vocab tree file (auto-resolved if empty)
    loop_detection: bool = False             # sequential matcher loop closure via vocab tree
    colmap_sequential_overlap: int = 10      # sequential matching overlap (2-20)
    colmap_guided_matching: bool = False     # epipolar-guided re-matching
    colmap_sift_affine_dsp: bool = False     # SIFT affine shape + DSP (CPU-heavy)


# ---------------------------------------------------------------------------
# Stateful Run Specification & Mode Policy
# ---------------------------------------------------------------------------


class RunSpec:
    """Stateful run specification owning transitions, policy rules, and config build."""

    def __init__(self) -> None:
        # Video state
        self.video_loaded: bool = False
        self.video_path: str = ""
        self.video_info: Any = None
        self.video_info_text: str = ""

        # Extraction
        self.extract_fps: float = 1.0
        self.extract_sharpness_idx: int = 1  # Basic
        self.blur_metric_idx: int = 0        # Tenengrad
        self.extract_all_frames: bool = False

        # Masking (run-scoped controls; setup/installer state lives in panel)
        self.masking_available: bool = False
        self.enable_masking: bool = False
        self.enable_diagnostics: bool = False
        self.mask_prompts_str: str = "person"
        self.mask_source: str = "generate"
        self.preexisting_mask_dir: str = ""
        self.fisheye_circle_margin: float = 6.0

        # Reframe
        self.preset_idx: int = PRESET_NAMES.index(DEFAULT_PRESET)
        self.output_size_idx: int = 3  # 1920
        self.jpeg_quality: int = 97
        self.colmap_matcher_idx: int = 1  # exhaustive
        self.match_budget_idx: int = 2    # default
        self.colmap_max_num_matches: int = MATCH_BUDGETS["default"]

        # SIFT / COLMAP preset controls
        self.sift_preset_idx: int = SIFT_NORMAL_IDX
        self.sift_last_non_custom_preset_idx: int = SIFT_NORMAL_IDX
        self.sift_advanced_expanded: bool = False
        self.sift_max_features: int = SIFT_PRESET_MATRIX[("pinhole", "normal")][0]
        self.sift_max_image_size: int = SIFT_PRESET_MATRIX[("pinhole", "normal")][1]

        # Projection, Alignment Mode & Source topology
        self.projection: str = "erp"
        self.projection_chosen: bool = False
        self.fisheye_single_lens: bool = False
        self.processing_idx: int = PINHOLE_PROCESSING_IDX
        self.training_output_idx: int = 0  # native
        self.output_path: str = ""

        self.source_mode_idx: int = 0  # 0=container, 1=split, 2=image_folder
        self.camera_family_idx: int = 0  # dji_osmo360
        self.camera_family_detected: Optional[str] = None
        self.front_video_path: str = ""
        self.back_video_path: str = ""
        self.keep_streams: bool = False
        self.keep_extracted_data: bool = True
        self.keep_source_images: bool = True

        # Image-folder state
        self.image_dir: str = ""
        self.fisheye_dir: str = ""
        self.front_dir: str = ""
        self.back_dir: str = ""
        self.fisheye_lenses: str = "single"       # "single" | "dual"
        self.fisheye_folder_mode: str = "one"     # "one" | "two" (dual only)

        # COLMAP 4.1 controls
        self.feature_type_idx: int = 0   # sift
        self.matcher_type_idx: int = 0   # bruteforce
        self.mapper_idx: int = 0         # incremental
        self.ba_solver_idx: int = 0      # auto
        self.loop_closure_enabled: bool = False
        self.sequential_overlap: int = 10
        self.guided_matching_enabled: bool = False
        self.sift_affine_dsp_enabled: bool = False
        self.dual_fisheye_rig_enabled: bool = False
        self.dual_fisheye_baseline_mm: float = 25.0
        self.dual_fisheye_layout_idx: int = 0   # 0 = 360° back-to-back, 1 = 3D180 stereo
        self.use_gps_enabled: bool = False
        self.gps_file_path: str = ""
        self.gps_max_distance_m: float = 50.0

    # ── Change-detection signature ────────────────────────────

    def signature(self) -> tuple[Any, ...]:
        """Complete tuple of every run-specification field for UI diffing."""
        return (
            self.projection,
            self.projection_chosen,
            self.processing_idx,
            self.training_output_idx,
            self.source_mode_idx,
            self.fisheye_single_lens,
            self.fisheye_lenses,
            self.fisheye_folder_mode,
            self.camera_family_idx,
            self.camera_family_detected,
            self.video_loaded,
            self.video_path,
            self.video_info_text,
            self.front_video_path,
            self.back_video_path,
            self.image_dir,
            self.fisheye_dir,
            self.front_dir,
            self.back_dir,
            self.output_path,
            self.keep_streams,
            self.keep_extracted_data,
            self.keep_source_images,
            self.extract_fps,
            self.extract_sharpness_idx,
            self.blur_metric_idx,
            self.extract_all_frames,
            self.masking_available,
            self.enable_masking,
            self.enable_diagnostics,
            self.mask_prompts_str,
            self.mask_source,
            self.preexisting_mask_dir,
            self.fisheye_circle_margin,
            self.preset_idx,
            self.output_size_idx,
            self.jpeg_quality,
            self.colmap_matcher_idx,
            self.match_budget_idx,
            self.colmap_max_num_matches,
            self.sift_preset_idx,
            self.sift_last_non_custom_preset_idx,
            self.sift_advanced_expanded,
            self.sift_max_features,
            self.sift_max_image_size,
            self.feature_type_idx,
            self.matcher_type_idx,
            self.mapper_idx,
            self.ba_solver_idx,
            self.loop_closure_enabled,
            self.sequential_overlap,
            self.guided_matching_enabled,
            self.sift_affine_dsp_enabled,
            self.dual_fisheye_rig_enabled,
            self.dual_fisheye_baseline_mm,
            self.dual_fisheye_layout_idx,
            self.use_gps_enabled,
            self.gps_file_path,
            self.gps_max_distance_m,
        )

    # ── Derived domain properties ─────────────────────────────

    @property
    def processing(self) -> str:
        return "native" if self.processing_idx == NATIVE_PROCESSING_IDX else "pinhole"

    @property
    def output_mode(self) -> str:
        """Derived Alignment Mode: 'erp_native' | 'pinhole' | 'fisheye'."""
        proc = "native" if self.projection == "fisheye" else self.processing
        return output_mode_string(self.projection, proc)

    @property
    def output_mode_idx(self) -> int:
        return OUTPUT_MODES.index(self.output_mode)

    @property
    def output_mode_label(self) -> str:
        return OUTPUT_MODE_LABELS[self.output_mode_idx]

    @property
    def source_mode(self) -> str:
        if 0 <= self.source_mode_idx < len(SOURCE_MODES):
            return SOURCE_MODES[self.source_mode_idx]
        return "container"

    @property
    def is_fisheye(self) -> bool:
        return self.output_mode == "fisheye"

    @property
    def is_split(self) -> bool:
        return self.source_mode_idx == 1

    @property
    def is_image_folder(self) -> bool:
        return self.source_mode_idx == 2

    @property
    def is_fisheye_container(self) -> bool:
        return self.is_fisheye and not self.is_split and not self.is_image_folder

    @property
    def is_dual_fisheye_workflow(self) -> bool:
        """True when the active run processes paired front+back fisheye lenses."""
        if not self.is_fisheye:
            return False
        if self.is_image_folder:
            return self.fisheye_lenses != "single"
        return not self.fisheye_single_lens

    @property
    def training_output(self) -> str:
        if 0 <= self.training_output_idx < len(TRAINING_OUTPUTS):
            return TRAINING_OUTPUTS[self.training_output_idx]
        return "native"

    @property
    def training_output_label(self) -> str:
        if 0 <= self.training_output_idx < len(TRAINING_OUTPUT_LABELS):
            return TRAINING_OUTPUT_LABELS[self.training_output_idx]
        return TRAINING_OUTPUT_LABELS[0]

    @property
    def preset_name(self) -> str:
        if 0 <= self.preset_idx < len(PRESET_NAMES):
            return PRESET_NAMES[self.preset_idx]
        return DEFAULT_PRESET

    @property
    def output_size(self) -> int:
        if 0 <= self.output_size_idx < len(OUTPUT_SIZES):
            return OUTPUT_SIZES[self.output_size_idx]
        return OUTPUT_SIZES[3]

    @property
    def colmap_matcher(self) -> str:
        if 0 <= self.colmap_matcher_idx < len(COLMAP_MATCHERS):
            return COLMAP_MATCHERS[self.colmap_matcher_idx]
        return "sequential"

    @property
    def match_budget_tier(self) -> str:
        if 0 <= self.match_budget_idx < len(MATCH_BUDGET_TIERS):
            return MATCH_BUDGET_TIERS[self.match_budget_idx]
        return "custom"

    @property
    def mask_source_idx(self) -> int:
        return MASK_SOURCES.index(self.mask_source)

    def current_view_config(self):
        resolved = resolve_view_preset_name(self.preset_name, self.output_mode)
        return VIEW_PRESETS.get(resolved, VIEW_PRESETS[DEFAULT_PRESET])

    # ── UI Capability / Visibility Predicates ─────────────────

    @property
    def show_projection_choice(self) -> bool:
        return not self.projection_chosen

    @property
    def show_source_menu(self) -> bool:
        return self.projection_chosen

    @property
    def show_source_buttons(self) -> bool:
        return not self.video_loaded and not self.is_split and not self.is_image_folder

    @property
    def show_erp_sources(self) -> bool:
        return self.projection == "erp"

    @property
    def show_fisheye_sources(self) -> bool:
        return self.projection == "fisheye"

    @property
    def show_split_pickers(self) -> bool:
        return self.is_split

    @property
    def show_single_picker(self) -> bool:
        return not self.is_split and not self.is_image_folder

    @property
    def show_camera_family_select(self) -> bool:
        return self.is_split

    @property
    def show_camera_family_detected(self) -> bool:
        return self.is_fisheye_container and self.camera_family_detected is not None

    @property
    def show_keep_streams(self) -> bool:
        return self.is_fisheye_container

    @property
    def show_processing_dropdown(self) -> bool:
        return self.projection != "fisheye"

    @property
    def show_training_output(self) -> bool:
        """Training Output applies to every native solve (all fisheye + ERP Native)."""
        return self.output_mode in ("erp_native", "fisheye")

    @property
    def show_output_mode_note(self) -> bool:
        return self.output_mode in ("erp_native", "fisheye")

    @property
    def show_crop_size(self) -> bool:
        return self.output_mode == "pinhole"

    @property
    def show_preset_select(self) -> bool:
        return self.output_mode == "pinhole"

    @property
    def show_fisheye_preset(self) -> bool:
        return self.output_mode == "fisheye"

    @property
    def show_mapper_select(self) -> bool:
        return self.output_mode != "erp_native"

    @property
    def loop_closure_disabled(self) -> bool:
        return self.output_mode == "pinhole"

    @property
    def show_sequential_overlap(self) -> bool:
        return self.colmap_matcher_idx == 0

    @property
    def show_fisheye_circle_margin(self) -> bool:
        return self.is_fisheye and self.enable_masking

    @property
    def show_dual_fisheye_rig(self) -> bool:
        return self.is_dual_fisheye_workflow

    @property
    def show_dual_fisheye_rig_baseline(self) -> bool:
        return self.is_dual_fisheye_workflow and self.dual_fisheye_rig_enabled

    @property
    def dual_fisheye_layout(self) -> str:
        if 0 <= self.dual_fisheye_layout_idx < len(DUAL_FISHEYE_LAYOUTS):
            return DUAL_FISHEYE_LAYOUTS[self.dual_fisheye_layout_idx]
        return "back_to_back"

    @property
    def show_gps_options(self) -> bool:
        return self.use_gps_enabled

    @property
    def gps_file_text(self) -> str:
        if self.gps_file_path:
            return Path(self.gps_file_path).name
        return "Auto (embedded EXIF / .insv / sidecar)"

    @property
    def show_sift_reset(self) -> bool:
        return self.sift_advanced_expanded and self.sift_preset_idx == SIFT_CUSTOM_IDX

    @property
    def show_keep_source_images(self) -> bool:
        """Shown only when an image-folder run would otherwise absorb the source folder."""
        if not self.is_image_folder:
            return False
        if self.projection == "fisheye":
            return (
                self.fisheye_lenses == "dual"
                and self.training_output in ("native", "both")
            )
        return (
            self.output_mode == "erp_native"
            and self.training_output in ("native", "both")
        )

    @property
    def show_keep_extracted_data(self) -> bool:
        """Shown for video runs producing a pinhole dataset with otherwise-discarded frames."""
        if self.is_image_folder:
            return False
        if self.output_mode == "pinhole":
            return True
        return self.output_mode in ("fisheye", "erp_native") and self.training_output == "pinhole"

    @property
    def show_fisheye_structure(self) -> bool:
        return (
            self.is_image_folder
            and self.projection == "fisheye"
            and self.fisheye_lenses == "dual"
        )

    @property
    def show_image_erp_picker(self) -> bool:
        return self.is_image_folder and self.projection == "erp"

    @property
    def show_image_fisheye_controls(self) -> bool:
        return self.is_image_folder and self.projection == "fisheye"

    @property
    def show_image_fisheye_one(self) -> bool:
        return (
            self.is_image_folder
            and self.projection == "fisheye"
            and self.fisheye_lenses == "dual"
            and self.fisheye_folder_mode == "one"
        )

    @property
    def show_image_fisheye_two(self) -> bool:
        return (
            self.is_image_folder
            and self.projection == "fisheye"
            and self.fisheye_lenses == "dual"
            and self.fisheye_folder_mode == "two"
        )

    @property
    def show_image_fisheye_single(self) -> bool:
        return (
            self.is_image_folder
            and self.projection == "fisheye"
            and self.fisheye_lenses == "single"
        )

    @property
    def show_preexisting_mask_picker(self) -> bool:
        return self.is_image_folder and self.mask_source == "preexisting"

    # ── State Transitions ─────────────────────────────────────

    def select_projection(self, projection: str) -> None:
        if projection not in ("erp", "fisheye"):
            raise ValueError(f"Unknown projection: {projection!r}")
        self.projection = projection
        self.projection_chosen = True
        if projection == "fisheye":
            self.processing_idx = NATIVE_PROCESSING_IDX
        if self.mask_source == "preexisting":
            self.preexisting_mask_dir = ""
        self._apply_mode_side_effects(force_sift=True)

    def reset_to_projection(self) -> None:
        """Single reset affordance: clear all source state back to Initial step."""
        self.projection_chosen = False
        self.projection = "erp"
        self.processing_idx = PINHOLE_PROCESSING_IDX
        self.source_mode_idx = 0
        # Single-file state
        self.video_loaded = False
        self.video_path = ""
        self.video_info = None
        self.video_info_text = ""
        self.camera_family_detected = None
        self.fisheye_single_lens = False
        # Split state
        self.front_video_path = ""
        self.back_video_path = ""
        # Image-folder state
        self.image_dir = ""
        self.fisheye_dir = ""
        self.front_dir = ""
        self.back_dir = ""
        self.preexisting_mask_dir = ""
        self.fisheye_lenses = "single"
        self.fisheye_folder_mode = "one"
        self._apply_mode_side_effects(force_sift=True)

    def enter_split_mode(self) -> None:
        self.projection = "fisheye"
        self.projection_chosen = True
        self.processing_idx = NATIVE_PROCESSING_IDX
        self.source_mode_idx = 1
        self.video_loaded = False
        self.video_path = ""
        self.video_info = None
        self.video_info_text = ""
        self.camera_family_detected = None
        self.fisheye_single_lens = False
        self._apply_mode_side_effects(force_sift=True)

    def enter_image_folder_mode(self) -> None:
        self.source_mode_idx = 2
        if self.projection == "fisheye":
            self.processing_idx = NATIVE_PROCESSING_IDX
        self.video_loaded = False
        self.video_path = ""
        self.video_info = None
        self.video_info_text = ""
        self.front_video_path = ""
        self.back_video_path = ""
        self.camera_family_detected = None
        self.fisheye_single_lens = False
        self._apply_mode_side_effects(force_sift=True)

    def check_video_path_before_probe(self, path: str) -> Optional[str]:
        """Fast extension-only gate before invoking ffprobe.

        Returns an error string if the file extension contradicts the chosen
        projection (e.g. a dual-fisheye container picked under Equirectangular).
        """
        input_type, _ = detect_input_type(path)
        if self.projection != "fisheye" and input_type == "dual_fisheye":
            return (
                "This is a dual-fisheye container — go ‹ Back and choose "
                "Fisheye → Video."
            )
        return None

    def accept_video(self, path: str, video_info: Any) -> Optional[str]:
        """Validate a probed single video against projection gates and load it.

        Atomic on rejection: returns an error message without mutating loaded
        video state. Returns None on success.
        """
        pre_err = self.check_video_path_before_probe(path)
        if pre_err is not None:
            return pre_err

        input_type, family = detect_input_type(path)
        sbs_3d180_video = False
        if self.projection == "fisheye" and (input_type, family) == ("erp", None):
            if video_info.is_erp:
                if self.dual_fisheye_layout == "side_by_side":
                    sbs_3d180_video = True
                else:
                    return (
                        "This looks like a 2:1 equirectangular video — go ‹ Back "
                        "and choose Equirectangular (or switch Lens Layout to "
                        "3D180 Stereo for side-by-side VR180 footage)."
                    )
            elif abs(video_info.width / max(video_info.height, 1) - 1.0) > 0.02:
                return (
                    "Single-lens fisheye currently requires 1:1 video "
                    "(e.g. 3840×3840) — non-square fisheye is planned."
                )
        elif self.projection == "erp" and not video_info.is_erp:
            return (
                "This video isn't 2:1 equirectangular — if it's a "
                "fisheye capture, go ‹ Back and choose Fisheye."
            )

        # Gates passed — commit atomically.
        if self.projection == "fisheye" and (input_type == "dual_fisheye" or sbs_3d180_video):
            self.fisheye_single_lens = False
            self.processing_idx = NATIVE_PROCESSING_IDX
            self.source_mode_idx = 0
            self.camera_family_detected = None if sbs_3d180_video else family
            if not sbs_3d180_video and family in CAMERA_FAMILIES:
                self.camera_family_idx = CAMERA_FAMILIES.index(family)
            self._apply_mode_side_effects(force_sift=True)
        elif self.projection == "fisheye":
            self.fisheye_single_lens = True
            self.source_mode_idx = 0
            self.camera_family_detected = None
            self.processing_idx = NATIVE_PROCESSING_IDX
            self._apply_mode_side_effects(force_sift=True)
        else:
            self.camera_family_detected = None
            self.fisheye_single_lens = False

        self.video_info = video_info
        self.video_path = path
        self.video_loaded = True
        duration_str = _format_duration(video_info.duration_seconds)
        erp_tag = " (ERP)" if video_info.is_erp else ""
        self.video_info_text = (
            f"{video_info.width}\u00d7{video_info.height}{erp_tag} | "
            f"{video_info.fps:.1f} fps | {duration_str}"
        )
        self.extract_fps = round(1.0 / max(0.1, video_info.recommended_interval), 1)
        return None

    def check_split_lens_path(self, path: str) -> Optional[str]:
        """Reject dual-fisheye containers in the split-mode lens pickers."""
        if detect_input_type(path)[0] == "dual_fisheye":
            return (
                "This is a dual-fisheye container — use Video (not Dual Lens "
                "Video) for .osv/.insv files. Dual Lens Video takes pre-split "
                "front and back .mp4s."
            )
        return None

    def set_split_lens_video(
        self, side: str, path: str, video_info: Any = None
    ) -> Optional[str]:
        if side not in ("front", "back"):
            raise ValueError(f"Unknown lens side: {side!r}")
        err = self.check_split_lens_path(path)
        if err is not None:
            return err
        if side == "front":
            self.front_video_path = path
        else:
            self.back_video_path = path
        if video_info is not None:
            self.video_info = video_info
        return None

    def clear_split_lens_video(self, side: str, remaining_info: Any = None) -> None:
        if side == "front":
            self.front_video_path = ""
        elif side == "back":
            self.back_video_path = ""
        else:
            raise ValueError(f"Unknown lens side: {side!r}")
        if not self.front_video_path and not self.back_video_path:
            self.video_info = None
        else:
            self.video_info = remaining_info

    def set_folder(self, kind: str, path: str, *, default_output_to_parent: bool = False) -> None:
        valid = {"image_dir", "fisheye_dir", "front_dir", "back_dir", "preexisting_mask_dir"}
        if kind not in valid:
            raise ValueError(f"Unknown folder kind: {kind!r}")
        setattr(self, kind, path)
        if path and default_output_to_parent and not self.output_path:
            self.output_path = str(Path(path).parent)

    def set_fisheye_lenses(self, value: str) -> None:
        if value not in ("dual", "single"):
            return
        self.fisheye_lenses = value
        self.preexisting_mask_dir = ""

    def set_fisheye_folder_mode(self, val: Any) -> None:
        if val in ("one", "two"):
            mode = val
        else:
            try:
                idx = int(val)
            except (TypeError, ValueError):
                return
            mode = "one" if idx == 0 else "two"
        self.fisheye_folder_mode = mode
        self.preexisting_mask_dir = ""

    def set_mask_source(self, val: Any) -> None:
        if isinstance(val, str) and val in MASK_SOURCES:
            self.mask_source = val
            return
        try:
            idx = int(val)
        except (TypeError, ValueError):
            return
        self.mask_source = MASK_SOURCES[idx] if 0 <= idx < len(MASK_SOURCES) else "generate"

    def set_processing_idx(self, val: Any) -> None:
        try:
            idx = int(val)
            if idx in (NATIVE_PROCESSING_IDX, PINHOLE_PROCESSING_IDX):
                self.processing_idx = idx
                self._apply_mode_side_effects(force_sift=False)
        except (ValueError, TypeError):
            pass

    def set_training_output_idx(self, val: Any) -> None:
        if isinstance(val, str) and val in TRAINING_OUTPUTS:
            self.training_output_idx = TRAINING_OUTPUTS.index(val)
            return
        try:
            idx = int(val)
            if 0 <= idx < len(TRAINING_OUTPUTS):
                self.training_output_idx = idx
        except (ValueError, TypeError):
            pass

    def set_source_mode_idx(self, val: Any) -> None:
        try:
            idx = int(val)
            if 0 <= idx < len(SOURCE_MODES):
                self.source_mode_idx = idx
        except (ValueError, TypeError):
            pass

    def set_camera_family_idx(self, val: Any) -> None:
        try:
            idx = int(val)
            if 0 <= idx < len(CAMERA_FAMILIES):
                self.camera_family_idx = idx
        except (ValueError, TypeError):
            pass

    def set_keep_streams(self, val: Any) -> None:
        self.keep_streams = _parse_bool(val)

    def set_keep_extracted_data(self, val: Any) -> None:
        self.keep_extracted_data = _parse_bool(val)

    def set_keep_source_images(self, val: Any) -> None:
        self.keep_source_images = _parse_bool(val)

    def set_output_path(self, val: Any) -> None:
        self.output_path = str(val)

    # ── Extraction, masking, reframe & COLMAP setters ─────────

    def set_extract_fps(self, val: Any) -> None:
        try:
            v = float(val)
            if EXTRACT_FPS_MIN <= v <= EXTRACT_FPS_MAX:
                self.extract_fps = v
        except (ValueError, TypeError):
            pass

    def clamp_extract_fps(self, val: Any) -> None:
        try:
            self.extract_fps = max(EXTRACT_FPS_MIN, min(EXTRACT_FPS_MAX, float(val)))
        except (ValueError, TypeError):
            pass

    def set_extract_sharpness(self, val: Any) -> None:
        try:
            v = int(float(val))
            if 0 <= v < len(EXTRACT_SHARPNESS_PRESETS):
                self.extract_sharpness_idx = v
        except (ValueError, TypeError):
            pass

    def set_blur_metric(self, val: Any) -> None:
        try:
            v = int(float(val))
            if 0 <= v < len(BLUR_METRICS):
                self.blur_metric_idx = v
        except (ValueError, TypeError):
            pass

    def set_extract_all_frames(self, val: Any) -> None:
        self.extract_all_frames = _parse_bool(val)

    def set_jpeg_quality(self, val: Any) -> None:
        try:
            v = int(float(val))
            if JPEG_QUALITY_MIN <= v <= JPEG_QUALITY_MAX:
                self.jpeg_quality = v
        except (ValueError, TypeError):
            pass

    def clamp_jpeg_quality(self, val: Any) -> None:
        try:
            self.jpeg_quality = max(JPEG_QUALITY_MIN, min(JPEG_QUALITY_MAX, int(val)))
        except (ValueError, TypeError):
            pass

    def set_masking_available(self, available: bool, *, auto_enable: bool = False) -> None:
        self.masking_available = bool(available)
        if auto_enable:
            self.enable_masking = self.masking_available
        else:
            self.enable_masking = self.enable_masking and self.masking_available

    def set_enable_masking(self, val: Any) -> None:
        self.enable_masking = _parse_bool(val) and self.masking_available

    def set_mask_prompts(self, val: Any) -> None:
        self.mask_prompts_str = str(val)

    def set_preset_idx(self, val: Any) -> None:
        try:
            idx = int(val)
            if 0 <= idx < len(PRESET_NAMES):
                self.preset_idx = idx
        except (ValueError, TypeError):
            pass

    def set_output_size_idx(self, val: Any) -> None:
        try:
            idx = int(val)
            if 0 <= idx < len(OUTPUT_SIZES):
                self.output_size_idx = idx
        except (ValueError, TypeError):
            pass

    def set_colmap_matcher_idx(self, val: Any) -> None:
        try:
            idx = int(val)
            if 0 <= idx < len(COLMAP_MATCHERS):
                self.colmap_matcher_idx = idx
        except (ValueError, TypeError):
            pass

    def set_match_budget_idx(self, val: Any) -> None:
        try:
            idx = int(val)
            if 0 <= idx < len(MATCH_BUDGET_TIERS):
                self.match_budget_idx = idx
                tier = MATCH_BUDGET_TIERS[idx]
                if tier != "custom":
                    self.colmap_max_num_matches = MATCH_BUDGETS[tier]
        except (ValueError, TypeError):
            pass

    def set_colmap_max_matches(self, val: Any) -> None:
        try:
            max_matches = int(float(val))
            max_matches = max(COLMAP_MAX_MATCHES_MIN, min(COLMAP_MAX_MATCHES_MAX, max_matches))
            self.colmap_max_num_matches = max_matches

            matched_tier = None
            for idx, tier in enumerate(MATCH_BUDGET_TIERS):
                if tier != "custom" and MATCH_BUDGETS[tier] == max_matches:
                    matched_tier = idx
                    break
            self.match_budget_idx = (
                matched_tier if matched_tier is not None else len(MATCH_BUDGET_TIERS) - 1
            )
            self._recompute_sift_preset_from_values()
        except (ValueError, TypeError):
            pass

    def set_sift_preset_idx(self, val: Any) -> bool:
        try:
            idx = int(val)
        except (ValueError, TypeError):
            return False
        if not (0 <= idx < len(SIFT_PRESETS)):
            return False
        self.sift_preset_idx = idx
        if idx != SIFT_CUSTOM_IDX:
            self.sift_last_non_custom_preset_idx = idx
            feat, size, matches = SIFT_PRESET_MATRIX[(self.output_mode, SIFT_PRESETS[idx])]
            self.sift_max_features = feat
            self.sift_max_image_size = size
            self.colmap_max_num_matches = matches
            self._cap_features_for_extractor()
        return True

    def set_sift_max_features(self, val: Any) -> bool:
        try:
            v = int(float(val))
        except (ValueError, TypeError):
            return False
        v = max(SIFT_MAX_FEATURES_MIN, min(SIFT_MAX_FEATURES_MAX, v))
        if v == self.sift_max_features:
            return False
        self.sift_max_features = v
        self._recompute_sift_preset_from_values()
        return True

    def set_sift_max_image_size(self, val: Any) -> bool:
        try:
            v = int(float(val))
        except (ValueError, TypeError):
            return False
        v = max(SIFT_MAX_IMAGE_SIZE_MIN, min(SIFT_MAX_IMAGE_SIZE_MAX, v))
        if v == self.sift_max_image_size:
            return False
        self.sift_max_image_size = v
        self._recompute_sift_preset_from_values()
        return True

    def toggle_sift_advanced(self) -> None:
        self.sift_advanced_expanded = not self.sift_advanced_expanded

    def reset_sift_to_preset(self) -> None:
        target_idx = self.sift_last_non_custom_preset_idx
        if not (0 <= target_idx < len(SIFT_PRESETS)) or target_idx == SIFT_CUSTOM_IDX:
            target_idx = SIFT_NORMAL_IDX
        feat, size, matches = SIFT_PRESET_MATRIX[(self.output_mode, SIFT_PRESETS[target_idx])]
        self.sift_max_features = feat
        self.sift_max_image_size = size
        self.colmap_max_num_matches = matches
        self.sift_preset_idx = target_idx

    def set_feature_type_idx(self, val: Any) -> bool:
        try:
            idx = int(val)
        except (ValueError, TypeError):
            return False
        if not (0 <= idx < len(FEATURE_TYPES)):
            return False
        old_type = FEATURE_TYPES[self.feature_type_idx]
        self.feature_type_idx = idx
        new_type = FEATURE_TYPES[idx]
        old_default = FEATURE_MAX_DEFAULTS.get(old_type, 8192)
        if self.sift_max_features == old_default:
            self.sift_max_features = FEATURE_MAX_DEFAULTS.get(new_type, 8192)
        return True

    def set_matcher_type_idx(self, val: Any) -> None:
        try:
            idx = int(val)
            if 0 <= idx < len(MATCHER_TYPES):
                self.matcher_type_idx = idx
        except (ValueError, TypeError):
            pass

    def set_mapper_idx(self, val: Any) -> None:
        try:
            idx = int(val)
            if 0 <= idx < len(MAPPERS):
                self.mapper_idx = idx
        except (ValueError, TypeError):
            pass

    def set_ba_solver_idx(self, val: Any) -> None:
        try:
            idx = int(val)
            if 0 <= idx < len(BA_SOLVERS):
                self.ba_solver_idx = idx
        except (ValueError, TypeError):
            pass

    def set_loop_closure(self, val: Any) -> None:
        self.loop_closure_enabled = _parse_bool(val)

    def set_guided_matching(self, val: Any) -> None:
        self.guided_matching_enabled = _parse_bool(val)

    def set_sift_affine_dsp(self, val: Any) -> None:
        self.sift_affine_dsp_enabled = _parse_bool(val)

    def set_dual_fisheye_rig(self, val: Any) -> None:
        enabled = _parse_bool(val)
        self.dual_fisheye_rig_enabled = enabled
        if enabled and self.mapper_idx != 0:
            self.mapper_idx = 0

    def set_dual_fisheye_baseline_mm(self, val: Any) -> None:
        try:
            v = float(val)
            self.dual_fisheye_baseline_mm = max(
                DUAL_FISHEYE_BASELINE_MM_MIN, min(DUAL_FISHEYE_BASELINE_MM_MAX, v)
            )
        except (ValueError, TypeError):
            pass

    def set_dual_fisheye_layout_idx(self, val: Any) -> None:
        try:
            idx = int(val)
        except (ValueError, TypeError):
            return
        if not 0 <= idx < len(DUAL_FISHEYE_LAYOUTS):
            return
        prev = self.dual_fisheye_layout_idx
        self.dual_fisheye_layout_idx = idx
        if idx == 1 and prev != 1:
            # 3D180 Stereo: enable stereo rig + default to 65 mm IPD if at 25 mm default
            self.dual_fisheye_rig_enabled = True
            if self.mapper_idx != 0:
                self.mapper_idx = 0
            if abs(self.dual_fisheye_baseline_mm - 25.0) < 0.5:
                self.dual_fisheye_baseline_mm = 65.0
        elif idx == 0 and prev != 0:
            if abs(self.dual_fisheye_baseline_mm - 65.0) < 0.5:
                self.dual_fisheye_baseline_mm = 25.0

    def set_use_gps(self, val: Any) -> None:
        self.use_gps_enabled = _parse_bool(val)

    def set_gps_max_distance_m(self, val: Any) -> None:
        try:
            v = float(val)
            self.gps_max_distance_m = max(
                GPS_MAX_DISTANCE_MIN, min(GPS_MAX_DISTANCE_MAX, v)
            )
        except (ValueError, TypeError):
            pass

    def set_gps_file_path(self, path: str) -> None:
        self.gps_file_path = str(path or "").strip()

    def clear_gps_file_path(self) -> None:
        self.gps_file_path = ""

    def set_sequential_overlap(self, val: Any) -> None:
        try:
            v = int(float(val))
            self.sequential_overlap = max(
                SEQUENTIAL_OVERLAP_MIN, min(SEQUENTIAL_OVERLAP_MAX, v)
            )
        except (ValueError, TypeError):
            pass

    def set_fisheye_circle_margin(self, val: Any) -> None:
        try:
            v = float(val)
            if FISHEYE_CIRCLE_MARGIN_MIN <= v <= FISHEYE_CIRCLE_MARGIN_MAX:
                self.fisheye_circle_margin = v
        except (ValueError, TypeError):
            pass

    def _cap_features_for_extractor(self) -> None:
        cur_feat_type = FEATURE_TYPES[self.feature_type_idx]
        feat_cap = FEATURE_MAX_DEFAULTS.get(cur_feat_type)
        if feat_cap is not None and self.sift_max_features > feat_cap:
            self.sift_max_features = feat_cap

    def _recompute_sift_preset_from_values(self) -> None:
        mode_key = self.output_mode
        cur = (self.sift_max_features, self.sift_max_image_size, self.colmap_max_num_matches)
        if cur == SIFT_PRESET_MATRIX.get((mode_key, "normal")):
            self.sift_preset_idx = SIFT_NORMAL_IDX
            self.sift_last_non_custom_preset_idx = SIFT_NORMAL_IDX
        elif cur == SIFT_PRESET_MATRIX.get((mode_key, "high")):
            self.sift_preset_idx = SIFT_HIGH_IDX
            self.sift_last_non_custom_preset_idx = SIFT_HIGH_IDX
        else:
            self.sift_preset_idx = SIFT_CUSTOM_IDX

    def _resnap_sift_for_mode(self, *, force: bool = False) -> None:
        if self.sift_preset_idx == SIFT_CUSTOM_IDX and not force:
            return
        if force and self.sift_preset_idx == SIFT_CUSTOM_IDX:
            self.sift_preset_idx = self.sift_last_non_custom_preset_idx
        preset_name = SIFT_PRESETS[self.sift_preset_idx]
        feat, size, matches = SIFT_PRESET_MATRIX[(self.output_mode, preset_name)]
        self.sift_max_features = feat
        self.sift_max_image_size = size
        self.colmap_max_num_matches = matches
        self._cap_features_for_extractor()
        self._recompute_sift_preset_from_values()

    def _apply_mode_side_effects(self, *, force_sift: bool = False) -> None:
        self._resnap_sift_for_mode(force=force_sift)
        if self.output_mode != "fisheye" and self.mapper_idx != 0:
            self.mapper_idx = 0

    # ── Policy notes, labels & summaries ──────────────────────

    @property
    def sift_preset_reset_label(self) -> str:
        idx = self.sift_last_non_custom_preset_idx
        if 0 <= idx < len(SIFT_PRESET_LABELS):
            return SIFT_PRESET_LABELS[idx]
        return SIFT_PRESET_LABELS[SIFT_NORMAL_IDX]

    @property
    def fisheye_preset_text(self) -> str:
        return "OPENCV_FISHEYE × PER_FOLDER, no rig (forced)"

    @property
    def camera_family_detected_text(self) -> str:
        if self.camera_family_detected is None:
            return ""
        family_to_label = dict(zip(CAMERA_FAMILIES, CAMERA_FAMILY_LABELS))
        label = family_to_label.get(self.camera_family_detected, self.camera_family_detected)
        return f"Camera family detected: {label}"

    @property
    def preexisting_mask_layout_hint(self) -> str:
        if self.projection != "fisheye":
            return "PNG masks named to match your frames."
        if self.fisheye_lenses == "single":
            return "One folder of PNG masks named to match your frames."
        if self.fisheye_folder_mode == "one":
            return (
                "One folder of PNG masks using the same front_/back_ names "
                "as your frames."
            )
        return (
            "A folder holding front/ and back/ subfolders of PNG masks, "
            "named to match your frames."
        )

    @property
    def ba_solver_note(self) -> str:
        solver = BA_SOLVERS[self.ba_solver_idx] if 0 <= self.ba_solver_idx < len(BA_SOLVERS) else "auto"
        mode = self.output_mode
        is_glomap = self.mapper_idx == 1 and mode != "erp_native"
        caspar_eligible_model = mode == "pinhole"

        if solver == "ceres":
            return "Ceres CPU solver (no GPU — for debugging/comparison)."

        if is_glomap:
            if solver == "caspar" and caspar_eligible_model:
                return "GLOMAP BA runs on Ceres-GPU (Caspar excluded here: converges prematurely under GLOMAP)."
            if solver == "auto" and caspar_eligible_model:
                return "GLOMAP BA runs on Ceres-GPU (Caspar excluded under GLOMAP)."
            return "GLOMAP BA runs on Ceres-GPU (cuDSS)."

        if solver == "auto":
            if caspar_eligible_model:
                return "Hybrid: Ceres-GPU local BA + Caspar global BA."
            model = "OPENCV_FISHEYE" if mode == "fisheye" else "EQUIRECTANGULAR"
            return f"Hybrid: Ceres-GPU on both local and global BA ({model})."
        if solver == "caspar":
            if caspar_eligible_model:
                return "Caspar GPU BA on both local and global (fast, PINHOLE only)."
            model = "OPENCV_FISHEYE" if mode == "fisheye" else "EQUIRECTANGULAR"
            return f"{model} not supported by Caspar — will fall back to Ceres-GPU."
        return "Ceres with cuDSS GPU acceleration on both local and global BA."

    @property
    def mapper_note(self) -> str:
        if self.mapper_idx != 1:
            return ""
        if self.output_mode == "fisheye" and not (
            self.is_dual_fisheye_workflow and self.dual_fisheye_rig_enabled
        ):
            return ""
        return (
            "GLOMAP lacks rig-refinement constraints — cameras may drift relative "
            "to each other. Use Incremental mapper when rig constraints are enabled."
        )

    @property
    def output_mode_note(self) -> str:
        if self.output_mode == "erp_native":
            return (
                "Reconstructs the equirectangular frames directly with COLMAP's "
                "native equirectangular camera model — faster and simpler, with "
                "no pinhole reframing to align. A Pinhole or Both training "
                "output still derives pinhole crops from that native solve."
            )
        if self.output_mode == "fisheye":
            is_single = (
                self.fisheye_lenses == "single"
                if self.is_image_folder
                else self.fisheye_single_lens
            )
            if is_single:
                return (
                    "Outputs raw fisheye frames aligned via COLMAP's "
                    "OPENCV_FISHEYE camera model — one lens, one camera, "
                    "calibrated by bundle adjustment."
                )
            return (
                "Outputs raw fisheye frames aligned via COLMAP's OPENCV_FISHEYE "
                "camera model with PER_FOLDER mode. Each lens (front/back) is "
                "calibrated independently by bundle adjustment."
            )
        return ""

    @property
    def est_frames_text(self) -> str:
        if not self.video_info:
            return "Select a video source"
        if self.extract_all_frames:
            n = self.video_info.frame_count
            if not n:
                n = round(self.video_info.fps * self.video_info.duration_seconds)
            return f"All frames: ~{n}"
        interval = 1.0 / max(0.1, self.extract_fps)
        base = _estimate_frame_count(self.video_info.duration_seconds, interval)
        preset = EXTRACT_SHARPNESS_PRESETS[self.extract_sharpness_idx]
        if preset["scene_threshold"] > 0:
            extra = int(base * 0.2)
            return f"Estimated frames   ~{base}\u2013{base + extra}"
        return f"Estimated frames   ~{base}"

    @property
    def coverage_text(self) -> str:
        if self.output_mode == "fisheye":
            if self.training_output == "pinhole":
                return "8 pinhole crops per registered fisheye lens"
            if self.training_output == "both":
                return "Native fisheye plus 8 pinhole crops per registered lens"
            return "2 fisheye images per pair (front + back, native resolution)"
        name = resolve_view_preset_name(self.preset_name, self.output_mode)
        return COVERAGE_DESCRIPTIONS.get(name, "")

    @property
    def total_output_text(self) -> str:
        mode = self.output_mode
        if mode == "fisheye":
            training = self.training_output
            if not self.video_info:
                if training == "pinhole":
                    return "16 pinhole crops per complete pair"
                if training == "both":
                    return "2 native fisheye images + 16 pinhole crops per complete pair"
                return "2 fisheye images per pair (front + back)"
            interval = 1.0 / max(0.1, self.extract_fps)
            pairs = _estimate_frame_count(self.video_info.duration_seconds, interval)
            if self.fisheye_single_lens:
                if training == "pinhole":
                    return f"~{pairs} frames x 8 = {8 * pairs:,} pinhole crops"
                if training == "both":
                    return f"~{pairs} frames x 9 = {9 * pairs:,} total images"
                return f"~{pairs:,} fisheye frames"
            if training == "pinhole":
                return f"~{pairs} pairs x 16 = {16 * pairs:,} pinhole crops"
            if training == "both":
                return f"~{pairs} pairs x 18 = {18 * pairs:,} total images"
            return f"~{pairs} pairs x 2 = {2 * pairs:,} fisheye images"

        views = self.current_view_config().total_views()
        if not self.video_info:
            if mode == "erp_native":
                return "1 ERP image per frame"
            return f"{views} views per frame"
        interval = 1.0 / max(0.1, self.extract_fps)
        frames = _estimate_frame_count(self.video_info.duration_seconds, interval)
        total = views * frames
        if mode == "erp_native":
            if self.training_output == "both":
                return (
                    f"~{frames:,} ERP images + {views} \u00d7 {frames} "
                    f"= {total:,} propagated crops"
                )
            if self.training_output == "pinhole":
                return f"{views} \u00d7 {frames} = {total:,} propagated crops"
            return f"~{frames:,} ERP images"
        return f"{views} views \u00d7 {frames} frames = {total:,} images"

    @property
    def dataset_summary_text(self) -> str:
        mode = self.output_mode
        if self.is_image_folder:
            if mode == "pinhole":
                proc = "Pinhole"
            elif self.training_output == "both":
                proc = "Native + propagated Pinhole"
            elif self.training_output == "pinhole":
                proc = "Propagated Pinhole"
            else:
                proc = "Native"
            if self.projection == "erp":
                where = self.image_dir or "(no folder selected)"
                return f"Image folder (Equirectangular) | {proc} | {where}"
            if self.fisheye_lenses == "single":
                where = self.fisheye_dir or "(no folder selected)"
                return f"Image folder (Fisheye, single lens) | {proc} | {where}"
            if self.fisheye_folder_mode == "one":
                where = self.fisheye_dir or "(no folder selected)"
                folder_desc = "one folder"
            else:
                front = self.front_dir or "(front not set)"
                back = self.back_dir or "(back not set)"
                where = f"{front} + {back}"
                folder_desc = "two folders"
            fam = (
                CAMERA_FAMILY_LABELS[self.camera_family_idx]
                if 0 <= self.camera_family_idx < len(CAMERA_FAMILY_LABELS)
                else "unknown"
            )
            return f"Image folder (Fisheye, {folder_desc}) | {fam} | {proc} | {where}"

        if mode == "fisheye":
            family = self.camera_family_detected
            if family is None and 0 <= self.camera_family_idx < len(CAMERA_FAMILIES):
                family = CAMERA_FAMILIES[self.camera_family_idx]
            family_label = (
                CAMERA_FAMILY_LABELS[CAMERA_FAMILIES.index(family)]
                if family in CAMERA_FAMILIES
                else (family or "unknown")
            )
            if self.is_split:
                if self.front_video_path and self.back_video_path:
                    return (
                        f"Fisheye (split) | {family_label} | "
                        f"{self.training_output_label} | "
                        "OPENCV_FISHEYE \u00d7 2 cameras"
                    )
                return "Fisheye (split) \u2014 front + back not yet selected"
            if not self.video_loaded:
                return "No video loaded"
            interval = 1.0 / max(0.1, self.extract_fps)
            pairs = (
                _estimate_frame_count(self.video_info.duration_seconds, interval)
                if self.video_info
                else 0
            )
            if self.fisheye_single_lens:
                return (
                    "Fisheye (single lens) | "
                    f"{self.training_output_label} | "
                    "OPENCV_FISHEYE \u00d7 1 camera | "
                    f"~{pairs:,} frames"
                )
            return (
                f"Fisheye | {family_label} | "
                f"{self.training_output_label} | "
                "OPENCV_FISHEYE \u00d7 2 cameras | "
                f"~{pairs:,} pairs"
            )

        if not self.video_loaded:
            return "No video loaded"
        views = self.current_view_config().total_views()
        interval = 1.0 / max(0.1, self.extract_fps)
        frames = (
            _estimate_frame_count(self.video_info.duration_seconds, interval)
            if self.video_info
            else 0
        )
        total = views * frames
        if mode == "erp_native":
            return f"ERP (Native) | {frames:,} ERP frames | EQUIRECTANGULAR"
        return f"Pinhole (COLMAP) | {total:,} images | {self.output_size}px"

    @property
    def match_budget_text(self) -> str:
        return (
            f"Up to {self.colmap_max_num_matches:,} matches per image pair. "
            "Higher limits preserve more correspondences but cost more time and memory."
        )

    def start_log_lines(self) -> list[str]:
        """Initial status lines logged when a run is queued."""
        mode = self.output_mode
        lines: list[str] = []
        if mode == "erp_native":
            lines.append("Preset: native EQUIRECTANGULAR (no reframe)")
            lines.append(f"Training output: {self.training_output_label}")
        elif mode == "fisheye":
            family = self.camera_family_detected or (
                CAMERA_FAMILIES[self.camera_family_idx]
                if 0 <= self.camera_family_idx < len(CAMERA_FAMILIES)
                else "unknown"
            )
            family_label = (
                CAMERA_FAMILY_LABELS[CAMERA_FAMILIES.index(family)]
                if family in CAMERA_FAMILIES
                else family
            )
            lines.append("Preset: OPENCV_FISHEYE x PER_FOLDER (no rig)")
            lines.append(f"Training output: {self.training_output_label}")
            if self.is_dual_fisheye_workflow:
                lines.append(f"Camera family: {family_label}")
            if self.is_split:
                lines.append("Source: split files (front + back)")
        else:
            lines.append(f"Preset: {PRESET_LABELS[self.preset_idx]}")
        lines.append(f"Output mode: {self.output_mode_label}")
        lines.append(f"Output: {self.output_path}")
        lines.append("Pipeline queued.")
        return lines

    # ── Validation & PipelineConfig Assembly ──────────────────

    def validate_image_folder_selection(self) -> Optional[str]:
        """Return an error string if image-folder paths are incomplete or unsafe."""
        if self.projection == "erp":
            dirs = {"Image folder": self.image_dir}
        elif self.fisheye_lenses == "single" or self.fisheye_folder_mode == "one":
            dirs = {"Fisheye frames folder": self.fisheye_dir}
        else:
            dirs = {
                "Front lens folder": self.front_dir,
                "Back lens folder": self.back_dir,
            }
        for label, d in dirs.items():
            if not d:
                return f"{label} is not selected"
        if self.mask_source == "preexisting" and not self.preexisting_mask_dir:
            return "Pre-existing masks folder is not selected"
        if self.output_path:
            checks = list(dirs.values())
            if self.mask_source == "preexisting":
                checks.append(self.preexisting_mask_dir)
            for d in checks:
                try:
                    assert_source_reads_safe(d, self.output_path)
                except ValueError as exc:
                    return str(exc)
        return None

    def validate(self) -> Optional[str]:
        """Validate the complete run specification before launching the pipeline."""
        is_fisheye_split = self.is_fisheye and self.is_split
        if self.is_image_folder:
            img_err = self.validate_image_folder_selection()
            if img_err:
                return img_err
        elif is_fisheye_split:
            if not self.front_video_path or not self.back_video_path:
                return "Split mode requires both front and back video files"
        elif not self.video_loaded or not self.video_path:
            return "No video loaded"

        if not self.output_path:
            return "No output path set"

        if self.is_fisheye and self.source_mode_idx == 0 and self.video_path:
            if (
                not self.fisheye_single_lens
                and self.dual_fisheye_layout != "side_by_side"
                and detect_input_type(self.video_path)[0] != "dual_fisheye"
            ):
                return (
                    "This isn't a recognized dual-fisheye container — choose the "
                    "fisheye video again."
                )
        return None

    def build_pipeline_config(self) -> tuple[Optional[PipelineConfig], Optional[str]]:
        """Validate and assemble a complete PipelineConfig.

        Returns (config, None) on success or (None, error_message) on failure.
        """
        err = self.validate()
        if err is not None:
            return None, err

        mode = self.output_mode
        prompts = [p.strip() for p in self.mask_prompts_str.split(",") if p.strip()]
        sharpness_preset = EXTRACT_SHARPNESS_PRESETS[self.extract_sharpness_idx]
        blur_metric = BLUR_METRICS[self.blur_metric_idx]["value"]

        if self.is_image_folder:
            enable_masking = (self.mask_source == "generate") and self.masking_available
        else:
            enable_masking = self.enable_masking and self.masking_available

        is_single_fisheye = mode == "fisheye" and (
            self.fisheye_lenses == "single"
            if self.is_image_folder
            else self.fisheye_single_lens
        )
        input_type = (
            "single_fisheye"
            if is_single_fisheye
            else "dual_fisheye"
            if mode == "fisheye"
            else "erp"
        )

        if mode != "fisheye" or is_single_fisheye:
            camera_family = None
        elif self.source_mode_idx == 0:
            camera_family = self.camera_family_detected
        elif 0 <= self.camera_family_idx < len(CAMERA_FAMILIES):
            camera_family = CAMERA_FAMILIES[self.camera_family_idx]
        else:
            camera_family = None

        source_mode = (
            "container"
            if (mode == "fisheye" and self.fisheye_single_lens and not self.is_image_folder)
            else self.source_mode
            if mode == "fisheye"
            else "container"
        )

        image_source_dir = ""
        image_front_dir = ""
        image_back_dir = ""
        if self.is_image_folder:
            if self.projection == "erp":
                image_source_dir = self.image_dir
            elif self.fisheye_lenses == "single" or self.fisheye_folder_mode == "one":
                image_source_dir = self.fisheye_dir
            else:
                image_front_dir = self.front_dir
                image_back_dir = self.back_dir

        training_output = (
            self.training_output
            if mode in ("erp_native", "fisheye")
            else "native"
        )

        cfg = PipelineConfig(
            video_path=self.video_path,
            output_dir=self.output_path,
            interval=1.0 / max(0.1, self.extract_fps),
            extraction_sharpness=EXTRACT_SHARPNESS_MODES[self.extract_sharpness_idx],
            blur_metric=blur_metric,
            scene_threshold=sharpness_preset["scene_threshold"],
            blur_scale_width=sharpness_preset["scale_width"],
            all_frames=self.extract_all_frames,
            expected_frame_count=(
                self.video_info.frame_count if self.video_info else 0
            ),
            quality=self.jpeg_quality,
            enable_masking=enable_masking,
            masking_method="sam3_cubemap",
            enable_diagnostics=self.enable_diagnostics,
            mask_prompts=prompts if prompts else ["person"],
            mask_backend="sam3",
            preset_name=self.preset_name,
            output_size=self.output_size,
            jpeg_quality=self.jpeg_quality,
            colmap_matcher=self.colmap_matcher,
            colmap_match_budget_tier=self.match_budget_tier,
            colmap_max_num_matches=self.colmap_max_num_matches,
            sift_preset=SIFT_PRESETS[self.sift_preset_idx],
            sift_max_features=self.sift_max_features,
            sift_max_image_size=self.sift_max_image_size,
            colmap_feature_type=FEATURE_TYPES[self.feature_type_idx],
            colmap_matcher_type=MATCHER_TYPES[self.matcher_type_idx],
            colmap_mapper=MAPPERS[self.mapper_idx],
            colmap_ba_solver=BA_SOLVERS[self.ba_solver_idx],
            fisheye_circle_margin=self.fisheye_circle_margin,
            use_rig=self.is_dual_fisheye_workflow and self.dual_fisheye_rig_enabled,
            rig_baseline_mm=self.dual_fisheye_baseline_mm,
            rig_layout=(
                self.dual_fisheye_layout if self.is_dual_fisheye_workflow else "back_to_back"
            ),
            use_gps=self.use_gps_enabled,
            gps_file_path=self.gps_file_path,
            gps_max_distance_m=self.gps_max_distance_m,
            vocab_tree_path="",
            loop_detection=self.loop_closure_enabled,
            colmap_sequential_overlap=self.sequential_overlap,
            colmap_guided_matching=self.guided_matching_enabled,
            colmap_sift_affine_dsp=self.sift_affine_dsp_enabled,
            output_mode=mode,
            training_output=training_output,
            input_type=input_type,
            camera_family=camera_family,
            source_mode=source_mode,
            image_source_dir=image_source_dir,
            image_front_dir=image_front_dir,
            image_back_dir=image_back_dir,
            mask_source=self.mask_source if self.is_image_folder else "generate",
            preexisting_mask_dir=(
                self.preexisting_mask_dir if self.is_image_folder else ""
            ),
            front_video_path=self.front_video_path,
            back_video_path=self.back_video_path,
            keep_streams=self.keep_streams,
            keep_extracted_data=self.keep_extracted_data,
            keep_source_images=self.keep_source_images,
        )
        return cfg, None
