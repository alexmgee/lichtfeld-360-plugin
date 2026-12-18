# SPDX-FileCopyrightText: 2026 Alex Gee
# SPDX-License-Identifier: GPL-3.0-or-later
"""360 Plugin panel — full UI with data model, threading, and import."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import threading
import time
from ctypes import wintypes
from pathlib import Path
from typing import Optional, TYPE_CHECKING

import lichtfeld as lf

try:
    from lfs_plugins import ScrubFieldController, ScrubFieldSpec
except ImportError:
    from lfs_plugins.scrub_fields import ScrubFieldController, ScrubFieldSpec

from ..core.analyzer import VideoAnalyzer
from ..core.mask_diagnostics import (
    format_mask_diagnostics_overview,
    get_mask_diagnostics_summary,
    load_mask_diagnostics_document,
)
from ..core.run_spec import (
    COLMAP_MAX_MATCHES_MAX,
    COLMAP_MAX_MATCHES_MIN,
    EXTRACT_FPS_MAX,
    EXTRACT_FPS_MIN,
    FEATURE_TYPES,
    JPEG_QUALITY_MAX,
    JPEG_QUALITY_MIN,
    RunSpec,
    SEQUENTIAL_OVERLAP_MAX,
    SEQUENTIAL_OVERLAP_MIN,
    SIFT_MAX_FEATURES_MAX,
    SIFT_MAX_FEATURES_MIN,
    SIFT_MAX_IMAGE_SIZE_MAX,
    SIFT_MAX_IMAGE_SIZE_MIN,
)
from ..core.setup_checks import (
    MaskingSetupState, Sam3SetupReport, check_masking_setup, check_sam3_setup,
    forget_hf_token, install_default_tier, install_premium_tier, install_video_tracking,
    make_sam3_install_failure_report, verify_hf_token_detailed,
    set_local_checkpoint, clear_local_checkpoint,
)
from ..core.win_paths import resolve_ascii_rml_template

if TYPE_CHECKING:
    from ..core.pipeline import PipelineJob, PipelineResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Win32 native file dialog (Windows only)
# ---------------------------------------------------------------------------
# LichtFeld's lf.ui.open_video_file_dialog() takes no parameters, so its
# accepted extensions are baked in (no .osv / .insv). Tkinter is not
# available in the LFS-bundled Python (vcpkg build doesn't include
# _tkinter). Solution: drive comdlg32.GetOpenFileNameW directly via ctypes.
# ctypes is part of stdlib core and always available.
#
# We use c_void_p for the filter and file buffers so embedded NULs (which
# the Win32 filter format requires between label/pattern pairs and at the
# end) survive the boundary — c_wchar_p / LPWSTR truncate at the first NUL.

if os.name == "nt":
    class _OPENFILENAMEW(ctypes.Structure):
        _fields_ = [
            ("lStructSize", wintypes.DWORD),
            ("hwndOwner", wintypes.HWND),
            ("hInstance", wintypes.HINSTANCE),
            ("lpstrFilter", ctypes.c_void_p),
            ("lpstrCustomFilter", ctypes.c_void_p),
            ("nMaxCustFilter", wintypes.DWORD),
            ("nFilterIndex", wintypes.DWORD),
            ("lpstrFile", ctypes.c_void_p),
            ("nMaxFile", wintypes.DWORD),
            ("lpstrFileTitle", ctypes.c_void_p),
            ("nMaxFileTitle", wintypes.DWORD),
            ("lpstrInitialDir", wintypes.LPCWSTR),
            ("lpstrTitle", wintypes.LPCWSTR),
            ("Flags", wintypes.DWORD),
            ("nFileOffset", wintypes.WORD),
            ("nFileExtension", wintypes.WORD),
            ("lpstrDefExt", wintypes.LPCWSTR),
            ("lCustData", wintypes.LPARAM),
            ("lpfnHook", ctypes.c_void_p),
            ("lpTemplateName", wintypes.LPCWSTR),
            ("pvReserved", ctypes.c_void_p),
            ("dwReserved", wintypes.DWORD),
            ("FlagsEx", wintypes.DWORD),
        ]

    _OFN_FILEMUSTEXIST = 0x00001000
    _OFN_PATHMUSTEXIST = 0x00000800
    _OFN_HIDEREADONLY = 0x00000004
    _OFN_EXPLORER     = 0x00080000
    _OFN_NOCHANGEDIR  = 0x00000008  # don't change CWD on selection


def _open_file_via_win32(title: str, filters: list[tuple[str, str]]) -> str:
    """Open a Windows native Open-File dialog with arbitrary extension filters.

    `filters` is a list of (display_label, semicolon_pattern) tuples in the
    order they should appear, e.g.
        [("Video files", "*.mp4;*.osv;*.insv"), ("All files", "*.*")]

    Returns the selected absolute path, or "" if the user cancelled.

    Raises:
        OSError if not on Windows (caller should handle / fall back).
        ctypes errors if comdlg32 isn't loadable.
    """
    if os.name != "nt":
        raise OSError("Win32 file dialog requires Windows")

    # Win32 filter format: pairs of NUL-terminated strings, ending in
    # an extra NUL: "Display1\0pattern1\0Display2\0pattern2\0\0"
    filter_text = ""
    for label, pattern in filters:
        filter_text += f"{label}\x00{pattern}\x00"
    filter_text += "\x00"  # final terminator (create_unicode_buffer adds one more)

    filter_buf = ctypes.create_unicode_buffer(filter_text, len(filter_text) + 1)
    file_buf = ctypes.create_unicode_buffer(32768)

    ofn = _OPENFILENAMEW()
    ofn.lStructSize = ctypes.sizeof(ofn)
    ofn.hwndOwner = None
    ofn.lpstrFilter = ctypes.addressof(filter_buf)
    ofn.nFilterIndex = 1
    ofn.lpstrFile = ctypes.addressof(file_buf)
    ofn.nMaxFile = 32768
    ofn.lpstrTitle = title
    ofn.Flags = (
        _OFN_FILEMUSTEXIST
        | _OFN_PATHMUSTEXIST
        | _OFN_HIDEREADONLY
        | _OFN_EXPLORER
        | _OFN_NOCHANGEDIR
    )

    comdlg32 = ctypes.windll.comdlg32
    comdlg32.GetOpenFileNameW.argtypes = [ctypes.POINTER(_OPENFILENAMEW)]
    comdlg32.GetOpenFileNameW.restype = wintypes.BOOL

    if not comdlg32.GetOpenFileNameW(ctypes.byref(ofn)):
        # User cancelled, OR an error occurred. Use CommDlgExtendedError to
        # distinguish — code 0 means cancelled, anything else is an error.
        comdlg32.CommDlgExtendedError.argtypes = []
        comdlg32.CommDlgExtendedError.restype = wintypes.DWORD
        err_code = comdlg32.CommDlgExtendedError()
        if err_code != 0:
            raise OSError(f"GetOpenFileNameW failed with code 0x{err_code:04X}")
        return ""

    return file_buf.value


_PANEL_SPACE_MAIN = getattr(
    lf.ui.PanelSpace,
    "MAIN_PANEL_TAB",
    getattr(lf.ui.PanelSpace, "FLOATING", None),
)
_PANEL_HEIGHT_CONTENT = getattr(
    lf.ui.PanelHeightMode,
    "CONTENT",
    getattr(lf.ui.PanelHeightMode, "FILL", None),
)

# ---------------------------------------------------------------------------
# Panel-only constants (domain mode/preset tables live in core.run_spec)
# ---------------------------------------------------------------------------

# Bundled faiss-format vocab trees keyed by feature type
_PLUGIN_DIR = Path(__file__).resolve().parent.parent
_VOCAB_TREE_BUNDLED = {
    "sift": _PLUGIN_DIR / "lib" / "vocab_tree_faiss_flickr100K_words256K.bin",
    "aliked_n16rot": _PLUGIN_DIR / "lib" / "vocab_tree_faiss_flickr100K_words64K_aliked_n16rot.bin",
    "aliked_n32": _PLUGIN_DIR / "lib" / "vocab_tree_faiss_flickr100K_words64K_aliked_n32.bin",
}

# Scrub field specifications — keys MUST match the data-value attribute in the RML
SCRUB_FIELD_SPECS = {
    "extract_fps_str": ScrubFieldSpec(
        min_value=EXTRACT_FPS_MIN, max_value=EXTRACT_FPS_MAX, step=0.1, fmt="%.1f", data_type=float,
    ),
    "jpeg_quality_str": ScrubFieldSpec(
        min_value=float(JPEG_QUALITY_MIN), max_value=float(JPEG_QUALITY_MAX), step=1.0, fmt="%d", data_type=int,
    ),
    "colmap_max_matches_str": ScrubFieldSpec(
        min_value=float(COLMAP_MAX_MATCHES_MIN), max_value=float(COLMAP_MAX_MATCHES_MAX), step=128.0, fmt="%d", data_type=int,
    ),
    "sift_max_features_str": ScrubFieldSpec(
        min_value=float(SIFT_MAX_FEATURES_MIN), max_value=float(SIFT_MAX_FEATURES_MAX), step=1024.0, fmt="%d", data_type=int,
    ),
    "sift_max_image_size_str": ScrubFieldSpec(
        min_value=float(SIFT_MAX_IMAGE_SIZE_MIN), max_value=float(SIFT_MAX_IMAGE_SIZE_MAX), step=128.0, fmt="%d", data_type=int,
    ),
    "sequential_overlap_str": ScrubFieldSpec(
        min_value=float(SEQUENTIAL_OVERLAP_MIN), max_value=float(SEQUENTIAL_OVERLAP_MAX), step=1.0, fmt="%d", data_type=int,
    ),
}

# ---------------------------------------------------------------------------
# Section management
# ---------------------------------------------------------------------------

SECTIONS = ["extraction", "masking", "reframe", "quality"]


class Plugin360Panel(lf.ui.Panel):
    id = "plugin360.main"
    label = "360 Plugin"
    space = _PANEL_SPACE_MAIN
    order = 10100
    template = resolve_ascii_rml_template(
        Path(__file__).resolve().with_name("prep360_panel.rml")
    )
    height_mode = _PANEL_HEIGHT_CONTENT
    update_policy = "interval"
    update_interval_ms = 100

    def __init__(self):
        super().__init__()

        # Data model handle
        self._handle = None
        self._doc = None

        # Section collapse state (all start expanded)
        self._collapsed: set[str] = set()

        # Run specification (single source of truth for source, mode, presets, validation)
        self._spec = RunSpec()

        # Masking setup / installer UI state (separate from run configuration)
        self._setup_state: MaskingSetupState = MaskingSetupState()
        self._sam3_setup_report: Sam3SetupReport = Sam3SetupReport(
            token_status="unknown",
            access_status="unknown",
            runtime_status="unknown",
            weights_status="unknown",
            overall_stage="needs_access",
            message="Checking local SAM 3 setup...",
            next_action="",
        )
        self._hf_token_input: str = ""
        self._hf_verify_text: str = self._sam3_setup_report.message
        self._hf_verify_ok: bool = False
        self._install_busy: bool = False
        self._install_button_text: str = "Repair Default Masking"

        # GPU extraction opt-in (row under the Frame Extraction header).
        # State comes from core.gpu_extraction_install; refreshed in the
        # setup probe thread, mutated by the gpu_* event handlers.
        self._gpu_state: str = "disabled"
        self._gpu_hw_present: bool = False
        self._gpu_probe_done: bool = False
        self._gpu_busy: bool = False
        self._gpu_progress_text: str = ""
        self._gpu_notice_text: str = ""
        self._gpu_error_detail: str = ""
        self._sam3_check_button_text: str = "Check Setup"
        self._sam3_edit_token: bool = False
        self._sam3_notice_text: str = ""
        self._sam3_hf_help_key: str = ""
        self._sam3_local_reject: str = ""

        # Processing state
        self._is_processing: bool = False
        self._processing_stage: str = ""
        self._processing_status: str = ""
        self._processing_progress: float = 0.0
        self._processing_log_lines: list[str] = []
        self._error_message: str = ""
        self._completion_summary: str = ""
        self._completion_report: str = ""
        self._import_after: bool = False

        # Timing accumulator (tracks stage transitions from progress callbacks)
        self._timing_stages: dict[str, dict] = {}
        self._timing_current_stage: str = ""
        self._timing_t0: float = 0.0
        self._timing_colmap_substage: str = ""
        self._timing_colmap_substage_t0: float = 0.0

        # Threading
        self._job: Optional[PipelineJob] = None
        self._pending_result: Optional[PipelineResult] = None
        self._pending_lock = threading.Lock()
        self._ui_update_scheduled: bool = False
        self._setup_probe_started: bool = False
        self._setup_probe_pending: Optional[
            tuple[MaskingSetupState, Sam3SetupReport, bool]
        ] = None
        self._setup_probe_lock = threading.Lock()

        # Scrub field controller
        self._scrub_fields = ScrubFieldController(
            specs=SCRUB_FIELD_SPECS,
            get_value=self._get_scrub_value,
            set_value=self._set_scrub_value,
        )

        # UI signature for change detection
        self._last_sig: Optional[tuple] = None

    # ── Draw (unused — RmlUI template handles rendering) ──────

    def draw(self, ui):
        del ui

    # ── Data model binding ────────────────────────────────────

    def on_bind_model(self, ctx):
        model = ctx.create_data_model("plugin360")
        if model is None:
            return

        # -- Video state --
        model.bind_func("show_no_video", lambda: not self._spec.video_loaded)
        model.bind_func("show_video_loaded", lambda: self._spec.video_loaded)
        model.bind_func("video_info_text", lambda: self._spec.video_info_text)
        model.bind_func("video_path_text", lambda: self._spec.video_path or "No file selected")

        # -- Extraction (range sliders need two-way bindings for data-value) --
        model.bind("extract_fps_str", lambda: f"{self._spec.extract_fps:.1f}", self._set_extract_fps)
        model.bind("extract_sharpness_idx", lambda: str(self._spec.extract_sharpness_idx), self._set_extract_sharpness)
        model.bind("blur_metric_idx", lambda: str(self._spec.blur_metric_idx), self._set_blur_metric)
        model.bind("extract_all_frames", lambda: self._spec.extract_all_frames, self._set_extract_all_frames)
        model.bind_func("extract_controls_disabled", lambda: self._spec.extract_all_frames)
        model.bind_func("est_frames_text", lambda: self._spec.est_frames_text)
        model.bind_func("gpu_indicator_text", self._get_gpu_indicator_text)

        # -- GPU extraction opt-in row --
        model.bind_func("show_gpu_row", self._show_gpu_row)
        model.bind_func("gpu_row_text", self._get_gpu_row_text)
        model.bind_func("show_gpu_row_text", lambda: bool(self._get_gpu_row_text()))
        model.bind_func("gpu_row_button_text", self._get_gpu_row_button_text)
        model.bind_func("show_gpu_row_button", self._show_gpu_row_button)
        model.bind_func("gpu_busy", lambda: self._gpu_busy)
        model.bind_func("show_gpu_notice", lambda: bool(self._gpu_notice_text))
        model.bind_func("gpu_notice_text", lambda: self._gpu_notice_text)
        model.bind_func("show_gpu_copy_details", self._show_gpu_copy_details)

        # -- Masking --
        model.bind("enable_masking", lambda: self._spec.enable_masking, self._set_enable_masking)
        model.bind("mask_prompts_str", lambda: self._spec.mask_prompts_str, self._set_mask_prompts)
        model.bind("hf_token_input", lambda: self._hf_token_input, self._set_hf_token_input)
        model.bind_func("hf_verify_text", lambda: self._hf_verify_text)
        model.bind_func("masking_available", lambda: self._spec.masking_available)
        # SAM 3 conditional states
        model.bind_func(
            "show_masking_sam3_setup",
            lambda: not self._setup_state.sam3_ready
            and not (self._spec.is_image_folder and self._spec.mask_source != "generate"),
        )
        model.bind_func("show_masking_sam3_ready", lambda: self._setup_state.sam3_ready)
        model.bind_func("sam3_intro_text", self._get_sam3_intro_text)
        model.bind_func("show_sam3_support_text", self._show_sam3_support_text)
        model.bind_func("sam3_support_text", self._get_sam3_support_text)
        model.bind_func("sam3_status_message", self._get_sam3_status_message)
        model.bind_func("show_sam3_status_message", self._show_sam3_status_message)
        model.bind_func("show_sam3_notice", lambda: bool(self._sam3_notice_text))
        model.bind_func("sam3_notice_text", lambda: self._sam3_notice_text)
        model.bind_func("sam3_hf_help_text", self._get_sam3_hf_help_text)
        model.bind_func("sam3_token_status_text", lambda: self._format_sam3_status(self._sam3_setup_report.token_status))
        model.bind_func("sam3_access_status_text", lambda: self._format_sam3_status(self._sam3_setup_report.access_status))
        model.bind_func("sam3_runtime_status_text", lambda: self._format_sam3_status(self._sam3_setup_report.runtime_status))
        model.bind_func("sam3_weights_status_text", self._get_sam3_weights_status_text)
        for _row, _status_attr, _hf_row in (
            ("token", "token_status", True),
            ("access", "access_status", True),
            ("runtime", "runtime_status", False),
            ("weights", "weights_status", False),
        ):
            for _tone in ("good", "bad", "muted"):
                model.bind_func(
                    f"sam3_{_row}_{_tone}",
                    lambda a=_status_attr, t=_tone, h=_hf_row: self._sam3_row_tone(
                        getattr(self._sam3_setup_report, a), h
                    ) == t,
                )
        model.bind_func("sam3_local_path", lambda: self._setup_state.local_checkpoint_path)
        model.bind_func("show_sam3_local_picked", lambda: self._setup_state.local_checkpoint_ok)
        model.bind_func("show_sam3_local_stale", self._sam3_local_stale)
        model.bind_func("show_sam3_local_reject", lambda: bool(self._sam3_local_reject))
        model.bind_func("sam3_local_reject_text", lambda: self._sam3_local_reject)
        model.bind_func("sam3_weights_from_text", self._get_sam3_weights_from_text)
        # Provenance row only for a deliberately chosen file — the cache is
        # the default source and announcing it every session is noise.
        model.bind_func("show_sam3_weights_from", lambda: self._setup_state.weights_source == "local")
        model.bind_func("sam3_download_destination_text", self._get_sam3_download_destination_text)
        model.bind_func("show_sam3_download_destination", self._show_sam3_download_destination)
        model.bind_func("show_sam3_cached_weights_note", self._show_sam3_cached_weights_note)
        model.bind_func("sam3_cached_weights_note_text", self._get_sam3_cached_weights_note_text)
        model.bind_func("sam3_check_button_text", lambda: self._sam3_check_button_text)
        model.bind_func("sam3_install_button_text", self._get_sam3_install_button_text)
        model.bind_func("sam3_install_disabled", self._get_sam3_install_disabled)
        model.bind_func("show_sam3_install_button", self._show_sam3_install_button)
        model.bind_func("show_sam3_check_button", self._show_sam3_check_button)
        model.bind_func("show_sam3_hf_heading", self._show_sam3_hf_heading)
        model.bind_func("show_sam3_hf_inline_actions", self._show_sam3_hf_inline_actions)
        model.bind_func("show_sam3_external_actions", self._show_sam3_external_actions)
        model.bind_func("show_sam3_signup_button", self._show_sam3_signup_button)
        model.bind_func("show_sam3_request_access_button", self._show_sam3_request_access_button)
        model.bind_func("show_sam3_tokens_button", self._show_sam3_tokens_button)
        model.bind_func("show_sam3_local_actions", self._show_sam3_local_actions)
        model.bind_func("show_sam3_saved_token_notice", self._show_sam3_saved_token_notice)
        model.bind_func("sam3_saved_token_text", self._get_sam3_saved_token_text)
        model.bind_func("show_sam3_token_editor", self._show_sam3_token_editor)
        model.bind_func("show_sam3_token_actions", self._show_sam3_token_actions)
        model.bind_func("show_sam3_token_actions_row", self._show_sam3_token_actions_row)
        model.bind_func("show_sam3_token_editor_message", self._show_sam3_token_editor_message)
        model.bind_func("show_hf_verify_text", self._show_hf_verify_text)
        model.bind_func("sam3_change_token_button_text", self._get_sam3_change_token_button_text)
        model.bind_func("install_button_text", lambda: self._install_button_text)
        model.bind_func("install_busy", lambda: self._install_busy)

        # -- Reframe --
        model.bind("preset_idx", lambda: str(self._spec.preset_idx), self._set_preset)
        model.bind_func("show_preset_select", lambda: self._spec.show_preset_select)
        model.bind_func("show_fisheye_preset", lambda: self._spec.show_fisheye_preset)
        model.bind_func("fisheye_preset_text", lambda: self._spec.fisheye_preset_text)
        model.bind_func("coverage_text", lambda: self._spec.coverage_text)
        model.bind_func("total_output_text", lambda: self._spec.total_output_text)
        model.bind("output_size_idx", lambda: str(self._spec.output_size_idx), self._set_output_size_idx)
        model.bind("jpeg_quality_str", lambda: str(self._spec.jpeg_quality), self._set_jpeg_quality)
        model.bind("colmap_matcher_idx", lambda: str(self._spec.colmap_matcher_idx), self._set_colmap_matcher)
        model.bind("match_budget_idx", lambda: str(self._spec.match_budget_idx), self._set_match_budget_idx)
        model.bind("colmap_max_matches_str", lambda: str(self._spec.colmap_max_num_matches), self._set_colmap_max_matches)
        model.bind_func("match_budget_text", lambda: self._spec.match_budget_text)

        # Loop closure detection
        model.bind("loop_closure_enabled", lambda: self._spec.loop_closure_enabled, self._set_loop_closure)
        model.bind_func("show_loop_closure_tree", lambda: self._spec.loop_closure_enabled)
        model.bind_func("loop_closure_disabled", lambda: self._spec.loop_closure_disabled)
        model.bind_func("vocab_tree_status", self._get_vocab_tree_status)

        # Advanced quality toggles (default off)
        model.bind("guided_matching_enabled", lambda: self._spec.guided_matching_enabled, self._set_guided_matching)
        model.bind("sift_affine_dsp_enabled", lambda: self._spec.sift_affine_dsp_enabled, self._set_sift_affine_dsp)

        # Dual-fisheye rig constraint & 3D180 stereo controls (issues #12, #18)
        model.bind(
            "dual_fisheye_layout_idx",
            lambda: str(self._spec.dual_fisheye_layout_idx),
            self._set_dual_fisheye_layout_idx,
        )
        model.bind(
            "dual_fisheye_rig_enabled",
            lambda: self._spec.dual_fisheye_rig_enabled,
            self._set_dual_fisheye_rig,
        )
        model.bind(
            "dual_fisheye_baseline_mm_str",
            lambda: f"{self._spec.dual_fisheye_baseline_mm:.0f}",
            self._set_dual_fisheye_baseline_mm,
        )
        model.bind_func("show_dual_fisheye_rig", lambda: self._spec.show_dual_fisheye_rig)
        model.bind_func("show_dual_fisheye_rig_baseline", lambda: self._spec.show_dual_fisheye_rig_baseline)

        # Embedded GPS priors (issue #7)
        model.bind("use_gps_enabled", lambda: self._spec.use_gps_enabled, self._set_use_gps)
        model.bind(
            "gps_max_distance_str",
            lambda: f"{self._spec.gps_max_distance_m:.0f}",
            self._set_gps_max_distance_m,
        )
        model.bind_func("show_gps_options", lambda: self._spec.show_gps_options)
        model.bind_func("gps_file_text", lambda: self._spec.gps_file_text)

        # COLMAP 4.1 controls
        model.bind("feature_type_idx", lambda: str(self._spec.feature_type_idx), self._set_feature_type_idx)
        model.bind("matcher_type_idx", lambda: str(self._spec.matcher_type_idx), self._set_matcher_type_idx)
        model.bind("mapper_idx", lambda: str(self._spec.mapper_idx), self._set_mapper_idx)
        model.bind("ba_solver_idx", lambda: str(self._spec.ba_solver_idx), self._set_ba_solver_idx)
        model.bind_func("show_ba_solver_note", lambda: True)
        model.bind_func("ba_solver_note", lambda: self._spec.ba_solver_note)
        model.bind_func("mapper_note", lambda: self._spec.mapper_note)
        model.bind_func("show_mapper_note", lambda: bool(self._spec.mapper_note))
        model.bind_func("show_mapper_select", lambda: self._spec.show_mapper_select)

        # Sequential overlap (visible when Matcher = Sequential)
        model.bind("sequential_overlap_str", lambda: str(self._spec.sequential_overlap), self._set_sequential_overlap)
        model.bind_func("show_sequential_overlap", lambda: self._spec.show_sequential_overlap)

        # Fisheye circle margin (visible when fisheye + masking enabled)
        model.bind("fisheye_circle_margin_str", lambda: f"{self._spec.fisheye_circle_margin:.0f}", self._set_fisheye_circle_margin)
        model.bind_func("show_fisheye_circle_margin", lambda: self._spec.show_fisheye_circle_margin)

        # SIFT controls (COLMAP Preset dropdown + Advanced disclosure)
        model.bind("sift_preset_idx", lambda: str(self._spec.sift_preset_idx), self._set_sift_preset_idx)
        model.bind("sift_max_features_str", lambda: str(self._spec.sift_max_features), self._set_sift_max_features)
        model.bind("sift_max_image_size_str", lambda: str(self._spec.sift_max_image_size), self._set_sift_max_image_size)
        model.bind_func("show_sift_advanced", lambda: self._spec.sift_advanced_expanded)
        model.bind_func("show_sift_reset", lambda: self._spec.show_sift_reset)
        model.bind_func("sift_preset_label", lambda: self._spec.sift_preset_reset_label)
        model.bind_func("sift_advanced_arrow", lambda: "▼" if self._spec.sift_advanced_expanded else "▶")

        # -- Output --
        model.bind("processing_idx", lambda: str(self._spec.processing_idx), self._set_processing_idx)
        model.bind_func("show_processing_dropdown", lambda: self._spec.show_processing_dropdown)
        model.bind("training_output_idx", lambda: str(self._spec.training_output_idx), self._set_training_output)
        model.bind_func("show_training_output", lambda: self._spec.show_training_output)
        model.bind_func("show_output_mode_note", lambda: self._spec.show_output_mode_note)
        model.bind_func("show_crop_size", lambda: self._spec.show_crop_size)

        # ── Source & projection bindings ──
        model.bind_func("show_projection_choice", lambda: self._spec.show_projection_choice)
        model.bind_func("show_source_menu", lambda: self._spec.show_source_menu)
        model.bind_func("show_source_buttons", lambda: self._spec.show_source_buttons)
        model.bind_func("show_erp_sources", lambda: self._spec.show_erp_sources)
        model.bind_func("show_fisheye_sources", lambda: self._spec.show_fisheye_sources)
        model.bind_event("select_projection_erp", self._on_select_projection_erp)
        model.bind_event("select_projection_fisheye", self._on_select_projection_fisheye)
        model.bind_event("back_to_projection", self._on_back_to_projection)
        model.bind_func("show_image_folder_mode", lambda: self._spec.is_image_folder)
        model.bind_func("show_split_pickers", lambda: self._spec.show_split_pickers)
        model.bind_func("show_single_picker", lambda: self._spec.show_single_picker)
        model.bind_func("show_camera_family_select", lambda: self._spec.show_camera_family_select)
        model.bind_func("show_camera_family_detected", lambda: self._spec.show_camera_family_detected)
        model.bind_func("show_keep_streams", lambda: self._spec.show_keep_streams)
        model.bind("camera_family_idx", lambda: str(self._spec.camera_family_idx), self._set_camera_family)
        model.bind("front_video_path", lambda: self._spec.front_video_path or "(not set)", self._set_front_video_path_noop)
        model.bind("back_video_path", lambda: self._spec.back_video_path or "(not set)", self._set_back_video_path_noop)
        model.bind_func("front_video_path_text", lambda: self._spec.front_video_path or "(not set)")
        model.bind_func("back_video_path_text", lambda: self._spec.back_video_path or "(not set)")
        model.bind_func("camera_family_detected_text", lambda: self._spec.camera_family_detected_text)
        model.bind("keep_streams", lambda: self._spec.keep_streams, self._set_keep_streams)
        model.bind("keep_extracted_data", lambda: self._spec.keep_extracted_data, self._set_keep_extracted_data)
        model.bind("keep_source_images", lambda: self._spec.keep_source_images, self._set_keep_source_images)
        model.bind_func("show_keep_source_images", lambda: self._spec.show_keep_source_images)
        model.bind_func("show_keep_extracted_data", lambda: self._spec.show_keep_extracted_data)
        model.bind_event("select_front_video", self._on_select_front_video)
        model.bind_event("select_back_video", self._on_select_back_video)
        model.bind_event("clear_front_video", self._on_clear_front_video)
        model.bind_event("clear_back_video", self._on_clear_back_video)
        model.bind_event("enter_split_mode", self._on_enter_split_mode)
        # ── Image-folder input mode ──
        model.bind_event("enter_image_folder_mode", self._on_enter_image_folder_mode)
        model.bind_func("lenses_is_dual", lambda: self._spec.fisheye_lenses == "dual")
        model.bind_func("lenses_is_single", lambda: self._spec.fisheye_lenses == "single")
        model.bind_event("set_lenses_dual", self._on_set_lenses_dual)
        model.bind_event("set_lenses_single", self._on_set_lenses_single)
        model.bind_func("folder_mode_is_one", lambda: self._spec.fisheye_folder_mode == "one")
        model.bind_func("folder_mode_is_two", lambda: self._spec.fisheye_folder_mode == "two")
        model.bind_event("set_folder_mode_one", self._on_set_folder_mode_one)
        model.bind_event("set_folder_mode_two", self._on_set_folder_mode_two)
        model.bind_func("show_fisheye_structure", lambda: self._spec.show_fisheye_structure)
        model.bind("mask_source_idx", lambda: str(self._spec.mask_source_idx), self._set_mask_source)
        model.bind_func("show_image_erp_picker", lambda: self._spec.show_image_erp_picker)
        model.bind_func("show_image_fisheye_controls", lambda: self._spec.show_image_fisheye_controls)
        model.bind_func("show_image_fisheye_one", lambda: self._spec.show_image_fisheye_one)
        model.bind_func("show_image_fisheye_two", lambda: self._spec.show_image_fisheye_two)
        model.bind_func("show_image_fisheye_single", lambda: self._spec.show_image_fisheye_single)
        model.bind_func("show_preexisting_mask_option", lambda: self._spec.is_image_folder)
        model.bind_func("show_preexisting_mask_picker", lambda: self._spec.show_preexisting_mask_picker)
        model.bind_func("preexisting_mask_layout_hint", lambda: self._spec.preexisting_mask_layout_hint)
        model.bind_func("image_dir_text", lambda: self._spec.image_dir or "(not set)")
        model.bind_func("fisheye_dir_text", lambda: self._spec.fisheye_dir or "(not set)")
        model.bind_func("front_dir_text", lambda: self._spec.front_dir or "(not set)")
        model.bind_func("back_dir_text", lambda: self._spec.back_dir or "(not set)")
        model.bind_func("preexisting_mask_dir_text", lambda: self._spec.preexisting_mask_dir or "(not set)")
        model.bind_event("select_image_dir", self._on_select_image_dir)
        model.bind_event("clear_image_dir", self._on_clear_image_dir)
        model.bind_event("select_fisheye_dir", self._on_select_fisheye_dir)
        model.bind_event("clear_fisheye_dir", self._on_clear_fisheye_dir)
        model.bind_event("select_front_dir", self._on_select_front_dir)
        model.bind_event("clear_front_dir", self._on_clear_front_dir)
        model.bind_event("select_back_dir", self._on_select_back_dir)
        model.bind_event("clear_back_dir", self._on_clear_back_dir)
        model.bind_event("select_preexisting_mask_dir", self._on_select_preexisting_mask_dir)
        model.bind_event("clear_preexisting_mask_dir", self._on_clear_preexisting_mask_dir)
        model.bind_event("toggle_sift_advanced", self._on_toggle_sift_advanced)
        model.bind_event("reset_sift_to_preset", self._on_reset_sift_to_preset)
        model.bind_func("output_mode_note", lambda: self._spec.output_mode_note)
        model.bind_func("output_path_display", lambda: self._spec.output_path or "(not set)")
        model.bind_func("dataset_summary_text", lambda: self._spec.dataset_summary_text)

        # -- Processing --
        model.bind_func("show_processing", lambda: self._is_processing)
        model.bind_func("show_idle", lambda: not self._is_processing)
        # Post-run summary: visible after a run completes (success or failure)
        # until the user starts another run (which clears _completion_summary).
        model.bind_func(
            "show_completion",
            lambda: not self._is_processing and bool(self._completion_summary),
        )
        model.bind_func("completion_summary_text", lambda: self._completion_summary)
        model.bind_func("completion_report_text", lambda: self._completion_report)
        model.bind_event("clear_completion_report", self._on_clear_completion_report)
        model.bind_func("processing_stage_text", lambda: self._processing_stage)
        model.bind_func("processing_status_text", lambda: self._processing_status)
        model.bind_func("processing_progress_value", lambda: f"{self._processing_progress / 100:.4f}")
        model.bind_func("processing_progress_pct", lambda: f"{self._processing_progress:.1f}%")
        model.bind_func("processing_recent_text", self._get_processing_recent_text)
        model.bind_func("show_error", lambda: bool(self._error_message))
        model.bind_func("error_text", lambda: self._error_message)
        # -- Events --
        model.bind_event("select_video", self._on_select_video)
        model.bind_event("browse_output", self._on_browse_output)
        model.bind_event("run_pipeline", self._on_run_pipeline)
        model.bind_event("run_pipeline_only", self._on_run_pipeline_only)
        model.bind_event("cancel_pipeline", self._on_cancel)
        model.bind_event("toggle_section", self._on_toggle_section)
        # Masking setup events
        model.bind_event("install_masking_deps", self._on_install_default_tier)
        model.bind_event("install_video_tracking", self._on_install_video_tracking)
        # SAM 3 / HuggingFace setup events
        model.bind_event("install_premium_tier", self._on_install_premium_tier)
        model.bind_event("open_hf_signup", self._on_open_hf_signup)
        model.bind_event("open_hf_model", self._on_open_hf_model)
        model.bind_event("open_hf_tokens", self._on_open_hf_tokens)
        model.bind_event("verify_hf_token", self._on_verify_hf_token)
        model.bind_event("check_sam3_setup", self._on_check_sam3_setup)
        model.bind_event("toggle_sam3_token_editor", self._on_toggle_sam3_token_editor)
        model.bind_event("forget_hf_token", self._on_forget_hf_token)
        model.bind_event("set_sam3_hf_help", self._on_set_sam3_hf_help)
        model.bind_event("clear_sam3_hf_help", self._on_clear_sam3_hf_help)
        model.bind_event("browse_sam3_checkpoint", self._on_browse_sam3_checkpoint)
        model.bind_event("clear_sam3_checkpoint", self._on_clear_sam3_checkpoint)
        # GPU extraction opt-in events
        model.bind_event("gpu_primary_action", self._on_gpu_primary_action)
        model.bind_event("gpu_copy_details", self._on_gpu_copy_details)
        model.bind_event("select_gps_file", self._on_select_gps_file)
        model.bind_event("clear_gps_file", self._on_clear_gps_file)
        model.bind_func("show_video_tracking_install",
                         lambda: False)

        self._handle = model.get_handle()

    # ── Lifecycle ─────────────────────────────────────────────

    def on_mount(self, doc):
        self._doc = doc
        self._scrub_fields.mount(doc)
        self._start_setup_probe(auto_enable=True)
        # Set GPU indicator class (cached, won't change at runtime)
        gpu_el = doc.get_element_by_id("gpu-indicator")
        if gpu_el:
            from ..core.sharpest_extractor import SharpestExtractor
            cls = "gpu-ready" if SharpestExtractor._gpu_available() else "gpu-cpu-only"
            gpu_el.set_class(cls, True)

    def on_unmount(self, doc):
        self._scrub_fields.unmount()
        self._doc = None

    def on_update(self, doc):
        if not self._handle:
            return False

        dirty = self._consume_pending_result()
        if self._consume_pending_setup_probe():
            dirty = True
        if self._scrub_fields.sync_all():
            dirty = True

        # Masking setup polling — disabled pending python3.dll fix

        sig = self._ui_signature()
        if sig != self._last_sig:
            self._last_sig = sig
            dirty = True

        if dirty:
            self._handle.dirty_all()

        return dirty

    # ── UI signature for change detection ─────────────────────

    def _ui_signature(self):
        return (
            self._spec.signature(),
            self._hf_token_input,
            self._hf_verify_text,
            self._install_busy,
            self._install_button_text,
            self._gpu_state,
            self._gpu_hw_present,
            self._gpu_probe_done,
            self._gpu_busy,
            self._gpu_progress_text,
            self._gpu_notice_text,
            self._sam3_check_button_text,
            self._sam3_notice_text,
            self._sam3_hf_help_key,
            self._sam3_local_reject,
            self._setup_state.local_checkpoint_path,
            self._setup_state.local_checkpoint_ok,
            (
                self._sam3_setup_report.token_status,
                self._sam3_setup_report.access_status,
                self._sam3_setup_report.runtime_status,
                self._sam3_setup_report.weights_status,
                self._sam3_setup_report.overall_stage,
                self._sam3_setup_report.message,
                self._sam3_setup_report.next_action,
                self._sam3_setup_report.detail,
            ),
            self._is_processing,
            self._processing_stage,
            self._processing_status,
            self._processing_progress,
            tuple(self._processing_log_lines),
            self._error_message,
            self._completion_summary,
            self._completion_report,
        )

    def _append_processing_log(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        if self._processing_log_lines and self._processing_log_lines[-1] == line:
            return
        self._processing_log_lines.append(line)
        if len(self._processing_log_lines) > 14:
            self._processing_log_lines = self._processing_log_lines[-14:]

    # ── Computed text helpers ─────────────────────────────────

    @staticmethod
    def _format_sam3_status(status: str) -> str:
        labels = {
            "missing": "Missing",
            "saved": "Saved",
            "verified": "Verified",
            "invalid": "Invalid",
            "unknown": "Unknown",
            "pending": "Pending Approval",
            "granted": "Granted",
            "network_error": "Network Error",
            "installed": "Installed",
            "broken": "Broken",
            "present": "Present",
            "failed": "Failed",
        }
        return labels.get(status, status.replace("_", " ").title())

    def _get_sam3_intro_text(self) -> str:
        if self._sam3_setup_report.access_status == "granted" or self._setup_state.sam3_ready:
            return "This plugin uses SAM 3 for masking."
        return (
            "This plugin uses SAM 3 for masking. SAM 3 is a gated model that requires "
            "approval before downloading, and setup may require a user token. Download "
            "the weights from HuggingFace or point to a copy already on this PC."
        )

    def _get_sam3_support_text(self) -> str:
        return "The plugin will function without masking enabled."

    def _show_sam3_support_text(self) -> bool:
        return not (
            self._sam3_setup_report.access_status == "granted" or self._setup_state.sam3_ready
        )

    def _get_sam3_status_message(self) -> str:
        if (
            self._setup_state.local_checkpoint_path
            and not self._setup_state.local_checkpoint_ok
        ):
            return ""
        if (
            self._sam3_setup_report.overall_stage == "needs_token"
            and self._sam3_setup_report.token_status == "missing"
        ):
            return ""
        if (
            self._sam3_setup_report.access_status == "granted"
            and self._sam3_setup_report.overall_stage in {"ready_to_install", "needs_weights"}
        ):
            return (
                "SAM 3 access is approved. Click '%s' to add the model."
                % self._get_sam3_install_button_text()
            )
        return self._sam3_setup_report.message

    def _get_sam3_hf_help_text(self) -> str:
        help_text = {
            "signup": "Make a new HuggingFace account.",
            "request": "Apply for access to SAM 3. Approval can take 30 minutes to several hours.",
            "tokens": (
                "Create a new token, select Read for the Token Type, and name it whatever "
                "you like. Input the token below and click Verify Access."
            ),
        }
        if self._sam3_hf_help_key in help_text:
            return help_text[self._sam3_hf_help_key]
        return ""

    def _get_sam3_saved_token_text(self) -> str:
        return "A HuggingFace token is stored locally on this machine."

    def _get_sam3_weights_status_text(self) -> str:
        if (
            self._sam3_setup_report.weights_status == "present"
            and self._sam3_setup_report.access_status != "granted"
        ):
            return "Cached Locally"
        return self._format_sam3_status(self._sam3_setup_report.weights_status)

    def _show_sam3_cached_weights_note(self) -> bool:
        return (
            self._sam3_setup_report.weights_status == "present"
            and self._sam3_setup_report.access_status != "granted"
            and self._setup_state.weights_source == "cache"
        )

    def _get_sam3_cached_weights_note_text(self) -> str:
        return (
            "SAM 3 weights are already cached on this machine, so there is nothing "
            "to download. The plugin will use the copy in your HuggingFace cache."
        )

    @staticmethod
    def _sam3_status_tone(status: str) -> str:
        """Tone bucket for a setup status value: good, bad, or muted."""
        if status in {"verified", "granted", "installed", "present"}:
            return "good"
        if status in {"missing", "invalid", "broken", "failed"}:
            return "bad"
        return "muted"

    def _sam3_local_saved(self) -> bool:
        return bool(self._setup_state.local_checkpoint_path)

    def _sam3_local_stale(self) -> bool:
        return (
            bool(self._setup_state.local_checkpoint_path)
            and not self._setup_state.local_checkpoint_ok
        )

    def _sam3_row_tone(self, status: str, hf_row: bool) -> str:
        """Tone for one status row; HF rows vanish once a local file is saved."""
        if hf_row and self._sam3_local_saved():
            return "hidden"
        return self._sam3_status_tone(status)

    def _get_sam3_weights_from_text(self) -> str:
        source = self._setup_state.weights_source
        if source == "local":
            return "Your file"
        if source == "cache":
            return "HuggingFace cache"
        return ""

    def _get_sam3_download_destination_text(self) -> str:
        try:
            from huggingface_hub import constants as hf_constants
            return "The weights will be saved to %s." % hf_constants.HF_HUB_CACHE
        except Exception:
            return ""

    def _show_sam3_download_destination(self) -> bool:
        if self._sam3_local_saved():
            return False
        if not self._get_sam3_download_destination_text():
            return False
        return self._sam3_setup_report.overall_stage in {
            "ready_to_install",
            "needs_weights",
        }

    def _get_sam3_install_button_text(self) -> str:
        if self._install_busy:
            return self._install_button_text
        stage = self._sam3_setup_report.overall_stage
        if stage == "needs_weights":
            return "Download Weights"
        if stage == "error":
            return "Retry Install"
        return "Install SAM 3"

    def _get_sam3_install_disabled(self) -> bool:
        if self._install_busy:
            return True
        return self._sam3_setup_report.overall_stage not in {
            "ready_to_install",
            "needs_weights",
            "error",
        }

    def _show_sam3_install_button(self) -> bool:
        if (
            self._setup_state.local_checkpoint_path
            and not self._setup_state.local_checkpoint_ok
        ):
            return False
        return self._sam3_setup_report.overall_stage in {
            "ready_to_install",
            "needs_weights",
            "error",
        }

    def _show_sam3_check_button(self) -> bool:
        return (
            self._sam3_setup_report.token_status == "invalid"
            or self._sam3_setup_report.access_status in {"pending", "network_error"}
            or self._sam3_setup_report.runtime_status in {"installed", "broken"}
        )

    def _show_sam3_hf_heading(self) -> bool:
        return self._show_sam3_external_actions() or self._show_sam3_token_actions()

    def _show_sam3_hf_inline_actions(self) -> bool:
        return self._show_sam3_token_actions() and not self._show_sam3_external_actions()

    def _show_sam3_external_actions(self) -> bool:
        return (
            self._show_sam3_signup_button()
            or self._show_sam3_request_access_button()
            or self._show_sam3_tokens_button()
        )

    def _show_sam3_signup_button(self) -> bool:
        return (
            self._show_sam3_token_editor()
            and not self._setup_state.has_token
            and self._sam3_setup_report.access_status != "granted"
        )

    def _show_sam3_request_access_button(self) -> bool:
        return (
            self._show_sam3_token_editor()
            and self._sam3_setup_report.access_status != "granted"
        )

    def _show_sam3_tokens_button(self) -> bool:
        return self._show_sam3_token_editor()

    def _show_sam3_local_actions(self) -> bool:
        return (
            self._show_sam3_token_actions()
            or self._show_sam3_token_editor()
            or self._show_sam3_check_button()
            or self._show_sam3_install_button()
        )

    def _show_sam3_saved_token_notice(self) -> bool:
        return False

    def _show_sam3_token_editor(self) -> bool:
        return (
            self._sam3_edit_token
            or not self._setup_state.has_token
            or self._sam3_setup_report.token_status in {"missing", "invalid"}
        )

    def _show_sam3_status_message(self) -> bool:
        return bool(self._get_sam3_status_message())

    def _show_sam3_token_actions(self) -> bool:
        return self._setup_state.has_token or self._sam3_edit_token

    def _show_sam3_token_actions_row(self) -> bool:
        return self._show_sam3_token_actions() and not self._show_sam3_hf_inline_actions()

    def _show_hf_verify_text(self) -> bool:
        if not self._hf_verify_text:
            return False
        # Hide only the pristine needs-token prompt (the UI around it already
        # says this); compare against the report's own message so visibility
        # never depends on the exact prose in setup_checks.
        return not (
            self._sam3_setup_report.overall_stage == "needs_token"
            and self._sam3_setup_report.token_status == "missing"
            and self._hf_verify_text == self._sam3_setup_report.message
        )

    def _show_sam3_token_editor_message(self) -> bool:
        return self._show_sam3_token_editor() and self._show_hf_verify_text()

    def _get_sam3_change_token_button_text(self) -> str:
        if self._sam3_edit_token:
            return "Cancel Token Change"
        return "Change Token"

    def _get_gpu_indicator_text(self) -> str:
        from ..core.sharpest_extractor import SharpestExtractor
        if SharpestExtractor._gpu_available():
            return "GPU"
        return "CPU"

    def _get_processing_recent_text(self) -> str:
        """Return a compact recent-activity view for the live processing card."""
        lines = [
            line for line in self._processing_log_lines
            if line
            and line != self._processing_stage
            and line != self._processing_status
        ]
        if not lines:
            return "Waiting for pipeline updates..."
        return "\n".join(lines[-6:])

    def _get_matcher_and_tier(self) -> tuple[str, str]:
        return self._spec.colmap_matcher, self._spec.match_budget_tier

    def _resolve_import_target(self, dataset_path: str) -> tuple[str, str]:
        """Normalize a finished dataset path for LichtFeld's import flow.

        LichtFeld's own retained import panel first runs ``detect_dataset_info``
        and then imports the detected dataset base path with an output folder at
        ``base_path/output``. Mirroring that here avoids relying on the raw
        pipeline return path and keeps Process & Import aligned with the app's
        normal dataset workflow.
        """
        info = lf.detect_dataset_info(dataset_path)
        if not info:
            raise RuntimeError(f"Could not detect dataset info for: {dataset_path}")

        base_path = str(info.base_path).strip()
        images_path = str(info.images_path).strip()
        sparse_path = str(info.sparse_path).strip()

        if not base_path:
            raise RuntimeError(f"Dataset base path is empty for: {dataset_path}")
        if not images_path:
            raise RuntimeError(f"Dataset images path is missing for: {dataset_path}")
        if not sparse_path:
            raise RuntimeError(f"Dataset sparse path is missing for: {dataset_path}")

        output_path = str(Path(base_path) / "output")
        return base_path, output_path

    def _resolve_erp_import_target(self, transforms_path: str) -> tuple[str, str]:
        """Resolve a transforms.json-based dataset import target.

        Used for ERP native (camera_model=EQUIRECTANGULAR) output, which
        produces transforms.json at the dataset root. Fisheye native is
        imported by DIRECTORY instead (see _resolve_transforms_directory_import_target)
        because its front/back masks collide under BlenderLoader's
        bare-filename matching; see the call site in the import block.

        Passes the transforms.json file path directly (not the directory)
        so LFS's BlenderLoader picks it up instead of ColmapLoader. When
        the directory is passed and sparse/ also exists, ColmapLoader wins
        (registered first) and loads pinhole crop cameras instead of
        the ERP cameras declared in transforms.json.
        """
        transforms_file = Path(transforms_path)
        if transforms_file.suffix.lower() != ".json":
            raise RuntimeError(f"Dataset path must be a transforms.json file: {transforms_path}")
        if not transforms_file.is_file():
            raise RuntimeError(f"transforms.json not found: {transforms_path}")
        dataset_dir = transforms_file.parent
        output_path = str(dataset_dir / "output")
        return str(transforms_file), output_path

    def _resolve_transforms_directory_import_target(self, dataset_path: str) -> tuple[str, str]:
        """Resolve a transforms dataset that must retain its directory as base."""
        dataset_dir = Path(dataset_path)
        if dataset_dir.suffix.lower() == ".json":
            dataset_dir = dataset_dir.parent
        transforms_file = dataset_dir / "transforms.json"
        if not transforms_file.is_file():
            raise RuntimeError(f"transforms.json not found: {transforms_file}")
        output_path = str(dataset_dir / "output")
        return str(dataset_dir), output_path

    def _build_stage_timing_lines(
        self,
        stage_names: dict[str, str],
        timing_dict: dict[str, dict],
        total: float,
    ) -> tuple[list[str], list[str]]:
        parts: list[str] = []
        lines: list[str] = []

        for key, entry in timing_dict.items():
            label = stage_names.get(key, key)
            elapsed = entry["elapsed_sec"]
            pct = (elapsed / total * 100) if total > 0 else 0
            rate_str = ""
            if "rate_per_sec" in entry:
                rate_str = f" | {entry['rate_per_sec']:.1f} items/sec"
            parts.append(f"{label} {elapsed:.1f}s")
            lines.append(f"{label:<16s} {elapsed:7.1f}s  ({pct:4.0f}%){rate_str}")

            for sub, sub_elapsed in entry.get("substeps", {}).items():
                sub_pct = (sub_elapsed / elapsed * 100) if elapsed > 0 else 0
                lines.append(f"  {sub:<14s} {sub_elapsed:7.1f}s  ({sub_pct:4.0f}%)")

        lines.append(f"{'TOTAL':<16s} {total:7.1f}s")
        return parts, lines

    def _count_output_images(self, directory: Path) -> int:
        if not directory.is_dir():
            return 0
        return sum(
            1
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )

    def _load_mask_diagnostics_summary(self, path: str) -> dict | None:
        """Best-effort load of a mask diagnostics summary for reporting."""
        doc = load_mask_diagnostics_document(path)
        return get_mask_diagnostics_summary(doc)

    def _append_mask_diagnostics_lines(self, lines: list[str], path: str) -> dict | None:
        """Append human-readable masking diagnostics lines to a report."""
        if not path:
            return None

        lines.append(f"Mask diagnostics: {path}")
        doc = load_mask_diagnostics_document(path)
        if not doc:
            lines.append("  Mask diagnostics summary: unavailable")
            return None

        for line in format_mask_diagnostics_overview(doc):
            lines.append(f"  {line}")

        return get_mask_diagnostics_summary(doc)

    def _build_failure_report(
        self,
        result: PipelineResult,
        stage_names: dict[str, str],
        timing_dict: dict[str, dict],
        total: float,
    ) -> tuple[str, str]:
        parts, lines = self._build_stage_timing_lines(stage_names, timing_dict, total)
        matcher, tier = self._get_matcher_and_tier()
        lines.append(f"Matcher: {matcher}")
        lines.append(f"Match limit: {tier}")
        lines.append(f"Max. matches: {self._spec.colmap_max_num_matches:,} per pair")
        if result.preset_signature:
            lines.append(f"Preset geometry: {result.preset_signature}")
        if result.mask_backend_name:
            lines.append(f"Mask backend: {result.mask_backend_name}")
        if result.video_backend_name:
            suffix = " (fallback used)" if result.used_fallback_video_backend else ""
            lines.append(f"Video backend: {result.video_backend_name}{suffix}")
        if result.video_backend_error:
            lines.append(f"Video backend error: {result.video_backend_error}")
        if result.mask_diagnostics_path:
            self._append_mask_diagnostics_lines(lines, result.mask_diagnostics_path)

        output_root = Path(self._spec.output_path) if self._spec.output_path else None
        if output_root:
            source_frames = self._count_output_images(output_root / "extracted" / "frames")
            output_images = self._count_output_images(output_root / "images")
            if source_frames > 0:
                lines.append(f"Frames extracted: {source_frames}")
            if output_images > 0:
                lines.append(f"Images written: {output_images}")
            lines.append(f"Output path: {output_root}")
            log_path = output_root / "metadata" / "colmap_debug.log"
            if not log_path.is_file():
                log_path = output_root / "colmap_debug.log"
            if log_path.is_file():
                lines.append(f"COLMAP log: {log_path}")

        error_text = result.error or "Pipeline failed"
        lines.append(f"Error: {error_text}")

        summary = f"Failed after {total:.1f}s - {error_text}"
        if parts:
            summary += f" ({', '.join(parts)})"
        return summary, "\n".join(lines)

    def _build_minimal_failure_report(
        self,
        result: PipelineResult,
        total: float,
        report_error: str = "",
    ) -> tuple[str, str]:
        error_text = result.error or "Pipeline failed"
        lines = [
            f"TOTAL            {total:7.1f}s",
        ]

        matcher, tier = self._get_matcher_and_tier()
        lines.append(f"Matcher: {matcher}")
        lines.append(f"Match limit: {tier}")
        lines.append(f"Max. matches: {self._spec.colmap_max_num_matches:,} per pair")
        if result.preset_signature:
            lines.append(f"Preset geometry: {result.preset_signature}")
        if result.mask_diagnostics_path:
            self._append_mask_diagnostics_lines(lines, result.mask_diagnostics_path)

        output_root = Path(self._spec.output_path) if self._spec.output_path else None
        if output_root:
            try:
                source_frames = self._count_output_images(output_root / "extracted" / "frames")
                output_images = self._count_output_images(output_root / "images")
                if source_frames > 0:
                    lines.append(f"Frames extracted: {source_frames}")
                if output_images > 0:
                    lines.append(f"Images written: {output_images}")
                lines.append(f"Output path: {output_root}")
                log_path = output_root / "colmap_debug.log"
                if log_path.is_file():
                    lines.append(f"COLMAP log: {log_path}")
            except Exception as exc:
                lines.append(f"Diagnostics scan failed: {exc}")

        lines.append(f"Error: {error_text}")
        if report_error:
            lines.append(f"Report generation error: {report_error}")

        summary = f"Failed after {total:.1f}s - {error_text}"
        return summary, "\n".join(lines)

    def _write_failure_timing_json(
        self,
        result: PipelineResult,
        total: float,
        timing_dict: dict[str, dict],
        matcher: str,
        tier: str,
        report_error: str = "",
    ) -> None:
        if not self._spec.output_path:
            return

        metadata_dir = Path(self._spec.output_path) / "metadata"
        metadata_dir.mkdir(exist_ok=True)
        timing_path = metadata_dir / "timing.json"
        mask_diagnostics_summary = self._load_mask_diagnostics_summary(
            result.mask_diagnostics_path
        )
        timing_output = {
            "success": False,
            "total_sec": round(total, 3),
            "stages": timing_dict,
            "result": {
                "source_frames": result.num_source_frames,
                "output_images": result.num_output_images,
                "aligned_cameras": result.num_aligned_cameras,
                "matcher": matcher,
                "match_budget_tier": tier,
                "max_num_matches": self._spec.colmap_max_num_matches,
                "preset_geometry": result.preset_signature,
                "views_per_frame": result.views_per_frame,
                "registered_frames": result.num_registered_frames,
                "complete_rig_frames": result.num_complete_frames,
                "partial_rig_frames": result.num_partial_frames,
                "dropped_rig_frames": max(
                    result.num_source_frames - result.num_registered_frames, 0
                ),
                "registered_images_by_view": result.registered_images_by_view,
                "expected_images_by_view": result.expected_images_by_view,
                "partial_frame_examples": result.partial_frame_examples,
                "dropped_frame_examples": result.dropped_frame_examples,
                "mask_backend": result.mask_backend_name,
                "mask_diagnostics_path": result.mask_diagnostics_path,
                "mask_diagnostics_summary": mask_diagnostics_summary,
                "video_backend": result.video_backend_name,
                "used_fallback_video_backend": result.used_fallback_video_backend,
                "video_backend_error": result.video_backend_error,
                "error": self._error_message,
            },
        }
        if report_error:
            timing_output["report_error"] = report_error
        timing_path.write_text(json.dumps(timing_output, indent=2))

    def _build_completion_report(
        self,
        result: PipelineResult,
        stage_names: dict[str, str],
        timing_dict: dict[str, dict],
        total: float,
    ) -> tuple[str, str]:
        parts, lines = self._build_stage_timing_lines(stage_names, timing_dict, total)
        matcher, tier = self._get_matcher_and_tier()
        lines.append(f"Matcher: {matcher}")
        lines.append(f"Match limit: {tier}")
        lines.append(f"Max. matches: {self._spec.colmap_max_num_matches:,} per pair")
        if result.preset_signature:
            lines.append(f"Preset geometry: {result.preset_signature}")
        if result.mask_backend_name:
            lines.append(f"Mask backend: {result.mask_backend_name}")
        if result.video_backend_name:
            suffix = " (fallback used)" if result.used_fallback_video_backend else ""
            lines.append(f"Video backend: {result.video_backend_name}{suffix}")
        if result.video_backend_error:
            lines.append(f"Video backend error: {result.video_backend_error}")
        if result.mask_diagnostics_path:
            self._append_mask_diagnostics_lines(lines, result.mask_diagnostics_path)

        if result.views_per_frame > 0:
            dropped_frames = max(result.num_source_frames - result.num_registered_frames, 0)
            # Image-folder runs read frames the user supplied; nothing is
            # extracted from a video, so don't report them as such.
            frames_label = (
                "Frames read" if self._spec.is_image_folder else "Frames extracted"
            )
            lines.append(f"{frames_label}: {result.num_source_frames}")
            lines.append(f"Views per frame: {result.views_per_frame}")
            lines.append(f"Images written: {result.num_output_images}")
            lines.append(
                f"Registered frames: {result.num_registered_frames}/{result.num_source_frames}"
            )
            # "rig" only describes multi-view frames; single-view runs
            # (single-lens fisheye, ERP native) have no rig to speak of.
            rig_label = "rig frames" if result.views_per_frame > 1 else "frames"
            lines.append(f"Complete {rig_label}: {result.num_complete_frames}")
            lines.append(f"Dropped {rig_label}: {dropped_frames}")
            if result.dropped_frame_examples:
                lines.append(
                    f"Dropped examples: {', '.join(result.dropped_frame_examples)}"
                )
            if result.num_partial_frames > 0:
                lines.append(f"Partial {rig_label}: {result.num_partial_frames}")
                if result.partial_frame_examples:
                    lines.append(
                        f"Examples: {', '.join(result.partial_frame_examples)}"
                    )
            lines.append(f"Registered images: {result.num_aligned_cameras}")
            if result.expected_images_by_view:
                lines.append("Per-view registration:")
                for view_name, expected in result.expected_images_by_view.items():
                    registered = result.registered_images_by_view.get(view_name, 0)
                    lines.append(f"  {view_name:<14s} {registered:>3d}/{expected:<3d}")
        else:
            lines.append(
                f"Frames: {result.num_source_frames} -> Images: "
                f"{result.num_output_images} -> Aligned: {result.num_aligned_cameras}"
            )

        if result.gpu_extraction:
            lines.append("Extraction: GPU (NVDEC + CUDA scoring)")
        lines.append(f"Output path:\n{result.dataset_path}")

        summary = f"Completed in {total:.1f}s - {', '.join(parts)}"
        return summary, "\n".join(lines)

    # ── Setters (thin RmlUI adapter delegating to self._spec) ─

    def _set_extract_fps(self, val):
        self._spec.set_extract_fps(val)

    def _set_extract_sharpness(self, val):
        self._spec.set_extract_sharpness(val)

    def _set_blur_metric(self, val):
        self._spec.set_blur_metric(val)

    def _set_extract_all_frames(self, val):
        self._spec.set_extract_all_frames(val)

    def _set_jpeg_quality(self, val):
        self._spec.set_jpeg_quality(val)

    def _set_enable_masking(self, val):
        self._spec.set_enable_masking(val)

    def _set_mask_prompts(self, val):
        self._spec.set_mask_prompts(val)

    def _selected_masking_ready(self) -> bool:
        return self._setup_state.sam3_ready

    def _refresh_masking_availability(self, *, auto_enable: bool = False) -> None:
        self._spec.set_masking_available(
            self._selected_masking_ready(), auto_enable=auto_enable
        )

    def _start_setup_probe(self, *, auto_enable: bool = False) -> None:
        if self._setup_probe_started:
            return
        self._setup_probe_started = True

        def _probe():
            try:
                state = check_masking_setup()
                report = check_sam3_setup(setup_state=state)
                with self._setup_probe_lock:
                    self._setup_probe_pending = (state, report, auto_enable)
            except Exception:
                logger.exception("Initial SAM 3 setup probe failed")
            try:
                # GPU extraction opt-in state. detect_runtime_state() also
                # persists active -> reverted when the installed cv2 is no
                # longer the CUDA build (Task 3.2 wiring). Cheap + cv2-free.
                from ..core import gpu_extraction_install as _gpu

                self._gpu_state = _gpu.detect_runtime_state()
                self._gpu_error_detail = _gpu.get_state().get("detail", "")
                self._gpu_hw_present = _gpu.gpu_hardware_present()
                self._gpu_probe_done = True
            except Exception:
                logger.exception("GPU extraction state probe failed")
            finally:
                self._request_ui_update()

        threading.Thread(target=_probe, daemon=True).start()

    def _consume_pending_setup_probe(self) -> bool:
        with self._setup_probe_lock:
            pending = self._setup_probe_pending
            self._setup_probe_pending = None

        if pending is None:
            return False

        state, report, auto_enable = pending
        self._setup_state = state
        self._sam3_setup_report = report
        self._hf_verify_text = report.message
        self._hf_verify_ok = report.access_status == "granted"
        self._refresh_masking_availability(auto_enable=auto_enable)
        return True

    def _sync_setup_state(
        self,
        *,
        force_access_check: bool = False,
        auto_enable: bool = False,
    ) -> None:
        state = check_masking_setup()
        self._setup_state = state
        self._sam3_setup_report = check_sam3_setup(
            setup_state=state,
            force_access_check=force_access_check,
        )
        self._hf_verify_text = self._sam3_setup_report.message
        self._hf_verify_ok = self._sam3_setup_report.access_status == "granted"
        if not self._setup_state.has_token:
            self._sam3_edit_token = False
        self._refresh_masking_availability(auto_enable=auto_enable)

    def _set_hf_token_input(self, val):
        self._hf_token_input = str(val)

    # ── Masking setup event handlers ─────────────────────────

    def _on_open_hf_signup(self, handle, event, args):
        del handle, event, args
        import webbrowser
        webbrowser.open("https://huggingface.co/join")

    def _on_open_hf_model(self, handle, event, args):
        del handle, event, args
        import webbrowser
        webbrowser.open("https://huggingface.co/facebook/sam3")

    def _on_open_hf_tokens(self, handle, event, args):
        del handle, event, args
        import webbrowser
        webbrowser.open("https://huggingface.co/settings/tokens")

    def _on_set_sam3_hf_help(self, handle, event, args):
        del handle, event
        key = str(args[0]) if args else ""
        if key == self._sam3_hf_help_key:
            return
        self._sam3_hf_help_key = key
        if self._handle:
            self._handle.dirty_all()

    def _on_clear_sam3_hf_help(self, handle, event, args):
        del handle, event, args
        if not self._sam3_hf_help_key:
            return
        self._sam3_hf_help_key = ""
        if self._handle:
            self._handle.dirty_all()

    def _on_verify_hf_token(self, handle, event, args):
        del handle, event, args
        if self._install_busy:
            return
        self._sam3_notice_text = ""
        token = self._hf_token_input.strip()
        if not token:
            self._sam3_setup_report = verify_hf_token_detailed("")
            self._hf_verify_text = self._sam3_setup_report.message
            self._hf_verify_ok = False
            if self._handle:
                self._handle.dirty_all()
            return
        self._install_busy = True
        self._sam3_check_button_text = "Verifying..."
        self._hf_verify_text = "Verifying HuggingFace access..."
        if self._handle:
            self._handle.dirty_all()

        def _verify():
            report = verify_hf_token_detailed(token)
            self._hf_token_input = ""
            self._setup_state = check_masking_setup()
            self._sam3_setup_report = report
            self._hf_verify_text = report.message
            self._hf_verify_ok = report.access_status == "granted"
            self._sam3_edit_token = report.access_status != "granted"
            self._refresh_masking_availability()
            self._install_busy = False
            self._sam3_check_button_text = "Re-check Setup"
            if self._handle:
                self._handle.dirty_all()

        threading.Thread(target=_verify, daemon=True).start()

    def _on_check_sam3_setup(self, handle, event, args):
        del handle, event, args
        if self._install_busy:
            return
        self._sam3_notice_text = ""
        self._install_busy = True
        self._sam3_check_button_text = "Checking..."
        if self._handle:
            self._handle.dirty_all()

        def _check():
            state = check_masking_setup()
            report = check_sam3_setup(
                setup_state=state,
                force_access_check=True,
            )
            self._setup_state = state
            self._sam3_setup_report = report
            self._hf_verify_text = report.message
            self._hf_verify_ok = report.access_status == "granted"
            self._refresh_masking_availability()
            self._install_busy = False
            self._sam3_check_button_text = "Re-check Setup"
            if self._handle:
                self._handle.dirty_all()

        threading.Thread(target=_check, daemon=True).start()

    def _on_browse_sam3_checkpoint(self, handle, event, args):
        del handle, event, args
        if self._install_busy:
            return
        try:
            path = _open_file_via_win32(
                "Select SAM 3 Weights",
                [("SAM 3 weights", "*.pt"), ("All files", "*.*")],
            )
        except OSError:
            logger.warning("SAM 3 weights browse requires Windows")
            return
        if not path:
            return  # dialog cancelled: change nothing
        ok, msg = set_local_checkpoint(path)
        if not ok:
            self._sam3_local_reject = msg
            return
        self._sam3_local_reject = ""
        self._setup_state = check_masking_setup()
        self._sam3_setup_report = check_sam3_setup(setup_state=self._setup_state)
        self._refresh_masking_availability()

    def _on_clear_sam3_checkpoint(self, handle, event, args):
        del handle, event, args
        if self._install_busy:
            return
        clear_local_checkpoint()
        self._sam3_local_reject = ""
        self._setup_state = check_masking_setup()
        self._sam3_setup_report = check_sam3_setup(setup_state=self._setup_state)
        self._refresh_masking_availability()

    def _on_toggle_sam3_token_editor(self, handle, event, args):
        del handle, event, args
        if self._install_busy:
            return
        self._sam3_edit_token = not self._sam3_edit_token
        if not self._sam3_edit_token:
            self._hf_token_input = ""
            self._hf_verify_text = self._sam3_setup_report.message
        self._sam3_notice_text = ""
        if self._handle:
            self._handle.dirty_all()

    def _on_forget_hf_token(self, handle, event, args):
        del handle, event, args
        if self._install_busy:
            return
        self._install_busy = True
        self._hf_verify_text = "Removing saved HuggingFace token..."
        if self._handle:
            self._handle.dirty_all()

        def _forget():
            ok = forget_hf_token()
            self._install_busy = False
            if ok:
                self._hf_token_input = ""
                self._sam3_edit_token = True
                self._sam3_check_button_text = "Check Setup"
                self._sync_setup_state()
                self._sam3_notice_text = "Saved HuggingFace token removed."
                if self._sam3_setup_report.weights_status == "present":
                    self._sam3_notice_text += " Cached SAM 3 files were kept on this machine."
                self._hf_verify_text = self._sam3_setup_report.message
                self._hf_verify_ok = False
            else:
                self._hf_verify_text = "Could not remove the saved HuggingFace token."
            if self._handle:
                self._handle.dirty_all()

        threading.Thread(target=_forget, daemon=True).start()

    def _on_install_default_tier(self, handle, event, args):
        del handle, event, args
        if self._install_busy:
            return
        self._install_busy = True
        self._install_button_text = "Repairing Default Masking..."
        if self._handle:
            self._handle.dirty_all()

        def _install():
            def _progress(msg):
                self._install_button_text = msg
                if self._handle:
                    self._handle.dirty_all()

            ok = install_default_tier(on_output=_progress)
            self._install_busy = False
            self._sync_setup_state(auto_enable=ok)
            if ok:
                self._install_button_text = "Default Masking Repaired"
            else:
                self._install_button_text = "Repair failed — retry"
                self._spec.set_enable_masking(False)
            if self._handle:
                self._handle.dirty_all()

        threading.Thread(target=_install, daemon=True).start()

    def _on_install_video_tracking(self, handle, event, args):
        del handle, event, args
        if self._install_busy:
            return
        self._install_busy = True
        self._install_button_text = "Repairing SAM v2 runtime..."
        if self._handle:
            self._handle.dirty_all()

        def _install():
            def _progress(msg):
                self._install_button_text = msg
                if self._handle:
                    self._handle.dirty_all()

            ok = install_video_tracking(on_output=_progress)
            self._install_busy = False
            self._sync_setup_state(auto_enable=ok)
            if ok:
                self._install_button_text = "SAM v2 runtime repaired"
            else:
                self._install_button_text = "Repair failed — retry"
                self._spec.set_enable_masking(False)
            if self._handle:
                self._handle.dirty_all()

        threading.Thread(target=_install, daemon=True).start()

    def _on_install_premium_tier(self, handle, event, args):
        del handle, event, args
        if self._install_busy:
            return
        self._sam3_notice_text = ""
        self._install_busy = True
        self._install_button_text = "Installing SAM 3..."
        if self._handle:
            self._handle.dirty_all()

        def _install():
            last_progress = ""

            def _progress(msg):
                nonlocal last_progress
                last_progress = msg
                self._install_button_text = msg
                if self._handle:
                    self._handle.dirty_all()

            ok = install_premium_tier(on_output=_progress)
            self._install_busy = False
            state = check_masking_setup()
            self._setup_state = state
            if ok:
                self._sam3_setup_report = check_sam3_setup(setup_state=state)
                self._hf_verify_text = self._sam3_setup_report.message
                self._hf_verify_ok = self._sam3_setup_report.access_status == "granted"
                self._refresh_masking_availability(auto_enable=True)
                self._install_button_text = "SAM 3 installed"
            else:
                if state.has_sam3:
                    # Runtime installed OK; only the weights download failed.
                    # Keep stage accurate ("needs_weights") so button shows
                    # "Download Weights" and users can retry cleanly.
                    self._sam3_setup_report = check_sam3_setup(setup_state=state)
                    self._sam3_notice_text = (
                        last_progress or "SAM 3 weight download failed. Check your connection and try again."
                    )
                    self._hf_verify_text = self._sam3_setup_report.message
                    self._hf_verify_ok = False
                    self._refresh_masking_availability()
                else:
                    self._sam3_setup_report = make_sam3_install_failure_report(
                        last_progress or "SAM 3 install appears incomplete.",
                        setup_state=state,
                    )
                    self._hf_verify_text = self._sam3_setup_report.message
                    self._hf_verify_ok = False
                    self._refresh_masking_availability()
                    self._spec.set_enable_masking(False)
                self._install_button_text = "Retry Install"
            self._sam3_check_button_text = "Re-check Setup"
            if self._handle:
                self._handle.dirty_all()

        threading.Thread(target=_install, daemon=True).start()

    # ── GPU extraction opt-in ─────────────────────────────────

    _GPU_DOWNLOAD_LABEL = "Enable GPU Extraction (~1.2 GB download)"

    def _show_gpu_row(self) -> bool:
        if not self._gpu_probe_done:
            return False
        if self._gpu_state == "active":
            return False  # the "GPU" indicator conveys it; no row needed
        if self._gpu_state == "disabled":
            return self._gpu_hw_present  # offer only to NVIDIA machines
        return True  # enable_staged / error / reverted

    def _get_gpu_row_text(self) -> str:
        if self._gpu_busy:
            return self._gpu_progress_text
        state = self._gpu_state
        if state == "enable_staged":
            return "Restart LichtFeld Studio to activate GPU extraction."
        if state == "error":
            detail = self._gpu_error_detail
            if "WinError 5" in detail or "Access is denied" in detail:
                return ("Another program is using the graphics files. "
                        "Click Retry, then restart LichtFeld Studio.")
            return "GPU setup failed: %s" % detail
        if state == "reverted":
            return "GPU extraction was turned off."
        # disabled: the Enable button is the prompt (no explanatory text).
        return ""

    def _get_gpu_row_button_text(self) -> str:
        return {
            "disabled": self._GPU_DOWNLOAD_LABEL,
            "enable_staged": "Cancel",
            "error": "Retry",
            "reverted": "Re-enable",
        }.get(self._gpu_state, "")

    def _show_gpu_row_button(self) -> bool:
        return bool(self._get_gpu_row_button_text())

    def _show_gpu_copy_details(self) -> bool:
        return self._gpu_state == "error" and not self._gpu_busy

    def _on_gpu_primary_action(self, handle, event, args):
        del handle, event, args
        if self._gpu_busy:
            return
        state = self._gpu_state
        if state == "enable_staged":
            # Cancel: delete staging, return to disabled. A mis-click never
            # forces a restart.
            from ..core import gpu_extraction_install as gpu

            self._gpu_state = gpu.cancel_staged()
            if self._handle:
                self._handle.dirty_all()
        elif state in ("disabled", "error", "reverted"):
            # Enable / Retry / Re-enable: stage_enable is cache-cheap on a
            # retry (no re-download). The button itself is the prompt.
            self._start_gpu_enable()

    def _start_gpu_enable(self) -> None:
        if self._gpu_busy:
            return
        self._gpu_busy = True
        self._gpu_notice_text = ""
        self._gpu_progress_text = "Starting download..."
        if self._handle:
            self._handle.dirty_all()

        def _work():
            from ..core import gpu_extraction_install as gpu

            last = ""

            def _progress(msg):
                nonlocal last
                last = msg
                self._gpu_progress_text = msg
                self._request_ui_update()

            ok = gpu.stage_enable(on_output=_progress)
            state = gpu.get_state()
            self._gpu_state = state["state"]
            self._gpu_error_detail = state.get("detail", "")
            if not ok:
                # stage_enable leaves state untouched on failure; keep the
                # failure line visible next to the Enable button.
                self._gpu_notice_text = last or "GPU setup failed."
            self._gpu_busy = False
            self._request_ui_update()

        threading.Thread(target=_work, daemon=True).start()

    def _on_gpu_copy_details(self, handle, event, args):
        del handle, event, args
        try:
            from ..core import gpu_extraction_install as gpu

            text = gpu.diagnostics_text()
            import subprocess

            subprocess.run(["clip"], input=text, text=True, check=False)
        except OSError:
            logger.exception("Copying GPU diagnostics failed")

    def _dirty(self) -> None:
        if self._handle:
            self._handle.dirty_all()

    def _set_preset(self, val):
        self._spec.set_preset_idx(val)

    def _set_output_size_idx(self, val):
        self._spec.set_output_size_idx(val)

    def _set_colmap_matcher(self, val):
        self._spec.set_colmap_matcher_idx(val)

    def _set_match_budget_idx(self, val):
        self._spec.set_match_budget_idx(val)

    def _set_colmap_max_matches(self, val):
        self._spec.set_colmap_max_matches(val)

    # ── SIFT controls ─────────────────────────────────────────

    def _set_sift_preset_idx(self, val):
        if self._spec.set_sift_preset_idx(val):
            self._dirty()

    def _set_sift_max_features(self, val):
        if self._spec.set_sift_max_features(val):
            self._dirty()

    def _set_sift_max_image_size(self, val):
        if self._spec.set_sift_max_image_size(val):
            self._dirty()

    def _on_toggle_sift_advanced(self, handle, event, args):
        del handle, event, args
        self._spec.toggle_sift_advanced()
        self._dirty()

    def _on_reset_sift_to_preset(self, handle, event, args):
        del handle, event, args
        self._spec.reset_sift_to_preset()
        self._dirty()

    # ── COLMAP 4.1 controls ──────────────────────────────────

    def _set_feature_type_idx(self, val):
        if self._spec.set_feature_type_idx(val):
            self._dirty()

    def _set_matcher_type_idx(self, val):
        self._spec.set_matcher_type_idx(val)

    def _set_mapper_idx(self, val):
        self._spec.set_mapper_idx(val)

    def _set_ba_solver_idx(self, val):
        self._spec.set_ba_solver_idx(val)

    def _set_loop_closure(self, val):
        self._spec.set_loop_closure(val)
        self._dirty()

    def _set_guided_matching(self, val):
        self._spec.set_guided_matching(val)
        self._dirty()

    def _set_sift_affine_dsp(self, val):
        self._spec.set_sift_affine_dsp(val)
        self._dirty()

    def _set_dual_fisheye_rig(self, val):
        self._spec.set_dual_fisheye_rig(val)
        self._dirty()

    def _set_dual_fisheye_baseline_mm(self, val):
        self._spec.set_dual_fisheye_baseline_mm(val)
        self._dirty()

    def _set_dual_fisheye_layout_idx(self, val):
        self._spec.set_dual_fisheye_layout_idx(val)
        self._dirty()

    def _set_use_gps(self, val):
        self._spec.set_use_gps(val)
        self._dirty()

    def _set_gps_max_distance_m(self, val):
        self._spec.set_gps_max_distance_m(val)
        self._dirty()

    def _on_select_gps_file(self, handle, event, args):
        del handle, event, args
        path = ""
        if os.name == "nt":
            path = _open_file_via_win32(
                "Select GPS Sidecar File",
                [
                    ("GPS files (*.gpx, *.srt, *.csv)", "*.gpx;*.srt;*.csv"),
                    ("All files (*.*)", "*.*"),
                ],
            )
        if path:
            self._spec.set_gps_file_path(path)
            self._dirty()

    def _on_clear_gps_file(self, handle, event, args):
        del handle, event, args
        self._spec.clear_gps_file_path()
        self._dirty()

    def _set_sequential_overlap(self, val):
        self._spec.set_sequential_overlap(val)

    def _set_fisheye_circle_margin(self, val):
        self._spec.set_fisheye_circle_margin(val)

    def _get_vocab_tree_status(self) -> str:
        """Status text showing which bundled vocab tree will be used."""
        feat = FEATURE_TYPES[self._spec.feature_type_idx]
        tree = _VOCAB_TREE_BUNDLED.get(feat)
        if tree and tree.exists():
            return tree.name
        for p in _VOCAB_TREE_BUNDLED.values():
            if p.exists():
                return f"{p.name} (fallback)"
        return "Not available — no bundled tree found"

    def _set_processing_idx(self, val):
        self._spec.set_processing_idx(val)
        self._dirty()

    def _set_training_output(self, val):
        self._spec.set_training_output_idx(val)
        self._dirty()

    def _set_output_path(self, val):
        self._spec.set_output_path(val)

    def _set_source_mode(self, val):
        self._spec.set_source_mode_idx(val)

    def _set_camera_family(self, val):
        self._spec.set_camera_family_idx(val)

    def _set_keep_streams(self, val):
        self._spec.set_keep_streams(val)

    def _set_keep_extracted_data(self, val):
        self._spec.set_keep_extracted_data(val)

    def _set_keep_source_images(self, val):
        self._spec.set_keep_source_images(val)

    def _set_front_video_path_noop(self, val):
        del val

    def _set_back_video_path_noop(self, val):
        del val

    # ── Section toggle ────────────────────────────────────────

    def _on_toggle_section(self, handle, event, args):
        del handle, event
        if not args:
            return
        name = str(args[0])

        expanding = name in self._collapsed
        if expanding:
            self._collapsed.discard(name)
        else:
            self._collapsed.add(name)

        if self._doc:
            content = self._doc.get_element_by_id(f"sec-{name}")
            arrow = self._doc.get_element_by_id(f"arrow-{name}")
            if content:
                if expanding:
                    content.set_class("collapsed", False)
                    if arrow:
                        arrow.set_class("is-expanded", True)
                else:
                    content.set_class("collapsed", True)
                    if arrow:
                        arrow.set_class("is-expanded", False)

    # ── Scrub field callbacks ─────────────────────────────────

    def _get_scrub_value(self, prop: str) -> float:
        if prop == "extract_fps_str":
            return float(self._spec.extract_fps)
        if prop == "jpeg_quality_str":
            return float(self._spec.jpeg_quality)
        if prop == "colmap_max_matches_str":
            return float(self._spec.colmap_max_num_matches)
        if prop == "sift_max_features_str":
            return float(self._spec.sift_max_features)
        if prop == "sift_max_image_size_str":
            return float(self._spec.sift_max_image_size)
        if prop == "sequential_overlap_str":
            return float(self._spec.sequential_overlap)
        raise KeyError(prop)

    def _set_scrub_value(self, prop: str, value: float) -> None:
        if prop == "extract_fps_str":
            self._spec.clamp_extract_fps(value)
        elif prop == "jpeg_quality_str":
            self._spec.clamp_jpeg_quality(value)
        elif prop == "colmap_max_matches_str":
            self._set_colmap_max_matches(value)
        elif prop == "sift_max_features_str":
            self._set_sift_max_features(value)
        elif prop == "sift_max_image_size_str":
            self._set_sift_max_image_size(value)
        elif prop == "sequential_overlap_str":
            self._spec.set_sequential_overlap(value)
        else:
            raise KeyError(prop)

    # ── Video selection ───────────────────────────────────────

    @staticmethod
    def _open_video_file_dialog_ext(title: str = "Select Video") -> str:
        """File dialog accepting .mp4 / .mov / .osv / .insv / .360.

        LichtFeld's built-in `lf.ui.open_video_file_dialog()` doesn't accept
        an extension filter — `.osv` and `.insv` aren't in its allowed list,
        so dual-fisheye captures can't be selected through it.

        Tkinter isn't available in LichtFeld's embedded Python (vcpkg build
        doesn't include `_tkinter`), so we go straight to the Win32 common
        dialog via comdlg32.GetOpenFileNameW (ctypes). On non-Windows or if
        that fails for any reason, we degrade to LichtFeld's dialog.
        """
        if os.name == "nt":
            try:
                return _open_file_via_win32(
                    title=title,
                    filters=[
                        ("All supported video",
                         "*.mp4;*.mov;*.osv;*.insv;*.avi;*.mkv;*.360"),
                        ("Equirectangular video", "*.mp4;*.mov;*.avi;*.mkv"),
                        ("DJI Osmo 360 (.osv)", "*.osv"),
                        ("Insta360 (.insv)", "*.insv"),
                        ("DJI 360 series (.360)", "*.360"),
                        ("All files", "*.*"),
                    ],
                )
            except Exception as exc:
                logger.warning(
                    "Win32 GetOpenFileNameW failed (%s); falling back to "
                    "LichtFeld dialog (no .osv/.insv support).", exc,
                )
        return lf.ui.open_video_file_dialog()

    def _on_select_video(self, handle, event, args):
        del handle, event, args
        path = self._open_video_file_dialog_ext("Select 360° Video")
        if not path:
            return
        self._load_video(path)

    # ── Projection-first input menu ───────────────────────────

    def _on_select_projection_erp(self, handle, event, args):
        del handle, event, args
        self._select_projection("erp")

    def _on_select_projection_fisheye(self, handle, event, args):
        del handle, event, args
        self._select_projection("fisheye")

    def _select_projection(self, projection: str):
        self._spec.select_projection(projection)
        self._error_message = ""
        self._dirty()

    def _on_back_to_projection(self, handle, event, args):
        del handle, event, args
        self._spec.reset_to_projection()
        self._error_message = ""
        self._dirty()

    def _on_enter_split_mode(self, handle, event, args):
        del handle, event, args
        self._spec.enter_split_mode()
        self._error_message = ""
        self._dirty()

    # ── Image-folder input mode ───────────────────────────────

    def _on_enter_image_folder_mode(self, handle, event, args):
        del handle, event, args
        self._spec.enter_image_folder_mode()
        self._error_message = ""
        self._dirty()

    def _on_set_folder_mode_one(self, handle, event, args):
        del handle, event, args
        self._spec.set_fisheye_folder_mode("one")
        self._dirty()

    def _on_set_folder_mode_two(self, handle, event, args):
        del handle, event, args
        self._spec.set_fisheye_folder_mode("two")
        self._dirty()

    def _on_set_lenses_dual(self, handle, event, args):
        del handle, event, args
        self._spec.set_fisheye_lenses("dual")
        self._dirty()

    def _on_set_lenses_single(self, handle, event, args):
        del handle, event, args
        self._spec.set_fisheye_lenses("single")
        self._dirty()

    def _set_mask_source(self, val):
        self._spec.set_mask_source(val)
        self._dirty()

    def _pick_folder_into(self, kind: str, title: str, set_output: bool):
        path = lf.ui.open_folder_dialog(
            title=title, start_dir=getattr(self._spec, kind) or ""
        )
        if not path:
            return
        self._spec.set_folder(kind, path, default_output_to_parent=set_output)
        self._dirty()

    def _clear_folder(self, kind: str):
        self._spec.set_folder(kind, "")
        self._dirty()

    def _on_select_image_dir(self, handle, event, args):
        del handle, event, args
        self._pick_folder_into("image_dir", "Select Image Folder", set_output=True)

    def _on_clear_image_dir(self, handle, event, args):
        del handle, event, args
        self._clear_folder("image_dir")

    def _on_select_fisheye_dir(self, handle, event, args):
        del handle, event, args
        self._pick_folder_into("fisheye_dir", "Select Fisheye Frames Folder", set_output=True)

    def _on_clear_fisheye_dir(self, handle, event, args):
        del handle, event, args
        self._clear_folder("fisheye_dir")

    def _on_select_front_dir(self, handle, event, args):
        del handle, event, args
        self._pick_folder_into("front_dir", "Select Front Lens Frames Folder", set_output=True)

    def _on_clear_front_dir(self, handle, event, args):
        del handle, event, args
        self._clear_folder("front_dir")

    def _on_select_back_dir(self, handle, event, args):
        del handle, event, args
        self._pick_folder_into("back_dir", "Select Back Lens Frames Folder", set_output=False)

    def _on_clear_back_dir(self, handle, event, args):
        del handle, event, args
        self._clear_folder("back_dir")

    def _on_select_preexisting_mask_dir(self, handle, event, args):
        del handle, event, args
        self._pick_folder_into("preexisting_mask_dir", "Select Pre-existing Masks Folder", set_output=False)

    def _on_clear_preexisting_mask_dir(self, handle, event, args):
        del handle, event, args
        self._clear_folder("preexisting_mask_dir")

    def _load_video(self, path: str):
        self._error_message = ""
        pre_err = self._spec.check_video_path_before_probe(path)
        if pre_err is not None:
            self._error_message = pre_err
            self._dirty()
            return

        try:
            info = VideoAnalyzer().analyze(path)
        except Exception as exc:
            logger.error("Failed to analyze video: %s", exc)
            self._error_message = f"Video analysis failed: {exc}"
            self._dirty()
            return

        err = self._spec.accept_video(path, info)
        if err is not None:
            self._error_message = err
        self._dirty()

    def _on_clear_completion_report(self, handle, event, args):
        del handle, event, args
        self._completion_summary = ""
        self._completion_report = ""
        self._dirty()

    # ── Split-mode video selection ────────────────────────────

    def _probe_video_info(self, path: str):
        if not path:
            return None
        try:
            return VideoAnalyzer().analyze(path)
        except Exception as exc:
            logger.error("Failed to analyze split lens video: %s", exc)
            return None

    def _on_select_front_video(self, handle, event, args):
        del handle, event, args
        path = self._open_video_file_dialog_ext("Select Front Lens Video")
        if not path:
            return
        err = self._spec.check_split_lens_path(path)
        if err is not None:
            self._error_message = err
            self._dirty()
            return
        self._error_message = ""
        self._spec.set_split_lens_video("front", path, self._probe_video_info(path))
        self._dirty()

    def _on_select_back_video(self, handle, event, args):
        del handle, event, args
        path = self._open_video_file_dialog_ext("Select Back Lens Video")
        if not path:
            return
        err = self._spec.check_split_lens_path(path)
        if err is not None:
            self._error_message = err
            self._dirty()
            return
        self._error_message = ""
        probe_path = self._spec.front_video_path or path
        self._spec.set_split_lens_video("back", path, self._probe_video_info(probe_path))
        self._dirty()

    def _on_clear_front_video(self, handle, event, args):
        del handle, event, args
        self._spec.clear_split_lens_video(
            "front", self._probe_video_info(self._spec.back_video_path)
        )
        self._dirty()

    def _on_clear_back_video(self, handle, event, args):
        del handle, event, args
        self._spec.clear_split_lens_video(
            "back", self._probe_video_info(self._spec.front_video_path)
        )
        self._dirty()

    # ── Output path browsing ──────────────────────────────────

    def _on_browse_output(self, handle, event, args):
        del handle, event, args
        path = lf.ui.open_folder_dialog(
            title="Select Output Folder",
            start_dir=self._spec.output_path or "",
        )
        if path:
            self._spec.set_output_path(path)
            self._dirty()

    # ── Pipeline execution ────────────────────────────────────

    def _on_run_pipeline(self, handle, event, args):
        del handle, event, args
        self._import_after = True
        self._start_pipeline()

    def _on_run_pipeline_only(self, handle, event, args):
        del handle, event, args
        self._import_after = False
        self._start_pipeline()

    def _start_pipeline(self):
        if self._is_processing:
            return

        config, err = self._spec.build_pipeline_config()
        if err is not None or config is None:
            self._error_message = err or "Invalid run configuration"
            self._dirty()
            return

        self._error_message = ""

        # Heavy import (cv2 / torch / pycolmap load here). Guarded so a
        # broken dependency surfaces its real error in the panel instead
        # of dying silently in the data-model event handler (#6/#8).
        try:
            from ..core.pipeline import PipelineJob
        except ImportError as exc:
            self._error_message = (
                f"A required dependency failed to load: {exc} — "
                "try reinstalling the plugin, or report this message on GitHub."
            )
            logger.error("Pipeline import failed: %s", exc, exc_info=True)
            self._dirty()
            return

        self._is_processing = True
        self._processing_stage = "Starting..."
        self._processing_status = ""
        self._processing_progress = 0.0
        self._processing_log_lines = []
        self._completion_summary = ""
        self._completion_report = ""
        for line in self._spec.start_log_lines():
            self._append_processing_log(line)

        self._job = PipelineJob(
            config,
            on_progress=self._on_pipeline_progress,
            on_complete=self._on_pipeline_complete,
        )
        self._job.start()
        self._dirty()

    def _on_cancel(self, handle, event, args):
        del handle, event, args
        if self._job:
            self._job.cancel()
            self._processing_status = "Cancelling..."
            self._append_processing_log("Cancellation requested.")
            if self._handle:
                self._handle.dirty_all()

    # ── Pipeline callbacks (called from background thread) ────

    # Stage display names with step numbers
    _STAGE_LABELS = {
        "extraction":  "Step 1/5 \u2014 Frame Extraction",
        "masking":     "Step 2/5 \u2014 Operator Masking",
        "reframe":     "Step 3/5 \u2014 Reframing",
        "rig_config":  "Step 4/5 \u2014 Rig Config",
        "colmap":      "Step 4/5 \u2014 COLMAP Alignment",
        "output":      "Step 5/5 \u2014 Writing Output",
        "complete":    "Complete",
    }

    # Image-folder runs never extract frames from a video -- they read/stage a
    # folder -- so "Frame Extraction" would be a lie. Covers EVERY stage key the
    # image-folder flows emit (ERP pinhole also emits reframe / overlap_masks /
    # rig_config); any key absent falls through to the raw stage name.
    _IMAGE_FOLDER_STAGE_LABELS = {
        "staging":       "Step 1/5 \u2014 Reading Image Folder",
        "masking":       "Step 2/5 \u2014 Operator Masking",
        "reframe":       "Step 3/5 \u2014 Reframing",
        "overlap_masks": "Step 3/5 \u2014 Overlap Masks",
        "rig_config":    "Step 4/5 \u2014 Rig Config",
        "colmap":        "Step 4/5 \u2014 COLMAP Alignment",
        "output":        "Step 5/5 \u2014 Writing Output",
        "complete":      "Complete",
    }

    # Item count patterns for throughput tracking
    _RE_REFRAME = re.compile(r"Reframing (\d+)/(\d+)", re.IGNORECASE)
    _RE_EXTRACT = re.compile(r"Extracting (\d+)/(\d+)", re.IGNORECASE)
    _RE_SCORING = re.compile(r"Scoring (\d+)/(\d+)", re.IGNORECASE)

    # COLMAP substage detection
    _COLMAP_SUBSTAGES = {
        "feature": "feature_extraction",
        "sift": "feature_extraction",
        "match": "matching",
        "map": "mapping",
        "incremental": "mapping",
    }

    def _request_ui_update(self) -> None:
        """Request a panel repaint from a worker thread (coalesced).

        Marshals ``handle.request_update()`` onto LichtFeld's UI thread via
        ``lf.ui.schedule_on_ui_thread`` so ``prepareForRender -> on_update``
        runs even while the panel is otherwise static (issues #14, #20).
        """
        with self._pending_lock:
            if self._ui_update_scheduled:
                return
            self._ui_update_scheduled = True

        def _dispatch():
            with self._pending_lock:
                self._ui_update_scheduled = False
            handle = self._handle
            if not handle:
                return
            if hasattr(handle, "request_update"):
                handle.request_update()
            else:
                handle.dirty_all()

        scheduler = getattr(lf.ui, "schedule_on_ui_thread", None)
        if not callable(scheduler):
            with self._pending_lock:
                self._ui_update_scheduled = False
            return

        try:
            scheduler(_dispatch)
        except Exception:
            with self._pending_lock:
                self._ui_update_scheduled = False
            logger.exception("Failed to schedule pipeline UI update")

    def _on_pipeline_progress(self, stage: str, percent: float, message: str):
        now = time.time()

        with self._pending_lock:
            prev_stage = self._timing_current_stage
            _labels = (
                self._IMAGE_FOLDER_STAGE_LABELS
                if self._spec.is_image_folder else self._STAGE_LABELS
            )
            self._processing_stage = _labels.get(stage, stage)
            # Overall pipeline progress must never regress within a run; raw sources
            # (num_reg_frames FilterFrames dips, GPU-fallback stage restarts, mismatched
            # slice bases) can each move backward. High-water clamp is the guarantee.
            self._processing_progress = max(self._processing_progress, percent)
            self._processing_status = message
            if stage != prev_stage:
                self._append_processing_log(self._processing_stage)
            self._append_processing_log(message)

            # -- Timing accumulation --

            # Initialize on first call
            if self._timing_t0 == 0:
                self._timing_t0 = now

            # Detect stage transition
            if stage != self._timing_current_stage:
                # Close previous stage
                if self._timing_current_stage and self._timing_current_stage in self._timing_stages:
                    prev = self._timing_stages[self._timing_current_stage]
                    prev["ended"] = now
                    # Close last COLMAP substage
                    if self._timing_current_stage == "colmap" and self._timing_colmap_substage:
                        prev["substeps"][self._timing_colmap_substage] = now - self._timing_colmap_substage_t0
                        self._timing_colmap_substage = ""

                # Open new stage
                self._timing_stages[stage] = {
                    "started": now,
                    "ended": 0.0,
                    "items": 0,
                    "substeps": {},
                }
                self._timing_current_stage = stage

            # Parse item counts
            if stage in self._timing_stages:
                rec = self._timing_stages[stage]
                if stage == "reframe":
                    m = self._RE_REFRAME.search(message)
                    if m:
                        rec["items"] = int(m.group(1))
                elif stage == "extraction":
                    m = self._RE_EXTRACT.search(message) or self._RE_SCORING.search(message)
                    if m:
                        rec["items"] = int(m.group(1))

            # Track COLMAP substeps
            if stage == "colmap":
                msg_lower = message.lower()
                for keyword, substage_name in self._COLMAP_SUBSTAGES.items():
                    if keyword in msg_lower:
                        if substage_name != self._timing_colmap_substage:
                            # Close previous substep
                            if self._timing_colmap_substage and stage in self._timing_stages:
                                self._timing_stages[stage]["substeps"][self._timing_colmap_substage] = (
                                    now - self._timing_colmap_substage_t0
                                )
                            self._timing_colmap_substage = substage_name
                            self._timing_colmap_substage_t0 = now
                        break
        self._request_ui_update()

    def _on_pipeline_complete(self, result: PipelineResult):
        with self._pending_lock:
            # Close last open stage
            now = time.time()
            if self._timing_current_stage and self._timing_current_stage in self._timing_stages:
                s = self._timing_stages[self._timing_current_stage]
                if s["ended"] == 0:
                    s["ended"] = now
                if self._timing_current_stage == "colmap" and self._timing_colmap_substage:
                    s["substeps"][self._timing_colmap_substage] = now - self._timing_colmap_substage_t0

            self._pending_result = result
        self._request_ui_update()

    # ── Main-thread result consumption ────────────────────────

    def _consume_pending_result(self) -> bool:
        with self._pending_lock:
            result = self._pending_result
            self._pending_result = None
        if result is None:
            return False
        try:
            self._apply_result(result)
        except Exception as exc:
            logger.exception("Failed to apply pipeline result")
            self._job = None
            self._is_processing = False
            self._processing_stage = ""
            self._processing_status = ""
            self._processing_progress = 0.0
            self._processing_log_lines = []
            self._error_message = result.error or f"Failed to render diagnostics: {exc}"
            summary, report = self._build_minimal_failure_report(
                result,
                result.elapsed_sec,
                report_error=f"{type(exc).__name__}: {exc}",
            )
            self._completion_summary = summary
            self._completion_report = report

            try:
                matcher, tier = self._get_matcher_and_tier()
                self._write_failure_timing_json(
                    result,
                    result.elapsed_sec,
                    {},
                    matcher,
                    tier,
                    report_error=f"{type(exc).__name__}: {exc}",
                )
            except Exception:
                logger.exception("Failed to write minimal failure timing.json")
        return True

    def _apply_result(self, result: PipelineResult):
        self._job = None
        self._is_processing = False
        self._processing_stage = ""
        self._processing_status = ""
        self._processing_progress = 0.0

        # -- Build timing summary --
        stage_names = {
            "extraction": "Extraction",
            "reframe": "Reframe",
            "rig_config": "Rig Config",
            "colmap": "COLMAP",
            "output": "Output",
            "masking": "Masking",
        }
        timing_dict = {}
        for key, data in self._timing_stages.items():
            if key == "complete":
                continue
            elapsed = data["ended"] - data["started"] if data["ended"] > 0 else 0

            entry: dict = {"elapsed_sec": round(elapsed, 3)}
            if data["items"] > 0:
                rate = data["items"] / elapsed if elapsed > 0 else 0
                entry["items"] = data["items"]
                entry["rate_per_sec"] = round(rate, 2)
            if data["substeps"]:
                entry["substeps"] = {k: round(v, 3) for k, v in data["substeps"].items()}
            timing_dict[key] = entry

        total = result.elapsed_sec
        matcher, tier = self._get_matcher_and_tier()

        if result.success:
            self._error_message = ""

            summary, report = self._build_completion_report(
                result, stage_names, timing_dict, total
            )
            self._completion_summary = summary
            self._completion_report = report

            # Print to Python console
            print(f"\n{'=' * 60}")
            print(f"360 Plugin \u2014 Timing Report")
            print(f"{'=' * 60}")
            print(self._completion_report)
            print(f"{'=' * 60}\n")

            # Write timing.json into metadata/
            try:
                metadata_dir = Path(self._spec.output_path) / "metadata"
                metadata_dir.mkdir(exist_ok=True)
                timing_path = metadata_dir / "timing.json"
                mask_diagnostics_summary = self._load_mask_diagnostics_summary(
                    result.mask_diagnostics_path
                )
                timing_output = {
                    "success": True,
                    "total_sec": round(total, 3),
                    "stages": timing_dict,
                    "result": {
                        "source_frames": result.num_source_frames,
                        "output_images": result.num_output_images,
                        "aligned_cameras": result.num_aligned_cameras,
                        "matcher": matcher,
                        "match_budget_tier": tier,
                        "max_num_matches": self._spec.colmap_max_num_matches,
                        "preset_geometry": result.preset_signature,
                        "views_per_frame": result.views_per_frame,
                        "registered_frames": result.num_registered_frames,
                        "complete_rig_frames": result.num_complete_frames,
                        "partial_rig_frames": result.num_partial_frames,
                        "dropped_rig_frames": max(
                            result.num_source_frames - result.num_registered_frames, 0
                        ),
                        "registered_images_by_view": result.registered_images_by_view,
                        "expected_images_by_view": result.expected_images_by_view,
                        "partial_frame_examples": result.partial_frame_examples,
                        "dropped_frame_examples": result.dropped_frame_examples,
                        "mask_backend": result.mask_backend_name,
                        "mask_diagnostics_path": result.mask_diagnostics_path,
                        "mask_diagnostics_summary": mask_diagnostics_summary,
                        "video_backend": result.video_backend_name,
                        "used_fallback_video_backend": result.used_fallback_video_backend,
                        "video_backend_error": result.video_backend_error,
                        "gpu_extraction": result.gpu_extraction,
                        "masking_timers": result.masking_timers,
                    },
                }
                timing_path.write_text(json.dumps(timing_output, indent=2))
            except Exception as exc:
                logger.warning("Failed to write timing.json: %s", exc)

            # Log summary
            logger.info(
                "Pipeline complete: %d source frames -> %d output images, "
                "%d registered frames, %d aligned images in %.1fs",
                result.num_source_frames,
                result.num_output_images,
                result.num_registered_frames,
                result.num_aligned_cameras,
                total,
            )

            if self._import_after and result.dataset_path:
                try:
                    # ERP native passes the transforms.json FILE (BlenderLoader:
                    # EQUIRECTANGULAR cameras; its flat masks resolve fine).
                    # Fisheye native imports the dataset DIRECTORY instead, so
                    # ColmapLoader wins: its sparse/0 IS the OPENCV_FISHEYE
                    # reconstruction, and ColmapLoader resolves front/back masks
                    # by full relative path. BlenderLoader cannot — it matches
                    # masks by bare filename, and front/000001 + back/000001
                    # collide ("ambiguous across the dataset mask folders").
                    if result.output_mode == "fisheye":
                        dataset_base_path, import_output_path = self._resolve_transforms_directory_import_target(
                            result.dataset_path
                        )
                    elif result.output_mode == "erp_native":
                        dataset_base_path, import_output_path = self._resolve_erp_import_target(
                            result.dataset_path
                        )
                    else:
                        dataset_base_path, import_output_path = self._resolve_import_target(
                            result.dataset_path
                        )
                    lf.load_file(
                        dataset_base_path,
                        is_dataset=True,
                        output_path=import_output_path,
                    )
                    self._processing_status = (
                        f"Import requested: {Path(dataset_base_path).name}"
                    )
                    logger.info(
                        "Requested dataset import: base_path=%s output_path=%s",
                        dataset_base_path,
                        import_output_path,
                    )
                except Exception as exc:
                    logger.error("Failed to import dataset: %s", exc)
                    print(f"[360] IMPORT FAILED: {exc}")
                    import traceback; traceback.print_exc()
                    self._error_message = f"Import failed: {exc}"
        else:
            self._error_message = result.error or "Pipeline failed"
            report_error = ""
            try:
                summary, report = self._build_failure_report(
                    result, stage_names, timing_dict, total
                )
            except Exception as exc:
                report_error = f"{type(exc).__name__}: {exc}"
                logger.exception("Failed to build detailed failure report")
                summary, report = self._build_minimal_failure_report(
                    result,
                    total,
                    report_error=report_error,
                )
            self._completion_summary = summary
            self._completion_report = report
            logger.error("Pipeline failed: %s", self._error_message)

            print(f"\n{'=' * 60}")
            print("360 Plugin — Failure Report")
            print(f"{'=' * 60}")
            print(self._completion_report)
            print(f"{'=' * 60}\n")

            try:
                self._write_failure_timing_json(
                    result,
                    total,
                    timing_dict,
                    matcher,
                    tier,
                    report_error=report_error,
                )
            except Exception as exc:
                logger.warning("Failed to write failure timing.json: %s", exc)

        # Reset timing state for next run
        self._timing_stages = {}
        self._timing_current_stage = ""
        self._timing_t0 = 0.0
        self._timing_colmap_substage = ""
        self._timing_colmap_substage_t0 = 0.0
