# SPDX-FileCopyrightText: 2026 Alex Gee
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure helpers for the "Select Image Folder" frame source.

Covers listing a folder's images in natural order, guarding against a
source directory that overlaps the pipeline's output directory, pairing
dual-fisheye front/back images (one shared folder or two separate
folders), validating that every image has a matching mask, and staging
user-supplied images into the pipeline's owned working directories
(mirroring the ERP and dual-fisheye extractor output layouts).

No cv2, no torch, no pycolmap, no panel imports -- path/name/copy logic
only.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Callable, Optional

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".dng")
_RAW_OR_TIFF_EXTENSIONS = frozenset((".tif", ".tiff", ".dng"))


def is_raw_or_tiff(path) -> bool:
    """True when *path* is a TIFF/DNG file that needs 8-bit JPEG staging."""
    return Path(path).suffix.lower() in _RAW_OR_TIFF_EXTENSIONS


def _natural_key(name: str):
    """Sort key so "img2" precedes "img10": digit runs sort as ints."""
    parts = re.split(r'(\d+)', name)
    return tuple(int(part) if part.isdigit() else part.lower() for part in parts)


def list_images_natural(directory) -> tuple[list[Path], Optional[str]]:
    """List images directly inside `directory`, naturally sorted.

    Returns `(sorted_files, warning)`. `warning` is None unless the
    files' frame-number widths (the last digit run in each stem) are
    inconsistent, e.g. a mix of "2", "002", and "010" -- a signal that
    sequential/index-based pairing could misorder frames.
    """
    directory = Path(directory)
    files = [
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    files.sort(key=lambda p: _natural_key(p.name))

    widths = set()
    for p in files:
        digit_runs = re.findall(r'\d+', p.stem)
        if digit_runs:
            widths.add(len(digit_runs[-1]))

    warning = None
    if len(widths) > 1:
        warning = (
            f"Inconsistent frame-number padding in {directory} "
            f"(widths: {sorted(widths)}); sequential matching may misorder frames."
        )
    return files, warning


def assert_source_outside_output(src, out) -> None:
    """Raise ValueError if `src` and `out` are the same dir, or nested.

    Guards against the image-folder source overlapping the pipeline's
    owned output directory -- staging would then delete or overwrite the
    user's own source images.
    """
    s = Path(src).resolve()
    o = Path(out).resolve()

    if s == o:
        raise ValueError(f"Source and output are the same directory: {s}")
    if o.is_relative_to(s):
        raise ValueError(
            f"Output directory {o} is inside source directory {s}; "
            f"choose an output directory outside the source."
        )
    if s.is_relative_to(o):
        raise ValueError(
            f"Source directory {s} is inside output directory {o}; "
            f"choose a source directory outside the output."
        )
    return None


# Directories every image-folder track writes under the unified Output Layout:
# datasets live under ``<output>/colmap/**``, reusable mask deliverables under
# ``<output>/masks/**``, and the panel writes ``<output>/metadata/timing.json``.
_WRITE_DIRS_ALWAYS = ("colmap", "masks", "metadata")


def assert_source_reads_safe(source, output) -> None:
    """Guard for a read-in-place image source: the run READS the source and
    must never write into or delete it.

    Unlike ``assert_source_outside_output``, this permits the source to live
    inside the output directory (e.g. ``<output>/images`` or ``<output>/source``)
    as long as it does not overlap a directory the run writes to
    (``_WRITE_DIRS_ALWAYS``). Raises ValueError (with a panel-friendly message)
    on a real collision.
    """
    s = Path(source).resolve()
    o = Path(output).resolve()
    if s == o:
        raise ValueError(
            f"Your image folder and the Output Path are the same folder "
            f"({s}). Point Output somewhere else."
        )
    if o.is_relative_to(s):
        raise ValueError(
            f"The Output Path {o} is inside your image folder. "
            "Point Output to a folder outside your images."
        )
    for name in _WRITE_DIRS_ALWAYS:
        wr = (o / name).resolve()
        if s == wr or s.is_relative_to(wr) or wr.is_relative_to(s):
            raise ValueError(
                f"Your image folder sits where this run writes its '{name}' "
                f"folder. Put your frames in a subfolder (e.g. {o / 'source'}) "
                f"and point Output at the parent."
            )
    return None


def _classify_dual_fisheye_name(name: str) -> Optional[tuple[str, str]]:
    """Classify a single-folder dual-fisheye filename into ``(slot, key)``.

    ``slot`` is ``"front"`` (or left eye) or ``"back"`` (or right eye).
    Supports:
      - ``front`` / ``back`` prefixes (``front_0001.jpg`` / ``back_0001.jpg``)
      - ``left`` / ``right`` prefixes (``left_0001.jpg`` / ``right_0001.jpg``)
      - ``_L`` / ``_R`` and ``_left`` / ``_right`` stem suffixes
        (``frame_0001_L.dng`` / ``frame_0001_R.dng``)
    """
    lower_name = name.lower()
    for prefix, slot in (("front", "front"), ("back", "back"), ("left", "front"), ("right", "back")):
        if lower_name.startswith(prefix):
            remainder = name[len(prefix):]
            if remainder[:1] in ("_", "-", " "):
                remainder = remainder[1:]
            return slot, remainder

    p = Path(name)
    stem = p.stem
    lower_stem = stem.lower()
    for suffix, slot in (
        ("_left", "front"), ("-left", "front"),
        ("_right", "back"), ("-right", "back"),
        ("_l", "front"), ("-l", "front"),
        ("_r", "back"), ("-r", "back"),
    ):
        if lower_stem.endswith(suffix) and len(stem) > len(suffix):
            base = stem[:-len(suffix)]
            return slot, f"{base}{p.suffix}"
    return None


def pair_fisheye_one_folder(files) -> list[tuple[Path, Path]]:
    """Pair dual-fisheye images living in one shared folder.

    Supports both 360° ``front``/``back`` prefixes and 3D180 stereo
    ``left``/``right`` prefixes or ``_L``/``_R`` suffixes. Pairs files whose
    remaining stem matches case-insensitively. Raises ValueError naming the
    offending file for anything unclassifiable or left unpaired.
    """
    fronts: dict[str, tuple[str, Path]] = {}
    backs: dict[str, tuple[str, Path]] = {}

    for f in files:
        p = Path(f)
        classified = _classify_dual_fisheye_name(p.name)
        if classified is None:
            raise ValueError(
                f"{p.name} is not a front_/back_ or left_/right_ file "
                f"(name must start with 'front'/'back'/'left'/'right' or end with '_L'/'_R')"
            )
        slot, remainder = classified
        if slot == "front":
            fronts[remainder.lower()] = (remainder, p)
        else:
            backs[remainder.lower()] = (remainder, p)

    for key, (remainder, front_path) in fronts.items():
        if key not in backs:
            raise ValueError(
                f"Unpaired fisheye file {front_path.name}: no matching back_/right_ file "
                f"for remainder {remainder!r}"
            )

    for key, (remainder, back_path) in backs.items():
        if key not in fronts:
            raise ValueError(
                f"Unpaired fisheye file {back_path.name}: no matching front_/left_ file "
                f"for remainder {remainder!r}"
            )

    pairs = [
        (remainder, front_path, backs[key][1])
        for key, (remainder, front_path) in fronts.items()
    ]
    pairs.sort(key=lambda item: _natural_key(item[0]))
    return [(front_path, back_path) for _remainder, front_path, back_path in pairs]


def pair_fisheye_two_folders(front_dir, back_dir) -> list[tuple[Path, Path]]:
    """Pair dual-fisheye images living in two separate front/back folders.

    Pairs by natural-sorted index (no filename matching): the Nth
    front-folder image pairs with the Nth back-folder image. Raises
    ValueError if the two folders don't hold the same number of images.
    """
    front_files, _ = list_images_natural(front_dir)
    back_files, _ = list_images_natural(back_dir)

    if len(front_files) != len(back_files):
        shorter_len = min(len(front_files), len(back_files))
        longer = front_files if len(front_files) > len(back_files) else back_files
        first_extra = longer[shorter_len]
        raise ValueError(
            f"Front/back image counts differ: {len(front_files)} front vs "
            f"{len(back_files)} back; first extra file: {first_extra.name}"
        )

    return list(zip(front_files, back_files))


def validate_mask_pairing(images, masks) -> None:
    """Raise ValueError naming the first image with no matching mask.

    A mask matches an image when it shares the same stem (extension may
    differ, e.g. `frame_0001.jpg` <-> `frame_0001.png`).
    """
    mask_stems = {Path(m).stem for m in masks}
    for image in sorted(images, key=lambda p: _natural_key(Path(p).name)):
        image_path = Path(image)
        if image_path.stem not in mask_stems:
            raise ValueError(
                f"No mask found for image {image_path.name} "
                f"(expected a mask with stem {image_path.stem!r})"
            )
    return None


def stage_single_lens_frames(
    source_dir,
    dest_dir,
    cancel_check: Optional[Callable[[], bool]] = None,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> int:
    """Copy a folder of single-lens fisheye frames into a pipeline working dir.

    The image-folder substitute for the single-fisheye path's video extraction:
    it fills the same ``extracted/front`` folder the extractor would, preserving
    the original filenames so pre-existing masks still pair by stem. ``dest_dir``
    is idempotently recreated. Always a COPY -- the user's folder is read and
    never moved or emptied, so an image folder can safely be another dataset.
    Raises ValueError if the source holds no images.

    Recreating ``dest_dir`` is destructive, so an overlapping source is refused
    BEFORE anything is deleted: otherwise a source that IS (or contains, or sits
    inside) the destination would be wiped and then reported as "no images".
    """
    dest = Path(dest_dir)
    src = Path(source_dir)
    rdest, rsrc = dest.resolve(), src.resolve()
    if rdest == rsrc or rdest.is_relative_to(rsrc) or rsrc.is_relative_to(rdest):
        raise ValueError(
            f"Refusing to stage {rsrc} into {rdest}: the source overlaps the "
            "staging directory and would be deleted. Choose an output path "
            "outside your image folder."
        )

    files, _warning = list_images_natural(src)
    if not files:
        raise ValueError(f"No images found in {source_dir}")

    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    total = len(files)

    staged = 0
    for i, f in enumerate(files, start=1):
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Cancelled")
        if is_raw_or_tiff(f):
            from .sbs_fisheye import convert_raw_or_tiff_to_jpeg
            convert_raw_or_tiff_to_jpeg(f, dest / f"{f.stem}.jpg")
        else:
            shutil.copy2(f, dest / f.name)
        staged += 1
        if on_progress is not None:
            on_progress(i, total, f.name)

    return staged


def stage_erp_frames(
    source_dir,
    output_dir,
    cancel_check: Optional[Callable[[], bool]] = None,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> int:
    """Copy user-supplied ERP images into the pipeline's owned working dir.

    Destination is `<output_dir>/extracted/frames`, idempotently
    recreated (any stale contents are removed first). Original filenames
    are preserved. A cancellation raises RuntimeError before copying the
    next file, so exactly the files already copied remain on disk.
    """
    dest = Path(output_dir) / "extracted" / "frames"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)

    files, _warning = list_images_natural(source_dir)
    total = len(files)

    staged = 0
    for i, f in enumerate(files, start=1):
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Cancelled")
        if is_raw_or_tiff(f):
            from .sbs_fisheye import convert_raw_or_tiff_to_jpeg
            convert_raw_or_tiff_to_jpeg(f, dest / f"{f.stem}.jpg")
        else:
            shutil.copy2(f, dest / f.name)
        staged += 1
        if on_progress is not None:
            on_progress(i, total, f.name)

    return staged


def stage_fisheye_frames(
    pairs,
    images_root,
    front_source=None,
    back_source=None,
    cancel_check: Optional[Callable[[], bool]] = None,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> int:
    """Copy paired front/back images into the dataset's images root.

    Destination is `<images_root>/{front,back}`, idempotently recreated, using
    extract_dual_fisheye's zero-padded 6-digit naming (front/000001.jpg,
    back/000001.jpg, ...) rather than the original filenames. The
    `paired_extraction_manifest.json` is written at `<images_root>.parent`
    (beside the images tree, never inside it -- COLMAP scans `images_root`
    recursively and must not see the JSON). Any stale manifest is overwritten;
    unlike extract_dual_fisheye, this helper is meant to re-run safely.
    """
    staged_root = Path(images_root)
    staged_root.mkdir(parents=True, exist_ok=True)

    front_dest = staged_root / "front"
    if front_dest.exists():
        shutil.rmtree(front_dest)
    front_dest.mkdir(parents=True)

    back_dest = staged_root / "back"
    if back_dest.exists():
        shutil.rmtree(back_dest)
    back_dest.mkdir(parents=True)

    manifest_path = staged_root.parent / "paired_extraction_manifest.json"
    if manifest_path.exists():
        manifest_path.unlink()

    manifest = {
        "schema_version": 1,
        "dataset_type": "paired_split_frames",
        "front_video": str(Path(front_source).resolve()) if front_source else "",
        "back_video": str(Path(back_source).resolve()) if back_source else "",
        "mode": "image_folder",
        "scoring_method": None,
        "scene_detection": False,
        "interval_sec": None,
        "fps": None,
        "selection_method": "image_folder",
        "gpu_accelerated": False,
        "pairs": [],
    }

    total = len(pairs)
    for i, (front_path, back_path) in enumerate(pairs, start=1):
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Cancelled")

        if is_raw_or_tiff(front_path):
            from .sbs_fisheye import convert_raw_or_tiff_to_jpeg
            name_front = f"{i:06d}.jpg"
            convert_raw_or_tiff_to_jpeg(front_path, front_dest / name_front)
        else:
            name_front = f"{i:06d}{Path(front_path).suffix.lower()}"
            shutil.copy2(front_path, front_dest / name_front)

        if is_raw_or_tiff(back_path):
            from .sbs_fisheye import convert_raw_or_tiff_to_jpeg
            name_back = f"{i:06d}.jpg"
            convert_raw_or_tiff_to_jpeg(back_path, back_dest / name_back)
        else:
            name_back = f"{i:06d}{Path(back_path).suffix.lower()}"
            shutil.copy2(back_path, back_dest / name_back)

        manifest["pairs"].append({
            "pair_index": i,
            "frame_id": f"{i:06d}",
            "front_image": f"front/{name_front}",
            "back_image": f"back/{name_back}",
            # Staged names are index-based, giving each front/back pair a
            # shared basename; these map back to the user's original files.
            # (The shared basename also lets the dual-fisheye rig group the
            # pair into one frame, but only when the opt-in rig is enabled.)
            "original_front": Path(front_path).name,
            "original_back": Path(back_path).name,
        })

        if on_progress is not None:
            on_progress(i, total, name_front)

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return len(manifest["pairs"])


def relocate_erp_frames_to_colmap(
    source_dir, colmap_dir, keep_source: bool = False,
) -> tuple[int, bool]:
    """Move a read-in-place ERP source folder's frames into ``<colmap_dir>/images``.

    ``keep_source=True`` (cfg.keep_source_images, image-folder input only) COPIES
    instead, leaving the user's folder exactly as it was. Same destination and
    same filenames either way -- that invariant is why both variants live here
    rather than being open-coded at the call site: transforms.json records
    ``images/<name>`` and would break if the two disagreed. Returns
    ``source_removed=False`` in keep mode, since nothing was removed.

    The ERP Native image-folder path lets COLMAP read the user's frames where
    they sit; only *after* COLMAP succeeds are the frames relocated here so the
    transforms.json ``images/<name>`` paths resolve under ``colmap/``. Filenames
    are preserved exactly -- COLMAP recorded ``image.name`` relative to the flat
    source root, so those names are bare filenames that map straight to
    ``images/<name>``. Only image files are moved; the emptied source folder is
    then removed with ``rmdir``, which refuses -- safely -- if anything
    unexpected (a stray non-image file or a subdirectory) remains, so
    unrecognised content is never force-deleted.

    Returns ``(moved_count, source_removed)``.
    """
    source = Path(source_dir)
    dest = Path(colmap_dir) / "images"
    dest.mkdir(parents=True, exist_ok=True)

    files, _warning = list_images_natural(source)
    moved = 0
    for f in files:
        if keep_source:
            shutil.copy2(str(f), str(dest / f.name))
        else:
            shutil.move(str(f), str(dest / f.name))
        moved += 1

    if keep_source:
        return moved, False

    source_removed = False
    try:
        source.rmdir()
        source_removed = True
    except OSError:
        pass

    return moved, source_removed


def graceful_delete_source(folder, output_root) -> tuple[int, bool]:
    """Delete a copy-staged fisheye source folder AFTER its frames are safely
    preserved in a kept native dataset (the fisheye Native/Both delete-on-success
    step).

    Removes only files whose suffix is in ``IMAGE_EXTENSIONS``, then ``rmdir``.
    Any leftover sidecar, subdirectory, or unsupported/duplicate-name file blocks
    the ``rmdir`` (``OSError`` caught) and the folder is KEPT -- this is never an
    ``rmtree``, so unrecognised content is never force-deleted.

    A source in a plain subfolder of the Output Path (e.g. ``<output>/frames``)
    is absorbed normally -- the same supported pattern ERP Native absorbs via
    ``relocate_erp_frames_to_colmap``. Refuses outright (``ValueError``, before
    deleting anything) only on genuine self-deletion: ``folder`` IS the output
    root (or contains it), or sits inside one of the run's own write dirs
    (``colmap/``, ``masks/``, ``metadata/``) -- deleting there would eat the
    dataset just built.

    Returns ``(removed_count, folder_removed)``.
    """
    src = Path(folder).resolve()
    out = Path(output_root).resolve()
    if src == out or out.is_relative_to(src):
        raise ValueError(
            f"Refusing to delete {src}: it is the Output directory."
        )
    for name in _WRITE_DIRS_ALWAYS:
        wr = (out / name).resolve()
        if src == wr or src.is_relative_to(wr):
            raise ValueError(
                f"Refusing to delete {src}: it is inside this run's '{name}' "
                f"output folder."
            )
    if not src.exists():
        return 0, False

    removed = 0
    for p in sorted(src.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            p.unlink()
            removed += 1

    folder_removed = False
    try:
        src.rmdir()
        folder_removed = True
    except OSError:
        pass

    return removed, folder_removed


def _jpeg_dimensions(data: bytes) -> tuple[int, int]:
    """Return (width, height) from JPEG bytes by scanning to its SOF marker."""
    i = 2  # skip the SOI marker (FF D8)
    n = len(data)
    while i < n - 1:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker == 0xFF:
            i += 1  # fill byte; keep scanning
            continue
        i += 2
        if marker == 0x00 or marker == 0x01 or 0xD0 <= marker <= 0xD9:
            continue  # stuffing / standalone markers carry no length payload
        seg_len = int.from_bytes(data[i:i + 2], "big")
        # SOF0..SOF15 hold the frame dimensions (excluding DHT/JPG/DAC).
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                      0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            height = int.from_bytes(data[i + 3:i + 5], "big")
            width = int.from_bytes(data[i + 5:i + 7], "big")
            return width, height
        i += seg_len
    raise ValueError("No SOF marker found; not a decodable JPEG.")


def _image_dimensions(path) -> tuple[int, int]:
    """Return (width, height) of a PNG, JPEG, TIFF, or DNG image.

    Uses pure-Python header parsing for PNG/JPEG and falls back to Pillow for
    TIFF/DNG so image-folder stats stay unit-testable without cv2.
    """
    p = Path(path)
    data = p.read_bytes()
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        width = int.from_bytes(data[16:20], "big")
        height = int.from_bytes(data[20:24], "big")
        return width, height
    if data[:2] == b"\xff\xd8":
        return _jpeg_dimensions(data)
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        try:
            from PIL import Image
            with Image.open(p) as im:
                return int(im.width), int(im.height)
        except Exception:
            pass
    raise ValueError(f"Unsupported image (not PNG, JPEG, TIFF, or DNG): {path}")


def staged_frame_stats(directory) -> tuple[int, int, int]:
    """Return (count, width, height) for a folder of images.

    Substitutes the values a video extractor would report (frame count and
    the ERP frame dimensions) when the pipeline skips Stage 1 and uses a
    user-supplied image folder instead. Dimensions come from the first
    image in natural order.
    """
    files, _warning = list_images_natural(directory)
    if not files:
        raise ValueError(f"No images found in {directory}")
    width, height = _image_dimensions(files[0])
    return len(files), width, height


def stage_preexisting_lens_masks(
    pairs, mask_root, staged_masks_root, *, two_folder: bool,
) -> int:
    """Stage user-supplied dual-lens PNG masks into COLMAP's staged-name layout.

    Inverse of ``export_lens_mask_deliverable``: two-folder sources expect
    ``<mask_root>/front/`` + ``<mask_root>/back/``; one-folder sources expect
    a flat ``<mask_root>/`` holding the same front_/back_ stems as the images.
    Reuses *pairs* ordering so masks can never drift by a frame. Raises
    ValueError naming the first missing or non-PNG mask.
    """
    root = Path(mask_root)
    staged = Path(staged_masks_root)
    copied = 0
    for i, (front_path, back_path) in enumerate(pairs, start=1):
        for lens, orig in (("front", front_path), ("back", back_path)):
            folder = root / lens if two_folder else root
            stem = Path(orig).stem
            src = folder / f"{stem}.png"
            if not src.is_file():
                wrong_ext = sorted(
                    p.name for p in folder.glob(f"{stem}.*")
                    if p.suffix.lower() != ".png"
                ) if folder.is_dir() else []
                if wrong_ext:
                    raise ValueError(
                        f"Mask for {Path(orig).name} must be a PNG: found "
                        f"{wrong_ext[0]} in {folder}. COLMAP only reads .png "
                        "masks, so convert them and re-run."
                    )
                raise ValueError(
                    f"No mask found for {Path(orig).name} (expected {src}). "
                    "Every frame needs a matching PNG mask -- COLMAP drops any "
                    "image whose mask is missing."
                )
            dest_dir = staged / lens
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest_dir / f"{i:06d}.png")
            copied += 1
    return copied


def export_lens_mask_deliverable(
    pairs, staged_masks_root, dest_root, *, two_folder: bool,
) -> int:
    """Copy staged-name lens masks (``front/000001.png``) to ``<output>/masks/``
    keyed to the user's original filenames and mirroring the source structure."""
    staged = Path(staged_masks_root)
    dest = Path(dest_root)
    copied = 0
    for i, (front_path, back_path) in enumerate(pairs, start=1):
        for lens, orig in (("front", front_path), ("back", back_path)):
            src = staged / lens / f"{i:06d}.png"
            if not src.is_file():
                continue
            if two_folder:
                target = dest / lens / f"{Path(orig).stem}.png"
            else:
                target = dest / f"{Path(orig).stem}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
            copied += 1
    return copied
