# Step-by-Step Tutorial — 360 Plugin for LichtFeld Studio

This guide walks through installing the plugin, setting up optional SAM 3 masking, capturing good 360° / 3D180 footage, running your first reconstruction, and loading the finished dataset into LichtFeld Studio for Gaussian Splatting training.

---

## 1. Before You Start (Capture Tips)

Good input footage is the biggest factor in clean reconstructions:

- **Walk slowly and smoothly** — avoid whipping the camera around corners. Fast motion causes motion blur and dropped COLMAP frames.
- **Move through the space, don't just spin in place** — Structure-from-Motion needs parallax (translation between frames) to triangulate 3D depth.
- **Avoid repeating identical blank walls** without walking steadily past features so sequential matching keeps track of your trajectory.
- **Lock exposure / white balance** when possible so colors stay consistent across frames.
- **Keep lens firmware / stitching clean** — for Insta360 `.insv` and DJI Osmo 360 `.osv`, you can feed the raw camera files directly into the plugin without pre-stitching.

---

## 2. Installation

1. Open **LichtFeld Studio** → **Plugin Manager**.
2. Search for **360 Plugin** (or paste `alexmgee/lichtfeld-360-plugin`) and click **Install**.
3. Wait for dependency sync to finish (**~4.2 GB** on first install — PyTorch CUDA + GPU COLMAP — which can take 10–30 minutes without showing an intermediate progress bar).
4. Restart LichtFeld Studio and open the **360 Plugin** tab in the right panel.

> **Tip:** If you built LichtFeld Studio from source, make sure `uv.exe` sits beside `LichtFeld-Studio.exe` (or in `bin\uv.exe`). See [README.md](README.md#installation) for details.

---

## 3. Optional: Setting Up SAM 3 Operator Masking

Masking removes you (the camera operator), your selfie stick/tripod, and shadows so they don't bake into the 3D scene. You can skip masking on your first test run and turn it on later.

### Option A — Download directly from HuggingFace
1. Create a free account at [huggingface.co](https://huggingface.co) and visit [`facebook/sam3`](https://huggingface.co/facebook/sam3).
2. Click **Agree and access repository** and wait for Meta's access approval email (usually a few minutes).
3. Go to **Settings → Access Tokens** on HuggingFace and create a **Read** token (`hf_...`).
4. In the **360 Plugin** panel under **Masking → HuggingFace**, paste your token and click **Verify Access**.
5. Once verified, click **Download Weights** (one-time ~3.4 GB download).

### Option B — Point to a `sam3.pt` already on your PC
If you already downloaded `sam3.pt` elsewhere (or HuggingFace downloads are slow/blocked):
1. Under **Masking → This PC**, click **Browse…** and pick your `sam3.pt` file.
2. No HuggingFace account or token is required for this route.

---

## 4. Workflow A: Dual-Lens 360° Video (`.insv` / `.osv`) — Recommended

Best for **Insta360 X3/X4/X5** (`.insv`) and **DJI Osmo 360** (`.osv`). Aligns raw fisheye lenses directly for maximum registration coverage.

1. Under **Source**, click **Fisheye** → **Video** and pick your `.insv` or `.osv` file.
   - *Older Insta360 dual-file captures (`VID_..._00_...insv` + `_10_...insv`):* select either file — the plugin detects its sibling automatically.
   - *Externally graded front + back `.mp4` files:* click **Dual Lens Video** instead and pick Front and Back separately.
2. Choose an **Output Path** (pick an empty folder outside your source footage).
3. Choose **Training output**:
   - **Native (fisheye)** — smallest and fastest if training with LichtFeld Studio's native fisheye / 3DGUT trainer.
   - **Pinhole** — derives undistorted pinhole crops from the native fisheye poses (no second COLMAP run) for standard 3DGS.
   - **Both** — writes both `native/` and `pinhole/` datasets side by side.
4. **Frame Extraction**:
   - Start with **1.0 FPS** (for a 60–90 s clip that yields ~60–90 paired frames = 120–180 lens images; aim for **150–400 total images** on your first run).
   - **Sharpness**: `Basic` or `Better` picks the sharpest frame per interval.
5. **Masking** (if SAM 3 is set up):
   - Check **Enable masking**, keep prompts like `person, tripod, shadow`.
   - Keep **Circle Margin** at `6%` to mask out the black lens bezel.
6. **Reframe & Alignment**:
   - **Lens Layout**: `360° Back-to-Back`
   - **Dual-lens rig constraint**: check this if you notice front and back cameras drifting relative to each other across long walks (leave **Lens Baseline** at `25 mm` for Insta360 / Osmo 360; bundle adjustment refines the exact relative offset).
   - **Features / Matcher Type**:
     - Fastest & most reliable default: **SIFT + Bruteforce** (or **ALIKED N16 (rot) + LightGlue** for challenging low-texture scenes).
     - **Matcher**: `Sequential` with **Overlap** `10–15` (enable **Loop closure** if your walk revisits the same area).
   - **Use GPS priors** (optional, e.g. Insta360 X5 with GPS): check to add spatial matching and scale the reconstruction to **real-world meters** (`1 unit = 1 m`) right-side up.
7. Click **Process & Import** (runs the full pipeline and loads the dataset into LichtFeld Studio automatically) or **Process Only**.

---

## 5. Workflow B: Pre-Stitched Equirectangular Video (`.mp4`)

Use this if your camera or studio software already exported a 2:1 equirectangular `.mp4`.

1. Under **Source**, click **Equirectangular** → **Video** and pick your 2:1 `.mp4`.
2. Choose **Output Path**.
3. Pick **Output Mode**:
   - **Native** (COLMAP `EQUIRECTANGULAR`) — aligns full 360° frames directly and lets you choose `Native`, `Pinhole`, or `Both` training outputs.
   - **Pinhole** — reframes each panorama into a virtual pinhole camera rig (default **Medium — 16 views**) with locked rig constraints.
4. Configure **Frame Extraction** (`0.5–1.0 FPS` for Pinhole since each frame becomes 16 views; `1.0–2.0 FPS` for Native), **Masking**, and **Reframe & Alignment**.
5. Click **Process & Import**.

---

## 6. Workflow C: 3D180 Stereo Dual-Fisheye & 16-Bit DNG Stills

Use this for **3D180 / VR180** stereo cameras (e.g. **Qoocam 3 Ultra 3D180**, Canon RF 5.2mm Dual Fisheye) shooting either 2:1 side-by-side stereo video or 2:1 side-by-side 16-bit `.dng` / `.tif` / `.jpg` stills (or split `left_`/`right_` folders).

1. Under **Source**, click **Fisheye**:
   - For a folder of 2:1 side-by-side `.dng` / `.tif` / `.jpg` stills (e.g. 13888×6944 interval stills): click **Image Folder** → **Lenses: Dual** → **One folder** and select your stills folder.
   - For separate left/right folders: click **Image Folder** → **Lenses: Dual** → **Front + back** and select Left as Front and Right as Back.
   - For a 2:1 side-by-side 3D180 `.mp4`/`.mov` video: first switch **Lens Layout** to **3D180 Stereo (Side-by-Side)** in **Reframe & Alignment**, then click **Video** and select your file.
2. In **Reframe & Alignment**:
   - Set **Lens Layout** to **3D180 Stereo (Side-by-Side)**.
   - This automatically enables the **Dual-lens rig constraint** with forward-facing stereo geometry (`0°` rotation, horizontal IPD baseline — defaulting to **65 mm**, adjustable to match your camera) and enables **same-frame left↔right stereo matching**.
   - If your DNG/JPEG stills contain EXIF GPS (e.g. Qoocam 3 Ultra), check **Use GPS priors (spatial + metric scale)** to automatically read the EXIF GPS before splitting and align the reconstruction to real-world meters.
3. Click **Process & Import**.

---

## 7. Workflow D: Single-Lens Fisheye (Image Folder or 1:1 Video)

Use this for a single wide-angle fisheye camera (e.g. a single >120° fisheye sensor or one lens from a LiDAR scanner camera rig):

1. Under **Source**, click **Fisheye** → **Image Folder** → **Lenses: Single** (accepts `.jpg`, `.png`, `.tif`, `.tiff`, `.dng` of any aspect ratio) or **Video** (for 1:1 fisheye `.mp4`).
2. Choose **Training output** (`Native`, `Pinhole`, or `Both`).
3. Click **Process & Import**.

---

## 8. Recommended Settings by GPU VRAM

| GPU VRAM | Extractor + Matcher | Max Features | Max Image Size | Notes |
|---|---|---|---|---|
| **8 GB** (e.g. RTX 4060 Laptop) | ALIKED N16 + LightGlue, or SIFT + Bruteforce | `2048` (ALIKED) / `4096` (SIFT) | `1920–2400` | Avoid SIFT `8192+` with LightGlue on 8 GB VRAM |
| **12–16 GB** (e.g. RTX 4070 Ti / 5070 Ti) | SIFT + Bruteforce or SIFT + LightGlue | `8192` (SIFT) / `2048` (ALIKED) | `3840` | Default `Normal` preset works out of the box |
| **24 GB+** (e.g. RTX 3090 / 4090 / 5090) | SIFT + LightGlue or ALIKED N32 + LightGlue | `8192–16384` | `3840–5760` | `High` preset for maximum detail |

---

## 9. Using Embedded GPS for Real-World Scale & Measurements

When **Use GPS priors (spatial + metric scale)** is checked:

1. **Auto-discovery** reads GPS from:
   - **Image EXIF** (`.jpg`, `.tif`, `.dng`)
   - **Insta360 `.insv` / `.mp4`** embedded telemetry trailer
   - **DJI / MP4** embedded subtitle stream or QuickTime `location` tag
   - **Sidecar file** (`.gpx`, `.srt`, `.csv`) matching your video filename, or chosen explicitly via **GPS Sidecar → Choose**
2. **Spatial matching** writes WGS84 `PosePrior` records into `database.db` and runs `match_spatial` within your chosen **GPS Radius** (default `50 m`) to close loops across revisited locations.
3. **Metric scaling** fits a robust RANSAC Sim(3) transform (requiring ≥ 3 registered cameras moving at least 1 m) so **`1.0` scene unit = `1.0` real-world meter** and the scene opens gravity-aligned (`+Y` = Up). Alignment statistics (scale factor, inlier count, median & RMSE error in meters) are saved to `<output>/metadata/gps_alignment.json`.

---

## 10. Troubleshooting

| Symptom | Cause & Solution |
|---|---|
| **SAM 3 weights won't download even after approval** | Ensure your HuggingFace token has **Read** permission, click **Verify Access** again, or download `sam3.pt` manually and select it via **This PC → Browse…** |
| **Reconstruction looks blurry / exploded in LichtFeld** | Check that enough frames registered in the Summary report; lower extraction FPS if frames are blurry, enable **Masking** if the operator fills a large part of the frame, and verify you chose the right projection (**Fisheye** vs **Equirectangular**) |
| **Front & back fisheye cameras drift apart** | Enable **Dual-lens rig constraint** under **Reframe & Alignment** (and use **Incremental** mapper, not GLOMAP) |
| **LightGlue fails with CUDA/ONNX library error** | Make sure you are on the latest plugin version (which automatically adds `.venv`'s PyTorch CUDA/cuDNN DLLs to the COLMAP worker PATH) and that your NVIDIA driver supports CUDA 12 |
| **LightGlue runs out of VRAM or falls back to CPU** | Lower **Max Features** under **Output Quality → Advanced** (e.g. `4096` for SIFT or switch to `ALIKED N16` at `2048`) |
| **Plugin panel fails to open on Windows with non-ASCII username** | Update to the latest plugin version (automatically resolves an ASCII-safe RML path and uses Unicode-safe image I/O) |
