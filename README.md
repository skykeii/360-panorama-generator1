# 🌐 360° Panorama Generator

A fully automated Python pipeline that converts a fixed-position rotating video into a high-quality **360° equirectangular panorama** — ready for VR/spherical viewers like Pannellum.

![Pipeline](https://img.shields.io/badge/Pipeline-9%20Stages-6c63ff?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-contrib-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## ✨ Features

- **Cylindrical projection** — eliminates perspective distortion from pure-rotation video
- **Triple-method shift estimation** — SIFT/ORB feature matching → Lucas-Kanade optical flow → phase correlation fallback
- **Feather blending** — smooth, seamless overlap transitions with zero hard edges
- **Left-right seam blending** — handles the 360° wrap-around join
- **Equirectangular output** — standard 2:1 format (8000×4000 px) compatible with all VR viewers
- **Interactive web viewer** — built-in `index.html` powered by [Pannellum](https://pannellum.org/)

---

## 🗂️ Project Structure

```
360-panorama/
├── panorama_360.py      # Main pipeline script
├── index.html           # Interactive 360° web viewer (Pannellum)
├── panorama_360.jpg     # Example output panorama
├── project_summary.txt  # Detailed pipeline documentation
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install opencv-contrib-python numpy
```

### 2. Generate a panorama
```bash
python panorama_360.py path/to/your_video.mp4
```
Output: `panorama_360.jpg` saved alongside the video file.

### 3. View in browser
Open `index.html` in any local server (e.g. VS Code Live Server, Python's http.server):
```bash
python -m http.server 8000
# then open http://localhost:8000
```

---

## ⚙️ Pipeline (9 Stages)

| Stage | Function | Description |
|-------|----------|-------------|
| 1 | `extract_frames()` | Samples every N-th frame from the video |
| 2 | `cylindrical_warp()` | Projects frames onto a virtual cylinder surface |
| 3 | `build_detector()` + `shift_from_features()` | SIFT/ORB keypoint detection & matching |
| 4 | `shift_from_optical_flow()` | Lucas-Kanade optical flow fallback |
| 5 | `compute_x_positions()` | Accumulates frame positions on the canvas |
| 6 | `assemble_canvas()` | Feather-blends all frames onto a wide canvas |
| 7 | `crop_black_borders()` | Removes cylindrical-warp black padding |
| 8 | `blend_lr_seam()` | Smooths the 360° left-right wrap join |
| 9 | `compose_equirectangular()` | Letterboxes result to 2:1 equirectangular |

---

## 🔧 Tuneable Parameters

Edit the constants at the top of `panorama_360.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `FRAME_STEP` | `5` | Sample every N-th frame (lower = more frames, slower) |
| `MAX_FEATURES` | `4000` | Max SIFT/ORB keypoints per frame |
| `MATCH_RATIO` | `0.75` | Lowe ratio test threshold |
| `MIN_MATCHES` | `6` | Min RANSAC inliers to accept a shift |
| `FOV_H_DEG` | `60.0` | Camera horizontal field-of-view (degrees) |
| `BLEND_BAND` | `200` | Feather-blend width at frame edges (px) |
| `OUTPUT_W` | `8000` | Final panorama width (px) |
| `OUTPUT_H` | `4000` | Final panorama height (px) |
| `JPEG_QUALITY` | `95` | JPEG output quality |

---

## 🌐 Web Viewer

`index.html` provides a dark-themed, interactive spherical viewer:
- Click & drag to look around
- Scroll / `+`/`-` to zoom
- Auto-rotate resumes after 3 s of inactivity
- `F` key for fullscreen

> **Note:** The viewer requires `panorama_360.jpg` to be served from the same directory (use a local HTTP server, not `file://`).

---

## 📋 Requirements

- Python 3.8+
- `opencv-contrib-python` ≥ 4.5 (includes SIFT)
- `numpy`

---

## 📄 License

MIT — feel free to use, modify, and distribute.
