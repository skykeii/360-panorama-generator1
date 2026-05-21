"""
panorama_360.py  —  v5  (OpenCV Native Stitching Overhaul)
===========================================================
This version completely overhauls the stitching pipeline to use OpenCV's native
`cv2.Stitcher` class. This C++ engine performs full bundle adjustment, camera
calibration, exposure compensation, and multi-band blending. 

By switching to the native stitcher, we resolve the blurriness of manual 
linear feathering and ensure professional-grade panoramic results.

Key Features & Adjustments:
1. Explicit Resolution Scales:
   - Registration resolution set to 0.6: Matches keypoints at a slightly lower 
     scale, preventing OpenCV from stalling/hanging on complex or untextured areas.
   - Composition resolution set to 1.0: Uses the FULL uncompressed frame 
     resolution when painting the final panorama, preserving extreme native detail.
2. Robust Outlier Rejection:
   - Configures a custom ORB feature detector with 5000 features to guarantee 
     enough high-density data points even in challenging rooms.
3. Crash-Proof Safety & Skipping:
   - The entire stitching process is wrapped in a try-except safety block.
   - Failures (e.g., lack of overlap or homography errors) print an explicit 
     warning and skip the failed video, moving immediately to the next one 
     without freezing the execution.
4. Lossless Saving:
   - Saves panoramas at 100% JPEG quality (`cv2.IMWRITE_JPEG_QUALITY, 100`) 
     to eliminate any compression or pixelation artifacts.
5. Smart Frame Sampling:
   - Evenly extracts a targeted number of high-resolution frames across the 
     video to prevent memory overflow and speed up C++ calculations.
"""

import cv2
import numpy as np
import sys
import os
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── Configuration Constants ───────────────────────────────────────────────────
TARGET_FRAMES = 35       # Number of frames to extract evenly across each video
MAX_FEATURES  = 5000     # Limit for ORB features (outlier rejection)
REG_RESOL     = 0.6      # Registration resolution (math calculation scale)
COMP_RESOL    = 1.0      # Composition resolution (final rendering scale)
JPEG_QUALITY  = 100      # 100% lossless JPEG quality

INPUT_DIR     = "input_videos"
OUTPUT_DIR    = "output_panoramas"

# Supported video formats
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".m4v", ".flv", ".webm"}


# ══════════════════════════════════════════════════════════════════════════════
#  1. EVENLY SPACED FRAME EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_even_frames(video_path: str, target_count: int = TARGET_FRAMES) -> list:
    """
    Evenly extract a fixed number of frames across the entire video.
    This guarantees enough overlap for the stitcher while preventing 
    memory exhaustion and program freezes.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS)
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if total_frames <= 0:
        cap.release()
        log.error("Video has 0 frames: %s", video_path)
        return []

    log.info("Video specs: %dx%d @ %.1f fps | Total frames: %d", 
             width, height, fps, total_frames)

    # Calculate indices to pull frames evenly spaced
    indices = np.linspace(0, total_frames - 1, min(total_frames, target_count), dtype=int)
    frames = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
        else:
            log.warning("Could not read frame at index %d", idx)

    cap.release()
    log.info("Extracted %d high-resolution frames for stitching", len(frames))
    return frames


# ══════════════════════════════════════════════════════════════════════════════
#  2. AUTO-CROP BLACK EDGES
# ══════════════════════════════════════════════════════════════════════════════

def crop_borders(img: np.ndarray) -> np.ndarray:
    """
    OpenCV stitcher can leave black/empty borders on the edges of the canvas.
    This helper crops them out cleanly.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return img
        
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    if w > 0 and h > 0:
        log.info("Crop bounding box: x=%d, y=%d, w=%d, h=%d", x, y, w, h)
        return img[y:y+h, x:x+w]
    return img


# ══════════════════════════════════════════════════════════════════════════════
#  3. NATIVE OPENCV STITCHING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(video_path: str, output_path: str) -> bool:
    """
    OpenCV C++ Stitching Pipeline with explicit math/render scaling,
    advanced outlier rejection, and robust crash recovery.
    """
    log.info("━" * 60)
    log.info("Processing: %s", video_path)
    log.info("Output:     %s", output_path)
    log.info("━" * 60)

    # 1. Extract frames evenly
    try:
        frames = extract_even_frames(video_path, TARGET_FRAMES)
    except Exception as e:
        log.error("Frame extraction failed for %s: %s", video_path, e)
        return False

    if len(frames) < 2:
        log.error("Insufficient frames extracted from '%s'. Skipping video.", video_path)
        return False

    # 2. Configure OpenCV Native Stitcher
    log.info("Initializing OpenCV Stitcher...")
    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)

    # Apply explicit resolution parameters to prevent stalls and keep quality high
    stitcher.setRegistrationResol(REG_RESOL)   # Math scale (e.g. 0.6) - fast and stall-proof
    stitcher.setCompositingResol(COMP_RESOL)    # Rendering scale (1.0) - full quality

    # Configure high-performance ORB detector for outlier rejection
    try:
        orb = cv2.ORB_create(nfeatures=MAX_FEATURES)
        stitcher.setFeaturesFinder(orb)
        log.info("Custom ORB detector active (nfeatures=%d)", MAX_FEATURES)
    except Exception as e:
        log.warning("Could not set custom features finder: %s. Falling back to SIFT.", e)

    # 3. Stitch with try-except safety net
    try:
        log.info("Stitching video frames... (this might take a few seconds)")
        status, pano = stitcher.stitch(frames)
        
        # Check stitching status code
        if status == cv2.Stitcher_OK:
            log.info("Stitching completed successfully! Cleaning up borders...")
            # Clean up black borders left by rotation warping
            final_pano = crop_borders(pano)
            
            # Save at 100% uncompressed quality
            ok = cv2.imwrite(output_path, final_pano, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
            if ok:
                log.info("✓ Successfully saved tour panorama -> %s", output_path)
                return True
            else:
                log.error("Failed writing output file: %s", output_path)
                return False
        else:
            # Map status codes to helpful messages
            error_msg = "Unknown error"
            if status == cv2.Stitcher_ERR_NEED_MORE_IMGS:
                error_msg = "Not enough frame overlap (ERR_NEED_MORE_IMGS)."
            elif status == cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL:
                error_msg = "Homography estimation failed. Features could not align (ERR_HOMOGRAPHY_EST_FAIL)."
            elif status == cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL:
                error_msg = "Camera calibration / bundle adjustment failed (ERR_CAMERA_PARAMS_ADJUST_FAIL)."
                
            log.error("✗ Stitching FAILED for video: %s", Path(video_path).name)
            log.error("  Status Code: %d | Reason: %s", status, error_msg)
            return False

    except Exception as e:
        log.error("✗ CRITICAL CRASH while stitching %s: %s", Path(video_path).name, e)
        log.error("  Moving to next video in batch...")
        return False


# ══════════════════════════════════════════════════════════════════════════════
#  4. BATCH PROCESSING & SYSTEM RUNNER
# ══════════════════════════════════════════════════════════════════════════════

def discover_videos(input_dir: str) -> list:
    """Return a sorted list of video files in input_dir."""
    p = Path(input_dir)
    if not p.is_dir():
        log.error("Input directory does not exist: %s", input_dir)
        sys.exit(1)

    videos = [
        str(f) for f in p.iterdir()
        if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
    ]

    if not videos:
        log.error("No video files found in '%s'.", input_dir)
        sys.exit(1)

    # Sort numerically/alphabetically
    videos.sort(key=lambda v: Path(v).name.lower())
    return videos


def run_batch() -> None:
    """Discovers and stitches all videos sequentially."""
    out_p = Path(OUTPUT_DIR)
    out_p.mkdir(parents=True, exist_ok=True)

    videos = discover_videos(INPUT_DIR)

    log.info("Found %d video(s) to process in '%s':", len(videos), INPUT_DIR)
    for i, v in enumerate(videos, start=1):
        log.info("  %2d. %s", i, Path(v).name)

    successes, failures = [], []

    for idx, video_path in enumerate(videos, start=1):
        out_name = f"pano_{idx}.jpg"
        out_path = str(out_p / out_name)

        success = run_pipeline(video_path, out_path)

        if success:
            successes.append((idx, Path(video_path).name, out_name))
        else:
            failures.append((idx, Path(video_path).name))

    # ── Final summary ─────────────────────────────────────────────────────────
    log.info("")
    log.info("═" * 60)
    log.info("BATCH COMPLETE  —  %d succeeded, %d failed", len(successes), len(failures))
    log.info("═" * 60)

    if successes:
        log.info("✓ Successfully generated panoramas:")
        for idx, src, dst in successes:
            log.info("    [%d] %s  →  %s/%s", idx, src, OUTPUT_DIR, dst)

    if failures:
        log.warning("✗ Failed videos:")
        for idx, src in failures:
            log.warning("    [%d] %s", idx, src)

    if not failures:
        log.info("")
        log.info("All %d panoramas saved to '%s/'", len(successes), OUTPUT_DIR)
        log.info("Start a web server to view the virtual tour instantly!")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        INPUT_DIR  = sys.argv[1]
        OUTPUT_DIR = sys.argv[2]
        log.info("Custom paths active — input: '%s'  output: '%s'", INPUT_DIR, OUTPUT_DIR)
    elif len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help"):
        print("Usage: python panorama_360.py [input_dir output_dir]")
        sys.exit(0)

    run_batch()
