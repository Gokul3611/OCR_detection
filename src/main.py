"""
Industrial OCR Detection — Main Application

Real-time text detection from camera feed using PaddleOCR.
Draws bounding boxes around detected text and displays results.

Controls:
    q — Quit
    s — Save screenshot + results to output/
    p — Pause/Resume detection
    t — Toggle preprocessing on/off
    + — Increase confidence threshold
    - — Decrease confidence threshold

Usage:
    python main.py                     # Live camera mode
    python main.py --image path.jpg    # Single image mode
"""

import sys
import os
import argparse
import cv2
import logging
import time

# Add src to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from camera import Camera
from ocr_engine import OCREngine
from preprocessing import Preprocessor
from visualizer import Visualizer
from utils import save_annotated_frame, save_detection_results, setup_logging

logger = logging.getLogger(__name__)

# How many frames to skip between OCR runs (OCR is slow, no need to run every frame)
OCR_EVERY_N_FRAMES = 3


def parse_args():
    parser = argparse.ArgumentParser(description="Industrial OCR Detection")
    parser.add_argument("--image", type=str, default=None, help="Path to an image file (skip camera)")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument("--confidence", type=float, default=0.6, help="Min confidence threshold (default: 0.6)")
    parser.add_argument("--preprocess", action="store_true", help="Enable image preprocessing (off by default)")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(logging.DEBUG if args.debug else logging.INFO)

    logger.info("=" * 60)
    logger.info("  INDUSTRIAL OCR DETECTION")
    logger.info("=" * 60)

    # ── Initialize components ────────────────────────────────────
    logger.info("Loading OCR engine (this may take a moment on first run)...")
    ocr = OCREngine(confidence_threshold=args.confidence)

    preprocessor = Preprocessor()
    preprocessing_on = args.preprocess

    visualizer = Visualizer(show_results_panel=False)

    try:
        camera = Camera(camera_index=args.camera, image_path=args.image)
    except (RuntimeError, FileNotFoundError) as e:
        logger.error("Camera error: %s", e)
        sys.exit(1)

    logger.info("All components loaded. Starting detection...")
    if not camera.is_image_mode:
        logger.info("Controls: Q=Quit  S=Screenshot  P=Pause  T=Preprocess  +/-=Threshold")

    # ── Main loop ────────────────────────────────────────────────
    paused = False
    frame_index = 0
    latest_detection = None
    window_name = "Industrial OCR Detection"

    for frame in camera.stream():
        frame_index += 1

        # Run OCR on every Nth frame (or always for static images)
        run_ocr = (not paused) and (camera.is_image_mode or frame_index % OCR_EVERY_N_FRAMES == 1)

        if run_ocr:
            # Optionally preprocess
            if preprocessing_on:
                ocr_input = preprocessor.process(frame)
            else:
                ocr_input = frame

            latest_detection = ocr.recognize_with_details(
                ocr_input,
                frame_index=frame_index,
                preprocessing_enabled=preprocessing_on,
            )

            # Print detected text to console
            if latest_detection.count > 0:
                print(f"\n--- Frame #{frame_index} — {latest_detection.count} detections ---")
                for r in latest_detection.results:
                    print(f"  [{r.confidence:.0%}] {r.text}")

        # Render overlays on the display frame
        display = visualizer.render(
            frame,
            detection=latest_detection,
            fps=camera.fps,
            paused=paused,
            preprocessing_on=preprocessing_on,
            confidence_threshold=ocr.confidence_threshold,
        )

        cv2.imshow(window_name, display)

        # ── Handle keyboard input ────────────────────────────────
        # For static image: wait indefinitely; for camera: wait 1ms
        wait_time = 0 if camera.is_image_mode else 1
        key = cv2.waitKey(wait_time) & 0xFF

        if key == ord("q") or key == 27 or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:  # q, Esc, or X button
            logger.info("Quitting...")
            break

        elif key == ord("s"):
            # Save screenshot and results
            img_path = save_annotated_frame(display)
            print(f"Screenshot saved: {img_path}")
            if latest_detection:
                json_path = save_detection_results(latest_detection)
                print(f"Results saved: {json_path}")

        elif key == ord("p"):
            paused = not paused
            state = "PAUSED" if paused else "RUNNING"
            print(f"Detection {state}")

        elif key == ord("t"):
            preprocessing_on = not preprocessing_on
            state = "ON" if preprocessing_on else "OFF"
            print(f"Preprocessing {state}")

        elif key == ord("+") or key == ord("="):
            new_thresh = min(1.0, ocr.confidence_threshold + 0.05)
            ocr.set_confidence_threshold(new_thresh)
            print(f"Confidence threshold: {ocr.confidence_threshold:.0%}")

        elif key == ord("-"):
            new_thresh = max(0.0, ocr.confidence_threshold - 0.05)
            ocr.set_confidence_threshold(new_thresh)
            print(f"Confidence threshold: {ocr.confidence_threshold:.0%}")

    # ── Cleanup ──────────────────────────────────────────────────
    camera.release()
    cv2.destroyAllWindows()
    logger.info("Shutdown complete.")


if __name__ == "__main__":
    main()