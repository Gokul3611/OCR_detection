"""
Utility functions for saving detection results and frames.
"""

import cv2
import json
import os
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")


def ensure_output_dir():
    """Create the output directory if it doesn't exist."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_annotated_frame(frame, prefix="capture"):
    """
    Save an annotated frame as a PNG image.

    Returns:
        Path to the saved file.
    """
    ensure_output_dir()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{prefix}_{timestamp}.png"
    filepath = os.path.join(OUTPUT_DIR, filename)
    cv2.imwrite(filepath, frame)
    logger.info("Saved frame: %s", filepath)
    return filepath


def save_detection_results(detection_frame, prefix="results"):
    """
    Save detection results as a JSON file.

    Returns:
        Path to the saved file.
    """
    ensure_output_dir()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{prefix}_{timestamp}.json"
    filepath = os.path.join(OUTPUT_DIR, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(detection_frame.to_dict(), f, indent=2, ensure_ascii=False)

    logger.info("Saved results: %s", filepath)
    return filepath


def setup_logging(level=logging.INFO):
    """Configure logging for the application."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
