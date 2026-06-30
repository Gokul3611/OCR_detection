"""
Visualizer — Google Lens-style overlay renderer for OCR detections.

Renders bounding boxes, text labels, confidence indicators, and status
information onto camera frames for a real-time visual experience.
"""

import cv2
import numpy as np
from typing import List, Optional
from ocr_models import OCRResult, DetectionFrame


# ── Color Palette (BGR format for OpenCV) ────────────────────────────────────

# Confidence-based colors
COLOR_HIGH = (0, 200, 80)       # Green — high confidence (≥ 0.85)
COLOR_MEDIUM = (0, 200, 255)    # Yellow/Amber — medium confidence (≥ 0.70)
COLOR_LOW = (0, 80, 255)        # Red — low confidence (< 0.70)

# UI colors
COLOR_BG_DARK = (30, 30, 30)           # Dark background
COLOR_BG_PANEL = (40, 40, 40)          # Side panel background
COLOR_TEXT_WHITE = (255, 255, 255)      # White text
COLOR_TEXT_GRAY = (180, 180, 180)       # Gray secondary text
COLOR_ACCENT = (255, 160, 0)           # Blue accent (BGR)
COLOR_CORNER = (255, 200, 50)          # Cyan corners

# Transparency
OVERLAY_ALPHA = 0.3
BOX_ALPHA = 0.15


def get_confidence_color(confidence: float) -> tuple:
    """Get BGR color based on confidence level."""
    if confidence >= 0.85:
        return COLOR_HIGH
    elif confidence >= 0.70:
        return COLOR_MEDIUM
    else:
        return COLOR_LOW


class Visualizer:
    """
    Renders Google Lens-style visual overlays on camera frames.

    Features:
    - Semi-transparent bounding boxes with corner markers
    - Text labels with confidence indicators
    - Status bar with FPS, detection count, timestamp
    - Side results panel listing all detected text
    """

    def __init__(
        self,
        corner_length: int = 20,
        corner_thickness: int = 3,
        box_thickness: int = 2,
        font_scale: float = 0.55,
        show_status_bar: bool = True,
        show_results_panel: bool = True,
        panel_width: int = 320,
    ):
        self.corner_length = corner_length
        self.corner_thickness = corner_thickness
        self.box_thickness = box_thickness
        self.font_scale = font_scale
        self.show_status_bar = show_status_bar
        self.show_results_panel = show_results_panel
        self.panel_width = panel_width
        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def render(
        self,
        frame: np.ndarray,
        detection: Optional[DetectionFrame] = None,
        fps: float = 0.0,
        paused: bool = False,
        preprocessing_on: bool = False,
        confidence_threshold: float = 0.6,
    ) -> np.ndarray:
        """
        Render the full visual overlay onto a frame.

        Args:
            frame: Input BGR frame to draw on.
            detection: DetectionFrame with OCR results (can be None).
            fps: Current camera FPS.
            paused: Whether detection is paused.
            preprocessing_on: Whether preprocessing is active.
            confidence_threshold: Current confidence threshold value.

        Returns:
            Annotated frame with all overlays.
        """
        canvas = frame.copy()
        results = detection.results if detection else []

        # Draw bounding boxes and labels on each detection
        for result in results:
            self._draw_detection(canvas, result)

        # Draw status bar at the top
        if self.show_status_bar:
            self._draw_status_bar(
                canvas, detection, fps, paused,
                preprocessing_on, confidence_threshold,
            )

        # Draw results panel on the right side
        if self.show_results_panel and results:
            canvas = self._draw_results_panel(canvas, results)

        # Draw help hint at the bottom
        self._draw_help_hint(canvas, paused)

        return canvas

    def _draw_detection(self, canvas: np.ndarray, result: OCRResult):
        """Draw a single detection with bounding box, corners, and label."""
        color = get_confidence_color(result.confidence)
        (top_left, bottom_right) = result.bbox_corners
        x1, y1 = top_left
        x2, y2 = bottom_right

        # Draw semi-transparent filled rectangle
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, BOX_ALPHA, canvas, 1 - BOX_ALPHA, 0, canvas)

        # Draw border rectangle
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)

        # Draw corner markers (L-shaped)
        cl = self.corner_length
        ct = self.corner_thickness

        # Top-left corner
        cv2.line(canvas, (x1, y1), (x1 + cl, y1), color, ct)
        cv2.line(canvas, (x1, y1), (x1, y1 + cl), color, ct)

        # Top-right corner
        cv2.line(canvas, (x2, y1), (x2 - cl, y1), color, ct)
        cv2.line(canvas, (x2, y1), (x2, y1 + cl), color, ct)

        # Bottom-left corner
        cv2.line(canvas, (x1, y2), (x1 + cl, y2), color, ct)
        cv2.line(canvas, (x1, y2), (x1, y2 - cl), color, ct)

        # Bottom-right corner
        cv2.line(canvas, (x2, y2), (x2 - cl, y2), color, ct)
        cv2.line(canvas, (x2, y2), (x2, y2 - cl), color, ct)

        # Draw text label above the bounding box
        self._draw_label(canvas, result, x1, y1, color)

    def _draw_label(self, canvas: np.ndarray, result: OCRResult, x: int, y: int, color: tuple):
        """Draw a text label with background pill above a detection."""
        label = f"{result.text}  {result.confidence:.0%}"
        font_scale = self.font_scale
        thickness = 1

        # Measure text size
        (text_w, text_h), baseline = cv2.getTextSize(label, self.font, font_scale, thickness)

        # Label position — above the bounding box
        label_y = y - 10
        if label_y - text_h - 10 < 0:
            label_y = y + text_h + 15  # Move below if too close to top

        # Draw background pill
        pad_x, pad_y = 8, 5
        bg_x1 = x
        bg_y1 = label_y - text_h - pad_y
        bg_x2 = x + text_w + 2 * pad_x
        bg_y2 = label_y + pad_y

        # Rounded rectangle background
        overlay = canvas.copy()
        cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
        cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)

        # Draw text
        cv2.putText(
            canvas, label,
            (x + pad_x, label_y),
            self.font, font_scale, COLOR_TEXT_WHITE, thickness, cv2.LINE_AA,
        )

    def _draw_status_bar(
        self, canvas: np.ndarray, detection: Optional[DetectionFrame],
        fps: float, paused: bool, preprocessing_on: bool,
        confidence_threshold: float,
    ):
        """Draw a status bar at the top of the frame."""
        h, w = canvas.shape[:2]
        bar_height = 40

        # Dark semi-transparent bar
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_height), COLOR_BG_DARK, -1)
        cv2.addWeighted(overlay, 0.8, canvas, 0.2, 0, canvas)

        y_text = 27
        x_offset = 15

        # Title
        cv2.putText(
            canvas, "INDUSTRIAL OCR",
            (x_offset, y_text), self.font, 0.55, COLOR_ACCENT, 2, cv2.LINE_AA,
        )
        x_offset += 185

        # Separator
        cv2.line(canvas, (x_offset, 8), (x_offset, bar_height - 8), COLOR_TEXT_GRAY, 1)
        x_offset += 15

        # FPS
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(canvas, fps_text, (x_offset, y_text), self.font, 0.45, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
        x_offset += 100

        # Detection count
        count = detection.count if detection else 0
        count_color = COLOR_HIGH if count > 0 else COLOR_TEXT_GRAY
        count_text = f"Detections: {count}"
        cv2.putText(canvas, count_text, (x_offset, y_text), self.font, 0.45, count_color, 1, cv2.LINE_AA)
        x_offset += 140

        # Processing time
        if detection:
            time_text = f"OCR: {detection.processing_time_ms:.0f}ms"
            cv2.putText(canvas, time_text, (x_offset, y_text), self.font, 0.45, COLOR_TEXT_WHITE, 1, cv2.LINE_AA)
            x_offset += 120

        # Confidence threshold
        thresh_text = f"Conf: {confidence_threshold:.0%}"
        cv2.putText(canvas, thresh_text, (x_offset, y_text), self.font, 0.45, COLOR_MEDIUM, 1, cv2.LINE_AA)
        x_offset += 100

        # Preprocessing indicator
        if preprocessing_on:
            cv2.putText(canvas, "[PREPROCESS]", (x_offset, y_text), self.font, 0.45, COLOR_HIGH, 1, cv2.LINE_AA)
            x_offset += 130

        # Paused indicator
        if paused:
            cv2.putText(canvas, "[PAUSED]", (x_offset, y_text), self.font, 0.55, COLOR_LOW, 2, cv2.LINE_AA)

    def _draw_results_panel(self, canvas: np.ndarray, results: List[OCRResult]) -> np.ndarray:
        """Draw a side panel listing all detected text with confidence scores."""
        h, w = canvas.shape[:2]
        panel_w = self.panel_width

        # Create extended canvas with panel
        extended = np.zeros((h, w + panel_w, 3), dtype=np.uint8)
        extended[:, :w] = canvas
        extended[:, w:] = np.array(COLOR_BG_PANEL, dtype=np.uint8)

        # Panel header
        header_y = 35
        cv2.putText(
            extended, "DETECTED TEXT",
            (w + 15, header_y), self.font, 0.55, COLOR_ACCENT, 2, cv2.LINE_AA,
        )

        # Separator line
        cv2.line(extended, (w + 10, header_y + 10), (w + panel_w - 10, header_y + 10), COLOR_TEXT_GRAY, 1)

        # List results
        y_pos = header_y + 40
        max_results = (h - y_pos - 20) // 55  # Max results that fit

        for i, result in enumerate(results[:max_results]):
            color = get_confidence_color(result.confidence)

            # Confidence dot
            cv2.circle(extended, (w + 20, y_pos - 4), 5, color, -1)

            # Text (truncated if too long)
            display_text = result.text
            if len(display_text) > 25:
                display_text = display_text[:22] + "..."
            cv2.putText(
                extended, display_text,
                (w + 32, y_pos), self.font, 0.48, COLOR_TEXT_WHITE, 1, cv2.LINE_AA,
            )

            # Confidence percentage
            conf_text = f"{result.confidence:.1%}"
            cv2.putText(
                extended, conf_text,
                (w + 32, y_pos + 20), self.font, 0.38, color, 1, cv2.LINE_AA,
            )

            y_pos += 55

        # Show remaining count if truncated
        remaining = len(results) - max_results
        if remaining > 0:
            cv2.putText(
                extended, f"+{remaining} more...",
                (w + 20, y_pos + 10), self.font, 0.40, COLOR_TEXT_GRAY, 1, cv2.LINE_AA,
            )

        return extended

    def _draw_help_hint(self, canvas: np.ndarray, paused: bool):
        """Draw keyboard shortcut hints at the bottom of the frame."""
        h, w = canvas.shape[:2]
        bar_height = 28

        # Semi-transparent bar at bottom
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, h - bar_height), (w, h), COLOR_BG_DARK, -1)
        cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0, canvas)

        hint = "Q:Quit  S:Screenshot  P:Pause  T:Preprocess  +/-:Threshold"
        cv2.putText(
            canvas, hint,
            (15, h - 8), self.font, 0.38, COLOR_TEXT_GRAY, 1, cv2.LINE_AA,
        )
