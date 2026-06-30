"""
OCR Engine — PaddleOCR wrapper for industrial text detection.

Uses PP-OCRv4 with optimized settings for maximum accuracy.
"""

import logging
import time
import numpy as np
from paddleocr import PaddleOCR
from ocr_models import OCRResult, DetectionFrame

logger = logging.getLogger(__name__)


class OCREngine:
    """
    PaddleOCR-based text detection and recognition engine.

    Uses PP-OCRv4 models for best accuracy on industrial text.
    """

    def __init__(
        self,
        lang: str = "en",
        confidence_threshold: float = 0.5,
        use_angle_cls: bool = True,
        use_gpu: bool = False,
    ):
        self.confidence_threshold = confidence_threshold
        self.lang = lang

        logger.info(
            "Initializing PaddleOCR PP-OCRv4 (lang=%s, threshold=%.2f, angle_cls=%s)",
            lang, confidence_threshold, use_angle_cls,
        )

        self.ocr = PaddleOCR(
            use_angle_cls=use_angle_cls,
            lang=lang,
            use_gpu=use_gpu,
            show_log=False,
            # PP-OCRv4 for best accuracy
            ocr_version="PP-OCRv4",
            # Detection settings for better accuracy
            det_db_thresh=0.3,
            det_db_box_thresh=0.5,
            det_db_unclip_ratio=1.8,
            # Recognition settings
            rec_batch_num=6,
            # Better handling of rotated/angled text
            det_limit_side_len=1920,
        )

        logger.info("PaddleOCR PP-OCRv4 engine ready")

    def recognize(self, image: np.ndarray) -> list:
        """
        Run OCR on an image and return a list of OCRResult objects.
        """
        if image is None:
            logger.warning("Received None image, returning empty results")
            return []

        raw_result = self.ocr.ocr(image, cls=True)
        results = self._parse_result(raw_result)

        logger.debug("Detected %d text regions (after filtering)", len(results))
        return results

    def recognize_with_details(
        self, image: np.ndarray, frame_index: int = 0, preprocessing_enabled: bool = False
    ) -> DetectionFrame:
        """
        Run OCR and return a full DetectionFrame with timing metadata.
        """
        start_time = time.time()
        results = self.recognize(image)
        elapsed_ms = (time.time() - start_time) * 1000

        detection = DetectionFrame(
            results=results,
            frame_index=frame_index,
            processing_time_ms=elapsed_ms,
            preprocessing_enabled=preprocessing_enabled,
        )

        logger.debug("Frame #%d: %d detections in %.1fms", frame_index, detection.count, elapsed_ms)
        return detection

    def _parse_result(self, raw_result) -> list:
        """
        Convert PaddleOCR raw output into a list of OCRResult objects.
        Filters out results below the confidence threshold.
        """
        results = []

        if raw_result is None:
            return results

        if len(raw_result) == 0:
            return results

        lines = raw_result[0]

        if lines is None:
            return results

        for line in lines:
            if line is None:
                continue

            if len(line) != 2:
                continue

            bbox = line[0]
            text = line[1][0]
            confidence = float(line[1][1])

            # Apply confidence threshold filter
            if confidence < self.confidence_threshold:
                logger.debug(
                    "Filtered out: '%s' (%.2f < %.2f)",
                    text, confidence, self.confidence_threshold,
                )
                continue

            results.append(
                OCRResult(
                    text=text,
                    confidence=confidence,
                    bbox=bbox,
                )
            )

        return results

    def set_confidence_threshold(self, threshold: float):
        """Update the confidence threshold for filtering."""
        self.confidence_threshold = max(0.0, min(1.0, threshold))
        logger.info("Confidence threshold set to %.2f", self.confidence_threshold)