"""
Industrial image preprocessing pipeline for OCR.

Works in LAB/HSV color space to preserve color information
that PaddleOCR needs for accurate recognition.
"""

import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)


class Preprocessor:
    """
    Configurable image preprocessing pipeline for industrial OCR.

    Unlike naive grayscale conversion, this preserves color channels
    and applies enhancements only to the luminance channel.
    """

    def __init__(
        self,
        clahe: bool = True,
        denoise: bool = False,
        sharpen: bool = True,
        clahe_clip_limit: float = 2.5,
        clahe_grid_size: tuple = (8, 8),
    ):
        self.clahe = clahe
        self.denoise = denoise
        self.sharpen = sharpen
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_grid_size = clahe_grid_size

        logger.info(
            "Preprocessor initialized — clahe=%s, denoise=%s, sharpen=%s",
            clahe, denoise, sharpen,
        )

    def process(self, image: np.ndarray) -> np.ndarray:
        """
        Run preprocessing while preserving color information.

        Uses LAB color space: enhances the L (lightness) channel
        while keeping A and B (color) channels untouched.
        """
        if image is None:
            return image

        result = image.copy()

        # Convert BGR -> LAB so we can enhance lightness without losing color
        lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        # Step 1: CLAHE on lightness channel only — fixes uneven lighting
        if self.clahe:
            clahe = cv2.createCLAHE(
                clipLimit=self.clahe_clip_limit,
                tileGridSize=self.clahe_grid_size,
            )
            l_channel = clahe.apply(l_channel)

        # Step 2: Light denoise on lightness channel only
        if self.denoise:
            l_channel = cv2.fastNlMeansDenoising(l_channel, h=6)

        # Merge back and convert to BGR
        lab = cv2.merge([l_channel, a_channel, b_channel])
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # Step 3: Gentle sharpen on the full color image
        if self.sharpen:
            blurred = cv2.GaussianBlur(result, (0, 0), 2)
            result = cv2.addWeighted(result, 1.3, blurred, -0.3, 0)

        return result
