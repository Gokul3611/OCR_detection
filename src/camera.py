"""
Camera module — handles video capture from webcam or image files.

Uses DirectShow (CAP_DSHOW) backend on Windows for reliability.
"""

import cv2
import time
import logging
import os
import platform

logger = logging.getLogger(__name__)


class Camera:
    """
    Video capture wrapper supporting live camera and static image input.
    """

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        image_path: str = None,
    ):
        self.image_path = image_path
        self.static_image = None
        self.cap = None
        self.frame_count = 0
        self._fps_start_time = time.time()
        self._fps = 0.0

        if image_path:
            # Static image mode
            if not os.path.isfile(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}")

            self.static_image = cv2.imread(image_path)
            if self.static_image is None:
                raise RuntimeError(f"Failed to load image: {image_path}")

            logger.info("Camera initialized in IMAGE mode: %s", image_path)
        else:
            # Live camera mode — use DirectShow on Windows to avoid MSMF issues
            if platform.system() == "Windows":
                logger.info("Using DirectShow backend (Windows)")
                self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            else:
                self.cap = cv2.VideoCapture(camera_index)

            if not self.cap.isOpened():
                raise RuntimeError(
                    f"Unable to open camera (index {camera_index}). "
                    "Make sure your webcam is connected and not in use by another app."
                )

            # Set resolution
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

            # Warmup — discard first few frames (camera auto-exposure needs time)
            logger.info("Camera warmup...")
            for _ in range(5):
                self.cap.read()

            actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            logger.info(
                "Camera ready (index %d, %dx%d)",
                camera_index, actual_w, actual_h,
            )

    @property
    def is_image_mode(self) -> bool:
        return self.static_image is not None

    @property
    def fps(self) -> float:
        return self._fps

    def get_frame(self):
        """Capture a single frame with retry on failure."""
        if self.static_image is not None:
            self.frame_count += 1
            return self.static_image.copy()

        if self.cap is None:
            return None

        # Try up to 3 times if a frame grab fails
        for attempt in range(3):
            ret, frame = self.cap.read()
            if ret and frame is not None:
                self.frame_count += 1
                self._update_fps()
                return frame
            logger.warning("Frame grab failed (attempt %d/3)", attempt + 1)
            time.sleep(0.05)

        logger.error("Failed to capture frame after 3 attempts")
        return None

    def stream(self):
        """Generator that yields frames continuously."""
        consecutive_failures = 0
        while True:
            frame = self.get_frame()
            if frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 10:
                    logger.error("Too many consecutive failures, stopping stream")
                    break
                continue
            consecutive_failures = 0
            yield frame

    def _update_fps(self):
        if self.frame_count % 30 == 0:
            now = time.time()
            elapsed = now - self._fps_start_time
            if elapsed > 0:
                self._fps = 30.0 / elapsed
            self._fps_start_time = now

    def release(self):
        """Release camera resources."""
        if self.cap is not None:
            self.cap.release()
            logger.info("Camera released")