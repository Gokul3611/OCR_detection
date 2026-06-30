"""
Data models for OCR detection results.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import time
import numpy as np


@dataclass
class OCRResult:
    """
    Represents a single detected text region from OCR.

    Attributes:
        text: The recognized text string.
        confidence: Confidence score from 0.0 to 1.0.
        bbox: The 4-corner polygon points from PaddleOCR
              [[x1,y1], [x2,y2], [x3,y3], [x4,y4]].
    """
    text: str
    confidence: float
    bbox: list

    @property
    def bbox_rect(self) -> tuple:
        """
        Convert the 4-corner polygon to an axis-aligned bounding rectangle.
        Returns (x, y, w, h) where (x, y) is the top-left corner.
        """
        points = np.array(self.bbox)
        x_min = int(np.min(points[:, 0]))
        y_min = int(np.min(points[:, 1]))
        x_max = int(np.max(points[:, 0]))
        y_max = int(np.max(points[:, 1]))
        return (x_min, y_min, x_max - x_min, y_max - y_min)

    @property
    def bbox_corners(self) -> tuple:
        """
        Get the top-left and bottom-right corners of the bounding box.
        Returns ((x1, y1), (x2, y2)).
        """
        points = np.array(self.bbox)
        x_min = int(np.min(points[:, 0]))
        y_min = int(np.min(points[:, 1]))
        x_max = int(np.max(points[:, 0]))
        y_max = int(np.max(points[:, 1]))
        return ((x_min, y_min), (x_max, y_max))

    @property
    def center(self) -> tuple:
        """Get the center point of the bounding box."""
        points = np.array(self.bbox)
        cx = int(np.mean(points[:, 0]))
        cy = int(np.mean(points[:, 1]))
        return (cx, cy)

    @property
    def confidence_level(self) -> str:
        """Categorize confidence as high/medium/low for color coding."""
        if self.confidence >= 0.85:
            return "high"
        elif self.confidence >= 0.70:
            return "medium"
        else:
            return "low"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for JSON export."""
        x, y, w, h = self.bbox_rect
        return {
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "confidence_level": self.confidence_level,
            "bbox_polygon": self.bbox,
            "bbox_rect": {"x": x, "y": y, "w": w, "h": h},
            "center": {"x": self.center[0], "y": self.center[1]},
        }

    def __str__(self) -> str:
        return f'"{self.text}" (confidence: {self.confidence:.2%}, level: {self.confidence_level})'


@dataclass
class DetectionFrame:
    """
    Bundles all OCR results from a single frame/image with metadata.

    Attributes:
        results: List of OCRResult objects detected in this frame.
        timestamp: Unix timestamp when detection was performed.
        frame_index: Sequential frame number (for video mode).
        processing_time_ms: Time taken for OCR processing in milliseconds.
        preprocessing_enabled: Whether preprocessing was applied.
    """
    results: List[OCRResult] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    frame_index: int = 0
    processing_time_ms: float = 0.0
    preprocessing_enabled: bool = False

    @property
    def count(self) -> int:
        """Number of detected text regions."""
        return len(self.results)

    @property
    def texts(self) -> List[str]:
        """Get all detected text strings."""
        return [r.text for r in self.results]

    @property
    def high_confidence_results(self) -> List[OCRResult]:
        """Get only high-confidence results (>= 0.85)."""
        return [r for r in self.results if r.confidence >= 0.85]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for JSON export."""
        return {
            "timestamp": self.timestamp,
            "frame_index": self.frame_index,
            "processing_time_ms": round(self.processing_time_ms, 2),
            "preprocessing_enabled": self.preprocessing_enabled,
            "total_detections": self.count,
            "results": [r.to_dict() for r in self.results],
        }

    def __str__(self) -> str:
        lines = [f"Detection Frame #{self.frame_index} — {self.count} results ({self.processing_time_ms:.1f}ms)"]
        for r in self.results:
            lines.append(f"  • {r}")
        return "\n".join(lines)