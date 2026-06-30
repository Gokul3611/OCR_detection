import sys
import os
import argparse
import cv2

# Add src folder to system path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ocr_engine import OCREngine
from preprocessing import Preprocessor

def parse_args():
    parser = argparse.ArgumentParser(description="Terminal-only Industrial OCR CLI Utility")
    parser.add_argument("image", type=str, help="Path to the image file to analyze")
    parser.add_argument("--confidence", type=float, default=0.6, help="Minimum confidence threshold (0.0 to 1.0, default: 0.6)")
    parser.add_argument("--preprocess", action="store_true", help="Enable image preprocessing (off by default)")
    return parser.parse_args()

def main():
    args = parse_args()

    if not os.path.isfile(args.image):
        print(f"Error: File not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading OCR engine...")
    ocr = OCREngine(confidence_threshold=args.confidence)
    
    # Read the image
    frame = cv2.imread(args.image)
    if frame is None:
        print(f"Error: Failed to load image: {args.image}", file=sys.stderr)
        sys.exit(1)

    # Optionally preprocess
    if args.preprocess:
        print("Preprocessing image (contrast enhancement & sharpening)...")
        preprocessor = Preprocessor()
        ocr_input = preprocessor.process(frame)
    else:
        ocr_input = frame

    print(f"Running OCR detection on {os.path.basename(args.image)}...")
    detection = ocr.recognize_with_details(
        ocr_input,
        frame_index=1,
        preprocessing_enabled=args.preprocess,
    )

    print("\n" + "=" * 50)
    print(f"  OCR DETECTIONS ({detection.count} found in {detection.processing_time_ms:.1f}ms)")
    print("=" * 50)
    
    if detection.count == 0:
        print("  No text regions detected above the confidence threshold.")
    else:
        for idx, result in enumerate(detection.results, 1):
            x, y, w, h = result.bbox_rect
            print(f"  {idx:2d}. [{result.confidence:.0%}] {result.text:<25} (Pos: x={x}, y={y}, size={w}x{h})")
            
    print("=" * 50)

if __name__ == "__main__":
    main()
