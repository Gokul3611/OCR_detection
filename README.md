# Industrial OCR Detection

Real-time text detection system for industrial components using PaddleOCR. Point your camera at any text (labels, serial numbers, nameplates) and it detects and displays the text with bounding boxes.

## Setup

```bash
# Create virtual environment
python -m venv .venv

# Activate it
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Live Camera Mode
```bash
cd src
python main.py
```

### Single Image Mode
```bash
cd src
python main.py --image path/to/image.jpg
```

### Options
| Flag | Description |
|------|-------------|
| `--image PATH` | Run on a static image instead of camera |
| `--camera INDEX` | Camera device index (default: 0) |
| `--confidence VALUE` | Minimum confidence threshold (default: 0.6) |
| `--no-preprocess` | Disable image preprocessing |
| `--debug` | Enable debug logging |

## Keyboard Controls (during live mode)

| Key | Action |
|-----|--------|
| `Q` / `Esc` | Quit |
| `S` | Save screenshot + results to `output/` |
| `P` | Pause / Resume detection |
| `T` | Toggle preprocessing on/off |
| `+` | Increase confidence threshold |
| `-` | Decrease confidence threshold |

## Project Structure

```
OCR_Detection/
├── src/
│   ├── main.py            # Entry point — real-time detection loop
│   ├── camera.py           # Webcam / image capture
│   ├── ocr_engine.py       # PaddleOCR wrapper
│   ├── ocr_models.py       # Data classes (OCRResult, DetectionFrame)
│   ├── preprocessing.py    # Industrial image preprocessing
│   ├── visualizer.py       # Bounding box overlay renderer
│   └── utils.py            # Save/export utilities
├── config/                 # Configuration files
├── data/                   # Input data
├── models/                 # Model weights (auto-downloaded)
├── output/                 # Saved screenshots and results
└── requirements.txt
```
