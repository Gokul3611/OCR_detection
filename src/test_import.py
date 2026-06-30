from paddleocr import PaddleOCR
ocr = PaddleOCR(
    use_textline_orientation=True,
    lang="en"
)
print("PaddleOCR loaded successfully.")