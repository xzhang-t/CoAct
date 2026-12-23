"""Utility functions for image loading, preprocessing, and base64 encoding/decoding."""

import base64
import io

from PIL import Image, ImageOps


def load_image(path: str) -> Image.Image:
    """Load an image from disk, applying EXIF orientation correction."""
    img = Image.open(path).convert("RGB")
    return ImageOps.exif_transpose(img)




def image_to_b64(image: Image.Image) -> str:
    """Encode a PIL Image to a base64 string (PNG format)."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")




# Gemini image models emit fixed resolution buckets only (no width/height
# parameter). Without an explicit aspect_ratio the model may switch buckets
# between calls of one sequence (observed: step 1 at 3:2, steps 2+ at 16:9),
# which reframes the scene and breaks the fixed-camera assumption downstream.
GEMINI_ASPECT_RATIOS = {
    "21:9": 21 / 9, "16:9": 16 / 9, "3:2": 3 / 2, "4:3": 4 / 3,
    "5:4": 5 / 4, "1:1": 1.0, "4:5": 4 / 5, "3:4": 3 / 4,
    "2:3": 2 / 3, "9:16": 9 / 16,
}


