"""Image input helpers. Images are returned as 8-bit RGB arrays."""

from os import PathLike

import cv2
import numpy as np


def load_image(source):
    """Load PNG, JPG, or TIFF data as an 8-bit RGB ``numpy.ndarray``.

    ``source`` may be a filesystem path, encoded image bytes, or a binary
    file-like object. Sixteen-bit integer images are scaled across their
    dtype's full range to 8-bit; alpha channels are discarded.
    """
    if isinstance(source, (str, PathLike)):
        try:
            encoded = np.fromfile(source, dtype=np.uint8)
        except (OSError, TypeError, ValueError) as exc:
            raise ValueError(f"Could not read image source: {source}") from exc
    elif isinstance(source, (bytes, bytearray, memoryview)):
        encoded = np.frombuffer(source, dtype=np.uint8)
    elif hasattr(source, "read"):
        data = source.read()
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise ValueError("Image file-like source must return bytes")
        encoded = np.frombuffer(data, dtype=np.uint8)
    else:
        raise ValueError("Image source must be a path, encoded bytes, or binary file")

    if encoded.size == 0:
        raise ValueError("Image source is empty")
    image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError("Image data is invalid or uses an unsupported format")
    if image.dtype == np.uint16:
        image = ((image.astype(np.uint32) + 128) // 257).astype(np.uint8)
    elif image.dtype != np.uint8:
        raise ValueError(f"Unsupported image bit depth: {image.dtype}")

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("Image must be grayscale, RGB, or RGBA")
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
