"""High-level Sobel API with input validation."""
from __future__ import annotations

import numpy as np


def _check_image(arr: np.ndarray) -> np.ndarray:
    """Validate and return a contiguous float32 2D array."""
    if not isinstance(arr, np.ndarray):
        raise TypeError("expected a numpy ndarray")
    if arr.ndim != 2:
        raise ValueError(f"expected 2D array, got {arr.ndim}D")
    if arr.dtype != np.float32:
        raise TypeError(f"expected float32 dtype, got {arr.dtype}")
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        raise ValueError(
            f"image must be at least 3x3, got {arr.shape[0]}x{arr.shape[1]}"
        )
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    return arr


def sobel(image: np.ndarray) -> np.ndarray:
    """Apply Sobel edge detection to a grayscale float32 image.

    Args:
        image: 2D float32 array (height, width), grayscale.

    Returns:
        2D float32 array, same shape. Border pixels are zero.
    """
    from . import _sobel

    image = _check_image(image)
    h, w = image.shape
    out = np.zeros_like(image)
    _sobel.sobel(image, out, w, h)
    return out
