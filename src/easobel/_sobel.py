"""Low-level ctypes bindings for the Sobel kernel."""
import ctypes

import numpy as np

from ._loader import load_library

_lib = load_library("sobel")

_lib.sobel.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int32,
    ctypes.c_int32,
]
_lib.sobel.restype = None


def sobel(
    input_arr: np.ndarray,
    out: np.ndarray,
    width: int,
    height: int,
) -> None:
    """Call the Sobel kernel: sobel(input, out, width, height)."""
    if input_arr.dtype != np.float32:
        raise TypeError("input: expected float32")
    if out.dtype != np.float32:
        raise TypeError("out: expected float32")
    _lib.sobel(
        input_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int32(int(width)),
        ctypes.c_int32(int(height)),
    )
