"""Multi-threaded Sobel via row-striped parallelism."""
from __future__ import annotations

import ctypes
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ._ops import _check_image

_pool: ThreadPoolExecutor | None = None
_pool_size: int = 0


def _get_pool(num_threads: int) -> ThreadPoolExecutor:
    global _pool, _pool_size
    if _pool is None or _pool_size != num_threads:
        if _pool is not None:
            _pool.shutdown(wait=False)
        _pool = ThreadPoolExecutor(max_workers=num_threads)
        _pool_size = num_threads
    return _pool


def sobel_mt(
    image: np.ndarray,
    num_threads: int | None = None,
) -> np.ndarray:
    """Multi-threaded Sobel edge detection.

    Splits interior rows across threads. Each thread calls the same
    SIMD kernel on a horizontal strip. ctypes releases the GIL.

    Args:
        image: 2D float32 array (height, width), grayscale.
        num_threads: Number of threads. Defaults to os.cpu_count().

    Returns:
        2D float32 array, same shape. Border pixels are zero.
    """
    from . import _sobel

    image = _check_image(image)
    if num_threads is None:
        num_threads = os.cpu_count() or 4
    h, w = image.shape
    out = np.zeros_like(image)

    interior_rows = h - 2  # rows 1..h-2
    if interior_rows <= 0 or num_threads <= 1:
        _sobel.sobel(image, out, w, h)
        return out

    base_in = image.ctypes.data
    base_out = out.ctypes.data
    lib = _sobel._lib
    sizeof_f32 = 4

    # Divide interior rows across threads
    strips = []
    rows_per = interior_rows // num_threads
    remainder = interior_rows % num_threads
    y = 1
    for t in range(num_threads):
        count = rows_per + (1 if t < remainder else 0)
        if count == 0:
            continue
        # Strip includes 1 row above and 1 row below for the stencil
        offset = (y - 1) * w  # start at row above first interior row
        strip_h = count + 2  # interior rows + top/bottom border
        strips.append((offset, strip_h))
        y += count

    def process_strip(offset: int, strip_h: int) -> None:
        in_p = ctypes.cast(
            base_in + offset * sizeof_f32, ctypes.POINTER(ctypes.c_float)
        )
        out_p = ctypes.cast(
            base_out + offset * sizeof_f32, ctypes.POINTER(ctypes.c_float)
        )
        lib.sobel(in_p, out_p, ctypes.c_int32(w), ctypes.c_int32(strip_h))

    pool = _get_pool(num_threads)
    futures = [pool.submit(process_strip, *s) for s in strips]
    for f in futures:
        f.result()  # propagate exceptions

    return out
