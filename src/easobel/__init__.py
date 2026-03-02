"""easobel -- SIMD-accelerated Sobel edge detection."""

__version__ = "0.1.0"

from easobel._ops import sobel
from easobel._threading import sobel_mt

__all__ = ["sobel", "sobel_mt"]
