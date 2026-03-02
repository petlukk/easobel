"""Input validation tests: dtype, shape, size, contiguity."""
import numpy as np
import pytest

import easobel


class TestDtypeErrors:
    def test_float64_rejected(self):
        img = np.zeros((10, 10), dtype=np.float64)
        with pytest.raises(TypeError, match="float32"):
            easobel.sobel(img)

    def test_int32_rejected(self):
        img = np.zeros((10, 10), dtype=np.int32)
        with pytest.raises(TypeError, match="float32"):
            easobel.sobel(img)

    def test_uint8_rejected(self):
        img = np.zeros((10, 10), dtype=np.uint8)
        with pytest.raises(TypeError, match="float32"):
            easobel.sobel(img)


class TestShapeErrors:
    def test_1d_rejected(self):
        img = np.zeros(100, dtype=np.float32)
        with pytest.raises(ValueError, match="2D"):
            easobel.sobel(img)

    def test_3d_rejected(self):
        img = np.zeros((10, 10, 3), dtype=np.float32)
        with pytest.raises(ValueError, match="2D"):
            easobel.sobel(img)


class TestSizeErrors:
    def test_2x2_rejected(self):
        img = np.zeros((2, 2), dtype=np.float32)
        with pytest.raises(ValueError, match="3x3"):
            easobel.sobel(img)

    def test_1x10_rejected(self):
        img = np.zeros((1, 10), dtype=np.float32)
        with pytest.raises(ValueError, match="3x3"):
            easobel.sobel(img)

    def test_10x1_rejected(self):
        img = np.zeros((10, 1), dtype=np.float32)
        with pytest.raises(ValueError, match="3x3"):
            easobel.sobel(img)

    def test_3x3_accepted(self):
        img = np.ones((3, 3), dtype=np.float32)
        result = easobel.sobel(img)
        assert result.shape == (3, 3)


class TestNonContiguous:
    def test_non_contiguous_handled(self):
        """Non-contiguous arrays should be copied internally."""
        full = np.random.rand(20, 20).astype(np.float32)
        img = full[::2, ::2]  # non-contiguous
        assert not img.flags["C_CONTIGUOUS"]
        result = easobel.sobel(img)
        assert result.shape == img.shape


class TestMTValidation:
    def test_dtype_rejected(self):
        img = np.zeros((10, 10), dtype=np.float64)
        with pytest.raises(TypeError, match="float32"):
            easobel.sobel_mt(img, num_threads=2)

    def test_shape_rejected(self):
        img = np.zeros(100, dtype=np.float32)
        with pytest.raises(ValueError, match="2D"):
            easobel.sobel_mt(img, num_threads=2)

    def test_size_rejected(self):
        img = np.zeros((2, 2), dtype=np.float32)
        with pytest.raises(ValueError, match="3x3"):
            easobel.sobel_mt(img, num_threads=2)
