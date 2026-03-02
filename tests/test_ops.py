"""Correctness tests: easobel vs numpy reference Sobel."""
import numpy as np
import pytest

import easobel

ATOL = 1e-4

SIZES = [
    (8, 8),
    (64, 64),
    (100, 100),
    (101, 73),
    (1280, 720),
    (1920, 1080),
]


def _rand_image(w, h, seed=42):
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.random((h, w), dtype=np.float32)


def _numpy_sobel(img):
    """Reference Sobel: L1 norm, zero-padded border."""
    gx = (
        img[:-2, 2:]
        - img[:-2, :-2]
        + 2.0 * (img[1:-1, 2:] - img[1:-1, :-2])
        + img[2:, 2:]
        - img[2:, :-2]
    )
    gy = (
        img[2:, :-2]
        - img[:-2, :-2]
        + 2.0 * (img[2:, 1:-1] - img[:-2, 1:-1])
        + img[2:, 2:]
        - img[:-2, 2:]
    )
    out = np.zeros_like(img)
    out[1:-1, 1:-1] = np.abs(gx) + np.abs(gy)
    return out


class TestSobel:
    @pytest.mark.parametrize("w,h", SIZES)
    def test_vs_numpy(self, w, h):
        img = _rand_image(w, h)
        got = easobel.sobel(img)
        expected = _numpy_sobel(img)
        assert got.shape == expected.shape
        np.testing.assert_allclose(
            got[1:-1, 1:-1], expected[1:-1, 1:-1], atol=ATOL
        )

    def test_border_is_zero(self):
        img = _rand_image(64, 64)
        got = easobel.sobel(img)
        assert np.all(got[0, :] == 0)
        assert np.all(got[-1, :] == 0)
        assert np.all(got[:, 0] == 0)
        assert np.all(got[:, -1] == 0)

    def test_output_shape(self):
        img = _rand_image(100, 50)
        got = easobel.sobel(img)
        assert got.shape == (50, 100)
        assert got.dtype == np.float32


class TestSobelMT:
    @pytest.mark.parametrize("w,h", SIZES)
    def test_matches_st(self, w, h):
        img = _rand_image(w, h)
        st = easobel.sobel(img)
        mt = easobel.sobel_mt(img, num_threads=2)
        np.testing.assert_allclose(mt, st, atol=1e-6)

    def test_4_threads(self):
        img = _rand_image(1280, 720)
        st = easobel.sobel(img)
        mt = easobel.sobel_mt(img, num_threads=4)
        np.testing.assert_allclose(mt, st, atol=1e-6)

    @pytest.mark.parametrize("w,h", SIZES)
    def test_vs_numpy(self, w, h):
        img = _rand_image(w, h)
        got = easobel.sobel_mt(img, num_threads=2)
        expected = _numpy_sobel(img)
        np.testing.assert_allclose(
            got[1:-1, 1:-1], expected[1:-1, 1:-1], atol=ATOL
        )
