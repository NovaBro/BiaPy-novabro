"""Unit tests for Stage 5 in-place float brightness/contrast."""
import numpy as np

from biapy.data.generators import augmentors as aug


def test_float_brightness_inplace(monkeypatch):
    monkeypatch.setattr(np.random, "uniform", lambda lo, hi: 0.25)
    image = np.ones((2, 4, 4, 1), dtype=np.float32)
    original = image
    out = aug.brightness(image, brightness_factor=(0.1, 0.3))
    assert out is original
    np.testing.assert_allclose(out, 1.25)


def test_float_contrast_inplace(monkeypatch):
    # scale = 1.0 + uniform; pin uniform to 0.5 -> scale 1.5
    monkeypatch.setattr(np.random, "uniform", lambda lo, hi: 0.5)
    image = np.full((2, 4, 4, 1), 2.0, dtype=np.float32)
    original = image
    out = aug.contrast(image, contrast_factor=(0.1, 0.3))
    assert out is original
    np.testing.assert_allclose(out, 3.0)


def test_integer_brightness_does_not_mutate_input(monkeypatch):
    monkeypatch.setattr(np.random, "uniform", lambda lo, hi: 10.0)
    image = np.full((2, 4, 4, 1), 250, dtype=np.uint8)
    before = image.copy()
    out = aug.brightness(image, brightness_factor=(1.0, 1.0))
    assert out is not image
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(image, before)
    assert out.max() == 255  # clipped


def test_zero_factor_returns_same_object():
    image = np.ones((2, 4, 4, 1), dtype=np.float32)
    assert aug.brightness(image, brightness_factor=(0, 0)) is image
    assert aug.contrast(image, contrast_factor=(0, 0)) is image
