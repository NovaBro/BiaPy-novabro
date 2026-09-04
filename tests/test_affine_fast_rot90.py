"""Unit tests for Stage 4 fast np.rot90 path in affine_transform."""
import numpy as np
import pytest

from biapy.data.generators.augmentors import affine_transform


@pytest.mark.parametrize("angle", [90.0, 180.0, 270.0])
def test_square_3d_matches_np_rot90_float(angle):
    rng = np.random.default_rng(0)
    img = rng.normal(size=(4, 8, 8, 2)).astype(np.float32)
    k = int(round(angle / 90.0)) % 4
    expected = np.rot90(img, k=k, axes=(1, 2))
    out = affine_transform(img, scale_xy=1.0, scale_z=1.0, angle=angle)
    np.testing.assert_allclose(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("angle", [90.0, 180.0, 270.0])
def test_square_3d_matches_np_rot90_int_labels(angle):
    rng = np.random.default_rng(1)
    img = rng.integers(0, 5, size=(4, 8, 8, 1), dtype=np.uint16)
    k = int(round(angle / 90.0)) % 4
    expected = np.rot90(img, k=k, axes=(1, 2))
    out = affine_transform(img, scale_xy=1.0, scale_z=1.0, angle=angle)
    assert np.array_equal(out, expected)


def test_square_with_mask_rotates_both():
    rng = np.random.default_rng(2)
    img = rng.normal(size=(2, 6, 6, 1)).astype(np.float32)
    mask = rng.integers(0, 3, size=(2, 6, 6, 1), dtype=np.uint8)
    out_img, out_mask, out_heat = affine_transform(
        img, mask=mask, heat=None, scale_xy=1.0, scale_z=1.0, angle=90.0
    )
    assert out_heat is None
    np.testing.assert_array_equal(out_img, np.rot90(img, k=1, axes=(1, 2)))
    np.testing.assert_array_equal(out_mask, np.rot90(mask, k=1, axes=(1, 2)))


def test_non_unit_scale_preserves_shape():
    rng = np.random.default_rng(3)
    img = rng.normal(size=(2, 8, 8, 1)).astype(np.float32)
    out = affine_transform(img, scale_xy=1.2, scale_z=1.0, angle=90.0)
    assert out.shape == img.shape


def test_non_90_angle_preserves_shape():
    rng = np.random.default_rng(4)
    img = rng.normal(size=(2, 8, 8, 1)).astype(np.float32)
    out = affine_transform(img, scale_xy=1.0, scale_z=1.0, angle=45.0)
    assert out.shape == img.shape


def test_nonsquare_inplane_preserves_shape():
    """Non-square YX must use SciPy fallback (shape preserved), not bare np.rot90."""
    rng = np.random.default_rng(5)
    img = rng.normal(size=(8, 10, 16, 1)).astype(np.float32)
    out = affine_transform(img, scale_xy=1.0, scale_z=1.0, angle=90.0)
    assert out.shape == (8, 10, 16, 1)
