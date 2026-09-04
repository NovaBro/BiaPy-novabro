"""Unit tests for instance-channel mask dtype selection (Stage 2 Zarr dtype fix)."""
import numpy as np
import pytest

from biapy.data.pre_processing.labels_to_channels import (
    instance_mask_dtype,
)
from biapy.data.pre_processing.instance_channels import (
    chunked_unsupported_instance_channels,
)


def test_fdb_norm_is_float32():
    assert instance_mask_dtype(["F", "Db"], {}) == np.float32


def test_fdb_discretize_is_uint8():
    assert (
        instance_mask_dtype(["F", "Db"], {"Db": {"val_type": "discretize"}})
        == np.uint8
    )


def test_binary_fc_is_uint8():
    assert instance_mask_dtype(["F", "C"], {}) == np.uint8


def test_fdcdn_is_float32():
    assert instance_mask_dtype(["F", "Dc", "Dn"], {}) == np.float32


def test_e_offset_is_uint16():
    assert instance_mask_dtype(["E_offset"], {}) == np.uint16


def test_chunked_unsupported_empty_for_fdb():
    assert chunked_unsupported_instance_channels(["F", "Db"]) == []


def test_chunked_unsupported_for_fdcdn():
    assert chunked_unsupported_instance_channels(["F", "Dc", "Dn"]) == ["Dc", "Dn"]


def test_dtype_str_for_zarr_open():
    """Zarr/H5 open paths use np.dtype(...).name as dtype_str."""
    assert np.dtype(instance_mask_dtype(["F", "Db"], {})).name == "float32"
    assert np.dtype(instance_mask_dtype(["F", "C"], {})).name == "uint8"
    assert np.dtype(instance_mask_dtype(["F", "Dc", "Dn"], {})).name == "float32"


def test_chunked_path_would_raise_for_fdcdn_not_fdb():
    """Mirrors the create_instance_channels patch-loop guard."""
    assert not chunked_unsupported_instance_channels(["F", "Db"])

    unsupported = chunked_unsupported_instance_channels(["F", "Dc", "Dn"])
    with pytest.raises(ValueError, match=r"Zarr by chunks.*Dc.*Dn"):
        if unsupported:
            raise ValueError(
                "Currently distance/flow creation using Zarr by chunks is not implemented "
                "(channels: {}). Use full-volume instance-channel export (Stage 3) or a "
                "TIFF/non-chunked GT path.".format(unsupported)
            )
