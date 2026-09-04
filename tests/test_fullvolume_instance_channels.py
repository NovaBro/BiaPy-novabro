"""Unit tests for full-volume Zarr instance-channel export (Stage 3)."""
from pathlib import Path

import numpy as np
import zarr
from yacs.config import CfgNode as CN

from biapy.data.pre_processing.instance_channels import (
    chunked_unsupported_instance_channels,
    write_fullvolume_instance_gt,
)
from biapy.data.pre_processing.labels_to_channels import instance_mask_dtype


def _minimal_cfg(out_dir: str, channels, extra_opts=None) -> CN:
    cfg = CN()
    cfg.DATA = CN()
    cfg.DATA.N_CLASSES = 2
    cfg.DATA.TRAIN = CN()
    cfg.DATA.TRAIN.INPUT_IMG_AXES_ORDER = "ZYXC"
    cfg.DATA.TRAIN.INSTANCE_CHANNELS_MASK_DIR = out_dir
    cfg.PROBLEM = CN()
    cfg.PROBLEM.INSTANCE_SEG = CN()
    cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS = list(channels)
    cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS = [
        extra_opts
        if extra_opts is not None
        else {
            "Dc": {"type": "skeleton", "mask_values": False},
            "Dn": {"mask_values": False, "decline_power": 2},
        }
    ]
    cfg.PATHS = CN()
    cfg.PATHS.TRAIN_INSTANCE_CHANNELS_CHECK = None
    return cfg


def test_path_selection_fdb_vs_fdcdn():
    assert chunked_unsupported_instance_channels(["F", "Db"]) == []
    assert chunked_unsupported_instance_channels(["F", "Dc", "Dn"]) == ["Dc", "Dn"]


def test_write_fullvolume_fdcdn(tmp_path: Path):
    gt_path = tmp_path / "sample.zarr"
    out_dir = tmp_path / "label_out"
    out_dir.mkdir()

    labels = np.zeros((8, 16, 16, 1), dtype=np.uint16)
    labels[2:6, 4:12, 4:12, 0] = 1
    labels[1:4, 0:4, 0:4, 0] = 2
    root = zarr.open(
        str(gt_path),
        mode="w",
        shape=labels.shape,
        dtype=labels.dtype,
        zarr_format=3,
    )
    root[:] = labels

    channels = ["F", "Dc", "Dn"]
    cfg = _minimal_cfg(str(out_dir), channels)
    dtype_str = np.dtype(instance_mask_dtype(channels, cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS[0])).name

    write_fullvolume_instance_gt(str(gt_path), cfg, "TRAIN", dtype_str)

    out_path = out_dir / "sample.zarr"
    assert out_path.exists()
    arr = zarr.open(str(out_path), mode="r")
    assert arr.dtype == np.float32
    assert arr.shape == (8, 16, 16, 3)
    data = np.asarray(arr)
    assert np.isfinite(data).all()
    # Foreground channel and distance channels should be non-trivial inside the blob.
    assert data[..., 0].max() > 0
    assert data[..., 1].max() > 0 or data[..., 2].max() > 0
