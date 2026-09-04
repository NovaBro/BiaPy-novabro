"""
Cellpose diameter statistics for the instance-segmentation workflow.

The Cellpose/Omnipose flow workflow rescales every training patch so that cells are roughly
``DIAM_MEAN`` pixels across. The per-image diameter is measured from the instance labels when the
instance channels are created, persisted as per-rank JSON shards next to the channel folder, and
read back here to annotate the dataset files.
"""
import os
import glob
import json

import numpy as np
from numpy.typing import NDArray
from typing import Dict
from yacs.config import CfgNode as CN

from biapy.utils.misc import is_main_process, get_rank

__all__ = [
    "cellpose_diameter_from_areas",
    "cellpose_diameter_stats",
    "save_cellpose_diameter_stats",
    "load_cellpose_diameter_stats",
    "set_cellpose_diameters",
]


def cellpose_diameter_from_areas(areas, is_3d: bool = False) -> float:
    """
    Compute the Cellpose-style median cell diameter (pixels) from a list of per-object areas (voxel
    counts).

    Each object's equivalent diameter is ``2*sqrt(area/pi)`` in 2D (so the median equals Cellpose's
    ``median(sqrt(counts))/(sqrt(pi)/2)``) or the sphere-equivalent ``2*(3V/4pi)^(1/3)`` in 3D. This
    is the shared core of :func:`cellpose_diameter_stats`; it is also used to combine per-object
    counts accumulated patch by patch (Zarr/H5).

    Parameters
    ----------
    areas : array-like
        Per-object voxel counts (background excluded).
    is_3d : bool, optional
        Whether the data is 3-D.

    Returns
    -------
    float
        Median object diameter in pixels, or ``0.0`` when no object is present.
    """
    areas = np.asarray(list(areas), dtype=np.float64) if not isinstance(areas, np.ndarray) else areas.astype(np.float64)
    areas = areas[areas > 0]
    if areas.size == 0:
        return 0.0
    if is_3d:
        diams = 2.0 * (3.0 * areas / (4.0 * np.pi)) ** (1.0 / 3.0)
    else:
        diams = 2.0 * np.sqrt(areas / np.pi)
    return float(np.median(diams))


def cellpose_diameter_stats(instance_labels: NDArray, is_3d: bool = False) -> Dict:
    """
    Compute the Cellpose-style median cell diameter (pixels) of an instance-label image.

    Mirrors Cellpose's ``utils.diameters`` (see :func:`cellpose_diameter_from_areas`). In 3D the
    sphere-equivalent diameter is used (no in-plane/anisotropy correction; prefer an explicit
    ``PROBLEM.INSTANCE_SEG.CELLPOSE.DIAMETER`` for strongly anisotropic 3D data).

    Parameters
    ----------
    instance_labels : Numpy array
        Instance-label image, optionally with a trailing channel axis. E.g. ``(y, x)``, ``(y, x, 1)``,
        ``(z, y, x)`` or ``(z, y, x, 1)``.
    is_3d : bool, optional
        Whether the data is 3-D.

    Returns
    -------
    dict
        ``{"diameter": float, "n_objects": int}``. ``diameter`` is 0.0 when no foreground is present.
    """
    lab = np.asarray(instance_labels)
    if lab.ndim == 4 or (lab.ndim == 3 and not is_3d):
        lab = lab[..., 0]
    vals, counts = np.unique(lab.astype(np.int64), return_counts=True)
    counts = counts[vals != 0].astype(np.float64)
    return {"diameter": cellpose_diameter_from_areas(counts, is_3d), "n_objects": int(counts.size)}


def save_cellpose_diameter_stats(stats: Dict, channels_dir: str, split: str):
    """
    Write per-image Cellpose diameter stats to a per-rank JSON shard.

    The JSON is written to the **parent** of ``channels_dir`` (not inside it), because BiaPy expects
    the instance-channels folder to contain only images. The ``split`` (``"train"``/``"val"``/
    ``"test"``) is encoded in the filename so the train/val/test shards do not collide when their
    channel folders share a parent. Per-rank shards avoid write races when the channels are created
    with several processes; they are merged back by :func:`load_cellpose_diameter_stats`.

    Parameters
    ----------
    stats : dict
        Mapping of image basename -> ``{"diameter": float, "n_objects": int}``.
    channels_dir : str
        Directory where the instance-channel masks (flows) are stored. The JSON goes to its parent.
    split : str
        Data split the stats belong to (``"train"``, ``"val"`` or ``"test"``); encoded in the filename.
    """
    if not stats or not channels_dir:
        return
    parent = os.path.dirname(os.path.normpath(channels_dir))
    os.makedirs(parent, exist_ok=True)
    fname = os.path.join(parent, "cellpose_diameters_{}_rank{}.json".format(split, get_rank()))
    with open(fname, "w") as f:
        json.dump(stats, f, indent=2)


def load_cellpose_diameter_stats(channels_dir: str, split: str) -> Dict:
    """
    Load and merge the per-image Cellpose diameter JSON shard(s) written during channel creation.

    The shards are read from the **parent** of ``channels_dir`` and filtered by ``split`` (matching
    how :func:`save_cellpose_diameter_stats` writes them).

    Parameters
    ----------
    channels_dir : str
        Directory where the instance-channel masks (flows) are stored. The ``cellpose_diameters_
        {split}_rank*.json`` shard(s) are looked up in its parent.
    split : str
        Data split to load (``"train"``, ``"val"`` or ``"test"``).

    Returns
    -------
    dict
        Mapping of image basename -> diameter (pixels). Empty if no JSON is found.
    """
    if not channels_dir:
        return {}
    parent = os.path.dirname(os.path.normpath(channels_dir))
    if not os.path.isdir(parent):
        return {}
    # Accumulate an n_objects-weighted diameter per file. A file normally appears in a single shard,
    # but a Zarr/H5 file whose patches were split across ranks yields one (partial) entry per rank;
    # weighting by object count combines them into a single representative diameter.
    accum = {}  # basename -> [weighted_sum, weight]
    for shard in sorted(glob.glob(os.path.join(parent, "cellpose_diameters_{}_rank*.json".format(split)))):
        try:
            with open(shard) as f:
                data = json.load(f)
        except Exception:
            continue
        for name, info in data.items():
            if isinstance(info, dict):
                d, n = info.get("diameter"), info.get("n_objects", 1)
            else:
                d, n = info, 1
            if d is not None and d > 0:
                b = os.path.basename(name)
                w = float(max(1, int(n)))
                ws, wt = accum.get(b, (0.0, 0.0))
                accum[b] = (ws + float(d) * w, wt + w)
    return {b: ws / wt for b, (ws, wt) in accum.items() if wt > 0}


def set_cellpose_diameters(cfg: CN, Y_train, Y_val=None):
    """
    Attach the per-image Cellpose diameter (pixels) to each GT ``DatasetFile``.

    For the Cellpose/Omnipose flow workflow this lets the train generator rescale every patch by
    ``DIAM_MEAN / diameter`` so cells become ~``DIAM_MEAN`` pixels (mirroring Cellpose's diameter
    normalization). The per-image diameter is always taken from the ``cellpose_diameters*.json``
    written when the instance channels were created — ``PROBLEM.INSTANCE_SEG.CELLPOSE.DIAMETER`` is
    NOT used here (it only drives the test-time input rescale), matching Cellpose, which measures the
    diameter of each training image from its labels. When the validation set is split from train
    (``DATA.VAL.FROM_TRAIN``) no ``val`` JSON exists, so the val files fall back to the train stats
    (matched by basename). Files without a known diameter are left unscaled.

    Parameters
    ----------
    cfg : YACS CN object
        Configuration.
    Y_train : BiaPyDataset
        Training GT dataset whose ``DatasetFile`` entries get ``.diameter`` set (in place).
    Y_val : BiaPyDataset, optional
        Validation GT dataset (same treatment).

    Returns
    -------
    float or None
        Representative diameter (median across training files), or ``None`` when no diameter is
        available. Useful for logging and as the test-time fallback prior.
    """
    if cfg.PROBLEM.TYPE != "INSTANCE_SEG":
        return None
    if not any(ch in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS for ch in ("Gv", "Gh", "Gz")):
        return None

    def _attach(dataset, channels_dir, split, diam_map=None, fallback_map=None):
        if dataset is None:
            return []
        if diam_map is None:
            diam_map = load_cellpose_diameter_stats(channels_dir, split)
        # When the split has no JSON of its own (e.g. validation split from train, where the val
        # samples are training files), fall back to the map passed in (keyed by basename too).
        used_fallback = False
        if not diam_map and fallback_map:
            diam_map = fallback_map
            used_fallback = True
        collected = []
        for dfile in dataset.dataset_info:
            d = diam_map.get(os.path.basename(dfile.path))
            d = d if (d is not None and d > 0) else None
            dfile.diameter = d
            if d:
                collected.append(d)

        # Report where the diameters came from for this split.
        if is_main_process():
            n_files = len(dataset.dataset_info)
            json_dir = os.path.dirname(os.path.normpath(channels_dir))
            if collected and used_fallback:
                print("Cellpose [{}] diameter: matched per-image values for {}/{} file(s) from the "
                      "train diameter stats (no {}-specific JSON; validation split from train).".format(
                          split, len(collected), n_files, split))
            elif collected:
                print("Cellpose [{}] diameter: loaded per-image values for {}/{} file(s) from "
                      "'{}' (cellpose_diameters_{}_rank*.json).".format(
                          split, len(collected), n_files, json_dir, split))
            else:
                print("Cellpose [{}] diameter: no diameter found (looked for "
                      "cellpose_diameters_{}_rank*.json in '{}'); {} file(s) left "
                      "unscaled.".format(split, split, json_dir, n_files))
        return collected

    # Load the train map once and reuse it as the fallback for a validation set split from train.
    train_map = load_cellpose_diameter_stats(cfg.DATA.TRAIN.INSTANCE_CHANNELS_MASK_DIR, "train")
    train_diams = _attach(Y_train, cfg.DATA.TRAIN.INSTANCE_CHANNELS_MASK_DIR, "train", diam_map=train_map)
    _attach(Y_val, cfg.DATA.VAL.INSTANCE_CHANNELS_MASK_DIR, "val", fallback_map=train_map)

    representative = float(np.median(train_diams)) if train_diams else None

    if is_main_process():
        if representative:
            print(
                "Cellpose training diameter: {:.2f} px (DIAM_MEAN={}); median in-plane rescale ~{:.3f}".format(
                    representative,
                    cfg.PROBLEM.INSTANCE_SEG.CELLPOSE.DIAM_MEAN,
                    float(cfg.PROBLEM.INSTANCE_SEG.CELLPOSE.DIAM_MEAN) / representative,
                )
            )
        else:
            print(
                "No Cellpose diameter stats found (no cellpose_diameters*.json); "
                "training patches will NOT be rescaled."
            )
    return representative
