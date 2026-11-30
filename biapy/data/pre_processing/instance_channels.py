"""Top-level instance channel creation orchestrator."""
import os
import h5py
import zarr
import numpy as np
from yacs.config import CfgNode as CN
from tqdm import tqdm
from typing import List, Optional

from biapy.utils.misc import is_main_process, get_rank, get_world_size, os_walk_clean
from biapy.data.data_3D_manipulation import (
    load_3D_efficient_files,
    load_img_part_from_efficient_file,
    order_dimensions,
    read_chunked_data,
    read_chunked_nested_data,
    looks_like_hdf5,
    pick_chunks,
    ensure_3d_shape,
)
from biapy.data.data_manipulation import read_img_as_ndarray, save_tif

from .labels_to_channels import (
    labels_into_channels,
    instance_mask_dtype,
)
from .cellpose import cellpose_diameter_from_areas, cellpose_diameter_stats, save_cellpose_diameter_stats
from .synapse import synapse_channel_creation


__all__ = [
    "create_instance_channels",
    "write_fullvolume_instance_gt",
    "chunked_unsupported_instance_channels",
]

# Channels that cannot be computed correctly from independent Zarr/H5 patches.
_CHUNKED_UNSUPPORTED_INSTANCE_CHANNELS = frozenset(
    {"D", "Dc", "Dn", "Dv2", "R", "We", "H", "V", "Z", "Gv", "Gh", "Gz"}
)


def chunked_unsupported_instance_channels(mode: List[str]) -> List[str]:
    """Return channels in ``mode`` that need full-volume (not patch-wise) Zarr export."""
    return [ch for ch in mode if ch in _CHUNKED_UNSUPPORTED_INSTANCE_CHANNELS]


def write_fullvolume_instance_gt(
    filepath: str,
    cfg: CN,
    tag: str,
    dtype_str: str,
    path_to_gt_data: Optional[str] = None,
):
    """
    Read a full GT volume, build instance channels, write one Zarr v3 / H5 file.

    Requires the GT volume and the resulting channel stack to fit in RAM. Used when
    ``DATA_CHANNELS`` include distance/flow representations that cannot be computed
    correctly from independent patches.
    """
    axes_order = getattr(cfg.DATA, tag).INPUT_IMG_AXES_ORDER

    if path_to_gt_data:
        imgfile, data = read_chunked_nested_data(filepath, path_to_gt_data)
    else:
        imgfile, data = read_chunked_data(filepath)

    disk_shape = tuple(int(s) for s in data.shape)
    img = np.asarray(data)
    if isinstance(imgfile, h5py.File):
        imgfile.close()

    img = ensure_3d_shape(np.squeeze(img), filepath, data_axes_order=axes_order)
    if img.ndim == 3:
        img = np.expand_dims(img, -1)

    class_channel = None
    if cfg.DATA.N_CLASSES > 2:
        if img.shape[-1] != 2:
            raise ValueError(
                "In instance segmentation, when 'DATA.N_CLASSES' are more than 2 labels need to have two channels, "
                "e.g. (256,256,2), containing the instance segmentation map (first channel) and classification map (second channel)."
            )
        class_channel = np.expand_dims(img[..., 1].copy(), -1)
    elif img.shape[-1] != 1:
        raise ValueError(
            "Expected instance segmentation GT images to have a single channel containing the instance labels, "
            "but got image with shape {} ({} channels). Check the image file: {}".format(
                img.shape, img.shape[-1], filepath
            )
        )

    img = labels_into_channels(
        img,
        mode=cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS,
        channel_extra_opts=cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS[0],
        save_dir=getattr(cfg.PATHS, tag + "_INSTANCE_CHANNELS_CHECK"),
    )

    if cfg.DATA.N_CLASSES > 2:
        img = np.concatenate([img, class_channel], axis=-1)

    out_data_shape = np.array(disk_shape)
    if "C" not in axes_order:
        out_data_shape = tuple(int(s) for s in out_data_shape) + (img.shape[-1],)
        out_data_order = axes_order + "C"
    else:
        out_data_shape[axes_order.index("C")] = img.shape[-1]
        out_data_shape = tuple(int(s) for s in out_data_shape)
        out_data_order = axes_order

    current_order = np.array(range(len(img.shape)))
    transpose_order = order_dimensions(
        current_order,
        input_order="ZYXC",
        output_order=out_data_order,
        default_value=np.nan,
    )
    transpose_order = [x for x in np.array(transpose_order) if not np.isnan(x)]
    out = np.asarray(img.transpose(transpose_order), dtype=dtype_str)

    out_dir = getattr(cfg.DATA, tag).INSTANCE_CHANNELS_MASK_DIR
    os.makedirs(out_dir, exist_ok=True)
    fname = os.path.join(out_dir, os.path.basename(filepath))

    is_h5 = looks_like_hdf5(fname)
    if is_h5:
        fname, _ = os.path.splitext(fname)
        with h5py.File(fname + ".h5", "w") as fid_mask:
            ds_kwargs = {
                "shape": out_data_shape,
                "dtype": dtype_str,
                "chunks": pick_chunks(out_data_shape, dtype_str, target_mb=4.0),
                "compression": "gzip",
                "compression_opts": 4,
                "shuffle": True,
            }
            mask = fid_mask.create_dataset("data", **ds_kwargs)
            mask[:] = out
    else:
        mask = zarr.open(fname, mode="w", shape=out_data_shape, dtype=dtype_str, zarr_format=3)
        mask[:] = out


def create_instance_channels(cfg: CN, data_type: str = "train"):
    """
    Create training and validation new data with appropiate channels based on ``PROBLEM.INSTANCE_SEG.DATA_CHANNELS`` for instance segmentation.

    Parameters
    ----------
    cfg : YACS CN object
        Configuration.

    data_type: str, optional
        Wheter to create training or validation instance channels.
    """
    assert data_type in ["train", "val", "test"]
    tag = data_type.upper()

    # Checking if the user inputted Zarr/H5 files
    if getattr(cfg.DATA, tag).INPUT_ZARR_MULTIPLE_DATA:
        data_path = getattr(cfg.DATA, tag).PATH
        try:
            zarr_files = next(os_walk_clean(data_path))[1]
        except StopIteration:
            raise ValueError("No Zarr/N5 files found in the input path: {}".format(data_path))
        try:
            h5_files = next(os_walk_clean(data_path))[2]
        except StopIteration:
            raise ValueError("No H5 files found in the input path: {}".format(data_path))
    else:
        data_path = getattr(cfg.DATA, tag).GT_PATH
        try:
            zarr_files = next(os_walk_clean(data_path))[1]
            h5_files = next(os_walk_clean(data_path))[2]
        except StopIteration:
            raise ValueError("No Zarr/N5 or H5 files found in the GT path: {}".format(data_path))

    # Find patches info so we can iterate over them to create the instance mask
    working_with_zarr_h5_files = False
    if (
        cfg.PROBLEM.NDIM == "3D"
        and (len(zarr_files) > 0 and any(True for x in [".zarr", ".n5"] if x in zarr_files[0]))
        or (len(h5_files) > 0 and looks_like_hdf5(h5_files[0]))
    ):
        working_with_zarr_h5_files = True
        # Check if the raw images and labels are within the same file
        data_path = getattr(cfg.DATA, tag).GT_PATH
        path_to_gt_data = None
        if getattr(cfg.DATA, tag).INPUT_ZARR_MULTIPLE_DATA:
            data_path = getattr(cfg.DATA, tag).PATH
            if cfg.PROBLEM.INSTANCE_SEG.TYPE == "synapses":
                path_to_gt_data = getattr(cfg.DATA, tag).INPUT_ZARR_MULTIPLE_DATA_RAW_PATH
            else:
                path_to_gt_data = getattr(cfg.DATA, tag).INPUT_ZARR_MULTIPLE_DATA_GT_PATH

        if len(zarr_files) > 0 and any(True for x in [".zarr", ".n5"] if x in zarr_files[0]):
            print("Working with Zarr files . . .")
            img_files = [os.path.join(data_path, x) for x in zarr_files]
        elif len(h5_files) > 0 and looks_like_hdf5(h5_files[0]):
            print("Working with H5 files . . .")
            img_files = [os.path.join(data_path, x) for x in h5_files]

        Y, Y_total_patches = load_3D_efficient_files(
            img_files,
            input_axes=getattr(cfg.DATA, tag).INPUT_IMG_AXES_ORDER,
            crop_shape=cfg.DATA.PATCH_SIZE,
            overlap=getattr(cfg.DATA, tag).OVERLAP,
            padding=getattr(cfg.DATA, tag).PADDING,
            data_within_zarr_path=path_to_gt_data,
        )
        zarr_data_information = {
            "raw_data_path": getattr(cfg.DATA, tag).INPUT_ZARR_MULTIPLE_DATA_RAW_PATH,
            "axes_order": getattr(cfg.DATA, tag).INPUT_IMG_AXES_ORDER,
            "z_axe_pos": getattr(cfg.DATA, tag).INPUT_IMG_AXES_ORDER.index("Z"),
            "y_axe_pos": getattr(cfg.DATA, tag).INPUT_IMG_AXES_ORDER.index("Y"),
            "x_axe_pos": getattr(cfg.DATA, tag).INPUT_IMG_AXES_ORDER.index("X"),
            "id_path": getattr(cfg.DATA, tag).INPUT_ZARR_MULTIPLE_DATA_ID_PATH,
            "partners_path": getattr(cfg.DATA, tag).INPUT_ZARR_MULTIPLE_DATA_PARTNERS_PATH,
            "locations_path": getattr(cfg.DATA, tag).INPUT_ZARR_MULTIPLE_DATA_LOCATIONS_PATH,
            "resolution_path": getattr(cfg.DATA, tag).INPUT_ZARR_MULTIPLE_DATA_RESOLUTION_PATH,
        }

    else:
        if cfg.PROBLEM.INSTANCE_SEG.TYPE == "synapses":
            raise ValueError("Synapse detection is only available for 3D Zarr/H5 data so please check your data in {}".format(data_path))
        Y = next(os_walk_clean(getattr(cfg.DATA, tag).GT_PATH))[2]
    del zarr_files, h5_files

    print("Creating Y_{} channels . . .".format(data_type))
    # Create the mask patch by patch (Zarr/H5)
    if working_with_zarr_h5_files and isinstance(Y, dict):
        data_channels = list(cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS)
        channel_extra_opts = cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS[0]
        dtype_str = np.dtype(instance_mask_dtype(data_channels, channel_extra_opts)).name

        if cfg.PROBLEM.INSTANCE_SEG.TYPE == "synapses" and len(Y) > 0:
            synapse_channel_creation(
                data_info=Y,
                zarr_data_information=zarr_data_information,
                savepath=getattr(cfg.DATA, tag).INSTANCE_CHANNELS_MASK_DIR,
                mode=cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS,
                channel_extra_opts=cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS[0],
            )
        else:  # regular instances, not synapses
            # _BIAPY_FULLVOLUME_ZARR_GT
            unsupported = chunked_unsupported_instance_channels(data_channels)
            if unsupported:
                rank = get_rank()
                world_size = get_world_size()
                unique_files = []
                seen = set()
                for i in range(len(Y)):
                    fp = Y[i]["filepath"]
                    if fp not in seen:
                        seen.add(fp)
                        unique_files.append(fp)
                it = [fp for j, fp in enumerate(unique_files) if j % world_size == rank]
                compute_diam = any(
                    ch in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS for ch in ("Gv", "Gh", "Gz")
                )
                file_label_counts = {}
                for filepath in tqdm(it, disable=not is_main_process()):
                    if compute_diam:
                        if path_to_gt_data:
                            imgfile_d, data_d = read_chunked_nested_data(filepath, path_to_gt_data)
                        else:
                            imgfile_d, data_d = read_chunked_data(filepath)
                        img_diam = ensure_3d_shape(
                            np.squeeze(np.asarray(data_d)),
                            filepath,
                            data_axes_order=getattr(cfg.DATA, tag).INPUT_IMG_AXES_ORDER,
                        )
                        if isinstance(imgfile_d, h5py.File):
                            imgfile_d.close()
                        if img_diam.ndim == 3:
                            img_diam = np.expand_dims(img_diam, -1)
                        fbase = os.path.basename(filepath)
                        lbls, cnts = np.unique(img_diam[..., 0].astype(np.int64), return_counts=True)
                        lc = file_label_counts.setdefault(fbase, {})
                        for lb, cnt in zip(lbls.tolist(), cnts.tolist()):
                            if lb != 0:
                                lc[lb] = lc.get(lb, 0) + int(cnt)
                        del img_diam
                    write_fullvolume_instance_gt(
                        filepath, cfg, tag, dtype_str, path_to_gt_data=path_to_gt_data
                    )
                if compute_diam and file_label_counts:
                    is_3d = cfg.PROBLEM.NDIM == "3D"
                    diam_stats = {
                        fbase: {
                            "diameter": cellpose_diameter_from_areas(list(lc.values()), is_3d),
                            "n_objects": len(lc),
                        }
                        for fbase, lc in file_label_counts.items()
                    }
                    save_cellpose_diameter_stats(
                        diam_stats, getattr(cfg.DATA, tag).INSTANCE_CHANNELS_MASK_DIR, data_type
                    )
            else:
                mask = None
                fid_mask = None
                imgfile = None
                last_parallel_file = None
                rank = get_rank()
                world_size = get_world_size()
                N = len(Y)
                it = range(rank, N, world_size)
                compute_diam = any(ch in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS for ch in ("Gv", "Gh", "Gz"))
                file_label_counts = {}
                for i in tqdm(it, disable=not is_main_process()):
                    patch_coords = Y[i]["patch_coords"]
                    img = load_img_part_from_efficient_file(
                        Y[i]["filepath"],
                        patch_coords,
                        data_axes_order=getattr(cfg.DATA, tag).INPUT_IMG_AXES_ORDER,
                        data_path=getattr(cfg.DATA, tag).INPUT_ZARR_MULTIPLE_DATA_GT_PATH,
                    )
                    if img.ndim == 3:
                        img = np.expand_dims(img, -1)

                    if compute_diam:
                        fbase = os.path.basename(Y[i]["filepath"])
                        lbls, cnts = np.unique(img[..., 0].astype(np.int64), return_counts=True)
                        lc = file_label_counts.setdefault(fbase, {})
                        for lb, cnt in zip(lbls.tolist(), cnts.tolist()):
                            if lb != 0:
                                lc[lb] = lc.get(lb, 0) + int(cnt)

                    if cfg.DATA.N_CLASSES > 2:
                        if img.shape[-1] != 2:
                            raise ValueError(
                                "In instance segmentation, when 'DATA.N_CLASSES' are more than 2 labels need to have two channels, "
                                "e.g. (256,256,2), containing the instance segmentation map (first channel) and classification map (second channel)."
                            )
                        else:
                            class_channel = np.expand_dims(img[..., 1].copy(), -1)
                    else:
                        if img.shape[-1] != 1:
                            raise ValueError(
                                "Expected instance segmentation GT images to have a single channel containing the instance labels, "
                                "but got image with shape {} ({} channels). Check the image file: {}".format(
                                    img.shape, img.shape[-1], Y[i]["filepath"]
                                )
                            )

                    img = labels_into_channels(
                        img,
                        mode=cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS,
                        channel_extra_opts=cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS[0],
                        save_dir=getattr(cfg.PATHS, tag + "_INSTANCE_CHANNELS_CHECK"),
                    )

                    if cfg.DATA.N_CLASSES > 2:
                        img = np.concatenate([img, class_channel], axis=-1)

                    if mask is None or os.path.basename(Y[i]["filepath"]) != last_parallel_file:
                        last_parallel_file = os.path.basename(Y[i]["filepath"])

                        if fid_mask is not None and isinstance(fid_mask, h5py.File):
                            fid_mask.close()
                            fid_mask = None

                        if path_to_gt_data:
                            imgfile, data = read_chunked_nested_data(Y[i]["filepath"], path_to_gt_data)
                        else:
                            imgfile, data = read_chunked_data(Y[i]["filepath"])
                        fname = os.path.join(getattr(cfg.DATA, tag).INSTANCE_CHANNELS_MASK_DIR, os.path.basename(Y[i]["filepath"]))
                        os.makedirs(getattr(cfg.DATA, tag).INSTANCE_CHANNELS_MASK_DIR, exist_ok=True)

                        out_data_shape = np.array(data.shape)
                        if "C" not in getattr(cfg.DATA, tag).INPUT_IMG_AXES_ORDER:
                            out_data_shape = tuple(out_data_shape) + (img.shape[-1],)
                            out_data_order = getattr(cfg.DATA, tag).INPUT_IMG_AXES_ORDER + "C"
                            channel_pos = -1
                        else:
                            out_data_shape[getattr(cfg.DATA, tag).INPUT_IMG_AXES_ORDER.index("C")] = img.shape[-1]
                            out_data_shape = tuple(out_data_shape)
                            out_data_order = getattr(cfg.DATA, tag).INPUT_IMG_AXES_ORDER
                            channel_pos = getattr(cfg.DATA, tag).INPUT_IMG_AXES_ORDER.index("C")

                        is_h5 = looks_like_hdf5(fname)
                        if is_h5:
                            fname, _ = os.path.splitext(fname)
                            fid_mask = h5py.File(fname + ".h5", "w")
                            ds_kwargs = {
                                "shape": out_data_shape,
                                "dtype": dtype_str,
                                "chunks": pick_chunks(out_data_shape, dtype_str, target_mb=4.0),
                                "compression": "gzip",
                                "compression_opts": 4,
                                "shuffle": True
                            }
                            mask = fid_mask.create_dataset("data", **ds_kwargs)
                        else:  # Zarr file
                            out_data_shape = tuple(int(s) for s in out_data_shape)
                            mask = zarr.open(fname, mode="w", shape=out_data_shape, dtype=dtype_str, zarr_format=3)

                        if isinstance(imgfile, h5py.File):
                            imgfile.close()

                        del data, fname

                    slices = (
                        slice(patch_coords.z_start, patch_coords.z_end),
                        slice(patch_coords.y_start, patch_coords.y_end),
                        slice(patch_coords.x_start, patch_coords.x_end),
                        slice(0, out_data_shape[channel_pos]),
                    )
                    data_ordered_slices = tuple(
                        order_dimensions(
                            slices,
                            input_order="ZYXC",
                            output_order=out_data_order,
                            default_value=0,
                        )
                    )

                    current_order = np.array(range(len(img.shape)))
                    transpose_order = order_dimensions(
                        current_order,
                        input_order="ZYXC",
                        output_order=out_data_order,
                        default_value=np.nan,
                    )
                    transpose_order = [x for x in np.array(transpose_order) if not np.isnan(x)]

                    mask[data_ordered_slices] = img.transpose(transpose_order)

                if mask and isinstance(imgfile, h5py.File):
                    imgfile.close()

                if fid_mask is not None and isinstance(fid_mask, h5py.File):
                    fid_mask.close()
                    fid_mask = None

                if compute_diam and file_label_counts:
                    is_3d = cfg.PROBLEM.NDIM == "3D"
                    diam_stats = {
                        fbase: {
                            "diameter": cellpose_diameter_from_areas(list(lc.values()), is_3d),
                            "n_objects": len(lc),
                        }
                        for fbase, lc in file_label_counts.items()
                    }
                    save_cellpose_diameter_stats(diam_stats, getattr(cfg.DATA, tag).INSTANCE_CHANNELS_MASK_DIR, data_type)
    else:
        rank = get_rank()
        world_size = get_world_size()
        N = len(Y)
        it = range(rank, N, world_size)
        compute_diam = any(ch in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS for ch in ("Gv", "Gh", "Gz"))
        diam_stats = {}
        for i in tqdm(it, disable=not is_main_process()):
            img_path = os.path.join(getattr(cfg.DATA, tag).GT_PATH, Y[i])
            img = read_img_as_ndarray(img_path, is_3d=not cfg.PROBLEM.NDIM == "2D")

            if compute_diam:
                diam_stats[Y[i]] = cellpose_diameter_stats(img, is_3d=(cfg.PROBLEM.NDIM == "3D"))

            if cfg.DATA.N_CLASSES > 2:
                if img.shape[-1] != 2:
                    raise ValueError(
                        "In instance segmentation, when 'DATA.N_CLASSES' are more than 2 labels need to have two channels, "
                        "e.g. (256,256,2), containing the instance segmentation map (first channel) and classification map "
                        "(second channel)."
                    )
                class_channel = np.expand_dims(img[..., 1].copy(), -1)
            else:
                if img.shape[-1] != 1:
                    raise ValueError(
                        "Expected instance segmentation GT images to have a single channel containing the instance labels, "
                        "but got image with shape {} ({} channels). Check the image file: {}".format(img.shape, img.shape[-1], img.shape, img_path)
                    )

            img = labels_into_channels(
                img,
                mode=cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS,
                channel_extra_opts=cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS[0],
                save_dir=getattr(cfg.PATHS, tag + "_INSTANCE_CHANNELS_CHECK"),
            )

            if cfg.DATA.N_CLASSES > 2:
                img = np.concatenate([img, class_channel], axis=-1)

            save_tif(
                np.expand_dims(img, 0),
                data_dir=getattr(cfg.DATA, tag).INSTANCE_CHANNELS_MASK_DIR,
                filenames=[Y[i]],
                verbose=False,
            )

        if compute_diam:
            save_cellpose_diameter_stats(diam_stats, getattr(cfg.DATA, tag).INSTANCE_CHANNELS_MASK_DIR, data_type)
