"""Detection mask creation and ellipse footprint generation."""
import os
import warnings
import h5py
import zarr
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from yacs.config import CfgNode as CN
from scipy.ndimage import binary_dilation as binary_dilation_scipy
from tqdm import tqdm

from biapy.utils.misc import is_main_process, get_rank, get_world_size, os_walk_clean
from biapy.data.data_3D_manipulation import (
    read_chunked_data,
    looks_like_hdf5,
    pick_chunks,
)
from biapy.data.data_manipulation import (
    read_img_as_ndarray,
    save_tif,
)


__all__ = [
    "generate_ellipse_footprint",
    "create_detection_masks",
]


def generate_ellipse_footprint(
    shape=[1, 1, 1],
) -> NDArray:
    """
    Generate footprint of an ellipse in a n-dimensional image.

    Parameters
    ----------
    shape : list, optional
        Shape of the hyperball with the given side lengths.

    Returns
    -------
    distances : NDArray
        Ellipse footprint.
    """
    center = (np.array(shape) / 2).astype(int)

    ranges = [
        np.arange(int(center[i] - shape[i]), int(center[i] + shape[i]) + 1) if shape[i] > 0 else [center[i]]
        for i in range(len(center))
    ]
    grids = np.meshgrid(*ranges, indexing="ij")

    # put all the dimensions at least to 1
    shape = [1 if i == 0 else i for i in shape]

    distances = np.array([((grids[d] - center[d]) ** 2) / shape[d] ** 2 for d in range(len(center))])
    distances = np.sum(distances, axis=0) <= 1

    return distances.astype(bool)


def create_detection_masks(cfg: CN, data_type: str = "train"):
    """
    Create detection masks based on CSV files.

    Parameters
    ----------
    cfg : YACS CN object
        Configuration.

    data_type: str, optional
        Wheter to create train, validation or test masks.
    """
    assert data_type in ["train", "val", "test"]
    tag = data_type.upper()
    
    img_dir = getattr(cfg.DATA, tag).PATH
    label_dir = getattr(cfg.DATA, tag).GT_PATH
    out_dir = getattr(cfg.DATA, tag).DETECTION_MASK_DIR
    
    img_ids = next(os_walk_clean(img_dir))[2]
    working_with_chunked_data = False
    if len(img_ids) == 0:
        img_ids = next(os_walk_clean(img_dir))[1]
        working_with_chunked_data = True
    
    if len(img_ids) == 0:
        raise ValueError(f"No data found in folder {img_dir}")
    
    img_ext = "." + img_ids[0].split(".")[-1]
    ids = next(os_walk_clean(label_dir))[2]

    channels = 2 if cfg.DATA.N_CLASSES > 2 else 1
    dtype_str = "uint8" if cfg.DATA.N_CLASSES < 255 else "uint16"
    if len(img_ids) != len(ids):
        raise ValueError(
            "Different number of CSV files and images found ({} vs {}). "
            "Please check that every image has one and only one CSV file".format(len(ids), len(img_ids))
        )

    if cfg.PROBLEM.NDIM == "2D":
        req_columns = ["axis-0", "axis-1"] if channels == 1 else ["axis-0", "axis-1", "class"]
    else:
        req_columns = ["axis-0", "axis-1", "axis-2"] if channels == 1 else ["axis-0", "axis-1", "axis-2", "class"]

    cpd = cfg.PROBLEM.DETECTION.CENTRAL_POINT_DILATION
    ellipse_footprint = generate_ellipse_footprint(cpd)

    # Distribute files by rank
    rank = get_rank()
    world_size = get_world_size()
    it = range(rank, len(ids), world_size)

    print(f"Rank {rank}: Creating {data_type} detection masks . . .")
    for i in tqdm(it, disable=not is_main_process()):
        img_filename = os.path.splitext(ids[i])[0] + img_ext
        file_path = os.path.join(label_dir, ids[i])
        
        if not os.path.exists(os.path.join(img_dir, img_filename)):
            warnings.warn("No image found for CSV file: {}. Using the image that's in the same spot (within the CSV files list) where "
                "the CSV file is in its own list of CSV files. Check if it is correct!".format(file_path)
            )
            img_filename = img_ids[i]

        out_path = os.path.join(out_dir, img_filename)

        if os.path.exists(out_path):
            continue
               
        # 1. Get shape information without loading the whole image
        if img_ext not in [".zarr", ".n5"]:
            img_info = read_img_as_ndarray(os.path.join(img_dir, img_filename), is_3d=not cfg.PROBLEM.NDIM == "2D")
            shape = img_info.shape[:-1]
            is_h5 = False
        else:
            img_zarr_file, img_data = read_chunked_data(os.path.join(img_dir, img_filename))
            shape = img_data.shape if img_data.ndim == 3 else img_data.shape[:-1]
            if isinstance(img_zarr_file, h5py.File): img_zarr_file.close()
            is_h5 = looks_like_hdf5(img_filename)

        # 2. Initialize the disk-backed mask (Zarr or H5) instead of np.zeros
        os.makedirs(out_dir, exist_ok=True)
        out_shape = shape + (channels,)
        
        if working_with_chunked_data:
            if is_h5:
                fid_mask = h5py.File(out_path, "w")
                ds_kwargs = {
                    "shape": out_shape,
                    "dtype": dtype_str,
                    "chunks": pick_chunks(out_shape, dtype_str, target_mb=4.0),
                    "compression": "gzip",
                    "compression_opts": 4,
                    "shuffle": True
                }
                mask = fid_mask.create_dataset("data", **ds_kwargs)
            else:
                mask = zarr.open(out_path, mode="w", shape=out_shape, dtype=dtype_str, zarr_format=3)
        else:
            mask = np.zeros(out_shape, dtype=dtype_str)

        # 3. Process CSV points
        df = pd.read_csv(file_path).dropna()
        df = df.rename(columns=lambda x: x.strip())
        cols_not_in_file = [x for x in req_columns if x not in df.columns]
        if len(cols_not_in_file) > 0:
            if len(cols_not_in_file) == 1:
                m = f"'{cols_not_in_file[0]}' column is not present in CSV file: {file_path}"
            else:
                m = f"{cols_not_in_file} columns are not present in CSV file: {file_path}"
            raise ValueError(m)

        # Obtaining coords (axis-0: Z, axis-1: Y, axis-2: X)
        coords = [df["axis-0"].astype(int), df["axis-1"].astype(int)]
        if cfg.PROBLEM.NDIM == "3D":
            coords.append(df["axis-2"].astype(int))
        
        class_points = df["class"].astype(int) if "class" in df.columns else [1] * len(coords[0])

        # 4. Paint points directly into the disk-backed array
        for j in range(len(coords[0])):
            c_point = class_points[j]
            # --- A. Coordinate Setup ---
            # Convert global coordinates to integers immediately
            global_c = [int(coords[d][j]) for d in range(len(shape))]
            
            # Skip if center point is outside array boundaries
            if any(global_c[d] < 0 or global_c[d] >= shape[d] for d in range(len(shape))):
                continue

            # --- B. Dynamic Slicing (Handles 2D and 3D) ---
            slices = []
            rel_coords = []
            for d in range(len(shape)):
                start = max(0, global_c[d] - 1 - cpd[d])
                end = min(shape[d], global_c[d] + 2 + cpd[d]) 
                slices.append(slice(start, end))
                rel_coords.append(global_c[d] - start)

            target_slice = tuple(slices)

            # --- C. Create the Patch (Local Dilation) ---
            # Determine patch shape by looking at the slice size
            local_chunk = mask[target_slice] 
            patch_shape = local_chunk.shape[:-1] # Exclude channel dimension
            patch = np.zeros(patch_shape, dtype=np.uint8)
            patch[tuple(rel_coords)] = 1
            update = binary_dilation_scipy(patch, iterations=1, structure=ellipse_footprint)

            # --- D. Multi-Channel Update (Disk-Backed) ---
            # Channel 0: Occupancy (Binary)
            # Only update where the mask is currently 0
            mask_to_fill = (local_chunk[..., 0] == 0) & (update > 0)
            local_chunk[mask_to_fill, 0] = 1 
            
            # Channel 1: Class/Instance ID
            if channels > 1:
                local_chunk[mask_to_fill, 1] = c_point

            # Write the modified chunk back to the disk-backed array
            mask[target_slice] = local_chunk

        # Finalize
        if is_h5 and working_with_chunked_data:
            fid_mask.close()
        elif not working_with_chunked_data:
            save_tif(np.expand_dims(mask, 0), out_dir, [img_filename])
