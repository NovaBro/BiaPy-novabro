"""Synapse channel creation for CREMI-format data."""
import os
import warnings
import h5py
import zarr
import numpy as np
from numpy.typing import NDArray
from typing import Dict, List, Optional, Sequence, Tuple, Union
from tqdm import tqdm
from scipy.ndimage import binary_dilation as binary_dilation_scipy, uniform_filter
from scipy.spatial import cKDTree

from biapy.utils.misc import is_main_process, get_rank, get_world_size
from biapy.data.data_3D_manipulation import (
    order_dimensions,
    read_chunked_nested_data,
    looks_like_hdf5,
    pick_chunks,
)

from .detection import generate_ellipse_footprint
from .hover import create_HoVe_channels


__all__ = [
    "synapse_channel_creation",
]


def _in_bounds(p: np.ndarray, shape_zyx: Tuple[int, int, int]) -> bool:
    """Check if a point p (z,y,x) is within the bounds of a shape (Z,Y,X)."""
    return bool(np.all((p >= 0) & (p < np.asarray(shape_zyx))))


def _bbox_from_points(points_zyx: np.ndarray, width_zyx: np.ndarray, shape_zyx: Tuple[int, int, int]) -> List[int]:
    """Compute a bounding box [z0,z1,y0,y1,x0,x1] that contains all points with margin."""
    shape = np.asarray(shape_zyx)
    lo = np.maximum(0, points_zyx.min(axis=0) - width_zyx)
    hi = np.minimum(shape, points_zyx.max(axis=0) + width_zyx)
    return [int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2])]


def _make_output_array(fname: str, data_shape_zyx, channels: int, zinfo: Dict, dtype_str="float32"):
    """Create an output Zarr or HDF5 array for the generated mask."""
    os.makedirs(os.path.dirname(fname), exist_ok=True)

    out_data_shape = np.array(data_shape_zyx, dtype=int)
    axes = zinfo["axes_order"]

    if "C" not in axes:
        out_shape = tuple(out_data_shape) + (channels,)
        out_order = axes + "C"
        c_pos = -1
    else:
        out_shape = out_data_shape.copy()
        out_shape[axes.index("C")] = channels
        out_shape = tuple(int(s) for s in out_shape)
        out_order = axes
        c_pos = axes.index("C")

    is_h5 = looks_like_hdf5(fname)
    fid_mask = None

    if is_h5:
        base, _ = os.path.splitext(fname)
        fid_mask = h5py.File(base + ".h5", "w")
        ds_kwargs = {
            "shape": out_shape,
            "dtype": dtype_str,
            "chunks": pick_chunks(out_shape, dtype_str, target_mb=4.0),
            "compression": "gzip",
            "compression_opts": 4,
            "shuffle": True,
        }
        mask = fid_mask.create_dataset("data", **ds_kwargs)
    else:
        mask = zarr.open(fname, mode="w", shape=out_shape, dtype=dtype_str, zarr_format=3)

    return mask, fid_mask, out_shape, out_order, c_pos


def _clip_slices(z, y, x, hz, hy, hx, Z, Y, X):
    z0, z1 = max(0, z - hz), min(Z, z + hz + 1)
    y0, y1 = max(0, y - hy), min(Y, y + hy + 1)
    x0, x1 = max(0, x - hx), min(X, x + hx + 1)
    return slice(z0, z1), slice(y0, y1), slice(x0, x1)


def _beam_score(smoothed, z, y, x, beam_hw, score_mode="p10"):
    hz, hy, hx = beam_hw
    Z, Y, X = smoothed.shape
    slz, sly, slx = _clip_slices(z, y, x, hz, hy, hx, Z, Y, X)
    slab = smoothed[slz, sly, slx]
    if slab.size == 0:
        return np.inf
    if score_mode == "min":
        return float(slab.min())
    elif score_mode == "p10":
        return float(np.percentile(slab, 10))
    else:
        raise ValueError(f"Unknown score_mode: {score_mode}")


def synapse_channel_creation(
    data_info: Dict,
    zarr_data_information: Dict,
    savepath: str,
    mode: List[str] = ["F_pre", "F_post"],
    channel_extra_opts: Dict[str, Dict] = {},
    verbose: bool = False,
):
    """
    Create different channels that represent a synapse segmentation problem to train an instance segmentation problem.
    
    This function is only prepared to read an H5/Zarr file that follows `CREMI data format <https://cremi.org/data/>`__.

    Parameters
    ----------
    data_info : dict
        All patches that can be extracted from all the Zarr/H5 samples in ``data_path``.

    zarr_data_information : dict
        Information when using Zarr/H5 files.

    savepath : str
        Path to save the data created.

    mode : List, optional
        Operation mode. 

    channel_extra_opts : dict, optional
        Extra options for specific channels.

    verbose : bool, optional
        Whether to print warnings about out-of-bounds synaptic points (default: False).
    """
    # -------------------------------------------------------
    # 1. Determine Channel Count based on Mode
    # -------------------------------------------------------
    selected_mode = ""
    if all(ch in mode for ch in ["F_pre", "F_post"]) and len(mode) == 2:
        channels = 2
        dtype_str = "uint8"
        selected_mode = "simpsyn"
    elif all(ch in mode for ch in ["F_post", "Z", "V", "H"]) and len(mode) == 4:
        channels = 4
        dtype_str = "float32"
        norm = True if any([channel_extra_opts.get(k, {}).get("norm", True) for k in ["Z", "V", "H"]]) else False
        selected_mode = "synful"
    elif all(ch in mode for ch in ["F_cleft"]) and len(mode) == 1:
        channels = 1
        dtype_str = "uint8"
        selected_mode = "cleft"
        cleft_dilation = channel_extra_opts.get("F_cleft", {}).get("dilation", [1, 3, 3])    
        cleft_footprint = generate_ellipse_footprint(cleft_dilation)
        cleft_search_dilation = channel_extra_opts.get("F_cleft", {}).get("search_dilation", [1, 5, 5])
        cleft_n_samples = int(channel_extra_opts.get("F_cleft", {}).get("n_samples", 51))
        cleft_t_range = channel_extra_opts.get("F_cleft", {}).get("t_range", (0.15, 0.85))

        beam_halfwidth = channel_extra_opts.get("F_cleft", {}).get("beam_halfwidth", [0, 3, 3])
        drop_rel = float(channel_extra_opts.get("F_cleft", {}).get("drop_rel", 0.20))
        drop_abs = float(channel_extra_opts.get("F_cleft", {}).get("drop_abs", 10.0))
        baseline_frac = float(channel_extra_opts.get("F_cleft", {}).get("baseline_frac", 0.15))
        min_persist = int(channel_extra_opts.get("F_cleft", {}).get("min_persist", 2))
    elif all(ch in mode for ch in ["F_post"]) and len(mode) == 1:
        channels = 1
        dtype_str = "uint8"
        selected_mode = "F_post_only"
    else:
        raise ValueError(f"Unsupported mode: {mode}")  

    if selected_mode == "synful":
        presite_dilation = channel_extra_opts.get("H", {}).get("dilation", [3, 25, 25])
    else:
        presite_dilation = channel_extra_opts.get("F_pre", {}).get("dilation", [1, 3, 3])
    postsite_dilation = channel_extra_opts.get("F_post", {}).get("dilation", [1, 3, 3])    

    pre_footprint = generate_ellipse_footprint(presite_dilation)
    post_footprint = generate_ellipse_footprint(postsite_dilation)

    unique_files = []
    unique_shapes = []
    for i in range(len(data_info)):
        if data_info[i]["filepath"] not in unique_files:
            unique_files.append(data_info[i]["filepath"])
            unique_shapes.append(data_info[i]["full_shape"])

    rank = get_rank()
    world_size = get_world_size()
    it = range(rank, len(unique_files), world_size)

    width = np.array([max(a,b) for a,b in zip(presite_dilation, postsite_dilation)])    
    print("Collecting all pre/post-synaptic points")
    for idx in tqdm(it, disable=not is_main_process()):
        filename, data_shape = unique_files[idx], tuple(unique_shapes[idx])
        print(f"Processing file: {filename}")

        # Take all the information within the dataset
        files = []
        file, ids = read_chunked_nested_data(filename, zarr_data_information["id_path"])
        ids = list(np.array(ids))
        files.append(file)
        file, partners = read_chunked_nested_data(filename, zarr_data_information["partners_path"])
        partners = np.array(partners)
        files.append(file)
        file, locations = read_chunked_nested_data(filename, zarr_data_information["locations_path"])
        locations = np.array(locations)
        files.append(file)
        file, resolution = read_chunked_nested_data(filename, zarr_data_information["resolution_path"])
        files.append(file)
        try:
            resolution = resolution.attrs["resolution"]
        except:
            raise ValueError(
                "There is no 'resolution' attribute in '{}'. Add it like: data['{}'].attrs['resolution'] = (8,8,8)".format(
                    zarr_data_information["resolution_path"], zarr_data_information["resolution_path"]
                )
            )

        if selected_mode == "cleft":
            data_file, raw_data = read_chunked_nested_data(filename, zarr_data_information["raw_data_path"])

        # Close files
        for f in files:
            if isinstance(f, h5py.File):
                f.close()
        del files

        id_to_pos = {sid: i for i, sid in enumerate(ids)}
        shape_zyx = tuple(int(x) for x in data_shape)

        pre_post_points = {}
        pre_seen, post_seen = set(), set()
        pre_missed, post_missed = 0, 0

        for i in tqdm(range(len(partners)), disable=not is_main_process()):
            pre_id, post_id = partners[i]
            pre_idx = id_to_pos.get(pre_id)
            post_idx = id_to_pos.get(post_id)
            if pre_idx is None or post_idx is None:
                continue

            pre_loc = (locations[pre_idx] // resolution).astype(int)
            post_loc = (locations[post_idx] // resolution).astype(int)

            pre_ok = _in_bounds(pre_loc, shape_zyx)
            post_ok = _in_bounds(post_loc, shape_zyx)

            if not pre_ok:
                if verbose:
                    warnings.warn(f"Discarding presynaptic point {pre_loc} out of shape: {shape_zyx}")
                if pre_id not in pre_seen:
                    pre_missed += 1
            if not post_ok:
                if verbose:
                    warnings.warn(f"Discarding postsynaptic point {post_loc} out of shape: {shape_zyx}")
                if post_id not in post_seen:
                    post_missed += 1

            if pre_ok and post_ok:
                pre_key = tuple(pre_loc.tolist())
                pre_post_points.setdefault(pre_key, []).append(tuple(post_loc.tolist()))

            pre_seen.add(pre_id)
            post_seen.add(post_id)

        print(f"Total unique pre-synaptic points: {len(pre_seen)}")
        print(f"Total unique post-synaptic points: {len(post_seen)}")
        print(f"Total pre-synaptic points missed: {pre_missed}")
        print(f"Total post-synaptic points missed: {post_missed}\n")

        if not pre_post_points:
            continue

        # output file
        out_fname = os.path.join(savepath, os.path.basename(filename))
        mask, fid_mask, out_shape, out_order, c_pos = _make_output_array(
            out_fname, shape_zyx, channels, zarr_data_information, dtype_str=dtype_str
        )

        if selected_mode == "synful":
            _process_synapses_by_chunks_of_data(
                channel_mode=mode,
                selected_mode=selected_mode,
                resolution=resolution,
                pre_post_points=pre_post_points,
                shape_zyx=shape_zyx,
                mask=mask,
                fid_mask=fid_mask,
                out_shape=out_shape,
                out_order=out_order,
                c_pos=c_pos,
                width=width,
                pre_footprint=pre_footprint,
                post_footprint=post_footprint,
                norm=norm,
            )
        else:
            if selected_mode not in ["simpsyn", "cleft", "F_post_only"]:
                raise NotImplementedError(f"Mode {selected_mode} not implemented for processing by synapse pairs.")
            
            print("Processing synapse pairs . . .")
            for pre_point_global, post_sites in tqdm(pre_post_points.items(), disable=not is_main_process()):
                if not post_sites:
                    continue

                pre_point_global = np.asarray(pre_point_global, dtype=int)
                post_sites_arr = np.asarray(post_sites, dtype=int)

                bbox_points = []
                bbox_points.append(pre_point_global)
                bbox_points.append(post_sites_arr)

                bbox_points = np.vstack([p if p.ndim == 2 else p[None, :] for p in bbox_points])
                bbox = _bbox_from_points(bbox_points, width, shape_zyx)
                patch_shape = (bbox[1] - bbox[0], bbox[3] - bbox[2], bbox[5] - bbox[4])

                data_slices = (
                    slice(bbox[0], bbox[1]),
                    slice(bbox[2], bbox[3]),
                    slice(bbox[4], bbox[5]),
                    slice(0, out_shape[c_pos]),
                )
                data_slices = tuple(order_dimensions(data_slices, input_order="ZYXC", output_order=out_order, default_value=0))

                pre_local = pre_point_global - np.asarray([bbox[0], bbox[2], bbox[4]], dtype=int)

                # -------------------------------------------------------
                # MODE: SimpSyn (F_pre, F_post)
                # -------------------------------------------------------
                if selected_mode == "simpsyn":
                    out_map = np.zeros(patch_shape + (channels,), dtype=np.uint8)

                    out_map[
                        max(0, pre_local[0] - 1) : min(pre_local[0] + 1, out_map.shape[0]),
                        pre_local[1],
                        pre_local[2],
                        mode.index("F_pre"),
                    ] = 1

                    for post_global in post_sites_arr:
                        post_local = post_global - np.asarray([bbox[0], bbox[2], bbox[4]], dtype=int)
                        if not _in_bounds(post_local, patch_shape):
                            raise ValueError(f"Point {post_local.tolist()} out of shape: {patch_shape}")

                        out_map[
                            max(0, post_local[0] - 1) : min(post_local[0] + 1, out_map.shape[0]),
                            post_local[1],
                            post_local[2],
                            mode.index("F_post"),
                        ] = 1

                    for c in range(out_map.shape[-1]):
                        structure = pre_footprint if c == mode.index("F_pre") else post_footprint
                        out_map[..., c] = binary_dilation_scipy(out_map[..., c], iterations=1, structure=structure)

                # -------------------------------------------------------
                # MODE: Cleft (F_cleft)
                # -------------------------------------------------------
                elif selected_mode == "cleft":
                    cleft_pos = 0
                    out_map = np.zeros(patch_shape + (channels,), dtype=np.uint8)
                    
                    raw_data_slices = (
                        slice(bbox[0], bbox[1]),
                        slice(bbox[2], bbox[3]),
                        slice(bbox[4], bbox[5])
                    )
                    raw_data_slices = tuple(order_dimensions(raw_data_slices, input_order="ZYX", output_order=zarr_data_information["axes_order"], default_value=0))
                    raw_patch = np.asarray(raw_data[raw_data_slices], dtype=np.uint8)

                    sz, sy, sx = [int(x) for x in cleft_search_dilation]
                    smoothed = uniform_filter(raw_patch, size=(2 * sz + 1, 2 * sy + 1, 2 * sx + 1), mode="nearest")

                    a, b = cleft_t_range
                    ts = np.linspace(a, b, cleft_n_samples, dtype=np.float32)

                    cleft_seed = np.zeros(patch_shape, dtype=np.uint8)
                    pre_f = pre_local.astype(np.float32)
                    Z, Y, X = patch_shape

                    beam_hw = [int(x) for x in beam_halfwidth]

                    a, b = cleft_t_range
                    ts = np.linspace(a, b, cleft_n_samples, dtype=np.float32)

                    for post_global in post_sites_arr:
                        post_local = post_global - np.asarray([bbox[0], bbox[2], bbox[4]], dtype=int)
                        if not _in_bounds(post_local, patch_shape):
                            continue
                        post_f = post_local.astype(np.float32)

                        pts = post_f[None, :] + ts[:, None] * (pre_f[None, :] - post_f[None, :])

                        prof = np.full((len(ts),), np.inf, dtype=np.float32)
                        coords = np.round(pts).astype(int)

                        for i, (z, y, x) in enumerate(coords):
                            if 0 <= z < Z and 0 <= y < Y and 0 <= x < X:
                                prof[i] = _beam_score(smoothed, z, y, x, beam_hw, score_mode="p10")

                        nb = max(3, int(np.ceil(baseline_frac * len(ts))))
                        base_vals = prof[:nb]
                        base_vals = base_vals[np.isfinite(base_vals)]
                        if base_vals.size == 0:
                            mid = np.round((pre_f + post_f) * 0.5).astype(int)
                            mid = np.clip(mid, [0, 0, 0], np.array(patch_shape) - 1)
                            cleft_seed[tuple(mid.tolist())] = 1
                            continue

                        baseline = float(np.median(base_vals))

                        thr = baseline - max(drop_abs, drop_rel * baseline)

                        hit_idx = None
                        for i in range(nb, len(ts)):
                            if prof[i] <= thr:
                                j_end = min(len(ts), i + min_persist)
                                if np.all(prof[i:j_end] <= thr):
                                    hit_idx = i
                                    break

                        if hit_idx is None:
                            mid0 = nb
                            mid1 = len(ts)
                            i_min = int(np.nanargmin(prof[mid0:mid1])) + mid0
                            hit_idx = i_min

                        z, y, x = coords[hit_idx]
                        z, y, x = int(np.clip(z, 0, Z - 1)), int(np.clip(y, 0, Y - 1)), int(np.clip(x, 0, X - 1))
                        cleft_seed[z, y, x] = 1

                    out_map[..., cleft_pos] = binary_dilation_scipy(cleft_seed, iterations=1, structure=cleft_footprint).astype(np.uint8)

                elif selected_mode == "F_post_only":
                    out_map = np.zeros(patch_shape + (channels,), dtype=np.uint8)

                    for post_global in post_sites_arr:
                        post_local = post_global - np.asarray([bbox[0], bbox[2], bbox[4]], dtype=int)
                        if not _in_bounds(post_local, patch_shape):
                            raise ValueError(f"Point {post_local.tolist()} out of shape: {patch_shape}")

                        out_map[
                            max(0, post_local[0] - 1) : min(post_local[0] + 1, out_map.shape[0]),
                            post_local[1],
                            post_local[2],
                            0,
                        ] = 1

                    structure = post_footprint
                    out_map[..., 0] = binary_dilation_scipy(out_map[..., 0], iterations=1, structure=structure)
                else:
                    raise NotImplementedError(f"Mode {selected_mode} not implemented for processing by synapse pairs.")
                
                current_order = np.arange(out_map.ndim)
                transpose_order = order_dimensions(
                    current_order, input_order="ZYXC", output_order=out_order, default_value=np.nan
                )
                transpose_order = [int(x) for x in transpose_order if not np.isnan(x)]

                patch = out_map.transpose(transpose_order)

                target = mask[data_slices]
                mask[data_slices] = target + patch * (target == 0)

            if isinstance(fid_mask, h5py.File):
                fid_mask.close()
            if "data_file" in locals():
                data_file.close()


def _process_synapses_by_chunks_of_data(
    channel_mode: List[str],
    selected_mode: str,
    resolution: Sequence[float],
    pre_post_points: Dict[Tuple[int, int, int], List[Tuple[int, int, int]]],
    shape_zyx: Tuple[int, int, int],
    mask: Union[h5py.Dataset, zarr.Array], 
    fid_mask: Optional[h5py.File],
    out_shape: Tuple[int, ...], 
    out_order: str, 
    c_pos: Optional[int],
    width: np.ndarray,
    pre_footprint: np.ndarray, 
    post_footprint: np.ndarray,
    norm: bool,
):
    """Process synapses by iterating over chunks of the data."""
    print("Processing synapses by chunks of data . . .")
    if selected_mode != "synful":
        raise NotImplementedError(f"Mode {selected_mode} not implemented for processing by chunks.")

    def _footprint_radius(fp):
        fp = np.asarray(fp)
        return np.array([s // 2 for s in fp.shape], dtype=int)

    seed_reach = np.asarray(width, dtype=int)
    pre_reach  = _footprint_radius(pre_footprint)
    post_reach = _footprint_radius(post_footprint)

    halo = np.maximum.reduce([seed_reach, pre_reach, post_reach]) + 2
    
    cz, cy, cx = 64, 256, 256

    syn_items = list(pre_post_points.items())
    chunk_to_syn = {}

    print("Building spatial index for synapses . . .")
    for syn_id, (pre_pt, post_list) in enumerate(syn_items):
        if not post_list: continue
        
        pre_pt = np.asarray(pre_pt, dtype=int)
        posts = np.asarray(post_list, dtype=int)
        pts = np.vstack([pre_pt[None, :], posts])
        
        zmin, ymin, xmin = np.min(pts, axis=0) - halo
        zmax, ymax, xmax = np.max(pts, axis=0) + halo

        cz0, cz1 = max(0, zmin // cz), min((shape_zyx[0] - 1) // cz, zmax // cz)
        cy0, cy1 = max(0, ymin // cy), min((shape_zyx[1] - 1) // cy, ymax // cy)
        cx0, cx1 = max(0, xmin // cx), min((shape_zyx[2] - 1) // cx, xmax // cx)

        for iz in range(int(cz0), int(cz1) + 1):
            for iy in range(int(cy0), int(cy1) + 1):
                for ix in range(int(cx0), int(cx1) + 1):
                    chunk_to_syn.setdefault((iz, iy, ix), []).append(syn_id)

    z_max, y_max, x_max = map(int, shape_zyx)
    ncz, ncy, ncx = (z_max + cz - 1) // cz, (y_max + cy - 1) // cy, (x_max + cx - 1) // cx
    res_array = np.asarray(resolution, dtype=np.float32)

    for iz in tqdm(range(ncz), disable=not is_main_process()):
        z0c, z1c = iz * cz, min((iz + 1) * cz, z_max)
        for iy in range(ncy):
            y0c, y1c = iy * cy, min((iy + 1) * cy, y_max)
            for ix in range(ncx):
                x0c, x1c = ix * cx, min((ix + 1) * cx, x_max)

                syn_ids = chunk_to_syn.get((iz, iy, ix), [])
                if not syn_ids: continue

                ext_bbox = [
                    max(0, z0c - halo[0]), min(z_max, z1c + halo[0]),
                    max(0, y0c - halo[1]), min(y_max, y1c + halo[1]),
                    max(0, x0c - halo[2]), min(x_max, x1c + halo[2])
                ]
                
                patch_shape = (ext_bbox[1]-ext_bbox[0], ext_bbox[3]-ext_bbox[2], ext_bbox[5]-ext_bbox[4])
                offset = np.array([ext_bbox[0], ext_bbox[2], ext_bbox[4]])

                seeds = np.zeros(patch_shape, dtype=np.uint32)
                mask_to_grow = np.zeros(patch_shape, dtype=np.uint8)
                label_to_pre_site = {}
                label_count = 1

                for syn_id in syn_ids:
                    pre_pt, post_list = syn_items[syn_id]
                    pre_local = np.asarray(pre_pt) - offset
                    
                    for post_pt in post_list:
                        post_local = np.asarray(post_pt) - offset
                        
                        is_relevant = np.all(
                            (post_local >= -halo) & 
                            (post_local < np.asarray(patch_shape) + halo)
                        )

                        if is_relevant:
                            z_idx = int(post_local[0])
                            z0s = max(0, z_idx - seed_reach[0])
                            z1s = min(patch_shape[0], z_idx + seed_reach[0] + 1)
                            
                            yy, xx = int(post_local[1]), int(post_local[2])

                            if 0 <= yy < patch_shape[1] and 0 <= xx < patch_shape[2]:
                                if z0s < z1s:
                                    col = seeds[z0s:z1s, yy, xx]
                                    empty = (col == 0)
                                    if empty.any():
                                        col[empty] = label_count
                                        seeds[z0s:z1s, yy, xx] = col
                                        label_to_pre_site[label_count] = pre_local.tolist()
                                        
                                        if 0 <= z_idx < patch_shape[0]:
                                            mask_to_grow[z_idx, yy, xx] = 1
                                            
                                        label_count += 1

                if label_count == 1: continue

                post_site_map = binary_dilation_scipy(mask_to_grow, structure=post_footprint)
                mask_grow = binary_dilation_scipy(mask_to_grow, structure=pre_footprint)

                seed_coords = np.argwhere(seeds > 0)
                mask_coords = np.argwhere(mask_grow > 0)
                
                if seed_coords.size > 0 and mask_coords.size > 0:
                    tree = cKDTree(seed_coords * res_array)
                    _, nn = tree.query(mask_coords * res_array, workers=-1)
                    grown_labels = np.zeros_like(seeds)
                    grown_labels[mask_coords[:,0], mask_coords[:,1], mask_coords[:,2]] = seeds[seed_coords[nn,0], seed_coords[nn,1], seed_coords[nn,2]]
                    
                    axis_order = "".join([x for x in channel_mode if x in ["H", "V", "Z"]])
                    out_flow = create_HoVe_channels(
                        grown_labels,
                        ref_point="presynaptic",
                        label_to_pre_site=label_to_pre_site,
                        normalize_values=norm,
                        resolution=resolution,
                        axis_order=axis_order,
                    )

                    stack = []
                    for c in channel_mode:
                        if c == "F_post": stack.append(post_site_map[..., None])
                        else:
                            j = axis_order.index(c)
                            stack.append(out_flow[..., j:j+1])
                    
                    out_map = np.concatenate(stack, axis=-1)
                    
                    z0p, z1p = z0c - ext_bbox[0], (z0c - ext_bbox[0]) + (z1c - z0c)
                    y0p, y1p = y0c - ext_bbox[2], (y0c - ext_bbox[2]) + (y1c - y0c)
                    x0p, x1p = x0c - ext_bbox[4], (x0c - ext_bbox[4]) + (x1c - x0c)
                    out_core = out_map[z0p:z1p, y0p:y1p, x0p:x1p, :]

                    transpose_order = [out_order.find(ax) for ax in "ZYXC"]
                    patch = out_core.transpose(np.argsort(transpose_order))

                    data_slices = []
                    for ax in out_order:
                        if ax == 'Z': data_slices.append(slice(z0c, z1c))
                        elif ax == 'Y': data_slices.append(slice(y0c, y1c))
                        elif ax == 'X': data_slices.append(slice(x0c, x1c))
                        elif ax == 'C': data_slices.append(slice(0, out_shape[c_pos]))
                    
                    target = mask[tuple(data_slices)]
                    mask[tuple(data_slices)] = target + patch.astype(target.dtype) * (target == 0)

    if isinstance(fid_mask, h5py.File): 
        fid_mask.close()
