"""Convert instance labels into multi-channel training targets."""
import os
import numpy as np
import edt
import pandas as pd
from numpy.typing import NDArray
from typing import List, Dict, Optional
from tqdm import tqdm
from scipy.ndimage import center_of_mass, binary_fill_holes, grey_closing
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path, connected_components
from skimage.segmentation import find_boundaries
from skimage.morphology import disk, dilation, erosion, skeletonize
from skimage.measure import regionprops_table

from biapy.data.omnipose_core import omnipose_masks_to_flows
from biapy.utils.util import seg2aff_pni, seg_widen_border
from biapy.data.data_manipulation import save_tif

from .channel_layout import channel_physical_offsets, unique_labels_fast
from .flows import instances_to_flows
from .weight_maps import unet_border_weight_map, touching_mask_nd
from .rays import generate_rays, radial_distances
from .hover import create_HoVe_channels
from .detection import generate_ellipse_footprint


__all__ = [
    "instance_mask_dtype",
    "labels_into_channels",
    "norm_channel",
    "slice_from_props",
    "skeleton_main_branch",
]

# Channels that require float storage (distance / flow / identity / rays / weights).
_FLOAT_INSTANCE_CHANNELS = frozenset(
    {"Dc", "Dn", "D", "Z", "V", "H", "R", "We", "Gv", "Gh", "Gz", "I"}
)


def instance_mask_dtype(mode: List[str], channel_extra_opts: Optional[Dict] = None):
    """
    Return the NumPy dtype for instance-channel masks given ``DATA_CHANNELS``.

    Mirrors the allocation dtype used by :func:`labels_into_channels` so Zarr/H5
    export and in-memory GT stay consistent.
    """
    channel_extra_opts = channel_extra_opts or {}
    if any(ch in mode for ch in _FLOAT_INSTANCE_CHANNELS):
        return np.float32
    if "Db" in mode:
        if channel_extra_opts.get("Db", {}).get("val_type", "norm") == "discretize":
            return np.uint8
        return np.float32
    if "E_offset" in mode:
        # Fixed dtype so every sample gets the same one, regardless of the source label file's own
        # dtype/instance count (per-file dtypes broke torch.stack in collate on mixed batches).
        return np.uint16
    return np.uint8


def labels_into_channels(
    instance_labels: NDArray, 
    mode: List[str] = ["I", "C"], 
    channel_extra_opts: Dict = {},
    resolution: List[int|float] = [1,1,1], 
    save_dir: Optional[str] = None,
) -> NDArray:
    """
    Convert input semantic or instance segmentation data masks into different binary channels to train an instance segmentation problem.

    Parameters
    ----------
    instance_labels : 3D/4D Numpy array
        Instance labels to be used to extract the channels from. E.g. ``(200, 1000, 1000, 1)``

    mode : List, optional
        Operation mode. Possible values: ``C``, ``BC``, ``BCM``, ``BCD``, ``BD``, ``BCDv2``, ``Dv2``, ``BDv2`` and ``BP``.
         - 'B' stands for 'Binary segmentation', containing each instance region without the contour.
         - 'C' stands for 'Contour', containing each instance contour.
         - 'D' stands for 'Distance', each instance containing its distance to its own boundary, normalized
           per instance to ``[0, 1]``, and the background set to ``-1``.
         - 'M' stands for 'Mask', contains the B and the C channels, i.e. the foreground mask.
           Is simply achieved by binarizing input instance masks.
         - 'Dv2' stands for 'Distance V2', which is an updated version of 'D' channel calculating background distance as well.
         - 'P' stands for 'Points' and contains the central points of an instance (as in Detection workflow)
         - 'A' stands for 'Affinities" and contains the affinity values for each dimension

    channel_extra_opts : dict, optional
        Additional options for each output channel (e.g., {"I": {"erosion": 1}}).

    resolution : Tuple of int/float
        Resolution of the data, in ``(z,y,x)`` to calibrate coordinates. E.g. ``[30,8,8]``.

    save_dir : str, optional
        Path to store samples of the created array just to debug it is correct.

    Returns
    -------
    new_mask : 3D/4D Numpy array
        Instance representations. The shape will be as the input ``instance_labels`` but with the amount of channels
        requested. E.g. ``(200, 1000, 1000, 3)``
    """
    assert len(resolution) == 3, "'resolution' must be a list of 3 int/float"
    assert instance_labels.ndim in [3, 4]
    # Physical channel offsets (handle expanding channels so 'I' lands after the 'R' block, not on it).
    channel_offsets = channel_physical_offsets(mode, channel_extra_opts)
    c_number = 0
    for ch in mode:
        if ch == "R":
            nrays = channel_extra_opts["R"]["nrays"]
            c_number += nrays
        elif ch == "A":
            affs = (
                len(channel_extra_opts["A"]["z_affinities"])
                +len(channel_extra_opts["A"]["y_affinities"])
                +len(channel_extra_opts["A"]["x_affinities"])
            )
            c_number += affs
        elif ch in ["E_sigma", "E_seediness"]:
            continue  # not special channels, just extra targets for embeddings
        else:
            c_number += 1

    dtype = instance_mask_dtype(mode, channel_extra_opts)
    new_mask = np.zeros(instance_labels.shape[:-1] + (c_number,), dtype=dtype)
    vol = instance_labels[..., 0]

    if np.issubdtype(vol.dtype, np.floating):
        vol = vol.astype(np.uint32)

    # Omnipose builds its distance field ('Db') and flow field ('Gv'/'Gh'/'Gz') from the same Eikonal
    # relaxation. Compute it once here and share it between both channel blocks below.
    _omni_cache: Dict = {}

    def _omni_flows():
        if not _omni_cache:
            _omni_cache["T"], _omni_cache["mu"] = omnipose_masks_to_flows(vol)
        return _omni_cache["T"], _omni_cache["mu"]

    # Precompute regionprops only when needed
    needs_props = False
    if (
        any(x in mode for x in ("Z", "V", "H", "Gv", "Gh", "Gz"))
        or ("P" in mode and channel_extra_opts.get("P", {}).get("type", "") == "skeleton")
        or ("Sk" in mode)
        or ("Dc" in mode)
        or ("D" in mode)
    ):
        needs_props = True
    # label, bbox, centroid (you didn't have intensity stats here)
    props_tbl = regionprops_table(vol, properties=("label", "bbox", "centroid"))
    if needs_props:
        # Convenience view as list of labels
        instances = list(props_tbl["label"])
        instance_count = len(instances)
    else:
        instances = sorted(list(unique_labels_fast(vol)))
        instance_count = len(instances)
        instances = [inst for inst in instances if inst != 0] # remove background

    if instance_count <= 1:
        return new_mask  # only background
    disable_tqdm = False if instance_count >= 2000 else True

    fg_mask = (vol > 0).astype(np.uint8)
    bg_mask = (vol == 0).astype(np.uint8)

    # Precompute horizontal/vertical/depth channels if any of H/V/Z is requested
    if any(ch in mode for ch in ("Z", "V", "H")):
        norm_flag = True
        for ch in ("Z", "V", "H"): 
            if ch in channel_extra_opts and "norm" in channel_extra_opts[ch]:
                norm_flag = bool(channel_extra_opts[ch]["norm"])
                break
        hv_channels = create_HoVe_channels(
            vol,
            ref_point="center",
            normalize_values=norm_flag,
            calc_props=props_tbl,
        )

    # ---------- Foreground (F) ----------
    if "F" in mode:
        er_k = channel_extra_opts.get("F", {}).get("erosion", 0)
        dil_k = channel_extra_opts.get("F", {}).get("dilation", 0)  
        mask = fg_mask.astype(np.uint8)
   
        erode, dilate = False, False
        if (isinstance(er_k, int) and er_k > 0) or (isinstance(er_k, list) and any([x for x in er_k if x > 0])):
            erode = True
        if (isinstance(dil_k, int) and dil_k > 0) or (isinstance(dil_k, list) and any([x for x in dil_k if x > 0])):
            dilate = True
        if erode or dilate:
            mask = np.zeros_like(fg_mask, dtype=vol.dtype)
            dil_k = [dil_k,]*mask.ndim if isinstance(dil_k, int) else dil_k
            dil_k = generate_ellipse_footprint(dil_k)
            er_k = [er_k,]*mask.ndim if isinstance(er_k, int) else er_k
            er_k = generate_ellipse_footprint(er_k)
            for lb in tqdm(instances, disable=disable_tqdm):
                m = (vol == lb)
                if not np.any(m):
                    continue
                if dilate:
                    m = dilation(m.astype(np.uint8), footprint=dil_k, mode="min").astype(np.uint8)
                if erode:
                    m = erosion(m.astype(np.uint8), footprint=er_k, mode="max").astype(np.uint8)
                mask[m > 0] = lb
        new_mask[..., mode.index("F")] = mask

    # ---------- Background (B) ----------
    if "B" in mode:
        er_k = channel_extra_opts.get("B", {}).get("erosion", 0)
        dil_k = channel_extra_opts.get("B", {}).get("dilation", 0)            
        erode, dilate = False, False
        mask = bg_mask.astype(np.uint8)

        if (isinstance(er_k, int) and er_k > 0) or (isinstance(er_k, list) and any([x for x in er_k if x > 0])):
            erode = True
        if (isinstance(dil_k, int) and dil_k > 0) or (isinstance(dil_k, list) and any([x for x in dil_k if x > 0])):
            dilate = True
        if erode or dilate:
            mask = np.zeros_like(fg_mask, dtype=np.uint8)
            dil_k = [dil_k,]*mask.ndim if isinstance(dil_k, int) else dil_k
            dil_k = generate_ellipse_footprint(dil_k)
            er_k = [er_k,]*mask.ndim if isinstance(er_k, int) else er_k
            er_k = generate_ellipse_footprint(er_k)
            for lb in tqdm(instances, disable=disable_tqdm):
                m = (vol == lb)
                if not np.any(m):
                    continue
                if dilate:
                    m = erosion(m.astype(np.uint8), footprint=dil_k, mode="max").astype(np.uint8)
                if erode:
                    m = dilation(m.astype(np.uint8), footprint=er_k, mode="min").astype(np.uint8)
                mask[m > 0] = 1
        new_mask[..., mode.index("B")] = mask

    # ---------- P (central part) ----------
    if "P" in mode:
        p_opts = channel_extra_opts.get("P", {})
        p_type = p_opts.get("type", "centroid")
        p_dil  = p_opts.get("dilation", 1)
        p_ero  = p_opts.get("erosion", 1)

        p_skel_mode = p_opts.get("skeleton_mode", "full")
        p_out = np.zeros_like(fg_mask, dtype=np.uint8)
        if p_type == "skeleton":
            for i, lb in tqdm(enumerate(instances), disable=disable_tqdm):
                slc = slice_from_props(props_tbl, i, vol.ndim)
                sub = (vol[slc] == lb)
                sk = skeletonize(sub)
                if p_skel_mode == "main":
                    sk = skeleton_main_branch(sk)
                p_out[slc] += sk
        else:
            com_list = center_of_mass(fg_mask, labels=vol, index=instances)
            if p_out.ndim == 2:
                H, W = p_out.shape
                for cy, cx in com_list:
                    y = int(round(cy)); x = int(round(cx))
                    if 0 <= y < H and 0 <= x < W:
                        p_out[y, x] = 1
            elif p_out.ndim == 3:
                Z, Y, X = p_out.shape
                for cz, cy, cx in com_list:
                    z = int(round(cz)); y = int(round(cy)); x = int(round(cx))
                    if 0 <= z < Z and 0 <= y < Y and 0 <= x < X:
                        p_out[z, y, x] = 1
            else:
                raise ValueError(f"Unsupported ndim {p_out.ndim} for P[type='centroid']")

        if (isinstance(p_dil, int) and p_dil > 0) or (isinstance(p_dil, list) and any([x for x in p_dil if x > 0])):
            p_dil = [p_dil,]*p_out.ndim if isinstance(p_dil, int) else p_dil
            p_out = dilation(p_out, footprint=generate_ellipse_footprint(p_dil), mode="min").astype(np.uint8)
        if (isinstance(p_ero, int) and p_ero > 0) or (isinstance(p_ero, list) and any([x for x in p_ero if x > 0])):
            p_ero = [p_ero,]*p_out.ndim if isinstance(p_ero, int) else p_ero
            p_out = erosion(p_out, footprint=generate_ellipse_footprint(p_ero), mode="max").astype(np.uint8)

        new_mask[..., mode.index("P")] = p_out

    # ---------- C (contours) ----------
    if "C" in mode:
        c_mode = channel_extra_opts.get("C", {}).get("mode", "thick")
        if c_mode == "dense":
            fg = fg_mask
            if fg.ndim == 2:
                rim = dilation(fg, disk(1), mode="min").astype(np.uint8) ^ fg
                new_mask[..., mode.index("C")] = rim
            else:
                out = np.zeros_like(fg)
                for j in range(fg.shape[0]):
                    out[j] = (dilation(fg[j], disk(1), mode="min").astype(np.uint8) ^ fg[j])
                new_mask[..., mode.index("C")] = out
        else:
            new_mask[..., mode.index("C")] = find_boundaries(vol, mode=c_mode).astype(np.uint8)

    # ---------- Dc (distance to center/skeleton) ----------
    if "Dc" in mode:
        dc_type = channel_extra_opts.get("Dc", {}).get("type", "centroid")
        dc_channel = np.zeros_like(vol, dtype=np.float32)
        
        if vol.ndim == 3:        
            cz_tab = props_tbl['centroid-0']
            cy_tab = props_tbl['centroid-1']
            cx_tab = props_tbl['centroid-2']
        else:
            cz_tab = []
            cy_tab = props_tbl['centroid-0']
            cx_tab = props_tbl['centroid-1']

        for i, lb in tqdm(enumerate(instances), disable=disable_tqdm):
            slc = slice_from_props(props_tbl, i, vol.ndim)
            sub = (vol[slc] == lb)
            if not sub.any():
                continue

            if dc_type == "skeleton":
                sk = skeletonize(sub)              
                dist_to_sk = edt.edt(~sk, anisotropy=resolution, parallel=-1)
                dc_channel[slc][sub] = dist_to_sk[sub]
            else: 
                if vol.ndim == 3:
                    cz = float(cz_tab[i]); cy = float(cy_tab[i]); cx = float(cx_tab[i])
                    zz, yy, xx = np.ogrid[slc[0], slc[1], slc[2]]
                    dist = np.sqrt((zz - cz)**2 + (yy - cy)**2 + (xx - cx)**2)
                    dc_channel[slc][sub] = dist[sub]
                else:
                    cy = float(cy_tab[i]); cx = float(cx_tab[i])
                    yy, xx = np.ogrid[slc[0], slc[1]]
                    dist = np.sqrt((yy - cy)**2 + (xx - cx)**2)
                    dc_channel[slc][sub] = dist[sub]

        assert isinstance(dc_channel, np.ndarray), "Expected dc_channel to be a numpy array"
        if channel_extra_opts.get("Dc", {}).get("norm", False):
            dc_channel = norm_channel(
                dc_channel, 
                vol, 
                instances,
            )
        new_mask[..., mode.index("Dc")] = dc_channel 

    # ---------- Db (distance to boundary) ----------
    if "Db" in mode:
        val_type = channel_extra_opts.get("Db", {}).get("val_type", "norm")
        if val_type == "omnipose":
            db_channel = _omni_flows()[0].copy()
            dist_bg = float(channel_extra_opts.get("Db", {}).get("dist_bg", 5.0))
            db_channel[db_channel <= 0] = -dist_bg
            val_type = None

        db_channel = edt.edt(vol, anisotropy=resolution, parallel=-1)
        if val_type is not None:
            # db_channel = edt.edt(vol, anisotropy=resolution, parallel=-1)
            assert isinstance(db_channel, np.ndarray), "Expected db to be a numpy array"

        if val_type in ["norm", "discretize"]:
            db_channel = norm_channel(
                db_channel,
                vol,
                instances,
            )
            if val_type == "discretize":
                db_dis_bin_size = 0.1
                db_dis_K = int(round(1.0 / db_dis_bin_size))  # 10
            
                db_channel = np.clip(db_channel, 0.0, 1.0)
                fg = fg_mask.astype(bool)

                bin_idx = np.floor(db_channel / db_dis_bin_size).astype(np.uint8)
                bin_idx = np.clip(bin_idx, 0, db_dis_K - 1)

                labels = np.zeros(db_channel.shape, dtype=np.uint8)
                labels[fg] = bin_idx[fg] + 1
                db_channel = labels

        new_mask[...,  mode.index("Db")] = db_channel

    # ---------- Dn (distance to neighbor) ----------
    if "Dn" in mode:
        dn_opts = channel_extra_opts.get("Dn", {})
        dn_norm = bool(dn_opts.get("norm", False))
        power = float(dn_opts.get("decline_power", 3.0)) 
        closing_size  = int(dn_opts.get("closing_size", 3))

        dn_channel = np.zeros_like(vol, dtype=np.float32)
        has_neighbor_px = np.zeros_like(vol, dtype=bool)

        for lab in tqdm(instances, disable=disable_tqdm): 
            cur = (vol == lab)
            if not np.any(cur):
                continue

            other_instances = fg_mask & (~cur)
            if not np.any(other_instances):
                continue

            has_neighbor_px[cur] = True

            fg = (bg_mask | cur)
            d = edt.edt(fg, anisotropy=resolution, parallel=-1).astype(np.float32)

            if dn_norm:
                d_cell = d[cur].copy()
                m = d_cell.max()
                if m > 0:
                    d_cell /= m
                else:
                    d_cell.fill(0.0)
                dn_channel[cur] = 1.0 - d_cell
            else:
                dn_channel[cur] = d[cur]

        invert_mask = has_neighbor_px

        if not dn_norm:
            if np.any(invert_mask):
                M = float(dn_channel[invert_mask].max())
                if M > 0:
                    dn_channel[invert_mask] = M - dn_channel[invert_mask]

        if closing_size > 0:
            size = (closing_size,) * dn_channel.ndim
            dn_channel = grey_closing(dn_channel, size=size)

        if power is not None and power != 1.0:
            if dn_norm :
                dn_channel = np.power(dn_channel, power, dtype=np.float32)
            else:
                if np.any(invert_mask):
                    M2 = float(dn_channel[invert_mask].max())
                    if M2 > 0:
                        tmp = dn_channel[invert_mask] / M2
                        tmp = np.power(tmp, power, dtype=np.float32)
                        dn_channel[invert_mask] = tmp * M2

        new_mask[..., mode.index("Dn")] = dn_channel.astype(np.float32)
        
    # ---------- D (per-instance distance, [-1, 1]) ----------
    if "D" in mode:
        eps = 1e-6
        d_res = tuple(resolution) if vol.ndim == 3 else tuple(resolution[-2:])

        d_channel = np.zeros(vol.shape, dtype=np.float32)
        for i, lb in tqdm(enumerate(instances), disable=disable_tqdm):
            slc = slice_from_props(props_tbl, i, vol.ndim)
            slc = tuple(slice(max(0, s.start - 1), min(d, s.stop + 1)) for s, d in zip(slc, vol.shape))

            mask = binary_fill_holes(vol[slc] == lb)
            assert isinstance(mask, np.ndarray), "Expected mask to be a numpy array"
            if not mask.any():
                continue

            inst_edt = edt.edt(mask.astype(np.uint8), anisotropy=d_res, parallel=-1)
            edt_max = float(inst_edt.max())
            if edt_max < eps:
                continue

            energy = (inst_edt / (edt_max + eps)) * mask
            d_channel[slc] = np.maximum(d_channel[slc], energy)

        d_channel[d_channel == 0] = -1.0

        new_mask[..., mode.index("D")] = d_channel
        
    # ---------- H / V / Z (horizontal/vertical/depth channels) ----------
    if "Z" in mode:
        new_mask[..., mode.index("Z")] = hv_channels[...,0]
    if "V" in mode:
        ch_pos = 0 if new_mask[..., mode.index("V")].ndim == 2 else 1
        new_mask[..., mode.index("V")] = hv_channels[...,ch_pos]
    if "H" in mode:
        ch_pos = 1 if new_mask[..., mode.index("H")].ndim == 2 else 2
        new_mask[..., mode.index("H")] = hv_channels[...,ch_pos]

    # ---------- Gv / Gh / Gz (flow-like channels) ----------
    if 'Gv' in mode:
        gtype = channel_extra_opts.get("Gv", {}).get("gradient_type", "cellpose")
        if gtype == "omnipose":
            mu = _omni_flows()[1]
            Gz = mu[-3] if vol.ndim == 3 else None
            Gv, Gh = mu[-2], mu[-1]
        else:
            Gv, Gh, Gz = instances_to_flows(vol, resolution=resolution, niter="auto", gradient_type=gtype)

        if "Gz" in mode and Gz is not None:
            new_mask[..., mode.index("Gz")] = Gz
        new_mask[..., mode.index("Gv")] = Gv
        new_mask[..., mode.index("Gh")] = Gh

    # ---------- T (touching area) ----------
    if "T" in mode:
        new_mask[..., mode.index("T")] = touching_mask_nd(
            vol,
            connectivity=new_mask[..., mode.index("T")].ndim
        )

    # ---------- A (affinities) ----------
    if "A" in mode:
        ins_vol = vol
        wb = int(channel_extra_opts["A"].get("widen_borders", 1))
        if wb:
            ins_vol = seg_widen_border(vol, tsz_h=wb)
            
        a_start = channel_offsets["A"]
        for k, (zaff, yaff, xaff) in enumerate(
            zip(
                channel_extra_opts["A"].get("z_affinities", []),
                channel_extra_opts["A"].get("y_affinities", []),
                channel_extra_opts["A"].get("x_affinities", []),
            )
        ):
            affs = seg2aff_pni(ins_vol, dz=zaff, dy=yaff, dx=xaff, dtype=dtype)
            affs = np.transpose(affs, (1, 2, 3, 0))
            new_mask[..., a_start + k * 3 : a_start + (k + 1) * 3] = affs

    # ---------- R (radial distances) ----------
    if "R" in mode:
        r_opts = channel_extra_opts.get("R", {})
        ndim = 2 if new_mask[..., mode.index("R")].ndim == 2 else 3
        nrays = int(r_opts.get("nrays", 32 if ndim == 2 else 96))

        rays = generate_rays(n_rays=nrays, ndim=ndim).astype(np.float32)
        spacing = None if new_mask[..., mode.index("R")].ndim == 2 else resolution

        new_mask[..., mode.index("R"):mode.index("R")+nrays] = radial_distances(vol, rays, spacing=spacing)

    # ---------- E (Embeddings) ----------
    if "E_offset" in mode:
        new_mask[..., mode.index("E_offset")] = vol.copy()

    # ---------- I (raw instance labels) ----------
    if "I" in mode:
        new_mask[..., channel_offsets["I"]] = vol.copy()

    # ---------- Sk (tubed skeleton; Skeleton Recall target) ----------
    if "Sk" in mode:
        sk_opts = channel_extra_opts.get("Sk", {})
        sk_dil = sk_opts.get("dilation", 1)
        sk_out = np.zeros_like(fg_mask, dtype=np.uint8)
        # Skeletonize per instance so neurons that touch keep separate centrelines. OR (not '+=') so
        # the channel stays binary where two instance bounding boxes overlap.
        for i, lb in tqdm(enumerate(instances), disable=disable_tqdm):
            slc = slice_from_props(props_tbl, i, vol.ndim)
            sub = (vol[slc] == lb)
            if not sub.any():
                continue
            sk_out[slc] |= skeletonize(sub).astype(np.uint8)
        if (isinstance(sk_dil, int) and sk_dil > 0) or (isinstance(sk_dil, list) and any(x > 0 for x in sk_dil)):
            sk_dil = [sk_dil,] * sk_out.ndim if isinstance(sk_dil, int) else sk_dil
            sk_out = dilation(sk_out, footprint=generate_ellipse_footprint(sk_dil), mode="min").astype(np.uint8)
            # Clip the tube back to the foreground: dilation overshoots wherever a neurite is
            # thinner than the tube radius.
            sk_out &= fg_mask
        new_mask[..., channel_offsets["Sk"]] = sk_out

    if "We" in mode:
        mask_to_use = vol
        if "F" in mode:
            mask_to_use = new_mask[..., mode.index("F")]
        elif "B" in mode:
            mask_to_use = new_mask[..., mode.index("B")]
        spacing = list(resolution[-mask_to_use.ndim:])
        new_mask[..., mode.index("We")] =  unet_border_weight_map(mask_to_use, w0=10.0, sigma=5.0, resolution=spacing)

    if "F" in mode:
        new_mask[..., mode.index("F")] = new_mask[..., mode.index("F")] > 0

    # ---------- M (Legacy mask used in CartoCell) ----------
    if "M" in mode: 
        f_ch = new_mask[..., mode.index("F")]
        c_ch = new_mask[..., mode.index("C")]
        new_mask[..., mode.index("M")] = np.clip(f_ch + c_ch, 0, 1).astype(np.uint8)

    # Save examples of each channel
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        for j, mod in enumerate(mode):
            if mod == "B":
                suffix = "_background.tif"
            elif mod == "F":
                suffix = "_foreground.tif"
            elif mod == "P":
                suffix = "_central_part.tif"
            elif mod == "C":
                suffix = "_contour.tif"
            elif mod == "H":
                suffix = "_horizontal_distance.tif"
            elif mod == "V":
                suffix = "_vertical_distance.tif"
            elif mod == "Z":
                suffix = "_z_distance.tif"
            elif mod == "Gv":
                suffix = "_vertical_flow.tif"
            elif mod == "Gh":
                suffix = "_horizontal_flow.tif"
            elif mod == "Gz":
                suffix = "_z_flow.tif"
            elif mod == "Db":
                suffix = "_distance_to_border.tif"
            elif mod == "Dc":
                suffix = "_distance_to_center.tif"
            elif mod == "Dn":
                suffix = "_distance_to_neighbor.tif"
            elif mod == "D":
                suffix = "_distance.tif"
            elif mod == "R":
                suffix = "_radial_distances.tif"
            elif mod == "T":
                suffix = "_touching.tif"
            elif mod == "A":
                suffix = "_affinity.tif"
            elif mod == "E_offset":
                suffix = "_embedding_instances.tif"
            elif mod == "I":
                suffix = "_instances.tif"
            elif mod in ["E_sigma", "E_seediness"]:
                continue  
            elif mod == "We":
                suffix = "_border_weights.tif"
            elif mod == "Sk":
                suffix = "_tubed_skeleton.tif"
            elif mod == "M":
                suffix = "_CartoCell_M_channel.tif"
            else:
                raise ValueError("Unknown channel type: {}".format(mod))

            aux = new_mask[..., j]
            aux = np.expand_dims(np.expand_dims(aux, -1), 0)
            save_tif(aux, save_dir, filenames=["vol_" + mod + suffix], verbose=False)

        save_tif(
            np.expand_dims(instance_labels, 0),
            save_dir,
            filenames=["vol_original_labels.tif"],
            verbose=False,
        )
    return new_mask


def norm_channel(channel: NDArray, vol: NDArray, instances: list[int]) -> NDArray:
    """
    Normalize a channel based on instance masks.

    Parameters
    ----------
    channel : NDArray
        The channel to normalize (e.g. db_channel).
    vol : NDArray
        Instance mask volume, same shape as channel.
    instances : list[int]
        List of instance IDs in `vol`. Background (0) will be ignored.

    Returns
    -------
    NDArray
        Normalized channel, same shape as input.
    """
    instances = [inst for inst in instances if inst != 0]  # drop background
    normed = np.zeros_like(channel, dtype=np.float32)

    for inst in instances:
        mask = (vol == inst)
        if not np.any(mask):
            continue

        values = channel[mask]
        mi, ma = values.min(), values.max()

        if ma == mi:
            normed[mask] = 0
        else:
            normed[mask] = (values - mi) / (ma - mi)

    return normed


def slice_from_props(props_tbl: pd.DataFrame | dict, i: int, ndim: int) -> tuple[slice, ...]:
    """
    Get a slice representation from the properties table for a specific instance.

    Parameters
    ----------
    props_tbl : pd.DataFrame | dict
        The properties table containing region properties.
    i : int
        The index of the instance in the properties table.
    ndim : int
        The number of dimensions (2 or 3).

    Returns
    -------
    tuple[slice, ...]
        A tuple of slice objects representing the bounding box of the instance.
    """
    if ndim == 2:
        y0 = int(props_tbl['bbox-0'][i])
        x0 = int(props_tbl['bbox-1'][i])
        y1 = int(props_tbl['bbox-2'][i])
        x1 = int(props_tbl['bbox-3'][i])
        return (slice(y0, y1), slice(x0, x1))
    elif ndim == 3:
        z0 = int(props_tbl['bbox-0'][i])
        y0 = int(props_tbl['bbox-1'][i])
        x0 = int(props_tbl['bbox-2'][i])
        z1 = int(props_tbl['bbox-3'][i])
        y1 = int(props_tbl['bbox-4'][i])
        x1 = int(props_tbl['bbox-5'][i])
        return (slice(z0, z1), slice(y0, y1), slice(x0, x1))
    else:
        raise ValueError("Only 2D or 3D volumes are supported.")


def skeleton_main_branch(sk: NDArray) -> NDArray:
    """
    Prune a skeleton down to its longest path, discarding side branches.

    ``skimage.morphology.skeletonize`` follows every protrusion of the input shape,
    so a dendrite-like instance with spine bumps ends up with a skeleton branching
    into each spine. This keeps only the "main body" of the skeleton: the two
    farthest-apart pixels (found via a two-pass shortest-path search, the standard
    way to get a tree's diameter) and the path connecting them, which follows the
    main shaft rather than any of its protrusions.

    Parameters
    ----------
    sk : ndarray of bool
        Skeleton mask, as returned by ``skimage.morphology.skeletonize``. 2D or 3D.

    Returns
    -------
    ndarray of bool
        Same shape as ``sk``, with only the main-branch pixels set.
    """
    coords = np.argwhere(sk)
    n = len(coords)
    if n < 3:
        return sk.copy()

    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=np.sqrt(sk.ndim) + 1e-6, output_type="ndarray")
    if len(pairs) == 0:
        return sk.copy()

    weights = np.linalg.norm(coords[pairs[:, 0]] - coords[pairs[:, 1]], axis=1)
    graph = coo_matrix(
        (
            np.concatenate([weights, weights]),
            (
                np.concatenate([pairs[:, 0], pairs[:, 1]]),
                np.concatenate([pairs[:, 1], pairs[:, 0]]),
            ),
        ),
        shape=(n, n),
    ).tocsr()

    n_components, comp_labels = connected_components(graph, directed=False)
    if n_components > 1:
        main_comp = np.argmax(np.bincount(comp_labels))
        keep = np.flatnonzero(comp_labels == main_comp)
        coords = coords[keep]
        graph = graph[keep][:, keep]
        if len(coords) < 3:
            main = np.zeros_like(sk)
            main[tuple(coords.T)] = True
            return main

    dist_from_0 = shortest_path(graph, method="D", directed=False, indices=0)
    end_a = int(np.argmax(dist_from_0))
    dist_from_a, predecessors = shortest_path(
        graph, method="D", directed=False, indices=end_a, return_predecessors=True
    )
    end_b = int(np.argmax(dist_from_a))

    path_idx = [end_b]
    while path_idx[-1] != end_a:
        prev = predecessors[path_idx[-1]]
        if prev < 0:
            break
        path_idx.append(prev)

    main = np.zeros_like(sk)
    main[tuple(coords[path_idx].T)] = True
    return main
