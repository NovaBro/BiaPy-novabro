"""U-Net border weight maps and touching masks."""
import numpy as np
import edt
from numpy.typing import NDArray
from typing import List
from scipy.ndimage import generate_binary_structure, generic_filter
from tqdm import tqdm


__all__ = [
    "unet_border_weight_map",
    "touching_mask_nd",
]


def unet_border_weight_map(
    instances: np.ndarray,
    w0: float = 10.0,
    sigma: float = 5.0,
    apply_only_background: bool = True,
    resolution: List[int|float] | None = None,
) -> np.ndarray:
    """
    U-Net border-aware weight map (Ronneberger et al. 2015) for 2D or 3D labels.

    Parameters
    ----------
    instances : np.ndarray, shape (H, W) or (D, H, W), dtype int
        0/`background` for background, 1..N (or any ints != background) are instance ids.
    
    w0 : float
        Border weight magnitude.
    
    sigma : float
        Spatial decay (in same units as resolution).

    apply_only_background : bool
        If True, apply the exponential term only on background (as in the paper).

    resolution : List[int|float] | None
        Voxel spacing along each axis (z,y,x) or (y,x). If None, isotropic spacing of 1 is assumed.

    Returns
    -------
    w : np.ndarray, same shape as `instances`, dtype float32
        Border weight map.
    """
    if instances.ndim not in (2, 3):
        raise ValueError(f"`instances` must be 2D or 3D, got shape {instances.shape}")

    inst = instances.astype(np.int32, copy=False)
    shp = inst.shape
    ndim = inst.ndim

    # collect unique instance ids excluding background
    ids = np.unique(inst)
    ids = ids[ids != 0]

    # Special handling when exactly one instance is present:
    # treat background as a pseudo-second instance so we still emphasize the object boundary.
    if ids.size == 1:
        lab = ids[0]
        d_obj = edt.edt(inst != lab, anisotropy=resolution, parallel=-1).astype(np.float32, copy=False)
        d_bg = edt.edt(inst != 0, anisotropy=resolution, parallel=-1).astype(np.float32, copy=False)
        denom = 2.0 * (sigma ** 2)
        w_border = w0 * np.exp(-((d_obj + d_bg) ** 2) / denom, dtype=np.float32)
        if apply_only_background:
            w_border *= (inst == 0)
        return w_border

    # Need at least two distinct instances for the (d1 + d2) term to be meaningful
    if ids.size < 2:
        return np.zeros(shp, dtype=np.float32)

    # Per-axis bounding-box padding in voxels: beyond 3*sigma the exponential term
    # is < exp(-9/2) < 0.01, so no update outside this radius can matter.
    res = np.asarray(resolution, dtype=np.float64) if resolution is not None else np.ones(ndim, dtype=np.float64)
    pad_per_axis = (np.ceil(3.0 * sigma / res) + 1).astype(int)

    # Stream through instances maintaining only the two smallest distances per voxel.
    # Memory: O(3 * volume) instead of O(N_instances * volume).
    d1 = np.full(shp, np.inf, dtype=np.float32)
    d2 = np.full(shp, np.inf, dtype=np.float32)

    for lab in tqdm(ids, total=len(ids)):
        # Restrict EDT to a padded bounding box around this instance.
        coords = np.argwhere(inst == lab)
        lo = np.maximum(coords.min(axis=0) - pad_per_axis, 0)
        hi = np.minimum(coords.max(axis=0) + pad_per_axis + 1, shp)
        slices = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))

        # EDT on the subvolume: distance to the nearest non-lab voxel.
        d_sub = edt.edt(inst[slices] != lab, anisotropy=resolution, parallel=-1).astype(np.float32, copy=False)

        # Merge into running top-2 minimums.
        d1_sub = d1[slices]
        d2_sub = d2[slices]
        new_is_smaller = d_sub < d1_sub
        d2[slices] = np.where(new_is_smaller, d1_sub, np.minimum(d2_sub, d_sub))
        d1[slices] = np.minimum(d1_sub, d_sub)

    # Border emphasis term
    denom = 2.0 * (sigma ** 2)
    w_border = w0 * np.exp(-((d1 + d2) ** 2) / denom, dtype=np.float32)

    if apply_only_background:
        w_border *= (inst == 0)

    return w_border


def touching_mask_nd(labels: NDArray, connectivity: int = 1) -> NDArray:
    """
    Create a binary mask of touching pixels/voxels for an N-D labeled instance mask.

    Parameters
    ----------
    labels : NDArray
        N-D array of instance labels (0 = background, 1..N = instances).

    connectivity : int, optional
        Neighborhood connectivity passed to `generate_binary_structure`.
        1 = 6-neigh for 3D / 4-neigh for 2D, 
        2 = 18-neigh for 3D / 8-neigh for 2D,
        3 = 26-neigh for 3D (if ndim==3).

    Returns
    -------
    touch : NDArray
        Binary mask with 1 where a voxel touches at least one *different* instance.
    """
    # Neighborhood footprint including the center
    footprint = generate_binary_structure(labels.ndim, connectivity)

    def is_touching(window):
        center = window[len(window)//2]
        if center == 0:  # background is never touching
            return 0
        # unique neighbor labels (including center); drop 0 and center label
        uniq = np.unique(window)
        return 1 if np.any((uniq != 0) & (uniq != center)) else 0

    touch = generic_filter(
        labels,
        is_touching,
        footprint=footprint,
        mode='constant',
        cval=0
    )
    return touch.astype(np.uint8)
