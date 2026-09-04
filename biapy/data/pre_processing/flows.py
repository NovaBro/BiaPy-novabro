"""
Cellpose/Omnipose flow fields from instance labels.

``instances_to_flows`` is shared by the training-target generation and by the data generator, which
regenerates the flows from the augmented labels so image and target stay consistent under
geometry-resampling augmentations.
"""
import numpy as np
from numba import njit
from numpy.typing import NDArray
from typing import List, Optional, Tuple
from scipy.ndimage import find_objects

from biapy.data.omnipose_core import omnipose_masks_to_flows

__all__ = ["instances_to_flows"]


@njit(cache=True, nogil=True)
def _extend_centers_2d(heat, y_c, x_c, ymed, xmed, n_iter):
    """
    Run Cellpose's heat diffusion on the pixels of a single 2D cell (JIT-compiled).

    Mirrors ``cellpose.dynamics._extend_centers``: ``n_iter`` steps of Moore (8-connected) neighbour
    averaging including self (1/9), with an accumulating source at the centre (``+= 1`` each step).
    Out-of-mask neighbours read as 0 (Dirichlet BC from the 1-px padding).

    The update is Jacobi (all neighbours read from the previous state before any write): values are
    gathered into ``tmp`` and only then scattered back. ``heat`` is modified in place.

    Parameters
    ----------
    heat : 2D float64 array
        Padded diffusion field (bbox + 1 px on each side). Modified in place.
    y_c, x_c : 1D int arrays
        Padded coordinates of the cell's pixels.
    ymed, xmed : int
        Padded coordinate of the cell centre (the diffusion source).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    heat : 2D float64 array
        The diffused field (same object as the input).
    """
    n = y_c.shape[0]
    tmp = np.empty(n, dtype=np.float64)
    for _ in range(n_iter):
        heat[ymed, xmed] += 1.0
        for i in range(n):
            yy = y_c[i]
            xx = x_c[i]
            tmp[i] = (
                heat[yy, xx]
                + heat[yy - 1, xx] + heat[yy + 1, xx]
                + heat[yy, xx - 1] + heat[yy, xx + 1]
                + heat[yy - 1, xx - 1] + heat[yy - 1, xx + 1]
                + heat[yy + 1, xx - 1] + heat[yy + 1, xx + 1]
            ) / 9.0
        for i in range(n):
            heat[y_c[i], x_c[i]] = tmp[i]
    return heat


@njit(cache=True, nogil=True)
def _extend_centers_3d(heat, z_c, y_c, x_c, zmed, ymed, xmed, n_iter):
    """
    Run Cellpose's heat diffusion on the voxels of a single 3D cell (JIT-compiled).

    3D counterpart of :func:`_extend_centers_2d`: 26-connected Moore neighbourhood averaging including
    self (1/27), accumulating source at the centre, Jacobi update, ``heat`` modified in place.

    Parameters
    ----------
    heat : 3D float64 array
        Padded diffusion field (bbox + 1 px on each side). Modified in place.
    z_c, y_c, x_c : 1D int arrays
        Padded coordinates of the cell's voxels.
    zmed, ymed, xmed : int
        Padded coordinate of the cell centre (the diffusion source).
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    heat : 3D float64 array
        The diffused field (same object as the input).
    """
    n = z_c.shape[0]
    tmp = np.empty(n, dtype=np.float64)
    for _ in range(n_iter):
        heat[zmed, ymed, xmed] += 1.0
        for i in range(n):
            zz = z_c[i]
            yy = y_c[i]
            xx = x_c[i]
            acc = 0.0
            for dz in range(-1, 2):
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        acc += heat[zz + dz, yy + dy, xx + dx]
            tmp[i] = acc / 27.0
        for i in range(n):
            heat[z_c[i], y_c[i], x_c[i]] = tmp[i]
    return heat


def instances_to_flows(
    vol: NDArray,
    resolution: List[int | float] = [1, 1, 1],
    niter: int | str = "auto",
    gradient_type: str = "cellpose",
) -> Tuple[NDArray, NDArray, Optional[NDArray]]:
    """
    Compute the Cellpose/Omnipose flow components from an instance label map.

    ``gradient_type="cellpose"``: per-cell heat diffusion from the cell centre (the pixel closest to the
    per-axis mean), then the normalized gradient of that potential -- matching Cellpose's
    ``dynamics.masks_to_flows_cpu``.

    ``gradient_type="omnipose"``: normalized gradient of the per-cell Euclidean distance transform.

    Shared by the training-target generator (:func:`labels_into_channels`) and the data generator, which
    regenerates the flows from the *augmented* labels so the image and the flow target stay consistent
    under augmentations that resample geometry (see
    ``pair_base_data_generator.PairBaseDataGenerator.apply_transform``).

    Parameters
    ----------
    vol : 2D/3D Numpy array
        Instance label map (0 = background), e.g. ``(y, x)`` or ``(z, y, x)``.

    resolution : list of int/float, optional
        Voxel spacing ``(z, y, x)``. Only the last ``vol.ndim`` entries are used.

    niter : int or "auto", optional
        Diffusion steps per cell (Cellpose only). ``"auto"`` uses Cellpose's counts: ``2*(h+w+4)`` in 2D
        and ``6*(d+h+w+3)`` in 3D.

    gradient_type : str, optional
        Either ``"cellpose"`` or ``"omnipose"``.

    Returns
    -------
    Gv, Gh : Numpy arrays
        Y and X flow components (unit vectors inside cells, 0 in background).

    Gz : Numpy array or None
        Z flow component in 3D, ``None`` in 2D.
    """
    Gv = np.zeros(vol.shape, dtype=np.float32)
    Gh = np.zeros(vol.shape, dtype=np.float32)
    Gz = np.zeros(vol.shape, dtype=np.float32) if vol.ndim == 3 else None

    if not np.issubdtype(vol.dtype, np.integer):
        vol = vol.astype(np.int32)

    if gradient_type == "omnipose":
        # Gradient of the Omnipose Eikonal distance field (biapy.data.omnipose_core).
        # mu is (ndim,) + vol.shape in axis order [.., y, x].
        _T, mu = omnipose_masks_to_flows(vol)
        if vol.ndim == 3 and Gz is not None:
            Gz[:] = mu[-3]
        Gv[:] = mu[-2]
        Gh[:] = mu[-1]
        return Gv, Gh, Gz

    # Cellpose strategy: per-cell heat diffusion. find_objects gives each label's bounding box directly
    # (labels absent from the map -- e.g. cropped out by augmentation -- yield None and are skipped).
    slices = find_objects(vol)
    for i, slc in enumerate(slices):
        if slc is None:
            continue
        lb = i + 1
        mask = vol[slc] == lb
        if not mask.any():
            continue

        # 1. Center (heat source): per-axis mean, snapped to the nearest mask pixel.
        coords = np.nonzero(mask)
        centroid = np.array([c.mean() for c in coords])
        coord_stack = np.stack(coords, axis=1).astype(np.float32)
        idx = int(np.argmin(np.sum((coord_stack - centroid) ** 2, axis=1)))
        centers = tuple(int(c[idx]) for c in coords)

        # 2. Iterative diffusion (Cellpose's _extend_centers). Pad by 1 so neighbour accesses stay
        # in-bounds; the padded zeros act as a Dirichlet boundary condition.
        pad = 1
        heat = np.zeros(tuple(s + 2 * pad for s in mask.shape), dtype=np.float64)
        p_coords = tuple(c + pad for c in coords)
        p_center = tuple(c + pad for c in centers)

        if niter == "auto":
            if mask.ndim == 3:
                n_iter_cell = 6 * (int(sum(mask.shape)) + 3)
            else:
                n_iter_cell = 2 * (int(sum(mask.shape)) + 4)
        else:
            n_iter_cell = int(niter)

        if mask.ndim == 2:
            y_c, x_c = (c.astype(np.int64) for c in p_coords)
            ymed, xmed = (int(c) for c in p_center)
            _extend_centers_2d(heat, y_c, x_c, ymed, xmed, int(n_iter_cell))
        else:
            z_c, y_c, x_c = (c.astype(np.int64) for c in p_coords)
            zmed, ymed, xmed = (int(c) for c in p_center)
            _extend_centers_3d(heat, z_c, y_c, x_c, zmed, ymed, xmed, int(n_iter_cell))

        # 3. Gradient of the padded heat (voxel spacing for anisotropic data).
        if vol.ndim == 3:
            grads = np.gradient(heat, resolution[0], resolution[1], resolution[2])
        else:
            grads = np.gradient(heat, resolution[1], resolution[2])

        # 4. Normalize. Epsilon goes outside the sqrt and stays negligible (1e-60): inside it would
        # floor the magnitude and crush the tiny-but-valid gradients far from the centre.
        mag = np.sqrt(sum(g[p_coords] ** 2 for g in grads)) + 1e-60

        if vol.ndim == 3 and Gz is not None:
            Gz[slc][mask] = grads[0][p_coords] / mag
            Gv[slc][mask] = grads[1][p_coords] / mag
            Gh[slc][mask] = grads[2][p_coords] / mag
        else:
            Gv[slc][mask] = grads[0][p_coords] / mag
            Gh[slc][mask] = grads[1][p_coords] / mag

    # Flows are left as unit vectors; Cellpose's 5x target scaling is applied in the loss/metric
    # (cellpose_flow_target_scale), not baked into the GT.
    return Gv, Gh, Gz
