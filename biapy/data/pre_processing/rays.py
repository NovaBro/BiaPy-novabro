"""Radial distance computation (StarDist-style) and Euler integration."""
import numpy as np
from numba import njit
from numpy.typing import NDArray
from typing import Optional, Sequence
from scipy.ndimage import map_coordinates


__all__ = [
    "generate_rays",
    "radial_distances",
    "euler_integration",
]


def generate_rays(n_rays: int, ndim: int, jitter: bool=False, seed: int=0):
    """
    Unit directions in R^ndim.
    - 2D: uniform angles on circle -> (R,2) [dx,dy]
    - 3D: Fibonacci sphere -> (R,3) [dx,dy,dz]

    Parameters
    ----------
    n_rays : int
        Number of rays to generate.
    ndim : int
        Dimensionality (2 or 3).
    jitter : bool, optional
        Whether to add jitter to 3D rays (default: False).
    seed : int, optional
        Random seed for jitter (default: 0).    

    Returns
    -------
    rays : (n_rays, 2) or (n_rays, 3) Numpy array
        Unit vectors along which to compute distances.
    """
    if ndim == 2:
        a = np.linspace(0, 2*np.pi, n_rays, endpoint=False, dtype=np.float32)
        return np.stack([np.cos(a), np.sin(a)], axis=1).astype(np.float32)
    elif ndim == 3:
        rng = np.random.default_rng(seed) if jitter else None
        i = np.arange(n_rays, dtype=np.float32)
        phi = (1 + np.sqrt(5.0)) / 2.0
        z = 1 - 2*(i + 0.5) / n_rays
        r = np.sqrt(np.maximum(0.0, 1 - z*z))
        theta = 2*np.pi*i/phi
        if jitter:
            theta += rng.uniform(-np.pi/n_rays, np.pi/n_rays, size=n_rays)
            z += rng.uniform(-1/n_rays, 1/n_rays, size=n_rays)
            z = np.clip(z, -1.0, 1.0); r = np.sqrt(np.maximum(0.0, 1 - z*z))
        x = r * np.cos(theta); y = r * np.sin(theta)
        dirs = np.stack([x, y, z], axis=1).astype(np.float32)
        dirs /= (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12)
        return dirs
    else:
        raise ValueError("Only 2D and 3D are supported.")


@njit(cache=True, nogil=True)
def _radial_distances_2d(labels, rays_idx, ray_step_phys, max_steps, max_dist):
    """
    Compiled (numba) 2D inner loop of :func:`radial_distances`.

    Mirrors StarDist's compiled ``c_star_dist``: from every foreground pixel it marches along each ray in
    unit index-space steps until the label changes or the image leaves the field of view, then applies a
    half-step boundary correction along the ray's dominant axis. Results match the reference Python loop.

    Parameters
    ----------
    labels : (H, W) int32 Numpy array
        Instance labels (0 = background).

    rays_idx : (n_rays, 2) float32 Numpy array
        Unit ray directions in index (row, col) order.

    ray_step_phys : (n_rays,) float32 Numpy array
        Physical length of one index-space step along each ray (accounts for anisotropic spacing).

    max_steps : int
        Maximum number of steps to march (large enough to reach any boundary).

    max_dist : float
        Cap for the returned distances, or a negative value to disable capping.

    Returns
    -------
    D : (H, W, n_rays) float32 Numpy array
        Radial distance to the instance boundary along each ray; 0 on background.
    """
    H, W = labels.shape
    n_rays = rays_idx.shape[0]
    D = np.zeros((H, W, n_rays), np.float32)
    for i in range(H):
        for j in range(W):
            inst = labels[i, j]
            if inst <= 0:
                continue
            for k in range(n_rays):
                uy = rays_idx[k, 0]
                ux = rays_idx[k, 1]
                # dominant-axis half-step correction (constant per ray).
                ay = uy if uy >= 0.0 else -uy
                ax = ux if ux >= 0.0 else -ux
                max_comp = (ay if ay > ax else ax) + 1e-12
                t_corr = 1.0 - 0.5 / max_comp
                xy = 0.0
                xx = 0.0
                for _ in range(max_steps):
                    xy += uy
                    xx += ux
                    ii = int(np.rint(i + xy))
                    jj = int(np.rint(j + xx))
                    out = ii < 0 or ii >= H or jj < 0 or jj >= W
                    changed = (not out) and (labels[ii, jj] != inst)
                    if out or changed:
                        cy = xy - t_corr * uy
                        cx = xx - t_corr * ux
                        dist = np.sqrt(cy * cy + cx * cx) * ray_step_phys[k]
                        if max_dist >= 0.0 and dist > max_dist:
                            dist = max_dist
                        D[i, j, k] = dist
                        break
    return D


@njit(cache=True, nogil=True)
def _radial_distances_3d(labels, rays_idx, ray_step_phys, max_steps, max_dist):
    """
    Compiled (numba) 3D counterpart of :func:`_radial_distances_2d`.

    Parameters
    ----------
    labels : (A, B, C) int32 Numpy array
        Instance labels (0 = background), in (z, y, x) index order.

    rays_idx : (n_rays, 3) float32 Numpy array
        Unit ray directions in index (z, y, x) order.

    ray_step_phys : (n_rays,) float32 Numpy array
        Physical length of one index-space step along each ray (accounts for anisotropic spacing).

    max_steps : int
        Maximum number of steps to march (large enough to reach any boundary).

    max_dist : float
        Cap for the returned distances, or a negative value to disable capping.

    Returns
    -------
    D : (A, B, C, n_rays) float32 Numpy array
        Radial distance to the instance boundary along each ray; 0 on background.
    """
    A, B, C = labels.shape
    n_rays = rays_idx.shape[0]
    D = np.zeros((A, B, C, n_rays), np.float32)
    for a in range(A):
        for b in range(B):
            for c in range(C):
                inst = labels[a, b, c]
                if inst <= 0:
                    continue
                for k in range(n_rays):
                    u0 = rays_idx[k, 0]
                    u1 = rays_idx[k, 1]
                    u2 = rays_idx[k, 2]
                    m0 = u0 if u0 >= 0.0 else -u0
                    m1 = u1 if u1 >= 0.0 else -u1
                    m2 = u2 if u2 >= 0.0 else -u2
                    max_comp = m0
                    if m1 > max_comp:
                        max_comp = m1
                    if m2 > max_comp:
                        max_comp = m2
                    max_comp += 1e-12
                    t_corr = 1.0 - 0.5 / max_comp
                    x0 = 0.0
                    x1 = 0.0
                    x2 = 0.0
                    for _ in range(max_steps):
                        x0 += u0
                        x1 += u1
                        x2 += u2
                        ii = int(np.rint(a + x0))
                        jj = int(np.rint(b + x1))
                        kk = int(np.rint(c + x2))
                        out = ii < 0 or ii >= A or jj < 0 or jj >= B or kk < 0 or kk >= C
                        changed = (not out) and (labels[ii, jj, kk] != inst)
                        if out or changed:
                            c0 = x0 - t_corr * u0
                            c1 = x1 - t_corr * u1
                            c2 = x2 - t_corr * u2
                            dist = np.sqrt(c0 * c0 + c1 * c1 + c2 * c2) * ray_step_phys[k]
                            if max_dist >= 0.0 and dist > max_dist:
                                dist = max_dist
                            D[a, b, c, k] = dist
                            break
    return D


def radial_distances(
    labels: NDArray,
    rays: NDArray,
    max_dist: Optional[float] = None,
    spacing: Optional[Sequence[float]] = None,
) -> NDArray:
    """
    Compute radial distances from each foreground pixel to the instance boundary along specified rays.

    Parameters
    ----------
    labels : NDArray
        2D or 3D array of instance labels (0 = background, 1..N = instances).
    rays : (n_rays, 2) or (n_rays, 3) Numpy array
        Unit vectors along which to compute distances. Expected in Cartesian order [x,y] or [x,y,z]
        as returned by generate_rays.
    max_dist : float, optional
        Maximum distance to cap at. If None, no capping is done.
    spacing : sequence of float, optional
        Physical spacing of the data in axis order [y,x] for 2D or [z,y,x] for 3D.
        If None, assumes isotropic spacing of 1.0.

    Returns
    -------
    D : NDArray
        Array of shape (H, W, n_rays) or (D, H, W, n_rays) with distances in physical units.
        Background pixels have distance 0 in all rays.
    """
    labels = np.asarray(labels)
    ndim = labels.ndim
    assert rays.ndim == 2 and rays.shape[1] == ndim
    spacing = np.ones(ndim, np.float32) if spacing is None else np.asarray(spacing, np.float32)
    shape = labels.shape
    n_rays = rays.shape[0]

    # generate_rays returns Cartesian [x,y] or [x,y,z] order; convert to index [row,col] or
    # [z_idx,y_idx,x_idx] by reversing axes so marching steps match dist_to_coord_nd reconstruction.
    rays_cart = rays.astype(np.float32)
    rays_cart /= (np.linalg.norm(rays_cart, axis=1, keepdims=True) + 1e-12)
    rays_idx = rays_cart[:, ::-1].copy()  # Cartesian→index: [x,y]→[y,x] or [x,y,z]→[z,y,x]

    # per-ray physical step length: rays_idx and spacing are both in index/axis order
    ray_step_phys = np.linalg.norm(rays_idx * spacing, axis=1).astype(np.float32)  # shape (n_rays,)

    # Hot loop JIT-compiled with numba (StarDist uses a compiled C++ 'c_star_dist'), so per-batch
    # regeneration from the augmented labels is cheap.
    max_steps = int(np.ceil(np.linalg.norm(shape))) + 1  # guaranteed to reach any boundary
    labels_c = np.ascontiguousarray(labels).astype(np.int32)
    max_dist_c = -1.0 if max_dist is None else float(max_dist)
    if ndim == 2:
        return _radial_distances_2d(labels_c, rays_idx, ray_step_phys, max_steps, max_dist_c)
    else:
        return _radial_distances_3d(labels_c, rays_idx, ray_step_phys, max_steps, max_dist_c)


def euler_integration(flow: NDArray, coords: NDArray, n_steps: int = 200, dt: float = 1.0, suppressed: bool = True):
    """
    Euler integration of flow field starting at coords.
    
    Parameters
    ----------
    flow : (2, H, W) or (3, D, H, W) Numpy array
        Flow field (y,x) or (z,y,x).
    coords : (N, 2) or (N, 3) Numpy array
        Starting coordinates (y,x) or (z,y,x) in index space.
    n_steps : int
        Number of integration steps.
    dt : float
        Integration step size.
    suppressed : bool
        Whether to use time-suppressed integration (dt/(t+1)) or not (constant dt). 

    Returns
    -------
    pos : (N, 2) or (N, 3) Numpy array
        Final positions after integration.
    """
    pos = coords.astype(float).copy()
    H, W = flow.shape[1:]

    for t in range(n_steps):
        # Interpolate flow at current positions
        fy = map_coordinates(flow[0], [pos[:,0], pos[:,1]], order=1, mode='nearest')
        fx = map_coordinates(flow[1], [pos[:,0], pos[:,1]], order=1, mode='nearest')
        step = np.stack([fy, fx], axis=1)

        # suppression factor
        factor = dt / (t+1) if suppressed else dt

        pos += factor * step

        # keep inside bounds
        pos[:,0] = np.clip(pos[:,0], 0, H-1)
        pos[:,1] = np.clip(pos[:,1], 0, W-1)

    return pos  # final positions for clustering
