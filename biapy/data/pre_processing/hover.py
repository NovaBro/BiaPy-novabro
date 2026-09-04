"""HoVer-Net horizontal/vertical/depth distance channels."""
import numpy as np
from numpy.typing import NDArray
from typing import Dict, List, Optional
from tqdm import tqdm
from skimage.measure import regionprops_table


__all__ = [
    "create_HoVe_channels",
]


def create_HoVe_channels(
    data: NDArray, 
    ref_point: str = "center", 
    label_to_pre_site: Optional[Dict] = None, 
    normalize_values: bool = True,
    calc_props: Optional[Dict] = None,
    axis_order: str = "ZYX",
    resolution: List[int|float] = [1,1,1], 
):
    """
    Obtain the horizontal and vertical distance maps for each instance.
    
    Depth distance is also calculated if the ``data`` provided is 3D.

    Parameters
    ----------
    data : 2D/3D Numpy array
        Instance mask to create horizontal/vertical/depth channels from. E.g. ``(500, 500)`` for 2D and 
        ``(200, 1000, 1000)`` for 3D.

    ref_point : str, optional
        Reference point used to create the horizontal/vertical/depth channels.
        Possible values are ``center`` and ``presynaptic``. ``center`` points to the centroid,
        while ``presynaptic`` points to the presynaptic site (and requires
        ``label_to_pre_site``).

    label_to_pre_site : dict, optional
        Reference of the presynaptic site for each label within the provided volume (``data``).

    normalize_values : bool, optional
        Whether to normalize the values or not.

    calc_props : dict, optional
        If region properties have already been calculated, they can be provided here to avoid recalculation.

    resolution : list of int or float, optional
        Physical resolution of the data in each dimension. Used to scale the horizontal/vertical/depth values 
        to physical units if provided. Default is [1,1,1] (isotropic).

    Returns
    -------
    new_mask : 3D/4D Numpy array
        Horizontal/vertical/depth channels. E.g. ``(500, 500, 2)`` for 2D and ``(200, 1000, 1000, 3)`` for 3D.
    """
    assert ref_point in ["center", "presynaptic"]
    if ref_point == "presynaptic" and label_to_pre_site is None:
        raise ValueError("'label_to_pre_site' must be provided when 'ref_point' is 'presynaptic'")

    orig_data = data.copy()  # instance ID map
    dim = data.ndim
    x_map = np.zeros(orig_data.shape, dtype=np.float32)
    y_map = np.zeros(orig_data.shape, dtype=np.float32)
    if dim == 3:
        z_map = np.zeros(orig_data.shape, dtype=np.float32)

    if calc_props is None:
        props = regionprops_table(orig_data, properties=("label", "bbox", "centroid"))
    else:
        props = calc_props

    for k, inst_id in tqdm(enumerate(props["label"]), total=len(props["label"]), leave=False):
        inst_map = np.array(orig_data == inst_id, np.uint8)
        if dim == 2:
            inst_box = [props["bbox-0"][k], props["bbox-2"][k], props["bbox-1"][k], props["bbox-3"][k]]
        else:
            inst_box = [
                props["bbox-0"][k],
                props["bbox-3"][k],
                props["bbox-1"][k],
                props["bbox-4"][k],
                props["bbox-2"][k],
                props["bbox-5"][k],
            ]

        # Extract the patch
        if dim == 2:
            inst_box[0] = max(0, inst_box[0] - 2)
            inst_box[2] = max(0, inst_box[2] - 2)
            inst_box[1] = min(inst_map.shape[0], inst_box[1] + 2)
            inst_box[3] = min(inst_map.shape[1], inst_box[3] + 2)
            inst_map = inst_map[inst_box[0] : inst_box[1], inst_box[2] : inst_box[3]]
        else:
            inst_box[0] = max(0, inst_box[0] - 2)
            inst_box[2] = max(0, inst_box[2] - 2)
            inst_box[4] = max(0, inst_box[4] - 2)
            inst_box[1] = min(inst_map.shape[0], inst_box[1] + 2)
            inst_box[3] = min(inst_map.shape[1], inst_box[3] + 2)
            inst_box[5] = min(inst_map.shape[2], inst_box[5] + 2)
            inst_map = inst_map[
                inst_box[0] : inst_box[1],
                inst_box[2] : inst_box[3],
                inst_box[4] : inst_box[5],
            ]

        if dim == 2 and (inst_map.shape[0] < 2 or inst_map.shape[1] < 2):
            continue
        elif dim == 3 and (inst_map.shape[0] < 2 or inst_map.shape[1] < 2 or inst_map.shape[2] < 2):
            continue

        # instance center of mass, rounded to nearest pixel
        if ref_point == "center":
            if dim == 2:
                inst_com = [
                    props["centroid-0"][k],
                    props["centroid-1"][k],
                ]
            else:
                inst_com = [
                    props["centroid-0"][k],
                    props["centroid-1"][k],
                    props["centroid-2"][k],
                ]
        else:  # presynaptic
            assert label_to_pre_site
            if inst_id not in label_to_pre_site:
                raise ValueError(f"Label {inst_id} not in 'label_to_pre_site'")
            inst_com = label_to_pre_site[inst_id]

        # Move reference point inside bbox
        inst_com[0] -= inst_box[0]
        inst_com[1] -= inst_box[2]
        if dim == 3:
            inst_com[2] -= inst_box[4]

        if any(np.isnan(inst_com)):
            continue

        if dim == 2:
            inst_com[0] = int(inst_com[0] + 0.5)
            inst_com[1] = int(inst_com[1] + 0.5)
            inst_y_range = np.arange(1, inst_map.shape[0] + 1)
            inst_x_range = np.arange(1, inst_map.shape[1] + 1)

            # shifting center of pixels grid to instance center of mass/presynaptic site
            inst_x_range -= inst_com[1]
            inst_y_range -= inst_com[0]

            inst_x, inst_y = np.meshgrid(inst_x_range, inst_y_range)
        else:
            inst_com[0] = int(inst_com[0] + 0.5)
            inst_com[1] = int(inst_com[1] + 0.5)
            inst_com[2] = int(inst_com[2] + 0.5)
            inst_z_range = np.arange(1, inst_map.shape[0] + 1)
            inst_y_range = np.arange(1, inst_map.shape[1] + 1)
            inst_x_range = np.arange(1, inst_map.shape[2] + 1)

            # shifting center of pixels grid to instance center of mass/presynaptic site
            inst_z_range -= inst_com[0]
            inst_y_range -= inst_com[1]
            inst_x_range -= inst_com[2]

            inst_z, inst_y, inst_x = np.meshgrid(inst_z_range, inst_y_range, inst_x_range, indexing="ij")

            # remove coord outside of instance (Z)
            inst_z[inst_map == 0] = 0
            inst_z = inst_z.astype("float32")

        # remove coord outside of instance (Y and X)
        inst_y[inst_map == 0] = 0
        inst_x[inst_map == 0] = 0
        inst_x = inst_x.astype("float32")
        inst_y = inst_y.astype("float32")

        if normalize_values:
            # normalize min into -1 scale
            if np.min(inst_y) < 0:
                inst_y[inst_y < 0] /= -np.amin(inst_y[inst_y < 0])
            if np.min(inst_x) < 0:
                inst_x[inst_x < 0] /= -np.amin(inst_x[inst_x < 0])
            if dim == 3:
                if np.min(inst_z) < 0:
                    inst_z[inst_z < 0] /= -np.amin(inst_z[inst_z < 0])
            # normalize max into +1 scale
            if np.max(inst_y) > 0:
                inst_y[inst_y > 0] /= np.amax(inst_y[inst_y > 0])
            if np.max(inst_x) > 0:
                inst_x[inst_x > 0] /= np.amax(inst_x[inst_x > 0])
            if dim == 3:
                if np.max(inst_z) > 0:
                    inst_z[inst_z > 0] /= np.amax(inst_z[inst_z > 0])
        else:
            inst_y = inst_y * resolution[-2]  # Scale Y axis
            inst_x = inst_x * resolution[-1]  # Scale X axis
            if dim == 3:
                inst_z = inst_z * resolution[0]  # Scale Z axis

        if dim == 2:
            x_map_box = x_map[inst_box[0] : inst_box[1], inst_box[2] : inst_box[3]]
            x_map_box[inst_map > 0] = inst_x[inst_map > 0]

            y_map_box = y_map[inst_box[0] : inst_box[1], inst_box[2] : inst_box[3]]
            y_map_box[inst_map > 0] = inst_y[inst_map > 0]
        else:
            z_map_box = z_map[inst_box[0] : inst_box[1], inst_box[2] : inst_box[3], inst_box[4] : inst_box[5]]
            z_map_box[inst_map > 0] = inst_z[inst_map > 0]

            y_map_box = y_map[inst_box[0] : inst_box[1], inst_box[2] : inst_box[3], inst_box[4] : inst_box[5]]
            y_map_box[inst_map > 0] = inst_y[inst_map > 0]

            x_map_box = x_map[inst_box[0] : inst_box[1], inst_box[2] : inst_box[3], inst_box[4] : inst_box[5]]
            x_map_box[inst_map > 0] = inst_x[inst_map > 0]

    # ``axis_order`` may be given either as axis letters ("ZYX") or as the channel names the
    # instance-segmentation workflow uses for them ("Z"/"V"/"H"); accept both, and drop the depth
    # entry on 2D data where there is no z map to stack.
    per_axis = {"Z": None, "Y": y_map, "X": x_map}
    if dim == 3:
        per_axis["Z"] = z_map
    aliases = {"Z": "Z", "V": "Y", "H": "X", "Y": "Y", "X": "X"}

    stack = []
    for ch in axis_order:
        axis = aliases.get(ch)
        if axis is None:
            raise ValueError("Unknown entry '{}' in 'axis_order'; expected any of ZYX / ZVH".format(ch))
        if per_axis[axis] is not None:
            stack.append(per_axis[axis])
    hv_map = np.stack(stack, axis=-1)

    return hv_map
