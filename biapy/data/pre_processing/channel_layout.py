"""Channel metadata: offsets, affinity names, regeneration flags."""
import numpy as np
from typing import List, Dict, Tuple


__all__ = [
    "unique_labels_fast",
    "instance_channel_needs_regen",
    "affinity_channel_names",
    "affinity_offsets_from_opts",
    "channel_physical_offsets",
]


def unique_labels_fast(a: np.ndarray):
    """
    Find the unique labels in an integer array a in [0, K] in O(n) time and O(K) space.

    Parameters
    ----------
    a : ndarray
        Input array of integers.

    Returns
    -------
    ndarray
        Array of unique labels.
    """
    # a: any shape, integer dtype, all values in [0, K]
    a = np.asarray(a)
    K = int(a.max())
    present = np.zeros(K + 1, dtype=bool)
    present[a.ravel().astype(int)] = True        # O(n) and very cache-friendly
    return np.flatnonzero(present)    # sorted because we scan 0..K


#: Instance-seg channels whose GT is directional (flows, HoVer displacements, StarDist rays,
#: affinities): warping moves them without re-orienting, so they must be regenerated after any
#: geometry-resampling augmentation.
_DIRECTIONAL_CHANNELS = frozenset({"Gv", "Gh", "Gz", "H", "V", "Z", "R", "A"})


def instance_channel_needs_regen(ch: str, channel_extra_opts: Dict = {}) -> bool:
    """Whether a channel's GT must be recomputed from the augmented labels (vs. warped).

    Directional channels are always corrupted by warping; distance channels only when they keep
    absolute (unnormalized) values, since per-cell normalization makes them scale-invariant.
    The tubed skeleton (``Sk``) must also be recomputed: a warped thin centreline is not the
    skeleton of the warped mask (nnU-Net builds it after spatial augmentation).
    Everything else (binary masks, per-instance-normalized ``D``, embedding labels) warps safely.
    """
    opts = (channel_extra_opts or {}).get(ch, {})
    if ch in _DIRECTIONAL_CHANNELS:
        return True
    if ch == "Sk":
        return True
    if ch == "Db":
        return opts.get("val_type", "norm") in ("raw", "omnipose")
    if ch in ("Dc", "Dn"):
        return not opts.get("norm", True)
    return False


def affinity_channel_names(a_opts: Dict) -> List[str]:
    """
    Physical channel names of the ``'A'`` (affinities) block, in the order they are stored.

    The three offset lists are paired **by index**: entry ``k`` of ``z_affinities``/``y_affinities``/
    ``x_affinities`` describes one set of neighbour offsets, and :func:`labels_into_channels` writes
    them as one ``(z, y, x)`` triple per ``k``. The names are therefore interleaved
    (``Az_1, Ay_1, Ax_1, Az_2, Ay_2, Ax_2, ...``), not grouped by axis -- this is the single
    definition of that order, shared by the target generation, the model output-channel metadata
    (``model_output_channel_info``) and the TTA channel spec, so they cannot drift apart.

    Downstream consumers rely on it too: the affinity watershed takes ``data[..., [0, 1, 2]]`` as
    "the first ``(z, y, x)`` triple".

    Parameters
    ----------
    a_opts : dict
        ``DATA_CHANNELS_EXTRA_OPTS[0]['A']``, i.e. the ``z_affinities``/``y_affinities``/
        ``x_affinities`` lists (each defaulting to ``[1]``).

    Returns
    -------
    list of str
        E.g. ``['Az_1', 'Ay_1', 'Ax_1']`` or, for two offset sets,
        ``['Az_1', 'Ay_1', 'Ax_1', 'Az_2', 'Ay_3', 'Ax_3']``.
    """
    offsets = [a_opts.get("{}_affinities".format(ax), [1]) for ax in ("z", "y", "x")]
    if len({len(o) for o in offsets}) != 1:
        raise ValueError(
            "'z_affinities', 'y_affinities' and 'x_affinities' must be lists of equal length; got "
            "{}".format([len(o) for o in offsets])
        )
    names = []
    for triple in zip(*offsets):
        names += ["A{}_{}".format(ax, off) for ax, off in zip(("z", "y", "x"), triple)]
    return names


def affinity_offsets_from_opts(a_opts: Dict, ndim: int) -> List[Tuple[int, ...]]:
    """
    Build the per-channel offset list matching ``labels_into_channels``'s interleaved 'A' layout.

    Shared by every consumer that turns predicted affinities back into instances (plain affinity
    watershed, affinity agglomeration): ``biapy.engine.instance_seg`` and
    ``biapy.engine.membrane_repair`` both call this with their own ``DATA_CHANNELS_EXTRA_OPTS[0]["A"]``.

    Parameters
    ----------
    a_opts : dict
        ``DATA_CHANNELS_EXTRA_OPTS[0]["A"]``, with ``z_affinities``/``y_affinities``/
        ``x_affinities`` (paired by index).

    ndim : int
        Number of spatial dimensions (``2`` or ``3``).

    Returns
    -------
    offsets : list of tuple of int
        One offset per affinity channel, in the same order ``labels_into_channels`` writes them
        (interleaved: all offsets of pair 0, then pair 1, ...).
    """
    y_list = list(a_opts.get("y_affinities", [1]))
    x_list = list(a_opts.get("x_affinities", [1]))
    if ndim == 3:
        z_list = list(a_opts.get("z_affinities", [1]))
        offsets = []
        for z, y, x in zip(z_list, y_list, x_list):
            offsets.extend([(z, 0, 0), (0, y, 0), (0, 0, x)])
    else:
        offsets = []
        for y, x in zip(y_list, x_list):
            offsets.extend([(y, 0), (0, x)])
    return offsets


def channel_physical_offsets(mode: List[str], channel_extra_opts: Dict = {}) -> Dict[str, int]:
    """
    Compute the physical start channel index of each instance-segmentation data channel.

    Most channels occupy a single channel, but some expand: ``'R'`` into ``nrays`` channels and ``'A'``
    into the number of requested affinities. ``'E_sigma'``/``'E_seediness'`` are extra embedding targets
    that are not materialised as their own channels here, so they are skipped. The returned offsets are the
    cumulative widths of the preceding channels, so a channel placed after an expanded block (e.g. the
    virtual ``'I'`` after ``'R'``) gets its true position rather than its index in ``mode`` — matching how
    :func:`labels_into_channels` allocates the array.

    Parameters
    ----------
    mode : list of str
        Ordered channel names. E.g. ``['Db', 'R', 'I']``.

    channel_extra_opts : dict, optional
        Per-channel options, used to read ``R['nrays']`` and the ``A`` affinity lists.

    Returns
    -------
    offsets : dict of str -> int
        Physical start channel index of each entry in ``mode`` (last occurrence wins if repeated).
    """
    offsets: Dict[str, int] = {}
    ofs = 0
    for ch in mode:
        if ch in ("E_sigma", "E_seediness"):
            continue  # extra embedding targets, not stored as channels here
        offsets[ch] = ofs
        if ch == "R":
            ofs += int(channel_extra_opts["R"]["nrays"])
        elif ch == "A":
            ofs += (
                len(channel_extra_opts["A"]["z_affinities"])
                + len(channel_extra_opts["A"]["y_affinities"])
                + len(channel_extra_opts["A"]["x_affinities"])
            )
        else:
            ofs += 1
    return offsets
