"""General image pre-processing operations (resize, blur, histogram matching, CLAHE, edge detection)."""
import os
import numpy as np
from numpy.typing import NDArray
from typing import List, Tuple
from skimage.transform import resize
from skimage.feature import canny
from skimage.exposure import equalize_adapthist
from skimage.color import rgb2gray
from skimage.filters import gaussian, median
from skimage.segmentation import clear_border
from yacs.config import CfgNode as CN
from tqdm import tqdm
import torch.distributed as dist

from biapy.data.dataset import BiaPyDataset
from biapy.utils.misc import is_main_process, is_dist_avail_and_initialized
from biapy.data.data_manipulation import (
    read_img_as_ndarray,
    load_data_from_dir,
    _rank_local_indices,
    _gather_local_results,
)


__all__ = [
    "calculate_volume_prob_map",
    "resize_images",
    "apply_gaussian_blur",
    "apply_median_blur",
    "detect_edges",
    "apply_histogram_matching",
    "apply_clahe",
    "preprocess_data",
]


def calculate_volume_prob_map(
    Y: BiaPyDataset, is_3d: bool = False, w_foreground: float = 0.94, w_background: float = 0.06, save_dir=None
) -> List[NDArray] | NDArray:
    """
    Calculate the probability map of the given data.

    Parameters
    ----------
    Y : list of dict
        Data to calculate the probability map from. Each item in the list represents a sample of the dataset.
        Expected keys:

            * ``"filename"``: name of the image to extract the data sample from.
            * ``"dir"``: directory where the image resides.
            * ``"img"``: image sample itself. It is a ndarrray of  ``(y, x, channels)`` in ``2D`` and
              ``(z, y, x, channels)``in ``3D``. Provided if the user selected to load data into memory.

        If ``"img"`` is provided ``"filename"`` and ``"filename"`` are not necessary, and vice versa.

    w_foreground : float, optional
        Weight of the foreground. This value plus ``w_background`` must be equal ``1``.

    w_background : float, optional
        Weight of the background. This value plus ``w_foreground`` must be equal ``1``.

    save_dir : str, optional
        Path to the file where the probability map will be stored.

    Returns
    -------
    maps : NDArray or list of NDArray
        Probability map(s) of all samples in ``Y.sample_list``.
    """
    print("Constructing the probability map . . .")
    Ylen = len(Y.sample_list)
    # Split the files across all distributed ranks (mirrors the range(rank, N, world_size)
    # work split used in create_instance_channels) so each volume's map is computed once,
    # not redundantly by every rank, then gathered back so every rank ends up with the full,
    # correctly ordered set of maps.
    local_indices = _rank_local_indices(Ylen)
    local_results = []
    for i in tqdm(local_indices, total=len(local_indices), disable=not is_main_process()):
        i = int(i)
        if Y.sample_list[i].img_is_loaded():
            raw = Y.sample_list[i].img
        else:
            path = Y.dataset_info[Y.sample_list[i].fid].path
            raw = read_img_as_ndarray(path, is_3d=is_3d)

        # Collapse all channels into a single binary foreground map so that any
        # non-zero value in any channel (semantic, instance, or detection masks)
        # is treated as foreground. Shape becomes (..., 1).
        _map = (raw > 0).any(axis=-1, keepdims=True).astype(np.float32)

        if is_3d:
            for j in range(_map.shape[0]):
                _map[j, ..., 0] = clear_border(_map[j, ..., 0])
        else:
            _map[..., 0] = clear_border(_map[..., 0])

        foreground_pixels = (_map[..., 0] > 0).sum()
        background_pixels = (_map[..., 0] == 0).sum()

        if foreground_pixels == 0:
            _map[..., 0][np.where(_map[..., 0] > 0)] = 0
        else:
            _map[..., 0][np.where(_map[..., 0] > 0)] = w_foreground / foreground_pixels
        if background_pixels == 0:
            _map[..., 0][np.where(_map[..., 0] == 0)] = 0
        else:
            _map[..., 0][np.where(_map[..., 0] == 0)] = w_background / background_pixels

        # Necessary to get all probs sum 1
        s = _map[..., 0].sum()
        if s == 0:
            t = 1
            for x in _map[..., 0].shape:
                t *= x
            _map[..., 0].fill(1 / t)
        else:
            _map[..., 0] = _map[..., 0] / _map[..., 0].sum()

        local_results.append((i, _map))

    gathered = sorted(_gather_local_results(local_results), key=lambda x: x[0])
    maps = [m for _, m in gathered]
    diff_shape = any(m.shape != maps[0].shape for m in maps)

    if not diff_shape:
        maps = np.concatenate([np.expand_dims(m, 0) for m in maps])

    if save_dir and is_main_process():
        os.makedirs(save_dir, exist_ok=True)
        if not diff_shape:
            print("Saving the probability map in {}".format(save_dir))
            np.save(os.path.join(save_dir, "prob_map.npy"), maps)
        else:
            print(
                "As the files loaded have different shapes, the probability map for each one will be stored"
                " separately in {}".format(save_dir)
            )
            d = len(str(Ylen))
            for i in range(Ylen):
                f = os.path.join(save_dir, "prob_map" + str(i).zfill(d) + ".npy")
                np.save(f, maps[i])

    # Make sure every rank waits until the maps are fully persisted before any of them
    # tries to read the cache directory back from disk.
    if save_dir and is_dist_avail_and_initialized():
        dist.barrier()

    return maps


def resize_images(images: List[NDArray], **kwards) -> List[NDArray]:
    """
    Resize all the images using the specified parameters or default values if not provided.

    Parameters
    ----------
    images: list of Numpy arrays
        The `images` parameter is the list of all input images that you want to resize.

    output_shape: iterable
        Size of the generated output image. E.g. `(256,256)`

    (kwards): optional
        `skimage.transform.resize() <https://scikit-image.org/docs/stable/api/skimage.transform.html#skimage.transform.resize>`__
        parameters are also allowed.

    Returns
    -------
    resized_images: list of Numpy arrays
        The resized images. The returned data will use the same data type as the given `images`.

    """
    resized_images = [resize(img, **kwards).astype(img.dtype) for img in images]
    return resized_images


def apply_gaussian_blur(images: List[NDArray], **kwards) -> List[NDArray]:
    """
    Apply a Gaussian blur to all images.

    Parameters
    ----------
    images: list of Numpy arrays
        The input images on which the Gaussian blur will be applied.

    (kwards): optional
        `skimage.filters.gaussian() <https://scikit-image.org/docs/stable/api/skimage.filters.html#skimage.filters.gaussian>`__
        parameters are also allowed.

    Returns
    -------
    blurred_images: list of Numpy arrays
        A Gaussian blurred images. The returned data will use the same data type as the given `images`.
    """
    def _process(image, **kwards):
        im = gaussian(image, **kwards)  # returns 0-1 range
        if np.issubdtype(image.dtype, np.integer):
            im = im * np.iinfo(image.dtype).max
        im = im.astype(image.dtype)
        return im

    blurred_images = [_process(img, **kwards) for img in images]
    return blurred_images


def apply_median_blur(images: List[NDArray], **kwards) -> List[NDArray]:
    """
    Apply a median blur filter to all images.

    Parameters
    ----------
    image: list of Numpy arrays
        The input image on which the median blur operation will be applied.

    (kwards): optional
        `skimage.filters.median() <https://scikit-image.org/docs/stable/api/skimage.filters.html#skimage.filters.median>`__
        parameters are also allowed.

    Returns
    -------
    blurred_images: list of Numpy arrays
        The median-blurred images. The returned data will use the same data type as the given `images`.

    """
    blurred_images = [median(img, **kwards).astype(img.dtype) for img in images]
    return blurred_images


def detect_edges(images: List[NDArray], **kwards) -> List[NDArray]:
    """
    Detect edges in the given images using the Canny edge detection algorithm.
    
    The function `detect_edges` takes the 2D images as input, converts it to grayscale if necessary, and applies the Canny edge detection algorithm to detect edges in the image.

    Parameters
    ----------
    images: list of Numpy arrays
        The list of all input images on which the edge detection will be performed. It can be either a color image with
        shape (height, width, 3) or a grayscale image with shape (height, width, 1).

    (kwards): optional
        `skimage.feature.canny() <https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.canny>`__
        parameters are also allowed.

    Returns
    -------
    edges: list of Numpy arrays
        The edges of the input images. The returned Numpy arrays will be uint8, where background is black (0) and edges white (255).
        The returned data will use the same structure as the given `images` (list[Numpy array] or Numpy array).

    """
    def to_gray(image):
        c = image.shape[-1]
        if c == 3:
            image = rgb2gray(image)
        elif c == 1:
            image = image[..., 0]
        else:
            raise ValueError(
                f"Detect edges function does not allow given ammount of channels ({c} channels). "
                "Only accepts grayscale and RGB 2D images (1 or 3 channels)."
            )
        return image

    def set_uint8(image):
        im = image.astype(np.uint8)
        im = im[..., np.newaxis]  # add channel dim
        im = im * 255
        return im

    edges = [set_uint8(canny(to_gray(img), **kwards)) for img in images]
    return edges


def _histogram_matching(source_imgs: List[NDArray], target_imgs: List[NDArray]) -> List[NDArray]:
    """
    Apply histogram matching to a set of source images based on the mean histogram of target images.
    
    Given a set of target images, it will obtain their mean histogram
    and applies histogram matching to all images from source images.

    Parameters
    ----------
    source_imgs: list of Numpy arrays
        The images of the source domain, to which the histogram matching is to be applied.

    target_imgs: list of Numpy array
        The target domain images, from which mean histogram will be obtained.

    Returns
    -------
    matched_images : list of Numpy arrays
        A set of source images with target's histogram
    """
    # Concatenate all target images to compute the reference histogram
    target_concat = np.concatenate([img.ravel() for img in target_imgs])

    # Get the data type from the first image (assuming all have same dtype)
    dtype = target_imgs[0].dtype

    hist_mean, _ = np.histogram(target_concat, bins=np.arange(np.iinfo(dtype).max + 2))  # +2 because bins are edges

    # calculate normalized quantiles
    tmpl_size = np.sum(hist_mean)
    tmpl_quantiles = np.cumsum(hist_mean) / tmpl_size

    del target_imgs

    # based on scikit implementation.
    # source: https://github.com/scikit-image/scikit-image/blob/v0.18.0/skimage/exposure/histogram_matching.py#L22-L70
    def _match_cumulative_cdf(source, tmpl_quantiles):
        src_values, src_unique_indices, src_counts = np.unique(source.ravel(), return_inverse=True, return_counts=True)

        src_size = source.size  # number of pixels
        src_quantiles = np.cumsum(src_counts) / src_size  # normalize
        interp_a_values = np.interp(src_quantiles, tmpl_quantiles, np.arange(len(tmpl_quantiles)))

        return interp_a_values[src_unique_indices].reshape(source.shape)

    # apply histogram matching
    results = [_match_cumulative_cdf(image, tmpl_quantiles).astype(image.dtype) for image in source_imgs]
    return results


def apply_histogram_matching(images: List[NDArray], reference_path: str, is_2d: bool):
    """
    Apply histogram matching to a list of images based on the histogram of reference images.

    The function returns the images with their histogram matched to the histogram of the reference images, loaded from the given ``reference_path``.

    Parameters
    ----------
    images: list of Numpy arrays
        The list of input images whose histogram needs to be matched to the reference histogram. It should be a
        Numpy array representing the image.

    reference_path: str
        The reference_path is the directory path to the reference images. From reference images, we will extract
        the reference histogram with which we want to match the histogram of the images. It represents
        the desired distribution of pixel intensities in the output image.

    is_2d: bool, optional
        The value indicate if the data given in ``reference_path`` is 2D (``is_2d = True``) or 3D (``is_2d = False``).
        Defaults to True.

    Returns
    -------
    matched_images : list of Numpy arrays
        The result of matching the histogram of the input images to the histogram of the reference image.
        The returned data will use the same data type as the given `images`.
    """
    references = load_data_from_dir(reference_path, is_3d=not is_2d)
    matched_images = _histogram_matching(images, references)
    return matched_images


def apply_clahe(images: List[NDArray], **kwards) -> List[NDArray]:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) to a list of images.

    The function applies Contrast Limited Adaptive Histogram Equalization (CLAHE) to an image and returns the result.

    Parameters
    ----------
    images: list of Numpy arrays
        The list of input images that you want to apply the CLAHE (Contrast Limited Adaptive Histogram Equalization)
        algorithm to.

    (kwards): optional
        `skimage.exposure.equalize_adapthist() <https://scikit-image.org/docs/stable/api/skimage.exposure.html#skimage.exposure.equalize_adapthist>`__
        parameters are also allowed.

    Returns
    -------
    processed_images: list of Numpy arrays
        The images after applying the Contrast Limited Adaptive Histogram Equalization (CLAHE) algorithm.
        The returned data will use the same data type as the given `images`.
    """

    def _process(image, **kwards):
        im = equalize_adapthist(image, **kwards)  # returns 0-1 range
        if np.issubdtype(image.dtype, np.integer):
            im = im * np.iinfo(image.dtype).max
        im = im.astype(image.dtype)
        return im

    processed_images = [_process(img, **kwards) for img in images]
    return processed_images


def preprocess_data(
    cfg: CN, x_data: List[NDArray] = [], y_data: List[NDArray] = [], is_2d: bool = True, is_y_mask: bool = False
) -> List[NDArray] | Tuple[List[NDArray], List[NDArray]]:
    """
    Pre-process data by applying various image processing techniques.

    Parameters
    ----------
    cfg: dict
        The `cfg` parameter is a configuration object that contains various settings for preprocessing the data. 
        It is used to control the behavior of different preprocessing techniques such as image resizing, blurring, 
        histogram matching, etc.

    x_data: list of 3D/4D Numpy arrays, optional
        The input data (images) to be preprocessed. The first dimension must be the number of images.
        E.g. ``(num_of_images, y, x, channels)`` or ``(num_of_images, z, y, x, channels)``.
        In case of using a list, the format of the images remains the same. Each item in the list
        corresponds to a different image.

    y_data: list of 3D/4D Numpy arrays, optional
        The target data that corresponds to the x_data. The first dimension must be the number of images.
        E.g. ``(num_of_images, y, x, channels)`` or ``(num_of_images, z, y, x, channels)``.
        In case of using a list, the format of the images remains the same. Each item in the list
        corresponds to a different image.

    is_2d: bool, optional
        A boolean flag indicating whether the reference data for histogram matching is 2D or not. Defaults to True.

    is_y_mask: bool, optional
        is_y_mask is a boolean parameter that indicates whether the y_data is a mask or not. If
        it is set to True, the resize operation for y_data will use the nearest neighbor interpolation
        method (order=0), otherwise it will use the interpolation method specified in the cfg.RESIZE.ORDER
        parameter. Defaults to False.

    Returns
    -------
    x_data: list of 3D/4D Numpy arrays, optional
        Preprocessed data. The same structure and dimensionality of the given data will be returned.

    y_data: list of 3D/4D Numpy arrays, optional
        Preprocessed data. The same structure and dimensionality of the given data will be returned.
    """
    if len(y_data) > 0:
        if cfg.RESIZE.ENABLE:
            # if y is a mask, then use nearest
            y_order = 0 if is_y_mask else cfg.RESIZE.ORDER
            y_data = resize_images(
                y_data,
                output_shape=cfg.RESIZE.OUTPUT_SHAPE,
                order=y_order,
                mode=cfg.RESIZE.MODE,
                cval=cfg.RESIZE.CVAL,
                clip=cfg.RESIZE.CLIP,
                preserve_range=cfg.RESIZE.PRESERVE_RANGE,
                anti_aliasing=cfg.RESIZE.ANTI_ALIASING,
            )

    if len(x_data) > 0:
        if cfg.RESIZE.ENABLE:
            x_data = resize_images(
                x_data,
                output_shape=cfg.RESIZE.OUTPUT_SHAPE,
                order=cfg.RESIZE.ORDER,
                mode=cfg.RESIZE.MODE,
                cval=cfg.RESIZE.CVAL,
                clip=cfg.RESIZE.CLIP,
                preserve_range=cfg.RESIZE.PRESERVE_RANGE,
                anti_aliasing=cfg.RESIZE.ANTI_ALIASING,
            )
        if cfg.GAUSSIAN_BLUR.ENABLE:
            x_data = apply_gaussian_blur(
                x_data,
                sigma=cfg.GAUSSIAN_BLUR.SIGMA,
                mode=cfg.GAUSSIAN_BLUR.MODE,
                channel_axis=cfg.GAUSSIAN_BLUR.CHANNEL_AXIS,
            )
        if cfg.MEDIAN_BLUR.ENABLE:
            x_data = apply_median_blur(
                x_data,
                footprint=np.ones(cfg.MEDIAN_BLUR.KERNEL_SIZE, dtype=np.uint8).tolist(),
            )
        if cfg.MATCH_HISTOGRAM.ENABLE:
            x_data = apply_histogram_matching(
                x_data,
                reference_path=cfg.MATCH_HISTOGRAM.REFERENCE_PATH,
                is_2d=is_2d,
            )
        if cfg.CLAHE.ENABLE:
            x_data = apply_clahe(
                x_data,
                kernel_size=cfg.CLAHE.KERNEL_SIZE,
                clip_limit=cfg.CLAHE.CLIP_LIMIT,
            )
        if cfg.CANNY.ENABLE:
            x_data = detect_edges(
                x_data,
                low_threshold=cfg.CANNY.LOW_THRESHOLD,
                high_threshold=cfg.CANNY.HIGH_THRESHOLD,
            )

    if len(x_data) > 0 and len(y_data) > 0:
        return x_data, y_data
    if len(y_data) > 0:
        return y_data
    else:
        return x_data
