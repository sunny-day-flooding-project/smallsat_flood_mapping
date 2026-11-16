"""NDFI change detection and flood-map post-processing.

Where this fits
---------------
This module holds the image maths of the method. The workflow
(:mod:`capella_flood.workflow`) calls these functions in order; nothing
here reads or writes files.

It is a Python port of the NDFI branch of the Hamidi et al. (2023) Google
Earth Engine script:

1. Composite the reference scans (mean) and the flood scans (min).
2. NDFI, equation (1): ``(|mean_before| - |min_after|) /
   (|mean_before| + |min_after|)``.
3. Smooth the *index* with a circular focal mean (GEE ``focal_mean``,
   radius 50 m in the original code).
4. Min-max rescale to ``[0, 1]`` (GEE ``unitScale``).
5. Threshold at ``mean - k * std`` (equation 4).
6. Remove permanent water (a vector-based mask here; JRC >= 4 months in
   GEE) and slopes >= 5 degrees, then drop flood regions smaller than the
   minimum mapping unit (GEE ``connectedPixelCount().gte(25)``,
   8-connected).

Sign convention
---------------
The GEE script works on backscatter in **dB** and takes absolute values
(``mode="db_abs"``): flooded pixels then have *low* NDFI. On linear
intensity (``mode="linear"``, Cian et al. 2018) flooded pixels have *high*
NDFI. :data:`FLOOD_DIRECTION` encodes both. ``abs`` of dB is only
monotonic for negative dB; :func:`positive_db_fraction` reports how many
pixels are at or above 0 dB (bright X-band urban returns).

Min-max rescaling and ``mean - k std`` thresholding commute: any affine
rescaling selects the same flood pixels for the same ``k``. Rescaling only
changes the reported threshold value, which stays comparable to the paper.

Flood-map codes: ``0`` dry land, ``1`` flood, ``2`` permanent water,
``255`` masked (no data or too steep).
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# ceil for pixel counts.
import math

# Array maths.
import numpy as np
# Focal filtering (ndimage, signal) and connected components (ndimage).
from scipy import ndimage, signal

# Supported NDFI input domains.
MODES = ("db_abs", "linear")
# On which side of the threshold flooded pixels lie, per mode.
FLOOD_DIRECTION = {"db_abs": "low", "linear": "high"}
# Flood-map class codes written to every map.
DRY, FLOOD, PERMANENT_WATER, MASKED = 0, 1, 2, 255


# --------------------------------------------------------------------------
# Composites and index
# --------------------------------------------------------------------------
class TemporalComposite:
    """Running NaN-aware temporal mean or minimum (GEE ``mean()``/``min()``).

    Images are added one at a time, so only the running result is held in
    memory, never the whole stack.

    Parameters
    ----------
    reducer : {"mean", "min"}
        Temporal reducer.

    Attributes
    ----------
    reducer : str
        The chosen reducer.
    """

    def __init__(self, reducer):
        """Create an empty composite.

        Parameters
        ----------
        reducer : {"mean", "min"}
            Temporal reducer.

        Raises
        ------
        ValueError
            If ``reducer`` is not "mean" or "min".
        """
        # Validate the reducer.
        if reducer not in ("mean", "min"):
            raise ValueError("reducer must be 'mean' or 'min'")
        self.reducer = reducer
        # Running sum (mean) or running minimum (min).
        self._acc = None
        # Valid observations per pixel (mean only).
        self._count = None

    def add(self, image):
        """Add one co-registered image to the composite.

        Parameters
        ----------
        image : array_like
            Image on the analysis grid; NaN marks no data.
        """
        # float32 working copy and its observed pixels.
        img = np.asarray(image, dtype=np.float32)
        valid = np.isfinite(img)
        if self.reducer == "min":
            # fmin ignores NaN: a pixel takes the smallest observed value.
            if self._acc is None:
                self._acc = img.copy()
            else:
                self._acc = np.fmin(self._acc, img)
            return
        # The first image initializes the accumulators: a float64 sum
        # (avoids drift) and a per-pixel observation count.
        if self._acc is None:
            self._acc = np.zeros(img.shape, dtype=np.float64)
            self._count = np.zeros(img.shape, dtype=np.uint16)
        # Add valid values and count them.
        self._acc += np.where(valid, img, 0.0)
        self._count += valid

    def result(self):
        """Return the composite image.

        Returns
        -------
        numpy.ndarray of float32
            Composite, NaN where no image had data.

        Raises
        ------
        ValueError
            If no image was added.
        """
        # Nothing added yet.
        if self._acc is None:
            raise ValueError("no images were added")
        # The running minimum is the result.
        if self.reducer == "min":
            return self._acc.astype(np.float32)
        # Mean = sum / count; 0 / 0 gives NaN where nothing was observed.
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self._acc / self._count).astype(np.float32)


def compute_ndfi(mean_before, min_after, mode="db_abs"):
    """Compute the normalized difference flood index, equation (1).

    Parameters
    ----------
    mean_before, min_after : array_like
        Reference and flood composites, in dB for ``db_abs`` or linear
        intensity for ``linear``.
    mode : {"db_abs", "linear"}, default "db_abs"
        ``db_abs`` reproduces the GEE code (absolute dB values).

    Returns
    -------
    numpy.ndarray of float32
        NDFI; NaN where undefined.

    Raises
    ------
    ValueError
        If ``mode`` is unknown.

    References
    ----------
    .. [1] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H.,
           Moradkhani, H. (2023). Fast flood extent monitoring with SAR
           change detection using Google Earth Engine. IEEE Trans. Geosci.
           Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097 (eq. 1
           and the GEE code: |dB| form)
    .. [2] Cian, F., Marconcini, M., Ceccato, P. (2018). Normalized
           Difference Flood Index for rapid flood mapping: taking advantage
           of EO big data. Remote Sens. Environ. 209, 712-730 (linear form)
    """
    # Validate the mode.
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    # Reference and flood composites as float32.
    mb = np.asarray(mean_before, dtype=np.float32)
    ma = np.asarray(min_after, dtype=np.float32)
    # GEE applies .abs() to the dB images.
    if mode == "db_abs":
        mb, ma = np.abs(mb), np.abs(ma)
    # Equation (1); zero denominators give inf / NaN, cleaned below.
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (mb - ma) / (mb + ma)
    # Mark every undefined value as NaN.
    out[~np.isfinite(out)] = np.nan
    return out


def estimate_radiometric_offset(pre_db, post_db, stable=None, method="mode",
                                bin_db=0.05, smooth_db=0.25,
                                max_samples=5_000_000):
    """Estimate the global backscatter offset (dB) between two composites.

    Relative radiometric normalization: the scene-wide difference
    ``post_dB - pre_dB`` over *stable* pixels (both scans valid, not
    permanent water) measures differences in calibration, incidence angle
    or season that are not flooding. ``method="mode"`` takes the peak of
    the smoothed difference histogram, which unchanged pixels dominate even
    when a large share of the scene is flooded (flooding only adds a tail
    of strongly negative differences); ``"median"`` is the simpler
    alternative and is biased when much of the scene changed.

    Parameters
    ----------
    pre_db, post_db : array_like
        Reference and flood composites in dB (NaN = no data).
    stable : array_like of bool, optional
        Pixels allowed in the estimate (e.g. not permanent water).
    method : {"mode", "median"}, default "mode"
        Estimator of the offset.
    bin_db, smooth_db : float
        Histogram bin width and Gaussian smoothing (dB) for ``"mode"``.
    max_samples : int, default 5 000 000
        Pixels used at most (regular subsample).

    Returns
    -------
    offset : float or None
        ``post - pre`` offset in dB to subtract from the flood composite;
        None if fewer than 1000 stable pixels exist.
    info : dict
        ``offset_db``, ``median_db``, ``mode_db``, ``p05_db``, ``p95_db``
        and ``n_pixels`` (or ``reason`` when no estimate was possible).

    Raises
    ------
    ValueError
        If ``method`` is unknown.

    Notes
    -----
    The references establish normalizing backscatter to a common
    reference before comparing acquisitions; the specific estimator here
    (histogram mode of the difference over stable pixels, removed as one
    scene-wide offset) is this package's design choice.

    References
    ----------
    .. [1] Mladenova, I. E., Jackson, T. J., Bindlish, R., Hensley, S.
           (2013). Incidence angle normalization of radar backscatter data.
           IEEE Trans. Geosci. Remote Sens. 51(3), 1791-1804.
           doi:10.1109/TGRS.2012.2205264 (cosine vs histogram-matching
           normalization)
    .. [2] Ye, N., Walker, J. P., Rudiger, C. (2015). A cumulative
           distribution function method for normalizing variable-angle
           microwave observations. IEEE Trans. Geosci. Remote Sens. 53,
           3906-3916. doi:10.1109/TGRS.2014.2387574
    .. [3] Bauer-Marschallinger, B. et al. (2021). The normalised
           Sentinel-1 Global Backscatter Model, mapping Earth's land
           surface with C-band microwaves. Sci. Data 8, 277.
           doi:10.1038/s41597-021-01059-7
    .. [4] Amitrano, D., Di Martino, G., Di Simone, A., Imperatore, P.
           (2024). Flood detection with SAR: a review of techniques and
           datasets. Remote Sens. 16(4), 656 (radiometric calibration as
           required pre-processing)
    """
    # Validate the estimator.
    if method not in ("mode", "median"):
        raise ValueError("method must be 'mode' or 'median'")
    # Composites as float32.
    a = np.asarray(pre_db, np.float32)
    b = np.asarray(post_db, np.float32)
    # Pixels where both scans are valid, optionally restricted further.
    ok = np.isfinite(a) & np.isfinite(b)
    if stable is not None:
        ok &= np.asarray(stable, bool)
    # Per-pixel dB difference of the usable pixels.
    d = (b[ok] - a[ok]).astype(np.float64)
    # Too few pixels for a robust estimate.
    if d.size < 1000:
        return None, dict(reason=f"only {d.size} stable pixels")
    # A regular subsample keeps the distribution and bounds the cost.
    d = d[::max(1, d.size // max_samples)]
    # Robust histogram range, with a margin so smoothing has no edge
    # effects and the range is never zero.
    lo, hi = np.percentile(d, [1, 99])
    lo, hi = lo - 4 * smooth_db, hi + 4 * smooth_db
    n_bins = int(np.ceil((hi - lo) / bin_db))
    hist, edges = np.histogram(d, bins=n_bins, range=(lo, hi))
    # Gaussian smoothing suppresses bin-to-bin noise.
    smooth = ndimage.gaussian_filter1d(hist.astype(np.float64),
                                       smooth_db / bin_db)
    # The most frequent difference: centre of the highest bin.
    peak = int(np.argmax(smooth))
    mode = float(0.5 * (edges[peak] + edges[peak + 1]))
    # The median, for comparison and for method="median".
    median = float(np.median(d))
    info = dict(median_db=median, mode_db=mode,
                p05_db=float(np.percentile(d, 5)),
                p95_db=float(np.percentile(d, 95)),
                n_pixels=int(ok.sum()))
    # The chosen estimate.
    info["offset_db"] = mode if method == "mode" else median
    return info["offset_db"], info


def positive_db_fraction(db_image):
    """Return the fraction of valid pixels at or above 0 dB.

    ``abs()`` folds +x dB onto -x dB, so these pixels are mapped
    inconsistently in ``db_abs`` mode.

    Parameters
    ----------
    db_image : array_like
        Image in dB (NaN = no data).

    Returns
    -------
    float
        Fraction in ``[0, 1]``; 0 when there are no valid pixels.
    """
    d = np.asarray(db_image)
    # Number of valid pixels.
    n_valid = int(np.count_nonzero(np.isfinite(d)))
    # Pixels at or above 0 dB (NaN compares False).
    with np.errstate(invalid="ignore"):
        n_pos = int(np.count_nonzero(d >= 0))
    return n_pos / n_valid if n_valid else 0.0


# --------------------------------------------------------------------------
# Smoothing, rescaling and thresholding
# --------------------------------------------------------------------------
def make_circular_kernel(radius_m, pixel_size):
    """Build a disc kernel (GEE ``kernelType: 'circle'``, ``'meters'``).

    Parameters
    ----------
    radius_m : float
        Radius in map units.
    pixel_size : tuple of float
        ``(xres, yres)`` in map units.

    Returns
    -------
    numpy.ndarray of float32
        1 inside the disc (centre distance <= radius), 0 outside.
    """
    # Absolute pixel size.
    dx, dy = (abs(float(v)) for v in pixel_size)
    # Half-widths of the kernel in pixels.
    rx = int(np.floor(radius_m / dx + 1e-9))
    ry = int(np.floor(radius_m / dy + 1e-9))
    # Offsets of every kernel cell from the centre, in metres.
    yy, xx = np.meshgrid(np.arange(-ry, ry + 1) * dy,
                         np.arange(-rx, rx + 1) * dx, indexing="ij")
    # Cells within the radius (with a tiny tolerance for round-off).
    inside = xx ** 2 + yy ** 2 <= radius_m ** 2 * (1 + 1e-9)
    return inside.astype(np.float32)


def focal_mean(image, radius_m, pixel_size):
    """Smooth an image with a circular focal mean that ignores NaN pixels.

    Equivalent to GEE ``focal_mean({radius, kernelType: 'circle', units:
    'meters'})`` for valid pixels; output stays NaN where the input is
    NaN. A radius of 0 (or smaller than one pixel) returns the input
    unchanged.

    Parameters
    ----------
    image : array_like
        Image with NaN for missing data.
    radius_m : float
        Kernel radius in map units (50 m in Hamidi et al.).
    pixel_size : tuple of float
        ``(xres, yres)`` in map units.

    Returns
    -------
    numpy.ndarray of float32
        Smoothed image.

    References
    ----------
    .. [1] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H.,
           Moradkhani, H. (2023). Fast flood extent monitoring with SAR
           change detection using Google Earth Engine. IEEE Trans. Geosci.
           Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097 (GEE
           ``focal_mean``, 50 m circle, applied to the index)
    """
    # float32 keeps large Capella grids in memory.
    img = np.asarray(image, dtype=np.float32)
    # Disc kernel; a 1x1 kernel for radius 0.
    if radius_m:
        kernel = make_circular_kernel(radius_m, pixel_size)
    else:
        kernel = np.ones((1, 1), np.float32)
    # A single-cell kernel has no neighbours: nothing to smooth.
    if kernel.size == 1:
        return img.copy()
    # Normalized convolution: smooth the zero-filled image and the
    # validity mask, then divide, so NaN pixels do not count.
    valid = np.isfinite(img)
    data = np.where(valid, img, np.float32(0))
    if kernel.size <= 225:
        # Small kernel: exact direct correlation.
        num = ndimage.correlate(data, kernel, mode="constant", cval=0.0)
        den = ndimage.correlate(valid.astype(np.float32), kernel,
                                mode="constant", cval=0.0)
    else:
        # Large kernel (fine Capella pixels): overlap-add FFT
        # convolution. The kernel is symmetric, so convolution equals
        # correlation.
        num = signal.oaconvolve(data, kernel, mode="same")
        den = signal.oaconvolve(valid.astype(np.float32), kernel,
                                mode="same")
    # Counts are integers (up to FFT round-off), so 0.5 separates "no
    # valid neighbour" from "some".
    ok = valid & (den > 0.5)
    return np.where(ok, num / np.maximum(den, 1e-12),
                    np.nan).astype(np.float32)


def minmax_normalize(image, percentiles=None):
    """Rescale an image to ``[0, 1]`` (GEE ``unitScale(min, max)``).

    Parameters
    ----------
    image : array_like
        Image with NaN for missing data.
    percentiles : tuple of float, optional
        Use these percentiles instead of the strict min / max (robustness
        extension; the GEE code uses min / max). Values outside are
        clipped.

    Returns
    -------
    norm : numpy.ndarray of float32
        Rescaled image.
    lo, hi : float
        Values mapped to 0 and 1.

    Raises
    ------
    ValueError
        If the image has no valid pixels.

    References
    ----------
    .. [1] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H.,
           Moradkhani, H. (2023). Fast flood extent monitoring with SAR
           change detection using Google Earth Engine. IEEE Trans. Geosci.
           Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097 (GEE
           ``unitScale``)
    """
    # Compact working copy and its valid values.
    img = np.asarray(image, dtype=np.float32)
    finite = img[np.isfinite(img)]
    if finite.size == 0:
        raise ValueError("image has no valid pixels")
    # Range: strict min / max, or the requested percentiles.
    if percentiles is None:
        lo, hi = finite.min(), finite.max()
    else:
        lo, hi = np.percentile(finite, percentiles)
    # Avoid division by zero for flat images.
    span = hi - lo if hi > lo else 1.0
    # unitScale.
    norm = (img - np.float32(lo)) / np.float32(span)
    # The robust variant clips the tails.
    if percentiles is not None:
        norm = np.clip(norm, 0.0, 1.0)
    return norm.astype(np.float32), float(lo), float(hi)


def scene_mean_std(values):
    """Return the mean and standard deviation of the valid pixels.

    Parameters
    ----------
    values : array_like
        Index values (NaN = no data).

    Returns
    -------
    mean : float
        Mean of the finite values (float64 accumulation).
    std : float
        Population standard deviation of the finite values.
    """
    # Valid pixels only.
    v = np.asarray(values)
    v = v[np.isfinite(v)]
    # Accumulate in float64 for accuracy on large grids.
    return float(v.mean(dtype=np.float64)), float(v.std(dtype=np.float64))


def compute_threshold(mean, std, k, direction):
    """Compute the flood threshold of equation (4).

    Parameters
    ----------
    mean, std : float
        Scene statistics of the rescaled index.
    k : float
        Threshold coefficient.
    direction : {"low", "high"}
        Side of the threshold on which flooded pixels lie.

    Returns
    -------
    float
        ``mean - k * std`` for "low", ``mean + k * std`` for "high".

    References
    ----------
    .. [1] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H.,
           Moradkhani, H. (2023). Fast flood extent monitoring with SAR
           change detection using Google Earth Engine. IEEE Trans. Geosci.
           Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097 (eq. 4;
           k = 1.5 as default, calibrated per site)
    """
    # Flood is "k standard deviations beyond the mean" on its side.
    return mean - k * std if direction == "low" else mean + k * std


def apply_threshold(values, threshold, direction):
    """Flag flood candidates beyond a threshold.

    Parameters
    ----------
    values : array_like
        Index values.
    threshold : float
        Threshold from :func:`compute_threshold`.
    direction : {"low", "high"}
        Flooded side of the threshold.

    Returns
    -------
    numpy.ndarray of bool
        Strict ``<`` / ``>`` comparison as in GEE; NaN gives False.
    """
    v = np.asarray(values)
    # Comparisons with NaN are False; silence the warning.
    with np.errstate(invalid="ignore"):
        return (v < threshold) if direction == "low" else (v > threshold)


# --------------------------------------------------------------------------
# Masks and minimum mapping unit
# --------------------------------------------------------------------------
def slope_from_dem(dem, pixel_size):
    """Compute terrain slope in degrees from central differences.

    Matches ``ee.Terrain.slope``, which uses the 4-connected neighbours of
    each pixel. Edges use one-sided differences; NaN propagates.

    Parameters
    ----------
    dem : array_like
        Elevation in metres (NaN for no data).
    pixel_size : tuple of float
        ``(xres, yres)`` in metres.

    Returns
    -------
    numpy.ndarray of float32
        Slope in degrees.

    References
    ----------
    .. [1] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H.,
           Moradkhani, H. (2023). Fast flood extent monitoring with SAR
           change detection using Google Earth Engine. IEEE Trans. Geosci.
           Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097
           (``ee.Terrain.slope`` on the USGS 3DEP 10 m DEM)
    """
    # Elevations in float64.
    z = np.asarray(dem, dtype=np.float64)
    # Elevation change per metre along rows (y) and columns (x).
    dzdy, dzdx = np.gradient(z, abs(pixel_size[1]), abs(pixel_size[0]))
    # Slope angle of the gradient vector.
    return np.degrees(np.arctan(np.hypot(dzdx, dzdy))).astype(np.float32)


def gentle_slope_mask(slope, max_slope_deg=5.0, mask_missing=False):
    """Flag pixels flat enough to be mapped (GEE ``slope.lt(5)``).

    Parameters
    ----------
    slope : array_like
        Slope in degrees (NaN where no DEM).
    max_slope_deg : float, default 5.0
        Steepest allowed slope.
    mask_missing : bool, default False
        Mask pixels without DEM data (GEE behaviour). The default keeps
        them, because missing DEM is mostly open water along coasts.

    Returns
    -------
    numpy.ndarray of bool
        Pixels that may be labelled flood.

    References
    ----------
    .. [1] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H.,
           Moradkhani, H. (2023). Fast flood extent monitoring with SAR
           change detection using Google Earth Engine. IEEE Trans. Geosci.
           Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097
           (``slope < 5``)
    """
    s = np.asarray(slope, dtype=np.float32)
    # Gentle terrain (NaN compares False).
    with np.errstate(invalid="ignore"):
        ok = s < max_slope_deg
    # Optionally keep pixels without DEM data.
    return ok if mask_missing else (ok | ~np.isfinite(s))


def min_pixels_for_area(area_m2, pixel_size):
    """Return the number of pixels needed to cover an area (at least 1).

    Hamidi et al. used 25 pixels of 10 m x 10 m, i.e. 2500 m^2.

    Parameters
    ----------
    area_m2 : float
        Minimum mapping unit in square metres.
    pixel_size : tuple of float
        ``(xres, yres)`` in metres.

    Returns
    -------
    int
        Pixel count, rounded up.
    """
    # Area of one pixel.
    pixel_area = abs(pixel_size[0]) * abs(pixel_size[1])
    # Round up (with tolerance for round-off), never below one pixel.
    return max(1, int(math.ceil(area_m2 / pixel_area - 1e-9)))


class ConnectedRegions:
    """Connected flood regions, labelled once and filtered by size often.

    The sweep tests several minimum areas on the same candidate mask.
    Labelling is the expensive step, so it is done once here and each
    minimum area then only needs a cheap lookup.

    Parameters
    ----------
    mask : array_like of bool
        Flood candidates.
    connectivity : {4, 8}, default 8
        Pixel connectivity (GEE ``connectedPixelCount`` uses 8).

    Attributes
    ----------
    labels : numpy.ndarray of int32
        Region label per pixel (0 = background).
    n : int
        Number of regions.
    sizes : numpy.ndarray of int
        Pixels per label (index 0 = background).

    References
    ----------
    .. [1] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H.,
           Moradkhani, H. (2023). Fast flood extent monitoring with SAR
           change detection using Google Earth Engine. IEEE Trans. Geosci.
           Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097
           (``connectedPixelCount().gte(25)``)
    """

    def __init__(self, mask, connectivity=8):
        """Label the connected regions of a mask.

        Parameters
        ----------
        mask : array_like of bool
            Flood candidates.
        connectivity : {4, 8}, default 8
            Pixel connectivity.
        """
        m = np.asarray(mask, dtype=bool)
        # 8-connectivity: full 3x3 block; 4-connectivity: a cross.
        if connectivity == 8:
            structure = np.ones((3, 3), bool)
        else:
            structure = ndimage.generate_binary_structure(2, 1)
        # Compact int32 label image, filled in place by ndimage.label.
        self.labels = np.empty(m.shape, dtype=np.int32)
        self.n = ndimage.label(m, structure=structure, output=self.labels)
        # Pixels per region (index 0 is the background).
        self.sizes = np.bincount(self.labels.ravel())

    def mask_at_least(self, min_pixels):
        """Return the pixels of regions with at least ``min_pixels``.

        Parameters
        ----------
        min_pixels : int
            Minimum region size.

        Returns
        -------
        numpy.ndarray of bool
            Pixels of the large-enough regions.
        """
        # One flag per label; the background is never kept.
        keep = self.sizes >= min_pixels
        keep[0] = False
        # Map the region flags back to pixels.
        return keep[self.labels]

    def count_at_least(self, min_pixels):
        """Count the regions with at least ``min_pixels`` pixels.

        Parameters
        ----------
        min_pixels : int
            Minimum region size.

        Returns
        -------
        int
            Number of regions (background excluded).
        """
        # Skip index 0, the background.
        return int(np.count_nonzero(self.sizes[1:] >= min_pixels))


def remove_small_regions(mask, min_pixels, connectivity=8):
    """Keep only connected regions with at least ``min_pixels`` pixels.

    Parameters
    ----------
    mask : array_like of bool
        Input mask.
    min_pixels : int
        Minimum region size.
    connectivity : {4, 8}, default 8
        Pixel connectivity.

    Returns
    -------
    numpy.ndarray of bool
        Filtered mask.
    """
    # Label once, filter once.
    return ConnectedRegions(mask, connectivity).mask_at_least(min_pixels)


def encode_flood_map(flood, valid, water=None, slope_ok=None):
    """Combine final flood pixels and masks into the coded flood map.

    Parameters
    ----------
    flood : array_like of bool
        Final flood pixels (after masks and minimum mapping unit).
    valid : array_like of bool
        Pixels with NDFI values.
    water : array_like of bool, optional
        Permanent water.
    slope_ok : array_like of bool, optional
        False where terrain is too steep.

    Returns
    -------
    numpy.ndarray of uint8
        :data:`DRY`, :data:`FLOOD`, :data:`PERMANENT_WATER` and
        :data:`MASKED` codes.
    """
    # Pixels without data are masked, and so is steep terrain.
    masked = ~np.asarray(valid, bool)
    if slope_ok is not None:
        masked = masked | ~np.asarray(slope_ok, bool)
    # Default: dry land.
    out = np.full(masked.shape, DRY, dtype=np.uint8)
    # Permanent water, then flood, then masked (later codes win).
    if water is not None:
        out[np.asarray(water, bool) & ~masked] = PERMANENT_WATER
    out[np.asarray(flood, bool) & ~masked] = FLOOD
    out[masked] = MASKED
    return out


def flood_candidates(norm, threshold, direction, valid, water=None,
                     slope_ok=None):
    """Threshold the NDFI and remove water and steep pixels (before MMU).

    GEE order: ``.where(swater_mask, 0).updateMask(slope_mask)`` happens
    before ``connectedPixelCount``, so the masks shape the region sizes.

    Parameters
    ----------
    norm : numpy.ndarray
        Smoothed, rescaled NDFI.
    threshold : float
        Threshold from :func:`compute_threshold`.
    direction : {"low", "high"}
        Flooded side of the threshold.
    valid : array_like of bool
        Pixels with NDFI values.
    water : array_like of bool, optional
        Permanent water (never flood).
    slope_ok : array_like of bool, optional
        False where terrain is too steep.

    Returns
    -------
    numpy.ndarray of bool
        Flood candidates before the minimum mapping unit.
    """
    # Thresholded index, restricted to valid pixels.
    f = apply_threshold(norm, threshold, direction) & np.asarray(valid, bool)
    # Permanent water is never flood.
    if water is not None:
        f &= ~np.asarray(water, bool)
    # Steep terrain is removed.
    if slope_ok is not None:
        f &= np.asarray(slope_ok, bool)
    return f
