"""NDFI change detection and flood-map post-processing.

Python port of the NDFI branch of the Hamidi et al. (2023) Google Earth
Engine script:

1. Composite the reference scans (mean) and the flood scans (min).
2. NDFI, equation (1): ``(|mean_before| - |min_after|) /
   (|mean_before| + |min_after|)``.
3. Smooth the *index* with a circular focal mean (GEE ``focal_mean``,
   radius 50 m in the original code).
4. Min-max rescale to ``[0, 1]`` (GEE ``unitScale``).
5. Threshold at ``mean - k * std`` (equation 4).
6. Remove permanent water (JRC seasonality >= 4 months) and slopes >= 5
   degrees, then drop flood regions smaller than the minimum mapping unit
   (GEE ``connectedPixelCount().gte(25)``, 8-connected).

Sign convention
---------------
The GEE script works on backscatter in **dB** and takes absolute values
(``mode="db_abs"``): flooded pixels then have *low* NDFI. On linear
intensity (``mode="linear"``, Cian et al. 2018) flooded pixels have *high*
NDFI. :data:`FLOOD_DIRECTION` encodes both. ``abs`` of dB is only monotonic
for negative dB; :func:`positive_db_fraction` reports how many pixels are at
or above 0 dB (bright X-band urban returns).

Min-max rescaling and ``mean - k std`` thresholding commute: any affine
rescaling selects the same flood pixels for the same ``k``. Rescaling only
changes the reported threshold value, which stays comparable to the paper.

Flood-map codes: ``0`` dry land, ``1`` flood, ``2`` permanent water,
``255`` masked (no data or too steep).
"""

from __future__ import annotations  # postpone annotation evaluation

import math  # ceil for pixel counts

import numpy as np  # array maths
from scipy import ndimage, signal  # focal filtering and connected components

MODES = ("db_abs", "linear")  # supported input domains
FLOOD_DIRECTION = {"db_abs": "low", "linear": "high"}  # flooded side of the threshold
DRY, FLOOD, PERMANENT_WATER, MASKED = 0, 1, 2, 255  # flood-map class codes


# --------------------------------------------------------------------------
# Composites and index
# --------------------------------------------------------------------------
class Composite:
    """Running NaN-aware temporal mean or minimum (GEE ``mean()`` / ``min()``).

    Images are added one at a time, so only the running result is held in
    memory, never the whole stack.

    Parameters
    ----------
    reducer : {"mean", "min"}
        Temporal reducer.
    """

    def __init__(self, reducer):
        if reducer not in ("mean", "min"):  # validate the reducer
            raise ValueError("reducer must be 'mean' or 'min'")
        self.reducer = reducer  # chosen reducer
        self._acc = None  # running sum (mean) or minimum (min)
        self._count = None  # valid observations per pixel (mean only)

    def add(self, image):
        """Add one co-registered image (NaN = no data)."""
        img = np.asarray(image, dtype=np.float32)  # float32 working copy
        valid = np.isfinite(img)  # observed pixels
        if self.reducer == "min":  # NaN-ignoring running minimum
            self._acc = img.copy() if self._acc is None else np.fmin(self._acc, img)
            return
        if self._acc is None:  # first image initializes the accumulators
            self._acc = np.zeros(img.shape, dtype=np.float64)  # float64 sum avoids drift
            self._count = np.zeros(img.shape, dtype=np.uint16)  # observation counts
        self._acc += np.where(valid, img, 0.0)  # add valid values
        self._count += valid  # count them

    def result(self):
        """Composite image as float32, NaN where no image had data."""
        if self._acc is None:  # nothing added
            raise ValueError("no images were added")
        if self.reducer == "min":  # running minimum is the result
            return self._acc.astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):  # 0 / 0 -> NaN where unobserved
            return (self._acc / self._count).astype(np.float32)


def compute_ndfi(mean_before, min_after, mode="db_abs"):
    """Normalized difference flood index, equation (1).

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

    References
    ----------
    .. [1] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani, H. (2023). Fast flood
           extent monitoring with SAR change detection using Google Earth Engine. IEEE Trans.
           Geosci. Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097 (eq. 1 and the GEE code: |dB| form)
    .. [2] Cian, F., Marconcini, M., Ceccato, P. (2018). Normalized Difference Flood Index for rapid
           flood mapping: taking advantage of EO big data. Remote Sens. Environ. 209, 712-730
           (linear form)
    """
    if mode not in MODES:  # validate the mode
        raise ValueError(f"mode must be one of {MODES}")
    mb = np.asarray(mean_before, dtype=np.float32)  # reference composite
    ma = np.asarray(min_after, dtype=np.float32)  # flood composite
    if mode == "db_abs":  # GEE: .abs() on dB images
        mb, ma = np.abs(mb), np.abs(ma)
    with np.errstate(divide="ignore", invalid="ignore"):  # zero denominators become NaN below
        out = (mb - ma) / (mb + ma)  # equation (1)
    out[~np.isfinite(out)] = np.nan  # mark undefined values
    return out


def radiometric_offset(pre_db, post_db, stable=None, method="mode", bin_db=0.05, smooth_db=0.25,
                       max_samples=5_000_000):
    """Global backscatter offset (dB) between the flood and reference composites.

    Relative radiometric normalization: the scene-wide difference
    ``post_dB - pre_dB`` over *stable* pixels (both scans valid, not
    permanent water) measures differences in calibration, incidence angle or
    season that are not flooding. ``method="mode"`` takes the peak of the
    smoothed difference histogram, which unchanged pixels dominate even when
    a large share of the scene is flooded (flooding only adds a tail of
    strongly negative differences); ``"median"`` is the simpler alternative
    and is biased when much of the scene changed.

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

    Notes
    -----
    The references establish normalizing backscatter to a common reference before
    comparing acquisitions; the specific estimator here (histogram mode of the
    difference over stable pixels, removed as one scene-wide offset) is this
    package's design choice.

    References
    ----------
    .. [1] Mladenova, I. E., Jackson, T. J., Bindlish, R., Hensley, S. (2013). Incidence angle
           normalization of radar backscatter data. IEEE Trans. Geosci. Remote Sens. 51(3),
           1791-1804. doi:10.1109/TGRS.2012.2205264 (cosine vs histogram-matching normalization)
    .. [2] Ye, N., Walker, J. P., Rudiger, C. (2015). A cumulative distribution function method for
           normalizing variable-angle microwave observations. IEEE Trans. Geosci. Remote Sens. 53,
           3906-3916. doi:10.1109/TGRS.2014.2387574
    .. [3] Bauer-Marschallinger, B. et al. (2021). The normalised Sentinel-1 Global Backscatter Model,
           mapping Earth's land surface with C-band microwaves. Sci. Data 8, 277.
           doi:10.1038/s41597-021-01059-7
    .. [4] Amitrano, D., Di Martino, G., Di Simone, A., Imperatore, P. (2024). Flood detection with SAR:
           a review of techniques and datasets. Remote Sens. 16(4), 656 (radiometric calibration as
           required pre-processing)
    """
    if method not in ("mode", "median"):  # validate the estimator
        raise ValueError("method must be 'mode' or 'median'")
    a, b = np.asarray(pre_db, np.float32), np.asarray(post_db, np.float32)  # composites
    ok = np.isfinite(a) & np.isfinite(b)  # both scans valid
    if stable is not None:  # e.g. exclude permanent water
        ok &= np.asarray(stable, bool)
    d = (b[ok] - a[ok]).astype(np.float64)  # per-pixel dB difference
    if d.size < 1000:  # too few pixels for a robust estimate
        return None, dict(reason=f"only {d.size} stable pixels")
    d = d[:: max(1, d.size // max_samples)]  # regular subsample keeps the distribution
    lo, hi = np.percentile(d, [1, 99])  # robust histogram range
    lo, hi = lo - 4 * smooth_db, hi + 4 * smooth_db  # margin: no edge effects from smoothing, never a zero range
    hist, edges = np.histogram(d, bins=int(np.ceil((hi - lo) / bin_db)), range=(lo, hi))  # counts
    smooth = ndimage.gaussian_filter1d(hist.astype(np.float64), smooth_db / bin_db)  # suppress bin noise
    peak = int(np.argmax(smooth))  # most frequent difference
    mode = float(0.5 * (edges[peak] + edges[peak + 1]))  # bin centre
    median = float(np.median(d))  # robust centre
    info = dict(median_db=median, mode_db=mode, p05_db=float(np.percentile(d, 5)),
                p95_db=float(np.percentile(d, 95)), n_pixels=int(ok.sum()))
    info["offset_db"] = mode if method == "mode" else median  # chosen estimate
    return info["offset_db"], info


def positive_db_fraction(db_image):
    """Fraction of valid pixels at or above 0 dB.

    ``abs()`` folds +x dB onto -x dB, so these pixels are mapped
    inconsistently in ``db_abs`` mode.
    """
    d = np.asarray(db_image)  # dB values
    n_valid = int(np.count_nonzero(np.isfinite(d)))  # valid pixels
    with np.errstate(invalid="ignore"):  # NaN compares False
        n_pos = int(np.count_nonzero(d >= 0))  # pixels at or above 0 dB
    return n_pos / n_valid if n_valid else 0.0


# --------------------------------------------------------------------------
# Smoothing, rescaling and thresholding
# --------------------------------------------------------------------------
def circular_kernel(radius_m, pixel_size):
    """Disc kernel (GEE ``kernelType: 'circle'``, ``units: 'meters'``).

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
    dx, dy = (abs(float(v)) for v in pixel_size)  # pixel size
    rx, ry = int(np.floor(radius_m / dx + 1e-9)), int(np.floor(radius_m / dy + 1e-9))  # half-widths in pixels
    yy, xx = np.meshgrid(np.arange(-ry, ry + 1) * dy, np.arange(-rx, rx + 1) * dx, indexing="ij")  # offsets in metres
    return (xx ** 2 + yy ** 2 <= radius_m ** 2 * (1 + 1e-9)).astype(np.float32)  # disc membership


def focal_mean(image, radius_m, pixel_size):
    """Circular focal mean that ignores NaN pixels.

    Equivalent to GEE ``focal_mean({radius, kernelType: 'circle', units:
    'meters'})`` for valid pixels; output stays NaN where the input is NaN.
    A radius of 0 (or smaller than one pixel) returns the input unchanged.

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
    .. [1] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani, H. (2023). Fast flood
           extent monitoring with SAR change detection using Google Earth Engine. IEEE Trans.
           Geosci. Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097 (GEE ``focal_mean``, 50 m circle, applied to the index)
    """
    img = np.asarray(image, dtype=np.float32)  # float32 keeps large Capella grids in memory
    k = circular_kernel(radius_m, pixel_size) if radius_m else np.ones((1, 1), np.float32)  # disc kernel
    if k.size == 1:  # no neighbours: nothing to smooth
        return img.copy()
    valid = np.isfinite(img)  # usable pixels
    data = np.where(valid, img, np.float32(0))  # zero-fill missing pixels
    if k.size <= 225:  # small kernel: exact direct correlation
        num = ndimage.correlate(data, k, mode="constant", cval=0.0)  # weighted sums
        den = ndimage.correlate(valid.astype(np.float32), k, mode="constant", cval=0.0)  # valid counts
    else:  # large kernel (fine Capella pixels): overlap-add FFT convolution
        num = signal.oaconvolve(data, k, mode="same")  # symmetric kernel: convolution == correlation
        den = signal.oaconvolve(valid.astype(np.float32), k, mode="same")  # valid counts (with FFT round-off)
    ok = valid & (den > 0.5)  # counts are integers, so 0.5 separates "none" from "some"
    return np.where(ok, num / np.maximum(den, 1e-12), np.nan).astype(np.float32)  # normalized mean


def minmax_normalize(image, percentiles=None):
    """Rescale to ``[0, 1]`` (GEE ``unitScale(min, max)``).

    Parameters
    ----------
    image : array_like
        Image with NaN for missing data.
    percentiles : tuple of float, optional
        Use these percentiles instead of the strict min / max (robustness
        extension; the GEE code uses min / max). Values outside are clipped.

    Returns
    -------
    norm : numpy.ndarray of float32
        Rescaled image.
    lo, hi : float
        Values mapped to 0 and 1.

    References
    ----------
    .. [1] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani, H. (2023). Fast flood
           extent monitoring with SAR change detection using Google Earth Engine. IEEE Trans.
           Geosci. Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097 (GEE ``unitScale``)
    """
    img = np.asarray(image, dtype=np.float32)  # compact working copy
    finite = img[np.isfinite(img)]  # valid values
    if finite.size == 0:  # nothing to scale
        raise ValueError("image has no valid pixels")
    lo, hi = (finite.min(), finite.max()) if percentiles is None else np.percentile(finite, percentiles)  # range
    span = hi - lo if hi > lo else 1.0  # avoid division by zero for flat images
    norm = (img - np.float32(lo)) / np.float32(span)  # unitScale
    if percentiles is not None:  # robust variant clips the tails
        norm = np.clip(norm, 0.0, 1.0)
    return norm.astype(np.float32), float(lo), float(hi)


def scene_stats(values):
    """Mean and population standard deviation of the valid pixels (float64 accumulation)."""
    v = np.asarray(values)  # index values
    v = v[np.isfinite(v)]  # valid pixels only
    return float(v.mean(dtype=np.float64)), float(v.std(dtype=np.float64))


def threshold_value(mean, std, k, direction):
    """Equation (4): ``mean - k std`` (direction "low") or ``mean + k std`` ("high").

    References
    ----------
    .. [1] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani, H. (2023). Fast flood
           extent monitoring with SAR change detection using Google Earth Engine. IEEE Trans.
           Geosci. Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097 (eq. 4; k = 1.5 as default, calibrated per site)
    """
    return mean - k * std if direction == "low" else mean + k * std


def apply_threshold(values, threshold, direction):
    """Flood candidates (strict ``lt`` / ``gt`` as in GEE); NaN -> False."""
    v = np.asarray(values)  # index values
    with np.errstate(invalid="ignore"):  # comparisons with NaN are False
        return (v < threshold) if direction == "low" else (v > threshold)


# --------------------------------------------------------------------------
# Masks and minimum mapping unit
# --------------------------------------------------------------------------
def slope_degrees(dem, pixel_size):
    """Terrain slope in degrees from central differences.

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
    .. [1] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani, H. (2023). Fast flood
           extent monitoring with SAR change detection using Google Earth Engine. IEEE Trans.
           Geosci. Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097 (``ee.Terrain.slope`` on the USGS 3DEP 10 m DEM)
    """
    z = np.asarray(dem, dtype=np.float64)  # elevations
    dzdy, dzdx = np.gradient(z, abs(pixel_size[1]), abs(pixel_size[0]))  # central differences per metre
    return np.degrees(np.arctan(np.hypot(dzdx, dzdy))).astype(np.float32)  # slope angle


def permanent_water_mask(seasonality, min_months=4):
    """Permanent water from JRC GSW ``seasonality`` (months of water per year).

    Parameters
    ----------
    seasonality : array_like
        JRC Global Surface Water seasonality (0-12; 255 = no data).
    min_months : int, default 4
        GEE code: ``swater.gte(4)``.

    Returns
    -------
    numpy.ndarray of bool
        True where water is present at least ``min_months`` months.

    References
    ----------
    .. [1] Pekel, J.-F., Cottam, A., Gorelick, N., Belward, A. S. (2016). High-resolution mapping of
           global surface water and its long-term changes. Nature 540, 418-422
    .. [2] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani, H. (2023). Fast flood
           extent monitoring with SAR change detection using Google Earth Engine. IEEE Trans.
           Geosci. Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097 (``seasonality >= 4``)
    """
    s = np.asarray(seasonality, dtype=np.float32)  # tolerate NaN fill
    with np.errstate(invalid="ignore"):  # NaN compares False
        return (s >= min_months) & (s <= 12)  # 255 (no data) is not water


def slope_ok_mask(slope, max_slope_deg=5.0, mask_missing=False):
    """True where slope is below ``max_slope_deg`` (GEE ``slope.lt(5)``).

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
    .. [1] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani, H. (2023). Fast flood
           extent monitoring with SAR change detection using Google Earth Engine. IEEE Trans.
           Geosci. Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097 (``slope < 5``)
    """
    s = np.asarray(slope, dtype=np.float32)  # slope in degrees
    with np.errstate(invalid="ignore"):  # NaN compares False
        ok = s < max_slope_deg  # gentle terrain
    return ok if mask_missing else (ok | ~np.isfinite(s))  # optionally keep pixels without DEM


def min_pixels_for_area(area_m2, pixel_size):
    """Pixels needed to cover ``area_m2`` on a grid (at least 1).

    Hamidi et al. used 25 pixels of 10 m x 10 m, i.e. 2500 m^2.
    """
    return max(1, int(math.ceil(area_m2 / (abs(pixel_size[0]) * abs(pixel_size[1])) - 1e-9)))  # round up


class Regions:
    """Connected flood regions, labelled once and filtered by size many times.

    Parameters
    ----------
    mask : array_like of bool
        Flood candidates.
    connectivity : {4, 8}, default 8
        Pixel connectivity (GEE ``connectedPixelCount`` uses 8).

    References
    ----------
    .. [1] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani, H. (2023). Fast flood
           extent monitoring with SAR change detection using Google Earth Engine. IEEE Trans.
           Geosci. Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097 (``connectedPixelCount().gte(25)``)
    """

    def __init__(self, mask, connectivity=8):
        m = np.asarray(mask, dtype=bool)  # binary input
        structure = np.ones((3, 3), bool) if connectivity == 8 else ndimage.generate_binary_structure(2, 1)  # neighbourhood
        self.labels = np.empty(m.shape, dtype=np.int32)  # compact label image
        self.n = ndimage.label(m, structure=structure, output=self.labels)  # connected components
        self.sizes = np.bincount(self.labels.ravel())  # pixels per region (index 0 = background)

    def keep(self, min_pixels):
        """Pixels of regions with at least ``min_pixels`` pixels."""
        keep = self.sizes >= min_pixels  # large-enough regions
        keep[0] = False  # background is never kept
        return keep[self.labels]  # map region flags back to pixels

    def count(self, min_pixels):
        """Number of regions with at least ``min_pixels`` pixels."""
        return int(np.count_nonzero(self.sizes[1:] >= min_pixels))  # exclude the background


def remove_small_regions(mask, min_pixels, connectivity=8):
    """Keep connected regions with at least ``min_pixels`` pixels."""
    return Regions(mask, connectivity).keep(min_pixels)  # label once, filter once


def flood_map(flood, valid, water=None, slope_ok=None):
    """Combine final flood pixels and masks into the coded map.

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
        ``DRY``, ``FLOOD``, ``PERMANENT_WATER`` and ``MASKED`` codes.
    """
    masked = ~np.asarray(valid, bool)  # pixels without data
    if slope_ok is not None:  # steep terrain is masked
        masked = masked | ~np.asarray(slope_ok, bool)
    out = np.full(masked.shape, DRY, dtype=np.uint8)  # default: dry land
    if water is not None:  # permanent water label
        out[np.asarray(water, bool) & ~masked] = PERMANENT_WATER
    out[np.asarray(flood, bool) & ~masked] = FLOOD  # flood label
    out[masked] = MASKED  # no data / steep
    return out


def flood_candidates(norm, threshold, direction, valid, water=None, slope_ok=None):
    """Thresholded NDFI with permanent water and steep pixels removed (before the MMU).

    GEE order: ``.where(swater_mask, 0).updateMask(slope_mask)`` happens
    before ``connectedPixelCount``, so masks shape the region sizes.
    """
    f = apply_threshold(norm, threshold, direction) & np.asarray(valid, bool)  # thresholded index
    if water is not None:  # permanent water is never flood
        f &= ~np.asarray(water, bool)
    if slope_ok is not None:  # steep terrain removed
        f &= np.asarray(slope_ok, bool)
    return f
