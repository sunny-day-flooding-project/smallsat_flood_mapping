"""Agreement between SAR flood maps and a reference (Hamidi et al., 2023).

Where this fits
---------------
Optional. When the stage 1 configuration names a reference flood map
(``reference.mask`` or ``reference.mndwi``), every combination of the
sweep is scored against it with :func:`agreement_metrics`, and the best
one is written as ``flood_best_<params>.tif``. Without a reference, use
stage 2 (``stage2_score_maps``) to score the maps against field
observations instead.

Contents
--------
* :func:`compute_mndwi`: equation (5), ``(green - SWIR) / (green +
  SWIR)``.
* :func:`reference_from_mndwi`: optical flood map (MNDWI > 0.4, clouds
  removed, small regions dropped), as in the authors' calibration script.
* :func:`agreement_metrics`: equations (6)-(8) plus precision and F1.

Any binary reference works (a digitized flood outline, another sensor's
map); MNDWI is only the paper's choice. Equation (7), the paper's "total
agreement" ToAgr = B / (O + Src - B), is the intersection over union (IoU)
of the cloud-free SAR and reference flood areas.
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Array math.
import numpy as np

# Building blocks used here (see capella_flood/core).
from . import flood_index


# Metrics that can rank the sweep (outputs.select_by).
METRICS = ("Agr", "ToAgr", "precision", "F1", "UndCldFld")


def compute_mndwi(green, swir):
    """Compute the modified normalized difference water index, eq. (5).

    Parameters
    ----------
    green, swir : array_like
        Green and short-wave infrared reflectance (e.g. Sentinel-2 B3 and
        B11, Landsat 8/9 B3 and B6).

    Returns
    -------
    numpy.ndarray of float32
        MNDWI in ``[-1, 1]``; NaN where undefined.

    References
    ----------
    .. [1] Xu, H. (2006). Modification of normalised difference water index
           (NDWI) to enhance open water features in remotely sensed
           imagery. Int. J. Remote Sens. 27(14), 3025-3033
    .. [2] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H.,
           Moradkhani, H. (2023). Fast flood extent monitoring with SAR
           change detection using Google Earth Engine. IEEE Trans. Geosci.
           Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097 (eq. 5)
    """
    # Reflectances in float64.
    g = np.asarray(green, np.float64)
    s = np.asarray(swir, np.float64)
    # Normalized difference; zero sums give inf / NaN, cleaned below.
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (g - s) / (g + s)
    out[~np.isfinite(out)] = np.nan
    return out.astype(np.float32)


def reference_from_mndwi(mndwi_values, threshold=0.4, cloud=None,
                         min_pixels=25):
    """Build an optical water map from MNDWI.

    Permanent water is *not* removed here; the sweep removes it with the
    same water mask as the SAR map it is compared with.

    Parameters
    ----------
    mndwi_values : array_like
        MNDWI image (NaN for no data).
    threshold : float, default 0.4
        Water if ``MNDWI > threshold``.
    cloud : array_like of bool, optional
        Clouded pixels (never water in the reference).
    min_pixels : int, default 25
        Minimum region size.

    Returns
    -------
    numpy.ndarray of bool
        Optical water pixels.
    """
    m = np.asarray(mndwi_values, np.float32)
    # Water by MNDWI (NaN compares False).
    with np.errstate(invalid="ignore"):
        water = m > threshold
    # Clouded pixels carry no optical information.
    if cloud is not None:
        water &= ~np.asarray(cloud, bool)
    # Minimum mapping unit.
    return flood_index.remove_small_regions(water, min_pixels)


def agreement_metrics(sar_flood, ref_flood, cloud=None, valid=None,
                      pixel_area=1.0):
    """Measure the agreement between SAR and reference flood maps.

    Parameters
    ----------
    sar_flood, ref_flood : array_like of bool
        Flood maps on the same grid.
    cloud : array_like of bool, optional
        Pixels where the reference is blind (clouds).
    valid : array_like of bool, optional
        Pixels to evaluate (e.g. not masked in the SAR map); defaults to
        all.
    pixel_area : float, default 1.0
        Area of one pixel (m^2) used for the reported areas.

    Returns
    -------
    dict
        Areas ``S`` (SAR flood), ``Src`` (SAR flood outside clouds), ``O``
        (reference flood), ``B`` (intersection) and percentages
        ``Agr = B / O`` (6, recall), ``ToAgr = B / (O + Src - B)`` (7,
        IoU), ``UndCldFld = (S - Src) / S`` (8), ``precision = B / Src``
        and ``F1``. Percentages are NaN when their denominator is zero.

    References
    ----------
    .. [1] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H.,
           Moradkhani, H. (2023). Fast flood extent monitoring with SAR
           change detection using Google Earth Engine. IEEE Trans. Geosci.
           Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097
           (eqs. 6-8)
    """
    # The two maps as booleans.
    sar = np.asarray(sar_flood, bool)
    ref = np.asarray(ref_flood, bool)
    # Evaluation domain (all pixels by default) ...
    if valid is None:
        v = np.ones(sar.shape, bool)
    else:
        v = np.asarray(valid, bool)
    # ... and its cloud-free part.
    clear = v if cloud is None else (v & ~np.asarray(cloud, bool))
    # S: all SAR flood pixels.
    s = int(np.count_nonzero(sar & v))
    # Src: SAR flood outside clouds.
    src = int(np.count_nonzero(sar & clear))
    # O: reference flood (cloud-free).
    o = int(np.count_nonzero(ref & clear))
    # B: intersection.
    b = int(np.count_nonzero(sar & ref & clear))

    def pct(num, den):
        """Return a percentage, NaN for a zero denominator.

        Parameters
        ----------
        num, den : int
            Numerator and denominator.

        Returns
        -------
        float
            ``100 * num / den`` or NaN.
        """
        return float(100.0 * num / den) if den > 0 else float("nan")

    return dict(
        # Areas.
        S=s * pixel_area, Src=src * pixel_area, O=o * pixel_area,
        B=b * pixel_area,
        # Equation (6): share of the reference flood the SAR map found.
        Agr=pct(b, o),
        # Equation (7): intersection over union.
        ToAgr=pct(b, o + src - b),
        # Equation (8): share of SAR flood hidden under clouds.
        UndCldFld=pct(s - src, s),
        # Share of cloud-free SAR flood that the reference confirms.
        precision=pct(b, src),
        # Harmonic mean of precision and Agr.
        F1=pct(2 * b, o + src),
    )
