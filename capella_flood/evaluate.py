"""Agreement between SAR flood maps and a reference (Hamidi et al., 2023).

* :func:`mndwi`: equation (5), ``(green - SWIR) / (green + SWIR)``.
* :func:`reference_from_mndwi`: optical flood map (MNDWI > 0.4, clouds
  removed, small regions dropped), as in the authors' calibration script.
* :func:`agreement_metrics`: equations (6)-(8) plus precision and F1.

Any binary reference works (a digitized flood outline, another sensor's
map); MNDWI is only the paper's choice. Equation (7), the paper's "total
agreement" ToAgr = B / (O + Src - B), is the intersection over union (IoU)
of the cloud-free SAR and reference flood areas.
"""

from __future__ import annotations  # postpone annotation evaluation

import numpy as np  # array maths

from . import ndfi  # minimum mapping unit

METRICS = ("Agr", "ToAgr", "precision", "F1", "UndCldFld")  # metrics usable for ranking


def mndwi(green, swir):
    """Modified normalized difference water index, equation (5).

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
    .. [1] Xu, H. (2006). Modification of normalised difference water index (NDWI) to enhance
           open water features in remotely sensed imagery. Int. J. Remote Sens. 27(14),
           3025-3033
    .. [2] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani, H. (2023). Fast flood
           extent monitoring with SAR change detection using Google Earth Engine. IEEE Trans.
           Geosci. Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097 (eq. 5)
    """
    g, s = np.asarray(green, np.float64), np.asarray(swir, np.float64)  # reflectances
    with np.errstate(divide="ignore", invalid="ignore"):  # zero sums become NaN
        out = (g - s) / (g + s)  # normalized difference
    out[~np.isfinite(out)] = np.nan  # undefined values
    return out.astype(np.float32)


def reference_from_mndwi(mndwi_values, threshold=0.4, cloud=None, min_pixels=25):
    """Optical water map from MNDWI.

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
    m = np.asarray(mndwi_values, np.float32)  # MNDWI values
    with np.errstate(invalid="ignore"):  # NaN compares False
        water = m > threshold  # water by MNDWI
    if cloud is not None:  # clouded pixels carry no optical information
        water &= ~np.asarray(cloud, bool)
    return ndfi.remove_small_regions(water, min_pixels)  # minimum mapping unit


def agreement_metrics(sar_flood, ref_flood, cloud=None, valid=None, pixel_area=1.0):
    """Agreement between SAR and reference flood maps.

    Parameters
    ----------
    sar_flood, ref_flood : array_like of bool
        Flood maps on the same grid.
    cloud : array_like of bool, optional
        Pixels where the reference is blind (clouds).
    valid : array_like of bool, optional
        Pixels to evaluate (e.g. not masked in the SAR map); defaults to all.
    pixel_area : float, default 1.0
        Area of one pixel (m^2) used for the reported areas.

    Returns
    -------
    dict
        Areas ``S`` (SAR flood), ``Src`` (SAR flood outside clouds), ``O``
        (reference flood), ``B`` (intersection) and percentages
        ``Agr = B / O`` (6, recall), ``ToAgr = B / (O + Src - B)`` (7, IoU),
        ``UndCldFld = (S - Src) / S`` (8), ``precision = B / Src`` and
        ``F1``. Percentages are NaN when their denominator is zero.

    References
    ----------
    .. [1] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani, H. (2023). Fast flood
           extent monitoring with SAR change detection using Google Earth Engine. IEEE Trans.
           Geosci. Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097 (eqs. 6-8)
    """
    sar = np.asarray(sar_flood, bool)  # SAR flood map
    ref = np.asarray(ref_flood, bool)  # reference flood map
    v = np.ones(sar.shape, bool) if valid is None else np.asarray(valid, bool)  # evaluation domain
    clear = v if cloud is None else (v & ~np.asarray(cloud, bool))  # cloud-free evaluation domain
    s = int(np.count_nonzero(sar & v))  # S: all SAR flood pixels
    src = int(np.count_nonzero(sar & clear))  # Src: SAR flood outside clouds
    o = int(np.count_nonzero(ref & clear))  # O: reference flood (cloud-free)
    b = int(np.count_nonzero(sar & ref & clear))  # B: intersection
    pct = lambda num, den: float(100.0 * num / den) if den > 0 else float("nan")  # safe percentage
    return dict(
        S=s * pixel_area, Src=src * pixel_area, O=o * pixel_area, B=b * pixel_area,  # areas
        Agr=pct(b, o),  # equation (6)
        ToAgr=pct(b, o + src - b),  # equation (7)
        UndCldFld=pct(s - src, s),  # equation (8)
        precision=pct(b, src),  # share of cloud-free SAR flood that is confirmed
        F1=pct(2 * b, o + src),  # harmonic mean of precision and Agr
    )
