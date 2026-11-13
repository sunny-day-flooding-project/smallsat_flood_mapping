"""Tests for NDFI, smoothing, thresholding, masks and region filtering."""

import numpy as np  # array maths
import pytest  # test framework
from scipy import ndimage  # brute-force references

from capella_flood import ndfi  # module under test


# --------------------------------------------------------------------------
# composites and index
# --------------------------------------------------------------------------
def test_composites_match_nan_reducers(rng):
    """Running mean / min equal numpy's nanmean / nanmin, including all-NaN pixels."""
    stack = rng.normal(-15, 3, (3, 20, 20)).astype(np.float32)  # three dB images
    stack[0, :5] = np.nan  # gaps in some images
    stack[:, 0, 0] = np.nan  # a pixel never observed
    mean, low = ndfi.Composite("mean"), ndfi.Composite("min")  # running composites
    for img in stack:  # add one image at a time
        mean.add(img)
        low.add(img)
    with np.errstate(invalid="ignore"), pytest.warns(RuntimeWarning):  # numpy warns on all-NaN slices
        np.testing.assert_allclose(mean.result(), np.nanmean(stack, 0), rtol=1e-6, equal_nan=True)
        np.testing.assert_array_equal(low.result(), np.nanmin(stack, 0))


def test_ndfi_formula_both_modes():
    """Equation (1) on |dB| (GEE) and on linear intensity."""
    assert ndfi.compute_ndfi(np.array([-10.0]), np.array([-20.0]), "db_abs")[0] == pytest.approx(-1 / 3)
    assert ndfi.compute_ndfi(np.array([0.1]), np.array([0.01]), "linear")[0] == pytest.approx(0.09 / 0.11, rel=1e-6)
    assert np.isnan(ndfi.compute_ndfi(np.array([0.0]), np.array([0.0]), "linear")[0])  # 0 / 0 -> NaN


@pytest.mark.parametrize("mode", ndfi.MODES)
def test_flood_direction_matches_index(mode):
    """A pixel that floods (-10 dB -> -22 dB) lies on the declared flood side of an unchanged one."""
    before, after = np.array([-10.0, -10.0]), np.array([-22.0, -10.0])  # [flooded, unchanged] in dB
    if mode == "linear":  # convert to linear power
        before, after = 10 ** (before / 10), 10 ** (after / 10)
    flooded, unchanged = ndfi.compute_ndfi(before, after, mode)  # index values
    assert (flooded < unchanged) if ndfi.FLOOD_DIRECTION[mode] == "low" else (flooded > unchanged)


def test_positive_db_fraction():
    """Share of pixels >= 0 dB, ignoring NaN."""
    assert ndfi.positive_db_fraction(np.array([-10.0, 2.0, np.nan, 0.0])) == pytest.approx(2 / 3)


# --------------------------------------------------------------------------
# smoothing, rescaling, thresholding
# --------------------------------------------------------------------------
def test_circular_kernel_matches_gee_radius():
    """50 m disc on 10 m pixels: 11x11 support, 81 cells; same ground radius on 2 m pixels."""
    k = ndfi.circular_kernel(50, (10, 10))  # GEE-style kernel
    assert k.shape == (11, 11) and k.sum() == 81  # integer points with i^2 + j^2 <= 25
    assert ndfi.circular_kernel(50, (2, 2)).shape == (51, 51)  # 2 m Capella grid


@pytest.mark.parametrize("radius,pixel", [(50, (10, 10)), (50, (1, 1))])  # direct and FFT code paths
def test_focal_mean_keeps_constant_field_and_ignores_nan(radius, pixel):
    """Constant field stays constant (also beside a NaN hole); NaN pixels stay NaN."""
    img = np.full((120, 120), 0.3)  # constant field
    img[50:70, 50:70] = np.nan  # hole of missing data
    out = ndfi.focal_mean(img, radius, pixel)  # smoothing
    assert np.all(np.isnan(out[50:70, 50:70]))  # hole preserved
    np.testing.assert_allclose(out[np.isfinite(img)], 0.3, rtol=1e-5)  # no leakage from the hole


def test_focal_mean_matches_brute_force_and_radius_zero(rng):
    """Direct focal mean equals an explicit loop; radius 0 is the identity."""
    img = rng.random((25, 25))  # random image
    img[3, 4] = np.nan  # one missing pixel
    out = ndfi.focal_mean(img, 20, (10, 10))  # radius 2 pixels
    k = ndfi.circular_kernel(20, (10, 10)).astype(bool)  # 5x5 disc
    assert out[10, 6] == pytest.approx(np.nanmean(img[8:13, 4:9][k]), rel=1e-6)  # loop result
    np.testing.assert_array_equal(ndfi.focal_mean(img, 0, (10, 10)), img.astype(np.float32))  # no smoothing


@pytest.mark.parametrize("direction", ["low", "high"])
@pytest.mark.parametrize("k", [0.0, 0.8, 1.5])
def test_thresholding_is_invariant_to_rescaling(rng, direction, k):
    """mean -/+ k std selects the same pixels before and after min-max rescaling."""
    raw = rng.normal(-0.2, 0.3, (60, 60)).astype(np.float32)  # raw index values
    norm, _, _ = ndfi.minmax_normalize(raw)  # rescaled
    t_raw = ndfi.threshold_value(*ndfi.scene_stats(raw), k, direction)  # equation (4) on raw
    t_norm = ndfi.threshold_value(*ndfi.scene_stats(norm), k, direction)  # equation (4) on rescaled
    np.testing.assert_array_equal(ndfi.apply_threshold(raw, t_raw, direction),
                                  ndfi.apply_threshold(norm, t_norm, direction))  # identical flood pixels


def test_threshold_value_equation_4():
    """Threshold is mean -/+ k std with the population standard deviation."""
    mean, std = ndfi.scene_stats(np.array([1.0, 2.0, 3.0, 4.0, np.nan]))  # NaN ignored
    assert (mean, std) == (2.5, pytest.approx(np.sqrt(1.25)))  # statistics
    assert ndfi.threshold_value(mean, std, 1.5, "low") == pytest.approx(2.5 - 1.5 * np.sqrt(1.25))
    assert ndfi.threshold_value(mean, std, 1.5, "high") == pytest.approx(2.5 + 1.5 * np.sqrt(1.25))


# --------------------------------------------------------------------------
# masks and regions
# --------------------------------------------------------------------------
def test_water_and_slope_masks():
    """seasonality >= months is water (255 is not); missing slope is kept unless masked."""
    np.testing.assert_array_equal(ndfi.permanent_water_mask(np.array([0, 3, 4, 12, 255]), 4),
                                  [False, False, True, True, False])  # GEE swater.gte(4); 255 = no data
    s = np.array([0.0, 4.9, 5.0, np.nan])  # slope with one missing value
    np.testing.assert_array_equal(ndfi.slope_ok_mask(s, 5.0), [True, True, False, True])  # missing kept
    np.testing.assert_array_equal(ndfi.slope_ok_mask(s, 5.0, mask_missing=True), [True, True, False, False])  # GEE


def test_slope_of_plane():
    """Slope of z = 0.1 x + 0.2 y is atan(sqrt(0.05)) everywhere."""
    yy, xx = np.mgrid[0:20, 0:30] * 10.0  # metres on a 10 m grid
    np.testing.assert_allclose(ndfi.slope_degrees(0.1 * xx + 0.2 * yy, (10.0, 10.0)),
                               np.degrees(np.arctan(np.hypot(0.1, 0.2))), rtol=1e-6)


@pytest.mark.parametrize("res,expected", [(10, 25), (2, 625), (0.5, 10000)])
def test_minimum_mapping_unit_scales_with_pixel_size(res, expected):
    """2500 m^2 is 25 Sentinel-1 pixels but many more Capella pixels."""
    assert ndfi.min_pixels_for_area(2500, (res, res)) == expected


def test_regions_keep_matches_brute_force(rng):
    """Labelling once and filtering many sizes equals per-size brute force (8-connectivity)."""
    mask = ndimage.binary_opening(rng.random((80, 80)) > 0.55)  # random blobs
    regions = ndfi.Regions(mask, 8)  # label once
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))  # reference labelling
    sizes = np.bincount(labels.ravel())  # reference sizes
    for min_px in (1, 3, 10, 40):  # several minimum sizes
        expected = np.isin(labels, np.flatnonzero(sizes >= min_px)) & mask  # brute force
        np.testing.assert_array_equal(regions.keep(min_px), expected)  # identical
        assert regions.count(min_px) == int(np.count_nonzero(sizes[1:] >= min_px))  # region counts


def test_connectivity_diagonal_pair():
    """A diagonal pair is one region with 8-connectivity, two with 4-connectivity."""
    m = np.zeros((5, 5), bool)  # empty map
    m[1, 1] = m[2, 2] = True  # diagonal neighbours
    assert ndfi.remove_small_regions(m, 2, 8).sum() == 2 and ndfi.remove_small_regions(m, 2, 4).sum() == 0


def test_candidates_and_flood_map_codes():
    """Water and slope are removed before the MMU; codes follow the documented scheme."""
    norm = np.full((10, 10), 0.9, np.float32)  # dry everywhere
    norm[0:4, 0:4] = 0.1  # low NDFI block (16 px)
    norm[6, 0:3] = 0.1  # low NDFI on permanent water
    norm[9, 9] = np.nan  # no data
    water = np.zeros((10, 10), bool)  # permanent water
    water[6, :] = True
    slope_ok = np.ones((10, 10), bool)  # slope mask
    slope_ok[0, 0] = False  # one steep pixel
    valid = np.isfinite(norm)  # data present
    cand = ndfi.flood_candidates(norm, 0.5, "low", valid, water, slope_ok)  # thresholded and masked
    flood = ndfi.remove_small_regions(cand, 5)  # minimum mapping unit
    out = ndfi.flood_map(flood, valid, water, slope_ok)  # coded map
    assert out[1, 1] == ndfi.FLOOD and out[0, 0] == ndfi.MASKED and out[9, 9] == ndfi.MASKED  # flood / steep / nodata
    assert np.all(out[6, :] == ndfi.PERMANENT_WATER) and np.sum(out == ndfi.FLOOD) == 15  # water never flood


# --------------------------------------------------------------------------
# relative radiometric normalization
# --------------------------------------------------------------------------
def test_offset_mode_is_robust_to_large_floods(rng):
    """With 40 % of the scene flooded, the mode recovers the offset; the median is biased."""
    pre = rng.normal(-8, 2, (800, 800)).astype(np.float32)  # reference scene (dB)
    post = pre - 7.0 + rng.normal(0, 1.5, pre.shape).astype(np.float32)  # 7 dB darker everywhere
    post[:320] -= 10  # 40 % flooded: a further 10 dB darker
    off, info = ndfi.radiometric_offset(pre, post)  # default: mode
    assert off == pytest.approx(-7.0, abs=0.15) and info["median_db"] < -8.0  # mode right, median pulled down
    off_med, _ = ndfi.radiometric_offset(pre, post, method="median")  # simple alternative
    assert off_med == pytest.approx(info["median_db"])


def test_offset_uses_only_stable_pixels(rng):
    """Pixels outside ``stable`` (e.g. permanent water) do not influence the estimate."""
    pre = rng.normal(-8, 1, (300, 300)).astype(np.float32)  # land
    post = pre + 2.0  # 2 dB brighter
    post[:200] = pre[:200] - 15  # a large area that should be ignored
    stable = np.ones(pre.shape, bool)
    stable[:200] = False  # exclude it
    off, _ = ndfi.radiometric_offset(pre, post, stable)
    assert off == pytest.approx(2.0, abs=0.1)
    assert ndfi.radiometric_offset(pre[:10, :10], post[:10, :10])[0] is None  # too few pixels
    with pytest.raises(ValueError):
        ndfi.radiometric_offset(pre, post, method="mean")
