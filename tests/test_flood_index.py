"""Tests for NDFI, smoothing, thresholding, masks and region filtering."""

# Array math
import numpy as np

# Test framework
import pytest

# Brute-force references
from scipy import ndimage

# Building blocks under test
from capella_flood.core import flood_index


# --------------------------------------------------------------------------
# composites and index
# --------------------------------------------------------------------------
def test_composites_match_nan_reducers(rng):
    """Running mean / min equal numpy's nanmean / nanmin.

    This includes pixels that are NaN in every image.
    """
    # Three dB images
    stack = rng.normal(-15, 3, (3, 20, 20)).astype(np.float32)
    # Gaps in some images
    stack[0, :5] = np.nan
    # A pixel never observed
    stack[:, 0, 0] = np.nan
    # Running composites
    mean, low = flood_index.TemporalComposite(
        "mean"
    ), flood_index.TemporalComposite("min")
    # Add one image at a time
    for img in stack:
        mean.add(img)
        low.add(img)
    # Numpy warns on all-NaN slices
    with np.errstate(invalid="ignore"), pytest.warns(RuntimeWarning):
        np.testing.assert_allclose(
            mean.result(), np.nanmean(stack, 0), rtol=1e-6, equal_nan=True
        )
        np.testing.assert_array_equal(low.result(), np.nanmin(stack, 0))


def test_ndfi_formula_both_modes():
    """Equation (1) on |dB| (GEE) and on linear intensity."""
    # |dB| form: (10 - 20) / (10 + 20)
    db = flood_index.compute_ndfi(
        np.array([-10.0]), np.array([-20.0]), "db_abs"
    )
    assert db[0] == pytest.approx(-1 / 3)
    # Linear form: (0.1 - 0.01) / (0.1 + 0.01)
    lin = flood_index.compute_ndfi(np.array([0.1]), np.array([0.01]), "linear")
    assert lin[0] == pytest.approx(0.09 / 0.11, rel=1e-6)
    # 0 / 0 -> NaN
    assert np.isnan(
        flood_index.compute_ndfi(np.array([0.0]), np.array([0.0]), "linear")[0]
    )


@pytest.mark.parametrize("mode", flood_index.MODES)
def test_flood_direction_matches_index(mode):
    """A flooding pixel lies on the declared flood side.

    A pixel that floods (-10 dB -> -22 dB) is compared with an unchanged one.
    """
    # [flooded, unchanged] in dB
    before, after = np.array([-10.0, -10.0]), np.array([-22.0, -10.0])
    # Convert to linear power
    if mode == "linear":
        before, after = 10 ** (before / 10), 10 ** (after / 10)
    # Index values
    flooded, unchanged = flood_index.compute_ndfi(before, after, mode)
    assert (
        (flooded < unchanged)
        if flood_index.FLOOD_DIRECTION[mode] == "low"
        else (flooded > unchanged)
    )


def test_positive_db_fraction():
    """Share of pixels >= 0 dB, ignoring NaN."""
    assert flood_index.positive_db_fraction(
        np.array([-10.0, 2.0, np.nan, 0.0])
    ) == pytest.approx(2 / 3)


# --------------------------------------------------------------------------
# smoothing, rescaling, thresholding
# --------------------------------------------------------------------------
def test_make_circular_kernel_matches_gee_radius():
    """50 m disc on 10 m pixels: 11x11 support, 81 cells.

    Same ground radius on 2 m pixels.
    """
    # GEE-style kernel
    k = flood_index.make_circular_kernel(50, (10, 10))
    # Integer points with i^2 + j^2 <= 25
    assert k.shape == (11, 11) and k.sum() == 81
    # 2 m Capella grid
    assert flood_index.make_circular_kernel(50, (2, 2)).shape == (51, 51)


# Direct and FFT code paths
@pytest.mark.parametrize("radius,pixel", [(50, (10, 10)), (50, (1, 1))])
def test_focal_mean_keeps_constant_field_and_ignores_nan(radius, pixel):
    """Constant field stays constant (also beside a NaN hole).

    NaN pixels stay NaN.
    """
    # Constant field
    img = np.full((120, 120), 0.3)
    # Hole of missing data
    img[50:70, 50:70] = np.nan
    # Smoothing
    out = flood_index.focal_mean(img, radius, pixel)
    # Hole preserved
    assert np.all(np.isnan(out[50:70, 50:70]))
    # No leakage from the hole
    np.testing.assert_allclose(out[np.isfinite(img)], 0.3, rtol=1e-5)


def test_focal_mean_matches_brute_force_and_radius_zero(rng):
    """Direct focal mean equals an explicit loop; radius 0 is the identity."""
    # Random image
    img = rng.random((25, 25))
    # One missing pixel
    img[3, 4] = np.nan
    # Radius 2 pixels
    out = flood_index.focal_mean(img, 20, (10, 10))
    # 5x5 disc
    k = flood_index.make_circular_kernel(20, (10, 10)).astype(bool)
    # Loop result
    assert out[10, 6] == pytest.approx(np.nanmean(img[8:13, 4:9][k]), rel=1e-6)
    # No smoothing
    np.testing.assert_array_equal(
        flood_index.focal_mean(img, 0, (10, 10)), img.astype(np.float32)
    )


@pytest.mark.parametrize("direction", ["low", "high"])
@pytest.mark.parametrize("k", [0.0, 0.8, 1.5])
def test_thresholding_is_invariant_to_rescaling(rng, direction, k):
    """Threshold selects the same pixels before and after rescaling.

    The mean -/+ k std threshold is invariant under min-max rescaling.
    """
    # Raw index values
    raw = rng.normal(-0.2, 0.3, (60, 60)).astype(np.float32)
    # Rescaled
    norm, _, _ = flood_index.minmax_normalize(raw)
    # Equation (4) on raw
    t_raw = flood_index.compute_threshold(
        *flood_index.scene_mean_std(raw), k, direction
    )
    # Equation (4) on rescaled
    t_norm = flood_index.compute_threshold(
        *flood_index.scene_mean_std(norm), k, direction
    )
    np.testing.assert_array_equal(
        flood_index.apply_threshold(raw, t_raw, direction),
        # Identical flood pixels
        flood_index.apply_threshold(norm, t_norm, direction),
    )


def test_compute_threshold_equation_4():
    """Threshold is mean -/+ k std with the population standard deviation."""
    # NaN ignored
    mean, std = flood_index.scene_mean_std(
        np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    )
    # Statistics
    assert (mean, std) == (2.5, pytest.approx(np.sqrt(1.25)))
    assert flood_index.compute_threshold(
        mean, std, 1.5, "low"
    ) == pytest.approx(2.5 - 1.5 * np.sqrt(1.25))
    assert flood_index.compute_threshold(
        mean, std, 1.5, "high"
    ) == pytest.approx(2.5 + 1.5 * np.sqrt(1.25))


# --------------------------------------------------------------------------
# masks and regions
# --------------------------------------------------------------------------
def test_slope_masks():
    """Missing slope is kept unless masked.

    Steeper than the limit is masked.
    """
    # Slope with one missing value
    s = np.array([0.0, 4.9, 5.0, np.nan])
    # Missing kept
    np.testing.assert_array_equal(
        flood_index.gentle_slope_mask(s, 5.0), [True, True, False, True]
    )
    # GEE
    np.testing.assert_array_equal(
        flood_index.gentle_slope_mask(s, 5.0, mask_missing=True),
        [True, True, False, False],
    )


def test_slope_of_plane():
    """Slope of z = 0.1 x + 0.2 y is atan(sqrt(0.05)) everywhere."""
    # Meters on a 10 m grid
    yy, xx = np.mgrid[0:20, 0:30] * 10.0
    np.testing.assert_allclose(
        flood_index.slope_from_dem(0.1 * xx + 0.2 * yy, (10.0, 10.0)),
        np.degrees(np.arctan(np.hypot(0.1, 0.2))),
        rtol=1e-6,
    )


@pytest.mark.parametrize("res,expected", [(10, 25), (2, 625), (0.5, 10000)])
def test_minimum_mapping_unit_scales_with_pixel_size(res, expected):
    """2500 m^2 is 25 Sentinel-1 pixels but many more Capella pixels."""
    assert flood_index.min_pixels_for_area(2500, (res, res)) == expected


def test_connected_regions_match_brute_force(rng):
    """Labeling once and filtering many sizes equals brute force.

    Compared per size with 8-connectivity.
    """
    # Random blobs
    mask = ndimage.binary_opening(rng.random((80, 80)) > 0.55)
    # Label once
    regions = flood_index.ConnectedRegions(mask, 8)
    # Reference labeling
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    # Reference sizes
    sizes = np.bincount(labels.ravel())
    # Several minimum sizes
    for min_px in (1, 3, 10, 40):
        # Brute force
        expected = np.isin(labels, np.flatnonzero(sizes >= min_px)) & mask
        # Identical
        np.testing.assert_array_equal(regions.mask_at_least(min_px), expected)
        # Region counts
        assert regions.count_at_least(min_px) == int(
            np.count_nonzero(sizes[1:] >= min_px)
        )


def test_connectivity_diagonal_pair():
    """A diagonal pair is one region (8-connected) or two (4-connected)."""
    # Empty map
    m = np.zeros((5, 5), bool)
    # Diagonal neighbors
    m[1, 1] = m[2, 2] = True
    assert (
        flood_index.remove_small_regions(m, 2, 8).sum() == 2
        and flood_index.remove_small_regions(m, 2, 4).sum() == 0
    )


def test_candidates_and_encoded_flood_map_codes():
    """Water and slope are removed before the MMU.

    Codes follow the documented scheme.
    """
    # Dry everywhere
    norm = np.full((10, 10), 0.9, np.float32)
    # Low NDFI block (16 px)
    norm[0:4, 0:4] = 0.1
    # Low NDFI on permanent water
    norm[6, 0:3] = 0.1
    # No data
    norm[9, 9] = np.nan
    # Permanent water
    water = np.zeros((10, 10), bool)
    water[6, :] = True
    # Slope mask
    slope_ok = np.ones((10, 10), bool)
    # One steep pixel
    slope_ok[0, 0] = False
    # Data present
    valid = np.isfinite(norm)
    # Thresholded and masked
    cand = flood_index.flood_candidates(
        norm, 0.5, "low", valid, water, slope_ok
    )
    # Minimum mapping unit
    flood = flood_index.remove_small_regions(cand, 5)
    # Coded map
    out = flood_index.encode_flood_map(flood, valid, water, slope_ok)
    # Flood / steep / nodata
    assert (
        out[1, 1] == flood_index.FLOOD
        and out[0, 0] == flood_index.MASKED
        and out[9, 9] == flood_index.MASKED
    )
    # Water never flood
    assert (
        np.all(out[6, :] == flood_index.PERMANENT_WATER)
        and np.sum(out == flood_index.FLOOD) == 15
    )


# --------------------------------------------------------------------------
# relative radiometric normalization
# --------------------------------------------------------------------------
def test_offset_mode_is_robust_to_large_floods(rng):
    """With 40 % of the scene flooded, the mode recovers the offset.

    The median is biased.
    """
    # Reference scene (dB)
    pre = rng.normal(-8, 2, (800, 800)).astype(np.float32)
    # 7 dB darker everywhere
    post = pre - 7.0 + rng.normal(0, 1.5, pre.shape).astype(np.float32)
    # 40 % flooded: a further 10 dB darker
    post[:320] -= 10
    # Default: mode
    off, info = flood_index.estimate_radiometric_offset(pre, post)
    # Mode right, median pulled down
    assert off == pytest.approx(-7.0, abs=0.15) and info["median_db"] < -8.0
    # Simple alternative
    off_med, _ = flood_index.estimate_radiometric_offset(
        pre, post, method="median"
    )
    assert off_med == pytest.approx(info["median_db"])


def test_offset_uses_only_stable_pixels(rng):
    """Pixels outside ``stable`` (e.g.

    Permanent water) do not influence the estimate.
    """
    # Land
    pre = rng.normal(-8, 1, (300, 300)).astype(np.float32)
    # 2 dB brighter
    post = pre + 2.0
    # A large area that should be ignored
    post[:200] = pre[:200] - 15
    stable = np.ones(pre.shape, bool)
    # Exclude it
    stable[:200] = False
    off, _ = flood_index.estimate_radiometric_offset(pre, post, stable)
    assert off == pytest.approx(2.0, abs=0.1)
    # Too few pixels
    assert (
        flood_index.estimate_radiometric_offset(pre[:10, :10], post[:10, :10])[
            0
        ]
        is None
    )
    with pytest.raises(ValueError):
        flood_index.estimate_radiometric_offset(pre, post, method="mean")
