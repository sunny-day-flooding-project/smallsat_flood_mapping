"""Tests for the permanent-water shoreline refinement with the pre-flood scan."""

import numpy as np  # array maths
import pytest  # test framework

from capella_flood import ancillary  # module under test
from conftest import speckle  # gamma speckle generator

PIX = (1.0, 1.0)  # 1 m analysis grid
WATER_DB, LAND_DB = -22.0, -8.0  # typical X-band HH calm water / land backscatter


def _scene(rng, n=300, looks=8):
    """Curved 1 m shoreline, its 30 m blocky approximation and a speckled pre-flood scan in dB."""
    yy, xx = np.mgrid[0:n, 0:n]  # pixel indices
    truth = yy < 120 + 25 * np.sin(xx / 40.0)  # water in the north, curved shoreline
    blocks = truth.reshape(n // 30, 30, n // 30, 30).mean(axis=(1, 3)) >= 0.5  # 30 m majority (JRC-like)
    coarse = np.repeat(np.repeat(blocks, 30, axis=0), 30, axis=1)  # nearest-neighbour onto the 1 m grid
    sigma0 = np.where(truth, 10 ** (WATER_DB / 10), 10 ** (LAND_DB / 10)) * speckle((n, n), looks, rng)  # speckled
    return truth, coarse, (10 * np.log10(sigma0)).astype(np.float32)


def test_otsu_splits_bimodal_sample(rng):
    """Otsu's threshold falls between two well-separated modes and returns their means."""
    v = np.concatenate([rng.normal(WATER_DB, 1.5, 4000), rng.normal(LAND_DB, 1.5, 6000)])  # water + land
    thr, low, high = ancillary.otsu_threshold(v)  # split
    assert WATER_DB + 3 < thr < LAND_DB - 3  # between the modes
    assert low == pytest.approx(WATER_DB, abs=0.3) and high == pytest.approx(LAND_DB, abs=0.3)  # class means


def test_otsu_puts_threshold_mid_gap_for_separated_classes():
    """With an empty gap between the classes, the threshold lies in the middle of the gap."""
    v = np.concatenate([np.linspace(-0.4, -0.2, 500), np.linspace(0.6, 0.7, 500)])  # gap from -0.2 to 0.6
    thr, low, high = ancillary.otsu_threshold(v)  # split
    assert thr == pytest.approx(0.2, abs=0.02) and low < -0.2 < 0.6 < high  # centre of the gap


def test_refinement_recovers_the_1m_shoreline(rng):
    """A blocky 30 m mask becomes a 1 m mask that follows the true shoreline."""
    truth, coarse, pre_db = _scene(rng)  # synthetic scene
    refined, info = ancillary.refine_water_with_sar(coarse, pre_db, PIX)  # refine
    assert info["applied"] and WATER_DB < info["threshold_db"] < LAND_DB  # threshold between the classes
    err_coarse = np.count_nonzero(coarse != truth)  # blocky staircase errors
    err_refined = np.count_nonzero(refined != truth)  # remaining errors
    assert err_refined < 0.1 * err_coarse  # at least 10x fewer wrong pixels
    assert err_refined / truth.size < 0.005  # under 0.5 % of the grid


def test_dark_land_away_from_water_is_not_water(rng):
    """A dark car park far from mapped water stays land (outside the shoreline band)."""
    truth, coarse, pre_db = _scene(rng)  # synthetic scene
    pre_db[240:280, 200:260] = WATER_DB  # very dark land > 60 m from coarse water
    refined, _ = ancillary.refine_water_with_sar(coarse, pre_db, PIX)  # refine
    assert not refined[240:280, 200:260].any()  # never labelled permanent water


def test_bright_water_in_the_core_stays_water(rng):
    """Wind-roughened (bright) water deep inside the coarse mask is still water."""
    truth, coarse, pre_db = _scene(rng)  # synthetic scene
    assert coarse[:90].all()  # coarse water reaches row 90, so rows < 30 are > 60 m from coarse land
    pre_db[5:25, 100:200] = LAND_DB  # bright water patch in the core
    refined, _ = ancillary.refine_water_with_sar(coarse, pre_db, PIX)  # refine
    assert refined[5:25, 100:200].all()  # core water kept


def test_no_contrast_or_no_data_keeps_the_coarse_mask(rng):
    """Without a water/land contrast the coarse mask is returned; NaN pixels keep coarse labels."""
    truth, coarse, pre_db = _scene(rng)  # synthetic scene
    flat = np.full_like(pre_db, -12.0) + rng.normal(0, 1.0, pre_db.shape).astype(np.float32)  # one class only
    same, info = ancillary.refine_water_with_sar(coarse, flat, PIX)  # cannot refine
    assert not info["applied"] and "contrast" in info["reason"] and np.array_equal(same, coarse)
    gap = pre_db.copy()  # pre-flood scan with a hole over part of the shoreline
    gap[:, :60] = np.nan
    refined, info = ancillary.refine_water_with_sar(coarse, gap, PIX)  # refine elsewhere
    assert info["applied"] and np.array_equal(refined[:, 5:55], coarse[:, 5:55])  # coarse labels in the hole
