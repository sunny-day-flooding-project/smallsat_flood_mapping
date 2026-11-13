"""Tests for the agreement metrics and the MNDWI reference."""

import numpy as np  # array maths
import pytest  # test framework

from capella_flood import evaluate  # module under test


def test_mndwi_formula():
    """(green - swir) / (green + swir), NaN for zero sums."""
    np.testing.assert_allclose(evaluate.mndwi(np.array([0.3, 0.0]), np.array([0.1, 0.0])), [0.5, np.nan])


def test_agreement_metrics_hand_example():
    """Equations (6)-(8), precision and F1 on a hand-built case."""
    sar = np.zeros(20, bool)  # SAR flood
    sar[:10] = True  # 10 SAR pixels
    cloud = np.zeros(20, bool)  # clouds
    cloud[7:10] = True  # 3 SAR pixels under cloud
    ref = np.zeros(20, bool)  # optical flood
    ref[2:7] = True  # 5 shared pixels
    ref[12:15] = True  # 3 optical-only pixels
    m = evaluate.agreement_metrics(sar, ref, cloud, pixel_area=100.0)  # metrics
    assert (m["S"], m["Src"], m["O"], m["B"]) == (1000.0, 700.0, 800.0, 500.0)  # areas in m^2
    assert m["Agr"] == pytest.approx(62.5)  # B / O
    assert m["ToAgr"] == pytest.approx(50.0)  # B / (O + Src - B)
    assert m["UndCldFld"] == pytest.approx(30.0)  # (S - Src) / S
    assert m["precision"] == pytest.approx(500 / 7)  # B / Src
    assert m["F1"] == pytest.approx(100 * 2 * 5 / (8 + 7))  # 2B / (O + Src)


def test_toagr_is_iou_and_valid_domain_excludes_pixels(rng):
    """ToAgr equals intersection over union; pixels outside ``valid`` are ignored."""
    sar, ref = rng.random(500) > 0.5, rng.random(500) > 0.6  # random maps
    m = evaluate.agreement_metrics(sar, ref)  # no clouds, all valid
    assert m["ToAgr"] == pytest.approx(100 * np.sum(sar & ref) / np.sum(sar | ref))  # IoU
    valid = np.zeros(500, bool)  # evaluate nothing
    assert np.isnan(evaluate.agreement_metrics(sar, ref, valid=valid)["Agr"])  # empty domain -> NaN


def test_reference_from_mndwi_removes_clouds_and_small_regions():
    """Water is MNDWI > threshold, never under cloud, and only in regions >= min_pixels."""
    m = np.full((10, 10), -0.2, np.float32)  # dry
    m[0:3, 0:3] = 0.6  # 9-pixel lake
    m[8, 8] = 0.6  # single wet pixel
    cloud = np.zeros((10, 10), bool)  # cloud mask
    cloud[0, 0] = True  # one cloudy lake pixel
    ref = evaluate.reference_from_mndwi(m, 0.4, cloud, min_pixels=4)  # reference
    assert ref.sum() == 8 and not ref[0, 0] and not ref[8, 8]  # cloud and small region removed
