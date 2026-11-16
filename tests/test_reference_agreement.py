"""Tests for the agreement metrics and the MNDWI reference."""

# Array math
import numpy as np

# Test framework
import pytest

# Building blocks under test
from capella_flood.core import reference_agreement


def test_compute_mndwi_formula():
    """(green - swir) / (green + swir), NaN for zero sums."""
    np.testing.assert_allclose(
        reference_agreement.compute_mndwi(
            np.array([0.3, 0.0]), np.array([0.1, 0.0])
        ),
        [0.5, np.nan],
    )


def test_agreement_metrics_hand_example():
    """Equations (6)-(8), precision and F1 on a hand-built case."""
    # SAR flood
    sar = np.zeros(20, bool)
    # 10 SAR pixels
    sar[:10] = True
    # Clouds
    cloud = np.zeros(20, bool)
    # 3 SAR pixels under cloud
    cloud[7:10] = True
    # Optical flood
    ref = np.zeros(20, bool)
    # 5 shared pixels
    ref[2:7] = True
    # 3 optical-only pixels
    ref[12:15] = True
    # Metrics
    m = reference_agreement.agreement_metrics(
        sar, ref, cloud, pixel_area=100.0
    )
    # Areas in m^2
    assert (m["S"], m["Src"], m["O"], m["B"]) == (1000.0, 700.0, 800.0, 500.0)
    # B / O
    assert m["Agr"] == pytest.approx(62.5)
    # B / (O + Src - B)
    assert m["ToAgr"] == pytest.approx(50.0)
    # (S - Src) / S
    assert m["UndCldFld"] == pytest.approx(30.0)
    # B / Src
    assert m["precision"] == pytest.approx(500 / 7)
    # 2B / (O + Src)
    assert m["F1"] == pytest.approx(100 * 2 * 5 / (8 + 7))


def test_toagr_is_iou_and_valid_domain_excludes_pixels(rng):
    """ToAgr equals intersection over union.

    Pixels outside ``valid`` are ignored.
    """
    # Random maps
    sar, ref = rng.random(500) > 0.5, rng.random(500) > 0.6
    # No clouds, all valid
    m = reference_agreement.agreement_metrics(sar, ref)
    # IoU
    assert m["ToAgr"] == pytest.approx(
        100 * np.sum(sar & ref) / np.sum(sar | ref)
    )
    # Evaluate nothing
    valid = np.zeros(500, bool)
    # Empty domain -> NaN
    assert np.isnan(
        reference_agreement.agreement_metrics(sar, ref, valid=valid)["Agr"]
    )


def test_reference_from_mndwi_removes_clouds_and_small_regions():
    """Water is MNDWI > threshold, never under cloud.

    Only regions of at least min_pixels are kept.
    """
    # Dry
    m = np.full((10, 10), -0.2, np.float32)
    # 9-pixel lake
    m[0:3, 0:3] = 0.6
    # Single wet pixel
    m[8, 8] = 0.6
    # Cloud mask
    cloud = np.zeros((10, 10), bool)
    # One cloudy lake pixel
    cloud[0, 0] = True
    # Reference
    ref = reference_agreement.reference_from_mndwi(m, 0.4, cloud, min_pixels=4)
    # Cloud and small region removed
    assert ref.sum() == 8 and not ref[0, 0] and not ref[8, 8]
