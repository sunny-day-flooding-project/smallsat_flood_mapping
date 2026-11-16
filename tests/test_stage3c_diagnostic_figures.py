"""Tests of the diagnostic figures.

Covers the AUC, the Firth logistic fit, the ranking bootstrap and the end-to-
end pipeline.
"""

# Tables
import csv

# Sweep summary
import json

# Array math
import numpy as np

# Test framework
import pytest

# Building blocks under test
from capella_flood.core import (
    flood_index,
    geotiff_io,
    scored_maps,
    statistics,
    sweep_parameters,
)

# Stage programs under test
from capella_flood import stage2_score_maps, stage3c_diagnostic_figures

# Raster types
from capella_flood.core.geotiff_io import Raster, TiffCRS, build_epsg_geokeys

# Synthetic grid helpers
from test_stage2_score_maps import (
    EPSG,
    SHAPE,
    T,
    box,
    write_map,
    write_shapefile,
)


def test_auc_known_cases(rng):
    """Perfect separation gives 1 (or 0 the wrong way round).

    Identical distributions give 0.5.
    """
    assert statistics.roc_auc([3, 4, 5], [0, 1, 2]) == 1.0
    assert statistics.roc_auc([3, 4, 5], [0, 1, 2], direction="low") == 0.0
    a, b = rng.normal(size=20000), rng.normal(size=20000)
    assert statistics.roc_auc(a, b) == pytest.approx(0.5, abs=0.01)
    # Phi(1 / sqrt(2))
    assert statistics.roc_auc(a + 1, b) == pytest.approx(0.76, abs=0.01)


def test_firth_logistic_fit_finite_under_separation_close_to_mle():
    """Separated data: finite estimate with the midpoint between the groups.

    Overlapping data: near the MLE.
    """
    x = np.array([1.0, 1.2, 1.4, 2.0, 2.2, 2.4])
    beta = statistics.firth_logistic_fit(
        x, np.array([0, 0, 0, 20, 20, 20]), np.full(6, 20)
    )
    assert np.all(np.isfinite(beta)) and beta[1] > 0
    # 50 % between 1.4 and 2.0
    assert -beta[0] / beta[1] == pytest.approx(1.7, abs=0.05)
    rng = np.random.default_rng(1)
    xs = rng.uniform(-2, 2, 400)
    ys = (rng.random(400) < 1 / (1 + np.exp(-(0.5 + 1.5 * xs)))).astype(float)
    b = statistics.firth_logistic_fit(xs, ys, np.ones(400))
    assert b == pytest.approx([0.5, 1.5], abs=0.35)


@pytest.fixture
def sweep(tmp_path):
    """Build a scored sweep folder.

    It holds maps, intermediates and a summary, scored by stage 2.
    """
    pytest.importorskip("matplotlib")
    crs = TiffCRS(build_epsg_geokeys(EPSG))
    roads = write_shapefile(
        tmp_path / "Roads.shp",
        [
            [box(20, 20, 40, 30)],
            [box(60, 20, 80, 30)],
            [box(100, 60, 102, 62)],
        ],
    )
    yards = write_shapefile(tmp_path / "Yards.shp", [[box(20, 100, 60, 140)]])
    run = tmp_path / "run"
    rng = np.random.default_rng(0)
    # Background
    index = rng.normal(0.4, 0.05, SHAPE)
    # Road 1: clearly flooded
    index[20:30, 20:40] += 0.3
    # Road 2: weaker signal
    index[20:30, 60:80] += 0.15
    # Yards
    index[100:140, 20:60] += 0.3
    for name, data in (
        ("ndfi_raw.tif", index),
        ("ndfi_norm_r5.tif", index),
        ("ndfi_norm_r2.tif", index + rng.normal(0, 0.1, SHAPE)),
        ("mean_before.tif", np.full(SHAPE, 0.1)),
    ):
        geotiff_io.write_raster(
            run / name,
            Raster(data.astype(np.float32), T, crs, float("nan")),
            backend="tifffile",
        )
    (run / "summary.json").write_text(
        json.dumps({"config": {"ndfi": {"mode": "linear"}}})
    )
    rows = []
    for k in (0.0, 0.5, 1.0, 1.5, 2.0):
        thr = 0.4 + 0.1 * k
        data = np.where(
            index > thr, flood_index.FLOOD, flood_index.DRY
        ).astype(np.uint8)
        data[190:, :] = flood_index.PERMANENT_WATER
        params = dict(
            focal_radius_m=5.0,
            max_slope_deg=5.0,
            water_buffer_m=0.0,
            k=k,
            min_area_m2=10.0,
        )
        write_map(
            run
            / "maps"
            / f"flood_{sweep_parameters.combination_tag(params)}.tif",
            data,
        )
        rows.append(
            dict(params, threshold=thr, flood_area_m2=float((data == 1).sum()))
        )
    with open(run / "sweep_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    stage2_score_maps.score_and_rank_maps(
        [str(run)], [str(roads), str(yards)], area="scene"
    )
    return run / "overlap"


def test_bootstrap_ranking_bookkeeping(sweep):
    """Every resample has one winner.

    Ranks start at 1; the same seed gives the same result.
    """
    ctx = scored_maps.ScoredRun(sweep)
    a = stage3c_diagnostic_figures.bootstrap_ranking(
        ctx, "combined", 1.0, np.random.default_rng(3), n_boot=150
    )
    b = stage3c_diagnostic_figures.bootstrap_ranking(
        ctx, "combined", 1.0, np.random.default_rng(3), n_boot=150
    )
    assert a["winners"].shape == (150,) and np.array_equal(
        a["winners"], b["winners"]
    )
    assert (
        a["ranks"].shape == (150, min(10, len(ctx.rows)))
        and a["ranks"].min() == 1
    )
    assert a["order"][0] == a["top10"][0]


def test_all_four_figures(sweep):
    """Figures 7-10 and their tables are written.

    The clearly flooded road separates best.
    """
    written = stage3c_diagnostic_figures.make_figures(
        sweep, top=3, n_boot=100, weights=(1.0, 3.0), formats=("png",)
    )
    assert set(written) == {
        "fig7_separability",
        "fig8_detection_vs_size",
        "fig9_ranking_stability",
        "fig10_weight_examples",
    }
    sep = list(
        csv.DictReader(open(sweep / "figures" / "fig7_separability.csv"))
    )
    by_r = {
        (r["cls"], r.get("radius_m")): float(r["auc_vs_background"])
        for r in sep
        if r["panel"] == "AUC vs radius"
    }
    # The noisier index separates less
    assert by_r[("Roads", "5.0")] > by_r[("Roads", "2.0")]
    size = list(
        csv.DictReader(open(sweep / "figures" / "fig8_detection_vs_size.csv"))
    )
    # 2 x 2 px road, no signal
    tiny = next(
        r for r in size if r["layer"] == "Roads" and r["feature"] == "2"
    )
    assert float(tiny["detected_share"]) == 0 and float(tiny["area_m2"]) == 4
    ex = list(
        csv.DictReader(open(sweep / "figures" / "fig10_weight_examples.csv"))
    )
    assert [float(r["W"]) for r in ex] == [1.0, 3.0]
