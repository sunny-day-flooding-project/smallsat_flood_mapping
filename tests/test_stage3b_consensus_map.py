"""Tests of the agreement map of the top-ranked maps.

Covers counts, ensemble scores, per-feature detection and the figure.
"""

# Tables
import csv

# Array math
import numpy as np

# Test framework
import pytest

# Building blocks under test
from capella_flood.core import flood_index, geotiff_io, sweep_parameters

# Stage programs under test
from capella_flood import stage2_score_maps, stage3b_consensus_map

# Synthetic maps and shapefiles
from test_stage2_score_maps import SHAPE, box, write_map, write_shapefile


def _scored_sweep(tmp_path):
    """Four maps: three find road 1 (one also road 2), one finds nothing.

    Scored by stage 2.
    """
    roads = write_shapefile(
        tmp_path / "Roads.shp", [[box(20, 20, 40, 30)], [box(60, 20, 80, 30)]]
    )
    out = tmp_path / "run"
    rows = []
    for k, (r1, r2, noise) in {
        0.5: (1, 1, 0),
        1.0: (1, 0, 0),
        1.5: (1, 0, 1),
        2.0: (0, 0, 0),
    }.items():
        data = np.zeros(SHAPE, np.uint8)
        data[20:30, 20:40] = flood_index.FLOOD if r1 else flood_index.DRY
        data[20:30, 60:80] = flood_index.FLOOD if r2 else flood_index.DRY
        if noise:
            data[150:160, 150:160] = flood_index.FLOOD
        data[190:, :] = flood_index.MASKED
        params = dict(
            focal_radius_m=5.0,
            max_slope_deg=5.0,
            water_buffer_m=0.0,
            k=k,
            min_area_m2=10.0,
        )
        write_map(
            out
            / "maps"
            / f"flood_{sweep_parameters.combination_tag(params)}.tif",
            data,
        )
        rows.append(
            dict(
                params,
                threshold=0.1 * k,
                flood_area_m2=float((data == 1).sum()),
            )
        )
    with open(out / "sweep_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    stage2_score_maps.score_and_rank_maps(
        [str(out)], [str(roads)], area="scene"
    )
    return out / "overlap"


def test_counts_ensemble_and_features(tmp_path):
    """Top 3 = the three maps that find road 1.

    Counts, ensemble levels and feature shares follow.
    """
    ov = _scored_sweep(tmp_path)
    res = stage3b_consensus_map.build_consensus(ov, top=3, figure=False)
    assert sorted(res["maps"]) == sorted(
        [
            "flood_r5_k0.5_a10_s5_w0.tif",
            "flood_r5_k1_a10_s5_w0.tif",
            "flood_r5_k1.5_a10_s5_w0.tif",
        ]
    )
    counts = geotiff_io.read_raster(res["geotiff"]).data
    assert (
        counts[25, 30] == 3
        and counts[25, 70] == 1
        and counts[155, 155] == 1
        and counts[5, 5] == 0
    )
    # Masked in the best map
    assert np.all(counts[190:] == 255)
    ens = {r["map"]: r for r in csv.DictReader(open(res["ensemble"]))}
    # Union finds both roads
    assert float(ens["flagged by >= 1 of 3"]["all_hit_pct"]) == 100
    # Only road 1 everywhere
    assert float(ens["flagged by >= 3 of 3"]["all_hit_pct"]) == 50
    # The noise patch is in one map only
    assert float(ens["flagged by >= 3 of 3"]["all_false_alarm_pct"]) == 0
    feats = list(csv.DictReader(open(res["features"])))
    assert [float(f["detected_share"]) for f in feats] == pytest.approx(
        [1.0, 1 / 3]
    )


def test_ranking_options_and_figure(tmp_path):
    """Layer rankings and weights select maps as overlap does.

    The figure is written.
    """
    pytest.importorskip("matplotlib")
    ov = _scored_sweep(tmp_path)
    res = stage3b_consensus_map.build_consensus(
        ov, top=1, ranking="Roads", weight=50, formats=("png",)
    )
    # Finds both roads with no false alarm
    assert res["maps"] == ["flood_r5_k0.5_a10_s5_w0.tif"]
    assert all(
        p.endswith(".png") and __import__("os").path.exists(p)
        for p in res["figure"]
    )
    with pytest.raises(ValueError, match="ranking must be"):
        stage3b_consensus_map.build_consensus(ov, ranking="Nope", figure=False)
