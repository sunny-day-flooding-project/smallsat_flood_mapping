"""Agreement map of the top-ranked maps: counts, ensemble scores, per-feature detection and the figure."""

import csv  # tables

import numpy as np  # array maths
import pytest  # test framework

from capella_flood import consensus, ndfi, overlap, raster, workflow  # modules under test
from test_overlap import SHAPE, box, write_map, write_shapefile  # synthetic maps and shapefiles


def _scored_sweep(tmp_path):
    """Four maps: three find road 1 (one also road 2), one finds nothing; scored by the overlap step."""
    roads = write_shapefile(tmp_path / "Roads.shp", [[box(20, 20, 40, 30)], [box(60, 20, 80, 30)]])
    out = tmp_path / "run"
    rows = []
    for k, (r1, r2, noise) in {0.5: (1, 1, 0), 1.0: (1, 0, 0), 1.5: (1, 0, 1), 2.0: (0, 0, 0)}.items():
        data = np.zeros(SHAPE, np.uint8)
        data[20:30, 20:40] = ndfi.FLOOD if r1 else ndfi.DRY
        data[20:30, 60:80] = ndfi.FLOOD if r2 else ndfi.DRY
        if noise:
            data[150:160, 150:160] = ndfi.FLOOD
        data[190:, :] = ndfi.MASKED
        params = dict(focal_radius_m=5.0, max_slope_deg=5.0, water_buffer_m=0.0, k=k, min_area_m2=10.0)
        write_map(out / "maps" / f"flood_{workflow._tag(params)}.tif", data)
        rows.append(dict(params, threshold=0.1 * k, flood_area_m2=float((data == 1).sum())))
    with open(out / "sweep_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    overlap.compare([str(out)], [str(roads)], area="scene")
    return out / "overlap"


def test_counts_ensemble_and_features(tmp_path):
    """Top 3 = the three maps that find road 1; counts, ensemble levels and feature shares follow."""
    ov = _scored_sweep(tmp_path)
    res = consensus.build(ov, top=3, figure=False)
    assert sorted(res["maps"]) == sorted(["flood_r5_k0.5_a10_s5_w0.tif", "flood_r5_k1_a10_s5_w0.tif",
                                          "flood_r5_k1.5_a10_s5_w0.tif"])
    counts = raster.read_raster(res["geotiff"]).data
    assert counts[25, 30] == 3 and counts[25, 70] == 1 and counts[155, 155] == 1 and counts[5, 5] == 0
    assert np.all(counts[190:] == 255)  # masked in the best map
    ens = {r["map"]: r for r in csv.DictReader(open(res["ensemble"]))}
    assert float(ens["flagged by >= 1 of 3"]["all_hit_pct"]) == 100  # union finds both roads
    assert float(ens["flagged by >= 3 of 3"]["all_hit_pct"]) == 50  # only road 1 everywhere
    assert float(ens["flagged by >= 3 of 3"]["all_false_alarm_pct"]) == 0  # the noise patch is in one map only
    feats = list(csv.DictReader(open(res["features"])))
    assert [float(f["detected_share"]) for f in feats] == pytest.approx([1.0, 1 / 3])


def test_ranking_options_and_figure(tmp_path):
    """Layer rankings and weights select maps as overlap does; the figure is written."""
    pytest.importorskip("matplotlib")
    ov = _scored_sweep(tmp_path)
    res = consensus.build(ov, top=1, ranking="Roads", weight=50, formats=("png",))
    assert res["maps"] == ["flood_r5_k0.5_a10_s5_w0.tif"]  # finds both roads with no false alarm
    assert all(p.endswith(".png") and __import__("os").path.exists(p) for p in res["figure"])
    with pytest.raises(ValueError, match="ranking must be"):
        consensus.build(ov, ranking="Nope", figure=False)
