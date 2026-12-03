"""Rankings under different evaluation areas."""

import csv  # tables

import pytest  # test framework

from capella_flood import evaluation_area  # module under test
from test_diagnostics import sweep  # noqa: F401  (fixture: scored synthetic sweep, area = scene)


def test_variants_parse_and_validate():
    """Variant strings parse; unknown areas and missing buffers are refused before any work."""
    assert evaluation_area.parse_variant("bbox:250") == ("bbox", 250.0)
    assert evaluation_area.parse_variant("scene") == ("scene", 0.0)
    with pytest.raises(ValueError, match="area must be"):
        evaluation_area.parse_variant("county:5")
    with pytest.raises(ValueError, match="buffer in metres"):
        evaluation_area.parse_variant("bbox")


def test_scores_each_variant_and_reuses_matching_folder(sweep, tmp_path):  # noqa: F811
    """The existing scene scoring is reused; bbox variants get their own folders; the summary compares them."""
    pytest.importorskip("matplotlib")
    run = sweep.parent
    shps = [str(p) for p in (run.parent / "Roads.shp", run.parent / "Yards.shp")]
    out = evaluation_area.run([run], shps, ["synthetic"], ["scene", "bbox:10"], tmp_path / "cmp", jobs=1,
                              formats=("png",))
    assert (run / "overlap_bbox10" / "overlap_all.csv").exists() and not (run / "overlap_scene").exists()
    rows = list(csv.DictReader(open(out["area_summary"][0])))
    scene = [r for r in rows if r["variant"] == "scene" and r["ranking"] == "combined" and r["W"] == "1.0"][0]
    box = [r for r in rows if r["variant"] == "bbox:10" and r["ranking"] == "combined" and r["W"] == "1.0"][0]
    assert float(scene["spearman_vs_reference"]) == pytest.approx(1.0)  # the reference is the first variant
    assert float(box["eval_area_km2"]) < float(scene["eval_area_km2"])
    assert set(out) == {"area_summary", "area_sensitivity_W1", "area_sensitivity_W2.5"}
