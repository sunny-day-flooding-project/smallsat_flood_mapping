"""Tests of the rankings under different evaluation areas (stage 3e)."""

# Tables
import csv

# Test framework
import pytest

# Module under test
from capella_flood import stage3e_evaluation_area

# Fixture: a scored synthetic sweep (area = scene)
from test_stage3c_diagnostic_figures import sweep  # noqa: F401


def test_variants_parse_and_validate():
    """Parse variant strings; refuse bad ones before any work."""
    parse = stage3e_evaluation_area.parse_variant
    assert parse("bbox:250") == ("bbox", 250.0)
    assert parse("scene") == ("scene", 0.0)
    with pytest.raises(ValueError, match="area must be"):
        parse("county:5")
    with pytest.raises(ValueError, match="buffer in meters"):
        parse("bbox")


def test_scores_each_variant_and_reuses_matching_folder(
        sweep, tmp_path):  # noqa: F811
    """Reuse the scene scoring; score bbox variants into new folders."""
    pytest.importorskip("matplotlib")
    run = sweep.parent
    shps = [str(p) for p in (run.parent / "Roads.shp",
                             run.parent / "Yards.shp")]
    out = stage3e_evaluation_area.compare_evaluation_areas(
        [run], shps, ["synthetic"], ["scene", "bbox:10"], tmp_path / "cmp",
        jobs=1, formats=("png",),
    )
    assert (run / "overlap_bbox10" / "overlap_all.csv").exists()
    assert not (run / "overlap_scene").exists()
    rows = list(csv.DictReader(open(out["area_summary"][0])))

    def pick(variant):
        """Return the combined W = 1 row of a variant."""
        return [r for r in rows if r["variant"] == variant
                and r["ranking"] == "combined" and r["W"] == "1.0"][0]

    scene, box = pick("scene"), pick("bbox:10")
    # The reference is the first variant.
    assert float(scene["spearman_vs_reference"]) == pytest.approx(1.0)
    assert float(box["eval_area_km2"]) < float(scene["eval_area_km2"])
    assert set(out) == {"area_summary", "area_sensitivity_W1",
                        "area_sensitivity_W2.5"}
