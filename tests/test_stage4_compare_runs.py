"""Tests of the run comparison (stage 4).

Covers the summary table and the overlay figures made from the figure
tables of two runs.
"""

# Tables
import csv

# Second copy of a run
import shutil

# Test framework
import pytest

# Modules under test
from capella_flood import stage3c_diagnostic_figures, stage4_compare_runs

# Fixture: a scored synthetic sweep
from test_stage3c_diagnostic_figures import sweep  # noqa: F401


def test_compare_two_runs(sweep, tmp_path):  # noqa: F811
    """Compare two copies of one run.

    The summary rows are identical; figures whose tables are missing are
    skipped.
    """
    pytest.importorskip("matplotlib")
    stage3c_diagnostic_figures.make_figures(
        sweep, top=3, n_boot=50, weights=(1.0, 3.0), formats=("png",)
    )
    other = tmp_path / "copy" / "run"
    shutil.copytree(sweep.parent, other)
    out = stage4_compare_runs.compare_runs(
        [sweep, other / "overlap"], ["a", "b"], tmp_path / "cmp",
        weight=3.0, formats=("png",),
    )
    assert {"cmp_summary", "cmp2_separability", "cmp3_tradeoff"} <= set(out)
    # Their tables were not made.
    assert "cmp1_profiles" not in out
    assert "cmp4_road_cross_section" not in out
    rows = list(csv.DictReader(open(tmp_path / "cmp" / "cmp_summary.csv")))
    assert [r["run"] for r in rows] == ["a", "b"]
    a, b = ({k: v for k, v in r.items() if k != "run"} for r in rows)
    assert a == b and a["combined_W1_map"].startswith("flood_")
    with pytest.raises(ValueError, match="at least two"):
        stage4_compare_runs.compare_runs([sweep])
