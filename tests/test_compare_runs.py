"""Run comparison: summary table and overlay figures from the figure tables of two runs."""

import csv  # tables
import shutil  # second copy of a run

import pytest  # test framework

from capella_flood import compare_runs, diagnostics  # modules under test
from test_diagnostics import sweep  # noqa: F401  (fixture: scored synthetic sweep)


def test_compare_two_runs(sweep, tmp_path):  # noqa: F811
    """Two copies of one run give identical summary rows; figures whose tables are missing are skipped."""
    pytest.importorskip("matplotlib")
    diagnostics.make_figures(sweep, top=3, n_boot=50, weights=(1.0, 3.0), formats=("png",))
    other = tmp_path / "copy" / "run"
    shutil.copytree(sweep.parent, other)
    out = compare_runs.compare([sweep, other / "overlap"], ["a", "b"], tmp_path / "cmp", weight=3.0, formats=("png",))
    assert {"cmp_summary", "cmp2_separability", "cmp3_tradeoff"} <= set(out)
    assert "cmp1_profiles" not in out and "cmp4_road_cross_section" not in out  # their tables were not made
    rows = list(csv.DictReader(open(tmp_path / "cmp" / "cmp_summary.csv")))
    assert [r["run"] for r in rows] == ["a", "b"]
    a, b = ({k: v for k, v in r.items() if k != "run"} for r in rows)
    assert a == b and a["combined_W1_map"].startswith("flood_")
    with pytest.raises(ValueError, match="at least two"):
        compare_runs.compare([sweep])
