"""Tests of the sensitivity analysis of a scored sweep.

Covers variance indices, weight winners and the figure pipeline.
"""

# Synthetic overlap table
import csv

# Factorial grid
import itertools

# Overlap summary
import json

# Array math
import numpy as np

# Test framework
import pytest

# Building blocks under test
from capella_flood.core import observation_scoring, statistics

# Stage programs under test
from capella_flood import stage3a_sensitivity_figures

# Figures need matplotlib
pytest.importorskip("matplotlib")


def test_indices_additive_and_pure_interaction():
    """Additive response: first-order = total.

    Pure interaction: first-order 0, total 1.
    """
    a, b, c = (
        np.array(v, float)
        for v in zip(*itertools.product([-1, 0, 1], [-1, 1], [0, 1, 2]))
    )
    idx = statistics.sensitivity_indices(3 * a + b, {"a": a, "b": b, "c": c})
    # Variance contributed by each term
    var_a, var_b = 9 * np.var([-1, 0, 1]), 1.0
    assert idx["a"][0] == pytest.approx(var_a / (var_a + var_b)) and idx["a"][
        1
    ] == pytest.approx(idx["a"][0])
    assert idx["c"] == pytest.approx((0.0, 0.0), abs=1e-12)
    # A x b only
    idx = statistics.sensitivity_indices(a * b, {"a": a, "b": b, "c": c})
    assert idx["a"][0] == pytest.approx(0, abs=1e-12) and idx["a"][
        1
    ] == pytest.approx(1)
    assert idx["b"][0] == pytest.approx(0, abs=1e-12) and idx["b"][
        1
    ] == pytest.approx(1)


def _overlap_dir(tmp_path, stale=False):
    """Build a synthetic overlap folder.

    A 3 x 5 x 3 factorial sweep with two layers whose optimal k differs.
    """
    out = tmp_path / "overlap"
    out.mkdir()
    rows = []
    for r, k, a in itertools.product(
        [1.0, 4.0, 8.0], [-1.0, -0.5, 0.0, 0.5, 1.0], [5.0, 50.0, 500.0]
    ):
        # Stricter threshold, fewer false alarms
        fa = 100 / (1 + np.exp(4 * k)) * (1 - 0.02 * r)
        # Roads need a lower k and a larger r
        road = 100 / (1 + np.exp(4 * (k + 0.3))) * (0.6 + 0.05 * r)
        yard = 100 / (1 + np.exp(3 * (k - 0.6)))
        row = dict(
            map_file=f"flood_r{r:g}_k{k:g}_a{a:g}_s5_w0.tif",
            focal_radius_m=r,
            max_slope_deg=5.0,
            water_buffer_m=0.0,
            k=k,
            min_area_m2=a,
            threshold=0.5 + 0.1 * k,
        )
        for name, hit in (
            ("Road", min(road, 100)),
            ("Yard", yard),
            ("all", (road + 3 * yard) / 4),
        ):
            row.update(
                {
                    f"{name}_hit_pct": hit,
                    f"{name}_false_alarm_pct": fa,
                    f"{name}_TSS": hit - fa,
                }
            )
        rows.append(row)
    # A map of an earlier run: no threshold
    if stale:
        rows.append(
            dict(
                rows[0],
                map_file="flood_r1_k9_a5_s5_w4.tif",
                threshold="",
                k=9.0,
            )
        )
    with open(out / "overlap_all.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "overlap_summary.json").write_text(
        json.dumps({"settings": {"names": ["Road", "Yard"]}})
    )
    return out


def test_best_map_per_weight_matches_the_overlap_front(tmp_path):
    """The winner at each W is the front map whose weight range contains W."""
    sweep = stage3a_sensitivity_figures.ScoredSweep(_overlap_dir(tmp_path))
    rows = [
        dict(
            map=str(sweep.cols["map_file"][i]),
            hit=sweep.cols["Road_hit_pct"][i],
            fa=sweep.cols["Road_false_alarm_pct"][i],
        )
        for i in range(sweep.n)
    ]
    front = observation_scoring.pareto_front(rows, "hit", "fa")
    ranges = observation_scoring.winning_weight_ranges(front, "hit", "fa")
    for w in (0.2, 0.7, 1.0, 1.5, 3.0):
        win = stage3a_sensitivity_figures.best_map_per_weight(
            sweep, "Road", [w]
        )[0]
        expected = [f for f, (lo, hi) in zip(front, ranges) if lo <= w <= hi]
        assert str(sweep.cols["map_file"][win["index"]]) in [
            f["map"] for f in expected
        ]


def test_figures_and_tables_are_written(tmp_path):
    """All six figures (PDF + PNG) and their tables are written.

    Stale rows are dropped.
    """
    out = _overlap_dir(tmp_path, stale=True)
    written = stage3a_sensitivity_figures.make_figures(
        out, formats=("png", "pdf")
    )
    assert set(written) == {
        "fig1_response_surfaces",
        "fig2_profiles",
        "fig3_variance_decomposition",
        "fig4_tradeoff",
        "fig5_weight_sensitivity",
        "fig6_layer_agreement",
    }
    for paths in written.values():
        assert len(paths) == 3 and all(
            (tmp_path / p).exists() or __import__("os").path.exists(p)
            for p in paths
        )
    idx = list(
        csv.DictReader(
            open(out / "figures" / "fig3_variance_decomposition.csv")
        )
    )
    k_road = next(
        r for r in idx if r["layer"] == "Road" and r["parameter"] == "k"
    )
    a_road = next(
        r
        for r in idx
        if r["layer"] == "Road" and r["parameter"] == "min_area_m2"
    )
    road = {
        r["parameter"]: float(r["first_order"])
        for r in idx
        if r["layer"] == "Road"
    }
    # K leads
    assert max(road, key=road.get) == "k" and float(k_road["total"]) > float(
        k_road["first_order"]
    )
    # The minimum area has no effect in this synthetic sweep
    assert float(a_road["total"]) < 1e-9
    surf = list(
        csv.DictReader(open(out / "figures" / "fig1_response_surfaces.csv"))
    )
    # Stale row dropped
    assert len(surf) == 3 * 3 * 5 * 3 and not any(
        r["k"] == "9.0" for r in surf
    )
    weighted = stage3a_sensitivity_figures.make_figures(
        out, out_dir=tmp_path / "w2", weight=2.0, formats=("png",)
    )
    assert len(weighted) == 6
    with pytest.raises(ValueError, match="metric='TSS'"):
        stage3a_sensitivity_figures.make_figures(out, metric="F1", weight=2.0)
