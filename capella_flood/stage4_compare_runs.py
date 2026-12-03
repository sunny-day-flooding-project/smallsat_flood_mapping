r"""Stage 4: compare finished runs (e.g. 1 m vs 0.5 m grids).

Where this fits
---------------
Run after stage 3 on two or three runs. Each run must have been scored
with stage 2 (``stage2_score_maps``) and have its figures made with
stages 3a, 3c and 3d; this program only reads their tables::

    python -m capella_flood.stage4_compare_runs \
        results/sept2025_decNoFlood/overlap \
        results/sept2025_decNoFlood_0.5mRes/overlap \
        --labels "1 m" "0.5 m" -o results/resolution_comparison

Outputs (PDF + PNG, each with its CSV)
--------------------------------------
``cmp_summary.csv``
    One row per run: grid spacing, number of maps, best map at W = 1 and
    at ``--weight`` per ranking (hit, false alarm, TSS), separability
    (AUC) of the raw and best-smoothed index, size at 50 % detection,
    ranking stability and the land cover of unreported flood.
``cmp1_profiles``
    Best score with each value of r, k and minimum area fixed (figure 2
    of each run), per layer.
``cmp2_separability``
    AUC of reported-flood vs background pixels against the focal radius
    (figure 7 of each run).
``cmp3_tradeoff``
    Hit / false-alarm Pareto fronts per layer, with the best map at W = 1
    and at ``--weight`` marked.
``cmp4_road_cross_section``
    Median change, AUC and flagged share against distance from the road
    centerline for the reported flooded roads (figure 12 of each run).
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Command-line interface.
import argparse
# Progress messages.
import logging
# Filesystem paths.
from pathlib import Path

# Array math.
import numpy as np

# Building blocks used here (see capella_flood/core).
from .core import (finished_runs, plot_style, run_logging,
                   sweep_parameters)


# Explicit logger name: __name__ is "__main__" under "python -m".
LOG = logging.getLogger("capella_flood.stage4_compare_runs")

# One color per run.
RUN_COLORS = finished_runs.RUN_COLORS


# --------------------------------------------------------------------------
# Summary table
# --------------------------------------------------------------------------
def summarize_runs(runs, weight):
    """Collect the headline numbers of each run.

    Parameters
    ----------
    runs : list of finished_runs.FinishedRun
        Runs to compare.
    weight : float
        Second false-alarm weight W (besides 1).

    Returns
    -------
    list of dict
        One row per run.
    """
    out = []
    for run in runs:
        row = dict(run=run.label, grid_m=run.resolution, n_maps=run.n_maps)
        # Best map per ranking at W = 1 and W = weight.
        for ranking in ["combined"] + run.names:
            front, p = run.front(ranking), run.prefix(ranking)
            if not front:
                continue
            for w in dict.fromkeys((1.0, weight)):
                b = finished_runs.best_at_weight(front, w)
                if b:
                    tag = f"{ranking}_W{w:g}"
                    hit, fa = b[f"{p}_hit_pct"], b[f"{p}_false_alarm_pct"]
                    row[f"{tag}_map"] = b["map_file"]
                    row[f"{tag}_hit_pct"] = hit
                    row[f"{tag}_false_alarm_pct"] = fa
                    row[f"{tag}_TSS"] = hit - fa
        # Separability: raw AUC and the best AUC over the radii.
        sep = run.table("fig7_separability")
        if sep:
            for r in sep:
                if r["panel"].startswith("NDFI, unsmoothed"):
                    row[f"auc_raw_{r['cls']}"] = r["auc_vs_background"]
            curves = {}
            for r in sep:
                if r["panel"] == "AUC vs radius":
                    curves.setdefault(r["cls"], []).append(
                        (r["auc_vs_background"], r["radius_m"]))
            for cls, v in curves.items():
                a, rr = max(v)
                row[f"auc_max_{cls}"], row[f"auc_max_radius_{cls}"] = a, rr
        # Detection limit.
        size = run.table("fig8_detection_vs_size")
        if size:
            fit = next((r for r in size if r["layer"] == "fit"), None)
            if fit:
                row["detection_50pct_area_m2"] = fit["area_m2"]
                row["detection_fit"] = fit["detected_share"]
        # Ranking stability.
        stab = run.table("fig9_ranking_stability")
        if stab:
            first = next((r for r in stab if r.get("rank_full") == 1.0),
                         None)
            if first:
                row["best_map_resample_win_pct"] = 100 * first["win_share"]
        # Land cover of unreported flood.
        lc = run.table("fig11_unreported_flood_landcover")
        if lc:
            rs = [r for r in lc if r["W"] == 1.0
                  and r["where"] == "unreported"
                  and r["region"] == "Evaluation area"]
            row["unreported_flood_km2_eval_W1"] = sum(r["flood_km2"]
                                                      for r in rs)
            for r in rs:
                if r["category"].startswith("Marsh"):
                    row["unreported_marsh_share_pct"] = r["share_pct"]
        out.append(row)
    return out


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _tables_or_none(runs, name):
    """Return a figure table of every run, or None if any is missing.

    Parameters
    ----------
    runs : list of finished_runs.FinishedRun
        Runs.
    name : str
        Table name.

    Returns
    -------
    dict or None
        Run label -> rows.
    """
    tables = {r.label: r.table(name) for r in runs}
    if all(tables.values()):
        return tables
    for r in runs:
        if not tables[r.label]:
            finished_runs.warn_missing(r, name)
    return None


def fig_profiles(runs):
    """Plot the best score with each parameter value fixed, runs overlaid.

    Parameters
    ----------
    runs : list of finished_runs.FinishedRun
        Runs.

    Returns
    -------
    tuple or None
        ``(fig, table)``, or None if a run lacks figure 2.
    """
    import matplotlib.pyplot as plt
    tables = _tables_or_none(runs, "fig2_profiles")
    if tables is None:
        return None
    first = tables[runs[0].label]
    layers = list(dict.fromkeys(row["layer"] for row in first))
    fig, axes = plt.subplots(len(layers), 3,
                             figsize=(7.2, 1.0 + 1.9 * len(layers)),
                             sharex="col", squeeze=False,
                             layout="constrained")
    out = []
    for li, layer in enumerate(layers):
        for ci, param in enumerate(sweep_parameters.PRIMARY):
            ax = axes[li, ci]
            for ri, run in enumerate(runs):
                rows = [r for r in tables[run.label]
                        if r["layer"] == layer and r["parameter"] == param]
                x, y = [r["value"] for r in rows], [r["score"] for r in rows]
                ax.plot(x, y, color=RUN_COLORS[ri % 3], lw=1.4, marker="o",
                        ms=2.4)
                out += [dict(run=run.label, layer=layer, parameter=param,
                             value=a, best_score=b) for a, b in zip(x, y)]
            if param == "min_area_m2":
                ax.set_xscale("log")
                vals = sorted({r["value"] for r in first
                               if r["parameter"] == param})
                ax.set_xticks(vals, [f"{v:g}" for v in vals])
                ax.minorticks_off()
            if ci == 0:
                ax.set_ylabel(f"{layer}\nbest TSS (%)")
            if li == len(layers) - 1:
                ax.set_xlabel(sweep_parameters.LABELS[param])
    finished_runs.add_run_legend(fig, runs)
    return fig, out


def fig_separability(runs):
    """Plot AUC against the focal radius per layer, runs overlaid.

    Parameters
    ----------
    runs : list of finished_runs.FinishedRun
        Runs.

    Returns
    -------
    tuple or None
        ``(fig, table)``, or None if a run lacks figure 7.
    """
    import matplotlib.pyplot as plt
    tables = _tables_or_none(runs, "fig7_separability")
    if tables is None:
        return None
    classes = list(dict.fromkeys(r["cls"] for r in tables[runs[0].label]
                                 if r["panel"] == "AUC vs radius"))
    fig, axes = plt.subplots(1, len(classes), figsize=(7.2, 2.6),
                             sharey=True, squeeze=False,
                             layout="constrained")
    out = []
    for ci, cls in enumerate(classes):
        ax = axes[0, ci]
        for ri, run in enumerate(runs):
            rows = [r for r in tables[run.label]
                    if r["panel"] == "AUC vs radius" and r["cls"] == cls]
            raw = next((r["auc_vs_background"] for r in tables[run.label]
                        if r["panel"].startswith("NDFI, unsmoothed")
                        and r["cls"] == cls), np.nan)
            x = [r["radius_m"] for r in rows]
            y = [r["auc_vs_background"] for r in rows]
            color = RUN_COLORS[ri % 3]
            ax.plot(x, y, color=color, lw=1.4, marker="o", ms=2.4)
            # The unsmoothed index, at r = 0.
            ax.plot([0], [raw], marker="D", ms=4, color=color, clip_on=False)
            out += [dict(run=run.label, cls=cls, radius_m=a, auc=b)
                    for a, b in zip(x, y)]
            out.append(dict(run=run.label, cls=cls, radius_m=0.0, auc=raw))
        ax.axhline(0.5, color=plot_style.AXIS, lw=0.7, zorder=1)
        ax.set_title(cls, color=plot_style.INK, loc="left")
        ax.set_xlabel("Focal radius r (m); diamond at 0 = unsmoothed")
        if ci == 0:
            ax.set_ylabel("AUC vs background land")
    finished_runs.add_run_legend(fig, runs)
    return fig, out


def fig_tradeoff(runs, weight):
    """Plot hit / false-alarm Pareto fronts per layer, runs overlaid.

    The best maps at W = 1 (circles) and W = ``weight`` (squares) are
    marked.

    Parameters
    ----------
    runs : list of finished_runs.FinishedRun
        Runs.
    weight : float
        Second false-alarm weight W.

    Returns
    -------
    tuple
        ``(fig, table)``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    rankings = runs[0].names + ["combined"]
    fig, axes = plt.subplots(1, len(rankings), figsize=(7.2, 2.9),
                             sharey=True, squeeze=False,
                             layout="constrained")
    out = []
    for ci, ranking in enumerate(rankings):
        ax = axes[0, ci]
        for ri, run in enumerate(runs):
            front, p = run.front(ranking), run.prefix(ranking)
            if not front:
                finished_runs.warn_missing(run, f"front_{ranking}")
                continue
            color = RUN_COLORS[ri % 3]
            ax.plot([r[f"{p}_false_alarm_pct"] for r in front],
                    [r[f"{p}_hit_pct"] for r in front], color=color, lw=1.2)
            for w, marker in dict.fromkeys(((1.0, "o"), (weight, "s"))):
                b = finished_runs.best_at_weight(front, w)
                if b:
                    ax.plot(b[f"{p}_false_alarm_pct"], b[f"{p}_hit_pct"],
                            marker=marker, ms=5.5, mfc=plot_style.SURFACE,
                            mec=color, mew=1.3, zorder=5)
                    out.append(dict(
                        run=run.label, ranking=ranking, W=w,
                        map_file=b["map_file"], hit_pct=b[f"{p}_hit_pct"],
                        false_alarm_pct=b[f"{p}_false_alarm_pct"]))
        ax.plot([0, 100], [0, 100], color=plot_style.AXIS, lw=0.7, zorder=1)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 102)
        ax.set_aspect("equal")
        title = ranking.replace("_", " ").replace("combined", "Combined")
        ax.set_title(title, color=plot_style.INK, loc="left")
        ax.set_xlabel("False-alarm rate (%)")
        if ci == 0:
            ax.set_ylabel("Hit rate (%)")
    handles = [Line2D([], [], color=RUN_COLORS[i % 3], lw=1.6)
               for i in range(len(runs))]
    handles += [Line2D([], [], ls="", marker=m, mfc=plot_style.SURFACE,
                       mec=plot_style.INK, ms=5) for m in ("o", "s")]
    labels = [r.label for r in runs] + ["best at W = 1"]
    if weight != 1:
        labels.append(f"best at W = {weight:g}")
    fig.legend(handles[:len(labels)], labels, loc="outside upper center",
               ncol=len(labels), handlelength=1.6)
    return fig, out


def fig_cross_section(runs):
    """Plot flooded-road profiles against distance, runs overlaid.

    Panels: median change (dB), AUC of flooded vs control roads and the
    share flagged by the best map (control roads as thin lines).

    Parameters
    ----------
    runs : list of finished_runs.FinishedRun
        Runs.

    Returns
    -------
    tuple or None
        ``(fig, table)``, or None if a run lacks figure 12.
    """
    import matplotlib.pyplot as plt
    tables = _tables_or_none(runs, "fig12_road_cross_section")
    if tables is None:
        return None
    spec = [("change_db_median", "Median change post − pre (dB)"),
            ("auc_flooded_vs_control", "AUC flooded vs control"),
            ("flagged_pct", "Flagged by best map (%)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharex=True,
                             layout="constrained")
    out = []
    for ax, (key, ylabel) in zip(axes, spec):
        for ri, run in enumerate(runs):
            color = RUN_COLORS[ri % 3]
            rows = [r for r in tables[run.label] if r["group"] == "flooded"]
            x, y = [r["distance_m"] for r in rows], [r[key] for r in rows]
            ax.plot(x, y, color=color, lw=1.4)
            out += [dict(run=run.label, quantity=key, distance_m=a, value=b)
                    for a, b in zip(x, y)]
            if key == "flagged_pct":
                # Control roads, thin.
                ctrl = [r for r in tables[run.label]
                        if r["group"] == "control"]
                ax.plot([r["distance_m"] for r in ctrl],
                        [r[key] for r in ctrl], color=color, lw=0.7,
                        alpha=0.6)
        ax.axhline(0.5 if key.startswith("auc") else 0,
                   color=plot_style.AXIS, lw=0.7, zorder=1)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Distance from centerline (m)")
    axes[2].set_title("thin: control roads", color=plot_style.MUTED,
                      fontsize=6, loc="right")
    finished_runs.add_run_legend(fig, runs)
    return fig, out


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def compare_runs(overlap_dirs, labels=None, out_dir="results/run_comparison",
                 weight=2.5, formats=("pdf", "png")):
    """Write the comparison figures and summary table.

    Parameters
    ----------
    overlap_dirs : list of str
        Overlap folders of the runs (2-3).
    labels : list of str, optional
        Run labels (default: the run folder names).
    out_dir : str, default "results/run_comparison"
        Output folder.
    weight : float, default 2.5
        Second false-alarm weight W to compare (besides 1).
    formats : tuple of str
        Figure formats.

    Returns
    -------
    dict
        Output name -> list of written paths.

    Raises
    ------
    ValueError
        If fewer than two runs, or not one label per run, are given.
    """
    # Files only, no display needed.
    import matplotlib
    matplotlib.use("Agg")
    if len(overlap_dirs) < 2:
        raise ValueError("give at least two overlap folders to compare")
    if len(overlap_dirs) > 3:
        LOG.warning("more than three runs: colors repeat; compare at most "
                    "three at a time for clear figures")
    labels = labels or [Path(d).parent.name for d in overlap_dirs]
    if len(labels) != len(overlap_dirs):
        raise ValueError("give one label per run")
    runs = [finished_runs.FinishedRun(d, lab)
            for d, lab in zip(overlap_dirs, labels)]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_style.apply_plot_style()
    written = {}
    rows = summarize_runs(runs, weight)
    plot_style.write_table_csv(out_dir / "cmp_summary.csv", rows)
    written["cmp_summary"] = [str(out_dir / "cmp_summary.csv")]
    for r in rows:
        LOG.info("%s (%s m grid, %s maps): combined W=1 %s hit %.1f%% FA "
                 "%.1f%% TSS %.1f", r["run"], r["grid_m"], r["n_maps"],
                 r.get("combined_W1_map", "?"),
                 r.get("combined_W1_hit_pct", np.nan),
                 r.get("combined_W1_false_alarm_pct", np.nan),
                 r.get("combined_W1_TSS", np.nan))
    figures = (("cmp1_profiles", fig_profiles(runs)),
               ("cmp2_separability", fig_separability(runs)),
               ("cmp3_tradeoff", fig_tradeoff(runs, weight)),
               ("cmp4_road_cross_section", fig_cross_section(runs)))
    for name, result in figures:
        if result is None:
            continue
        fig, table = result
        written[name] = plot_style.save_figure(fig, out_dir, name, formats)
        plot_style.write_table_csv(out_dir / f"{name}.csv", table)
        LOG.info("wrote %s", name)
    return written


def main(argv=None):
    """Compare finished runs from the command line.

    Parameters
    ----------
    argv : list of str, optional
        Arguments (default: ``sys.argv[1:]``).

    Returns
    -------
    int
        Exit code 0.
    """
    ap = argparse.ArgumentParser(
        description="Compare finished runs figure by figure (e.g. grid "
                    "resolutions)")
    ap.add_argument("overlap_dirs", nargs="+",
                    help="overlap folders of the runs (2-3)")
    ap.add_argument("--labels", nargs="+",
                    help="run labels (default: run folder names)")
    ap.add_argument("-o", "--out", default="results/run_comparison",
                    help="output folder")
    ap.add_argument("-w", "--weight", type=float, default=2.5,
                    help="second false-alarm weight to compare (default "
                         "2.5)")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"],
                    help="figure formats (default pdf png)")
    a = ap.parse_args(argv)
    run_logging.configure_console_logging()
    compare_runs(a.overlap_dirs, a.labels, a.out, a.weight,
                 tuple(a.formats))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
