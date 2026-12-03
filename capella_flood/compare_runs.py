"""Compare finished runs (e.g. 1 m vs 0.5 m grids) figure by figure.

Each run must have been scored with :mod:`capella_flood.overlap` and have its
figures made with :mod:`capella_flood.sensitivity`, :mod:`capella_flood.diagnostics`
and :mod:`capella_flood.landcover`; this module only reads their tables::

    python -m capella_flood.compare_runs \\
        results/sept2025_decNoFlood/overlap results/sept2025_decNoFlood_0.5mRes/overlap \\
        --labels "1 m" "0.5 m" -o results/resolution_comparison

Outputs (PDF + PNG, each with its data as CSV)
----------------------------------------------
``cmp_summary.csv``
    One row per run: grid spacing, number of maps, best map at W = 1 and at
    ``--weight`` per ranking (hit, false alarm, TSS), separability (AUC) of the
    raw and best-smoothed index, size at 50 % detection, ranking stability and
    the land cover of unreported flood.
``cmp1_profiles``
    Best score with each value of r, k and minimum area fixed (figure 2 of
    each run), per layer.
``cmp2_separability``
    AUC of reported-flood vs background pixels against the focal radius
    (figure 7 of each run).
``cmp3_tradeoff``
    Hit / false-alarm Pareto fronts per layer, with the best map at W = 1 and
    at ``--weight`` marked.
``cmp4_road_cross_section``
    Median change, AUC and flagged share against distance from the road
    centerline for the reported flooded roads (figure 12 of each run).
"""

from __future__ import annotations  # postpone annotation evaluation

import argparse  # command-line interface
import csv  # tables
import json  # run summaries
import logging  # progress messages
from pathlib import Path  # filesystem paths

import numpy as np  # array maths

from . import sensitivity, workflow  # plotting style and helpers, logging

LOG = logging.getLogger("capella_flood.compare_runs")  # explicit: __name__ is "__main__" under python -m
RUN_COLORS = sensitivity.LAYER_COLORS  # categorical slots 1-3 (validated for all pairs)


def _read(path):
    """Rows of a CSV (numbers as floats), or None if the file is absent."""
    p = Path(path)
    if not p.exists():
        return None
    out = []
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            d = {}
            for k, v in r.items():
                try:
                    d[k] = float(v)
                except (TypeError, ValueError):
                    d[k] = v
            out.append(d)
    return out


class Run:
    """Tables of one finished run."""

    def __init__(self, overlap_dir, label):
        self.dir = Path(overlap_dir)
        self.label = label
        self.fig = self.dir / "figures"
        settings = json.loads((self.dir / "overlap_summary.json").read_text())["settings"]
        self.names = settings["names"]
        self.prefix_all = "all" if settings.get("combine", "union") == "union" else "mean"
        sweep = self.dir.parent / "summary.json"
        info = json.loads(sweep.read_text()) if sweep.exists() else {}
        self.resolution = (info.get("grid") or {}).get("pixel_size_m", [np.nan])[0]
        self.n_maps = info.get("n_combinations")

    def table(self, name):
        """A figure table of this run (None if missing)."""
        return _read(self.fig / f"{name}.csv")

    def front(self, ranking):
        """Pareto front table of a ranking (``combined`` or a layer name)."""
        return _read(self.dir / f"front_{ranking}.csv")

    def prefix(self, ranking):
        """Column prefix of a ranking."""
        return self.prefix_all if ranking == "combined" else ranking


def _missing(run, name):
    LOG.warning("%s: %s.csv not found; run the figure scripts on this run first", run.label, name)


def _best_at(front, prefix, w):
    """Front row that wins at weight ``w`` (its weight range contains w)."""
    rows = [r for r in front if isinstance(r.get("weight_min"), float) and np.isfinite(r["weight_min"])]
    for r in rows:
        hi = r["weight_max"] if isinstance(r["weight_max"], float) else float("inf")
        if r["weight_min"] <= w <= hi:
            return r
    return None


# --------------------------------------------------------------------------
# Summary table
# --------------------------------------------------------------------------
def summary(runs, weight):
    """One row per run with the headline numbers."""
    out = []
    for run in runs:
        row = dict(run=run.label, grid_m=run.resolution, n_maps=run.n_maps)
        for ranking in ["combined"] + run.names:
            front, p = run.front(ranking), run.prefix(ranking)
            if not front:
                continue
            for w in dict.fromkeys((1.0, weight)):
                b = _best_at(front, p, w)
                if b:
                    tag = f"{'combined' if ranking == 'combined' else ranking}_W{w:g}"
                    row[f"{tag}_map"] = b["map_file"]
                    row[f"{tag}_hit_pct"] = b[f"{p}_hit_pct"]
                    row[f"{tag}_false_alarm_pct"] = b[f"{p}_false_alarm_pct"]
                    row[f"{tag}_TSS"] = b[f"{p}_hit_pct"] - b[f"{p}_false_alarm_pct"]
        sep = run.table("fig7_separability")
        if sep:
            for r in sep:
                if r["panel"].startswith("NDFI, unsmoothed"):
                    row[f"auc_raw_{r['cls']}"] = r["auc_vs_background"]
            curves = {}
            for r in sep:
                if r["panel"] == "AUC vs radius":
                    curves.setdefault(r["cls"], []).append((r["auc_vs_background"], r["radius_m"]))
            for cls, v in curves.items():
                a, rr = max(v)
                row[f"auc_max_{cls}"], row[f"auc_max_radius_{cls}"] = a, rr
        size = run.table("fig8_detection_vs_size")
        if size:
            fit = next((r for r in size if r["layer"] == "fit"), None)
            if fit:
                row["detection_50pct_area_m2"] = fit["area_m2"]
                row["detection_fit"] = fit["detected_share"]
        stab = run.table("fig9_ranking_stability")
        if stab:
            first = next((r for r in stab if r.get("rank_full") == 1.0), None)
            if first:
                row["best_map_resample_win_pct"] = 100 * first["win_share"]
        lc = run.table("fig11_unreported_flood_landcover")
        if lc:
            rs = [r for r in lc if r["W"] == 1.0 and r["where"] == "unreported" and r["region"] == "Evaluation area"]
            row["unreported_flood_km2_eval_W1"] = sum(r["flood_km2"] for r in rs)
            for r in rs:
                if r["category"].startswith("Marsh"):
                    row["unreported_marsh_share_pct"] = r["share_pct"]
        out.append(row)
    return out


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _run_legend(fig, runs, y=None):
    """One legend row naming the runs."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=RUN_COLORS[i % 3], lw=1.6) for i in range(len(runs))]
    kw = dict(loc="outside upper center") if y is None else dict(loc="lower center", bbox_to_anchor=(0.5, y))
    fig.legend(handles, [r.label for r in runs], ncol=len(runs), handlelength=1.8, **kw)


def fig_profiles(runs):
    """Best score with each parameter value fixed, per layer, runs overlaid."""
    import matplotlib.pyplot as plt
    tables = {r.label: r.table("fig2_profiles") for r in runs}
    if not all(tables.values()):
        for r in runs:
            if not tables[r.label]:
                _missing(r, "fig2_profiles")
        return None
    layers = list(dict.fromkeys(row["layer"] for row in tables[runs[0].label]))
    fig, axes = plt.subplots(len(layers), 3, figsize=(7.2, 1.0 + 1.9 * len(layers)), sharex="col", squeeze=False,
                             layout="constrained")
    out = []
    for li, layer in enumerate(layers):
        for ci, param in enumerate(sensitivity.PRIMARY):
            ax = axes[li, ci]
            for ri, run in enumerate(runs):
                rows = [r for r in tables[run.label] if r["layer"] == layer and r["parameter"] == param]
                x, y = [r["value"] for r in rows], [r["score"] for r in rows]
                ax.plot(x, y, color=RUN_COLORS[ri % 3], lw=1.4, marker="o", ms=2.4)
                out += [dict(run=run.label, layer=layer, parameter=param, value=a, best_score=b) for a, b in zip(x, y)]
            if param == "min_area_m2":
                ax.set_xscale("log")
                vals = sorted({r["value"] for r in tables[runs[0].label] if r["parameter"] == param})
                ax.set_xticks(vals, [f"{v:g}" for v in vals])
                ax.minorticks_off()
            if ci == 0:
                ax.set_ylabel(f"{layer}\nbest TSS (%)")
            if li == len(layers) - 1:
                ax.set_xlabel(sensitivity.LABELS[param])
    _run_legend(fig, runs)
    return fig, out


def fig_separability(runs):
    """AUC against focal radius for each observation layer, runs overlaid."""
    import matplotlib.pyplot as plt
    tables = {r.label: r.table("fig7_separability") for r in runs}
    if not all(tables.values()):
        for r in runs:
            if not tables[r.label]:
                _missing(r, "fig7_separability")
        return None
    classes = list(dict.fromkeys(r["cls"] for r in tables[runs[0].label] if r["panel"] == "AUC vs radius"))
    fig, axes = plt.subplots(1, len(classes), figsize=(7.2, 2.6), sharey=True, squeeze=False, layout="constrained")
    out = []
    for ci, cls in enumerate(classes):
        ax = axes[0, ci]
        for ri, run in enumerate(runs):
            rows = [r for r in tables[run.label] if r["panel"] == "AUC vs radius" and r["cls"] == cls]
            raw = next((r["auc_vs_background"] for r in tables[run.label]
                        if r["panel"].startswith("NDFI, unsmoothed") and r["cls"] == cls), np.nan)
            x, y = [r["radius_m"] for r in rows], [r["auc_vs_background"] for r in rows]
            ax.plot(x, y, color=RUN_COLORS[ri % 3], lw=1.4, marker="o", ms=2.4)
            ax.plot([0], [raw], marker="D", ms=4, color=RUN_COLORS[ri % 3], clip_on=False)  # unsmoothed index
            out += [dict(run=run.label, cls=cls, radius_m=a, auc=b) for a, b in zip(x, y)]
            out.append(dict(run=run.label, cls=cls, radius_m=0.0, auc=raw))
        ax.axhline(0.5, color=sensitivity.AXIS, lw=0.7, zorder=1)
        ax.set_title(cls, color=sensitivity.INK, loc="left")
        ax.set_xlabel("Focal radius r (m); diamond at 0 = unsmoothed")
        if ci == 0:
            ax.set_ylabel("AUC vs background land")
    _run_legend(fig, runs)
    return fig, out


def fig_tradeoff(runs, weight):
    """Hit / false-alarm Pareto fronts per layer, runs overlaid, with the W = 1 and W = weight choices marked."""
    import matplotlib.pyplot as plt
    rankings = runs[0].names + ["combined"]
    fig, axes = plt.subplots(1, len(rankings), figsize=(7.2, 2.9), sharey=True, squeeze=False, layout="constrained")
    out = []
    for ci, ranking in enumerate(rankings):
        ax = axes[0, ci]
        for ri, run in enumerate(runs):
            front, p = run.front(ranking), run.prefix(ranking)
            if not front:
                _missing(run, f"front_{ranking}")
                continue
            color = RUN_COLORS[ri % 3]
            ax.plot([r[f"{p}_false_alarm_pct"] for r in front], [r[f"{p}_hit_pct"] for r in front], color=color, lw=1.2)
            for w, marker in dict.fromkeys(((1.0, "o"), (weight, "s"))):
                b = _best_at(front, p, w)
                if b:
                    ax.plot(b[f"{p}_false_alarm_pct"], b[f"{p}_hit_pct"], marker=marker, ms=5.5, mfc=sensitivity.SURFACE,
                            mec=color, mew=1.3, zorder=5)
                    out.append(dict(run=run.label, ranking=ranking, W=w, map_file=b["map_file"],
                                    hit_pct=b[f"{p}_hit_pct"], false_alarm_pct=b[f"{p}_false_alarm_pct"]))
        ax.plot([0, 100], [0, 100], color=sensitivity.AXIS, lw=0.7, zorder=1)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 102)
        ax.set_aspect("equal")
        ax.set_title(ranking.replace("_", " ").replace("combined", "Combined"), color=sensitivity.INK, loc="left")
        ax.set_xlabel("False-alarm rate (%)")
        if ci == 0:
            ax.set_ylabel("Hit rate (%)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=RUN_COLORS[i % 3], lw=1.6) for i in range(len(runs))]
    handles += [Line2D([], [], ls="", marker="o", mfc=sensitivity.SURFACE, mec=sensitivity.INK, ms=5),
                Line2D([], [], ls="", marker="s", mfc=sensitivity.SURFACE, mec=sensitivity.INK, ms=5)]
    labels = [r.label for r in runs] + ["best at W = 1"] + ([f"best at W = {weight:g}"] if weight != 1 else [])
    fig.legend(handles[:len(labels)], labels, loc="outside upper center", ncol=len(labels), handlelength=1.6)
    return fig, out


def fig_cross_section(runs):
    """Flooded-road profiles (change, AUC, flagged share) against distance, runs overlaid."""
    import matplotlib.pyplot as plt
    tables = {r.label: r.table("fig12_road_cross_section") for r in runs}
    if not all(tables.values()):
        for r in runs:
            if not tables[r.label]:
                _missing(r, "fig12_road_cross_section")
        return None
    spec = [("change_db_median", "Median change post − pre (dB)"), ("auc_flooded_vs_control", "AUC flooded vs control"),
            ("flagged_pct", "Flagged by best map (%)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharex=True, layout="constrained")
    out = []
    for ax, (key, ylabel) in zip(axes, spec):
        for ri, run in enumerate(runs):
            rows = [r for r in tables[run.label] if r["group"] == "flooded"]
            x, y = [r["distance_m"] for r in rows], [r[key] for r in rows]
            ax.plot(x, y, color=RUN_COLORS[ri % 3], lw=1.4)
            out += [dict(run=run.label, quantity=key, distance_m=a, value=b) for a, b in zip(x, y)]
            if key == "flagged_pct":  # control roads, thin
                ctrl = [r for r in tables[run.label] if r["group"] == "control"]
                ax.plot([r["distance_m"] for r in ctrl], [r[key] for r in ctrl], color=RUN_COLORS[ri % 3], lw=0.7,
                        alpha=0.6)
        ax.axhline(0.5 if key.startswith("auc") else 0, color=sensitivity.AXIS, lw=0.7, zorder=1)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Distance from centerline (m)")
    axes[2].set_title("thin: control roads", color=sensitivity.MUTED, fontsize=6, loc="right")
    _run_legend(fig, runs)
    return fig, out


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def compare(overlap_dirs, labels=None, out_dir="results/run_comparison", weight=2.5, formats=("pdf", "png")):
    """Write the comparison figures and summary table; returns the written paths."""
    import matplotlib
    matplotlib.use("Agg")
    if len(overlap_dirs) < 2:
        raise ValueError("give at least two overlap folders to compare")
    if len(overlap_dirs) > 3:
        LOG.warning("more than three runs: colours repeat; compare at most three at a time for clear figures")
    labels = labels or [Path(d).parent.name for d in overlap_dirs]
    if len(labels) != len(overlap_dirs):
        raise ValueError("give one label per run")
    runs = [Run(d, lab) for d, lab in zip(overlap_dirs, labels)]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sensitivity._style()
    written = {}
    rows = summary(runs, weight)
    sensitivity._write_table(out_dir / "cmp_summary.csv", rows)
    written["cmp_summary"] = [str(out_dir / "cmp_summary.csv")]
    for r in rows:
        LOG.info("%s (%s m grid, %s maps): combined W=1 %s hit %.1f%% FA %.1f%% TSS %.1f", r["run"], r["grid_m"],
                 r["n_maps"], r.get("combined_W1_map", "?"), r.get("combined_W1_hit_pct", np.nan),
                 r.get("combined_W1_false_alarm_pct", np.nan), r.get("combined_W1_TSS", np.nan))
    for name, result in (("cmp1_profiles", fig_profiles(runs)), ("cmp2_separability", fig_separability(runs)),
                         ("cmp3_tradeoff", fig_tradeoff(runs, weight)),
                         ("cmp4_road_cross_section", fig_cross_section(runs))):
        if result is None:
            continue
        fig, table = result
        written[name] = sensitivity._save(fig, out_dir, name, formats)
        sensitivity._write_table(out_dir / f"{name}.csv", table)
        LOG.info("wrote %s", name)
    return written


def main(argv=None):
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Compare finished runs figure by figure (e.g. grid resolutions)")
    ap.add_argument("overlap_dirs", nargs="+", help="overlap folders of the runs (2-3)")
    ap.add_argument("--labels", nargs="+", help="run labels (default: run folder names)")
    ap.add_argument("-o", "--out", default="results/run_comparison", help="output folder")
    ap.add_argument("-w", "--weight", type=float, default=2.5, help="second false-alarm weight to compare (default 2.5)")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"], help="figure formats (default pdf png)")
    a = ap.parse_args(argv)
    workflow.configure_console_logging()
    compare(a.overlap_dirs, a.labels, a.out, a.weight, tuple(a.formats))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
