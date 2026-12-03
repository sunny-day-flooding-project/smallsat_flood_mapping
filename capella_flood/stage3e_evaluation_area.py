r"""Stage 3e: how much do the rankings depend on the evaluation area?

Where this fits
---------------
Run after stage 1 (it calls stage 2 itself). The reported polygons only
show where flooding *was* seen; the land around them is a background of
unknown status. The background flagging rate (and with it TSS and the
weighted score) therefore depends on which land is used as background.
This program re-scores finished runs with several evaluation areas and
compares the outcome::

    python -m capella_flood.stage3e_evaluation_area \
        results/run_1m results/run_05m --labels "1 m" "0.5 m" \
        --shapefiles data/road_flooding data/yard_flooding \
        --variants bbox:50 bbox:100 bbox:250 scene \
        -o results/evaluation_area_comparison

Variants: ``bbox:<m>`` = bounding box of all polygons plus ``<m>``
meters; ``buffer:<m>`` = only pixels within ``<m>`` meters of a polygon;
``scene`` = the whole map. Each run is scored once per variant into
``<run>/overlap_<variant>`` (an existing ``<run>/overlap`` with the same
settings is reused instead).

Outputs
-------
``area_summary.csv``
    Per run, variant, ranking and weight W: the best map and its
    parameters, hit rate, background flagging rate and score, the
    evaluation-area size, and how the ranking of all maps compares with
    the reference variant (Spearman rank correlation of the scores,
    overlap of the top 20).
``area_sensitivity_W<w>`` (PDF + PNG)
    The best map's score, hit rate, background flagging rate and
    parameters against the evaluation area, one line per run, one column
    per ranking.
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Command-line interface.
import argparse
# Overlap settings.
import json
# Progress messages.
import logging
# Filesystem paths.
from pathlib import Path
# A label-only stand-in for a run in the legend.
from types import SimpleNamespace

# Array math.
import numpy as np
# Rank correlation.
from scipy import stats

# Stage 2, run once per evaluation area.
from . import stage2_score_maps
# Building blocks used here (see capella_flood/core).
from .core import (finished_runs, geotiff_io, observation_scoring,
                   plot_style, run_logging, scored_maps)


# Explicit logger name: __name__ is "__main__" under "python -m".
LOG = logging.getLogger("capella_flood.stage3e_evaluation_area")


def parse_variant(text):
    """Parse an evaluation-area variant.

    Parameters
    ----------
    text : str
        ``"<area>:<m>"`` or ``"scene"``, e.g. ``"bbox:100"``.

    Returns
    -------
    tuple
        ``(area, meters)``, e.g. ``("bbox", 100.0)`` or
        ``("scene", 0.0)``.

    Raises
    ------
    ValueError
        If the area is unknown or a buffer is missing.
    """
    kind, _, meters = text.partition(":")
    if kind not in observation_scoring.AREAS:
        raise ValueError(f"variant {text!r}: area must be one of "
                         f"{observation_scoring.AREAS}")
    if kind != "scene" and not meters:
        raise ValueError(f"variant {text!r}: give the buffer in meters, "
                         f"e.g. {kind}:100")
    return kind, float(meters or 0)


def variant_label(kind, meters):
    """Return a readable label of a variant.

    Parameters
    ----------
    kind : str
        Area mode (``bbox``, ``buffer`` or ``scene``).
    meters : float
        Buffer (m).

    Returns
    -------
    str
        E.g. ``"bbox + 100 m"``, ``"within 50 m"`` or ``"whole scene"``.
    """
    if kind == "scene":
        return "whole scene"
    if kind == "bbox":
        return f"bbox + {meters:g} m"
    return f"within {meters:g} m"


def _variant_folder(run_dir, kind, meters):
    """Return the overlap folder of a variant.

    Parameters
    ----------
    run_dir : str or pathlib.Path
        Sweep output folder.
    kind : str
        Area mode.
    meters : float
        Buffer (m).

    Returns
    -------
    pathlib.Path
        The run's existing ``overlap`` folder when its settings match,
        else ``overlap_<kind><meters>``.
    """
    base = Path(run_dir) / "overlap"
    summary = base / "overlap_summary.json"
    if summary.exists():
        s = json.loads(summary.read_text())["settings"]
        same_buffer = (kind == "scene"
                       or float(s.get("buffer_m", -1)) == meters)
        if (s.get("area") == kind and same_buffer
                and float(s.get("false_alarm_weight", 1)) == 1):
            return base
    suffix = "" if kind == "scene" else f"{meters:g}"
    return Path(run_dir) / f"overlap_{kind}{suffix}"


def score_variants(run_dirs, shapefiles, variants, jobs=4, force=False):
    """Run stage 2 for every run and variant that is not scored yet.

    Parameters
    ----------
    run_dirs : list of str
        Sweep output folders (with ``maps/``).
    shapefiles : list of str
        Observation shapefiles.
    variants : list of str
        Evaluation areas (see :func:`parse_variant`).
    jobs : int, default 4
        Maps scored in parallel.
    force : bool, default False
        Re-score variants that already exist.

    Returns
    -------
    dict
        ``(run, variant)`` -> overlap folder.
    """
    out = {}
    for run in run_dirs:
        for v in variants:
            kind, meters = parse_variant(v)
            folder = _variant_folder(run, kind, meters)
            label = variant_label(kind, meters)
            if (folder / "overlap_all.csv").exists() and not force:
                LOG.info("%s, %s: using %s", Path(run).name, label, folder)
            else:
                LOG.info("%s, %s: scoring into %s", Path(run).name, label,
                         folder)
                stage2_score_maps.score_and_rank_maps(
                    [str(run)], shapefiles, out_dir=folder, area=kind,
                    buffer_m=meters or 100.0, jobs=jobs)
            out[(str(run), v)] = folder
    return out


def _area_km2(folder):
    """Return the size of the evaluation area of an overlap folder.

    Parameters
    ----------
    folder : pathlib.Path
        Overlap folder (with ``observations.tif``, code > 0 = evaluated).

    Returns
    -------
    float
        Area (km²).
    """
    obs = geotiff_io.read_raster(folder / "observations.tif")
    pixel_area = abs(obs.transform[1] * obs.transform[5])
    return float(np.count_nonzero(obs.data > 0) * pixel_area / 1e6)


def _tss_by_map(rows, prefix):
    """Return TSS per map file.

    Parameters
    ----------
    rows : list of dict
        Rows of ``overlap_all.csv``.
    prefix : str
        Column prefix of the ranking.

    Returns
    -------
    dict
        Map file -> hit rate minus false-alarm rate.
    """
    return {r["map_file"]: r[f"{prefix}_hit_pct"]
            - r[f"{prefix}_false_alarm_pct"] for r in rows}


def summarize_variants(run_dirs, labels, variants, folders,
                       weights=(1.0, 2.5), reference="bbox:100"):
    """Collect the rows of ``area_summary.csv``.

    Parameters
    ----------
    run_dirs : list of str
        Sweep output folders.
    labels : list of str
        Run labels.
    variants : list of str
        Evaluation areas.
    folders : dict
        Output of :func:`score_variants`.
    weights : tuple of float
        False-alarm weights W.
    reference : str, default "bbox:100"
        Variant the rankings are compared with.

    Returns
    -------
    list of dict
        One row per run, variant, ranking and weight (see the module
        docstring).
    """
    rows = []
    for run, label in zip(run_dirs, labels):
        ref_folder = (folders.get((str(run), reference))
                      if reference in variants else None)
        ref_rows = (scored_maps.load_overlap_rows(ref_folder)
                    if ref_folder else None)
        for v in variants:
            folder = folders[(str(run), v)]
            kind, meters = parse_variant(v)
            area = _area_km2(folder)
            rr = finished_runs.FinishedRun(folder, label)
            all_rows = scored_maps.load_overlap_rows(folder)
            for ranking in ["combined"] + rr.names:
                p = rr.prefix(ranking)
                front = rr.front(ranking)
                corr = top_overlap = np.nan
                if ref_rows is not None:
                    # How the whole ranking moves relative to the
                    # reference area.
                    score = _tss_by_map(all_rows, p)
                    ref = _tss_by_map(ref_rows, p)
                    common = sorted(set(score) & set(ref))
                    corr = float(stats.spearmanr(
                        [score[m] for m in common],
                        [ref[m] for m in common])[0])

                    def top20(d):
                        """Return the 20 best maps of a score table."""
                        return set(sorted(d, key=lambda m: -d[m])[:20])

                    top_overlap = len(top20(score) & top20(ref)) / 20
                for w in weights:
                    b = (finished_runs.best_at_weight(front, w)
                         if front else None)
                    if b is None:
                        continue
                    hit, fa = b[f"{p}_hit_pct"], b[f"{p}_false_alarm_pct"]
                    rows.append(dict(
                        run=label, variant=v,
                        area=variant_label(kind, meters),
                        eval_area_km2=area, ranking=ranking, W=w,
                        map_file=b["map_file"],
                        focal_radius_m=b["focal_radius_m"], k=b["k"],
                        min_area_m2=b["min_area_m2"], hit_pct=hit,
                        background_flagged_pct=fa, TSS=hit - fa,
                        score=hit - w * fa, spearman_vs_reference=corr,
                        top20_overlap_vs_reference=top_overlap))
    return rows


def fig_area(rows, labels, variants, weight, sweep_values=None):
    """Plot the best map's scores and parameters against the area.

    One line per run, one column per ranking. Axes span the full swept
    ranges (and 0-100 % for rates) so that small differences are shown
    at their true size.

    Parameters
    ----------
    rows : list of dict
        Output of :func:`summarize_variants`.
    labels : list of str
        Run labels.
    variants : list of str
        Evaluation areas (x axis).
    weight : float
        False-alarm weight W shown.
    sweep_values : dict, optional
        Swept values of r, k and minimum area (axis ranges).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt
    sweep_values = sweep_values or {}
    sel = [r for r in rows if r["W"] == weight]
    rankings = list(dict.fromkeys(r["ranking"] for r in sel))
    score_label = ("TSS" if weight == 1
                   else f"Score (hit − {weight:g} × background)")
    spec = [("score", score_label), ("hit_pct", "Hit rate (%)"),
            ("background_flagged_pct", "Background flagged (%)"),
            ("focal_radius_m", "r (m)"), ("k", "k"),
            ("min_area_m2", "Min. area (m²)")]
    fig, axes = plt.subplots(len(spec), len(rankings),
                             figsize=(7.2, 1.25 * len(spec) + 0.6),
                             sharex=True, squeeze=False,
                             layout="constrained")
    x = np.arange(len(variants))
    for ci, ranking in enumerate(rankings):
        for ri, (key, ylabel) in enumerate(spec):
            ax = axes[ri, ci]
            for li, label in enumerate(labels):
                ys = []
                for v in variants:
                    r = next((r for r in sel if r["run"] == label
                              and r["variant"] == v
                              and r["ranking"] == ranking), None)
                    ys.append(r[key] if r else np.nan)
                ax.plot(x, ys, color=finished_runs.RUN_COLORS[li % 3],
                        lw=1.4, marker="o", ms=3.2)
            # Full swept ranges, so small differences are not magnified.
            if key == "min_area_m2":
                ax.set_yscale("log")
                ax.minorticks_off()
                vals = sweep_values.get(key) or sorted({r[key] for r in sel})
                ax.set_yticks(vals, [f"{v:g}" for v in vals])
                ax.set_ylim(min(vals) / 1.3, max(vals) * 1.3)
            elif (key in ("focal_radius_m", "k")
                  and len(sweep_values.get(key) or []) > 1):
                lo, hi = min(sweep_values[key]), max(sweep_values[key])
                pad = 0.05 * (hi - lo)
                ax.set_ylim(lo - pad, hi + pad)
            else:
                # Scores and rates in percent.
                low = min(np.nanmin([r[key] for r in sel]), 0)
                ax.set_ylim(low - 2, 102)
            if ci == 0:
                ax.set_ylabel(ylabel)
            if ri == 0:
                title = (ranking.replace("_", " ")
                         .replace("combined", "Combined"))
                ax.set_title(title, color=plot_style.INK, loc="left")
        ticks = [variant_label(*parse_variant(v)).replace(" + ", "\n+ ")
                 for v in variants]
        axes[-1, ci].set_xticks(x, ticks, fontsize=6)
    finished_runs.add_run_legend(
        fig, [SimpleNamespace(label=lab) for lab in labels])
    return fig


def compare_evaluation_areas(run_dirs, shapefiles, labels=None,
                             variants=("bbox:50", "bbox:100", "bbox:250",
                                       "scene"),
                             out_dir="results/evaluation_area_comparison",
                             weights=(1.0, 2.5), jobs=4, force=False,
                             formats=("pdf", "png")):
    """Score every run with every evaluation area; write table + figures.

    Parameters
    ----------
    run_dirs : list of str
        Sweep output folders (with ``maps/``).
    shapefiles : list of str
        Observation shapefiles.
    labels : list of str, optional
        Run labels (default: folder names).
    variants : sequence of str
        Evaluation areas (see :func:`parse_variant`).
    out_dir : str, default "results/evaluation_area_comparison"
        Output folder.
    weights : tuple of float
        False-alarm weights W to compare.
    jobs : int, default 4
        Maps scored in parallel.
    force : bool, default False
        Re-score variants that already exist.
    formats : tuple of str
        Figure formats.

    Returns
    -------
    dict
        Output name -> list of written paths.

    Raises
    ------
    ValueError
        If not one label per run is given, or a variant is invalid.
    """
    # Files only, no display needed.
    import matplotlib
    matplotlib.use("Agg")
    labels = labels or [Path(r).name for r in run_dirs]
    if len(labels) != len(run_dirs):
        raise ValueError("give one label per run")
    variants = list(variants)
    # Validate before any scoring.
    for v in variants:
        parse_variant(v)
    folders = score_variants(run_dirs, shapefiles, variants, jobs, force)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reference = "bbox:100" if "bbox:100" in variants else variants[0]
    rows = summarize_variants(run_dirs, labels, variants, folders, weights,
                              reference=reference)
    plot_style.write_table_csv(out_dir / "area_summary.csv", rows)
    plot_style.apply_plot_style()
    # Swept parameter values of the first run (for the figure axes).
    swept = {}
    sweep_csv = Path(run_dirs[0]) / "sweep_results.csv"
    if sweep_csv.exists():
        tab = finished_runs.read_numeric_csv(sweep_csv)
        swept = {k: sorted({float(r[k]) for r in tab})
                 for k in ("focal_radius_m", "k", "min_area_m2")}
    written = {"area_summary": [str(out_dir / "area_summary.csv")]}
    for w in weights:
        name = f"area_sensitivity_W{w:g}"
        fig = fig_area(rows, labels, variants, w, swept)
        written[name] = plot_style.save_figure(fig, out_dir, name, formats)
    for r in rows:
        if r["ranking"] == "combined":
            LOG.info("%-6s %-14s W=%-4g best %-34s hit %5.1f%% background "
                     "%5.1f%% score %5.1f | rank corr. %.2f, top-20 "
                     "overlap %.0f%%", r["run"], r["area"], r["W"],
                     r["map_file"], r["hit_pct"],
                     r["background_flagged_pct"], r["score"],
                     r["spearman_vs_reference"],
                     100 * r["top20_overlap_vs_reference"])
    return written


def main(argv=None):
    """Compare evaluation areas from the command line.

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
        description="Rankings under different evaluation areas, for one "
                    "or more runs")
    ap.add_argument("runs", nargs="+",
                    help="sweep output folders (with maps/)")
    ap.add_argument("-s", "--shapefiles", nargs="+", required=True,
                    help="observation shapefiles")
    ap.add_argument("--labels", nargs="+",
                    help="run labels (default: folder names)")
    ap.add_argument("--variants", nargs="+",
                    default=["bbox:50", "bbox:100", "bbox:250", "scene"],
                    help="evaluation areas: bbox:<m>, buffer:<m>, scene "
                         "(default: bbox:50 bbox:100 bbox:250 scene)")
    ap.add_argument("--weights", type=float, nargs="+", default=[1.0, 2.5],
                    help="weights W to compare (default 1 2.5)")
    ap.add_argument("-o", "--out",
                    default="results/evaluation_area_comparison",
                    help="output folder")
    ap.add_argument("-j", "--jobs", type=int, default=4,
                    help="maps scored in parallel (default 4)")
    ap.add_argument("--force", action="store_true",
                    help="re-score variants that already exist")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"],
                    help="figure formats (default pdf png)")
    a = ap.parse_args(argv)
    run_logging.configure_console_logging()
    compare_evaluation_areas(a.runs, a.shapefiles, a.labels, a.variants,
                             a.out, tuple(a.weights), a.jobs, a.force,
                             tuple(a.formats))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
