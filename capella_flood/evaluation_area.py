"""How much do the rankings depend on the evaluation area (the "background")?

The reported polygons only show where flooding *was* seen; the land around them
is a background of unknown status. The background flagging rate (and with it
TSS and the weighted score) therefore depends on which land is used as
background. This module re-scores finished runs with several evaluation areas
and compares the outcome::

    python -m capella_flood.evaluation_area results/run_1m results/run_05m \\
        --labels "1 m" "0.5 m" --shapefiles data/road_flooding data/yard_flooding \\
        --variants bbox:50 bbox:100 bbox:250 scene -o results/evaluation_area_comparison

Variants: ``bbox:<m>`` = bounding box of all polygons plus ``<m>`` metres;
``buffer:<m>`` = only pixels within ``<m>`` metres of a polygon; ``scene`` =
the whole map. Each run is scored once per variant into
``<run>/overlap_<variant>`` (an existing ``<run>/overlap`` with the same
settings is reused instead).

Outputs
-------
``area_summary.csv``
    Per run, variant, ranking and weight W: the best map and its parameters,
    hit rate, background flagging rate and score, the evaluation-area size,
    and how the ranking of all maps compares with the reference variant
    (Spearman rank correlation of the scores, overlap of the top 20).
``area_sensitivity_W<w>`` (PDF + PNG)
    The best map's score, hit rate, background flagging rate and parameters
    against the evaluation area, one line per run, one column per ranking.
"""

from __future__ import annotations  # postpone annotation evaluation

import argparse  # command-line interface
import json  # overlap settings
import logging  # progress messages
from pathlib import Path  # filesystem paths

import numpy as np  # array maths
from scipy import stats  # rank correlation

from . import compare_runs, consensus, overlap, raster, sensitivity, workflow  # scoring and plotting helpers

LOG = logging.getLogger("capella_flood.evaluation_area")  # explicit: __name__ is "__main__" under python -m


def parse_variant(text):
    """``"bbox:100"`` -> ``("bbox", 100.0)``; ``"scene"`` -> ``("scene", 0.0)``."""
    kind, _, metres = text.partition(":")
    if kind not in overlap.AREAS:
        raise ValueError(f"variant {text!r}: area must be one of {overlap.AREAS}")
    if kind != "scene" and not metres:
        raise ValueError(f"variant {text!r}: give the buffer in metres, e.g. {kind}:100")
    return kind, float(metres or 0)


def variant_label(kind, metres):
    """Human label, e.g. ``bbox + 100 m`` or ``whole scene``."""
    if kind == "scene":
        return "whole scene"
    return f"bbox + {metres:g} m" if kind == "bbox" else f"within {metres:g} m"


def _folder(run_dir, kind, metres):
    """Overlap folder of a variant; the run's existing ``overlap`` folder when its settings match."""
    base = Path(run_dir) / "overlap"
    summary = base / "overlap_summary.json"
    if summary.exists():
        s = json.loads(summary.read_text())["settings"]
        if s.get("area") == kind and (kind == "scene" or float(s.get("buffer_m", -1)) == metres) \
                and float(s.get("false_alarm_weight", 1)) == 1:
            return base
    return Path(run_dir) / f"overlap_{kind}{'' if kind == 'scene' else f'{metres:g}'}"


def score_variants(run_dirs, shapefiles, variants, jobs=4, force=False):
    """Run the overlap step for every run and variant that is not scored yet; returns {(run, variant): folder}."""
    out = {}
    for run in run_dirs:
        for v in variants:
            kind, metres = parse_variant(v)
            folder = _folder(run, kind, metres)
            if (folder / "overlap_all.csv").exists() and not force:
                LOG.info("%s, %s: using %s", Path(run).name, variant_label(kind, metres), folder)
            else:
                LOG.info("%s, %s: scoring into %s", Path(run).name, variant_label(kind, metres), folder)
                overlap.compare([str(run)], shapefiles, out_dir=folder, area=kind, buffer_m=metres or 100.0,
                                jobs=jobs)
            out[(str(run), v)] = folder
    return out


def _area_km2(folder):
    """Size of the evaluation area from ``observations.tif`` (code > 0)."""
    obs = raster.read_raster(folder / "observations.tif")
    return float(np.count_nonzero(obs.data > 0) * abs(obs.transform[1] * obs.transform[5]) / 1e6)


def summarize(run_dirs, labels, variants, folders, weights=(1.0, 2.5), reference="bbox:100"):
    """Rows of ``area_summary.csv`` (see the module docstring)."""
    rows = []
    for run, label in zip(run_dirs, labels):
        ref_folder = folders.get((str(run), reference)) if reference in variants else None
        ref_rows = consensus.load_rows(ref_folder) if ref_folder else None
        for v in variants:
            folder = folders[(str(run), v)]
            kind, metres = parse_variant(v)
            area = _area_km2(folder)
            rr = compare_runs.Run(folder, label)
            all_rows = consensus.load_rows(folder)
            for ranking in ["combined"] + rr.names:
                p = rr.prefix(ranking)
                front = rr.front(ranking)
                corr = top_overlap = np.nan
                if ref_rows is not None:  # how the whole ranking moves relative to the reference area
                    score = {r["map_file"]: r[f"{p}_hit_pct"] - r[f"{p}_false_alarm_pct"] for r in all_rows}
                    ref = {r["map_file"]: r[f"{p}_hit_pct"] - r[f"{p}_false_alarm_pct"] for r in ref_rows}
                    common = sorted(set(score) & set(ref))
                    corr = float(stats.spearmanr([score[m] for m in common], [ref[m] for m in common])[0])
                    top = lambda d: set(sorted(d, key=lambda m: -d[m])[:20])
                    top_overlap = len(top(score) & top(ref)) / 20
                for w in weights:
                    b = compare_runs._best_at(front, p, w) if front else None
                    if b is None:
                        continue
                    hit, fa = b[f"{p}_hit_pct"], b[f"{p}_false_alarm_pct"]
                    rows.append(dict(run=label, variant=v, area=variant_label(kind, metres), eval_area_km2=area,
                                     ranking=ranking, W=w, map_file=b["map_file"], focal_radius_m=b["focal_radius_m"],
                                     k=b["k"], min_area_m2=b["min_area_m2"], hit_pct=hit, background_flagged_pct=fa,
                                     TSS=hit - fa, score=hit - w * fa,
                                     spearman_vs_reference=corr, top20_overlap_vs_reference=top_overlap))
    return rows


def fig_area(rows, labels, variants, weight, sweep_values=None):
    """Best map's score, rates and parameters against the evaluation area, one line per run.

    Axes span the full swept ranges (and 0-100 % for rates) so that small differences are
    shown at their true size.
    """
    import matplotlib.pyplot as plt
    sweep_values = sweep_values or {}
    sel = [r for r in rows if r["W"] == weight]
    rankings = list(dict.fromkeys(r["ranking"] for r in sel))
    spec = [("score", "TSS" if weight == 1 else f"Score (hit − {weight:g} × background)"), ("hit_pct", "Hit rate (%)"),
            ("background_flagged_pct", "Background flagged (%)"), ("focal_radius_m", "r (m)"), ("k", "k"),
            ("min_area_m2", "Min. area (m²)")]
    fig, axes = plt.subplots(len(spec), len(rankings), figsize=(7.2, 1.25 * len(spec) + 0.6), sharex=True,
                             squeeze=False, layout="constrained")
    x = np.arange(len(variants))
    for ci, ranking in enumerate(rankings):
        for ri, (key, ylabel) in enumerate(spec):
            ax = axes[ri, ci]
            for li, label in enumerate(labels):
                ys = []
                for v in variants:
                    r = next((r for r in sel if r["run"] == label and r["variant"] == v and r["ranking"] == ranking), None)
                    ys.append(r[key] if r else np.nan)
                ax.plot(x, ys, color=compare_runs.RUN_COLORS[li % 3], lw=1.4, marker="o", ms=3.2)
            if key == "min_area_m2":  # full swept ranges, so small differences are not magnified
                ax.set_yscale("log")
                ax.minorticks_off()
                vals = sweep_values.get(key) or sorted({r[key] for r in sel})
                ax.set_yticks(vals, [f"{v:g}" for v in vals])
                ax.set_ylim(min(vals) / 1.3, max(vals) * 1.3)
            elif key in ("focal_radius_m", "k") and len(sweep_values.get(key) or []) > 1:
                lo, hi = min(sweep_values[key]), max(sweep_values[key])
                pad = 0.05 * (hi - lo)
                ax.set_ylim(lo - pad, hi + pad)
            else:  # scores and rates in percent
                ax.set_ylim(min(0, min(np.nanmin([r[key] for r in sel]), 0)) - 2, 102)
            if ci == 0:
                ax.set_ylabel(ylabel)
            if ri == 0:
                ax.set_title(ranking.replace("_", " ").replace("combined", "Combined"), color=sensitivity.INK,
                             loc="left")
        axes[-1, ci].set_xticks(x, [variant_label(*parse_variant(v)).replace(" + ", "\n+ ") for v in variants],
                                fontsize=6)
    compare_runs._run_legend(fig, [type("R", (), {"label": lab}) for lab in labels])
    return fig


def run(run_dirs, shapefiles, labels=None, variants=("bbox:50", "bbox:100", "bbox:250", "scene"),
        out_dir="results/evaluation_area_comparison", weights=(1.0, 2.5), jobs=4, force=False,
        formats=("pdf", "png")):
    """Score every run with every evaluation area, then write the summary table and figures."""
    import matplotlib
    matplotlib.use("Agg")
    labels = labels or [Path(r).name for r in run_dirs]
    if len(labels) != len(run_dirs):
        raise ValueError("give one label per run")
    variants = list(variants)
    for v in variants:
        parse_variant(v)  # validate before any scoring
    folders = score_variants(run_dirs, shapefiles, variants, jobs, force)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = summarize(run_dirs, labels, variants, folders, weights,
                     reference="bbox:100" if "bbox:100" in variants else variants[0])
    sensitivity._write_table(out_dir / "area_summary.csv", rows)
    sensitivity._style()
    swept = {}  # swept parameter values of the first run (for the figure axes)
    sweep_csv = Path(run_dirs[0]) / "sweep_results.csv"
    if sweep_csv.exists():
        tab = compare_runs._read(sweep_csv)
        swept = {k: sorted({float(r[k]) for r in tab}) for k in ("focal_radius_m", "k", "min_area_m2")}
    written = {"area_summary": [str(out_dir / "area_summary.csv")]}
    for w in weights:
        name = f"area_sensitivity_W{w:g}"
        written[name] = sensitivity._save(fig_area(rows, labels, variants, w, swept), out_dir, name, formats)
    for r in rows:
        if r["ranking"] == "combined":
            LOG.info("%-6s %-14s W=%-4g best %-34s hit %5.1f%% background %5.1f%% score %5.1f | rank corr. %.2f, "
                     "top-20 overlap %.0f%%", r["run"], r["area"], r["W"], r["map_file"], r["hit_pct"],
                     r["background_flagged_pct"], r["score"], r["spearman_vs_reference"],
                     100 * r["top20_overlap_vs_reference"])
    return written


def main(argv=None):
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Rankings under different evaluation areas, for one or more runs")
    ap.add_argument("runs", nargs="+", help="sweep output folders (with maps/)")
    ap.add_argument("-s", "--shapefiles", nargs="+", required=True, help="observation shapefiles")
    ap.add_argument("--labels", nargs="+", help="run labels (default: folder names)")
    ap.add_argument("--variants", nargs="+", default=["bbox:50", "bbox:100", "bbox:250", "scene"],
                    help="evaluation areas: bbox:<m>, buffer:<m>, scene (default: bbox:50 bbox:100 bbox:250 scene)")
    ap.add_argument("--weights", type=float, nargs="+", default=[1.0, 2.5], help="weights W to compare (default 1 2.5)")
    ap.add_argument("-o", "--out", default="results/evaluation_area_comparison", help="output folder")
    ap.add_argument("-j", "--jobs", type=int, default=4, help="maps scored in parallel (default 4)")
    ap.add_argument("--force", action="store_true", help="re-score variants that already exist")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"], help="figure formats (default pdf png)")
    a = ap.parse_args(argv)
    workflow.configure_console_logging()
    run(a.runs, a.shapefiles, a.labels, a.variants, a.out, tuple(a.weights), a.jobs, a.force, tuple(a.formats))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
