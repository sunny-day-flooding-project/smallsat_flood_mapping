r"""Stage 3c: figures 7-10, diagnostics of the observations themselves.

Where this fits
---------------
Run after stage 2 (``stage2_score_maps``). It complements stage 3a
(figures 1-6, which look at the parameters) with four figures that look
at the observations themselves::

    python -m capella_flood.stage3c_diagnostic_figures \
        results/event1/overlap
    python -m capella_flood.stage3c_diagnostic_figures \
        results/event1/overlap -w 2.5 --top 20 --weights 1 2.5 3

Figures (in ``<overlap folder>/figures``, PDF + PNG, each with its CSV)
-----------------------------------------------------------------------
7. ``fig7_separability``: distribution of the flood index (NDFI) inside
   the observed features and on all other land (the whole scene by
   default; ``background="area"`` for the evaluation area only),
   unsmoothed and after the focal mean of the best map (with its
   threshold), and the separability (AUC) for every swept radius, the
   unsmoothed index shown as r = 0. AUC is the probability that a pixel
   inside an observation has a more flood-like index than a background
   pixel (0.5 = no separation, 1 = perfect). Needs the sweep's
   intermediate ``ndfi_raw.tif`` / ``ndfi_norm_r<r>.tif``.
8. ``fig8_detection_vs_size``: share of the top-*N* maps that detect each
   observed feature against its area, with a logistic fit (Firth's
   bias-reduced estimator, which stays finite when small and large
   features separate perfectly) and the area at 50 % detection with a
   bootstrap 95 % interval.
9. ``fig9_ranking_stability``: the observed features are resampled with
   replacement (per layer) and every map is re-ranked each time. Shows
   the rank distribution of the ten best maps, how often each wins, and
   how often each parameter value is chosen. Hit rates in the resampling
   are pooled over feature pixels; the false-alarm rate of each map is
   kept fixed.
10. ``fig10_weight_examples``: the observation area as mapped by the best
    map for several false-alarm weights W.

References
----------
.. [1] Hanley, J. A., McNeil, B. J. (1982). The meaning and use of the
       area under a receiver operating characteristic (ROC) curve.
       Radiology 143(1), 29-36. doi:10.1148/radiology.143.1.7063747
.. [2] Firth, D. (1993). Bias reduction of maximum likelihood estimates.
       Biometrika 80(1), 27-38. doi:10.1093/biomet/80.1.27
.. [3] Heinze, G., Schemper, M. (2002). A solution to the problem of
       separation in logistic regression. Stat. Med. 21(16), 2409-2419.
       doi:10.1002/sim.1047
.. [4] Efron, B., Tibshirani, R. J. (1993). An Introduction to the
       Bootstrap. Chapman & Hall, New York
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Command-line interface.
import argparse
# Rescaling bounds from the sweep table.
import csv
# Progress messages.
import logging
# Radius from intermediate file names.
import re
# Filesystem paths.
from pathlib import Path

# Array math.
import numpy as np

# Building blocks used here (see capella_flood/core).
from .core import (flood_index, geotiff_io, plot_style, run_logging,
                   scored_maps, statistics, sweep_parameters)


# Explicit logger name: __name__ is "__main__" under "python -m".
LOG = logging.getLogger("capella_flood.stage3c_diagnostic_figures")

# Unobserved land in the histograms.
BACKGROUND_COLOR = plot_style.MUTED
# Mapped flood in the example maps (one series: color slot 1).
FLOOD_COLOR = plot_style.LAYER_COLORS[0]


# Figure 7 colors: purple (roads), green (yards), gold; other land in
# light gray.
FIG7_COLORS = plot_style.PUBLICATION_COLORS
FIG7_BG_FILL = plot_style.PUBLICATION_BG_FILL
FIG7_BG_EDGE = plot_style.PUBLICATION_BG_EDGE
# Background land of figure 7: whole scene, or the evaluation area only.
BACKGROUNDS = ("scene", "area")


def _pixel_classes(ctx, codes, background="scene"):
    """Split the full grid into observed classes and background land.

    Parameters
    ----------
    ctx : scored_maps.ScoredRun
        Context (observations).
    codes : numpy.ndarray of uint8
        Flood-map codes of the full grid (for the masks).
    background : {"scene", "area"}, default "scene"
        ``"scene"``: all land of the scene outside the observed features;
        ``"area"``: only the land of the evaluation area.

    Returns
    -------
    dict
        Class label -> bool mask on the full grid: each layer's features
        (on evaluated land), then ``"Background land"``. Land excludes
        permanent water and masked pixels in both cases.
    """
    r0, r1, c0, c1 = ctx.obs.window
    land = ((codes != flood_index.MASKED)
            & (codes != flood_index.PERMANENT_WATER))
    # Observations are burned in the window; place them on the full grid.
    union = np.zeros(codes.shape, bool)
    union[r0:r1, c0:c1] = ctx.obs.union
    out = {}
    for nm in ctx.names:
        m = np.zeros(codes.shape, bool)
        m[r0:r1, c0:c1] = ctx.obs.masks[nm] & ctx.obs.area
        out[nm.replace("_", " ")] = m & land
    other = land & ~union
    if background == "area":
        region = np.zeros(codes.shape, bool)
        region[r0:r1, c0:c1] = ctx.obs.area
        other &= region
    out["Background land"] = other
    return out


def _rescale_bounds(ctx, radius):
    """Return the 0-1 rescaling bounds of the smoothed NDFI of a radius.

    Parameters
    ----------
    ctx : scored_maps.ScoredRun
        Context (sweep folder).
    radius : float
        Focal radius (m).

    Returns
    -------
    tuple of float or None
        Scene ``(minimum, maximum)`` used to rescale the smoothed NDFI
        to 0-1, or None if the sweep table does not record them.
    """
    table = ctx.sweep_dir / "sweep_results.csv"
    if not table.exists():
        return None
    with open(table, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                if float(r["focal_radius_m"]) == radius:
                    return float(r["rescale_min"]), float(r["rescale_max"])
            except (KeyError, ValueError):
                return None
    return None


@plot_style.publication_style
def fig_separability(ctx, ranking, weight, rng, background="scene",
                     bins=50):
    """Plot NDFI distributions and AUC against the focal radius (fig. 7).

    Reported road and yard pixels are compared with the other land,
    sampled to 300,000 pixels with a fixed seed. Panels a and b share one
    NDFI axis (-1 to 1; the smoothed index is converted back from its
    0-1 rescaling, which never changes which pixels are flagged) and the
    same bins, so their heights are directly comparable: the share of
    each group's pixels in each bin.

    Parameters
    ----------
    ctx : scored_maps.ScoredRun
        Context.
    ranking : str
        Ranking that picks the best map.
    weight : float
        False-alarm weight W of that ranking.
    rng : numpy.random.Generator
        Random generator (background subsample).
    background : {"scene", "area"}, default "scene"
        Other land compared with the observations.
    bins : int, default 50
        Histogram bins over the NDFI range -1 to 1.

    Returns
    -------
    tuple or None
        ``(fig, table)``, or None if the sweep lacks the intermediate
        rasters.

    Raises
    ------
    ValueError
        If ``background`` is not one of :data:`BACKGROUNDS`.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    if background not in BACKGROUNDS:
        raise ValueError(f"background must be one of {BACKGROUNDS}")
    best = ctx.top_rows(ranking, weight)[0]
    # (radius, file name) of every smoothed index in the sweep folder.
    radii = sorted(
        (float(m.group(1)), p.name)
        for p in ctx.sweep_dir.glob("ndfi_norm_r*.tif")
        if (m := re.match(r"ndfi_norm_r([-\d.e+]+)\.tif$", p.name)))
    r_best = best["focal_radius_m"]
    smooth_name = next((n for r, n in radii if r == r_best), None)
    if not (ctx.sweep_dir / "ndfi_raw.tif").exists() or smooth_name is None:
        LOG.warning("fig7 skipped: the sweep folder has no ndfi_raw.tif / "
                    "ndfi_norm_r%g.tif (run the sweep with "
                    "outputs.write_intermediates: true)", r_best)
        return None

    def full(name):
        """Read one sweep raster of the full grid, flattened."""
        return geotiff_io.read_raster(ctx.sweep_dir / name).data.ravel()

    # Pixel classes from the best map's codes.
    best_path = scored_maps.resolve_map_path(best, ctx.overlap_dir)
    codes_img = geotiff_io.read_raster(best_path)
    pixel_area = abs(codes_img.transform[1] * codes_img.transform[5])
    classes = _pixel_classes(ctx, codes_img.data, background)
    # A fixed-seed sample of the background keeps the AUC fast.
    bg_all = np.flatnonzero(classes["Background land"].ravel())
    bg_idx = (rng.choice(bg_all, 300_000, replace=False)
              if bg_all.size > 300_000 else bg_all)
    layers = [k for k in classes if k != "Background land"]
    sample = {k: np.flatnonzero(classes[k].ravel()) for k in layers}
    sample["Background land"] = bg_idx
    colors = {k: FIG7_COLORS[i % len(FIG7_COLORS)]
              for i, k in enumerate(layers)}
    del classes, codes_img
    # Undo the 0-1 rescaling so both panels share the NDFI axis.
    bounds = _rescale_bounds(ctx, r_best)
    shared = bounds is not None
    bg_km2 = bg_all.size * pixel_area / 1e6

    fig = plt.figure(figsize=(7.2, 3.15), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.05, wspace=0.05)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.12])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharex=ax_a if shared else None,
                           sharey=ax_a if shared else None)
    ax_c = fig.add_subplot(gs[0, 2])
    table = []
    # Same bins for both histograms (0.04 NDFI wide by default).
    edges = np.linspace(-1.0, 1.0, bins + 1)
    panels = (("ndfi_raw.tif", ax_a, "NDFI, unsmoothed", "NDFI, unsmoothed",
               None),
              (smooth_name, ax_b, f"NDFI after {r_best:g} m focal mean",
               f"NDFI after focal mean, r = {r_best:g} m", bounds))
    for name, ax, xlabel, key, unscale in panels:
        data = full(name)
        if unscale is not None:
            # Rescaled 0-1 back to NDFI units.
            span = np.float32(unscale[1] - unscale[0])
            data = data * span + np.float32(unscale[0])
        vals = {k: data[i] for k, i in sample.items()}
        vals = {k: v[np.isfinite(v)] for k, v in vals.items()}
        e = (edges if (name == "ndfi_raw.tif" or shared)
             else np.linspace(0.0, 1.0, bins + 1))

        def share(v):
            """Percent of a group's pixels in each bin."""
            return np.histogram(v, bins=e)[0] * (100.0 / max(v.size, 1))

        h = share(vals["Background land"])
        ax.stairs(h, e, fill=True, color=FIG7_BG_FILL, zorder=1)
        ax.stairs(h, e, color=FIG7_BG_EDGE, lw=0.6, zorder=2)
        aucs = {}
        for k in layers:
            ax.stairs(share(vals[k]), e, color=colors[k], lw=1.6, zorder=3)
            aucs[k] = statistics.roc_auc(vals[k], vals["Background land"],
                                         ctx.direction)
            table.append(dict(panel=key, cls=k, n_pixels=vals[k].size,
                              median=float(np.median(vals[k])),
                              auc_vs_background=aucs[k],
                              background=background,
                              background_km2=bg_km2,
                              background_sample=int(bg_idx.size)))
        # AUC in the corner beyond the flood side (above the histograms).
        far = 0.97 if ctx.direction == "high" else 0.03
        auc_text = "\n".join(f"{k.split()[0].title()}s  {aucs[k]:.2f}"
                             for k in layers)
        ax.text(far, 0.97, "AUC\n" + auc_text, transform=ax.transAxes,
                ha="right" if far > 0.5 else "left", va="top",
                fontsize=6.5, color=plot_style.INK, linespacing=1.4)
        rescaled = unscale is None and name != "ndfi_raw.tif"
        ax.set_xlabel(xlabel + (" (rescaled 0–1)" if rescaled else ""))
        ax.set_xlim(e[0], e[-1])
        ax.grid(axis="x", visible=False)
        del data
    # Share of each group's pixels per bin (the caption gives the width).
    ax_a.set_ylabel("Relative frequency (%)")
    ax_a.set_ylim(bottom=0)
    if shared:
        ax_b.tick_params(labelleft=False)
    else:
        ax_b.set_ylabel("Relative frequency (%)")
    # The best map's threshold, in the units of panel b.
    thr = best.get("threshold")
    if isinstance(thr, float) and np.isfinite(thr):
        if shared:
            thr = bounds[0] + thr * (bounds[1] - bounds[0])
        # Label on the side away from the reported flooding.
        left = ctx.direction == "high"
        ax_b.axvline(thr, color=plot_style.INK, lw=0.9, zorder=4)
        label = f"Threshold\nk = {best['k']:g}".replace("-", "\u2212")
        ax_b.annotate(label, (thr, 0.97),
                      xycoords=("data", "axes fraction"),
                      xytext=(-4 if left else 4, 0),
                      textcoords="offset points", va="top",
                      ha="right" if left else "left", fontsize=6.5,
                      color=plot_style.INK, zorder=5,
                      bbox=dict(facecolor=plot_style.SURFACE,
                                edgecolor="none", pad=0.8, alpha=0.9))
    # c: AUC against the focal radius; r = 0 is the unsmoothed index.
    raw_auc = {r["cls"]: r["auc_vs_background"] for r in table
               if r["panel"] == "NDFI, unsmoothed"}
    curves = {k: [(0.0, raw_auc[k])] for k in layers}
    for r, name in radii:
        data = full(name)
        for k in layers:
            a = statistics.roc_auc(data[sample[k]],
                                   data[sample["Background land"]],
                                   ctx.direction)
            curves[k].append((r, a))
            table.append(dict(panel="AUC vs radius", cls=k, radius_m=r,
                              auc_vs_background=a, background=background,
                              background_km2=bg_km2,
                              background_sample=int(bg_idx.size)))
        del data
    for k, pts in curves.items():
        xs, ys = zip(*pts)
        ax_c.plot(xs, ys, color=colors[k], lw=1.6, marker="o", ms=3.2,
                  mec=plot_style.SURFACE, mew=0.5, zorder=3)
    ax_c.axhline(0.5, color=plot_style.AXIS, lw=0.8, zorder=1)
    ax_c.text(0.02, 0.5, "No Separation",
              transform=ax_c.get_yaxis_transform(), ha="left",
              va="bottom", fontsize=6.5, color=plot_style.INK)
    ax_c.axvline(r_best, color=plot_style.AXIS, lw=0.8, zorder=1)
    ax_c.annotate(f"Best Map\nr = {r_best:g} m", (r_best, 0.2),
                  xycoords=("data", "axes fraction"), xytext=(-4, 0),
                  textcoords="offset points", ha="right", va="bottom",
                  fontsize=6.5, color=plot_style.INK)
    ax_c.set_ylim(0.45, 1.0)
    rmax = max(r for r, _ in radii)
    ax_c.set_xlim(-0.4, rmax + 0.4)
    ax_c.set_xticks([0] + list(range(2, int(rmax) + 1, 2)))
    ax_c.set_xlabel("Focal mean radius r (m); 0 = unsmoothed")
    ax_c.set_ylabel("AUC")
    if shared:
        # Panel b also shows the rescaled 0-1 values the threshold is
        # applied to (same quantity, exact mapping).
        lo_b, hi_b = bounds
        top = ax_b.secondary_xaxis(
            "top", functions=(lambda x: (x - lo_b) / (hi_b - lo_b),
                              lambda u: lo_b + u * (hi_b - lo_b)))
        top.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        top.set_xlabel("Rescaled 0–1, as thresholded", fontsize=7,
                       color=plot_style.INK, labelpad=3)
        top.tick_params(labelsize=6.5, colors=plot_style.INK,
                        labelcolor=plot_style.INK)
    # Panel letters only; the caption explains the panels.
    for ax, letter in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c")):
        ax.text(0.02, 0.98, letter, transform=ax.transAxes, ha="left",
                va="top", fontweight="bold", fontsize=10,
                color=plot_style.INK)
    where = "Whole Scene" if background == "scene" else "Evaluation Area"

    def ha(n_px):
        """Area of ``n_px`` pixels in hectares."""
        return n_px * pixel_area / 1e4

    handles = [Line2D([], [], color=colors[k], lw=1.8) for k in layers]
    handles.append(Patch(facecolor=FIG7_BG_FILL, edgecolor=FIG7_BG_EDGE,
                         linewidth=0.6))
    labels = [f"Reported {k.split()[0].title()} Flooding\n"
              f"{sample[k].size:,} px · {ha(sample[k].size):.2f} ha"
              for k in layers]
    labels.append(f"Other Land, {where}\n{bg_all.size:,} px · "
                  f"{ha(bg_all.size):,.0f} ha ({bg_idx.size:,}-px sample)")
    fig.legend(handles, labels, loc="outside lower center",
               ncol=len(handles), handlelength=1.8, columnspacing=2.2,
               frameon=False)
    LOG.info("fig7: background = other land of the %s (%.2f km2, %d-pixel "
             "sample); AUC raw / r = %g m: %s", where.lower(), bg_km2,
             bg_idx.size, r_best,
             ", ".join(f"{k} {curves[k][0][1]:.3f} / "
                       f"{dict(curves[k])[r_best]:.3f}" for k in layers))
    return fig, table


def fig_detection_vs_size(ctx, ranking, weight, top, rng, n_boot=1000):
    """Plot each feature's detection share among the top maps vs its area.

    Parameters
    ----------
    ctx : scored_maps.ScoredRun
        Context.
    ranking : str
        Ranking that picks the top maps.
    weight : float
        False-alarm weight W of that ranking.
    top : int
        Number of top maps.
    rng : numpy.random.Generator
        Random generator (bootstrap).
    n_boot : int, default 1000
        Bootstrap resamples of the features.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    table : list of dict
        Data behind it (per feature, plus the fit).
    """
    import matplotlib.pyplot as plt
    c = ctx.feature_counts()
    best = ctx.top_rows(ranking, weight, top)
    # Row index of each top map in the counts.
    order = {str(p): i for i, p in enumerate(ctx.paths)}
    rows_i = [order[str(scored_maps.resolve_map_path(r, ctx.overlap_dir))]
              for r in best]
    n = len(rows_i)
    # Features of this ranking.
    keep = [i for i, (nm, _) in enumerate(c["feats"])
            if ranking == "combined" or nm == ranking]
    tp = c["tp"][rows_i][:, keep]
    nv = c["nv"][rows_i][:, keep]
    # Maps detecting each feature (as in consensus).
    share = np.divide(tp, nv, out=np.zeros_like(tp), where=nv > 0)
    detected = ((tp > 0) & (100 * share > ctx.fmin)).sum(axis=0)
    area = c["area"][keep]
    layer = [c["feats"][i][0] for i in keep]
    # Fit on log10 area (floored to avoid log(0)).
    x = np.log10(np.maximum(area, 1e-3))
    beta = statistics.firth_logistic_fit(x, detected, np.full(len(x), n))
    # Area at 50 % detection: where intercept + slope * x = 0.
    a50 = 10 ** (-beta[0] / beta[1]) if beta[1] > 0 else float("nan")
    curve_x = np.linspace(x.min() - 0.2, x.max() + 0.2, 200)
    # Bootstrap over features: confidence band and A50 interval.
    curves, a50s = [], []
    for _ in range(n_boot):
        s = rng.integers(0, len(x), len(x))
        b = statistics.firth_logistic_fit(
            x[s], detected[s], np.full(len(s), n)
        )
        curves.append(1 / (1 + np.exp(-(b[0] + b[1] * curve_x))))
        a50s.append(10 ** (-b[0] / b[1]) if b[1] > 0 else np.nan)
    band = np.nanpercentile(np.array(curves), [2.5, 97.5], axis=0)
    if np.isfinite(a50s).any():
        ci = np.nanpercentile(np.array(a50s), [2.5, 97.5])
    else:
        ci = [np.nan, np.nan]
    LOG.info("detection vs size (%s, top %d): 50%% detection at %.0f m2 "
             "(95%% CI %.0f-%.0f m2)", ranking, n, a50, ci[0], ci[1])

    fig, ax = plt.subplots(figsize=(3.6, 2.8), layout="constrained")
    # Bootstrap band and the fitted curve.
    ax.fill_between(10 ** curve_x, 100 * band[0], 100 * band[1],
                    color=plot_style.GRID, lw=0, zorder=1)
    ax.plot(10 ** curve_x,
            100 / (1 + np.exp(-(beta[0] + beta[1] * curve_x))),
            color=plot_style.INK, lw=1.1, zorder=2)
    # Features, colored by layer.
    for li, nm in enumerate(ctx.names):
        m = np.array([lay == nm for lay in layer])
        if m.any():
            ax.scatter(area[m], 100 * detected[m] / n, s=14,
                       color=plot_style.LAYER_COLORS[li], lw=0.6,
                       edgecolor=plot_style.SURFACE, zorder=4,
                       label=nm.replace("_", " "))
    # The best map's minimum mapping unit, for reference.
    mmu = best[0]["min_area_m2"]
    ax.axvline(mmu, color=plot_style.AXIS, lw=0.7, zorder=1)
    ax.annotate(f"min. area of\nbest map ({mmu:g} m²)", (mmu, 0.5),
                xycoords=("data", "axes fraction"), xytext=(3, 0),
                textcoords="offset points", fontsize=6,
                color=plot_style.MUTED, va="center")
    if np.isfinite(a50):
        ax.plot([a50], [50], marker="o", ms=5, mfc=plot_style.SURFACE,
                mec=plot_style.INK, mew=1.0, zorder=5)
        ax.annotate(f"50 % at {a50:.0f} m²\n(95 % CI "
                    f"{ci[0]:.0f}–{ci[1]:.0f})", (a50, 50), xytext=(6, -14),
                    textcoords="offset points", fontsize=6.5,
                    color=plot_style.INK, zorder=6)
    ax.set_xscale("log")
    ax.set_ylim(-4, 104)
    ax.set_xlabel("Observed feature area on the grid (m²)")
    ax.set_ylabel(f"Detected by top {n} maps (%)")
    ax.legend(loc="lower right", handletextpad=0.3)
    table = [dict(layer=lay, feature=c["feats"][i][1], area_m2=float(a),
                  detected_by=int(d), of=n, detected_share=float(d / n))
             for lay, i, a, d in zip(layer, keep, area, detected)]
    table.append(dict(layer="fit", feature="", area_m2=a50, detected_by="",
                      of=n,
                      detected_share=(f"A50 95% CI {ci[0]:.1f}-{ci[1]:.1f} "
                                      f"m2; intercept {beta[0]:.4f}, slope "
                                      f"per log10(m2) {beta[1]:.4f}")))
    return fig, table


# --------------------------------------------------------------------------
# 9. Ranking stability under resampling of the observations
# --------------------------------------------------------------------------
def bootstrap_ranking(ctx, ranking, weight, rng, n_boot=1000):
    """Re-rank every map on resampled observations.

    Parameters
    ----------
    ctx : scored_maps.ScoredRun
        Context.
    ranking : str
        ``"combined"`` or a layer name.
    weight : float
        False-alarm weight W.
    rng : numpy.random.Generator
        Random generator.
    n_boot : int, default 1000
        Resamples.

    Returns
    -------
    dict
        ``scores`` (full data, per map), ``order`` (maps by full-data
        score), ``winners`` (map index per resample), ``ranks``
        (resample x top-10 ranks of the full-data top 10) and ``top10``.
    """
    c = ctx.feature_counts()
    # Features of this ranking and their counts per map.
    keep = np.array([i for i, (nm, _) in enumerate(c["feats"])
                     if ranking == "combined" or nm == ranking])
    tp, nv = c["tp"][:, keep], c["nv"][:, keep]
    # False-alarm rate per map (kept fixed in the resampling).
    fa = np.array([r[f"{ctx.column_prefix(ranking)}_false_alarm_pct"]
                   for r in ctx.rows])
    names = np.array([r["map_file"] for r in ctx.rows])
    # Overlap's tie-break order: lower false alarm, then file name.
    tie = np.lexsort((names, fa))
    layer_of = np.array([c["feats"][i][0] for i in keep])

    def score(wts):
        """Score every map for each resample.

        Parameters
        ----------
        wts : numpy.ndarray, shape (B, F)
            How often each feature is drawn in each resample.

        Returns
        -------
        numpy.ndarray, shape (B, M)
            ``hit - W * false alarm`` with hits pooled over the drawn
            features' pixels.
        """
        hit = 100 * (wts @ tp.T) / np.maximum(wts @ nv.T, 1e-9)
        return hit - weight * fa[None, :]

    # Full-data scores and ranking.
    full = score(np.ones((1, len(keep))))[0]
    order = tie[np.argsort(-full[tie], kind="stable")]
    top10 = order[:10]
    winners, ranks = [], []
    # Resample in blocks of 100 to bound memory.
    for start in range(0, n_boot, 100):
        b = min(100, n_boot - start)
        wts = np.zeros((b, len(keep)))
        # Stratified: resample features within each layer.
        for nm in np.unique(layer_of):
            cols = np.flatnonzero(layer_of == nm)
            draws = rng.integers(0, cols.size, (b, cols.size))
            for j in range(b):
                wts[j] += np.bincount(cols[draws[j]], minlength=len(keep))
        s = score(wts)
        # First maximum in tie-break order wins.
        st = s[:, tie]
        winners.extend(tie[np.argmax(st, axis=1)])
        # Rank of each full-data top-10 map in each resample.
        ranks.append(1 + (s[:, :, None] > s[:, None, top10]).sum(axis=1))
    return dict(scores=full, order=order, winners=np.array(winners),
                ranks=np.vstack(ranks), top10=top10)


def fig_ranking_stability(ctx, ranking, weight, rng, n_boot=1000):
    """Plot rank spread and win share of the ten best maps.

    The right column shows which parameter values the resampled winners
    use.

    Parameters
    ----------
    ctx : scored_maps.ScoredRun
        Context.
    ranking : str
        ``"combined"`` or a layer name.
    weight : float
        False-alarm weight W.
    rng : numpy.random.Generator
        Random generator.
    n_boot : int, default 1000
        Resamples.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    table : list of dict
        Data behind it.
    """
    import matplotlib.pyplot as plt
    res = bootstrap_ranking(ctx, ranking, weight, rng, n_boot)
    top10, ranks, winners = res["top10"], res["ranks"], res["winners"]
    # Share of resamples won by each top-10 map.
    win_share = {m: float(np.mean(winners == m)) for m in top10}
    LOG.info("ranking stability (%s, W = %g, %d resamples): the best map "
             "wins %.0f%%; a top-10 map wins %.0f%%", ranking, weight,
             n_boot, 100 * win_share[top10[0]],
             100 * np.isin(winners, top10).mean())
    fig = plt.figure(figsize=(7.2, 3.3), layout="constrained")
    gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1])
    ax = fig.add_subplot(gs[:, 0])
    y = np.arange(len(top10))[::-1]
    for yy, j in zip(y, range(len(top10))):
        # Box (25-75 %), whisker (5-95 %) and median of the ranks.
        rk = ranks[:, j]
        q = np.percentile(rk, [5, 25, 50, 75, 95])
        ax.plot([q[0], q[4]], [yy, yy], color=plot_style.AXIS, lw=1.0,
                solid_capstyle="round")
        ax.plot([q[1], q[3]], [yy, yy], color=FLOOD_COLOR, lw=4.0,
                solid_capstyle="butt")
        ax.plot(q[2], yy, marker="|", ms=7, mew=1.6, color=plot_style.INK)
        # Win share on the right.
        ax.text(1.01, yy, f"{100 * win_share[top10[j]]:.0f}%",
                transform=ax.get_yaxis_transform(), va="center",
                fontsize=6.5, color=plot_style.INK2)
    ax.set_yticks(y, [f"{i + 1}. {scored_maps.parameter_label(ctx.rows[m])}"
                      for i, m in enumerate(top10)])
    ax.tick_params(axis="y", length=0)
    ax.set_xscale("log")
    ax.set_xlabel(f"Rank among {len(ctx.rows)} maps over {n_boot} "
                  "resamples (box 25–75 %, line 5–95 %)")
    ax.set_title("Ten best maps (full data); right: share of resamples "
                 "won", color=plot_style.INK, loc="left", fontsize=7)
    ax.grid(axis="y", visible=False)
    table = [dict(rank_full=i + 1, map_file=ctx.rows[m]["map_file"],
                  win_share=win_share[m],
                  rank_median=float(np.median(ranks[:, i])),
                  rank_p05=float(np.percentile(ranks[:, i], 5)),
                  rank_p95=float(np.percentile(ranks[:, i], 95)))
             for i, m in enumerate(top10)]
    # Parameter values of the resampled winners.
    for gi, param in enumerate(sweep_parameters.PRIMARY):
        axp = fig.add_subplot(gs[gi, 1])
        vals = np.array([ctx.rows[m][param] for m in winners])
        uniq = np.unique([r[param] for r in ctx.rows])
        freq = np.array([np.mean(vals == u) for u in uniq])
        pos = np.arange(len(uniq))
        axp.bar(pos, 100 * freq, width=0.8, color=FLOOD_COLOR,
                edgecolor=plot_style.SURFACE, linewidth=0.6)
        # At most ~8 tick labels.
        step = max(1, len(uniq) // 8)
        axp.set_xticks(pos[::step], [f"{u:g}" for u in uniq[::step]])
        axp.set_ylabel("% of wins", fontsize=6.5)
        axp.set_xlabel(
            sweep_parameters.LABELS[param], fontsize=6.5, labelpad=1
        )
        axp.grid(axis="x", visible=False)
        for u, f in zip(uniq, freq):
            table.append(dict(parameter=param, value=u, winner_share=f))
    return fig, table


# --------------------------------------------------------------------------
# 10. Example maps for several weights
# --------------------------------------------------------------------------
def fig_weight_examples(ctx, ranking, weights):
    """Show the observation area as mapped by the best map for each W.

    Parameters
    ----------
    ctx : scored_maps.ScoredRun
        Context.
    ranking : str
        ``"combined"`` or a layer name.
    weights : sequence of float
        False-alarm weights W, one panel each.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    table : list of dict
        Data behind it.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    plot_style.apply_plot_style()
    r0, r1, c0, c1 = ctx.obs.window
    # Pre-flood backscatter in dB as the background.
    back = ctx.read_sweep_window("mean_before.tif")
    if back is not None:
        back = back.astype(np.float32)
        # Linear power has a positive median: to dB.
        if np.nanmedian(back) > 0:
            with np.errstate(divide="ignore", invalid="ignore"):
                back = 10 * np.log10(back)
        back[~np.isfinite(back)] = np.nan
        lo, hi = np.nanpercentile(back, [2, 98])
    # Window extent: left, right, bottom, top.
    x0, dx, _, y0, _, dy = ctx.obs.transform
    ext = (x0, x0 + (c1 - c0) * dx, y0 + (r1 - r0) * dy, y0)
    fig, axes = plt.subplots(1, len(weights),
                             figsize=(7.2, 7.2 / len(weights) + 0.9),
                             squeeze=False, layout="constrained")
    table = []
    prefix = ctx.column_prefix(ranking)
    for ax, w in zip(axes[0], weights):
        # Best map at this weight.
        row = ctx.top_rows(ranking, w)[0]
        codes = geotiff_io.read_window(
            scored_maps.resolve_map_path(row, ctx.overlap_dir),
            r0, r1, c0, c1).data
        if back is not None:
            ax.imshow(back, cmap="gray", vmin=lo, vmax=hi, extent=ext,
                      alpha=0.45, interpolation="nearest", rasterized=True)
        # Permanent water, then mapped flood.
        ax.imshow(
            np.ma.masked_where(codes != flood_index.PERMANENT_WATER, codes),
            cmap=ListedColormap([plot_style.WATER_COLOR]),
            extent=ext,
            interpolation="nearest",
            rasterized=True,
        )
        ax.imshow(np.ma.masked_where(codes != flood_index.FLOOD, codes),
                  cmap=ListedColormap([FLOOD_COLOR]), extent=ext,
                  interpolation="nearest", rasterized=True)
        plot_style.draw_observation_outlines(ax, ctx.layers, ctx.epsg, 0.7)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal")
        # Map panels: no ticks or grid, thin frame.
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_color(plot_style.AXIS)
        hit, fa = row[f"{prefix}_hit_pct"], row[f"{prefix}_false_alarm_pct"]
        ax.set_title(f"W = {w:g}", color=plot_style.INK, loc="left")
        ax.text(
            0.0,
            -0.02,
            f"{scored_maps.parameter_label(row)}\nhit {hit:.0f} %, "
            f"false alarm {fa:.0f} %",
            transform=ax.transAxes,
            va="top",
            fontsize=6.5,
            color=plot_style.INK2,
        )
        table.append(dict(W=w, map_file=row["map_file"], hit_pct=hit,
                          false_alarm_pct=fa,
                          **{p: row[p] for p in sweep_parameters.PRIMARY}))
    plot_style.add_scale_bar(axes[0, 0], ext)
    handles = ([Patch(fc=FLOOD_COLOR), Patch(fc=plot_style.WATER_COLOR)]
               + [Line2D([], [], color=plot_style.OUTLINE_COLORS[i % 3],
                         lw=1.2) for i in range(len(ctx.layers))])
    fig.legend(handles, ["Mapped flood", "Permanent water"]
               + [nm.replace("_", " ") for nm in ctx.names],
               loc="outside upper center", ncol=len(handles),
               handlelength=1.4)
    return fig, table


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def make_figures(overlap_dir, out_dir=None, ranking="combined", weight=1.0,
                 top=20, weights=(1.0, 2.5, 3.0), n_boot=1000, seed=0,
                 shapefiles=None, formats=("pdf", "png"), jobs=4,
                 background="scene", figures=(7, 8, 9, 10)):
    """Write figures 7-10 and their tables.

    Parameters
    ----------
    overlap_dir : str or pathlib.Path
        Output folder of :mod:`capella_flood.stage2_score_maps`.
    out_dir : str, optional
        Destination (default ``<overlap_dir>/figures``).
    ranking : str, default "combined"
        ``"combined"`` or a layer name.
    weight : float, default 1
        False-alarm weight W of the ranking used by figures 7-9.
    top : int, default 20
        Number of best maps for the detection-vs-size figure.
    weights : tuple of float
        W values of the example maps (figure 10).
    n_boot : int, default 1000
        Bootstrap resamples (figures 8 and 9).
    seed : int, default 0
        Random seed (reproducible figures; each figure draws from its own
        stream, so making one figure alone gives the same result as
        making all of them).
    shapefiles : list of str, optional
        Observation shapefiles (default: from the stage 2 run).
    formats : tuple of str
        Figure formats.
    jobs : int, default 4
        Maps read in parallel.
    background : {"scene", "area"}, default "scene"
        Other land compared with the observations in figure 7.
    figures : tuple of int
        Which of figures 7-10 to make.

    Returns
    -------
    dict
        Figure name -> list of written paths (figures and CSV).
    """
    # Files only, no display needed.
    import matplotlib
    matplotlib.use("Agg")
    plot_style.apply_plot_style()
    ctx = scored_maps.ScoredRun(overlap_dir, shapefiles)
    # Validate the ranking name.
    ctx.column_prefix(ranking)
    out_dir = Path(out_dir) if out_dir else Path(overlap_dir) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    # One random stream per figure.
    streams = np.random.SeedSequence(seed).spawn(3)
    rngs = {f: np.random.default_rng(s) for f, s in zip((7, 8, 9), streams)}
    written = {}

    def emit(name, result):
        """Save one figure and its table, if it was made.

        Parameters
        ----------
        name : str
            File stem.
        result : tuple or None
            ``(fig, table)``, or None if the figure was skipped.
        """
        if result is None:
            return
        fig, table = result
        written[name] = plot_style.save_figure(fig, out_dir, name, formats)
        plot_style.write_table_csv(out_dir / f"{name}.csv", table)
        written[name].append(str(out_dir / f"{name}.csv"))
        LOG.info("wrote %s", name)

    if 7 in figures:
        emit("fig7_separability",
             fig_separability(ctx, ranking, weight, rngs[7], background))
    if 8 in figures or 9 in figures:
        # Count once, with the requested parallelism.
        ctx.feature_counts(jobs)
    if 8 in figures:
        emit("fig8_detection_vs_size",
             fig_detection_vs_size(ctx, ranking, weight, top, rngs[8],
                                   n_boot))
    if 9 in figures:
        emit("fig9_ranking_stability",
             fig_ranking_stability(ctx, ranking, weight, rngs[9], n_boot))
    if 10 in figures:
        emit("fig10_weight_examples",
             fig_weight_examples(ctx, ranking, weights))
    return written


def main(argv=None):
    """Write the diagnostic figures from the command line.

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
        description="Diagnostic figures 7-10 of a scored sweep",
        epilog="example: python -m capella_flood.stage3c_diagnostic_figures "
               "results/event1/overlap -w 2.5")
    ap.add_argument("overlap_dir",
                    help="output folder of capella_flood.stage2_score_maps")
    ap.add_argument("-o", "--out",
                    help="figure folder (default <overlap_dir>/figures)")
    ap.add_argument("--ranking", default="combined",
                    help="'combined' (default) or a layer name")
    ap.add_argument("-w", "--weight", type=float, default=1.0,
                    help="false-alarm weight W of the ranking (default 1)")
    ap.add_argument("-n", "--top", type=int, default=20,
                    help="best maps used for detection vs size (default "
                         "20)")
    ap.add_argument("--weights", type=float, nargs="+",
                    default=[1.0, 2.5, 3.0],
                    help="W values of the example maps (default 1 2.5 3)")
    ap.add_argument("--bootstrap", type=int, default=1000,
                    help="bootstrap resamples (default 1000)")
    ap.add_argument("--seed", type=int, default=0,
                    help="random seed (default 0)")
    ap.add_argument("-s", "--shapefiles", nargs="+",
                    help="observation shapefiles (default: from the "
                         "overlap run)")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"],
                    help="figure formats (default pdf png)")
    ap.add_argument("-j", "--jobs", type=int, default=4,
                    help="maps read in parallel (default 4)")
    ap.add_argument("--figures", type=int, nargs="+", default=[7, 8, 9, 10],
                    choices=[7, 8, 9, 10],
                    help="figures to make (default: all four)")
    ap.add_argument("--background", choices=BACKGROUNDS, default="scene",
                    help="other land compared with the observations in "
                         "figure 7: the whole scene (default) or the "
                         "evaluation area only")
    a = ap.parse_args(argv)
    run_logging.configure_console_logging()
    make_figures(a.overlap_dir, a.out, a.ranking, a.weight, a.top,
                 tuple(a.weights), a.bootstrap, a.seed, a.shapefiles,
                 tuple(a.formats), a.jobs, a.background, tuple(a.figures))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
