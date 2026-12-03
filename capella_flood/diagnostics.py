"""Diagnostic figures for a scored sweep: separability, detection limit, ranking stability, examples.

Complements :mod:`capella_flood.sensitivity` (figures 1-6) with four figures
that look at the observations themselves::

    python -m capella_flood.diagnostics results/event1/overlap
    python -m capella_flood.diagnostics results/event1/overlap -w 2.5 --top 20 --weights 1 2.5 3

Figures (in ``<overlap folder>/figures``, PDF + PNG, each with its data as CSV)
--------------------------------------------------------------------------------
7. ``fig7_separability``: distribution of the flood index (NDFI) inside the
   observed features and on all other land (the whole scene by default;
   ``background="area"`` for the evaluation area only), unsmoothed and after
   the focal mean of the best map (with its threshold), and the separability
   (AUC) for every swept radius, the unsmoothed index shown as r = 0. AUC is the probability that a
   pixel inside an observation has a more flood-like index than a
   background pixel (0.5 = no separation, 1 = perfect). Needs the sweep's
   intermediate ``ndfi_raw.tif`` / ``ndfi_norm_r<r>.tif``.
8. ``fig8_detection_vs_size``: share of the top-*N* maps that detect each
   observed feature against its area, with a logistic fit (Firth's
   bias-reduced estimator, which stays finite when small and large features
   separate perfectly) and the area at 50 % detection with a bootstrap 95 %
   interval.
9. ``fig9_ranking_stability``: the observed features are resampled with
   replacement (per layer) and every map is re-ranked each time. Shows the
   rank distribution of the ten best maps, how often each wins, and how often
   each parameter value is chosen. Hit rates in the resampling are pooled
   over feature pixels; the false-alarm rate of each map is kept fixed.
10. ``fig10_weight_examples``: the observation area as mapped by the best
    map for several false-alarm weights W.

References
----------
.. [1] Hanley, J. A., McNeil, B. J. (1982). The meaning and use of the area under a receiver operating
       characteristic (ROC) curve. Radiology 143(1), 29-36. doi:10.1148/radiology.143.1.7063747
.. [2] Firth, D. (1993). Bias reduction of maximum likelihood estimates. Biometrika 80(1), 27-38.
       doi:10.1093/biomet/80.1.27
.. [3] Heinze, G., Schemper, M. (2002). A solution to the problem of separation in logistic
       regression. Stat. Med. 21(16), 2409-2419. doi:10.1002/sim.1047
.. [4] Efron, B., Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman & Hall, New York
"""

from __future__ import annotations  # postpone annotation evaluation

import argparse  # command-line interface
import json  # summaries
import logging  # progress messages
import re  # radius from file names
from concurrent.futures import ThreadPoolExecutor  # parallel map reads
from pathlib import Path  # filesystem paths

import numpy as np  # array maths
from scipy import stats  # ranks for the AUC

from . import consensus, ndfi, overlap, raster, sensitivity, vector, workflow  # shared pieces

LOG = logging.getLogger("capella_flood.diagnostics")  # explicit: __name__ is "__main__" under python -m

BACKGROUND_COLOR = sensitivity.MUTED  # unobserved land in the histograms
FLOOD_COLOR = sensitivity.LAYER_COLORS[0]  # mapped flood in the example maps (one series: slot 1)


# --------------------------------------------------------------------------
# Context: the overlap run, its maps and the observations
# --------------------------------------------------------------------------
class Context:
    """Everything the figures share: rows, observations, the sweep folder and per-feature counts."""

    def __init__(self, overlap_dir, shapefiles=None):
        self.overlap_dir = Path(overlap_dir)
        self.settings = json.loads((self.overlap_dir / "overlap_summary.json").read_text())["settings"]
        self.names = self.settings["names"]
        self.combined_prefix = "all" if self.settings.get("combine", "union") == "union" else "mean"
        self.rows = consensus.load_rows(self.overlap_dir)
        self.paths = [consensus.map_path(r, self.overlap_dir) for r in self.rows]
        self.sweep_dir = self.paths[0].parent.parent  # <sweep>/maps/<map>.tif
        shp = shapefiles or [str(consensus._resolve(p, self.overlap_dir)) for p in self.settings["shapefiles"]]
        self.layers = [vector.read_shapefile(p, nm) for p, nm in zip(shp, self.names)]
        header = raster.read_header(self.paths[0])
        self.obs = overlap.Observations(self.layers, header, self.settings.get("area", "bbox"),
                                        self.settings.get("buffer_m", 100.0), self.settings.get("point_buffer_m", 10.0))
        self.epsg = vector.grid_epsg(header.crs)
        self.fmin = self.settings.get("feature_min_pct", 0.0)
        cfg = self.sweep_dir / "summary.json"  # NDFI mode of the sweep (flood direction)
        mode = json.loads(cfg.read_text()).get("config", {}).get("ndfi", {}).get("mode") if cfg.exists() else None
        self.direction = ndfi.FLOOD_DIRECTION.get(mode or "db_abs", "low")
        self._counts = None

    def prefix(self, ranking):
        """Column prefix of a ranking name."""
        if ranking == "combined":
            return self.combined_prefix
        if ranking not in self.names:
            raise ValueError(f"ranking must be 'combined' or one of {self.names}")
        return ranking

    def layer_of_features(self, ranking):
        """(layer name, feature index) of every feature used by a ranking."""
        names = self.names if ranking == "combined" else [ranking]
        return [(nm, j) for nm in names for j in range(self.obs.info[nm]["n_features"])]

    def feature_counts(self, jobs=4):
        """Per map and feature: flood pixels and evaluated pixels (maps x features), computed once."""
        if self._counts is not None:
            return self._counts
        r0, r1, c0, c1 = self.obs.window
        feats = self.layer_of_features("combined")

        def one(path):
            win = raster.read_window(path, r0, r1, c0, c1).data
            flood = (win == ndfi.FLOOD).ravel()
            valid = (win != ndfi.MASKED).ravel()
            tp, nv = [], []
            for nm in self.names:
                fid, idx = self.obs.features[nm]
                nf = self.obs.info[nm]["n_features"]
                nv.append(np.bincount(fid, weights=valid[idx].astype(float), minlength=nf))
                tp.append(np.bincount(fid, weights=(flood[idx] & valid[idx]).astype(float), minlength=nf))
            return np.concatenate(tp), np.concatenate(nv)

        LOG.info("counting flood pixels in %d observed features for %d maps", len(feats), len(self.paths))
        with ThreadPoolExecutor(max(1, jobs)) as pool:
            res = list(pool.map(one, self.paths))
        tp = np.array([r[0] for r in res])
        nv = np.array([r[1] for r in res])
        area = np.concatenate([np.bincount(self.obs.features[nm][0], minlength=self.obs.info[nm]["n_features"])
                               for nm in self.names]) * self.obs.pixel_area  # burned area per feature (m2)
        self._counts = dict(tp=tp, nv=nv, feats=feats, area=area)
        return self._counts

    def best(self, ranking, weight, top=1):
        """Top rows of a ranking (overlap's tie-breaks)."""
        return consensus.select_top(self.rows, self.prefix(ranking), top, weight)

    def window_of(self, name):
        """Window of one of the sweep's intermediate rasters (or None if it was not written)."""
        path = self.sweep_dir / name
        if not path.exists():
            return None
        r0, r1, c0, c1 = self.obs.window
        return raster.read_window(path, r0, r1, c0, c1).data


def _label(row):
    """Short parameter label of a map, e.g. ``r 8, k 0, area 500``."""
    return f"r {row['focal_radius_m']:g}, k {row['k']:g}, area {row['min_area_m2']:g}"


# --------------------------------------------------------------------------
# 7. Separability of the flood index
# --------------------------------------------------------------------------
def auc(pos, neg, direction="high"):
    """Area under the ROC curve: P(index of a positive pixel is more flood-like than a negative one).

    Ties count one half (Mann-Whitney U / (n_pos * n_neg)).

    References
    ----------
    .. [1] Hanley, J. A., McNeil, B. J. (1982). Radiology 143(1), 29-36
    """
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    ranks = stats.rankdata(np.concatenate([pos, neg]))
    u = ranks[:pos.size].sum() - pos.size * (pos.size + 1) / 2
    a = u / (pos.size * neg.size)
    return float(a if direction == "high" else 1 - a)


FIG7_COLORS = ("#7B3294", "#008837", "#DDAA33")  # ColorBrewer PRGn ends: purple (roads), green (yards); gold
FIG7_BG_FILL, FIG7_BG_EDGE = "#DDDDDD", "#A5A5A5"  # other land: light grey fill, mid-grey outline
BACKGROUNDS = ("scene", "area")  # background land for figure 7: whole scene, or the evaluation area only


def _classes(ctx, codes, background="scene"):
    """Pixel classes on the full grid: each layer's features, and the other land ("background").

    ``background="scene"`` uses all land of the scene outside the observed features;
    ``"area"`` only the land of the evaluation area. Land excludes permanent water and
    masked pixels in both cases.
    """
    r0, r1, c0, c1 = ctx.obs.window
    land = (codes != ndfi.MASKED) & (codes != ndfi.PERMANENT_WATER)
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
    """Scene minimum and maximum used to rescale the smoothed NDFI of a radius to 0-1 (or None)."""
    table = ctx.sweep_dir / "sweep_results.csv"
    if not table.exists():
        return None
    import csv
    with open(table, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                if float(r["focal_radius_m"]) == radius:
                    return float(r["rescale_min"]), float(r["rescale_max"])
            except (KeyError, ValueError):
                return None
    return None


@sensitivity.publication
def fig_separability(ctx, ranking, weight, rng, background="scene", bins=50):
    """Figure 7: NDFI distributions (raw and smoothed at the best radius) and AUC against the focal radius.

    Reported road and yard pixels are compared with the other land (``background``: the
    whole scene or the evaluation area), sampled to 300,000 pixels with a fixed seed.
    Panels a and b share one NDFI axis (-1 to 1; the smoothed index is converted back from
    its 0-1 rescaling, which never changes which pixels are flagged) and the same bins, so
    their heights are directly comparable: the share of each group's pixels in each bin.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    if background not in BACKGROUNDS:
        raise ValueError(f"background must be one of {BACKGROUNDS}")
    best = ctx.best(ranking, weight)[0]
    radii = sorted((float(m.group(1)), p.name) for p in ctx.sweep_dir.glob("ndfi_norm_r*.tif")
                   if (m := re.match(r"ndfi_norm_r([-\d.e+]+)\.tif$", p.name)))
    r_best = best["focal_radius_m"]
    smooth_name = next((n for r, n in radii if r == r_best), None)
    if not (ctx.sweep_dir / "ndfi_raw.tif").exists() or smooth_name is None:
        LOG.warning("fig7 skipped: the sweep folder has no ndfi_raw.tif / ndfi_norm_r%g.tif "
                    "(run the sweep with outputs.write_intermediates: true)", r_best)
        return None
    full = lambda name: raster.read_raster(ctx.sweep_dir / name).data.ravel()  # noqa: E731 - one raster, flat
    codes_img = raster.read_raster(consensus.map_path(best, ctx.overlap_dir))
    pixel_area = abs(codes_img.transform[1] * codes_img.transform[5])
    classes = _classes(ctx, codes_img.data, background)
    bg_all = np.flatnonzero(classes["Background land"].ravel())
    bg_idx = rng.choice(bg_all, 300_000, replace=False) if bg_all.size > 300_000 else bg_all  # fixed-seed sample
    layers = [k for k in classes if k != "Background land"]
    sample = {k: np.flatnonzero(classes[k].ravel()) for k in layers}
    sample["Background land"] = bg_idx
    colors = {k: FIG7_COLORS[i % len(FIG7_COLORS)] for i, k in enumerate(layers)}
    del classes, codes_img
    bounds = _rescale_bounds(ctx, r_best)  # undo the 0-1 rescaling so both panels share the NDFI axis
    shared = bounds is not None
    bg_km2 = bg_all.size * pixel_area / 1e6

    fig = plt.figure(figsize=(7.2, 3.15), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.05, wspace=0.05)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.12])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], sharex=ax_a if shared else None, sharey=ax_a if shared else None)
    ax_c = fig.add_subplot(gs[0, 2])
    table = []
    edges = np.linspace(-1.0, 1.0, bins + 1)  # same bins for both histograms (0.04 NDFI wide by default)
    panels = (("ndfi_raw.tif", ax_a, "NDFI, unsmoothed", "NDFI, unsmoothed", None),
              (smooth_name, ax_b, f"NDFI after {r_best:g} m focal mean", f"NDFI after focal mean, r = {r_best:g} m",
               bounds))
    for name, ax, xlabel, key, unscale in panels:
        data = full(name)
        if unscale is not None:  # rescaled 0-1 back to NDFI units
            data = data * np.float32(unscale[1] - unscale[0]) + np.float32(unscale[0])
        vals = {k: data[i] for k, i in sample.items()}
        vals = {k: v[np.isfinite(v)] for k, v in vals.items()}
        e = edges if (name == "ndfi_raw.tif" or shared) else np.linspace(0.0, 1.0, bins + 1)
        share = lambda v: np.histogram(v, bins=e)[0] * (100.0 / max(v.size, 1))  # noqa: E731 - % per bin
        h = share(vals["Background land"])
        ax.stairs(h, e, fill=True, color=FIG7_BG_FILL, zorder=1)
        ax.stairs(h, e, color=FIG7_BG_EDGE, lw=0.6, zorder=2)
        aucs = {}
        for k in layers:
            ax.stairs(share(vals[k]), e, color=colors[k], lw=1.6, zorder=3)
            aucs[k] = auc(vals[k], vals["Background land"], ctx.direction)
            table.append(dict(panel=key, cls=k, n_pixels=vals[k].size, median=float(np.median(vals[k])),
                              auc_vs_background=aucs[k], background=background, background_km2=bg_km2,
                              background_sample=int(bg_idx.size)))
        far = 0.97 if ctx.direction == "high" else 0.03  # the corner beyond the flood side (above the histograms)
        ax.text(far, 0.97, "AUC\n" + "\n".join(f"{k.split()[0].title()}s  {aucs[k]:.2f}" for k in layers),
                transform=ax.transAxes, ha="right" if far > 0.5 else "left", va="top", fontsize=6.5,
                color=sensitivity.INK, linespacing=1.4)
        ax.set_xlabel(xlabel if (unscale is not None or name == "ndfi_raw.tif") else xlabel + " (rescaled 0–1)")
        ax.set_xlim(e[0], e[-1])
        ax.grid(axis="x", visible=False)
        del data
    ax_a.set_ylabel("Relative frequency (%)")  # share of each group's pixels per bin (caption: bin width)
    ax_a.set_ylim(bottom=0)
    if shared:
        ax_b.tick_params(labelleft=False)
    else:
        ax_b.set_ylabel("Relative frequency (%)")
    thr = best.get("threshold")
    if isinstance(thr, float) and np.isfinite(thr):  # the best map's threshold, in the units of panel b
        if shared:
            thr = bounds[0] + thr * (bounds[1] - bounds[0])
        left = ctx.direction == "high"  # label on the side away from the reported flooding
        ax_b.axvline(thr, color=sensitivity.INK, lw=0.9, zorder=4)
        ax_b.annotate(f"Threshold\nk = {best['k']:g}".replace("-", "\u2212"), (thr, 0.97),
                      xycoords=("data", "axes fraction"), xytext=(-4 if left else 4, 0), textcoords="offset points",
                      va="top", ha="right" if left else "left", fontsize=6.5, color=sensitivity.INK, zorder=5,
                      bbox=dict(facecolor=sensitivity.SURFACE, edgecolor="none", pad=0.8, alpha=0.9))
    # c: AUC against the focal radius; r = 0 is the unsmoothed index
    raw_auc = {r["cls"]: r["auc_vs_background"] for r in table if r["panel"] == "NDFI, unsmoothed"}
    curves = {k: [(0.0, raw_auc[k])] for k in layers}
    for r, name in radii:
        data = full(name)
        for k in layers:
            a = auc(data[sample[k]], data[sample["Background land"]], ctx.direction)
            curves[k].append((r, a))
            table.append(dict(panel="AUC vs radius", cls=k, radius_m=r, auc_vs_background=a, background=background,
                              background_km2=bg_km2, background_sample=int(bg_idx.size)))
        del data
    for k, pts in curves.items():
        xs, ys = zip(*pts)
        ax_c.plot(xs, ys, color=colors[k], lw=1.6, marker="o", ms=3.2, mec=sensitivity.SURFACE, mew=0.5, zorder=3)
    ax_c.axhline(0.5, color=sensitivity.AXIS, lw=0.8, zorder=1)
    ax_c.text(0.02, 0.5, "No Separation", transform=ax_c.get_yaxis_transform(), ha="left", va="bottom",
              fontsize=6.5, color=sensitivity.INK)
    ax_c.axvline(r_best, color=sensitivity.AXIS, lw=0.8, zorder=1)
    ax_c.annotate(f"Best Map\nr = {r_best:g} m", (r_best, 0.2), xycoords=("data", "axes fraction"), xytext=(-4, 0),
                  textcoords="offset points", ha="right", va="bottom", fontsize=6.5, color=sensitivity.INK)
    ax_c.set_ylim(0.45, 1.0)
    rmax = max(r for r, _ in radii)
    ax_c.set_xlim(-0.4, rmax + 0.4)
    ax_c.set_xticks([0] + list(range(2, int(rmax) + 1, 2)))
    ax_c.set_xlabel("Focal mean radius r (m); 0 = unsmoothed")
    ax_c.set_ylabel("AUC")
    if shared:  # panel b also shows the rescaled 0-1 values the threshold is applied to (same quantity, exact map)
        lo_b, hi_b = bounds
        top = ax_b.secondary_xaxis("top", functions=(lambda x: (x - lo_b) / (hi_b - lo_b),
                                                     lambda u: lo_b + u * (hi_b - lo_b)))
        top.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        top.set_xlabel("Rescaled 0–1, as thresholded", fontsize=7, color=sensitivity.INK, labelpad=3)
        top.tick_params(labelsize=6.5, colors=sensitivity.INK, labelcolor=sensitivity.INK)
    for ax, letter in ((ax_a, "a"), (ax_b, "b"), (ax_c, "c")):  # panel letters only; the caption explains them
        ax.text(0.02, 0.98, letter, transform=ax.transAxes, ha="left", va="top", fontweight="bold", fontsize=10,
                color=sensitivity.INK)
    where = "Whole Scene" if background == "scene" else "Evaluation Area"
    ha = lambda n_px: n_px * pixel_area / 1e4  # noqa: E731 - hectares
    handles = [Line2D([], [], color=colors[k], lw=1.8) for k in layers]
    handles.append(Patch(facecolor=FIG7_BG_FILL, edgecolor=FIG7_BG_EDGE, linewidth=0.6))
    labels = [f"Reported {k.split()[0].title()} Flooding\n{sample[k].size:,} px · {ha(sample[k].size):.2f} ha"
              for k in layers]
    labels.append(f"Other Land, {where}\n{bg_all.size:,} px · {ha(bg_all.size):,.0f} ha "
                  f"({bg_idx.size:,}-px sample)")
    fig.legend(handles, labels, loc="outside lower center", ncol=len(handles), handlelength=1.8,
               columnspacing=2.2, frameon=False)
    LOG.info("fig7: background = other land of the %s (%.2f km2, %d-pixel sample); AUC raw / r = %g m: %s",
             where.lower(), bg_km2, bg_idx.size, r_best,
             ", ".join(f"{k} {curves[k][0][1]:.3f} / {dict(curves[k])[r_best]:.3f}" for k in layers))
    return fig, table


# --------------------------------------------------------------------------
# 8. Detection against feature size
# --------------------------------------------------------------------------
def firth_logit(x, y, n, iters=200):
    """Bias-reduced (Firth) logistic regression of ``y`` successes out of ``n`` on ``x``.

    Returns
    -------
    numpy.ndarray
        ``(intercept, slope)``; finite even under complete separation.

    References
    ----------
    .. [1] Firth, D. (1993). Biometrika 80(1), 27-38
    .. [2] Heinze, G., Schemper, M. (2002). Stat. Med. 21(16), 2409-2419
    """
    X = np.column_stack([np.ones(len(x)), np.asarray(x, float)])
    y, n = np.asarray(y, float), np.asarray(n, float)
    beta = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        w = n * p * (1 - p)
        info = X.T @ (X * w[:, None]) + 1e-12 * np.eye(2)
        inv = np.linalg.inv(info)
        h = w * np.einsum("ij,jk,ik->i", X, inv, X)  # leverages
        step = inv @ (X.T @ (y - n * p + h * (0.5 - p)))  # Firth-modified score
        norm = np.abs(step).max()
        if norm > 5:  # damp the first iterations
            step *= 5 / norm
        beta += step
        if norm < 1e-9:
            break
    return beta


def fig_detection_vs_size(ctx, ranking, weight, top, rng, n_boot=1000):
    """Detection share of each feature among the top maps against its area, with a logistic fit."""
    import matplotlib.pyplot as plt
    c = ctx.feature_counts()
    best = ctx.best(ranking, weight, top)
    order = {str(p): i for i, p in enumerate(ctx.paths)}
    rows_i = [order[str(consensus.map_path(r, ctx.overlap_dir))] for r in best]
    n = len(rows_i)
    keep = [i for i, (nm, _) in enumerate(c["feats"]) if ranking == "combined" or nm == ranking]
    tp, nv = c["tp"][rows_i][:, keep], c["nv"][rows_i][:, keep]
    share = np.divide(tp, nv, out=np.zeros_like(tp), where=nv > 0)
    detected = ((tp > 0) & (100 * share > ctx.fmin)).sum(axis=0)
    area = c["area"][keep]
    layer = [c["feats"][i][0] for i in keep]
    x = np.log10(np.maximum(area, 1e-3))
    beta = firth_logit(x, detected, np.full(len(x), n))
    a50 = 10 ** (-beta[0] / beta[1]) if beta[1] > 0 else float("nan")
    grid = np.linspace(x.min() - 0.2, x.max() + 0.2, 200)
    curves, a50s = [], []
    for _ in range(n_boot):  # bootstrap over features
        s = rng.integers(0, len(x), len(x))
        b = firth_logit(x[s], detected[s], np.full(len(s), n))
        curves.append(1 / (1 + np.exp(-(b[0] + b[1] * grid))))
        a50s.append(10 ** (-b[0] / b[1]) if b[1] > 0 else np.nan)
    band = np.nanpercentile(np.array(curves), [2.5, 97.5], axis=0)
    ci = np.nanpercentile(np.array(a50s), [2.5, 97.5]) if np.isfinite(a50s).any() else [np.nan, np.nan]
    LOG.info("detection vs size (%s, top %d): 50%% detection at %.0f m2 (95%% CI %.0f-%.0f m2)", ranking, n, a50,
             ci[0], ci[1])

    fig, ax = plt.subplots(figsize=(3.6, 2.8), layout="constrained")
    ax.fill_between(10 ** grid, 100 * band[0], 100 * band[1], color=sensitivity.GRID, lw=0, zorder=1)
    ax.plot(10 ** grid, 100 / (1 + np.exp(-(beta[0] + beta[1] * grid))), color=sensitivity.INK, lw=1.1, zorder=2)
    for li, nm in enumerate(ctx.names):
        m = np.array([lay == nm for lay in layer])
        if m.any():
            ax.scatter(area[m], 100 * detected[m] / n, s=14, color=sensitivity.LAYER_COLORS[li], lw=0.6,
                       edgecolor=sensitivity.SURFACE, zorder=4, label=nm.replace("_", " "))
    mmu = best[0]["min_area_m2"]
    ax.axvline(mmu, color=sensitivity.AXIS, lw=0.7, zorder=1)
    ax.annotate(f"min. area of\nbest map ({mmu:g} m²)", (mmu, 0.5), xycoords=("data", "axes fraction"),
                xytext=(3, 0), textcoords="offset points", fontsize=6, color=sensitivity.MUTED, va="center")
    if np.isfinite(a50):
        ax.plot([a50], [50], marker="o", ms=5, mfc=sensitivity.SURFACE, mec=sensitivity.INK, mew=1.0, zorder=5)
        ax.annotate(f"50 % at {a50:.0f} m²\n(95 % CI {ci[0]:.0f}–{ci[1]:.0f})", (a50, 50), xytext=(6, -14),
                    textcoords="offset points", fontsize=6.5, color=sensitivity.INK, zorder=6)
    ax.set_xscale("log")
    ax.set_ylim(-4, 104)
    ax.set_xlabel("Observed feature area on the grid (m²)")
    ax.set_ylabel(f"Detected by top {n} maps (%)")
    ax.legend(loc="lower right", handletextpad=0.3)
    table = [dict(layer=lay, feature=c["feats"][i][1], area_m2=float(a), detected_by=int(d), of=n,
                  detected_share=float(d / n)) for lay, i, a, d in zip(layer, keep, area, detected)]
    table.append(dict(layer="fit", feature="", area_m2=a50, detected_by="", of=n,
                      detected_share=f"A50 95% CI {ci[0]:.1f}-{ci[1]:.1f} m2; intercept {beta[0]:.4f}, "
                                     f"slope per log10(m2) {beta[1]:.4f}"))
    return fig, table


# --------------------------------------------------------------------------
# 9. Ranking stability under resampling of the observations
# --------------------------------------------------------------------------
def bootstrap_ranking(ctx, ranking, weight, rng, n_boot=1000):
    """Re-rank every map on resampled observations.

    Returns
    -------
    dict
        ``scores`` (full data, per map), ``order`` (maps by full-data score),
        ``winners`` (map index per resample) and ``ranks`` (resample x top-10
        ranks of the full-data top 10).
    """
    c = ctx.feature_counts()
    keep = np.array([i for i, (nm, _) in enumerate(c["feats"]) if ranking == "combined" or nm == ranking])
    tp, nv = c["tp"][:, keep], c["nv"][:, keep]
    fa = np.array([r[f"{ctx.prefix(ranking)}_false_alarm_pct"] for r in ctx.rows])
    names = np.array([r["map_file"] for r in ctx.rows])
    tie = np.lexsort((names, fa))  # overlap's tie-break order: lower false alarm, then file name
    layer_of = np.array([c["feats"][i][0] for i in keep])

    def score(wts):  # wts: (B, F) resampling counts -> (B, M) scores
        hit = 100 * (wts @ tp.T) / np.maximum(wts @ nv.T, 1e-9)
        return hit - weight * fa[None, :]

    full = score(np.ones((1, len(keep))))[0]
    order = tie[np.argsort(-full[tie], kind="stable")]  # full-data ranking
    top10 = order[:10]
    winners, ranks = [], []
    for start in range(0, n_boot, 100):  # in blocks to bound memory
        b = min(100, n_boot - start)
        wts = np.zeros((b, len(keep)))
        for nm in np.unique(layer_of):  # stratified: resample within each layer
            cols = np.flatnonzero(layer_of == nm)
            draws = rng.integers(0, cols.size, (b, cols.size))
            for j in range(b):
                wts[j] += np.bincount(cols[draws[j]], minlength=len(keep))
        s = score(wts)
        st = s[:, tie]
        winners.extend(tie[np.argmax(st, axis=1)])  # first maximum in tie-break order
        ranks.append(1 + (s[:, :, None] > s[:, None, top10]).sum(axis=1))  # rank of each top-10 map
    return dict(scores=full, order=order, winners=np.array(winners), ranks=np.vstack(ranks), top10=top10)


def fig_ranking_stability(ctx, ranking, weight, rng, n_boot=1000):
    """Rank spread and win share of the ten best maps; parameter values chosen by the resampled winners."""
    import matplotlib.pyplot as plt
    res = bootstrap_ranking(ctx, ranking, weight, rng, n_boot)
    top10, ranks, winners = res["top10"], res["ranks"], res["winners"]
    win_share = {m: float(np.mean(winners == m)) for m in top10}
    LOG.info("ranking stability (%s, W = %g, %d resamples): the best map wins %.0f%%; a top-10 map wins %.0f%%",
             ranking, weight, n_boot, 100 * win_share[top10[0]], 100 * np.isin(winners, top10).mean())
    fig = plt.figure(figsize=(7.2, 3.3), layout="constrained")
    gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1])
    ax = fig.add_subplot(gs[:, 0])
    y = np.arange(len(top10))[::-1]
    for yy, j in zip(y, range(len(top10))):
        rk = ranks[:, j]
        q = np.percentile(rk, [5, 25, 50, 75, 95])
        ax.plot([q[0], q[4]], [yy, yy], color=sensitivity.AXIS, lw=1.0, solid_capstyle="round")
        ax.plot([q[1], q[3]], [yy, yy], color=FLOOD_COLOR, lw=4.0, solid_capstyle="butt")
        ax.plot(q[2], yy, marker="|", ms=7, mew=1.6, color=sensitivity.INK)
        ax.text(1.01, yy, f"{100 * win_share[top10[j]]:.0f}%", transform=ax.get_yaxis_transform(), va="center",
                fontsize=6.5, color=sensitivity.INK2)
    ax.set_yticks(y, [f"{i + 1}. {_label(ctx.rows[m])}" for i, m in enumerate(top10)])
    ax.tick_params(axis="y", length=0)
    ax.set_xscale("log")
    ax.set_xlabel(f"Rank among {len(ctx.rows)} maps over {n_boot} resamples (box 25–75 %, line 5–95 %)")
    ax.set_title("Ten best maps (full data); right: share of resamples won", color=sensitivity.INK, loc="left",
                 fontsize=7)
    ax.grid(axis="y", visible=False)
    table = [dict(rank_full=i + 1, map_file=ctx.rows[m]["map_file"], win_share=win_share[m],
                  rank_median=float(np.median(ranks[:, i])), rank_p05=float(np.percentile(ranks[:, i], 5)),
                  rank_p95=float(np.percentile(ranks[:, i], 95))) for i, m in enumerate(top10)]
    for gi, param in enumerate(sensitivity.PRIMARY):  # parameter values of the resampled winners
        axp = fig.add_subplot(gs[gi, 1])
        vals = np.array([ctx.rows[m][param] for m in winners])
        uniq = np.unique([r[param] for r in ctx.rows])
        freq = np.array([np.mean(vals == u) for u in uniq])
        pos = np.arange(len(uniq))
        axp.bar(pos, 100 * freq, width=0.8, color=FLOOD_COLOR, edgecolor=sensitivity.SURFACE, linewidth=0.6)
        step = max(1, len(uniq) // 8)
        axp.set_xticks(pos[::step], [f"{u:g}" for u in uniq[::step]])
        axp.set_ylabel("% of wins", fontsize=6.5)
        axp.set_xlabel(sensitivity.LABELS[param], fontsize=6.5, labelpad=1)
        axp.grid(axis="x", visible=False)
        for u, f in zip(uniq, freq):
            table.append(dict(parameter=param, value=u, winner_share=f))
    return fig, table


# --------------------------------------------------------------------------
# 10. Example maps for several weights
# --------------------------------------------------------------------------
def fig_weight_examples(ctx, ranking, weights):
    """The observation area as mapped by the best map for each false-alarm weight."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    sensitivity._style()
    r0, r1, c0, c1 = ctx.obs.window
    back = ctx.window_of("mean_before.tif")
    if back is not None:
        back = back.astype(np.float32)
        if np.nanmedian(back) > 0:  # linear power: to dB
            with np.errstate(divide="ignore", invalid="ignore"):
                back = 10 * np.log10(back)
        back[~np.isfinite(back)] = np.nan
        lo, hi = np.nanpercentile(back, [2, 98])
    x0, dx, _, y0, _, dy = ctx.obs.transform
    ext = (x0, x0 + (c1 - c0) * dx, y0 + (r1 - r0) * dy, y0)
    fig, axes = plt.subplots(1, len(weights), figsize=(7.2, 7.2 / len(weights) + 0.9), squeeze=False,
                             layout="constrained")
    table = []
    prefix = ctx.prefix(ranking)
    for ax, w in zip(axes[0], weights):
        row = ctx.best(ranking, w)[0]
        codes = raster.read_window(consensus.map_path(row, ctx.overlap_dir), r0, r1, c0, c1).data
        if back is not None:
            ax.imshow(back, cmap="gray", vmin=lo, vmax=hi, extent=ext, alpha=0.45, interpolation="nearest",
                      rasterized=True)
        ax.imshow(np.ma.masked_where(codes != ndfi.PERMANENT_WATER, codes), cmap=ListedColormap([consensus.WATER_COLOR]),
                  extent=ext, interpolation="nearest", rasterized=True)
        ax.imshow(np.ma.masked_where(codes != ndfi.FLOOD, codes), cmap=ListedColormap([FLOOD_COLOR]), extent=ext,
                  interpolation="nearest", rasterized=True)
        consensus.draw_outlines(ax, ctx.layers, ctx.epsg, 0.7)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_color(sensitivity.AXIS)
        hit, fa = row[f"{prefix}_hit_pct"], row[f"{prefix}_false_alarm_pct"]
        ax.set_title(f"W = {w:g}", color=sensitivity.INK, loc="left")
        ax.text(0.0, -0.02, f"{_label(row)}\nhit {hit:.0f} %, false alarm {fa:.0f} %", transform=ax.transAxes,
                va="top", fontsize=6.5, color=sensitivity.INK2)
        table.append(dict(W=w, map_file=row["map_file"], hit_pct=hit, false_alarm_pct=fa,
                          **{p: row[p] for p in sensitivity.PRIMARY}))
    consensus._scale_bar(axes[0, 0], ext)
    handles = [Patch(fc=FLOOD_COLOR), Patch(fc=consensus.WATER_COLOR)] + \
        [Line2D([], [], color=consensus.OUTLINE_COLORS[i % 3], lw=1.2) for i in range(len(ctx.layers))]
    fig.legend(handles, ["Mapped flood", "Permanent water"] + [nm.replace("_", " ") for nm in ctx.names],
               loc="outside upper center", ncol=len(handles), handlelength=1.4)
    return fig, table


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def make_figures(overlap_dir, out_dir=None, ranking="combined", weight=1.0, top=20, weights=(1.0, 2.5, 3.0),
                 n_boot=1000, seed=0, shapefiles=None, formats=("pdf", "png"), jobs=4, background="scene",
                 figures=(7, 8, 9, 10)):
    """Write figures 7-10 and their tables; returns ``{name: [paths]}``.

    Parameters
    ----------
    overlap_dir : str or pathlib.Path
        Output folder of :mod:`capella_flood.overlap`.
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
        Random seed (reproducible figures; each figure draws from its own stream, so making
        one figure alone gives the same result as making all of them).
    background : {"scene", "area"}, default "scene"
        Other land compared with the observations in figure 7.
    figures : tuple of int
        Which of figures 7-10 to make.
    """
    import matplotlib
    matplotlib.use("Agg")
    sensitivity._style()
    ctx = Context(overlap_dir, shapefiles)
    ctx.prefix(ranking)  # validate
    out_dir = Path(out_dir) if out_dir else Path(overlap_dir) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    rngs = dict(zip((7, 8, 9), (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))))  # one per figure
    written = {}

    def emit(name, result):
        if result is None:
            return
        fig, table = result
        written[name] = sensitivity._save(fig, out_dir, name, formats)
        sensitivity._write_table(out_dir / f"{name}.csv", table)
        written[name].append(str(out_dir / f"{name}.csv"))
        LOG.info("wrote %s", name)

    if 7 in figures:
        emit("fig7_separability", fig_separability(ctx, ranking, weight, rngs[7], background))
    if 8 in figures or 9 in figures:
        ctx.feature_counts(jobs)
    if 8 in figures:
        emit("fig8_detection_vs_size", fig_detection_vs_size(ctx, ranking, weight, top, rngs[8], n_boot))
    if 9 in figures:
        emit("fig9_ranking_stability", fig_ranking_stability(ctx, ranking, weight, rngs[9], n_boot))
    if 10 in figures:
        emit("fig10_weight_examples", fig_weight_examples(ctx, ranking, weights))
    return written


def main(argv=None):
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Diagnostic figures 7-10 of a scored sweep",
                                 epilog="example: python -m capella_flood.diagnostics results/event1/overlap -w 2.5")
    ap.add_argument("overlap_dir", help="output folder of capella_flood.overlap")
    ap.add_argument("-o", "--out", help="figure folder (default <overlap_dir>/figures)")
    ap.add_argument("--ranking", default="combined", help="'combined' (default) or a layer name")
    ap.add_argument("-w", "--weight", type=float, default=1.0, help="false-alarm weight W of the ranking (default 1)")
    ap.add_argument("-n", "--top", type=int, default=20, help="best maps used for detection vs size (default 20)")
    ap.add_argument("--weights", type=float, nargs="+", default=[1.0, 2.5, 3.0],
                    help="W values of the example maps (default 1 2.5 3)")
    ap.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples (default 1000)")
    ap.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    ap.add_argument("-s", "--shapefiles", nargs="+", help="observation shapefiles (default: from the overlap run)")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"], help="figure formats (default pdf png)")
    ap.add_argument("-j", "--jobs", type=int, default=4, help="maps read in parallel (default 4)")
    ap.add_argument("--figures", type=int, nargs="+", default=[7, 8, 9, 10], choices=[7, 8, 9, 10],
                    help="figures to make (default: all four)")
    ap.add_argument("--background", choices=BACKGROUNDS, default="scene",
                    help="other land compared with the observations in figure 7: the whole scene (default) or "
                         "the evaluation area only")
    a = ap.parse_args(argv)
    workflow.configure_console_logging()
    make_figures(a.overlap_dir, a.out, a.ranking, a.weight, a.top, tuple(a.weights), a.bootstrap, a.seed,
                 a.shapefiles, tuple(a.formats), a.jobs, a.background, tuple(a.figures))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
