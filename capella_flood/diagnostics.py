"""Diagnostic figures for a scored sweep: separability, detection limit, ranking stability, examples.

Complements :mod:`capella_flood.sensitivity` (figures 1-6) with four figures
that look at the observations themselves::

    python -m capella_flood.diagnostics results/event1/overlap
    python -m capella_flood.diagnostics results/event1/overlap -w 2.5 --top 20 --weights 1 2.5 3

Figures (in ``<overlap folder>/figures``, PDF + PNG, each with its data as CSV)
--------------------------------------------------------------------------------
7. ``fig7_separability``: distribution of the flood index (NDFI) inside the
   observed features and on the unobserved land around them, unsmoothed and
   after the focal mean of the best map (with its threshold), and the
   separability (AUC) for every swept radius. AUC is the probability that a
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


def _classes(ctx, codes):
    """Pixel classes in the window: each layer's features, and unobserved land (background)."""
    valid = (codes != ndfi.MASKED) & ctx.obs.area
    land = valid & (codes != ndfi.PERMANENT_WATER)
    out = {nm.replace("_", " "): ctx.obs.masks[nm] & land for nm in ctx.names}
    out["Background land"] = land & ~ctx.obs.union
    return out


def fig_separability(ctx, ranking, weight, rng):
    """Index histograms (raw and smoothed at the best radius) and AUC against the focal radius."""
    import matplotlib.pyplot as plt
    best = ctx.best(ranking, weight)[0]
    raw = ctx.window_of("ndfi_raw.tif")
    radii = sorted((float(m.group(1)), p.name) for p in ctx.sweep_dir.glob("ndfi_norm_r*.tif")
                   if (m := re.match(r"ndfi_norm_r([-\d.e+]+)\.tif$", p.name)))
    r_best = best["focal_radius_m"]
    smooth_name = next((n for r, n in radii if r == r_best), None)
    if raw is None or smooth_name is None:
        LOG.warning("fig7 skipped: the sweep folder has no ndfi_raw.tif / ndfi_norm_r%g.tif "
                    "(run the sweep with outputs.write_intermediates: true)", r_best)
        return None
    codes = raster.read_window(consensus.map_path(best, ctx.overlap_dir), *ctx.obs.window).data
    classes = _classes(ctx, codes)
    bg_idx = np.flatnonzero(classes["Background land"].ravel())
    if bg_idx.size > 300_000:  # a fixed random sample keeps the AUC fast and the histogram smooth
        bg_idx = rng.choice(bg_idx, 300_000, replace=False)
    sample = {k: (np.flatnonzero(m.ravel()) if k != "Background land" else bg_idx) for k, m in classes.items()}
    colors = {k: (sensitivity.LAYER_COLORS[i] if k != "Background land" else BACKGROUND_COLOR)
              for i, k in enumerate(classes)}

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.32, width_ratios=[1, 1, 1.05]))
    table = []
    smooth = ctx.window_of(smooth_name)
    for ax, (data, title) in zip(axes[:2], ((raw, "NDFI, unsmoothed"),
                                            (smooth, f"NDFI after focal mean, r = {r_best:g} m"))):
        vals = {k: data.ravel()[i] for k, i in sample.items()}
        pooled = np.concatenate([v[np.isfinite(v)] for v in vals.values()])
        lo, hi = np.percentile(pooled, [0.5, 99.5])
        bins = np.linspace(lo, hi, 70)
        for k, v in vals.items():
            v = v[np.isfinite(v)]
            dens, edges = np.histogram(v, bins=bins, density=True)  # central 99 % of all values shown
            ax.stairs(dens, edges, color=colors[k], lw=1.3 if k != "Background land" else 1.0,
                      fill=k == "Background land", alpha=1.0 if k != "Background land" else 0.25)
            if k != "Background land":
                table.append(dict(panel=title, cls=k, n_pixels=v.size, median=float(np.median(v)),
                                  auc_vs_background=auc(v, vals["Background land"], ctx.direction)))
        ax.set_title(title, color=sensitivity.INK, loc="left")
        ax.set_xlabel("NDFI" + (" (rescaled 0–1)" if data is smooth else ""))
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", visible=False)
        lines = [f"AUC {k.split()[0].lower()} {auc(vals[k], vals['Background land'], ctx.direction):.2f}"
                 for k in vals if k != "Background land"]
        ax.text(0.98 if ctx.direction == "low" else 0.02, 0.97, "\n".join(lines), transform=ax.transAxes,
                ha="right" if ctx.direction == "low" else "left", va="top", fontsize=6, color=sensitivity.INK2)
    thr = best.get("threshold")
    if isinstance(thr, float) and np.isfinite(thr):  # the best map's threshold (same rescaled units)
        axes[1].axvline(thr, color=sensitivity.INK, lw=0.8)
        axes[1].annotate(f"threshold\n(k = {best['k']:g})", (thr, 1), xycoords=("data", "axes fraction"),
                         xytext=(3, -3), textcoords="offset points", va="top", fontsize=6, color=sensitivity.INK,
                         bbox=dict(facecolor=sensitivity.SURFACE, edgecolor="none", pad=0.8, alpha=0.85))
    axes[0].set_ylabel("Density")
    # AUC against the radius
    ax = axes[2]
    curves = {k: [] for k in classes if k != "Background land"}
    for r, name in radii:
        d = ctx.window_of(name).ravel()
        for k in curves:
            a = auc(d[sample[k]], d[sample["Background land"]], ctx.direction)
            curves[k].append(a)
            table.append(dict(panel="AUC vs radius", cls=k, radius_m=r, auc_vs_background=a))
    for k, ys in curves.items():
        ax.plot([r for r, _ in radii], ys, color=colors[k], lw=1.4, marker="o", ms=2.6)
    ax.axvline(r_best, color=sensitivity.AXIS, lw=0.7, zorder=1)
    ax.axhline(0.5, color=sensitivity.AXIS, lw=0.7, zorder=1)
    ax.set_xlabel("Focal radius r (m)")
    ax.set_ylabel("AUC vs background land")
    ax.set_title("Separability", color=sensitivity.INK, loc="left")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=colors[k], lw=1.4) for k in curves] + [Patch(fc=BACKGROUND_COLOR, alpha=0.4)]
    fig.legend(handles, list(curves) + ["Background land"], loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, 0.98), handlelength=1.6)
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
                 n_boot=1000, seed=0, shapefiles=None, formats=("pdf", "png"), jobs=4):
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
        Random seed (reproducible figures).
    """
    import matplotlib
    matplotlib.use("Agg")
    sensitivity._style()
    ctx = Context(overlap_dir, shapefiles)
    ctx.prefix(ranking)  # validate
    out_dir = Path(out_dir) if out_dir else Path(overlap_dir) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    written = {}

    def emit(name, result):
        if result is None:
            return
        fig, table = result
        written[name] = sensitivity._save(fig, out_dir, name, formats)
        sensitivity._write_table(out_dir / f"{name}.csv", table)
        written[name].append(str(out_dir / f"{name}.csv"))
        LOG.info("wrote %s", name)

    emit("fig7_separability", fig_separability(ctx, ranking, weight, rng))
    ctx.feature_counts(jobs)
    emit("fig8_detection_vs_size", fig_detection_vs_size(ctx, ranking, weight, top, rng, n_boot))
    emit("fig9_ranking_stability", fig_ranking_stability(ctx, ranking, weight, rng, n_boot))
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
    a = ap.parse_args(argv)
    workflow.configure_console_logging()
    make_figures(a.overlap_dir, a.out, a.ranking, a.weight, a.top, tuple(a.weights), a.bootstrap, a.seed,
                 a.shapefiles, tuple(a.formats), a.jobs)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
