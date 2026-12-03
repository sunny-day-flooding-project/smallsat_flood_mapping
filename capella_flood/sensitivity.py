"""Sensitivity figures for a parameter sweep scored with :mod:`capella_flood.overlap`.

Reads ``overlap_all.csv`` (one row per flood map: sweep parameters plus hit,
false-alarm and agreement scores per observation layer) and writes
publication-ready figures (PDF + PNG) with the data behind each one as CSV::

    python -m capella_flood.sensitivity results/event1/overlap

Figures
-------
1. ``fig1_response_surfaces``: the score over focal radius *r* x threshold
   coefficient *k*, one panel per minimum area, one row per layer (best
   value over any other swept parameter). Shows where the good region lies
   and how flat it is.
2. ``fig2_profiles``: for each value of each primary parameter, the best
   map with that value fixed (its score, hit rate and false-alarm rate): how
   much is lost if the parameter is set to a given value and the others are
   re-tuned. (A median over all other parameters would mostly reflect the
   extreme *k* values and hide *r* and the minimum area.)
3. ``fig3_variance_decomposition``: first-order and total sensitivity
   indices of every swept parameter. On a full-factorial sweep these are the
   exact ANOVA (Sobol') decomposition of the score's variance: the
   first-order index is the share explained by the parameter alone, the
   total index adds all its interactions.
4. ``fig4_tradeoff``: hit rate against false-alarm rate for every map,
   coloured by *k*, with the Pareto front and the maps selected by false-alarm
   weights W = 1, 2, 3 (``score = hit - W x false alarm``; iso-score lines
   have slope W).
5. ``fig5_weight_sensitivity``: the winning map's hit and false-alarm rates
   and its parameters as W grows: which settings each weighting selects, and
   over which range of W they stay optimal.
6. ``fig6_layer_agreement``: the score of every map for the first two
   layers, against each other: do the settings that suit one kind of
   observation suit the other?

Scores
------
The score is ``hit_pct - W * false_alarm_pct`` (``--weight``, default 1 =
TSS), or any other metric of the overlap tables (``--metric``). "Combined"
is the union of all layers (``all_`` columns) or the mean of the per-layer
scores (``--combine mean``), as in :mod:`capella_flood.overlap`.

References
----------
.. [1] Sobol', I. M. (2001). Global sensitivity indices for nonlinear mathematical models and their
       Monte Carlo estimates. Math. Comput. Simul. 55(1-3), 271-280.
       doi:10.1016/S0378-4754(00)00270-6
.. [2] Saltelli, A., Ratto, M., Andres, T., Campolongo, F., Cariboni, J., Gatelli, D., Saisana, M.,
       Tarantola, S. (2008). Global Sensitivity Analysis: The Primer. Wiley, Chichester
.. [3] Allouche, O., Tsoar, A., Kadmon, R. (2006). J. Appl. Ecol. 43(6), 1223-1232 (TSS)
"""

from __future__ import annotations  # postpone annotation evaluation

import argparse  # command-line interface
import csv  # tables
import json  # overlap summary
import logging  # progress messages
from pathlib import Path  # filesystem paths

import numpy as np  # array maths

from . import overlap, workflow  # front / weights helpers, sweep keys and logging

LOG = logging.getLogger("capella_flood.sensitivity")  # explicit: __name__ is "__main__" under python -m

PRIMARY = ("focal_radius_m", "k", "min_area_m2")  # parameters shown in every figure
LABELS = {"focal_radius_m": "Focal radius r (m)", "k": "Threshold coefficient k",
          "min_area_m2": "Minimum area (m²)", "max_slope_deg": "Maximum slope (°)",
          "water_buffer_m": "Water buffer (m)"}
SHORT = {"focal_radius_m": "r", "k": "k", "min_area_m2": "Min. area", "max_slope_deg": "Max. slope",
         "water_buffer_m": "Water buffer"}

# Colours (reference data-viz palette, light mode). Layers are categorical slots 1-3, which the
# palette validates for all pairs (CVD dE >= 9.2, normal-vision dE >= 24); magnitudes use the
# single-hue blue ramp; text and chrome use the neutral inks.
LAYER_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")  # blue, orange, aqua
BLUE_RAMP = ("#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
             "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b")  # steps 100-700
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"  # primary, secondary and muted text
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"  # hairlines, baselines, print surface
EMPTY = "#f0efec"  # cells without data


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
class Sweep:
    """Columns of ``overlap_all.csv`` as arrays, with the layers and swept parameters.

    Attributes
    ----------
    cols : dict
        Column name -> numpy array (floats; strings for text columns).
    layers : list of (str, str)
        ``(label, column prefix)``: each observation layer, then "Combined".
    params : list of str
        Swept parameters (more than one value), in sweep order.
    """

    def __init__(self, overlap_dir, combine="union"):
        overlap_dir = Path(overlap_dir)
        table = overlap_dir / "overlap_all.csv" if overlap_dir.is_dir() else overlap_dir
        with open(table, newline="") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            raise ValueError(f"{table} has no rows")
        if "threshold" in rows[0]:  # maps missing from sweep_results.csv: left-overs of another run
            stale = [r for r in rows if not r["threshold"]]
            if stale and len(stale) < len(rows):
                LOG.warning("dropping %d of %d rows without a sweep threshold (maps of an earlier run; rerun "
                            "capella_flood.overlap to refresh the table)", len(stale), len(rows))
                rows = [r for r in rows if r["threshold"]]
        self.n = len(rows)
        self.cols = {}
        for key in rows[0]:
            vals = [r[key] for r in rows]
            try:
                self.cols[key] = np.array([float(v) if v not in ("", "nan") else np.nan for v in vals])
            except ValueError:  # text column (file names, paths, run)
                self.cols[key] = np.array(vals)
        summary = (overlap_dir / "overlap_summary.json") if overlap_dir.is_dir() else None
        names = None
        if summary is not None and summary.exists():
            names = json.loads(summary.read_text()).get("settings", {}).get("names")
        if not names:  # infer: <name>_hit_pct columns other than all_ / mean_
            names = [c[:-len("_hit_pct")] for c in rows[0] if c.endswith("_hit_pct")
                     and not c.startswith(("all_", "mean_"))]
        self.layers = [(n.replace("_", " "), n) for n in names]
        self.layers.append(("Combined" + (" (mean)" if combine == "mean" else ""),
                            "all" if combine == "union" else "mean"))
        self.params = [p for p in workflow.SWEEP_KEYS if p in self.cols and len(np.unique(self.cols[p])) > 1]
        missing = [p for p in PRIMARY if p not in self.params]
        if missing:
            raise ValueError(f"the sweep does not vary {missing}; these figures need r, k and min_area_m2 swept")
        n_grid = int(np.prod([len(np.unique(self.cols[p])) for p in self.params]))
        self.factorial = n_grid == self.n and len({tuple(self.cols[p][i] for p in self.params)
                                                   for i in range(self.n)}) == self.n
        if not self.factorial:
            LOG.warning("the maps do not form a full-factorial grid (%d maps, %d grid cells); sensitivity "
                        "indices are approximate", self.n, n_grid)

    def values(self, param):
        """Sorted unique values of a parameter."""
        return np.unique(self.cols[param])

    def score(self, prefix, metric="TSS", weight=1.0):
        """Score per map: ``hit - W * false alarm`` for TSS, else the metric column."""
        if metric == "TSS":
            return self.cols[f"{prefix}_hit_pct"] - weight * self.cols[f"{prefix}_false_alarm_pct"]
        return self.cols[f"{prefix}_{metric}"]


def score_label(metric, weight):
    """Axis label of the score."""
    if metric != "TSS":
        return metric.replace("_pct", " (%)")
    return "TSS (hit − false alarm, %)" if weight == 1 else f"Score: hit − {weight:g} × false alarm (%)"


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def sensitivity_indices(y, factors):
    """First-order and total sensitivity indices on a (full-factorial) grid.

    Parameters
    ----------
    y : numpy.ndarray
        Response per grid point.
    factors : dict
        Parameter name -> value per grid point.

    Returns
    -------
    dict
        ``{name: (first_order, total)}``. First order:
        ``Var(E[y | x_i]) / Var(y)``; total: ``E[Var(y | x_~i)] / Var(y)``
        (the share of variance that disappears when every *other* parameter
        is fixed). Exact on a full-factorial grid with equal weights.

    References
    ----------
    .. [1] Sobol', I. M. (2001). Math. Comput. Simul. 55, 271-280
    .. [2] Saltelli, A. et al. (2008). Global Sensitivity Analysis: The Primer. Wiley (ch. 4)
    """
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    y = y[ok]
    total_var = y.var()
    out = {}
    for name in factors:
        x = np.asarray(factors[name])[ok]
        if total_var == 0:
            out[name] = (0.0, 0.0)
            continue
        _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
        means = np.bincount(inv, weights=y) / counts  # E[y | x_i]
        first = float(np.sum(counts * (means - y.mean()) ** 2) / y.size / total_var)
        others = [np.asarray(factors[o])[ok] for o in factors if o != name]
        if others:  # groups with every other parameter fixed
            key = np.unique(np.column_stack(others), axis=0, return_inverse=True)[1].ravel()
            n_g = np.bincount(key)
            m_g = np.bincount(key, weights=y) / n_g
            within = np.bincount(key, weights=(y - m_g[key]) ** 2)  # sum of squares within each group
            total = float(within.sum() / y.size / total_var)
        else:
            total = first
        out[name] = (first, total)
    return out


def weight_winners(sweep, prefix, weights):
    """Best map for each false-alarm weight (ties: lower false alarm, then file name).

    Returns
    -------
    list of dict
        One row per weight: ``W``, the winning map's index, hit, false
        alarm, TSS and parameters.
    """
    hit, fa = sweep.cols[f"{prefix}_hit_pct"], sweep.cols[f"{prefix}_false_alarm_pct"]
    names = sweep.cols.get("map_file", np.arange(sweep.n).astype(str))
    ok = np.flatnonzero(np.isfinite(hit) & np.isfinite(fa))
    order = ok[np.lexsort((names[ok], fa[ok]))]  # tie-break order: lower false alarm, then name
    out = []
    for w in weights:
        s = hit[order] - w * fa[order]
        i = int(order[int(np.argmax(s))])  # first maximum in tie-break order
        out.append(dict(W=float(w), index=i, hit_pct=float(hit[i]), false_alarm_pct=float(fa[i]),
                        TSS=float(hit[i] - fa[i]), **{p: float(sweep.cols[p][i]) for p in sweep.params}))
    return out


# --------------------------------------------------------------------------
# Plot helpers
# --------------------------------------------------------------------------
def _style():
    """Matplotlib settings for print: small sans text, hairline chrome, recessive grid."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "legend.frameon": False, "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


PUB_RC = {  # publication figures (7, 12 and the schematic): black axes, ticks, labels and text
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "text.color": INK, "axes.titlecolor": INK,
}


def publication(fn):
    """Decorator: build the figure with :data:`PUB_RC` on top of :func:`_style` (other figures keep their look)."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        import matplotlib as mpl
        with mpl.rc_context(PUB_RC):
            return fn(*args, **kwargs)
    return wrapper


def _ramp():
    """Sequential blue colormap (light = low, dark = high)."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP).with_extremes(bad=EMPTY)


def _save(fig, out_dir, name, formats, dpi=300):
    """Write a figure in every requested format (raster parts at ``dpi``); returns the paths."""
    paths = []
    for fmt in formats:
        path = Path(out_dir) / f"{name}.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        paths.append(str(path))
    import matplotlib.pyplot as plt
    plt.close(fig)
    return paths


def _write_table(path, rows):
    """Write dict rows to CSV (the data behind a figure)."""
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))  # union of the columns, first-seen order
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


def _fmt_value(v):
    """Tick / title text of a parameter value."""
    return f"{v:g}"


def _layer_legend(fig, sweep, y=1.0):
    """One legend row for the layer colours, above the panels."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, lw=1.6) for c in LAYER_COLORS[:len(sweep.layers)]]
    fig.legend(handles, [lab for lab, _ in sweep.layers], loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, y), handlelength=1.8, columnspacing=1.6)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig_response_surfaces(sweep, metric, weight):
    """Score over r x k, one column per minimum area, one row per layer."""
    import matplotlib.pyplot as plt
    rs, ks, areas = (sweep.values(p) for p in PRIMARY)
    n_rows, n_cols = len(sweep.layers), len(areas)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7.2, 0.4 + 1.45 * n_rows), sharex=True, sharey=True,
                             squeeze=False, gridspec_kw=dict(wspace=0.08, hspace=0.18, top=0.88))
    r_i = np.searchsorted(rs, sweep.cols["focal_radius_m"])
    k_i = np.searchsorted(ks, sweep.cols["k"])
    a_i = np.searchsorted(areas, sweep.cols["min_area_m2"])
    grids, table = [], []
    for li, (label, prefix) in enumerate(sweep.layers):
        y = sweep.score(prefix, metric, weight)
        z = np.full((len(areas), len(ks), len(rs)), -np.inf)
        np.maximum.at(z, (a_i, k_i, r_i), np.where(np.isfinite(y), y, -np.inf))  # best over other parameters
        z[np.isinf(z)] = np.nan
        grids.append(z)
        for a in range(len(areas)):
            for k in range(len(ks)):
                for r in range(len(rs)):
                    table.append(dict(layer=label, min_area_m2=areas[a], k=ks[k], focal_radius_m=rs[r],
                                      score=z[a, k, r]))
    vmax = np.nanmax([np.nanmax(g) for g in grids])
    vmin = max(0.0, np.nanmin([np.nanmin(g) for g in grids]))  # scores below 0 (worse than chance) share the lightest step
    cmap = _ramp()
    for li, ((label, _), z) in enumerate(zip(sweep.layers, grids)):
        best = np.unravel_index(np.nanargmax(z), z.shape)
        for a in range(n_cols):
            ax = axes[li, a]
            im = ax.imshow(np.ma.masked_invalid(z[a]), origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                           interpolation="nearest")
            ax.grid(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=0)
            if a == best[0]:  # best cell of this layer
                ax.plot(best[2], best[1], marker="o", ms=5.5, mfc="none", mec=SURFACE, mew=2.2)
                ax.plot(best[2], best[1], marker="o", ms=5.5, mfc="none", mec=INK, mew=1.0)
                right = best[2] > 0.6 * (len(rs) - 1)  # keep the label inside the panel
                ax.annotate(f"{z[best]:.0f}", (best[2], best[1]), xytext=(-5 if right else 5, 5),
                            textcoords="offset points", fontsize=6.5, color=INK, fontweight="bold",
                            ha="right" if right else "left")
            if li == 0:
                ax.set_title(f"{_fmt_value(areas[a])} m²", color=INK2)
            if a == 0:
                ax.set_ylabel(f"{label}\n\nk", color=INK2)
            if li == n_rows - 1:
                ax.set_xlabel("r (m)")
    r_ticks = [i for i, v in enumerate(rs) if float(v).is_integer() and int(v) % 2 == 0] or list(range(len(rs)))[::3]
    k_ticks = [i for i, v in enumerate(ks) if float(v).is_integer()] or list(range(len(ks)))[::4]
    axes[0, 0].set_xticks(r_ticks, [_fmt_value(rs[i]) for i in r_ticks])
    axes[0, 0].set_yticks(k_ticks, [_fmt_value(ks[i]) for i in k_ticks])
    fig.suptitle("Minimum flood area", y=0.965, color=INK2, fontsize=7)
    cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.015, aspect=30, extend="min" if vmin > np.nanmin(
        [np.nanmin(g) for g in grids]) else "neither")
    cb.set_label(score_label(metric, weight), color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    return fig, table


def fig_profiles(sweep, metric, weight):
    """Best map with each parameter value fixed: its score, hit rate and false-alarm rate."""
    import matplotlib.pyplot as plt
    rows_spec = [("score", score_label(metric, weight)), ("hit_pct", "Hit rate (%)"),
                 ("false_alarm_pct", "False-alarm rate (%)")]
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 5.4), sharex="col", squeeze=False,
                             gridspec_kw=dict(wspace=0.28, hspace=0.12, top=0.88))
    table = []
    for ci, param in enumerate(PRIMARY):
        x, vals = sweep.cols[param], sweep.values(param)
        for li, (label, prefix) in enumerate(sweep.layers):
            y = sweep.score(prefix, metric, weight)
            best = []  # index of the best map at each value
            for v in vals:
                cand = np.flatnonzero((x == v) & np.isfinite(y))
                best.append(int(cand[np.argmax(y[cand])]) if cand.size else -1)
            series = {"score": y, "hit_pct": sweep.cols[f"{prefix}_hit_pct"],
                      "false_alarm_pct": sweep.cols[f"{prefix}_false_alarm_pct"]}
            for ri, (what, _) in enumerate(rows_spec):
                ys = [series[what][i] if i >= 0 else np.nan for i in best]
                axes[ri, ci].plot(vals, ys, color=LAYER_COLORS[li], lw=1.4, marker="o", ms=2.6,
                                  solid_capstyle="round", solid_joinstyle="round")
            gbest = int(np.nanargmax(np.where(np.isfinite(y), y, -np.inf)))  # overall best: ringed
            axes[0, ci].plot(x[gbest], y[gbest], marker="o", ms=6, mfc="none", mec=LAYER_COLORS[li], mew=1.0)
            names = sweep.cols.get("map_file", np.array(["?"] * sweep.n))
            for v, i in zip(vals, best):
                table.append(dict(parameter=param, value=v, layer=label, best_map=str(names[i]) if i >= 0 else "",
                                  score=series["score"][i] if i >= 0 else np.nan,
                                  hit_pct=series["hit_pct"][i] if i >= 0 else np.nan,
                                  false_alarm_pct=series["false_alarm_pct"][i] if i >= 0 else np.nan,
                                  **{f"best_{p}": sweep.cols[p][i] if i >= 0 else np.nan
                                     for p in sweep.params if p != param}))
        for ri, (what, ylabel) in enumerate(rows_spec):
            ax = axes[ri, ci]
            if param == "min_area_m2":
                ax.set_xscale("log")
                ax.set_xticks(vals, [_fmt_value(v) for v in vals])
                ax.minorticks_off()
            if what != "score":
                ax.set_ylim(-2, 102)
            elif metric == "TSS":
                ax.axhline(0, color=AXIS, lw=0.6, zorder=1)
            if ci == 0:
                ax.set_ylabel(ylabel)
            if ri == 2:
                ax.set_xlabel(LABELS[param])
    _layer_legend(fig, sweep, y=0.925)
    fig.text(0.5, 0.965, "Each point: the best map with that parameter value fixed (all other parameters re-tuned); "
             "ring: overall best", ha="center", color=MUTED, fontsize=6.5)
    return fig, table


def fig_variance_decomposition(sweep, metric, weight):
    """First-order and total sensitivity indices per parameter and layer (horizontal bars)."""
    import matplotlib.pyplot as plt
    params = list(sweep.params)
    factors = {p: sweep.cols[p] for p in params}
    idx = {label: sensitivity_indices(sweep.score(prefix, metric, weight), factors) for label, prefix in sweep.layers}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.9 + 0.42 * len(params) * len(sweep.layers) / 1.6), sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    n_l = len(sweep.layers)
    bar_h = 0.8 / n_l
    ypos = np.arange(len(params))[::-1]
    table = []
    for ai, (which, title) in enumerate(((0, "First-order index (parameter alone)"),
                                         (1, "Total index (including interactions)"))):
        ax = axes[ai]
        for li, (label, _) in enumerate(sweep.layers):
            vals = [idx[label][p][which] for p in params]
            yb = ypos + (n_l - 1) / 2 * bar_h - li * bar_h
            ax.barh(yb, vals, height=bar_h * 0.86, color=LAYER_COLORS[li], edgecolor=SURFACE, linewidth=0.6,
                    label=label)
            for yy, v in zip(yb, vals):  # value at the bar end (thin bars are otherwise unreadable)
                ax.text(v + 0.012, yy, f"{100 * v:.0f}%" if v >= 0.005 else "<1%", va="center", fontsize=6,
                        color=INK2)
        ax.set_xlim(0, 1.08)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
        ax.set_title(title, color=INK2, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Share of score variance")
    axes[0].set_yticks(ypos, [SHORT[p] for p in params])
    axes[0].tick_params(axis="y", length=0)
    for label, _ in sweep.layers:
        s_sum = sum(idx[label][p][0] for p in params)
        for p in params:
            table.append(dict(layer=label, parameter=p, first_order=idx[label][p][0], total=idx[label][p][1],
                              interactions_all=1 - s_sum))
    _layer_legend(fig, sweep, y=0.98)
    ranges = "; ".join(f"{SHORT[p]} {_fmt_value(sweep.values(p).min())}–{_fmt_value(sweep.values(p).max())}"
                       for p in params)
    fig.text(0.02, -0.06, f"Exact variance decomposition over the full-factorial sweep ({sweep.n} maps; {ranges}). "
             "Indices are relative to these ranges.", color=MUTED, fontsize=6)
    return fig, table, idx


def fig_tradeoff(sweep, metric, weight, marked=(1.0, 2.0, 3.0)):
    """Hit rate vs false-alarm rate for every map, coloured by k, with the front and weighted optima."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    n = len(sweep.layers)
    fig, axes = plt.subplots(1, n, figsize=(7.2, 2.75), sharey=True, squeeze=False, gridspec_kw=dict(wspace=0.14))
    norm = Normalize(sweep.values("k").min(), sweep.values("k").max())
    cmap = _ramp()
    table = []
    rows = [dict(map=str(sweep.cols.get("map_file", np.arange(sweep.n))[i]), _i=i) for i in range(sweep.n)]
    for li, (label, prefix) in enumerate(sweep.layers):
        ax = axes[0, li]
        hit, fa = sweep.cols[f"{prefix}_hit_pct"], sweep.cols[f"{prefix}_false_alarm_pct"]
        order = np.argsort(sweep.cols["k"])[::-1]  # dark (high k) underneath, light on top? draw low k last
        sc = ax.scatter(fa[order], hit[order], c=sweep.cols["k"][order], cmap=cmap, norm=norm, s=4, lw=0,
                        alpha=0.85, rasterized=True)
        ax.plot([0, 100], [0, 100], color=AXIS, lw=0.7, zorder=1)
        ax.text(93, 87, "TSS = 0", rotation=45, ha="right", va="top", color=MUTED, fontsize=6,
                rotation_mode="anchor")
        for r in rows:
            r["hit"], r["fa"] = hit[r["_i"]], fa[r["_i"]]
        front = overlap.pareto_front(rows, "hit", "fa")
        ax.plot([r["fa"] for r in front], [r["hit"] for r in front], color=INK, lw=0.9, zorder=3,
                solid_joinstyle="round")
        wins = {}  # map index -> weights selecting it
        for w in marked:
            win = weight_winners(sweep, prefix, [w])[0]
            wins.setdefault(win["index"], []).append(w)
            table.append(dict(layer=label, W=w, map_file=str(sweep.cols.get("map_file", ["?"] * sweep.n)[win["index"]]),
                              hit_pct=win["hit_pct"], false_alarm_pct=win["false_alarm_pct"],
                              **{p: win[p] for p in sweep.params}))
        label_y = np.inf  # labels stacked downwards so they never overlap
        for i in sorted(wins, key=lambda i: -hit[i]):
            x0, y0 = fa[i], hit[i]
            for w in wins[i]:  # short iso-score segment through the optimum (slope W)
                dx = 12 / np.hypot(1, w)
                ax.plot([x0 - dx, x0 + dx], [y0 - w * dx, y0 + w * dx], color=MUTED, lw=0.7, zorder=2)
            ax.plot(x0, y0, marker="o", ms=6, mfc="none", mec=SURFACE, mew=2.4, zorder=4)
            ax.plot(x0, y0, marker="o", ms=6, mfc="none", mec=INK, mew=1.0, zorder=5)
            ty = min(y0 - 3, label_y - 8)  # below the previous label
            label_y = ty
            ax.annotate("W = " + ", ".join(f"{w:g}" for w in wins[i]), (x0, y0), xytext=(x0 + 9, max(ty, 3)),
                        textcoords="data", fontsize=6.5, color=INK, va="center", zorder=6,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=0, shrinkB=4))
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 102)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_aspect("equal")
        ax.set_title(label, color=INK)
        ax.set_xlabel("False-alarm rate (%)")
        if li == 0:
            ax.set_ylabel("Hit rate (%)")
    cb = fig.colorbar(sc, ax=axes, shrink=0.8, pad=0.015, aspect=25)
    cb.set_label("k (higher = stricter threshold)", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    cb.solids.set_rasterized(True)
    fig.text(0.02, -0.04, "Black line: Pareto front (no map has both a higher hit rate and a lower false-alarm "
             "rate). Rings: best map for false-alarm weight W (score = hit − W × false alarm); grey segments: its "
             "iso-score line (slope W).", color=MUTED, fontsize=6)
    return fig, table


def fig_weight_sensitivity(sweep, weights):
    """Winning map's rates and parameters as the false-alarm weight grows."""
    import matplotlib.pyplot as plt
    panels = [("hit_pct", "Hit rate (%)"), ("focal_radius_m", "r (m)"), ("false_alarm_pct", "False-alarm rate (%)"),
              ("k", "k"), ("TSS", "TSS (%)"), ("min_area_m2", "Min. area (m²)")]
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 4.6), sharex=True, gridspec_kw=dict(hspace=0.15, wspace=0.22))
    table = []
    for li, (label, prefix) in enumerate(sweep.layers):
        wins = weight_winners(sweep, prefix, weights)
        for w in wins:
            table.append(dict(layer=label, **{k: v for k, v in w.items() if k != "index"},
                              map_file=str(sweep.cols.get("map_file", ["?"] * sweep.n)[w["index"]])))
        for ax, (key, ylabel) in zip(axes.T.ravel(), [panels[i] for i in (0, 2, 4, 1, 3, 5)]):
            ax.plot(weights, [w[key] for w in wins], color=LAYER_COLORS[li], lw=1.3, drawstyle="steps-post")
    for ax, (key, ylabel) in zip(axes.T.ravel(), [panels[i] for i in (0, 2, 4, 1, 3, 5)]):
        ax.set_ylabel(ylabel)
        ax.axvline(1.0, color=AXIS, lw=0.7, zorder=1)
        if key == "min_area_m2":
            ax.set_yscale("log")
            vals = sweep.values("min_area_m2")
            ax.set_yticks(vals, [_fmt_value(v) for v in vals])
            ax.minorticks_off()
        if key in ("hit_pct", "false_alarm_pct"):
            ax.set_ylim(-2, 102)
    axes[0, 0].annotate("W = 1 (TSS)", (1.0, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -2),
                        textcoords="offset points", va="top", fontsize=6, color=MUTED)
    for ax in axes[-1]:
        ax.set_xlabel("False-alarm weight W  (score = hit − W × false alarm)")
    _layer_legend(fig, sweep, y=0.905)
    return fig, table


def fig_layer_agreement(sweep, metric, weight):
    """Score for the first two layers against each other, coloured by k."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    (la, pa), (lb, pb) = sweep.layers[0], sweep.layers[1]
    ya, yb = sweep.score(pa, metric, weight), sweep.score(pb, metric, weight)
    fig, ax = plt.subplots(figsize=(4.2, 3.4), layout="constrained")
    norm = Normalize(sweep.values("k").min(), sweep.values("k").max())
    sc = ax.scatter(ya, yb, c=sweep.cols["k"], cmap=_ramp(), norm=norm, s=4, lw=0, alpha=0.85, rasterized=True)
    lo = np.nanmin([np.nanmin(ya), np.nanmin(yb)])
    hi = np.nanmax([np.nanmax(ya), np.nanmax(yb)])
    pad = 0.04 * (hi - lo)
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=0.7, zorder=1)
    ax.text(hi, hi, "1:1", color=MUTED, fontsize=6, ha="left", va="bottom")
    marks = {}  # map index -> descriptions (one ring per map)
    for text, i in ((f"best for {la}", np.nanargmax(ya)), (f"best for {lb}", np.nanargmax(yb)),
                    ("best combined", np.nanargmax(sweep.score(sweep.layers[-1][1], metric, weight)))):
        marks.setdefault(int(i), []).append(text)
    table = []
    names = sweep.cols.get("map_file", np.array(["?"] * sweep.n))
    key_lines, placed = [], []  # numbered key (no leader lines), number positions already used
    for n_mark, (i, texts) in enumerate(sorted(marks.items(), key=lambda kv: -yb[kv[0]]), start=1):
        ax.plot(ya[i], yb[i], marker="o", ms=6, mfc="none", mec=SURFACE, mew=2.4, zorder=4)
        ax.plot(ya[i], yb[i], marker="o", ms=6, mfc="none", mec=INK, mew=1.0, zorder=5)
        near = any(abs(ya[i] - x) < 0.04 * (hi - lo) and abs(yb[i] - y) < 0.04 * (hi - lo) for x, y in placed)
        ax.annotate(str(n_mark), (ya[i], yb[i]), xytext=(-6, 4) if near else (6, 4), textcoords="offset points",
                    ha="right" if near else "left", fontsize=6.5, fontweight="bold", color=INK, zorder=6)
        placed.append((ya[i], yb[i]))
        params = ", ".join(f"{SHORT[p]} {_fmt_value(sweep.cols[p][i])}" for p in PRIMARY)
        key_lines.append(f"{n_mark}  " + " & ".join(texts) + f"  ({params})")
        for text in texts:
            table.append(dict(mark=text, map_file=str(names[i]), **{f"{la} score": ya[i], f"{lb} score": yb[i]},
                              **{p: sweep.cols[p][i] for p in sweep.params}))
    ax.text(0.97, 0.03, "\n".join(key_lines), transform=ax.transAxes, ha="right", va="bottom", fontsize=6,
            color=INK, linespacing=1.5, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=2.0))
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    r = np.corrcoef(ya[np.isfinite(ya) & np.isfinite(yb)], yb[np.isfinite(ya) & np.isfinite(yb)])[0, 1]
    ax.text(0.03, 0.97, f"Pearson r = {r:.2f}", transform=ax.transAxes, va="top", color=INK2, fontsize=6.5)
    ax.set_xlabel(f"{la}: {score_label(metric, weight)}")
    ax.set_ylabel(f"{lb}: {score_label(metric, weight)}")
    ax.set_aspect("equal")
    cb = fig.colorbar(sc, ax=ax, shrink=0.8, pad=0.02, aspect=25)
    cb.set_label("k (higher = stricter threshold)", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    cb.solids.set_rasterized(True)
    return fig, table


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def make_figures(overlap_dir, out_dir=None, metric="TSS", weight=1.0, combine="union", max_weight=5.0,
                 formats=("pdf", "png")):
    """Write every figure and its data table; returns ``{name: [paths]}``.

    Parameters
    ----------
    overlap_dir : str or pathlib.Path
        Output folder of :mod:`capella_flood.overlap` (or its ``overlap_all.csv``).
    out_dir : str, optional
        Destination (default ``<overlap_dir>/figures``).
    metric : str, default "TSS"
        Score: TSS (weighted by ``weight``) or any metric in the overlap tables.
    weight : float, default 1
        False-alarm weight W for the TSS score (``hit - W * false alarm``).
    combine : {"union", "mean"}
        How the "Combined" layer is formed.
    max_weight : float, default 5
        Largest W in the weight-sensitivity figure.
    formats : tuple of str
        File formats (``pdf``, ``png``, ``svg``...).
    """
    import matplotlib
    matplotlib.use("Agg")  # files only, no display needed
    if metric not in overlap.METRICS:
        raise ValueError(f"metric must be one of {overlap.METRICS}")
    if weight != 1 and metric != "TSS":
        raise ValueError("weight modifies TSS; use it with metric='TSS'")
    sweep = Sweep(overlap_dir, combine)
    out_dir = Path(out_dir) if out_dir else (Path(overlap_dir) if Path(overlap_dir).is_dir()
                                             else Path(overlap_dir).parent) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    LOG.info("%d maps; swept parameters: %s; layers: %s; score: %s", sweep.n,
             ", ".join(f"{p} ({len(sweep.values(p))})" for p in sweep.params),
             ", ".join(lab for lab, _ in sweep.layers), score_label(metric, weight))
    _style()
    written = {}

    def emit(name, fig, table):
        written[name] = _save(fig, out_dir, name, formats)
        _write_table(out_dir / f"{name}.csv", table)
        written[name].append(str(out_dir / f"{name}.csv"))
        LOG.info("wrote %s (%s)", name, ", ".join(Path(p).suffix[1:] for p in written[name]))

    emit("fig1_response_surfaces", *fig_response_surfaces(sweep, metric, weight))
    emit("fig2_profiles", *fig_profiles(sweep, metric, weight))
    fig, table, idx = fig_variance_decomposition(sweep, metric, weight)
    emit("fig3_variance_decomposition", fig, table)
    for label, _ in sweep.layers:  # the headline numbers
        LOG.info("variance of the score explained (%s): %s", label, ", ".join(
            f"{SHORT[p]} {100 * idx[label][p][0]:.0f}% alone / {100 * idx[label][p][1]:.0f}% total"
            for p in sweep.params))
    emit("fig4_tradeoff", *fig_tradeoff(sweep, metric, weight))
    weights = np.round(np.arange(0.0, max_weight + 1e-9, 0.01), 4)
    emit("fig5_weight_sensitivity", *fig_weight_sensitivity(sweep, weights))
    if len(sweep.layers) >= 3:  # two observation layers + combined
        emit("fig6_layer_agreement", *fig_layer_agreement(sweep, metric, weight))
    return written


def main(argv=None):
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Sensitivity figures from a scored parameter sweep",
                                 epilog="example: python -m capella_flood.sensitivity results/event1/overlap -w 2.5")
    ap.add_argument("overlap_dir", help="output folder of capella_flood.overlap (with overlap_all.csv)")
    ap.add_argument("-o", "--out", help="figure folder (default <overlap_dir>/figures)")
    ap.add_argument("--metric", choices=overlap.METRICS, default="TSS", help="score shown (default TSS)")
    ap.add_argument("-w", "--weight", type=float, default=1.0,
                    help="false-alarm weight W: score = hit - W x false alarm (default 1 = TSS)")
    ap.add_argument("--combine", choices=overlap.COMBINES, default="union", help="how 'Combined' is formed")
    ap.add_argument("--max-weight", type=float, default=5.0, help="largest W in the weight figure (default 5)")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"], help="figure formats (default pdf png)")
    a = ap.parse_args(argv)
    workflow.configure_console_logging()
    make_figures(a.overlap_dir, a.out, a.metric, a.weight, a.combine, a.max_weight, tuple(a.formats))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
