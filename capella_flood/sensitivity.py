"""Sensitivity figures for a scored parameter sweep (stage 3, figs 1-6).

Where this fits
---------------
Run after :mod:`capella_flood.overlap`. It reads ``overlap_all.csv`` (one
row per flood map: sweep parameters plus hit, false-alarm and agreement
scores per observation layer) and writes publication-ready figures (PDF +
PNG) with the data behind each one as CSV::

    python -m capella_flood.sensitivity results/event1/overlap

It also holds the shared plot style (colours, :func:`apply_plot_style`,
:func:`save_figure`, :func:`write_table_csv`) that the other figure
modules (:mod:`~capella_flood.consensus`,
:mod:`~capella_flood.diagnostics`, :mod:`~capella_flood.landcover`) use.

Figures
-------
1. ``fig1_response_surfaces``: the score over focal radius *r* x
   threshold coefficient *k*, one panel per minimum area, one row per
   layer (best value over any other swept parameter). Shows where the
   good region lies and how flat it is.
2. ``fig2_profiles``: for each value of each primary parameter, the best
   map with that value fixed (its score, hit rate and false-alarm rate):
   how much is lost if the parameter is set to a given value and the
   others are re-tuned. (A median over all other parameters would mostly
   reflect the extreme *k* values and hide *r* and the minimum area.)
3. ``fig3_variance_decomposition``: first-order and total sensitivity
   indices of every swept parameter. On a full-factorial sweep these are
   the exact ANOVA (Sobol') decomposition of the score's variance: the
   first-order index is the share explained by the parameter alone, the
   total index adds all its interactions.
4. ``fig4_tradeoff``: hit rate against false-alarm rate for every map,
   coloured by *k*, with the Pareto front and the maps selected by
   false-alarm weights W = 1, 2, 3 (``score = hit - W x false alarm``;
   iso-score lines have slope W).
5. ``fig5_weight_sensitivity``: the winning map's hit and false-alarm
   rates and its parameters as W grows: which settings each weighting
   selects, and over which range of W they stay optimal.
6. ``fig6_layer_agreement``: the score of every map for the first two
   layers, against each other: do the settings that suit one kind of
   observation suit the other?

Scores
------
The score is ``hit_pct - W * false_alarm_pct`` (``--weight``, default 1 =
TSS), or any other metric of the overlap tables (``--metric``).
"Combined" is the union of all layers (``all_`` columns) or the mean of
the per-layer scores (``--combine mean``), as in
:mod:`capella_flood.overlap`.

References
----------
.. [1] Sobol', I. M. (2001). Global sensitivity indices for nonlinear
       mathematical models and their Monte Carlo estimates. Math. Comput.
       Simul. 55(1-3), 271-280. doi:10.1016/S0378-4754(00)00270-6
.. [2] Saltelli, A., Ratto, M., Andres, T., Campolongo, F., Cariboni, J.,
       Gatelli, D., Saisana, M., Tarantola, S. (2008). Global Sensitivity
       Analysis: The Primer. Wiley, Chichester
.. [3] Allouche, O., Tsoar, A., Kadmon, R. (2006). J. Appl. Ecol. 43(6),
       1223-1232 (TSS)
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Command-line interface.
import argparse
# Read overlap_all.csv and write the figure tables.
import csv
# Read overlap_summary.json.
import json
# Progress messages.
import logging
# Filesystem paths.
from pathlib import Path

# Array maths.
import numpy as np

# Pareto front, metric names; sweep keys and logging.
from . import overlap, workflow

# Explicit logger name: __name__ is "__main__" under "python -m".
LOG = logging.getLogger("capella_flood.sensitivity")

# Parameters shown in every figure (they must be swept).
PRIMARY = ("focal_radius_m", "k", "min_area_m2")
# Axis labels of the parameters.
LABELS = {"focal_radius_m": "Focal radius r (m)",
          "k": "Threshold coefficient k",
          "min_area_m2": "Minimum area (m²)",
          "max_slope_deg": "Maximum slope (°)",
          "water_buffer_m": "Water buffer (m)"}
# Short parameter names for tick labels and legends.
SHORT = {"focal_radius_m": "r", "k": "k", "min_area_m2": "Min. area",
         "max_slope_deg": "Max. slope", "water_buffer_m": "Water buffer"}

# Colours (reference data-viz palette, light mode). Layers are categorical
# slots 1-3, which the palette validates for all pairs (CVD dE >= 9.2,
# normal-vision dE >= 24); magnitudes use the single-hue blue ramp; text
# and chrome use the neutral inks.
# Layer colours: blue, orange, aqua.
LAYER_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
# Sequential blue ramp, steps 100-700 (light = low, dark = high).
BLUE_RAMP = ("#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
             "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
             "#184f95", "#104281", "#0d366b")
# Primary, secondary and muted text.
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
# Hairlines, baselines and the print surface.
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
# Cells without data.
EMPTY = "#f0efec"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
class ScoredSweep:
    """Columns of ``overlap_all.csv`` as arrays, with layers and params.

    Parameters
    ----------
    overlap_dir : str or pathlib.Path
        Output folder of :mod:`capella_flood.overlap`, or its
        ``overlap_all.csv``.
    combine : {"union", "mean"}, default "union"
        How the "Combined" layer is formed.

    Attributes
    ----------
    n : int
        Number of maps (rows).
    cols : dict
        Column name -> numpy array (floats; strings for text columns).
    layers : list of (str, str)
        ``(label, column prefix)``: each observation layer, then
        "Combined".
    params : list of str
        Swept parameters (more than one value), in sweep order.
    factorial : bool
        Whether the maps form a full-factorial grid of ``params``.
    """

    def __init__(self, overlap_dir, combine="union"):
        """Load the table and identify layers and swept parameters.

        Parameters
        ----------
        overlap_dir : str or pathlib.Path
            Overlap folder or ``overlap_all.csv``.
        combine : {"union", "mean"}, default "union"
            How the "Combined" layer is formed.

        Raises
        ------
        ValueError
            If the table is empty or r, k and the minimum area are not
            all swept.
        """
        overlap_dir = Path(overlap_dir)
        # Accept the folder or the CSV itself.
        if overlap_dir.is_dir():
            table = overlap_dir / "overlap_all.csv"
        else:
            table = overlap_dir
        with open(table, newline="") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            raise ValueError(f"{table} has no rows")
        # Maps missing from sweep_results.csv have no threshold: they are
        # left-overs of another run.
        if "threshold" in rows[0]:
            stale = [r for r in rows if not r["threshold"]]
            if stale and len(stale) < len(rows):
                LOG.warning("dropping %d of %d rows without a sweep "
                            "threshold (maps of an earlier run; rerun "
                            "capella_flood.overlap to refresh the table)",
                            len(stale), len(rows))
                rows = [r for r in rows if r["threshold"]]
        self.n = len(rows)
        # Each column as a float array, or a string array for text.
        self.cols = {}
        for key in rows[0]:
            vals = [r[key] for r in rows]
            try:
                self.cols[key] = np.array(
                    [float(v) if v not in ("", "nan") else np.nan
                     for v in vals])
            except ValueError:
                # Text column (file names, paths, run).
                self.cols[key] = np.array(vals)
        # Layer names: from the overlap summary when available ...
        if overlap_dir.is_dir():
            summary = overlap_dir / "overlap_summary.json"
        else:
            summary = None
        names = None
        if summary is not None and summary.exists():
            settings = json.loads(summary.read_text()).get("settings", {})
            names = settings.get("names")
        # ... otherwise from the <name>_hit_pct columns.
        if not names:
            names = [c[:-len("_hit_pct")] for c in rows[0]
                     if c.endswith("_hit_pct")
                     and not c.startswith(("all_", "mean_"))]
        self.layers = [(n.replace("_", " "), n) for n in names]
        # The combined layer comes last.
        self.layers.append(
            ("Combined" + (" (mean)" if combine == "mean" else ""),
             "all" if combine == "union" else "mean"))
        # Swept parameters: present and with more than one value.
        self.params = [p for p in workflow.SWEEP_KEYS
                       if p in self.cols
                       and len(np.unique(self.cols[p])) > 1]
        missing = [p for p in PRIMARY if p not in self.params]
        if missing:
            raise ValueError(f"the sweep does not vary {missing}; these "
                             "figures need r, k and min_area_m2 swept")
        # Full factorial: one map per grid cell, no duplicates.
        n_grid = int(np.prod([len(np.unique(self.cols[p]))
                              for p in self.params]))
        n_distinct = len({tuple(self.cols[p][i] for p in self.params)
                          for i in range(self.n)})
        self.factorial = n_grid == self.n and n_distinct == self.n
        if not self.factorial:
            LOG.warning("the maps do not form a full-factorial grid (%d "
                        "maps, %d grid cells); sensitivity indices are "
                        "approximate", self.n, n_grid)

    def unique_values(self, param):
        """Return the sorted unique values of a parameter.

        Parameters
        ----------
        param : str
            Column name.

        Returns
        -------
        numpy.ndarray
            Sorted unique values.
        """
        return np.unique(self.cols[param])

    def score(self, prefix, metric="TSS", weight=1.0):
        """Return the score of every map for one layer.

        Parameters
        ----------
        prefix : str
            Layer column prefix (e.g. ``"all"``).
        metric : str, default "TSS"
            Metric; TSS is computed with ``weight``.
        weight : float, default 1
            False-alarm weight W.

        Returns
        -------
        numpy.ndarray
            ``hit - W * false alarm`` for TSS, else the metric column.
        """
        if metric == "TSS":
            return (self.cols[f"{prefix}_hit_pct"]
                    - weight * self.cols[f"{prefix}_false_alarm_pct"])
        return self.cols[f"{prefix}_{metric}"]


def score_axis_label(metric, weight):
    """Return the axis label of the score.

    Parameters
    ----------
    metric : str
        Ranking metric.
    weight : float
        False-alarm weight W.

    Returns
    -------
    str
        Human-readable label.
    """
    if metric != "TSS":
        return metric.replace("_pct", " (%)")
    if weight == 1:
        return "TSS (hit − false alarm, %)"
    return f"Score: hit − {weight:g} × false alarm (%)"


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def sensitivity_indices(y, factors):
    """Compute first-order and total sensitivity indices on a grid.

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
        (the share of variance that disappears when every *other*
        parameter is fixed). Exact on a full-factorial grid with equal
        weights.

    References
    ----------
    .. [1] Sobol', I. M. (2001). Math. Comput. Simul. 55, 271-280
    .. [2] Saltelli, A. et al. (2008). Global Sensitivity Analysis: The
           Primer. Wiley (ch. 4)
    """
    # Finite responses only.
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    y = y[ok]
    total_var = y.var()
    out = {}
    for name in factors:
        x = np.asarray(factors[name])[ok]
        # A constant response has nothing to explain.
        if total_var == 0:
            out[name] = (0.0, 0.0)
            continue
        # E[y | x_i]: mean response for each value of the parameter.
        _, inv, counts = np.unique(x, return_inverse=True,
                                   return_counts=True)
        means = np.bincount(inv, weights=y) / counts
        # Variance of those means, as a share of the total variance.
        first = float(np.sum(counts * (means - y.mean()) ** 2)
                      / y.size / total_var)
        # Groups in which every *other* parameter is fixed.
        others = [np.asarray(factors[o])[ok] for o in factors if o != name]
        if others:
            key = np.unique(np.column_stack(others), axis=0,
                            return_inverse=True)[1].ravel()
            n_g = np.bincount(key)
            m_g = np.bincount(key, weights=y) / n_g
            # Sum of squares within each group = variance left when the
            # other parameters are fixed.
            within = np.bincount(key, weights=(y - m_g[key]) ** 2)
            total = float(within.sum() / y.size / total_var)
        else:
            # A single parameter explains alone what it explains in total.
            total = first
        out[name] = (first, total)
    return out


def best_map_per_weight(sweep, prefix, weights):
    """Find the best map for each false-alarm weight W.

    Ties go to the lower false-alarm rate, then to the file name (as in
    :func:`capella_flood.overlap.rank_rows`).

    Parameters
    ----------
    sweep : ScoredSweep
        Scored maps.
    prefix : str
        Layer column prefix.
    weights : sequence of float
        W values.

    Returns
    -------
    list of dict
        One row per weight: ``W``, the winning map's ``index``,
        ``hit_pct``, ``false_alarm_pct``, ``TSS`` and parameters.
    """
    hit = sweep.cols[f"{prefix}_hit_pct"]
    fa = sweep.cols[f"{prefix}_false_alarm_pct"]
    names = sweep.cols.get("map_file", np.arange(sweep.n).astype(str))
    # Maps with both rates defined, in tie-break order.
    ok = np.flatnonzero(np.isfinite(hit) & np.isfinite(fa))
    order = ok[np.lexsort((names[ok], fa[ok]))]
    out = []
    for w in weights:
        # argmax returns the first maximum, i.e. the tie-break winner.
        s = hit[order] - w * fa[order]
        i = int(order[int(np.argmax(s))])
        out.append(dict(W=float(w), index=i, hit_pct=float(hit[i]),
                        false_alarm_pct=float(fa[i]),
                        TSS=float(hit[i] - fa[i]),
                        **{p: float(sweep.cols[p][i])
                           for p in sweep.params}))
    return out


# --------------------------------------------------------------------------
# Plot helpers (shared with consensus, diagnostics and landcover)
# --------------------------------------------------------------------------
def apply_plot_style():
    """Set matplotlib defaults for print figures.

    Small sans-serif text, hairline axes, a recessive grid and embedded
    TrueType fonts in PDFs.
    """
    import matplotlib as mpl
    mpl.rcParams.update({
        # Text sizes.
        "font.family": "sans-serif", "font.size": 7,
        "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        # Axes and tick colours.
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        # Grid behind the data; no top / right spines.
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "grid.linestyle": "-", "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True,
        # White surfaces, frameless legends.
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "legend.frameon": False,
        "text.color": INK,
        # Editable (TrueType) text in PDF / PS.
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def blue_colormap():
    """Return the sequential blue colormap (light = low, dark = high).

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
        Colormap with :data:`EMPTY` for invalid values.
    """
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)
    return cmap.with_extremes(bad=EMPTY)


def save_figure(fig, out_dir, name, formats):
    """Write a figure in every requested format and close it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    out_dir : str or pathlib.Path
        Destination folder.
    name : str
        File stem.
    formats : sequence of str
        Extensions, e.g. ``("pdf", "png")``.

    Returns
    -------
    list of str
        Written paths.
    """
    paths = []
    for fmt in formats:
        path = Path(out_dir) / f"{name}.{fmt}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        paths.append(str(path))
    # Free the figure's memory.
    import matplotlib.pyplot as plt
    plt.close(fig)
    return paths


def write_table_csv(path, rows):
    """Write dict rows to CSV (the data behind a figure).

    Parameters
    ----------
    path : str or pathlib.Path
        Output file.
    rows : list of dict
        Rows; columns are the union of their keys, in first-seen order.
        Nothing is written for an empty list.
    """
    if not rows:
        return
    # Union of the columns, in first-seen order.
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


def _format_value(v):
    """Format a parameter value for ticks and titles.

    Parameters
    ----------
    v : float
        Value.

    Returns
    -------
    str
        Shortest representation (``%g``).
    """
    return f"{v:g}"


def _add_layer_legend(fig, sweep, y=1.0):
    """Add one legend row for the layer colours above the panels.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure.
    sweep : ScoredSweep
        Provides the layer labels.
    y : float, default 1.0
        Vertical anchor in figure coordinates.
    """
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, lw=1.6)
               for c in LAYER_COLORS[:len(sweep.layers)]]
    fig.legend(handles, [lab for lab, _ in sweep.layers],
               loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, y), handlelength=1.8,
               columnspacing=1.6)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig_response_surfaces(sweep, metric, weight):
    """Plot the score over r x k, per minimum area (columns) and layer.

    Parameters
    ----------
    sweep : ScoredSweep
        Scored maps.
    metric : str
        Score metric.
    weight : float
        False-alarm weight W.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    table : list of dict
        Data behind it (best score per cell).
    """
    import matplotlib.pyplot as plt
    rs, ks, areas = (sweep.unique_values(p) for p in PRIMARY)
    n_rows, n_cols = len(sweep.layers), len(areas)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(7.2, 0.4 + 1.45 * n_rows), sharex=True,
        sharey=True, squeeze=False,
        gridspec_kw=dict(wspace=0.08, hspace=0.18, top=0.88))
    # Grid cell (area, k, r) of every map.
    r_i = np.searchsorted(rs, sweep.cols["focal_radius_m"])
    k_i = np.searchsorted(ks, sweep.cols["k"])
    a_i = np.searchsorted(areas, sweep.cols["min_area_m2"])
    grids, table = [], []
    for li, (label, prefix) in enumerate(sweep.layers):
        y = sweep.score(prefix, metric, weight)
        # Best score in each cell over any other swept parameter.
        z = np.full((len(areas), len(ks), len(rs)), -np.inf)
        np.maximum.at(z, (a_i, k_i, r_i),
                      np.where(np.isfinite(y), y, -np.inf))
        z[np.isinf(z)] = np.nan
        grids.append(z)
        for a in range(len(areas)):
            for k in range(len(ks)):
                for r in range(len(rs)):
                    table.append(dict(layer=label, min_area_m2=areas[a],
                                      k=ks[k], focal_radius_m=rs[r],
                                      score=z[a, k, r]))
    # Shared colour range; scores below 0 (worse than chance) share the
    # lightest step.
    vmax = np.nanmax([np.nanmax(g) for g in grids])
    vmin = max(0.0, np.nanmin([np.nanmin(g) for g in grids]))
    cmap = blue_colormap()
    for li, ((label, _), z) in enumerate(zip(sweep.layers, grids)):
        # Best cell of this layer.
        best = np.unravel_index(np.nanargmax(z), z.shape)
        for a in range(n_cols):
            ax = axes[li, a]
            im = ax.imshow(np.ma.masked_invalid(z[a]), origin="lower",
                           aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                           interpolation="nearest")
            # Heatmaps need neither grid nor spines.
            ax.grid(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=0)
            if a == best[0]:
                # Ring the best cell (white halo, then black ring).
                ax.plot(best[2], best[1], marker="o", ms=5.5, mfc="none",
                        mec=SURFACE, mew=2.2)
                ax.plot(best[2], best[1], marker="o", ms=5.5, mfc="none",
                        mec=INK, mew=1.0)
                # Keep the value label inside the panel.
                right = best[2] > 0.6 * (len(rs) - 1)
                ax.annotate(f"{z[best]:.0f}", (best[2], best[1]),
                            xytext=(-5 if right else 5, 5),
                            textcoords="offset points", fontsize=6.5,
                            color=INK, fontweight="bold",
                            ha="right" if right else "left")
            if li == 0:
                ax.set_title(f"{_format_value(areas[a])} m²", color=INK2)
            if a == 0:
                ax.set_ylabel(f"{label}\n\nk", color=INK2)
            if li == n_rows - 1:
                ax.set_xlabel("r (m)")
    # Ticks at even whole radii and whole k (fallback: every 3rd / 4th).
    r_ticks = ([i for i, v in enumerate(rs)
                if float(v).is_integer() and int(v) % 2 == 0]
               or list(range(len(rs)))[::3])
    k_ticks = ([i for i, v in enumerate(ks) if float(v).is_integer()]
               or list(range(len(ks)))[::4])
    axes[0, 0].set_xticks(r_ticks, [_format_value(rs[i]) for i in r_ticks])
    axes[0, 0].set_yticks(k_ticks, [_format_value(ks[i]) for i in k_ticks])
    fig.suptitle("Minimum flood area", y=0.965, color=INK2, fontsize=7)
    # An arrow on the colour bar when values below vmin were clipped.
    clipped = vmin > np.nanmin([np.nanmin(g) for g in grids])
    cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.015, aspect=30,
                      extend="min" if clipped else "neither")
    cb.set_label(score_axis_label(metric, weight), color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    return fig, table


def fig_profiles(sweep, metric, weight):
    """Plot the best map with each parameter value fixed.

    Rows show its score, hit rate and false-alarm rate; columns the three
    primary parameters.

    Parameters
    ----------
    sweep : ScoredSweep
        Scored maps.
    metric : str
        Score metric.
    weight : float
        False-alarm weight W.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    table : list of dict
        Data behind it.
    """
    import matplotlib.pyplot as plt
    rows_spec = [("score", score_axis_label(metric, weight)),
                 ("hit_pct", "Hit rate (%)"),
                 ("false_alarm_pct", "False-alarm rate (%)")]
    fig, axes = plt.subplots(
        3, 3, figsize=(7.2, 5.4), sharex="col", squeeze=False,
        gridspec_kw=dict(wspace=0.28, hspace=0.12, top=0.88))
    table = []
    for ci, param in enumerate(PRIMARY):
        x, vals = sweep.cols[param], sweep.unique_values(param)
        for li, (label, prefix) in enumerate(sweep.layers):
            y = sweep.score(prefix, metric, weight)
            # Index of the best map at each value (-1 if none).
            best = []
            for v in vals:
                cand = np.flatnonzero((x == v) & np.isfinite(y))
                best.append(int(cand[np.argmax(y[cand])])
                            if cand.size else -1)
            series = {"score": y,
                      "hit_pct": sweep.cols[f"{prefix}_hit_pct"],
                      "false_alarm_pct":
                          sweep.cols[f"{prefix}_false_alarm_pct"]}
            for ri, (what, _) in enumerate(rows_spec):
                ys = [series[what][i] if i >= 0 else np.nan for i in best]
                axes[ri, ci].plot(vals, ys, color=LAYER_COLORS[li], lw=1.4,
                                  marker="o", ms=2.6,
                                  solid_capstyle="round",
                                  solid_joinstyle="round")
            # Ring the overall best map.
            gbest = int(np.nanargmax(np.where(np.isfinite(y), y, -np.inf)))
            axes[0, ci].plot(x[gbest], y[gbest], marker="o", ms=6,
                             mfc="none", mec=LAYER_COLORS[li], mew=1.0)
            names = sweep.cols.get("map_file", np.array(["?"] * sweep.n))
            for v, i in zip(vals, best):
                found = i >= 0
                table.append(dict(
                    parameter=param, value=v, layer=label,
                    best_map=str(names[i]) if found else "",
                    score=series["score"][i] if found else np.nan,
                    hit_pct=series["hit_pct"][i] if found else np.nan,
                    false_alarm_pct=(series["false_alarm_pct"][i]
                                     if found else np.nan),
                    **{f"best_{p}": sweep.cols[p][i] if found else np.nan
                       for p in sweep.params if p != param}))
        for ri, (what, ylabel) in enumerate(rows_spec):
            ax = axes[ri, ci]
            # Minimum areas span decades: log axis with the actual values.
            if param == "min_area_m2":
                ax.set_xscale("log")
                ax.set_xticks(vals, [_format_value(v) for v in vals])
                ax.minorticks_off()
            if what != "score":
                ax.set_ylim(-2, 102)
            elif metric == "TSS":
                ax.axhline(0, color=AXIS, lw=0.6, zorder=1)
            if ci == 0:
                ax.set_ylabel(ylabel)
            if ri == 2:
                ax.set_xlabel(LABELS[param])
    _add_layer_legend(fig, sweep, y=0.925)
    fig.text(0.5, 0.965, "Each point: the best map with that parameter "
             "value fixed (all other parameters re-tuned); ring: overall "
             "best", ha="center", color=MUTED, fontsize=6.5)
    return fig, table


def fig_variance_decomposition(sweep, metric, weight):
    """Plot first-order and total sensitivity indices as horizontal bars.

    Parameters
    ----------
    sweep : ScoredSweep
        Scored maps.
    metric : str
        Score metric.
    weight : float
        False-alarm weight W.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    table : list of dict
        Data behind it.
    idx : dict
        Layer label -> :func:`sensitivity_indices` result.
    """
    import matplotlib.pyplot as plt
    params = list(sweep.params)
    factors = {p: sweep.cols[p] for p in params}
    # Indices per layer.
    idx = {label: sensitivity_indices(sweep.score(prefix, metric, weight),
                                      factors)
           for label, prefix in sweep.layers}
    height = 0.9 + 0.42 * len(params) * len(sweep.layers) / 1.6
    fig, axes = plt.subplots(1, 2, figsize=(7.2, height), sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    # One bar per layer within each parameter's slot.
    n_l = len(sweep.layers)
    bar_h = 0.8 / n_l
    ypos = np.arange(len(params))[::-1]
    table = []
    panels = ((0, "First-order index (parameter alone)"),
              (1, "Total index (including interactions)"))
    for ai, (which, title) in enumerate(panels):
        ax = axes[ai]
        for li, (label, _) in enumerate(sweep.layers):
            vals = [idx[label][p][which] for p in params]
            yb = ypos + (n_l - 1) / 2 * bar_h - li * bar_h
            ax.barh(yb, vals, height=bar_h * 0.86, color=LAYER_COLORS[li],
                    edgecolor=SURFACE, linewidth=0.6, label=label)
            # Value at the bar end (thin bars are otherwise unreadable).
            for yy, v in zip(yb, vals):
                ax.text(v + 0.012, yy,
                        f"{100 * v:.0f}%" if v >= 0.005 else "<1%",
                        va="center", fontsize=6, color=INK2)
        ax.set_xlim(0, 1.08)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0],
                      ["0", "25%", "50%", "75%", "100%"])
        ax.set_title(title, color=INK2, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Share of score variance")
    axes[0].set_yticks(ypos, [SHORT[p] for p in params])
    axes[0].tick_params(axis="y", length=0)
    for label, _ in sweep.layers:
        # Share left to interactions = 1 - sum of first-order indices.
        s_sum = sum(idx[label][p][0] for p in params)
        for p in params:
            table.append(dict(layer=label, parameter=p,
                              first_order=idx[label][p][0],
                              total=idx[label][p][1],
                              interactions_all=1 - s_sum))
    _add_layer_legend(fig, sweep, y=0.98)
    # State the swept ranges: the indices are relative to them.
    ranges = "; ".join(
        f"{SHORT[p]} {_format_value(sweep.unique_values(p).min())}–"
        f"{_format_value(sweep.unique_values(p).max())}" for p in params)
    fig.text(0.02, -0.06, "Exact variance decomposition over the "
             f"full-factorial sweep ({sweep.n} maps; {ranges}). Indices "
             "are relative to these ranges.", color=MUTED, fontsize=6)
    return fig, table, idx


def fig_tradeoff(sweep, metric, weight, marked=(1.0, 2.0, 3.0)):
    """Plot hit rate vs false-alarm rate for every map, coloured by k.

    The Pareto front and the best maps for the ``marked`` false-alarm
    weights are highlighted.

    Parameters
    ----------
    sweep : ScoredSweep
        Scored maps.
    metric : str
        Score metric (unused; kept for a uniform signature).
    weight : float
        False-alarm weight (unused; kept for a uniform signature).
    marked : tuple of float, default (1, 2, 3)
        Weights W whose best maps are ringed.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    table : list of dict
        Data behind it.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    n = len(sweep.layers)
    fig, axes = plt.subplots(1, n, figsize=(7.2, 2.75), sharey=True,
                             squeeze=False, gridspec_kw=dict(wspace=0.14))
    k_values = sweep.unique_values("k")
    norm = Normalize(k_values.min(), k_values.max())
    cmap = blue_colormap()
    table = []
    # One row per map for overlap.pareto_front (filled per layer).
    map_names = sweep.cols.get("map_file", np.arange(sweep.n))
    rows = [dict(map=str(map_names[i]), _i=i) for i in range(sweep.n)]
    for li, (label, prefix) in enumerate(sweep.layers):
        ax = axes[0, li]
        hit = sweep.cols[f"{prefix}_hit_pct"]
        fa = sweep.cols[f"{prefix}_false_alarm_pct"]
        # Draw high k first so the low-k (light) points end on top.
        order = np.argsort(sweep.cols["k"])[::-1]
        sc = ax.scatter(fa[order], hit[order], c=sweep.cols["k"][order],
                        cmap=cmap, norm=norm, s=4, lw=0, alpha=0.85,
                        rasterized=True)
        # The no-skill diagonal.
        ax.plot([0, 100], [0, 100], color=AXIS, lw=0.7, zorder=1)
        ax.text(93, 87, "TSS = 0", rotation=45, ha="right", va="top",
                color=MUTED, fontsize=6, rotation_mode="anchor")
        # Pareto front of this layer.
        for r in rows:
            r["hit"], r["fa"] = hit[r["_i"]], fa[r["_i"]]
        front = overlap.pareto_front(rows, "hit", "fa")
        ax.plot([r["fa"] for r in front], [r["hit"] for r in front],
                color=INK, lw=0.9, zorder=3, solid_joinstyle="round")
        # Map index -> weights selecting it.
        wins = {}
        for w in marked:
            win = best_map_per_weight(sweep, prefix, [w])[0]
            wins.setdefault(win["index"], []).append(w)
            win_name = sweep.cols.get("map_file",
                                      ["?"] * sweep.n)[win["index"]]
            table.append(dict(layer=label, W=w, map_file=str(win_name),
                              hit_pct=win["hit_pct"],
                              false_alarm_pct=win["false_alarm_pct"],
                              **{p: win[p] for p in sweep.params}))
        # Labels are stacked downwards so they never overlap.
        label_y = np.inf
        for i in sorted(wins, key=lambda i: -hit[i]):
            x0, y0 = fa[i], hit[i]
            # Short iso-score segment through the optimum (slope W).
            for w in wins[i]:
                dx = 12 / np.hypot(1, w)
                ax.plot([x0 - dx, x0 + dx], [y0 - w * dx, y0 + w * dx],
                        color=MUTED, lw=0.7, zorder=2)
            # Ring (white halo, then black ring).
            ax.plot(x0, y0, marker="o", ms=6, mfc="none", mec=SURFACE,
                    mew=2.4, zorder=4)
            ax.plot(x0, y0, marker="o", ms=6, mfc="none", mec=INK, mew=1.0,
                    zorder=5)
            # Below the previous label.
            ty = min(y0 - 3, label_y - 8)
            label_y = ty
            ax.annotate("W = " + ", ".join(f"{w:g}" for w in wins[i]),
                        (x0, y0), xytext=(x0 + 9, max(ty, 3)),
                        textcoords="data", fontsize=6.5, color=INK,
                        va="center", zorder=6,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5,
                                        shrinkA=0, shrinkB=4))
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
    fig.text(0.02, -0.04, "Black line: Pareto front (no map has both a "
             "higher hit rate and a lower false-alarm rate). Rings: best "
             "map for false-alarm weight W (score = hit − W × false "
             "alarm); grey segments: its iso-score line (slope W).",
             color=MUTED, fontsize=6)
    return fig, table


def fig_weight_sensitivity(sweep, weights):
    """Plot the winning map's rates and parameters as W grows.

    Parameters
    ----------
    sweep : ScoredSweep
        Scored maps.
    weights : numpy.ndarray
        W values (x axis).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    table : list of dict
        Data behind it.
    """
    import matplotlib.pyplot as plt
    panels = [("hit_pct", "Hit rate (%)"), ("focal_radius_m", "r (m)"),
              ("false_alarm_pct", "False-alarm rate (%)"), ("k", "k"),
              ("TSS", "TSS (%)"), ("min_area_m2", "Min. area (m²)")]
    # Column-major order: rates on the left, parameters on the right.
    panel_order = [panels[i] for i in (0, 2, 4, 1, 3, 5)]
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 4.6), sharex=True,
                             gridspec_kw=dict(hspace=0.15, wspace=0.22))
    table = []
    for li, (label, prefix) in enumerate(sweep.layers):
        wins = best_map_per_weight(sweep, prefix, weights)
        for w in wins:
            win_name = sweep.cols.get("map_file",
                                      ["?"] * sweep.n)[w["index"]]
            table.append(dict(layer=label,
                              **{k: v for k, v in w.items() if k != "index"},
                              map_file=str(win_name)))
        # Step plots: the winner changes abruptly with W.
        for ax, (key, ylabel) in zip(axes.T.ravel(), panel_order):
            ax.plot(weights, [w[key] for w in wins],
                    color=LAYER_COLORS[li], lw=1.3, drawstyle="steps-post")
    for ax, (key, ylabel) in zip(axes.T.ravel(), panel_order):
        ax.set_ylabel(ylabel)
        # Reference line at W = 1 (TSS).
        ax.axvline(1.0, color=AXIS, lw=0.7, zorder=1)
        if key == "min_area_m2":
            ax.set_yscale("log")
            vals = sweep.unique_values("min_area_m2")
            ax.set_yticks(vals, [_format_value(v) for v in vals])
            ax.minorticks_off()
        if key in ("hit_pct", "false_alarm_pct"):
            ax.set_ylim(-2, 102)
    axes[0, 0].annotate("W = 1 (TSS)", (1.0, 1.0),
                        xycoords=("data", "axes fraction"), xytext=(3, -2),
                        textcoords="offset points", va="top", fontsize=6,
                        color=MUTED)
    for ax in axes[-1]:
        ax.set_xlabel("False-alarm weight W  (score = hit − W × false "
                      "alarm)")
    _add_layer_legend(fig, sweep, y=0.905)
    return fig, table


def fig_layer_agreement(sweep, metric, weight):
    """Plot the scores of the first two layers against each other.

    Parameters
    ----------
    sweep : ScoredSweep
        Scored maps (at least two observation layers).
    metric : str
        Score metric.
    weight : float
        False-alarm weight W.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    table : list of dict
        Data behind it (the marked maps).
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    (la, pa), (lb, pb) = sweep.layers[0], sweep.layers[1]
    ya = sweep.score(pa, metric, weight)
    yb = sweep.score(pb, metric, weight)
    fig, ax = plt.subplots(figsize=(4.2, 3.4), layout="constrained")
    k_values = sweep.unique_values("k")
    norm = Normalize(k_values.min(), k_values.max())
    sc = ax.scatter(ya, yb, c=sweep.cols["k"], cmap=blue_colormap(),
                    norm=norm, s=4, lw=0, alpha=0.85, rasterized=True)
    # Shared axis range with a small margin, and the 1:1 line.
    lo = np.nanmin([np.nanmin(ya), np.nanmin(yb)])
    hi = np.nanmax([np.nanmax(ya), np.nanmax(yb)])
    pad = 0.04 * (hi - lo)
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=0.7, zorder=1)
    ax.text(hi, hi, "1:1", color=MUTED, fontsize=6, ha="left",
            va="bottom")
    # Map index -> descriptions (one ring per map).
    marks = {}
    combined = sweep.score(sweep.layers[-1][1], metric, weight)
    for text, i in ((f"best for {la}", np.nanargmax(ya)),
                    (f"best for {lb}", np.nanargmax(yb)),
                    ("best combined", np.nanargmax(combined))):
        marks.setdefault(int(i), []).append(text)
    table = []
    names = sweep.cols.get("map_file", np.array(["?"] * sweep.n))
    # Numbered key (no leader lines), and number positions already used.
    key_lines, placed = [], []
    ordered = sorted(marks.items(), key=lambda kv: -yb[kv[0]])
    for n_mark, (i, texts) in enumerate(ordered, start=1):
        ax.plot(ya[i], yb[i], marker="o", ms=6, mfc="none", mec=SURFACE,
                mew=2.4, zorder=4)
        ax.plot(ya[i], yb[i], marker="o", ms=6, mfc="none", mec=INK,
                mew=1.0, zorder=5)
        # Put the number on the other side if a mark is close by.
        near = any(abs(ya[i] - x) < 0.04 * (hi - lo)
                   and abs(yb[i] - y) < 0.04 * (hi - lo) for x, y in placed)
        ax.annotate(str(n_mark), (ya[i], yb[i]),
                    xytext=(-6, 4) if near else (6, 4),
                    textcoords="offset points",
                    ha="right" if near else "left", fontsize=6.5,
                    fontweight="bold", color=INK, zorder=6)
        placed.append((ya[i], yb[i]))
        params = ", ".join(f"{SHORT[p]} {_format_value(sweep.cols[p][i])}"
                           for p in PRIMARY)
        key_lines.append(f"{n_mark}  " + " & ".join(texts)
                         + f"  ({params})")
        for text in texts:
            table.append(dict(mark=text, map_file=str(names[i]),
                              **{f"{la} score": ya[i], f"{lb} score": yb[i]},
                              **{p: sweep.cols[p][i] for p in sweep.params}))
    ax.text(0.97, 0.03, "\n".join(key_lines), transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6, color=INK, linespacing=1.5,
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=2.0))
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    # Correlation over maps with both scores defined.
    both = np.isfinite(ya) & np.isfinite(yb)
    r = np.corrcoef(ya[both], yb[both])[0, 1]
    ax.text(0.03, 0.97, f"Pearson r = {r:.2f}", transform=ax.transAxes,
            va="top", color=INK2, fontsize=6.5)
    ax.set_xlabel(f"{la}: {score_axis_label(metric, weight)}")
    ax.set_ylabel(f"{lb}: {score_axis_label(metric, weight)}")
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
def make_figures(overlap_dir, out_dir=None, metric="TSS", weight=1.0,
                 combine="union", max_weight=5.0, formats=("pdf", "png")):
    """Write figures 1-6 and their data tables.

    Parameters
    ----------
    overlap_dir : str or pathlib.Path
        Output folder of :mod:`capella_flood.overlap` (or its
        ``overlap_all.csv``).
    out_dir : str, optional
        Destination (default ``<overlap_dir>/figures``).
    metric : str, default "TSS"
        Score: TSS (weighted by ``weight``) or any metric in the overlap
        tables.
    weight : float, default 1
        False-alarm weight W for the TSS score (``hit - W * false
        alarm``).
    combine : {"union", "mean"}
        How the "Combined" layer is formed.
    max_weight : float, default 5
        Largest W in the weight-sensitivity figure.
    formats : tuple of str
        File formats (``pdf``, ``png``, ``svg``...).

    Returns
    -------
    dict
        Figure name -> list of written paths (figures and CSV).

    Raises
    ------
    ValueError
        If ``metric`` is unknown or ``weight`` is used with another
        metric.
    """
    # Files only, no display needed.
    import matplotlib
    matplotlib.use("Agg")
    if metric not in overlap.METRICS:
        raise ValueError(f"metric must be one of {overlap.METRICS}")
    if weight != 1 and metric != "TSS":
        raise ValueError("weight modifies TSS; use it with metric='TSS'")
    sweep = ScoredSweep(overlap_dir, combine)
    # Default destination: <overlap folder>/figures.
    if out_dir:
        out_dir = Path(out_dir)
    elif Path(overlap_dir).is_dir():
        out_dir = Path(overlap_dir) / "figures"
    else:
        out_dir = Path(overlap_dir).parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    LOG.info("%d maps; swept parameters: %s; layers: %s; score: %s",
             sweep.n,
             ", ".join(f"{p} ({len(sweep.unique_values(p))})"
                       for p in sweep.params),
             ", ".join(lab for lab, _ in sweep.layers),
             score_axis_label(metric, weight))
    apply_plot_style()
    written = {}

    def emit(name, fig, table):
        """Save one figure and its table, and record the paths.

        Parameters
        ----------
        name : str
            File stem.
        fig : matplotlib.figure.Figure
            The figure.
        table : list of dict
            Data behind it.
        """
        written[name] = save_figure(fig, out_dir, name, formats)
        write_table_csv(out_dir / f"{name}.csv", table)
        written[name].append(str(out_dir / f"{name}.csv"))
        LOG.info("wrote %s (%s)", name,
                 ", ".join(Path(p).suffix[1:] for p in written[name]))

    emit("fig1_response_surfaces",
         *fig_response_surfaces(sweep, metric, weight))
    emit("fig2_profiles", *fig_profiles(sweep, metric, weight))
    fig, table, idx = fig_variance_decomposition(sweep, metric, weight)
    emit("fig3_variance_decomposition", fig, table)
    # The headline numbers.
    for label, _ in sweep.layers:
        LOG.info("variance of the score explained (%s): %s", label,
                 ", ".join(f"{SHORT[p]} {100 * idx[label][p][0]:.0f}% "
                           f"alone / {100 * idx[label][p][1]:.0f}% total"
                           for p in sweep.params))
    emit("fig4_tradeoff", *fig_tradeoff(sweep, metric, weight))
    # W from 0 to max_weight in steps of 0.01.
    weights = np.round(np.arange(0.0, max_weight + 1e-9, 0.01), 4)
    emit("fig5_weight_sensitivity", *fig_weight_sensitivity(sweep, weights))
    # Needs two observation layers + combined.
    if len(sweep.layers) >= 3:
        emit("fig6_layer_agreement",
             *fig_layer_agreement(sweep, metric, weight))
    return written


def main(argv=None):
    """Write the sensitivity figures from the command line.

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
        description="Sensitivity figures from a scored parameter sweep",
        epilog="example: python -m capella_flood.sensitivity "
               "results/event1/overlap -w 2.5")
    ap.add_argument("overlap_dir",
                    help="output folder of capella_flood.overlap (with "
                         "overlap_all.csv)")
    ap.add_argument("-o", "--out",
                    help="figure folder (default <overlap_dir>/figures)")
    ap.add_argument("--metric", choices=overlap.METRICS, default="TSS",
                    help="score shown (default TSS)")
    ap.add_argument("-w", "--weight", type=float, default=1.0,
                    help="false-alarm weight W: score = hit - W x false "
                         "alarm (default 1 = TSS)")
    ap.add_argument("--combine", choices=overlap.COMBINES, default="union",
                    help="how 'Combined' is formed")
    ap.add_argument("--max-weight", type=float, default=5.0,
                    help="largest W in the weight figure (default 5)")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"],
                    help="figure formats (default pdf png)")
    a = ap.parse_args(argv)
    workflow.configure_console_logging()
    make_figures(a.overlap_dir, a.out, a.metric, a.weight, a.combine,
                 a.max_weight, tuple(a.formats))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
