r"""Agreement (consensus) map of the best parameter combinations (stage 3).

Where this fits
---------------
Run after :mod:`capella_flood.overlap`. It takes the top *N* maps of one of
its rankings, counts for every pixel how many of them map it as flood, and
writes::

    consensus_<ranking>_top<N>.tif           count of the N maps flagging
                                             each pixel (255 = masked)
    consensus_<ranking>_top<N>.pdf/.png      figure: whole scene +
                                             observation area
    consensus_<ranking>_top<N>_ensemble.csv  scores of the agreement map at
                                             several agreement levels
    consensus_<ranking>_top<N>_features.csv  how many of the N maps detect
                                             each observed feature

Run::

    python -m capella_flood.consensus results/event1/overlap --top 20
    python -m capella_flood.consensus results/event1/overlap --top 10 \
        --ranking Road_Flooding -w 2.5

Why it helps
------------
* Pixels flagged by nearly all good parameter sets are robust detections;
  pixels flagged by only a few depend on the exact parameters.
* Thresholding the counts ("flagged by at least half of the top N") gives
  an ensemble map. Its scores (``_ensemble.csv``) show whether combining
  the good settings beats any single one.
* ``_features.csv`` lists the observed polygons that the good maps detect
  consistently, rarely or never (e.g. narrow roads under trees, radar
  shadow), which is where the method's limits are.
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Command-line interface.
import argparse
# Read overlap_all.csv.
import csv
# Read overlap_summary.json.
import json
# Progress messages.
import logging
# ceil.
import math
# Silence expected NaN warnings in block reductions.
import warnings
# Filesystem paths.
from pathlib import Path

# Array maths.
import numpy as np

# Map codes, scoring, raster I/O, plot style, shapefiles and logging.
from . import ndfi, overlap, raster, sensitivity, vector, workflow

# Explicit logger name: __name__ is "__main__" under "python -m".
LOG = logging.getLogger("capella_flood.consensus")

# Agreement levels scored: any, a quarter, half, three quarters, all.
LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
# Five agreement classes in the figure.
CLASS_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
# Blue ramp steps 250-700 for the (ordinal) classes.
CLASS_COLORS = ("#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b")
# Outline colours of the observation layers: black, orange, aqua.
OUTLINE_COLORS = (sensitivity.INK, "#eb6834", "#1baf7a")
# Permanent water: flat neutral.
WATER_COLOR = "#d3d2cc"


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def resolve_recorded_path(path, start):
    """Find a path recorded in the overlap summary.

    The overlap step records paths relative to the folder it ran from,
    which may differ from the current folder. Relative paths are therefore
    tried from ``start`` and each of its parents.

    Parameters
    ----------
    path : str
        Path as written in ``overlap_summary.json`` or ``overlap_all.csv``.
    start : str or pathlib.Path
        Folder to search upwards from (normally the overlap folder).

    Returns
    -------
    pathlib.Path
        Existing path.

    Raises
    ------
    FileNotFoundError
        If the path cannot be found.
    """
    p = Path(path)
    # Absolute, or valid from the current folder.
    if p.is_absolute() or p.exists():
        return p
    # Try relative to start and each of its parents.
    for parent in [Path(start).resolve(), *Path(start).resolve().parents]:
        if (parent / p).exists():
            return parent / p
    raise FileNotFoundError(f"{path} not found (relative to the current "
                            f"folder or above {start}); pass --shapefiles")


def load_overlap_rows(overlap_dir):
    """Load ``overlap_all.csv`` without left-over maps of earlier runs.

    Parameters
    ----------
    overlap_dir : str or pathlib.Path
        Output folder of :mod:`capella_flood.overlap`.

    Returns
    -------
    list of dict
        Rows with numbers converted to floats (text left as is).
    """
    with open(Path(overlap_dir) / "overlap_all.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    # Rows without a sweep threshold come from an earlier run.
    if rows and "threshold" in rows[0] and any(r["threshold"] for r in rows):
        n0 = len(rows)
        rows = [r for r in rows if r["threshold"]]
        if len(rows) < n0:
            LOG.warning("ignoring %d maps without a sweep threshold "
                        "(earlier run)", n0 - len(rows))
    # Convert every value that parses as a number.
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            try:
                d[k] = float(v)
            except (TypeError, ValueError):
                d[k] = v
        out.append(d)
    return out


def select_top_rows(rows, prefix, top, weight=1.0):
    """Return the ``top`` rows by ``hit - weight * false alarm``.

    Uses the same tie-breaks as :func:`capella_flood.overlap.rank_rows`.
    Each row gets a ``_score`` entry.

    Parameters
    ----------
    rows : list of dict
        Rows of :func:`load_overlap_rows`.
    prefix : str
        Layer column prefix (``all``, ``mean`` or a layer name).
    top : int
        Number of rows.
    weight : float, default 1
        False-alarm weight W.

    Returns
    -------
    list of dict
        Best rows first.

    Raises
    ------
    ValueError
        If the table has no columns for ``prefix``.
    """
    hit, fa = f"{prefix}_hit_pct", f"{prefix}_false_alarm_pct"
    if hit not in rows[0]:
        raise ValueError(f"no columns for {prefix!r} in overlap_all.csv")
    # Weighted score of every row.
    for r in rows:
        r["_score"] = r[hit] - weight * r[fa]
    return overlap.rank_rows(rows, "_score", top, fa)


def resolve_map_path(row, overlap_dir):
    """Find the map file of an overlap row.

    Parameters
    ----------
    row : dict
        Row of ``overlap_all.csv`` (its ``map`` entry is used).
    overlap_dir : str or pathlib.Path
        Overlap folder (search start, see :func:`resolve_recorded_path`).

    Returns
    -------
    pathlib.Path
        Existing map file, found even when the overlap step ran from
        another folder.
    """
    return resolve_recorded_path(row["map"], overlap_dir)


# --------------------------------------------------------------------------
# Consensus
# --------------------------------------------------------------------------
def build_consensus(overlap_dir, top=20, ranking="combined", weight=1.0,
                    out_dir=None, shapefiles=None, formats=("pdf", "png"),
                    figure=True):
    """Count flood flags of the top maps, score the ensemble, write outputs.

    Parameters
    ----------
    overlap_dir : str or pathlib.Path
        Output folder of :mod:`capella_flood.overlap`.
    top : int, default 20
        Number of best maps combined.
    ranking : str, default "combined"
        ``"combined"`` or a layer name (as in ``top_<name>.csv``).
    weight : float, default 1
        False-alarm weight W of the ranking (``hit - W * false alarm``;
        1 = TSS).
    out_dir : str, optional
        Destination (default: ``overlap_dir``).
    shapefiles : list of str, optional
        Observation shapefiles (default: those recorded in
        ``overlap_summary.json``).
    formats : tuple of str
        Figure formats.
    figure : bool, default True
        Draw the figure (needs matplotlib).

    Returns
    -------
    dict
        Paths, the selected maps and the ensemble scores.

    Raises
    ------
    ValueError
        If ``ranking`` is unknown or a map is on another grid.
    """
    overlap_dir = Path(overlap_dir)
    out_dir = Path(out_dir) if out_dir else overlap_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    # Settings of the overlap run (layer names, area, buffers).
    settings = json.loads(
        (overlap_dir / "overlap_summary.json").read_text())["settings"]
    names = settings["names"]
    # Column prefix of the ranking.
    if ranking == "combined":
        union = settings.get("combine", "union") == "union"
        prefix = "all" if union else "mean"
    else:
        prefix = ranking
    if ranking != "combined" and ranking not in names:
        raise ValueError(f"ranking must be 'combined' or one of {names}")
    # The top maps.
    rows = load_overlap_rows(overlap_dir)
    best = select_top_rows(rows, prefix, top, weight)
    n = len(best)
    # Output file stem.
    tag = f"consensus_{ranking}_top{n}" + (f"_w{weight:g}"
                                           if weight != 1 else "")
    LOG.info("combining the top %d maps for %s (score = hit - %g x false "
             "alarm): scores %.1f to %.1f", n, ranking, weight,
             best[0]["_score"], best[-1]["_score"])

    # ---- Observations on the map grid (same settings as overlap) -------
    shp = shapefiles or [str(resolve_recorded_path(p, overlap_dir))
                         for p in settings["shapefiles"]]
    layers = [vector.read_shapefile(p, nm) for p, nm in zip(shp, names)]
    first = raster.read_raster(resolve_map_path(best[0], overlap_dir))
    obs = overlap.Observations(layers, first, settings.get("area", "bbox"),
                               settings.get("buffer_m", 100.0),
                               settings.get("point_buffer_m", 10.0))
    r0, r1, c0, c1 = obs.window
    fmin = settings.get("feature_min_pct", 0.0)

    # ---- Counts and per-feature detections -----------------------------
    # Number of maps flagging each pixel.
    counts = np.zeros(first.data.shape, np.uint16)
    # Per layer and feature: maps that detect it, and the summed share of
    # its pixels flagged.
    detected = {nm: np.zeros(obs.info[nm]["n_features"], int)
                for nm in names}
    flooded_share = {nm: np.zeros(obs.info[nm]["n_features"])
                     for nm in names}
    # Scores of each selected map, for comparison with the ensemble.
    singles = []
    for i, row in enumerate(best):
        # The first map is already loaded.
        if i == 0:
            data = first.data
        else:
            data = raster.read_raster(resolve_map_path(row,
                                                       overlap_dir)).data
        if data.shape != counts.shape:
            raise ValueError(f"{row['map']} is on a different grid than "
                             f"{best[0]['map']}")
        counts += data == ndfi.FLOOD
        # The observation window, flattened.
        win = data[r0:r1, c0:c1]
        flood_w = (win == ndfi.FLOOD).ravel()
        valid_w = (win != ndfi.MASKED).ravel()
        for nm in names:
            fid, idx = obs.features[nm]
            nf = obs.info[nm]["n_features"]
            # Evaluated and flooded pixels per feature.
            n_valid = np.bincount(fid, weights=valid_w[idx].astype(float),
                                  minlength=nf)
            n_flood = np.bincount(
                fid, weights=(flood_w[idx] & valid_w[idx]).astype(float),
                minlength=nf)
            share = np.divide(n_flood, n_valid, out=np.zeros(nf),
                              where=n_valid > 0)
            # Detected: some flood, and more than fmin percent of it.
            detected[nm] += (n_flood > 0) & (100 * share > fmin)
            flooded_share[nm] += share
        singles.append(overlap.score_map(win, obs, fmin))
        LOG.info("  %2d. %s (score %.1f)", i + 1, row["map_file"],
                 row["_score"])
    # Masked / permanent-water codes of the best map.
    base = first.data
    # Counts with 255 where the best map is masked.
    counts_out = np.where(base == ndfi.MASKED, 255, counts).astype(np.uint8)
    tif = out_dir / f"{tag}.tif"
    raster.write_raster(tif, raster.Raster(counts_out, first.transform,
                                           first.crs, 255))

    # ---- Ensemble maps at several agreement levels ---------------------
    ens = []
    cw, bw = counts[r0:r1, c0:c1], base[r0:r1, c0:c1]
    for level in LEVELS:
        # "any" means at least one map.
        need = max(1, math.ceil(level * n))
        # Masked and water from the best map; flood where enough maps
        # agree; dry elsewhere.
        codes = np.where(
            bw == ndfi.MASKED, ndfi.MASKED,
            np.where(bw == ndfi.PERMANENT_WATER, ndfi.PERMANENT_WATER,
                     np.where(cw >= need, ndfi.FLOOD,
                              ndfi.DRY))).astype(np.uint8)
        # Scored like a single map.
        s = overlap.score_map(codes, obs, fmin)
        ens.append(_ensemble_row(f"flagged by >= {need} of {n}", s, names,
                                 prefix, weight))
    # Reference rows: the best single map, and the mean of the N maps.
    ens.append(_ensemble_row("best single map", singles[0], names, prefix,
                             weight))
    mean_single = {k: float(np.nanmean([s[k] for s in singles]))
                   for k in singles[0]}
    ens.append(_ensemble_row(f"mean of the {n} single maps", mean_single,
                             names, prefix, weight))
    ens_path = out_dir / f"{tag}_ensemble.csv"
    sensitivity.write_table_csv(ens_path, ens)
    for e in ens:
        LOG.info("  %-28s hit %5.1f%%  false alarm %5.1f%%  score %5.1f  "
                 "puddles/km2 %.0f", e["map"], e[f"{prefix}_hit_pct"],
                 e[f"{prefix}_false_alarm_pct"], e["score"],
                 e["puddles_per_km2"])

    # ---- Per-feature detection -----------------------------------------
    feats = []
    for nm in names:
        fid, idx = obs.features[nm]
        # Burned pixels per feature.
        area_px = np.bincount(fid, minlength=obs.info[nm]["n_features"])
        for j in range(obs.info[nm]["n_features"]):
            feats.append(dict(layer=nm, feature=j,
                              area_m2=float(area_px[j] * obs.pixel_area),
                              detected_by=int(detected[nm][j]),
                              detected_share=detected[nm][j] / n,
                              mean_flooded_share=flooded_share[nm][j] / n))
    feat_path = out_dir / f"{tag}_features.csv"
    sensitivity.write_table_csv(feat_path, feats)
    for nm in names:
        d = np.array([f["detected_share"] for f in feats
                      if f["layer"] == nm])
        LOG.info("%s: %d features; detected by all top maps: %d, by at "
                 "least half: %d, by none: %d", nm, d.size,
                 int(np.sum(d == 1)), int(np.sum(d >= 0.5)),
                 int(np.sum(d == 0)))

    out = dict(geotiff=str(tif), ensemble=str(ens_path),
               features=str(feat_path), maps=[r["map_file"] for r in best],
               ensemble_scores=ens)
    if figure:
        out["figure"] = draw_consensus_figure(
            counts, base, n, first.transform, layers, obs,
            resolve_map_path(best[0], overlap_dir), ranking, weight,
            out_dir / tag, formats)
    for k in ("geotiff", "ensemble", "features"):
        LOG.info("wrote %s", out[k])
    return out


def _ensemble_row(label, s, names, prefix, weight):
    """Build one row of the ensemble table.

    Parameters
    ----------
    label : str
        Row label (``map`` column).
    s : dict
        Scores from :func:`overlap.score_map`.
    names : list of str
        Layer names.
    prefix : str
        Column prefix of the ranking.
    weight : float
        False-alarm weight W.

    Returns
    -------
    dict
        Label, weighted score, the main metrics of the ranking prefix and
        of each other layer, and the puddle columns.
    """
    row = dict(map=label, score=(s[f"{prefix}_hit_pct"]
                                 - weight * s[f"{prefix}_false_alarm_pct"]))
    # The ranking's own prefix first, then every other layer.
    for p in [prefix] + [nm for nm in names if nm != prefix]:
        for c in ("hit_pct", "false_alarm_pct", "TSS", "precision",
                  "features_hit_pct"):
            row[f"{p}_{c}"] = s.get(f"{p}_{c}", np.nan)
    row.update(puddles_per_km2=s["puddles_per_km2"],
               puddle_area_pct=s["puddle_area_pct"])
    return row


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
def _block_reduce(a, f, how="mean"):
    """Downsample a 2-D array by an integer factor, ignoring NaN.

    Parameters
    ----------
    a : numpy.ndarray
        2-D array.
    f : int
        Block size; 1 or less returns ``a`` unchanged.
    how : {"mean", "max"}, default "mean"
        Reduction within each block.

    Returns
    -------
    numpy.ndarray
        Reduced array (incomplete edge blocks are dropped).
    """
    if f <= 1:
        return a
    # Whole blocks only.
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    # Reshape to (block row, row in block, block col, col in block).
    b = a[:h, :w].reshape(h // f, f, w // f, f)
    # All-NaN blocks warn; their NaN result is expected.
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if how == "mean":
            return np.nanmean(b, axis=(1, 3))
        return np.nanmax(b, axis=(1, 3))


def _load_backdrop_db(sweep_dir, shape):
    """Load the pre-flood composite in dB as a figure background.

    Parameters
    ----------
    sweep_dir : str or pathlib.Path
        Sweep output folder (with ``mean_before.tif``).
    shape : tuple of int
        Expected grid shape.

    Returns
    -------
    numpy.ndarray or None
        Backscatter in dB, or None if the file is missing or on another
        grid.
    """
    path = Path(sweep_dir) / "mean_before.tif"
    if not path.exists():
        return None
    d = raster.read_raster(path).data.astype(np.float32)
    if d.shape != shape:
        return None
    # Linear power (ndfi.mode: linear) has a positive median: to dB.
    if np.nanmedian(d) > 0:
        with np.errstate(divide="ignore", invalid="ignore"):
            d = 10 * np.log10(d)
    d[~np.isfinite(d)] = np.nan
    return d


def add_scale_bar(ax, extent, km=None):
    """Draw a simple scale bar in the lower-left corner of a map panel.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Map panel (axes in metres).
    extent : tuple of float
        ``(left, right, bottom, top)`` in metres.
    km : float, optional
        Bar length; default about a fifth of the panel, rounded to a
        "nice" value.
    """
    width = extent[1] - extent[0]
    # About a fifth of the panel, rounded to a nice length.
    if km is None:
        nice = [0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10]
        km = min(nice, key=lambda v: abs(v * 1000 - width / 5))
    # Bar start, 5 % in from the lower-left corner.
    x0 = extent[0] + 0.05 * width
    y0 = extent[2] + 0.05 * (extent[3] - extent[2])
    ax.plot([x0, x0 + km * 1000], [y0, y0], color=sensitivity.INK, lw=2.2,
            solid_capstyle="butt", zorder=8)
    # Label in metres below 1 km, else in km.
    ax.text(x0 + km * 500, y0 + 0.02 * (extent[3] - extent[2]),
            f"{km * 1000:g} m" if km < 1 else f"{km:g} km", ha="center",
            va="bottom", fontsize=6.5, color=sensitivity.INK, zorder=9,
            bbox=dict(facecolor=sensitivity.SURFACE, edgecolor="none",
                      pad=0.6, alpha=0.8))


def draw_observation_outlines(ax, layers, epsg, lw=0.8):
    """Draw observed features as outlines with a light halo.

    The halo keeps them visible on dark and light fills alike.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Map panel (axes in grid coordinates).
    layers : list of vector.Layer
        Observation layers.
    epsg : int
        EPSG code of the grid.
    lw : float, default 0.8
        Line width.
    """
    from matplotlib import patheffects
    halo = [patheffects.withStroke(linewidth=lw + 1.6,
                                   foreground=sensitivity.SURFACE)]
    for li, ly in enumerate(layers):
        color = OUTLINE_COLORS[li % len(OUTLINE_COLORS)]
        for feat in ly.features:
            # Polygons have several rings; a point feature is one array.
            for part in (feat if ly.kind == "polygon" else [feat]):
                xy = vector.transform_to_grid_crs(part, ly.crs, epsg)
                if ly.kind == "polygon":
                    # Close the ring.
                    xy = np.vstack([xy, xy[:1]])
                    ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw,
                            zorder=6, solid_joinstyle="round",
                            path_effects=halo)
                else:
                    ax.plot(xy[:, 0], xy[:, 1], "o", ms=2, color=color,
                            zorder=6, path_effects=halo)


def draw_consensus_figure(counts, base, n, transform, layers, obs, best_map,
                          ranking, weight, stem, formats):
    """Draw the agreement share over the scene and the observation area.

    Parameters
    ----------
    counts : numpy.ndarray of uint16
        Number of the top maps flagging each pixel.
    base : numpy.ndarray of uint8
        Codes of the best map (masked / permanent water).
    n : int
        Number of maps combined.
    transform : tuple of float
        Map geotransform.
    layers : list of vector.Layer
        Observation layers.
    obs : overlap.Observations
        Observations (window and CRS).
    best_map : pathlib.Path
        Best map file (its sweep folder provides the backdrop).
    ranking : str
        Ranking name, for the title.
    weight : float
        False-alarm weight W, for the title.
    stem : pathlib.Path
        Output path without extension.
    formats : sequence of str
        Figure formats.

    Returns
    -------
    list of str
        Written figure paths.
    """
    # Files only, no display needed.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    sensitivity.apply_plot_style()
    # Share of the top maps flagging each pixel; NaN where masked.
    share = counts.astype(np.float32) / n
    share[base == ndfi.MASKED] = np.nan
    water_px = (base == ndfi.PERMANENT_WATER).astype(np.float32)
    # Pre-flood backscatter from <sweep>/mean_before.tif.
    back = _load_backdrop_db(Path(best_map).parent.parent, counts.shape)
    x0, dx, _, y0, _, dy = transform
    h, w = counts.shape
    r0, r1, c0, c1 = obs.window
    epsg = vector.epsg_of_grid(obs.crs)
    # Five discrete agreement classes.
    cmap = ListedColormap(CLASS_COLORS)
    norm = BoundaryNorm(CLASS_EDGES, cmap.N)
    # Grey stretch of the backdrop.
    if back is not None:
        gray_lo, gray_hi = np.nanpercentile(back, [2, 98])
    else:
        gray_lo, gray_hi = (0, 1)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.75),
                             gridspec_kw=dict(wspace=0.05,
                                              width_ratios=[1, 1]))
    # Each panel: title, pixel window, block factor (<= ~1600 px drawn).
    panels = [("Whole scene", (0, h, 0, w),
               max(1, math.ceil(max(h, w) / 1600))),
              ("Observation area", (r0, r1, c0, c1),
               max(1, math.ceil(max(r1 - r0, c1 - c0) / 1600)))]
    for ax, (title, (a0, a1, b0, b1), f) in zip(axes, panels):
        # left, right, bottom, top in metres.
        ext = (x0 + b0 * dx, x0 + b1 * dx, y0 + a1 * dy, y0 + a0 * dy)
        # Faded pre-flood backscatter for context.
        if back is not None:
            ax.imshow(_block_reduce(back[a0:a1, b0:b1], f), cmap="gray",
                      vmin=gray_lo, vmax=gray_hi, extent=ext, alpha=0.45,
                      interpolation="nearest", rasterized=True)
        # Permanent water in flat grey.
        wat = _block_reduce(water_px[a0:a1, b0:b1], f)
        ax.imshow(np.ma.masked_less(wat, 0.5),
                  cmap=ListedColormap([WATER_COLOR]), vmin=0, vmax=1,
                  extent=ext, interpolation="nearest", rasterized=True)
        # Agreement share; the zoomed panel keeps small detections (max).
        how = "max" if f > 1 and title == "Observation area" else "mean"
        s = _block_reduce(share[a0:a1, b0:b1], f, how)
        im = ax.imshow(np.ma.masked_where(~(s > 0), s), cmap=cmap,
                       norm=norm, extent=ext, interpolation="nearest",
                       rasterized=True)
        draw_observation_outlines(ax, layers, epsg,
                                  0.8 if title != "Whole scene" else 0.5)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal")
        # Map panels: no ticks or grid, thin frame.
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_color(sensitivity.AXIS)
            side.set_linewidth(0.6)
        ax.set_title(title, color=sensitivity.INK, loc="left")
        add_scale_bar(ax, ext)
    # Outline of the observation area on the whole-scene panel.
    zx0, zx1 = x0 + c0 * dx, x0 + c1 * dx
    zy0, zy1 = y0 + r1 * dy, y0 + r0 * dy
    axes[0].add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0,
                                fill=False, ec=sensitivity.INK, lw=0.8,
                                zorder=7))
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05,
                      pad=0.04, aspect=45, shrink=0.6)
    cb.set_ticks([0.1, 0.3, 0.5, 0.7, 0.9],
                 labels=["≤ 20 %", "20–40 %", "40–60 %", "60–80 %",
                         "80–100 %"])
    cb.set_label(f"Share of the top {n} maps flagging flood",
                 color=sensitivity.INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    # Legend: one line per observation layer, plus permanent water.
    handles = [Line2D([], [], color=OUTLINE_COLORS[i % 3], lw=1.2)
               for i in range(len(layers))]
    handles.append(Rectangle((0, 0), 1, 1, fc=WATER_COLOR, ec="none"))
    labels = ([ly.name.replace("_", " ") for ly in layers]
              + ["Permanent water"])
    fig.legend(handles, labels, loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, 0.93), handlelength=1.6,
               columnspacing=1.4)
    if ranking == "combined":
        rank_txt = "all layers together"
    else:
        rank_txt = ranking.replace("_", " ")
    back_note = ("; background: pre-flood backscatter"
                 if back is not None else "")
    fig.text(0.5, 1.0, f"Agreement of the {n} best maps for {rank_txt} "
             f"(score = hit − {weight:g} × false alarm){back_note}",
             ha="center", va="bottom", color=sensitivity.MUTED,
             fontsize=6.5)
    paths = []
    for fmt in formats:
        p = f"{stem}.{fmt}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def main(argv=None):
    """Build the consensus map from the command line.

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
        description="Agreement map of the best maps of a scored sweep",
        epilog="example: python -m capella_flood.consensus "
               "results/event1/overlap --top 20")
    ap.add_argument("overlap_dir",
                    help="output folder of capella_flood.overlap")
    ap.add_argument("-n", "--top", type=int, default=20,
                    help="number of best maps combined (default 20)")
    ap.add_argument("--ranking", default="combined",
                    help="'combined' (default) or a layer name, e.g. "
                         "Road_Flooding")
    ap.add_argument("-w", "--weight", type=float, default=1.0,
                    help="false-alarm weight of the ranking: score = hit - "
                         "W x false alarm (default 1 = TSS)")
    ap.add_argument("-s", "--shapefiles", nargs="+",
                    help="observation shapefiles (default: from the "
                         "overlap run)")
    ap.add_argument("-o", "--out",
                    help="output folder (default: the overlap folder)")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"],
                    help="figure formats (default pdf png)")
    a = ap.parse_args(argv)
    workflow.configure_console_logging()
    build_consensus(a.overlap_dir, a.top, a.ranking, a.weight, a.out,
                    a.shapefiles, tuple(a.formats))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
