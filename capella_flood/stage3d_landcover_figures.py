r"""Stage 3d: figures 11-12, land cover of flooding and road profiles.

Where this fits
---------------
Run after stage 2 (``stage2_score_maps``); it
combines a scored sweep with NOAA C-CAP land cover / impervious rasters
and road centerlines::

    python -m capella_flood.stage3d_landcover_figures results/event1/overlap \
        --landcover data/2021_CCAP_J1488423 \
        --impervious data/2021_ccap_v2_impervious_nc_J1488424 \
        --centerlines data/CarteretGIS.CARTERET.Centerlines

Figure 11, ``fig11_unreported_flood_landcover``
    Flood pixels outside every observed feature ("unreported flooding"),
    split into land-cover categories, for the best map at several
    false-alarm weights W, in the evaluation area and over the whole
    scene. Each pixel gets the first category that applies:

    1. *Road surface*: impervious (1 m C-CAP) and within
       ``road_surface_m`` of a road centerline;
    2. *Roadside*: pervious and within ``roadside_m`` of a centerline
       (shoulders, ditches, verges);
    3. *Other impervious*: roofs, driveways, parking;
    4. *Marsh*: emergent wetland (C-CAP 15, 18);
    5. *Other wetland*: forested / scrub wetland, aquatic bed (13, 14,
       16, 17, 22, 23);
    6. *Developed, pervious*: lawns and yards in developed land (2-5);
    7. *Grass / agriculture* (6-8); 8. *Forest / scrub* (9-12);
    9. *Bare / shore* (19, 20); 10. *Unclassified*.

    Permanent water (the sweep's water mask, e.g. NHDPlus HR plus C-CAP
    1 m water) is excluded. The 1 m impervious layer decides categories
    1-3; the 30 m land-cover classes only label the remaining pervious
    pixels.

Figure 12, ``fig12_road_cross_section``
    Every land pixel within ``profile_m`` of a road centerline is assigned
    to its nearest centerline and binned by distance. Pixels whose nearest
    centerline lies inside a reported road-flooding feature form the
    *flooded* group, all other road pixels in the evaluation area the
    *control*. Panels: impervious share (where the paved surface ends),
    the unsmoothed NDFI (median and interquartile range) and the
    separability of flooded vs control (AUC of the NDFI). The table
    also holds the pre- and post-flood backscatter, their change and how
    often the best map flags each distance.

``fig12_schematic``
    How the corridors are built, drawn on the real data: every road's
    corridor in the evaluation area, and a zoom on the largest road
    polygon with 5 m distance bands and example pixels.

``fig12_combined``
    The zoom map over grayscale Esri World Imagery (with a context inset)
    above the three cross-section panels; written at 600 dpi. Without
    network access the pre-flood radar image is used instead.

Coordinates: the grid is WGS84 / UTM; NAD83 / UTM rasters are sampled with
the built-in projection (nearest neighbor at the grid pixel centers,
NAD83 taken as WGS84); centerlines in other CRSs (e.g. State Plane) need
``pyproj``.
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Command-line interface.
import argparse
# Sweep summary.
import json
# Progress messages.
import logging
# ceil / floor.
import math
# Filesystem paths.
from pathlib import Path

# Array math.
import numpy as np
# Distances to the centerlines.
from scipy import ndimage

# Building blocks used here (see capella_flood/core).
from .core import (download_cache, flood_index, geotiff_io,
                   permanent_water, plot_style, run_logging, scored_maps,
                   shapefile_io, statistics)


# Explicit logger name: __name__ is "__main__" under "python -m".
LOG = logging.getLogger("capella_flood.stage3d_landcover_figures")

# Land-cover categories as (code, label), in priority order.
CATEGORIES = (
    (1, "Road surface"),
    (2, "Roadside (shoulder, ditch)"),
    (3, "Other impervious"),
    (4, "Marsh (emergent wetland)"),
    (5, "Other wetland"),
    (6, "Developed, pervious"),
    (7, "Grass / agriculture"),
    (8, "Forest / scrub"),
    (9, "Bare / shore"),
    (10, "Unclassified"),
)
# C-CAP classes that make up categories 4-9.
CCAP_GROUPS = {4: (15, 18), 5: (13, 14, 16, 17, 22, 23), 6: (2, 3, 4, 5),
               7: (6, 7, 8), 8: (9, 10, 11, 12), 9: (19, 20)}
# One color per weight W (categorical slots 1-3).
SERIES_COLORS = plot_style.LAYER_COLORS


# --------------------------------------------------------------------------
# Rasters and lines on the analysis grid
# --------------------------------------------------------------------------
def read_centerlines(path, grid_epsg):
    """Read road centerlines in grid coordinates.

    All vertices are projected in one call, which is much faster than
    projecting each line separately.

    Parameters
    ----------
    path : str or pathlib.Path
        Polyline shapefile (or a folder holding one).
    grid_epsg : int
        EPSG code of the grid.

    Returns
    -------
    list of list of numpy.ndarray
        One single-part feature per line part, as expected by
        :func:`shapefile_io.burn_lines`.

    Raises
    ------
    ValueError
        If the shapefile does not hold polylines.
    """
    ly = shapefile_io.read_shapefile(path)
    if ly.kind != "line":
        raise ValueError(f"{path}: expected road centerlines (polylines), "
                         f"found {ly.kind}")
    # Every part of every feature.
    parts = [p for f in ly.features for p in f]
    # Project all vertices at once, then split back into parts.
    allxy = shapefile_io.transform_to_grid_crs(
        np.vstack(parts), ly.crs, grid_epsg
    )
    cut = np.cumsum([len(p) for p in parts])[:-1]
    return [[p] for p in np.split(allxy, cut)]


def distance_to_mask(mask, max_d, pixel, chunk_rows=1024):
    """Compute each pixel's distance (m) to the nearest True pixel.

    Exact up to ``max_d``; larger distances are capped at ``max_d +
    pixel``. Computed in row chunks with a halo of ``max_d`` so the whole
    scene fits in memory.

    Parameters
    ----------
    mask : numpy.ndarray of bool
        Target pixels (e.g. centerlines).
    max_d : float
        Largest distance of interest (m).
    pixel : float
        Pixel size (m).
    chunk_rows : int, default 1024
        Rows per chunk.

    Returns
    -------
    numpy.ndarray of float32
        Distances in meters.
    """
    # Rows of context needed above and below each chunk.
    halo = int(math.ceil(max_d / pixel)) + 1
    # Default: beyond the range of interest.
    out = np.full(mask.shape, np.float32(max_d + pixel), np.float32)
    for a in range(0, mask.shape[0], chunk_rows):
        b = min(mask.shape[0], a + chunk_rows)
        # Chunk plus halo, clipped to the grid.
        a0, b0 = max(0, a - halo), min(mask.shape[0], b + halo)
        sub = mask[a0:b0]
        # No target nearby: keep the default.
        if not sub.any():
            continue
        # Distance within the padded chunk, then keep the chunk's rows.
        d = ndimage.distance_transform_edt(~sub, sampling=pixel)
        d = d[a - a0:a - a0 + (b - a)]
        out[a:b] = np.minimum(d, max_d + pixel)
    return out


def classify_land_cover(imperv, lc, water_mask, dist, road_surface_m,
                        roadside_m):
    """Assign each pixel a land-cover category (first matching rule wins).

    Permanent water (``water_mask``) is never land: such pixels get
    "Unclassified" and are excluded from every statistic anyway.

    Parameters
    ----------
    imperv : numpy.ndarray
        C-CAP impervious (1 = impervious).
    lc : numpy.ndarray
        C-CAP land-cover class.
    water_mask : numpy.ndarray of bool
        Permanent water of the sweep.
    dist : numpy.ndarray
        Distance to the nearest road centerline (m).
    road_surface_m : float
        Impervious pixels within this distance are road surface.
    roadside_m : float
        Pervious pixels within this distance are roadside.

    Returns
    -------
    numpy.ndarray of uint8
        Category codes (see :data:`CATEGORIES`).
    """
    # Road surface, roadside, other impervious (never on water).
    conds = [(imperv == 1) & (dist <= road_surface_m),
             (imperv != 1) & (dist <= roadside_m),
             imperv == 1]
    conds = [c & ~water_mask for c in conds]
    codes = [1, 2, 3]
    # Then the C-CAP groups.
    for code, classes in CCAP_GROUPS.items():
        conds.append(np.isin(lc, classes))
        codes.append(code)
    # np.select takes the first true condition; the rest is Unclassified.
    return np.select(conds, codes,
                     default=len(CATEGORIES)).astype(np.uint8)


# --------------------------------------------------------------------------
# Figure 11: land cover of unreported flooding
# --------------------------------------------------------------------------
def flood_by_category(cat, codes, observed, region, pixel_area):
    """Summarize flooding per land-cover category in a region.

    Parameters
    ----------
    cat : numpy.ndarray of uint8
        Category codes.
    codes : numpy.ndarray of uint8
        Flood-map codes.
    observed : numpy.ndarray of bool
        Pixels inside observed features.
    region : numpy.ndarray of bool
        Pixels to summarize.
    pixel_area : float
        Square meters per pixel.

    Returns
    -------
    list of dict
        Per category and for ``where`` = "unreported" (outside the
        observations) and "reported" (inside): ``land_km2`` (evaluated
        land), ``flood_km2``, ``flagged_pct`` (share of that land mapped
        as flood) and ``share_pct`` (share of all flood of that kind).
    """
    # Evaluated land in the region, and mapped flood.
    valid = (region & (codes != flood_index.MASKED)
             & (codes != flood_index.PERMANENT_WATER))
    flood = codes == flood_index.FLOOD
    rows = []
    for where, m in (("unreported", valid & ~observed),
                     ("reported", valid & observed)):
        # Land and flood pixels per category code.
        n_cat = np.bincount(cat[m], minlength=len(CATEGORIES) + 1)
        n_flood = np.bincount(cat[m & flood], minlength=len(CATEGORIES) + 1)
        tot = max(n_flood.sum(), 1)
        for code, label in CATEGORIES:
            flagged = (100 * n_flood[code] / n_cat[code] if n_cat[code]
                       else float("nan"))
            rows.append(dict(where=where, category=label,
                             land_km2=n_cat[code] * pixel_area / 1e6,
                             flood_km2=n_flood[code] * pixel_area / 1e6,
                             flagged_pct=flagged,
                             share_pct=100 * n_flood[code] / tot))
    return rows


def fig_unreported(results, weights):
    """Plot unreported flooding by land-cover category, per W and region.

    Parameters
    ----------
    results : list of dict
        Rows of :func:`flood_by_category` with ``W`` and ``region`` added.
    weights : list of float
        False-alarm weights W (one bar series each).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt
    regions = list(dict.fromkeys(r["region"] for r in results))
    fig, axes = plt.subplots(len(regions), 2,
                             figsize=(7.2, 1.0 + 2.5 * len(regions)),
                             squeeze=False, sharey=True,
                             layout="constrained")
    labels = [lab for _, lab in CATEGORIES]
    y = np.arange(len(labels))[::-1]
    bar_h = 0.8 / len(weights)
    panels = (("share_pct", "Share of unreported flood area (%)"),
              ("flagged_pct", "Share of the category mapped as flood (%)"))
    for ri, region in enumerate(regions):
        for ci, (key, xlabel) in enumerate(panels):
            ax = axes[ri, ci]
            for wi, w in enumerate(weights):
                # Value per category for this weight and region.
                vals = {r["category"]: r[key] for r in results
                        if r["region"] == region and r["W"] == w
                        and r["where"] == "unreported"}
                v = np.array([vals.get(lab, np.nan) for lab in labels])
                yy = y + (len(weights) - 1) / 2 * bar_h - wi * bar_h
                ax.barh(yy, np.nan_to_num(v), height=bar_h * 0.86,
                        color=SERIES_COLORS[wi % 3],
                        edgecolor=plot_style.SURFACE, linewidth=0.5,
                        label=f"W = {w:g}")
                # Value labels for the first weight only (the rest are in
                # the table).
                if wi == 0:
                    for yv, vv in zip(yy, v):
                        if np.isfinite(vv) and vv >= 0.5:
                            ax.text(vv + 0.6, yv, f"{vv:.0f}", va="center",
                                    fontsize=5.5, color=plot_style.INK2)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel(xlabel)
            if ci == 0:
                ax.set_title(f"{region}", color=plot_style.INK, loc="left")
        axes[ri, 0].set_yticks(y, labels)
        axes[ri, 0].tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=SERIES_COLORS[i % 3])
               for i in range(len(weights))]
    fig.legend(handles, [f"best map at W = {w:g}" for w in weights],
               loc="outside upper center", ncol=len(weights),
               handlelength=1.2)
    return fig


# --------------------------------------------------------------------------
# Figure 12: cross-section of the roads
# --------------------------------------------------------------------------
def cross_section_stats(dist, nearest_in_flooded, land, values, profile_m,
                        pixel, auc_on="change_db", direction="low"):
    """Compute statistics per distance bin for flooded and control roads.

    Parameters
    ----------
    dist : numpy.ndarray
        Distance to the nearest centerline (m).
    nearest_in_flooded : numpy.ndarray of bool
        The nearest centerline pixel lies inside a reported road-flooding
        feature.
    land : numpy.ndarray of bool
        Pixels to use (evaluated land, not permanent water).
    values : dict
        Name -> array (e.g. backscatter, change, impervious, flagged).
    profile_m : float
        Largest distance.
    pixel : float
        Bin width (m), normally the grid spacing.
    auc_on : str, default "change_db"
        Entry of ``values`` the AUC of flooded vs control pixels is
        computed on.
    direction : {"low", "high"}, default "low"
        Side of ``auc_on`` that indicates flooding (change in dB: low;
        linear NDFI: high).

    Returns
    -------
    list of dict
        One row per bin and group with medians / quartiles / means and
        the AUC.
    """
    # Bin edges and the bin of each pixel: distance in
    # [edges[i], edges[i + 1]).
    edges = np.arange(0, profile_m + pixel, pixel)
    b = np.digitize(dist, edges) - 1
    rows = []
    for i in range(len(edges) - 1):
        in_bin = land & (b == i)
        groups = {"flooded": in_bin & nearest_in_flooded,
                  "control": in_bin & ~nearest_in_flooded}
        for g, m in groups.items():
            row = dict(distance_m=0.5 * (edges[i] + edges[i + 1]), group=g,
                       n_pixels=int(m.sum()))
            for name, v in values.items():
                s = v[m]
                s = s[np.isfinite(s)]
                if name in ("impervious", "flagged"):
                    # 0 / 1 values: report the share in percent.
                    row[f"{name}_pct"] = (100 * float(s.mean()) if s.size
                                          else np.nan)
                else:
                    # Continuous values: quartiles.
                    q = (np.percentile(s, [25, 50, 75]) if s.size
                         else [np.nan] * 3)
                    row.update({f"{name}_q25": q[0],
                                f"{name}_median": q[1],
                                f"{name}_q75": q[2]})
            rows.append(row)
        # Separability of flooded vs control roads at this distance.
        ch = values[auc_on]
        a = statistics.roc_auc(
            ch[groups["flooded"]], ch[groups["control"]], direction
        )
        for r in rows[-2:]:
            r["auc_flooded_vs_control"] = a
    return rows


@plot_style.publication_style
def fig_cross_section(rows, edge_m, pixel_area, mode="linear",
                      ndfi_key="ndfi", fig=None, letters=("a", "b", "c")):
    """Plot impervious cover, NDFI and AUC against distance (figure 12).

    Styled like figure 7: purple for roads in reported road flooding,
    gray for the other roads, panel letters only, Title Case annotations
    and the legend below. Lines are medians (panel b) or shares (panel
    a); bands are interquartile ranges.

    Parameters
    ----------
    rows : list of dict
        Output of :func:`cross_section_stats`.
    edge_m : float
        Distance of the paved edge (marked in every panel).
    pixel_area : float
        Pixel area (m²), for the areas in the legend.
    mode : {"linear", "db_abs"}, default "linear"
        NDFI mode of the sweep (sets the flood side and the dB note).
    ndfi_key : str, default "ndfi"
        Column stem of the index shown in panel b (``"change_db"`` if the
        sweep has no ``ndfi_raw.tif``).
    fig : matplotlib.figure.Figure or SubFigure, optional
        Draw the panels and their legend into this figure instead of a
        new one.
    letters : tuple of str, default ("a", "b", "c")
        Panel letters.

    Returns
    -------
    matplotlib.figure.Figure
        The figure (or ``fig``).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    road = plot_style.PUBLICATION_COLORS[0]
    ctrl_line, ctrl_fill = "#8A8A8A", plot_style.PUBLICATION_BG_FILL
    groups = {g: [r for r in rows if r["group"] == g]
              for g in ("flooded", "control")}
    x = np.array([r["distance_m"] for r in groups["flooded"]])
    if fig is None:
        fig = plt.figure(figsize=(7.2, 3.0), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.05, wspace=0.06)
    gs = fig.add_gridspec(1, 3)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))
    # a: impervious cover.
    for g, color in (("control", ctrl_line), ("flooded", road)):
        ax_a.plot(x, [r["impervious_pct"] for r in groups[g]], color=color,
                  lw=1.6, zorder=3)
    ax_a.set_ylim(0, 110)
    ax_a.set_yticks(range(0, 101, 20))
    ax_a.set_ylabel("Impervious cover (%)")
    ax_a.annotate(f"Paved Edge\n≈ {edge_m:g} m", (edge_m, 0.55),
                  xycoords=("data", "axes fraction"), xytext=(5, 0),
                  textcoords="offset points", ha="left", va="center",
                  fontsize=6.5, color=plot_style.INK)
    # b: unsmoothed NDFI, median and interquartile range.
    for g, color, fill, alpha in (("control", ctrl_line, ctrl_fill, 1.0),
                                  ("flooded", road, road, 0.18)):
        q25 = [r[f"{ndfi_key}_q25"] for r in groups[g]]
        q75 = [r[f"{ndfi_key}_q75"] for r in groups[g]]
        ax_b.fill_between(x, q25, q75, color=fill, alpha=alpha, lw=0,
                          zorder=1 if g == "control" else 2)
        ax_b.plot(x, [r[f"{ndfi_key}_median"] for r in groups[g]],
                  color=color, lw=1.6, zorder=3)
    ax_b.axhline(0, color=plot_style.AXIS, lw=0.8, zorder=0)
    ax_b.text(0.98, 0, "No Change", transform=ax_b.get_yaxis_transform(),
              ha="right", va="top", fontsize=6.5, color=plot_style.INK)
    # Headroom for the panel letter.
    lo_b, hi_b = ax_b.get_ylim()
    ax_b.set_ylim(lo_b, hi_b + 0.18 * (hi_b - lo_b))
    # Strongest flood signal of the flooded roads.
    med = np.array([r[f"{ndfi_key}_median"] for r in groups["flooded"]])
    i_pk = int(np.nanargmax(med) if mode == "linear"
               else np.nanargmin(med))
    label = f"Peak at {x[i_pk]:g} m"
    if mode == "linear":
        # The linear NDFI maps one-to-one onto the change in dB:
        # (1 - N) / (1 + N) = post / pre.
        db = 10 * np.log10((1 - med[i_pk]) / (1 + med[i_pk]))
        label += f"\n(≈ {db:.1f} dB)".replace("-", "−")
    ax_b.annotate(label, (x[i_pk], med[i_pk]), xytext=(8, 10),
                  textcoords="offset points", ha="left", va="bottom",
                  fontsize=6.5, color=plot_style.INK,
                  arrowprops=dict(arrowstyle="-", color=plot_style.MUTED,
                                  lw=0.6, shrinkA=0, shrinkB=2))
    ax_b.set_ylabel("NDFI, unsmoothed (median)")
    # c: AUC of flooded vs control roads at each distance (same scale as
    # figure 7c).
    ax_c.plot(x, [r["auc_flooded_vs_control"] for r in groups["flooded"]],
              color=road, lw=1.6, marker="o", ms=3.2,
              mec=plot_style.SURFACE, mew=0.5, zorder=3)
    ax_c.axhline(0.5, color=plot_style.AXIS, lw=0.8, zorder=1)
    ax_c.text(0.98, 0.495, "No Separation",
              transform=ax_c.get_yaxis_transform(), ha="right", va="top",
              fontsize=6.5, color=plot_style.INK)
    ax_c.set_ylim(0.45, 1.0)
    ax_c.set_ylabel("AUC")
    for ax, letter in zip((ax_a, ax_b, ax_c), letters):
        # The paved edge in every panel.
        ax.axvline(edge_m, color=plot_style.AXIS, lw=0.8, zorder=0)
        ax.set_xlim(0, x.max() + 0.5)
        ax.set_xlabel("Distance from road centerline (m)")
        ax.grid(axis="x", visible=False)
        ax.text(0.02, 0.98, letter, transform=ax.transAxes, ha="left",
                va="top", fontweight="bold", fontsize=10,
                color=plot_style.INK)
    n = {g: sum(r["n_pixels"] for r in groups[g]) for g in groups}
    # Hectares of each group.
    ha = {g: n[g] * pixel_area / 1e4 for g in groups}
    handles = [Line2D([], [], color=road, lw=1.8),
               Line2D([], [], color=ctrl_line, lw=1.8),
               Patch(facecolor=road, alpha=0.18, edgecolor="none")]
    labels = [f"Corridors of Reported Flooded Roads (0–25 m)\n"
              f"{n['flooded']:,} px · {ha['flooded']:.2f} ha",
              f"Corridors of Other Roads (0–25 m)\n"
              f"{n['control']:,} px · {ha['control']:.1f} ha",
              "Shading: Interquartile Range"]
    fig.legend(handles, labels, loc="outside lower center", ncol=3,
               handlelength=1.8, columnspacing=2.2, frameon=False)
    return fig


# Corridor distance bands: PRGn purples, dark = near the centerline.
CORRIDOR_BANDS = ("#40004B", "#762A83", "#9970AB", "#C2A5CF", "#E7D4E8")
# Corridors of the other roads (schematic).
OTHER_CORRIDOR = "#BDBDBD"


def _largest_polygon_pixels(ctx, road_layer, width):
    """Return the row / column of every pixel of the largest road polygon.

    Parameters
    ----------
    ctx : scored_maps.ScoredRun
        Context (observations).
    road_layer : str
        Name of the road-flooding layer.
    width : int
        Width of the observation window (pixels).

    Returns
    -------
    tuple of numpy.ndarray
        Rows and columns in the observation window.
    """
    fid, idx = ctx.obs.features[road_layer]
    j = int(np.argmax(np.bincount(fid)))
    return np.divmod(idx[fid == j], width)


def _polygons_in_grid_crs(ctx):
    """Return every observation polygon in grid coordinates.

    Parameters
    ----------
    ctx : scored_maps.ScoredRun
        Context (observation layers and grid EPSG).

    Returns
    -------
    dict
        Layer name -> list of features, each a list of rings.
    """
    return {ly.name: [[shapefile_io.transform_to_grid_crs(r, ly.crs,
                                                          ctx.epsg)
                       for r in f] for f in ly.features]
            for ly in ctx.layers}


def _map_axes(ax, color, lw):
    """Turn an axes into a map frame: equal aspect, no ticks or grid.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Map panel.
    color : str
        Frame color.
    lw : float
        Frame line width.
    """
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(color)
        spine.set_linewidth(lw)


@plot_style.publication_style
def fig_corridor_schematic(ctx, road_layer, lines, dist, ir, ic,
                           nearest_flooded, land, backdrop, profile_m,
                           band_m=5.0, examples_m=(2.0, 6.0, 15.0)):
    """Plot how road-corridor pixels are grouped and measured.

    Drawn on the real data. a: the evaluation area with the
    0-``profile_m`` corridors of every road, purple where the nearest
    centerline runs through a reported road-flooding polygon, gray
    otherwise. b: one flooded road (the largest road polygon), its
    corridor shaded by distance to the nearest centerline, and example
    pixels joined to the centerline point they are measured to.

    Parameters
    ----------
    ctx : scored_maps.ScoredRun
        Context (observations, grid).
    road_layer : str
        Name of the road-flooding layer.
    lines : list
        Centerlines in grid coordinates (:func:`read_centerlines`).
    dist : numpy.ndarray
        Distance to the nearest centerline (m), observation window.
    ir, ic : numpy.ndarray of int
        Row / column of the nearest centerline pixel.
    nearest_flooded : numpy.ndarray of bool
        The nearest centerline pixel lies in a road-flooding polygon.
    land : numpy.ndarray of bool
        Pixels of the profile (evaluated land within ``profile_m``).
    backdrop : numpy.ndarray
        Pre-flood backscatter (dB) of the window.
    profile_m : float
        Corridor half-width (m).
    band_m : float, default 5
        Width of the distance bands (m).
    examples_m : tuple of float
        Distances of the example pixels (m).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    x0, dx, _, y0, _, dy = ctx.obs.transform
    h, w = dist.shape
    flooded = land & nearest_flooded
    other = land & ~nearest_flooded
    n_bands = len(CORRIDOR_BANDS)
    bands = np.where(flooded, np.minimum(dist // band_m, n_bands - 1),
                     np.nan)
    edges = np.arange(0, profile_m + band_m, band_m)[:n_bands + 1]
    cmap = ListedColormap(CORRIDOR_BANDS)
    norm = BoundaryNorm(np.arange(n_bands + 1) - 0.5, cmap.N)
    lo, hi = np.nanpercentile(backdrop, [2, 98])
    # Zoom: the largest road polygon plus a margin, made square.
    rr, cc = _largest_polygon_pixels(ctx, road_layer, w)
    margin = int(np.ceil((profile_m + 10) / abs(dx)))
    zr0, zr1 = max(0, rr.min() - margin), min(h, rr.max() + margin + 1)
    zc0, zc1 = max(0, cc.min() - margin), min(w, cc.max() + margin + 1)
    side = max(zr1 - zr0, zc1 - zc0)
    zr0 = max(0, (zr0 + zr1 - side) // 2)
    zc0 = max(0, (zc0 + zc1 - side) // 2)
    zr1, zc1 = min(h, zr0 + side), min(w, zc0 + side)

    def extent(r0, r1, c0, c1):
        """Map extent of a pixel window."""
        return (x0 + c0 * dx, x0 + c1 * dx, y0 + r1 * dy, y0 + r0 * dy)

    fig = plt.figure(figsize=(7.2, 4.15), layout="constrained")
    gs = fig.add_gridspec(1, 2)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    polys = _polygons_in_grid_crs(ctx)
    halo = [patheffects.withStroke(linewidth=2.2,
                                   foreground=plot_style.SURFACE)]
    yard = plot_style.PUBLICATION_COLORS[1]
    for ax, (r0, r1, c0, c1), detail in (
            (ax_a, (0, h, 0, w), False),
            (ax_b, (zr0, zr1, zc0, zc1), True)):
        ext = extent(r0, r1, c0, c1)
        win = (slice(r0, r1), slice(c0, c1))
        ax.imshow(backdrop[win], cmap="gray", vmin=lo, vmax=hi, extent=ext,
                  alpha=0.45, interpolation="nearest", rasterized=True)
        ax.imshow(np.ma.masked_where(~other[win], other[win]),
                  cmap=ListedColormap([OTHER_CORRIDOR]), extent=ext,
                  alpha=0.85, interpolation="nearest", rasterized=True)
        if detail:
            # Zoom: distance bands.
            ax.imshow(np.ma.masked_invalid(bands[win]), cmap=cmap, norm=norm,
                      extent=ext, interpolation="nearest", rasterized=True)
        else:
            # Overview: one solid purple, so narrow corridors stay
            # visible.
            ax.imshow(np.ma.masked_where(~flooded[win], flooded[win]),
                      cmap=ListedColormap([CORRIDOR_BANDS[1]]), extent=ext,
                      interpolation="nearest", rasterized=True)
        lw = 1.0 if detail else 0.45
        for part in (p for f in lines for p in f):
            ax.plot(part[:, 0], part[:, 1], color="#111111", lw=lw * 0.8,
                    zorder=4, solid_capstyle="round")
        outlines = [(road_layer, plot_style.INK)]
        outlines += [(n, yard) for n in polys if n != road_layer]
        for name, color in outlines:
            for rings in polys[name]:
                for ring in rings:
                    ring = np.vstack([ring, ring[:1]])
                    ax.plot(ring[:, 0], ring[:, 1], color=color,
                            lw=lw * 1.3, zorder=5, path_effects=halo)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        _map_axes(ax, plot_style.INK, 0.6)
        plot_style.add_scale_bar(ax, ext)
    za = extent(zr0, zr1, zc0, zc1)
    ax_a.add_patch(Rectangle((za[0], za[2]), za[1] - za[0], za[3] - za[2],
                             fill=False, ec=plot_style.INK, lw=1.0,
                             zorder=6))
    # Example pixels in the central part of the zoom (clear of the frame
    # and the scale bar), each joined to the centerline pixel it is
    # measured to.
    zone = np.zeros_like(flooded)
    q = (zr1 - zr0) // 5
    zone[zr0 + q:zr1 - q, zc0 + q:zc1 - q] = True
    used = []
    for target in examples_m:
        cand = np.argwhere(flooded & zone & (np.abs(dist - target) < 0.5))
        if cand.size == 0:
            continue
        # Spread the examples out.
        far = [np.min([np.hypot(*(c - u)) for u in used]) if used else 1e9
               for c in cand]
        r, c = cand[int(np.argmax(far))]
        used.append(np.array([r, c]))
        px, py = x0 + (c + 0.5) * dx, y0 + (r + 0.5) * dy
        qx, qy = x0 + (ic[r, c] + 0.5) * dx, y0 + (ir[r, c] + 0.5) * dy
        ax_b.plot([px, qx], [py, qy], color=plot_style.INK, lw=0.9,
                  zorder=7, path_effects=halo)
        ax_b.plot(px, py, "o", ms=4.5, mfc="#FFD43B", mec=plot_style.INK,
                  mew=0.8, zorder=8)
        ax_b.annotate(f"{dist[r, c]:.0f} m", (px, py), xytext=(5, 4),
                      textcoords="offset points", fontsize=7,
                      color=plot_style.INK, fontweight="bold", zorder=9,
                      path_effects=halo)
    for ax, letter in ((ax_a, "a"), (ax_b, "b")):
        ax.text(0.025, 0.975, letter, transform=ax.transAxes, ha="left",
                va="top", fontweight="bold", fontsize=10,
                color=plot_style.INK,
                bbox=dict(facecolor=plot_style.SURFACE, edgecolor="none",
                          pad=1.5))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=ax_b, orientation="horizontal",
                      location="bottom", shrink=0.85, aspect=30, pad=0.02)
    cb.set_ticks(range(n_bands),
                 labels=[f"{edges[i]:g}–{edges[i + 1]:g}"
                         for i in range(n_bands)])
    cb.set_label("Corridors of reported flooded roads: distance to "
                 "nearest centerline (m)", color=plot_style.INK)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelcolor=plot_style.INK)
    handles = [Patch(facecolor="none", edgecolor=plot_style.INK,
                     linewidth=1.2),
               Patch(facecolor="none", edgecolor=yard, linewidth=1.2),
               Line2D([], [], color="#111111", lw=1.0),
               Patch(facecolor=OTHER_CORRIDOR, edgecolor="none"),
               Patch(facecolor=CORRIDOR_BANDS[1], edgecolor="none"),
               Line2D([], [], ls="", marker="o", ms=5, mfc="#FFD43B",
                      mec=plot_style.INK)]
    labels = ["Road Flooding Polygon", "Yard Flooding Polygon (Excluded)",
              "Road Centerline",
              f"Corridors of Other Roads (0–{profile_m:g} m)",
              f"Corridors of Reported Flooded Roads (0–{profile_m:g} m; "
              "Panel a)",
              "Example Pixel → Nearest Centerline Point"]
    fig.legend(handles, labels, loc="outside lower center", ncol=3,
               handlelength=1.6, columnspacing=1.8, frameon=False)
    return fig


# Esri World Imagery export service (backdrop of the combined figure).
ESRI_EXPORT = ("https://services.arcgisonline.com/arcgis/rest/services/"
               "World_Imagery/MapServer/export")
# Attribution printed on the map.
ESRI_CREDIT = ("Imagery: Esri, Vantor, Earthstar Geographics, and the GIS "
               "User Community")
# Bright blue hatching: reported road flooding.
ROAD_POLY_COLOR = "#33BBEE"
# Green dot hatching: reported yard flooding (excluded from the profiles).
YARD_POLY_COLOR = "#008837"


def esri_gray(extent, epsg, width_px, cache_dir):
    """Download Esri World Imagery for a map extent, in grayscale.

    The image is requested from Esri's export service directly in the
    grid CRS, so it lines up with the analysis grid, and cached like the
    other downloads. Attribution: :data:`ESRI_CREDIT`.

    Parameters
    ----------
    extent : tuple of float
        ``(left, right, bottom, top)`` in grid coordinates (m).
    epsg : int
        EPSG code of the grid.
    width_px : int
        Image width (pixels, at most 4096); the height follows the
        extent.
    cache_dir : str or pathlib.Path
        Download cache folder.

    Returns
    -------
    numpy.ndarray or None
        Luminance (0-255), or None if the imagery cannot be fetched
        (offline, blocked, or the service returned no image).
    """
    import urllib.parse
    import matplotlib.image as mpimg
    left, right, bottom, top = extent
    w = int(min(4096, width_px))
    h = int(min(4096, round(w * (top - bottom) / (right - left))))
    query = urllib.parse.urlencode(dict(
        bbox=f"{left:.2f},{bottom:.2f},{right:.2f},{top:.2f}",
        bboxSR=epsg, imageSR=epsg, size=f"{w},{h}", format="jpg",
        f="image"))
    try:
        path = download_cache.download_cached(
            f"{ESRI_EXPORT}?{query}", cache_dir, timeout=120,
            label="Esri World Imagery", suffix=".jpg")
    except Exception as err:
        # Offline, blocked or a service change: the caller falls back to
        # the radar backdrop.
        LOG.warning("Esri World Imagery not available (%s); using the "
                    "pre-flood radar image instead", err)
        return None
    # Not a JPEG (e.g. an error document): drop it from the cache.
    if path is None or Path(path).read_bytes()[:2] != b"\xff\xd8":
        if path is not None:
            Path(path).unlink()
        LOG.warning("Esri World Imagery returned no image; using the "
                    "pre-flood radar image instead")
        return None
    rgb = mpimg.imread(path)[..., :3].astype(np.float32)
    # Luminance (ITU-R BT.601 weights).
    return rgb @ np.array([0.299, 0.587, 0.114], np.float32)


def _hatched(ax, rings, color, hatch, lw, zorder):
    """Draw polygon rings with a hatch pattern and outline in one color.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Map panel.
    rings : list of numpy.ndarray
        Polygon rings in map coordinates.
    color : str
        Hatch and outline color.
    hatch : str
        matplotlib hatch pattern, e.g. ``"////"`` or ``"..."``.
    lw : float
        Outline width.
    zorder : float
        Drawing order.
    """
    from matplotlib.patches import Polygon
    for ring in rings:
        ax.add_patch(Polygon(ring, closed=True, fill=False, edgecolor=color,
                             hatch=hatch, linewidth=lw, zorder=zorder))


@plot_style.publication_style
def fig_cross_section_combined(ctx, road_layer, lines, dist,
                               nearest_flooded, land, backdrop, rows, edge_m,
                               pixel_area, profile_m, cache_dir,
                               mode="linear", ndfi_key="ndfi", band_m=5.0,
                               map_aspect=2.1):
    """Plot the corridor map above the three cross-section panels.

    a: a flooded road (the largest road polygon) over grayscale Esri
    World Imagery, its corridor shaded by distance to the nearest
    centerline, the other roads' corridors lightened, road polygons in
    blue hatching, yard polygons in green dot hatching (excluded from the
    profiles) and centerlines in white; an inset in the upper left shows
    the evaluation area with the map extent. The keys sit between the
    map and the lower panels. b-d: impervious cover, unsmoothed NDFI and
    AUC against distance (see :func:`fig_cross_section`).

    Parameters
    ----------
    ctx : scored_maps.ScoredRun
        Context (observations, grid).
    road_layer : str
        Name of the road-flooding layer.
    lines : list
        Centerlines in grid coordinates.
    dist : numpy.ndarray
        Distance to the nearest centerline (m), observation window.
    nearest_flooded : numpy.ndarray of bool
        The nearest centerline pixel lies in a road-flooding polygon.
    land : numpy.ndarray of bool
        Pixels of the profile.
    backdrop : numpy.ndarray
        Pre-flood backscatter (dB), used if the imagery is unavailable.
    rows : list of dict
        Output of :func:`cross_section_stats`.
    edge_m : float
        Distance of the paved edge (m).
    pixel_area : float
        Pixel area (m²).
    profile_m : float
        Corridor half-width (m).
    cache_dir : str or pathlib.Path
        Download cache folder (imagery).
    mode : {"linear", "db_abs"}, default "linear"
        NDFI mode of the sweep.
    ndfi_key : str, default "ndfi"
        Column stem of the index in panel c.
    band_m : float, default 5
        Width of the distance bands (m).
    map_aspect : float, default 2.1
        Width / height of the map.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    x0, dx, _, y0, _, dy = ctx.obs.transform
    h, w = dist.shape
    flooded = land & nearest_flooded
    other = land & ~nearest_flooded
    n_bands = len(CORRIDOR_BANDS)
    bands = np.where(flooded, np.minimum(dist // band_m, n_bands - 1),
                     np.nan)
    edges = np.arange(0, band_m * (n_bands + 1), band_m)
    cmap = ListedColormap(CORRIDOR_BANDS)
    norm = BoundaryNorm(np.arange(n_bands + 1) - 0.5, n_bands)
    # Map window: the largest road polygon plus the corridor, widened to
    # the map's aspect ratio.
    rr, cc = _largest_polygon_pixels(ctx, road_layer, w)
    m = int(np.ceil((profile_m + 12) / abs(dx)))
    r_mid, c_mid = (rr.min() + rr.max()) / 2, (cc.min() + cc.max()) / 2
    hh = max(rr.max() - rr.min() + 2 * m,
             (cc.max() - cc.min() + 2 * m) / map_aspect)
    zr0, zr1 = int(max(0, r_mid - hh / 2)), int(min(h, r_mid + hh / 2))
    zc0 = int(max(0, c_mid - hh * map_aspect / 2))
    zc1 = int(min(w, c_mid + hh * map_aspect / 2))

    def extent(r0, r1, c0, c1):
        """Map extent of a pixel window."""
        return (x0 + c0 * dx, x0 + c1 * dx, y0 + r1 * dy, y0 + r0 * dy)

    zext, aext = extent(zr0, zr1, zc0, zc1), extent(0, h, 0, w)
    img_zoom = esri_gray(zext, ctx.epsg, 2400, cache_dir)
    img_area = (esri_gray(aext, ctx.epsg, 1400, cache_dir)
                if img_zoom is not None else None)
    polys = _polygons_in_grid_crs(ctx)
    # Dark casing of white lines, and outline of white text on imagery.
    casing = [patheffects.withStroke(linewidth=2.6, foreground="#111111")]
    halo = [patheffects.withStroke(linewidth=2.2, foreground="#111111")]

    fig = plt.figure(figsize=(7.2, 7.9), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.3, 1.0],
                                 hspace=0.02)
    gs = top.add_gridspec(2, 2, height_ratios=[1.0, 0.13],
                          width_ratios=[1.0, 1.25])
    ax = top.add_subplot(gs[0, :])
    # Spare height of the equal-aspect map goes above it (cropped), not
    # between it and the keys.
    ax.set_anchor("S")
    key_ax, leg_ax = top.add_subplot(gs[1, 0]), top.add_subplot(gs[1, 1])
    for a_ in (key_ax, leg_ax):
        a_.set_axis_off()

    def scale_bar(ax_, extent_, right=False):
        """Draw a white, cased scale bar in a lower corner of a map."""
        width = extent_[1] - extent_[0]
        length = min([10, 20, 25, 50, 100, 200, 250, 500, 1000],
                     key=lambda v: abs(v - width / 6))
        sx = (extent_[1] - 0.04 * width - length if right
              else extent_[0] + 0.04 * width)
        sy = extent_[2] + 0.06 * (extent_[3] - extent_[2])
        ax_.plot([sx, sx + length], [sy, sy], color="#FFFFFF", lw=2.4,
                 solid_capstyle="butt", zorder=8, path_effects=casing)
        text = (f"{length:g} m" if length < 1000
                else f"{length / 1000:g} km")
        ax_.annotate(text, (sx + length / 2, sy), xytext=(0, 3),
                     textcoords="offset points", ha="center", va="bottom",
                     fontsize=6.5, color="#FFFFFF", fontweight="bold",
                     zorder=8, path_effects=halo)

    def base(ax_, region, img, extent_):
        """Draw the backdrop (imagery or radar) and other corridors."""
        r0, r1, c0, c1 = region
        win = (slice(r0, r1), slice(c0, c1))
        if img is not None:
            ax_.imshow(img, cmap="gray", vmin=0, vmax=255, extent=extent_,
                       interpolation="bilinear", rasterized=True)
        else:
            lo, hi = np.nanpercentile(backdrop, [2, 98])
            ax_.imshow(backdrop[win], cmap="gray", vmin=lo, vmax=hi,
                       extent=extent_, interpolation="nearest",
                       rasterized=True)
        ax_.imshow(np.ma.masked_where(~other[win], other[win]),
                   cmap=ListedColormap(["#FFFFFF"]), extent=extent_,
                   alpha=0.45, interpolation="nearest", rasterized=True)
        return win

    # a: zoom on the flooded road.
    win = base(ax, (zr0, zr1, zc0, zc1), img_zoom, zext)
    ax.imshow(np.ma.masked_invalid(bands[win]), cmap=cmap, norm=norm,
              extent=zext, alpha=0.8, interpolation="nearest",
              rasterized=True)
    with mpl.rc_context({"hatch.linewidth": 1.0}):
        for rings in polys.get(road_layer, []):
            _hatched(ax, rings, ROAD_POLY_COLOR, "////", 1.3, 5)
        for name, feats in polys.items():
            if name != road_layer:
                for rings in feats:
                    _hatched(ax, rings, YARD_POLY_COLOR, "...", 1.1, 5)
    for part in (p for f in lines for p in f):
        ax.plot(part[:, 0], part[:, 1], color="#FFFFFF", lw=1.3, zorder=6,
                solid_capstyle="round", path_effects=casing)
    ax.set_xlim(zext[0], zext[1])
    ax.set_ylim(zext[2], zext[3])
    # Context inset: the evaluation area with the map extent.
    ins = ax.inset_axes([0.045, 0.40, 0.33, 0.585])
    base(ins, (0, h, 0, w), img_area, aext)
    ins.imshow(np.ma.masked_where(~flooded, flooded),
               cmap=ListedColormap([CORRIDOR_BANDS[1]]), extent=aext,
               interpolation="nearest", rasterized=True)
    for name, feats in polys.items():
        color = ROAD_POLY_COLOR if name == road_layer else YARD_POLY_COLOR
        for rings in feats:
            for ring in rings:
                ins.fill(ring[:, 0], ring[:, 1], color=color, lw=0,
                         zorder=5)
    for part in (p for f in lines for p in f):
        ins.plot(part[:, 0], part[:, 1], color="#FFFFFF", lw=0.45,
                 zorder=6)
    ins.add_patch(Rectangle((zext[0], zext[2]), zext[1] - zext[0],
                            zext[3] - zext[2], fill=False, ec="#FFD43B",
                            lw=1.4, zorder=7))
    ins.set_xlim(aext[0], aext[1])
    ins.set_ylim(aext[2], aext[3])
    _map_axes(ax, plot_style.INK, 0.8)
    _map_axes(ins, "#FFFFFF", 1.2)
    # The inset's bar sits lower right: the corridors run through its
    # lower left.
    scale_bar(ins, aext, right=True)
    scale_bar(ax, zext)
    # Keys under the map: distance bands (left) and symbols (right).
    cax = key_ax.inset_axes([0.06, 0.48, 0.88, 0.3])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = top.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks(range(n_bands),
                 labels=[f"{edges[i]:g}–{edges[i + 1]:g}"
                         for i in range(n_bands)])
    cb.ax.tick_params(length=0, labelsize=6.5, labelcolor=plot_style.INK,
                      pad=2)
    cb.outline.set_visible(False)
    cax.set_title("Distance to Nearest Centerline (m)", fontsize=7,
                  color=plot_style.INK, pad=3)
    with mpl.rc_context({"hatch.linewidth": 1.0}):
        handles = [Patch(facecolor="none", edgecolor=ROAD_POLY_COLOR,
                         hatch="////", linewidth=1.2),
                   Patch(facecolor="none", edgecolor=YARD_POLY_COLOR,
                         hatch="...", linewidth=1.1),
                   Line2D([], [], color="#FFFFFF", lw=1.6,
                          path_effects=casing),
                   Patch(facecolor="#E6E6E6", edgecolor="#8A8A8A",
                         linewidth=0.5)]
        leg_ax.legend(handles, ["Road Flooding Polygon",
                                "Yard Flooding Polygon (Excluded)",
                                "Road Centerline",
                                "Corridors of Other Roads"],
                      loc="upper center", ncol=2, frameon=False, fontsize=7,
                      handlelength=1.8, handleheight=1.1, columnspacing=1.2)
    credit = (ESRI_CREDIT if img_zoom is not None
              else "Background: pre-flood Capella backscatter")
    ax.text(0.995, 0.008, credit, transform=ax.transAxes, ha="right",
            va="bottom", fontsize=5, color="#FFFFFF", zorder=10,
            path_effects=[patheffects.withStroke(linewidth=1.6,
                                                 foreground="#111111")])
    # White letter with a dark outline: legible on the imagery.
    ax.text(0.008, 0.985, "a", transform=ax.transAxes, ha="left", va="top",
            fontweight="bold", fontsize=10, color="#FFFFFF", zorder=11,
            path_effects=[patheffects.withStroke(linewidth=2.4,
                                                 foreground="#111111")])
    # b-d: the cross-section panels.
    fig_cross_section(rows, edge_m, pixel_area, mode, ndfi_key, fig=bottom,
                      letters=("b", "c", "d"))
    return fig


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def _read_composite_db(path, mode):
    """Read a composite on the grid in dB.

    Parameters
    ----------
    path : pathlib.Path
        ``mean_before.tif`` or ``min_after_normalized.tif``.
    mode : {"db_abs", "linear"}
        NDFI mode of the sweep (linear composites are converted).

    Returns
    -------
    numpy.ndarray of float32
        Backscatter in dB, NaN where undefined.
    """
    d = geotiff_io.read_raster(path).data.astype(np.float32)
    if mode == "linear":
        with np.errstate(divide="ignore", invalid="ignore"):
            d = 10 * np.log10(d)
    d[~np.isfinite(d)] = np.nan
    return d


def run_landcover_analysis(overlap_dir, landcover, impervious, centerlines,
                           out_dir=None, ranking="combined",
                           weights=(1.0, 2.5, 3.0), road_layer=None,
                           road_surface_m=6.0, roadside_m=15.0,
                           profile_m=25.0, formats=("pdf", "png")):
    """Write figures 11 and 12, their tables and a category GeoTIFF.

    Parameters
    ----------
    overlap_dir : str or pathlib.Path
        Output folder of :mod:`capella_flood.stage2_score_maps`.
    landcover : str or pathlib.Path
        C-CAP land-cover raster or folder of tiles.
    impervious : str or pathlib.Path
        C-CAP impervious raster (0/1) or folder of tiles.
    centerlines : str or pathlib.Path
        Road centerline shapefile (or folder holding one).
    out_dir : str, optional
        Destination (default ``<overlap_dir>/figures``).
    ranking : str, default "combined"
        ``"combined"`` or a layer name.
    weights : tuple of float, default (1, 2.5, 3)
        False-alarm weights W whose best maps are analyzed; the first
        one is used for figure 12.
    road_layer : str, optional
        Observation layer of road flooding (default: the first name
        containing "road", else the first layer).
    road_surface_m : float, default 6
        Impervious pixels within this distance are road surface.
    roadside_m : float, default 15
        Pervious pixels within this distance are roadside.
    profile_m : float, default 25
        Cross-section length.
    formats : tuple of str
        Figure formats.

    Returns
    -------
    dict
        Output name -> list of written paths.

    Raises
    ------
    FileNotFoundError
        If the sweep lacks the composites (``write_intermediates``).
    """
    # Files only, no display needed.
    import matplotlib
    matplotlib.use("Agg")
    plot_style.apply_plot_style()
    ctx = scored_maps.ScoredRun(overlap_dir)
    out_dir = Path(out_dir) if out_dir else Path(overlap_dir) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    # The map grid.
    header = geotiff_io.read_raster_header(ctx.paths[0])
    transform, shape, epsg = header.transform, header.shape, ctx.epsg
    pixel = abs(transform[1])
    pixel_area = abs(transform[1] * transform[5])
    # NDFI mode of the sweep (sets how composites are converted to dB).
    summary_path = ctx.sweep_dir / "summary.json"
    sweep_cfg = json.loads(summary_path.read_text()).get("config", {})
    mode = sweep_cfg.get("ndfi", {}).get("mode", "db_abs")

    # ---- Land cover, water, impervious and roads on the whole grid -----
    LOG.info("sampling C-CAP rasters onto the %d x %d grid", *shape)
    s = permanent_water.sample_rasters_on_grid(
        {"landcover": permanent_water.list_tif_files(landcover),
         "impervious": permanent_water.list_tif_files(impervious)},
        transform, shape, epsg)
    lines = read_centerlines(centerlines, epsg)
    roads = shapefile_io.burn_lines(lines, transform, shape)
    LOG.info("centerlines: %d line(s), %.1f km on the grid", len(lines),
             roads.sum() * pixel / 1000)
    dist = distance_to_mask(roads, max(roadside_m, profile_m), pixel)
    # Best map at each weight, and its codes.
    best_by_w = {w: ctx.top_rows(ranking, w)[0] for w in weights}
    codes_by_w = {w: geotiff_io.read_raster(
        scored_maps.resolve_map_path(r, ctx.overlap_dir)).data
        for w, r in best_by_w.items()}
    # The permanent-water mask of the sweep.
    water_mask = codes_by_w[weights[0]] == flood_index.PERMANENT_WATER
    cat = classify_land_cover(s["impervious"], s["landcover"], water_mask,
                              dist, road_surface_m, roadside_m)
    # Categories as a GeoTIFF with a legend, for checking in a GIS.
    cat_tif = out_dir / "landcover_categories.tif"
    geotiff_io.write_raster(
        cat_tif, geotiff_io.Raster(cat, transform, header.crs, 0)
    )
    plot_style.write_table_csv(
        out_dir / "landcover_categories_legend.csv",
        [dict(code=c, category=lab) for c, lab in CATEGORIES])

    # ---- Figure 11: land cover of unreported flooding ------------------
    r0, r1, c0, c1 = ctx.obs.window
    # Observations and evaluation area on the whole grid.
    observed = np.zeros(shape, bool)
    observed[r0:r1, c0:c1] = ctx.obs.union
    eval_area = np.zeros(shape, bool)
    eval_area[r0:r1, c0:c1] = ctx.obs.area
    regions = {"Evaluation area": eval_area,
               "Whole scene": np.ones(shape, bool)}
    results = []
    for w, codes in codes_by_w.items():
        for rname, region in regions.items():
            for row in flood_by_category(cat, codes, observed, region,
                                         pixel_area):
                results.append(dict(W=w, map_file=best_by_w[w]["map_file"],
                                    region=rname, **row))
    # Headline numbers for the first weight.
    for rname in regions:
        rs = [r for r in results if r["region"] == rname
              and r["W"] == weights[0] and r["where"] == "unreported"]
        top = sorted(rs, key=lambda r: -r["share_pct"])[:4]
        LOG.info("%s, W = %g: unreported flood %.2f km2; largest shares: "
                 "%s", rname, weights[0], sum(r["flood_km2"] for r in rs),
                 ", ".join(f"{r['category']} {r['share_pct']:.0f}%"
                           for r in top))
    written = {"landcover_categories": [str(cat_tif)]}
    fig = fig_unreported(results, list(weights))
    written["fig11_unreported_flood_landcover"] = plot_style.save_figure(
        fig, out_dir, "fig11_unreported_flood_landcover", formats)
    plot_style.write_table_csv(
        out_dir / "fig11_unreported_flood_landcover.csv", results)

    # ---- Figure 12: cross-section of the roads (evaluation area) -------
    names = ctx.names
    road_layer = road_layer or next((n for n in names
                                     if "road" in n.lower()), names[0])
    win = (slice(r0, r1), slice(c0, c1))
    rmask = roads[win]
    # Distance to, and index of, the nearest centerline pixel.
    d_win, (ir, ic) = ndimage.distance_transform_edt(
        ~rmask, sampling=pixel, return_indices=True)
    # Centerline pixels inside reported road flooding.
    flooded_road = rmask & ctx.obs.masks[road_layer]
    nearest_flooded = flooded_road[ir, ic]
    codes = codes_by_w[weights[0]][win]
    # Evaluated land within the profile length.
    land = (ctx.obs.area & (codes != flood_index.MASKED)
            & (codes != flood_index.PERMANENT_WATER) & (d_win <= profile_m))
    # Pixels of other observation layers (e.g. yards) are not part of the
    # road profile.
    for nm in names:
        if nm != road_layer:
            land &= ~ctx.obs.masks[nm]
    missing = [n for n in ("mean_before.tif", "min_after_normalized.tif")
               if not (ctx.sweep_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"{ctx.sweep_dir} lacks {missing}; run the "
                                "sweep with outputs.write_intermediates: "
                                "true")
    pre = _read_composite_db(ctx.sweep_dir / "mean_before.tif", mode)[win]
    post = _read_composite_db(ctx.sweep_dir / "min_after_normalized.tif",
                              mode)[win]
    imperv_win = s["impervious"][win]
    values = dict(
        impervious=np.where(imperv_win == permanent_water.NODATA_CODE, np.nan,
                            imperv_win == 1),
        pre_db=pre, post_db=post, change_db=post - pre,
        flagged=(codes == flood_index.FLOOD).astype(float))
    # The unsmoothed index the method thresholds (after smoothing); same
    # ranking as the dB change.
    has_ndfi = (ctx.sweep_dir / "ndfi_raw.tif").exists()
    if has_ndfi:
        ndfi_raw = geotiff_io.read_raster(ctx.sweep_dir / "ndfi_raw.tif")
        values["ndfi"] = ndfi_raw.data[win].astype(np.float32)
    ndfi_key = "ndfi" if has_ndfi else "change_db"
    LOG.info("cross-section: %d flooded-road and %d control pixels within "
             "%g m of a centerline", int((land & nearest_flooded).sum()),
             int((land & ~nearest_flooded).sum()), profile_m)
    rows = cross_section_stats(
        d_win, nearest_flooded, land, values, profile_m, pixel,
        auc_on=ndfi_key, direction=ctx.direction if has_ndfi else "low")
    # Paved edge: first distance where the control roads are less than
    # half impervious.
    ctrl = [r for r in rows if r["group"] == "control"]
    edge_m = next((r["distance_m"] for r in ctrl
                   if r["impervious_pct"] < 50), float("nan"))
    fl = [r for r in rows if r["group"] == "flooded"]

    def finite_auc(r):
        """Return a row's AUC, or -1 if undefined (for max()).

        Parameters
        ----------
        r : dict
            Cross-section row.

        Returns
        -------
        float
            AUC or -1.
        """
        a = r["auc_flooded_vs_control"]
        return a if np.isfinite(a) else -1

    peak = max(fl, key=finite_auc)
    surface_auc = np.nanmean([r["auc_flooded_vs_control"] for r in fl
                              if r["distance_m"] < edge_m])
    LOG.info("paved edge (control impervious < 50%%) at %.1f m; flooded vs "
             "control AUC on the road surface (< %.0f m) %.2f, highest %.2f "
             "at %.1f m", edge_m, edge_m, surface_auc,
             peak["auc_flooded_vs_control"], peak["distance_m"])
    fig = fig_corridor_schematic(ctx, road_layer, lines, d_win, ir, ic,
                                 nearest_flooded, land, pre, profile_m)
    written["fig12_schematic"] = plot_style.save_figure(
        fig, out_dir, "fig12_schematic", formats)
    cache_dir = (sweep_cfg.get("ancillary", {}).get("cache_dir")
                 or "~/.cache/capella_flood")
    fig = fig_cross_section_combined(
        ctx, road_layer, lines, d_win, nearest_flooded, land, pre, rows,
        edge_m, pixel_area, profile_m, cache_dir, mode, ndfi_key)
    written["fig12_combined"] = plot_style.save_figure(
        fig, out_dir, "fig12_combined", formats, dpi=600)
    fig = fig_cross_section(rows, edge_m, pixel_area, mode, ndfi_key)
    written["fig12_road_cross_section"] = plot_style.save_figure(
        fig, out_dir, "fig12_road_cross_section", formats)
    plot_style.write_table_csv(out_dir / "fig12_road_cross_section.csv", rows)
    for k, v in written.items():
        LOG.info("wrote %s", ", ".join(Path(p).name for p in v))
    return written


def main(argv=None):
    """Run the land-cover analysis from the command line.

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
        description="Land cover of mapped flooding and road cross-sections "
                    "(figures 11-12)")
    ap.add_argument("overlap_dir",
                    help="output folder of capella_flood.stage2_score_maps")
    ap.add_argument("--landcover", required=True,
                    help="C-CAP land-cover raster or folder of tiles")
    ap.add_argument("--impervious", required=True,
                    help="C-CAP impervious raster (0/1) or folder of tiles")
    ap.add_argument("--centerlines", required=True,
                    help="road centerline shapefile (or folder holding "
                         "one)")
    ap.add_argument("-o", "--out",
                    help="output folder (default <overlap_dir>/figures)")
    ap.add_argument("--ranking", default="combined",
                    help="'combined' (default) or a layer name")
    ap.add_argument("--weights", type=float, nargs="+",
                    default=[1.0, 2.5, 3.0],
                    help="false-alarm weights W whose best maps are "
                         "analyzed (default 1 2.5 3)")
    ap.add_argument("--road-layer",
                    help="observation layer of road flooding (default: "
                         "name containing 'road')")
    ap.add_argument("--road-surface-m", type=float, default=6.0,
                    help="paved surface: within this distance (default 6)")
    ap.add_argument("--roadside-m", type=float, default=15.0,
                    help="roadside: within this distance (default 15)")
    ap.add_argument("--profile-m", type=float, default=25.0,
                    help="cross-section length (default 25)")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"],
                    help="figure formats (default pdf png)")
    a = ap.parse_args(argv)
    run_logging.configure_console_logging()
    run_landcover_analysis(a.overlap_dir, a.landcover, a.impervious,
                           a.centerlines, a.out, a.ranking,
                           tuple(a.weights), a.road_layer, a.road_surface_m,
                           a.roadside_m, a.profile_m, tuple(a.formats))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
