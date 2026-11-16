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
    pre-flood and post-flood backscatter, their change, the separability
    of flooded vs control (AUC of the change; the same ranking as the raw
    NDFI) and how often the best map flags each distance.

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
from .core import (flood_index, geotiff_io, permanent_water, plot_style,
                   run_logging, scored_maps, shapefile_io, statistics)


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
# Cross-section groups.
FLOODED_COLOR = plot_style.LAYER_COLORS[0]
CONTROL_COLOR = plot_style.MUTED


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
                        pixel):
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
        # Separability of the change: flooded roads get darker after.
        ch = values["change_db"]
        a = statistics.roc_auc(
            ch[groups["flooded"]], ch[groups["control"]], "low"
        )
        for r in rows[-2:]:
            r["auc_flooded_vs_control"] = a
    return rows


def fig_cross_section(rows, best_label, edge_m):
    """Plot six panels against distance from the road centerline.

    Parameters
    ----------
    rows : list of dict
        Output of :func:`cross_section_stats`.
    best_label : str
        Description of the best map (panel note).
    edge_m : float
        Distance of the paved edge (marked in every panel).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True,
                             layout="constrained")
    # (column stem, y label, kind): "line" shares, "band" quartile
    # bands, "auc" one curve.
    spec = [("impervious_pct", "Impervious (%)", "line"),
            ("pre_db", "Pre-flood σ⁰ (dB)", "band"),
            ("post_db", "Post-flood σ⁰, normalized (dB)", "band"),
            ("change_db", "Change post − pre (dB)", "band"),
            ("auc_flooded_vs_control", "AUC flooded vs control", "auc"),
            ("flagged_pct", "Flagged by best map (%)", "line")]
    for ax, (key, ylabel, kind) in zip(axes.ravel(), spec):
        for g, color in (("control", CONTROL_COLOR),
                         ("flooded", FLOODED_COLOR)):
            rs = [r for r in rows if r["group"] == g]
            x = np.array([r["distance_m"] for r in rs])
            if kind == "band":
                # Interquartile band and median line.
                q25 = np.array([r[f"{key}_q25"] for r in rs])
                q75 = np.array([r[f"{key}_q75"] for r in rs])
                med = np.array([r[f"{key}_median"] for r in rs])
                ax.fill_between(x, q25, q75, color=color, alpha=0.15, lw=0)
                ax.plot(x, med, color=color, lw=1.4)
            elif kind == "line":
                ax.plot(x, [r[key] for r in rs], color=color, lw=1.4)
            elif g == "flooded":
                # AUC: one curve (same value in both groups).
                ax.plot(x, [r[key] for r in rs], color=plot_style.INK,
                        lw=1.4, marker="o", ms=2.2)
                ax.axhline(0.5, color=plot_style.AXIS, lw=0.7, zorder=1)
        # The paved edge.
        ax.axvline(edge_m, color=plot_style.AXIS, lw=0.7, zorder=1)
        ax.set_ylabel(ylabel)
        if key == "change_db":
            ax.axhline(0, color=plot_style.AXIS, lw=0.7, zorder=1)
    axes[0, 0].annotate(f"paved edge ≈ {edge_m:.0f} m", (edge_m, 0.97),
                        xycoords=("data", "axes fraction"), xytext=(3, 0),
                        textcoords="offset points", va="top", fontsize=6,
                        color=plot_style.MUTED)
    for ax in axes[1]:
        ax.set_xlabel("Distance from road centerline (m)")
    axes[1, 2].set_title(best_label, color=plot_style.MUTED, fontsize=6,
                         loc="left")
    fig.legend([Line2D([], [], color=FLOODED_COLOR, lw=1.6),
                Line2D([], [], color=CONTROL_COLOR, lw=1.6)],
               ["Roads in reported road-flooding features",
                "Other roads in the evaluation area (control)"],
               loc="outside upper center", ncol=2, handlelength=1.6)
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
    best = best_by_w[weights[0]]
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
    LOG.info("cross-section: %d flooded-road and %d control pixels within "
             "%g m of a centerline", int((land & nearest_flooded).sum()),
             int((land & ~nearest_flooded).sum()), profile_m)
    rows = cross_section_stats(d_win, nearest_flooded, land, values,
                               profile_m, pixel)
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
    label = (f"best map at W = {weights[0]:g}: "
             f"{scored_maps.parameter_label(best)}")
    fig = fig_cross_section(rows, label, edge_m)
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
