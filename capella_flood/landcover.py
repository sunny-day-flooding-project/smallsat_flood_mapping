"""Land cover of mapped flooding, and the radar signal across flooded roads.

Two analyses of a scored sweep (output of :mod:`capella_flood.overlap`) with
NOAA C-CAP land cover / impervious rasters and road centerlines::

    python -m capella_flood.landcover results/event1/overlap \\
        --landcover data/2021_CCAP_J1488423 --impervious data/2021_ccap_v2_impervious_nc_J1488424 \\
        --centerlines data/CarteretGIS.CARTERET.Centerlines

Figure 11, ``fig11_unreported_flood_landcover``
    Flood pixels outside every observed feature ("unreported flooding"),
    split into land-cover categories, for the best map at several false-alarm
    weights W, in the evaluation area and over the whole scene. Each pixel
    gets the first category that applies:

    1. *Road surface*: impervious (1 m C-CAP) and within ``road_surface_m``
       of a road centerline;
    2. *Roadside*: pervious and within ``roadside_m`` of a centerline
       (shoulders, ditches, verges);
    3. *Other impervious*: roofs, driveways, parking;
    4. *Marsh*: emergent wetland (C-CAP 15, 18);
    5. *Other wetland*: forested / scrub wetland, aquatic bed (13, 14, 16, 17, 22, 23);
    6. *Developed, pervious*: lawns and yards in developed land (2-5);
    7. *Grass / agriculture* (6-8); 8. *Forest / scrub* (9-12);
    9. *Bare / shore* (19, 20); 10. *Unclassified*.

    Permanent water (the sweep's water mask, e.g. NHDPlus HR plus C-CAP 1 m water)
    is excluded. The 1 m impervious layer decides categories 1-3; the 30 m
    land-cover classes only label the remaining pervious pixels.

Figure 12, ``fig12_road_cross_section``
    Every land pixel within ``profile_m`` of a road centerline is assigned to
    its nearest centerline and binned by distance. Pixels whose nearest
    centerline lies inside a reported road-flooding feature form the
    *flooded* group, all other road pixels in the evaluation area the
    *control*. Panels: impervious share (where the paved surface ends),
    pre-flood and post-flood backscatter, their change, the separability of
    flooded vs control (AUC of the change; the same ranking as the raw NDFI)
    and how often the best map flags each distance.

Coordinates: the grid is WGS84 / UTM; NAD83 / UTM rasters are sampled with the
built-in projection (nearest neighbour at the grid pixel centres, NAD83 taken
as WGS84); centerlines in other CRSs (e.g. State Plane) need ``pyproj``.
"""

from __future__ import annotations  # postpone annotation evaluation

import argparse  # command-line interface
import json  # sweep summary
import logging  # progress messages
import math  # ceil / floor
from pathlib import Path  # filesystem paths

import numpy as np  # array maths
from scipy import ndimage  # distances to the centerlines

from . import consensus, diagnostics, ndfi, raster, sensitivity, vector, water, workflow  # shared pieces

LOG = logging.getLogger("capella_flood.landcover")  # explicit: __name__ is "__main__" under python -m

CATEGORIES = (  # (code, label), in priority order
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
CCAP_GROUPS = {4: (15, 18), 5: (13, 14, 16, 17, 22, 23), 6: (2, 3, 4, 5), 7: (6, 7, 8), 8: (9, 10, 11, 12),
               9: (19, 20)}  # C-CAP classes of the land-cover categories
NONE = water.NONE  # "no data" in sampled rasters
sample_rasters = water.sample_rasters  # windowed nearest-neighbour sampling (shared with the water mask)
SERIES_COLORS = sensitivity.LAYER_COLORS  # one colour per weight W (categorical slots 1-3)
FLOODED_COLOR, CONTROL_COLOR = sensitivity.LAYER_COLORS[0], sensitivity.MUTED  # cross-section groups


# --------------------------------------------------------------------------
# Rasters and lines on the analysis grid
# --------------------------------------------------------------------------
def read_lines(path, grid_epsg):
    """Polylines of a shapefile in grid coordinates (all vertices projected in one call)."""
    ly = vector.read_shapefile(path)
    if ly.kind != "line":
        raise ValueError(f"{path}: expected road centerlines (polylines), found {ly.kind}")
    parts = [p for f in ly.features for p in f]
    allxy = vector.to_grid_crs(np.vstack(parts), ly.crs, grid_epsg)
    cut = np.cumsum([len(p) for p in parts])[:-1]
    return [[p] for p in np.split(allxy, cut)]


def distance_to(mask, max_d, pixel, chunk_rows=1024):
    """Distance (m) of every pixel to the nearest True pixel, exact up to ``max_d`` (larger values capped).

    Computed in row chunks with a halo of ``max_d`` so the whole scene fits in memory.
    """
    halo = int(math.ceil(max_d / pixel)) + 1
    out = np.full(mask.shape, np.float32(max_d + pixel), np.float32)
    for a in range(0, mask.shape[0], chunk_rows):
        b = min(mask.shape[0], a + chunk_rows)
        a0, b0 = max(0, a - halo), min(mask.shape[0], b + halo)
        sub = mask[a0:b0]
        if not sub.any():
            continue
        d = ndimage.distance_transform_edt(~sub, sampling=pixel)[a - a0:a - a0 + (b - a)]
        out[a:b] = np.minimum(d, max_d + pixel)
    return out


def categories(imperv, lc, water_mask, dist, road_surface_m, roadside_m):
    """Land-cover category code (:data:`CATEGORIES`) of every pixel, first matching rule wins.

    Permanent water (``water_mask``) is never land: such pixels get "Unclassified" and are
    excluded from every statistic anyway.
    """
    conds = [(imperv == 1) & (dist <= road_surface_m), (imperv != 1) & (dist <= roadside_m), imperv == 1]
    conds = [c & ~water_mask for c in conds]
    codes = [1, 2, 3]
    for code, classes in CCAP_GROUPS.items():
        conds.append(np.isin(lc, classes))
        codes.append(code)
    return np.select(conds, codes, default=len(CATEGORIES)).astype(np.uint8)


# --------------------------------------------------------------------------
# Figure 11: land cover of unreported flooding
# --------------------------------------------------------------------------
def unreported_stats(cat, codes, observed, region, pixel_area):
    """Area, flood area and rates per category for unreported (and reported) flooding in a region.

    Returns
    -------
    list of dict
        Per category: ``land_km2`` (unobserved, evaluated land), ``flood_km2``,
        ``flagged_pct`` (share of that land mapped as flood), ``share_pct``
        (share of all unreported flood), and the same for the observed area.
    """
    valid = region & (codes != ndfi.MASKED) & (codes != ndfi.PERMANENT_WATER)
    flood = codes == ndfi.FLOOD
    rows = []
    for where, m in (("unreported", valid & ~observed), ("reported", valid & observed)):
        n_cat = np.bincount(cat[m], minlength=len(CATEGORIES) + 1)
        n_flood = np.bincount(cat[m & flood], minlength=len(CATEGORIES) + 1)
        tot = max(n_flood.sum(), 1)
        for code, label in CATEGORIES:
            rows.append(dict(where=where, category=label, land_km2=n_cat[code] * pixel_area / 1e6,
                             flood_km2=n_flood[code] * pixel_area / 1e6,
                             flagged_pct=100 * n_flood[code] / n_cat[code] if n_cat[code] else float("nan"),
                             share_pct=100 * n_flood[code] / tot))
    return rows


def fig_unreported(results, weights):
    """Composition and rate of unreported flooding by land-cover category, per weight and region."""
    import matplotlib.pyplot as plt
    regions = list(dict.fromkeys(r["region"] for r in results))
    fig, axes = plt.subplots(len(regions), 2, figsize=(7.2, 1.0 + 2.5 * len(regions)), squeeze=False,
                             sharey=True, layout="constrained")
    labels = [lab for _, lab in CATEGORIES]
    y = np.arange(len(labels))[::-1]
    bar_h = 0.8 / len(weights)
    for ri, region in enumerate(regions):
        for ci, (key, xlabel) in enumerate((("share_pct", "Share of unreported flood area (%)"),
                                            ("flagged_pct", "Share of the category mapped as flood (%)"))):
            ax = axes[ri, ci]
            for wi, w in enumerate(weights):
                vals = {r["category"]: r[key] for r in results
                        if r["region"] == region and r["W"] == w and r["where"] == "unreported"}
                v = np.array([vals.get(lab, np.nan) for lab in labels])
                yy = y + (len(weights) - 1) / 2 * bar_h - wi * bar_h
                ax.barh(yy, np.nan_to_num(v), height=bar_h * 0.86, color=SERIES_COLORS[wi % 3],
                        edgecolor=sensitivity.SURFACE, linewidth=0.5, label=f"W = {w:g}")
                if wi == 0:  # value labels for the first weight only (the rest are in the table)
                    for yv, vv in zip(yy, v):
                        if np.isfinite(vv) and vv >= 0.5:
                            ax.text(vv + 0.6, yv, f"{vv:.0f}", va="center", fontsize=5.5, color=sensitivity.INK2)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel(xlabel)
            ax.set_title(f"{region}", color=sensitivity.INK, loc="left") if ci == 0 else None
        axes[ri, 0].set_yticks(y, labels)
        axes[ri, 0].tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=SERIES_COLORS[i % 3]) for i in range(len(weights))]
    fig.legend(handles, [f"best map at W = {w:g}" for w in weights], loc="outside upper center",
               ncol=len(weights), handlelength=1.2)
    return fig


# --------------------------------------------------------------------------
# Figure 12: cross-section of the roads
# --------------------------------------------------------------------------
def cross_section(dist, nearest_in_flooded, land, values, profile_m, pixel):
    """Statistics per distance bin for flooded and control road corridors.

    Parameters
    ----------
    dist : numpy.ndarray
        Distance to the nearest centerline (m).
    nearest_in_flooded : numpy.ndarray of bool
        The nearest centerline pixel lies inside a reported road-flooding feature.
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
        One row per bin and group with medians / quartiles / means and the AUC.
    """
    edges = np.arange(0, profile_m + pixel, pixel)
    b = np.digitize(dist, edges) - 1  # bin index (distance in [edges[i], edges[i+1]))
    rows = []
    for i in range(len(edges) - 1):
        in_bin = land & (b == i)
        groups = {"flooded": in_bin & nearest_in_flooded, "control": in_bin & ~nearest_in_flooded}
        for g, m in groups.items():
            row = dict(distance_m=0.5 * (edges[i] + edges[i + 1]), group=g, n_pixels=int(m.sum()))
            for name, v in values.items():
                s = v[m]
                s = s[np.isfinite(s)]
                if name in ("impervious", "flagged"):
                    row[f"{name}_pct"] = 100 * float(s.mean()) if s.size else np.nan
                else:
                    q = np.percentile(s, [25, 50, 75]) if s.size else [np.nan] * 3
                    row.update({f"{name}_q25": q[0], f"{name}_median": q[1], f"{name}_q75": q[2]})
            rows.append(row)
        ch = values["change_db"]
        a = diagnostics.auc(ch[groups["flooded"]], ch[groups["control"]], "low")  # flooded = darker after
        for r in rows[-2:]:
            r["auc_flooded_vs_control"] = a
    return rows


def fig_cross_section(rows, best_label, edge_m):
    """Six panels against distance from the centerline."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True, layout="constrained")
    spec = [("impervious_pct", "Impervious (%)", "line"), ("pre_db", "Pre-flood σ⁰ (dB)", "band"),
            ("post_db", "Post-flood σ⁰, normalized (dB)", "band"),
            ("change_db", "Change post − pre (dB)", "band"), ("auc_flooded_vs_control", "AUC flooded vs control", "auc"),
            ("flagged_pct", f"Flagged by best map (%)", "line")]
    for ax, (key, ylabel, kind) in zip(axes.ravel(), spec):
        for g, color in (("control", CONTROL_COLOR), ("flooded", FLOODED_COLOR)):
            rs = [r for r in rows if r["group"] == g]
            x = np.array([r["distance_m"] for r in rs])
            if kind == "band":
                q25 = np.array([r[f"{key}_q25"] for r in rs])
                q75 = np.array([r[f"{key}_q75"] for r in rs])
                med = np.array([r[f"{key}_median"] for r in rs])
                ax.fill_between(x, q25, q75, color=color, alpha=0.15, lw=0)
                ax.plot(x, med, color=color, lw=1.4)
            elif kind == "line":
                ax.plot(x, [r[key] for r in rs], color=color, lw=1.4)
            elif g == "flooded":  # AUC: one curve
                ax.plot(x, [r[key] for r in rs], color=sensitivity.INK, lw=1.4, marker="o", ms=2.2)
                ax.axhline(0.5, color=sensitivity.AXIS, lw=0.7, zorder=1)
        ax.axvline(edge_m, color=sensitivity.AXIS, lw=0.7, zorder=1)
        ax.set_ylabel(ylabel)
        if key == "change_db":
            ax.axhline(0, color=sensitivity.AXIS, lw=0.7, zorder=1)
    axes[0, 0].annotate(f"paved edge ≈ {edge_m:.0f} m", (edge_m, 0.97), xycoords=("data", "axes fraction"),
                        xytext=(3, 0), textcoords="offset points", va="top", fontsize=6, color=sensitivity.MUTED)
    for ax in axes[1]:
        ax.set_xlabel("Distance from road centerline (m)")
    axes[1, 2].set_title(best_label, color=sensitivity.MUTED, fontsize=6, loc="left")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=FLOODED_COLOR, lw=1.6), Line2D([], [], color=CONTROL_COLOR, lw=1.6)],
               ["Roads in reported road-flooding features", "Other roads in the evaluation area (control)"],
               loc="outside upper center", ncol=2, handlelength=1.6)
    return fig


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def _db(path, mode):
    """A composite on the grid in dB (linear composites are converted)."""
    d = raster.read_raster(path).data.astype(np.float32)
    if mode == "linear":
        with np.errstate(divide="ignore", invalid="ignore"):
            d = 10 * np.log10(d)
    d[~np.isfinite(d)] = np.nan
    return d


def run(overlap_dir, landcover, impervious, centerlines, out_dir=None, ranking="combined",
        weights=(1.0, 2.5, 3.0), road_layer=None, road_surface_m=6.0, roadside_m=15.0, profile_m=25.0,
        formats=("pdf", "png")):
    """Write figures 11 and 12, their tables and a category GeoTIFF; returns the output paths."""
    import matplotlib
    matplotlib.use("Agg")
    sensitivity._style()
    ctx = diagnostics.Context(overlap_dir)
    out_dir = Path(out_dir) if out_dir else Path(overlap_dir) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    header = raster.read_header(ctx.paths[0])
    transform, shape, epsg = header.transform, header.shape, ctx.epsg
    pixel = abs(transform[1])
    pixel_area = abs(transform[1] * transform[5])
    sweep_cfg = json.loads((ctx.sweep_dir / "summary.json").read_text()).get("config", {})
    mode = sweep_cfg.get("ndfi", {}).get("mode", "db_abs")

    # land cover, water, impervious and roads on the whole grid
    LOG.info("sampling C-CAP rasters onto the %d x %d grid", *shape)
    s = sample_rasters({"landcover": water._tif_list(landcover), "impervious": water._tif_list(impervious)},
                       transform, shape, epsg)
    lines = read_lines(centerlines, epsg)
    roads = vector.burn_lines(lines, transform, shape)
    LOG.info("centerlines: %d line(s), %.1f km on the grid", len(lines), roads.sum() * pixel / 1000)
    dist = distance_to(roads, max(roadside_m, profile_m), pixel)
    best_by_w = {w: ctx.best(ranking, w)[0] for w in weights}
    codes_by_w = {w: raster.read_raster(consensus.map_path(r, ctx.overlap_dir)).data for w, r in best_by_w.items()}
    water_mask = codes_by_w[weights[0]] == ndfi.PERMANENT_WATER  # the permanent-water mask of the sweep
    cat = categories(s["impervious"], s["landcover"], water_mask, dist, road_surface_m, roadside_m)
    cat_tif = out_dir / "landcover_categories.tif"
    raster.write_raster(cat_tif, raster.Raster(cat, transform, header.crs, 0))
    sensitivity._write_table(out_dir / "landcover_categories_legend.csv",
                             [dict(code=c, category=lab) for c, lab in CATEGORIES])

    # figure 11: land cover of unreported flooding
    r0, r1, c0, c1 = ctx.obs.window
    observed = np.zeros(shape, bool)
    observed[r0:r1, c0:c1] = ctx.obs.union
    eval_area = np.zeros(shape, bool)
    eval_area[r0:r1, c0:c1] = ctx.obs.area
    regions = {"Evaluation area": eval_area, "Whole scene": np.ones(shape, bool)}
    results = []
    for w, codes in codes_by_w.items():
        for rname, region in regions.items():
            for row in unreported_stats(cat, codes, observed, region, pixel_area):
                results.append(dict(W=w, map_file=best_by_w[w]["map_file"], region=rname, **row))
    for rname in regions:
        rs = [r for r in results if r["region"] == rname and r["W"] == weights[0] and r["where"] == "unreported"]
        top = sorted(rs, key=lambda r: -r["share_pct"])[:4]
        LOG.info("%s, W = %g: unreported flood %.2f km2; largest shares: %s", rname, weights[0],
                 sum(r["flood_km2"] for r in rs), ", ".join(f"{r['category']} {r['share_pct']:.0f}%" for r in top))
    written = {"landcover_categories": [str(cat_tif)]}
    fig = fig_unreported(results, list(weights))
    written["fig11_unreported_flood_landcover"] = sensitivity._save(fig, out_dir, "fig11_unreported_flood_landcover",
                                                                    formats)
    sensitivity._write_table(out_dir / "fig11_unreported_flood_landcover.csv", results)

    # figure 12: cross-section of the roads, in the evaluation area
    names = ctx.names
    road_layer = road_layer or next((n for n in names if "road" in n.lower()), names[0])
    win = (slice(r0, r1), slice(c0, c1))
    rmask = roads[win]
    d_win, (ir, ic) = ndimage.distance_transform_edt(~rmask, sampling=pixel, return_indices=True)
    flooded_road = rmask & ctx.obs.masks[road_layer]  # centerline pixels inside reported road flooding
    nearest_flooded = flooded_road[ir, ic]
    best = best_by_w[weights[0]]
    codes = codes_by_w[weights[0]][win]
    land = ctx.obs.area & (codes != ndfi.MASKED) & (codes != ndfi.PERMANENT_WATER) & (d_win <= profile_m)
    for nm in names:  # pixels of other observation layers (e.g. yards) are not part of the road profile
        if nm != road_layer:
            land &= ~ctx.obs.masks[nm]
    missing = [n for n in ("mean_before.tif", "min_after_normalized.tif") if not (ctx.sweep_dir / n).exists()]
    if missing:
        raise FileNotFoundError(f"{ctx.sweep_dir} lacks {missing}; run the sweep with outputs.write_intermediates: true")
    pre = _db(ctx.sweep_dir / "mean_before.tif", mode)[win]
    post = _db(ctx.sweep_dir / "min_after_normalized.tif", mode)[win]
    values = dict(impervious=np.where(s["impervious"][win] == NONE, np.nan, s["impervious"][win] == 1),
                  pre_db=pre, post_db=post, change_db=post - pre, flagged=(codes == ndfi.FLOOD).astype(float))
    LOG.info("cross-section: %d flooded-road and %d control pixels within %g m of a centerline",
             int((land & nearest_flooded).sum()), int((land & ~nearest_flooded).sum()), profile_m)
    rows = cross_section(d_win, nearest_flooded, land, values, profile_m, pixel)
    ctrl = [r for r in rows if r["group"] == "control"]
    edge_m = next((r["distance_m"] for r in ctrl if r["impervious_pct"] < 50), float("nan"))
    fl = [r for r in rows if r["group"] == "flooded"]
    peak = max(fl, key=lambda r: r["auc_flooded_vs_control"] if np.isfinite(r["auc_flooded_vs_control"]) else -1)
    LOG.info("paved edge (control impervious < 50%%) at %.1f m; flooded vs control AUC on the road surface "
             "(< %.0f m) %.2f, highest %.2f at %.1f m", edge_m, edge_m,
             np.nanmean([r["auc_flooded_vs_control"] for r in fl if r["distance_m"] < edge_m]),
             peak["auc_flooded_vs_control"], peak["distance_m"])
    label = f"best map at W = {weights[0]:g}: {diagnostics._label(best)}"
    fig = fig_cross_section(rows, label, edge_m)
    written["fig12_road_cross_section"] = sensitivity._save(fig, out_dir, "fig12_road_cross_section", formats)
    sensitivity._write_table(out_dir / "fig12_road_cross_section.csv", rows)
    for k, v in written.items():
        LOG.info("wrote %s", ", ".join(Path(p).name for p in v))
    return written


def main(argv=None):
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Land cover of mapped flooding and road cross-sections (figures 11-12)")
    ap.add_argument("overlap_dir", help="output folder of capella_flood.overlap")
    ap.add_argument("--landcover", required=True, help="C-CAP land-cover raster or folder of tiles")
    ap.add_argument("--impervious", required=True, help="C-CAP impervious raster (0/1) or folder of tiles")
    ap.add_argument("--centerlines", required=True, help="road centerline shapefile (or folder holding one)")
    ap.add_argument("-o", "--out", help="output folder (default <overlap_dir>/figures)")
    ap.add_argument("--ranking", default="combined", help="'combined' (default) or a layer name")
    ap.add_argument("--weights", type=float, nargs="+", default=[1.0, 2.5, 3.0],
                    help="false-alarm weights W whose best maps are analysed (default 1 2.5 3)")
    ap.add_argument("--road-layer", help="observation layer of road flooding (default: name containing 'road')")
    ap.add_argument("--road-surface-m", type=float, default=6.0, help="paved surface: within this distance (default 6)")
    ap.add_argument("--roadside-m", type=float, default=15.0, help="roadside: within this distance (default 15)")
    ap.add_argument("--profile-m", type=float, default=25.0, help="cross-section length (default 25)")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"], help="figure formats (default pdf png)")
    a = ap.parse_args(argv)
    workflow.configure_console_logging()
    run(a.overlap_dir, a.landcover, a.impervious, a.centerlines, a.out, a.ranking, tuple(a.weights),
        a.road_layer, a.road_surface_m, a.roadside_m, a.profile_m, tuple(a.formats))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
