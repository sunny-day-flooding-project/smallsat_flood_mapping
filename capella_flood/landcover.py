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

from . import ancillary, consensus, diagnostics, ndfi, raster, sensitivity, vector, water, workflow  # shared pieces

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
def cross_section(dist, nearest_in_flooded, land, values, profile_m, pixel, auc_on="change_db", direction="low"):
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
    auc_on : str, default "change_db"
        Entry of ``values`` the AUC of flooded vs control pixels is computed on.
    direction : {"low", "high"}, default "low"
        Side of ``auc_on`` that indicates flooding (change in dB: low; linear NDFI: high).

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
        ch = values[auc_on]
        a = diagnostics.auc(ch[groups["flooded"]], ch[groups["control"]], direction)
        for r in rows[-2:]:
            r["auc_flooded_vs_control"] = a
    return rows


@sensitivity.publication
def fig_cross_section(rows, edge_m, pixel_area, mode="linear", ndfi_key="ndfi", fig=None, letters=("a", "b", "c")):
    """Figure 12 (supplement): impervious cover, unsmoothed NDFI and AUC against distance from the centerline.

    Styled like figure 7: purple for roads in reported road flooding, grey for the other roads,
    panel letters only, Title Case annotations and the legend below. Lines are medians (panel
    b) or shares (panel a); bands are interquartile ranges. With ``fig`` (a figure or sub-figure)
    the three panels and their legend are drawn into it instead of a new figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    road = diagnostics.FIG7_COLORS[0]
    ctrl_line, ctrl_fill = "#8A8A8A", diagnostics.FIG7_BG_FILL
    groups = {g: [r for r in rows if r["group"] == g] for g in ("flooded", "control")}
    x = np.array([r["distance_m"] for r in groups["flooded"]])
    if fig is None:
        fig = plt.figure(figsize=(7.2, 3.0), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.05, wspace=0.06)
    gs = fig.add_gridspec(1, 3)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))
    # a: impervious cover
    for g, color in (("control", ctrl_line), ("flooded", road)):
        ax_a.plot(x, [r["impervious_pct"] for r in groups[g]], color=color, lw=1.6, zorder=3)
    ax_a.set_ylim(0, 110)
    ax_a.set_yticks(range(0, 101, 20))
    ax_a.set_ylabel("Impervious cover (%)")
    ax_a.annotate(f"Paved Edge\n≈ {edge_m:g} m", (edge_m, 0.55), xycoords=("data", "axes fraction"), xytext=(5, 0),
                  textcoords="offset points", ha="left", va="center", fontsize=6.5, color=sensitivity.INK)
    # b: unsmoothed NDFI, median and interquartile range
    for g, color, fill, alpha in (("control", ctrl_line, ctrl_fill, 1.0), ("flooded", road, road, 0.18)):
        q25 = [r[f"{ndfi_key}_q25"] for r in groups[g]]
        q75 = [r[f"{ndfi_key}_q75"] for r in groups[g]]
        ax_b.fill_between(x, q25, q75, color=fill, alpha=alpha, lw=0, zorder=1 if g == "control" else 2)
        ax_b.plot(x, [r[f"{ndfi_key}_median"] for r in groups[g]], color=color, lw=1.6, zorder=3)
    ax_b.axhline(0, color=sensitivity.AXIS, lw=0.8, zorder=0)
    ax_b.text(0.98, 0, "No Change", transform=ax_b.get_yaxis_transform(), ha="right", va="top", fontsize=6.5,
              color=sensitivity.INK)
    lo_b, hi_b = ax_b.get_ylim()
    ax_b.set_ylim(lo_b, hi_b + 0.18 * (hi_b - lo_b))  # headroom for the panel letter
    med = np.array([r[f"{ndfi_key}_median"] for r in groups["flooded"]])
    i_pk = int(np.nanargmax(med) if mode == "linear" else np.nanargmin(med))  # strongest flood signal
    label = f"Peak at {x[i_pk]:g} m"
    if mode == "linear":  # the linear NDFI maps one-to-one onto the change in dB: (1 - q) / (1 + q), q = post / pre
        label += f"\n(≈ {10 * np.log10((1 - med[i_pk]) / (1 + med[i_pk])):.1f} dB)".replace("-", "\u2212")
    ax_b.annotate(label, (x[i_pk], med[i_pk]), xytext=(8, 10), textcoords="offset points", ha="left", va="bottom",
                  fontsize=6.5, color=sensitivity.INK,
                  arrowprops=dict(arrowstyle="-", color=sensitivity.MUTED, lw=0.6, shrinkA=0, shrinkB=2))
    ax_b.set_ylabel("NDFI, unsmoothed (median)")
    # c: AUC of flooded vs control roads at each distance (same scale as figure 7c)
    ax_c.plot(x, [r["auc_flooded_vs_control"] for r in groups["flooded"]], color=road, lw=1.6, marker="o", ms=3.2,
              mec=sensitivity.SURFACE, mew=0.5, zorder=3)
    ax_c.axhline(0.5, color=sensitivity.AXIS, lw=0.8, zorder=1)
    ax_c.text(0.98, 0.495, "No Separation", transform=ax_c.get_yaxis_transform(), ha="right", va="top",
              fontsize=6.5, color=sensitivity.INK)
    ax_c.set_ylim(0.45, 1.0)
    ax_c.set_ylabel("AUC")
    for ax, letter in zip((ax_a, ax_b, ax_c), letters):
        ax.axvline(edge_m, color=sensitivity.AXIS, lw=0.8, zorder=0)  # paved edge in every panel
        ax.set_xlim(0, x.max() + 0.5)
        ax.set_xlabel("Distance from road centerline (m)")
        ax.grid(axis="x", visible=False)
        ax.text(0.02, 0.98, letter, transform=ax.transAxes, ha="left", va="top", fontweight="bold", fontsize=10,
                color=sensitivity.INK)
    n = {g: sum(r["n_pixels"] for r in groups[g]) for g in groups}
    ha = lambda k: n[k] * pixel_area / 1e4  # noqa: E731 - hectares
    handles = [Line2D([], [], color=road, lw=1.8), Line2D([], [], color=ctrl_line, lw=1.8),
               Patch(facecolor=road, alpha=0.18, edgecolor="none")]
    labels = [f"Corridors of Reported Flooded Roads (0–25 m)\n{n['flooded']:,} px · {ha('flooded'):.2f} ha",
              f"Corridors of Other Roads (0–25 m)\n{n['control']:,} px · {ha('control'):.1f} ha",
              "Shading: Interquartile Range"]
    fig.legend(handles, labels, loc="outside lower center", ncol=3, handlelength=1.8, columnspacing=2.2,
               frameon=False)
    return fig


CORRIDOR_BANDS = ("#40004B", "#762A83", "#9970AB", "#C2A5CF", "#E7D4E8")  # PRGn purples, dark = near centerline
OTHER_CORRIDOR = "#BDBDBD"  # corridors of the other roads


@sensitivity.publication
def fig_corridor_schematic(ctx, road_layer, lines, rmask, dist, ir, ic, nearest_flooded, land, backdrop, profile_m,
                           band_m=5.0, examples_m=(2.0, 6.0, 15.0)):
    """Schematic for figure 12: how road-corridor pixels are grouped and measured, drawn on the real data.

    a: the evaluation area with the 0-``profile_m`` corridors of every road, purple where the
    nearest centerline runs through a reported road-flooding polygon, grey otherwise.
    b: one flooded road (the largest road polygon), its corridor shaded by distance to the
    nearest centerline, and example pixels joined to the centerline point they are measured to.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    from matplotlib import patheffects
    x0, dx, _, y0, _, dy = ctx.obs.transform
    h, w = dist.shape
    flooded = land & nearest_flooded
    other = land & ~nearest_flooded
    bands = np.where(flooded, np.minimum(dist // band_m, len(CORRIDOR_BANDS) - 1), np.nan)
    edges = np.arange(0, profile_m + band_m, band_m)[:len(CORRIDOR_BANDS) + 1]
    cmap = ListedColormap(CORRIDOR_BANDS)
    norm = BoundaryNorm(np.arange(len(CORRIDOR_BANDS) + 1) - 0.5, cmap.N)
    lo, hi = np.nanpercentile(backdrop, [2, 98])
    # zoom: the largest road polygon plus a margin
    fid, idx = ctx.obs.features[road_layer]
    j = int(np.argmax(np.bincount(fid)))
    rr, cc = np.divmod(idx[fid == j], w)
    margin = int(np.ceil((profile_m + 10) / abs(dx)))
    zr0, zr1 = max(0, rr.min() - margin), min(h, rr.max() + margin + 1)
    zc0, zc1 = max(0, cc.min() - margin), min(w, cc.max() + margin + 1)
    side = max(zr1 - zr0, zc1 - zc0)  # square zoom
    zr0, zc0 = max(0, (zr0 + zr1 - side) // 2), max(0, (zc0 + zc1 - side) // 2)
    zr1, zc1 = min(h, zr0 + side), min(w, zc0 + side)

    def extent(r0, r1, c0, c1):
        return (x0 + c0 * dx, x0 + c1 * dx, y0 + r1 * dy, y0 + r0 * dy)

    fig = plt.figure(figsize=(7.2, 4.15), layout="constrained")
    gs = fig.add_gridspec(1, 2)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    polys = {ly.name: [[vector.to_grid_crs(r, ly.crs, ctx.epsg) for r in f] for f in ly.features] for ly in ctx.layers}
    halo = [patheffects.withStroke(linewidth=2.2, foreground=sensitivity.SURFACE)]
    for ax, (r0, r1, c0, c1), detail in ((ax_a, (0, h, 0, w), False), (ax_b, (zr0, zr1, zc0, zc1), True)):
        ext = extent(r0, r1, c0, c1)
        win = (slice(r0, r1), slice(c0, c1))
        ax.imshow(backdrop[win], cmap="gray", vmin=lo, vmax=hi, extent=ext, alpha=0.45, interpolation="nearest",
                  rasterized=True)
        ax.imshow(np.ma.masked_where(~other[win], other[win]), cmap=ListedColormap([OTHER_CORRIDOR]), extent=ext,
                  alpha=0.85, interpolation="nearest", rasterized=True)
        if detail:  # zoom: distance bands
            ax.imshow(np.ma.masked_invalid(bands[win]), cmap=cmap, norm=norm, extent=ext, interpolation="nearest",
                      rasterized=True)
        else:  # overview: one solid purple, so narrow corridors stay visible
            ax.imshow(np.ma.masked_where(~flooded[win], flooded[win]), cmap=ListedColormap([CORRIDOR_BANDS[1]]),
                      extent=ext, interpolation="nearest", rasterized=True)
        lw = 1.0 if detail else 0.45
        for part in (p for f in lines for p in f):  # centerlines
            ax.plot(part[:, 0], part[:, 1], color="#111111", lw=lw * 0.8, zorder=4, solid_capstyle="round")
        for name, color in ((road_layer, sensitivity.INK),) + tuple((n, "#008837") for n in polys if n != road_layer):
            for rings in polys[name]:
                for ring in rings:
                    ring = np.vstack([ring, ring[:1]])
                    ax.plot(ring[:, 0], ring[:, 1], color=color, lw=lw * 1.3, zorder=5, path_effects=halo)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(sensitivity.INK)
            spine.set_linewidth(0.6)
        consensus._scale_bar(ax, ext)
    za = extent(zr0, zr1, zc0, zc1)
    ax_a.add_patch(Rectangle((za[0], za[2]), za[1] - za[0], za[3] - za[2], fill=False, ec=sensitivity.INK, lw=1.0,
                             zorder=6))
    # example pixels in the zoom, each joined to the centerline pixel it is measured to
    zone = np.zeros_like(flooded)  # central part of the zoom, clear of the frame and the scale bar
    q = (zr1 - zr0) // 5
    zone[zr0 + q:zr1 - q, zc0 + q:zc1 - q] = True
    used = []
    for target in examples_m:
        cand = np.argwhere(flooded & zone & (np.abs(dist - target) < 0.5))
        if cand.size == 0:
            continue
        far = [np.min([np.hypot(*(c - u)) for u in used]) if used else 1e9 for c in cand]  # spread the examples out
        r, c = cand[int(np.argmax(far))]
        used.append(np.array([r, c]))
        px, py = x0 + (c + 0.5) * dx, y0 + (r + 0.5) * dy
        qx, qy = x0 + (ic[r, c] + 0.5) * dx, y0 + (ir[r, c] + 0.5) * dy
        ax_b.plot([px, qx], [py, qy], color=sensitivity.INK, lw=0.9, zorder=7, path_effects=halo)
        ax_b.plot(px, py, "o", ms=4.5, mfc="#FFD43B", mec=sensitivity.INK, mew=0.8, zorder=8)
        ax_b.annotate(f"{dist[r, c]:.0f} m", (px, py), xytext=(5, 4), textcoords="offset points", fontsize=7,
                      color=sensitivity.INK, fontweight="bold", zorder=9, path_effects=halo)
    for ax, letter in ((ax_a, "a"), (ax_b, "b")):
        ax.text(0.025, 0.975, letter, transform=ax.transAxes, ha="left", va="top", fontweight="bold", fontsize=10,
                color=sensitivity.INK, bbox=dict(facecolor=sensitivity.SURFACE, edgecolor="none", pad=1.5))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=ax_b, orientation="horizontal", location="bottom", shrink=0.85, aspect=30, pad=0.02)
    cb.set_ticks(range(len(CORRIDOR_BANDS)),
                 labels=[f"{edges[i]:g}–{edges[i + 1]:g}" for i in range(len(CORRIDOR_BANDS))])
    cb.set_label("Corridors of reported flooded roads: distance to nearest centerline (m)", color=sensitivity.INK)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelcolor=sensitivity.INK)
    handles = [Patch(facecolor="none", edgecolor=sensitivity.INK, linewidth=1.2),
               Patch(facecolor="none", edgecolor="#008837", linewidth=1.2),
               Line2D([], [], color="#111111", lw=1.0),
               Patch(facecolor=OTHER_CORRIDOR, edgecolor="none"),
               Patch(facecolor=CORRIDOR_BANDS[1], edgecolor="none"),
               Line2D([], [], ls="", marker="o", ms=5, mfc="#FFD43B", mec=sensitivity.INK)]
    labels = ["Road Flooding Polygon", "Yard Flooding Polygon (Excluded)", "Road Centerline",
              f"Corridors of Other Roads (0–{profile_m:g} m)",
              f"Corridors of Reported Flooded Roads (0–{profile_m:g} m; Panel a)",
              "Example Pixel → Nearest Centerline Point"]
    fig.legend(handles, labels, loc="outside lower center", ncol=3, handlelength=1.6, columnspacing=1.8,
               frameon=False)
    return fig


ESRI_EXPORT = "https://services.arcgisonline.com/arcgis/rest/services/World_Imagery/MapServer/export"
ESRI_CREDIT = "Imagery: Esri, Vantor, Earthstar Geographics, and the GIS User Community"
ROAD_POLY_COLOR = "#33BBEE"  # bright blue hatching: reported road flooding
YARD_POLY_COLOR = "#008837"  # green dot hatching: reported yard flooding (excluded from the profiles)


def esri_gray(extent, epsg, width_px, cache_dir):
    """Esri World Imagery for a map extent, as greyscale (0-255), or None if it cannot be fetched.

    The image is requested from Esri's export service directly in the grid CRS, so it lines up
    with the analysis grid, and cached like the other downloads. Attribution: :data:`ESRI_CREDIT`.
    """
    import urllib.parse
    import matplotlib.image as mpimg
    left, right, bottom, top = extent
    w = int(min(4096, width_px))
    h = int(min(4096, round(w * (top - bottom) / (right - left))))
    query = urllib.parse.urlencode(dict(bbox=f"{left:.2f},{bottom:.2f},{right:.2f},{top:.2f}", bboxSR=epsg,
                                        imageSR=epsg, size=f"{w},{h}", format="jpg", f="image"))
    try:
        path = ancillary.fetch(f"{ESRI_EXPORT}?{query}", cache_dir, timeout=120, label="Esri World Imagery",
                               suffix=".jpg")
    except Exception as err:  # offline, blocked or service change: the caller falls back to the radar backdrop
        LOG.warning("Esri World Imagery not available (%s); using the pre-flood radar image instead", err)
        return None
    if path is None or Path(path).read_bytes()[:2] != b"\xff\xd8":  # not a JPEG (e.g. an error document)
        if path is not None:
            Path(path).unlink()
        LOG.warning("Esri World Imagery returned no image; using the pre-flood radar image instead")
        return None
    rgb = mpimg.imread(path)[..., :3].astype(np.float32)
    return rgb @ np.array([0.299, 0.587, 0.114], np.float32)  # luminance


def _hatched(ax, rings, color, hatch, lw, zorder):
    """Draw polygon rings with a hatch pattern and an outline in one colour."""
    from matplotlib.patches import Polygon
    for ring in rings:
        ax.add_patch(Polygon(ring, closed=True, fill=False, edgecolor=color, hatch=hatch, linewidth=lw,
                             zorder=zorder))


@sensitivity.publication
def fig_cross_section_combined(ctx, road_layer, lines, dist, nearest_flooded, land, backdrop, rows, edge_m,
                               pixel_area, profile_m, cache_dir, mode="linear", ndfi_key="ndfi", band_m=5.0,
                               map_aspect=2.1):
    """Publication figure: corridor map (a, with a context inset) above the three cross-section panels (b-d).

    a: a flooded road (the largest road polygon) over greyscale Esri World Imagery, its corridor
    shaded by distance to the nearest centerline, the other roads' corridors lightened, road
    polygons in blue hatching, yard polygons in green dot hatching (excluded from the profiles)
    and centerlines in white; the inset shows the evaluation area with the map extent.
    b-d: impervious cover, unsmoothed NDFI and AUC against distance (see :func:`fig_cross_section`).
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
    bands = np.where(flooded, np.minimum(dist // band_m, len(CORRIDOR_BANDS) - 1), np.nan)
    edges = np.arange(0, band_m * (len(CORRIDOR_BANDS) + 1), band_m)
    cmap, norm = ListedColormap(CORRIDOR_BANDS), BoundaryNorm(np.arange(len(CORRIDOR_BANDS) + 1) - 0.5,
                                                              len(CORRIDOR_BANDS))
    # map window: the largest road polygon plus the corridor, widened to the map's aspect ratio
    fid, idx = ctx.obs.features[road_layer]
    j = int(np.argmax(np.bincount(fid)))
    rr, cc = np.divmod(idx[fid == j], w)
    m = int(np.ceil((profile_m + 12) / abs(dx)))
    rc, cc_ = (rr.min() + rr.max()) / 2, (cc.min() + cc.max()) / 2
    hh = max(rr.max() - rr.min() + 2 * m, (cc.max() - cc.min() + 2 * m) / map_aspect)
    zr0, zr1 = int(max(0, rc - hh / 2)), int(min(h, rc + hh / 2))
    zc0, zc1 = int(max(0, cc_ - hh * map_aspect / 2)), int(min(w, cc_ + hh * map_aspect / 2))
    ext = lambda r0, r1, c0, c1: (x0 + c0 * dx, x0 + c1 * dx, y0 + r1 * dy, y0 + r0 * dy)  # noqa: E731
    zext, aext = ext(zr0, zr1, zc0, zc1), ext(0, h, 0, w)
    epsg = ctx.epsg
    img_zoom = esri_gray(zext, epsg, 2400, cache_dir)
    img_area = esri_gray(aext, epsg, 1400, cache_dir) if img_zoom is not None else None
    polys = {ly.name: [[vector.to_grid_crs(r, ly.crs, epsg) for r in f] for f in ly.features] for ly in ctx.layers}
    casing = [patheffects.withStroke(linewidth=2.6, foreground="#111111")]

    halo = [patheffects.withStroke(linewidth=2.2, foreground="#111111")]  # outline for white text on imagery

    fig = plt.figure(figsize=(7.2, 7.9), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.3, 1.0], hspace=0.02)
    gs = top.add_gridspec(2, 2, height_ratios=[1.0, 0.13], width_ratios=[1.0, 1.25])
    ax = top.add_subplot(gs[0, :])
    ax.set_anchor("S")  # spare height of the equal-aspect map goes above it (cropped), not between it and the keys
    key_ax, leg_ax = top.add_subplot(gs[1, 0]), top.add_subplot(gs[1, 1])
    for a_ in (key_ax, leg_ax):
        a_.set_axis_off()

    def scale_bar(ax_, extent_, right=False):
        """White scale bar with a dark casing in a lower corner; same style on both maps."""
        width = extent_[1] - extent_[0]
        length = min([10, 20, 25, 50, 100, 200, 250, 500, 1000], key=lambda v: abs(v - width / 6))
        sx = extent_[1] - 0.04 * width - length if right else extent_[0] + 0.04 * width
        sy = extent_[2] + 0.06 * (extent_[3] - extent_[2])
        ax_.plot([sx, sx + length], [sy, sy], color="#FFFFFF", lw=2.4, solid_capstyle="butt", zorder=8,
                 path_effects=casing)
        ax_.annotate(f"{length:g} m" if length < 1000 else f"{length / 1000:g} km", (sx + length / 2, sy),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=6.5,
                     color="#FFFFFF", fontweight="bold", zorder=8, path_effects=halo)

    def base(ax_, region, img, extent_):
        """Backdrop (imagery or radar) and the corridor layers for one map."""
        r0, r1, c0, c1 = region
        win = (slice(r0, r1), slice(c0, c1))
        if img is not None:
            ax_.imshow(img, cmap="gray", vmin=0, vmax=255, extent=extent_, interpolation="bilinear", rasterized=True)
        else:
            lo, hi = np.nanpercentile(backdrop, [2, 98])
            ax_.imshow(backdrop[win], cmap="gray", vmin=lo, vmax=hi, extent=extent_, interpolation="nearest",
                       rasterized=True)
        ax_.imshow(np.ma.masked_where(~other[win], other[win]), cmap=ListedColormap(["#FFFFFF"]), extent=extent_,
                   alpha=0.45, interpolation="nearest", rasterized=True)
        return win

    # a: zoom
    win = base(ax, (zr0, zr1, zc0, zc1), img_zoom, zext)
    ax.imshow(np.ma.masked_invalid(bands[win]), cmap=cmap, norm=norm, extent=zext, alpha=0.8,
              interpolation="nearest", rasterized=True)
    with mpl.rc_context({"hatch.linewidth": 1.0}):
        for rings in polys.get(road_layer, []):
            _hatched(ax, rings, ROAD_POLY_COLOR, "////", 1.3, 5)
        for name, feats in polys.items():
            if name != road_layer:
                for rings in feats:
                    _hatched(ax, rings, YARD_POLY_COLOR, "...", 1.1, 5)
    for part in (p for f in lines for p in f):
        ax.plot(part[:, 0], part[:, 1], color="#FFFFFF", lw=1.3, zorder=6, solid_capstyle="round",
                path_effects=casing)
    ax.set_xlim(zext[0], zext[1])
    ax.set_ylim(zext[2], zext[3])
    # context inset: the evaluation area with the map extent
    ins = ax.inset_axes([0.045, 0.40, 0.33, 0.585])
    base(ins, (0, h, 0, w), img_area, aext)
    ins.imshow(np.ma.masked_where(~flooded, flooded), cmap=ListedColormap([CORRIDOR_BANDS[1]]), extent=aext,
               interpolation="nearest", rasterized=True)
    for rings in polys.get(road_layer, []):
        for ring in rings:
            ins.fill(ring[:, 0], ring[:, 1], color=ROAD_POLY_COLOR, lw=0, zorder=5)
    for name, feats in polys.items():
        if name != road_layer:
            for rings in feats:
                for ring in rings:
                    ins.fill(ring[:, 0], ring[:, 1], color=YARD_POLY_COLOR, lw=0, zorder=5)
    for part in (p for f in lines for p in f):
        ins.plot(part[:, 0], part[:, 1], color="#FFFFFF", lw=0.45, zorder=6)
    ins.add_patch(Rectangle((zext[0], zext[2]), zext[1] - zext[0], zext[3] - zext[2], fill=False, ec="#FFD43B",
                            lw=1.4, zorder=7))
    ins.set_xlim(aext[0], aext[1])
    ins.set_ylim(aext[2], aext[3])
    for a_ in (ax, ins):
        a_.set_aspect("equal")
        a_.set_xticks([])
        a_.set_yticks([])
        a_.grid(False)
        for spine in a_.spines.values():
            spine.set_visible(True)
            spine.set_color("#FFFFFF" if a_ is ins else sensitivity.INK)
            spine.set_linewidth(1.2 if a_ is ins else 0.8)
    scale_bar(ins, aext, right=True)  # lower right: the corridors run through the inset's lower left
    scale_bar(ax, zext)
    # keys under the map: distance bands (left) and symbols (right)
    cax = key_ax.inset_axes([0.06, 0.48, 0.88, 0.3])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = top.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks(range(len(CORRIDOR_BANDS)), labels=[f"{edges[i]:g}–{edges[i + 1]:g}"
                                                     for i in range(len(CORRIDOR_BANDS))])
    cb.ax.tick_params(length=0, labelsize=6.5, labelcolor=sensitivity.INK, pad=2)
    cb.outline.set_visible(False)
    cax.set_title("Distance to Nearest Centerline (m)", fontsize=7, color=sensitivity.INK, pad=3)
    with mpl.rc_context({"hatch.linewidth": 1.0}):
        handles = [Patch(facecolor="none", edgecolor=ROAD_POLY_COLOR, hatch="////", linewidth=1.2),
                   Patch(facecolor="none", edgecolor=YARD_POLY_COLOR, hatch="...", linewidth=1.1),
                   Line2D([], [], color="#FFFFFF", lw=1.6, path_effects=casing),
                   Patch(facecolor="#E6E6E6", edgecolor="#8A8A8A", linewidth=0.5)]
        leg_ax.legend(handles, ["Road Flooding Polygon", "Yard Flooding Polygon (Excluded)", "Road Centerline",
                                "Corridors of Other Roads"], loc="upper center", ncol=2, frameon=False, fontsize=7,
                      handlelength=1.8, handleheight=1.1, columnspacing=1.2)
    credit = ESRI_CREDIT if img_zoom is not None else "Background: pre-flood Capella backscatter"
    ax.text(0.995, 0.008, credit, transform=ax.transAxes, ha="right", va="bottom", fontsize=5, color="#FFFFFF",
            zorder=10, path_effects=[patheffects.withStroke(linewidth=1.6, foreground="#111111")])
    ax.text(0.008, 0.985, "a", transform=ax.transAxes, ha="left", va="top", fontweight="bold", fontsize=10,
            color="#FFFFFF", zorder=11, path_effects=[patheffects.withStroke(linewidth=2.4, foreground="#111111")])
    # b-d: the cross-section panels
    fig_cross_section(rows, edge_m, pixel_area, mode, ndfi_key, fig=bottom, letters=("b", "c", "d"))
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
    has_ndfi = (ctx.sweep_dir / "ndfi_raw.tif").exists()
    if has_ndfi:  # the unsmoothed index the method thresholds (after smoothing); same ranking as the dB change
        values["ndfi"] = raster.read_raster(ctx.sweep_dir / "ndfi_raw.tif").data[win].astype(np.float32)
    LOG.info("cross-section: %d flooded-road and %d control pixels within %g m of a centerline",
             int((land & nearest_flooded).sum()), int((land & ~nearest_flooded).sum()), profile_m)
    rows = cross_section(d_win, nearest_flooded, land, values, profile_m, pixel,
                         auc_on="ndfi" if has_ndfi else "change_db", direction=ctx.direction if has_ndfi else "low")
    ctrl = [r for r in rows if r["group"] == "control"]
    edge_m = next((r["distance_m"] for r in ctrl if r["impervious_pct"] < 50), float("nan"))
    fl = [r for r in rows if r["group"] == "flooded"]
    peak = max(fl, key=lambda r: r["auc_flooded_vs_control"] if np.isfinite(r["auc_flooded_vs_control"]) else -1)
    LOG.info("paved edge (control impervious < 50%%) at %.1f m; flooded vs control AUC on the road surface "
             "(< %.0f m) %.2f, highest %.2f at %.1f m", edge_m, edge_m,
             np.nanmean([r["auc_flooded_vs_control"] for r in fl if r["distance_m"] < edge_m]),
             peak["auc_flooded_vs_control"], peak["distance_m"])
    fig = fig_corridor_schematic(ctx, road_layer, lines, rmask, d_win, ir, ic, nearest_flooded, land, pre, profile_m)
    written["fig12_schematic"] = sensitivity._save(fig, out_dir, "fig12_schematic", formats)
    cache_dir = sweep_cfg.get("ancillary", {}).get("cache_dir") or "~/.cache/capella_flood"
    fig = fig_cross_section_combined(ctx, road_layer, lines, d_win, nearest_flooded, land, pre, rows, edge_m,
                                     pixel_area, profile_m, cache_dir, mode, "ndfi" if has_ndfi else "change_db")
    written["fig12_combined"] = sensitivity._save(fig, out_dir, "fig12_combined", formats, dpi=600)
    fig = fig_cross_section(rows, edge_m, pixel_area, mode, "ndfi" if has_ndfi else "change_db")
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
