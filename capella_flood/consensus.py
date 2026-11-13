"""Agreement (consensus) map of the best parameter combinations of a sweep.

Takes the top *N* maps of a ranking made by :mod:`capella_flood.overlap`,
counts for every pixel how many of them map it as flood, and writes::

    consensus_<ranking>_top<N>.tif    count of the N maps flagging each pixel (255 = masked)
    consensus_<ranking>_top<N>.pdf/.png   figure: whole scene + observation area
    consensus_<ranking>_top<N>_ensemble.csv   scores of the agreement map at several agreement levels
    consensus_<ranking>_top<N>_features.csv   how many of the N maps detect each observed feature

Run::

    python -m capella_flood.consensus results/event1/overlap --top 20
    python -m capella_flood.consensus results/event1/overlap --top 10 --ranking Road_Flooding -w 2.5

Why it helps
------------
* Pixels flagged by nearly all good parameter sets are robust detections;
  pixels flagged by only a few depend on the exact parameters.
* Thresholding the counts ("flagged by at least half of the top N") gives an
  ensemble map. Its scores (``_ensemble.csv``) show whether combining the
  good settings beats any single one.
* ``_features.csv`` lists the observed polygons that the good maps detect
  consistently, rarely or never (e.g. narrow roads under trees, radar
  shadow), which is where the method's limits are.
"""

from __future__ import annotations  # postpone annotation evaluation

import argparse  # command-line interface
import csv  # tables
import json  # overlap summary
import logging  # progress messages
import math  # ceil
from pathlib import Path  # filesystem paths

import numpy as np  # array maths

from . import ndfi, overlap, raster, sensitivity, vector, workflow  # codes, scoring, I/O, style, shapes, logging

LOG = logging.getLogger("capella_flood.consensus")  # explicit: __name__ is "__main__" under python -m

LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)  # agreement levels scored: any, a quarter, half, three quarters, all
CLASS_EDGES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)  # five agreement classes in the figure
CLASS_COLORS = ("#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b")  # blue ramp steps 250-700 (ordinal)
OUTLINE_COLORS = (sensitivity.INK, "#eb6834", "#1baf7a")  # observation layers: black, orange, aqua
WATER_COLOR = "#d3d2cc"  # permanent water: flat neutral


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def _resolve(path, start):
    """A path as written in the overlap summary (relative to where overlap ran), found from ``start`` upwards."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    for parent in [Path(start).resolve(), *Path(start).resolve().parents]:
        if (parent / p).exists():
            return parent / p
    raise FileNotFoundError(f"{path} not found (relative to the current folder or above {start}); pass --shapefiles")


def load_rows(overlap_dir):
    """Rows of ``overlap_all.csv`` (numbers as floats), without left-over maps of earlier runs."""
    with open(Path(overlap_dir) / "overlap_all.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if rows and "threshold" in rows[0] and any(r["threshold"] for r in rows):
        n0 = len(rows)
        rows = [r for r in rows if r["threshold"]]
        if len(rows) < n0:
            LOG.warning("ignoring %d maps without a sweep threshold (earlier run)", n0 - len(rows))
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


def select_top(rows, prefix, top, weight=1.0):
    """The ``top`` rows by ``hit - weight * false alarm`` of a layer prefix (overlap's tie-breaks)."""
    hit, fa = f"{prefix}_hit_pct", f"{prefix}_false_alarm_pct"
    if hit not in rows[0]:
        raise ValueError(f"no columns for {prefix!r} in overlap_all.csv")
    for r in rows:
        r["_score"] = r[hit] - weight * r[fa]
    return overlap.rank(rows, "_score", top, fa)


# --------------------------------------------------------------------------
# Consensus
# --------------------------------------------------------------------------
def build(overlap_dir, top=20, ranking="combined", weight=1.0, out_dir=None, shapefiles=None,
          formats=("pdf", "png"), figure=True):
    """Count flood flags of the top maps, score the ensemble, and write the outputs.

    Parameters
    ----------
    overlap_dir : str or pathlib.Path
        Output folder of :mod:`capella_flood.overlap`.
    top : int, default 20
        Number of best maps combined.
    ranking : str, default "combined"
        ``"combined"`` or a layer name (as in ``top_<name>.csv``).
    weight : float, default 1
        False-alarm weight W of the ranking (``hit - W * false alarm``; 1 = TSS).
    out_dir : str, optional
        Destination (default: ``overlap_dir``).
    shapefiles : list of str, optional
        Observation shapefiles (default: those recorded in ``overlap_summary.json``).
    formats : tuple of str
        Figure formats.
    figure : bool, default True
        Draw the figure (needs matplotlib).

    Returns
    -------
    dict
        Paths, the selected maps and the ensemble scores.
    """
    overlap_dir = Path(overlap_dir)
    out_dir = Path(out_dir) if out_dir else overlap_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = json.loads((overlap_dir / "overlap_summary.json").read_text())["settings"]
    names = settings["names"]
    prefix = ("all" if settings.get("combine", "union") == "union" else "mean") if ranking == "combined" else ranking
    if ranking != "combined" and ranking not in names:
        raise ValueError(f"ranking must be 'combined' or one of {names}")
    rows = load_rows(overlap_dir)
    best = select_top(rows, prefix, top, weight)
    n = len(best)
    tag = f"consensus_{ranking}_top{n}" + (f"_w{weight:g}" if weight != 1 else "")
    LOG.info("combining the top %d maps for %s (score = hit - %g x false alarm): scores %.1f to %.1f", n, ranking,
             weight, best[0]["_score"], best[-1]["_score"])

    # observations on the map grid (same settings as the overlap run)
    shp = shapefiles or [str(_resolve(p, overlap_dir)) for p in settings["shapefiles"]]
    layers = [vector.read_shapefile(p, nm) for p, nm in zip(shp, names)]
    first = raster.read_raster(map_path(best[0], overlap_dir))
    obs = overlap.Observations(layers, first, settings.get("area", "bbox"), settings.get("buffer_m", 100.0),
                               settings.get("point_buffer_m", 10.0))
    r0, r1, c0, c1 = obs.window
    fmin = settings.get("feature_min_pct", 0.0)

    # counts and per-feature detections
    counts = np.zeros(first.data.shape, np.uint16)
    detected = {nm: np.zeros(obs.info[nm]["n_features"], int) for nm in names}
    flooded_share = {nm: np.zeros(obs.info[nm]["n_features"]) for nm in names}
    singles = []  # scores of each selected map (for comparison)
    for i, row in enumerate(best):
        data = first.data if i == 0 else raster.read_raster(map_path(row, overlap_dir)).data
        if data.shape != counts.shape:
            raise ValueError(f"{row['map']} is on a different grid than {best[0]['map']}")
        counts += data == ndfi.FLOOD
        win = data[r0:r1, c0:c1]
        flood_w, valid_w = (win == ndfi.FLOOD).ravel(), (win != ndfi.MASKED).ravel()
        for nm in names:
            fid, idx = obs.features[nm]
            nf = obs.info[nm]["n_features"]
            n_valid = np.bincount(fid, weights=valid_w[idx].astype(float), minlength=nf)
            n_flood = np.bincount(fid, weights=(flood_w[idx] & valid_w[idx]).astype(float), minlength=nf)
            share = np.divide(n_flood, n_valid, out=np.zeros(nf), where=n_valid > 0)
            detected[nm] += (n_flood > 0) & (100 * share > fmin)
            flooded_share[nm] += share
        singles.append(overlap.score_map(win, obs, fmin))
        LOG.info("  %2d. %s (score %.1f)", i + 1, row["map_file"], row["_score"])
    base = first.data  # masked / permanent-water codes of the best map
    counts_out = np.where(base == ndfi.MASKED, 255, counts).astype(np.uint8)
    tif = out_dir / f"{tag}.tif"
    raster.write_raster(tif, raster.Raster(counts_out, first.transform, first.crs, 255))

    # ensemble maps at several agreement levels, scored like single maps
    ens = []
    cw, bw = counts[r0:r1, c0:c1], base[r0:r1, c0:c1]
    for level in LEVELS:
        need = max(1, math.ceil(level * n))  # "any" = at least one map
        codes = np.where(bw == ndfi.MASKED, ndfi.MASKED,
                         np.where(bw == ndfi.PERMANENT_WATER, ndfi.PERMANENT_WATER,
                                  np.where(cw >= need, ndfi.FLOOD, ndfi.DRY))).astype(np.uint8)
        s = overlap.score_map(codes, obs, fmin)
        ens.append(_ens_row(f"flagged by >= {need} of {n}", s, names, prefix, weight))
    ens.append(_ens_row("best single map", singles[0], names, prefix, weight))
    mean_single = {k: float(np.nanmean([s[k] for s in singles])) for k in singles[0]}
    ens.append(_ens_row(f"mean of the {n} single maps", mean_single, names, prefix, weight))
    ens_path = out_dir / f"{tag}_ensemble.csv"
    sensitivity._write_table(ens_path, ens)
    for e in ens:
        LOG.info("  %-28s hit %5.1f%%  false alarm %5.1f%%  score %5.1f  puddles/km2 %.0f", e["map"],
                 e[f"{prefix}_hit_pct"], e[f"{prefix}_false_alarm_pct"], e["score"], e["puddles_per_km2"])

    # per-feature detection
    feats = []
    for nm in names:
        fid, idx = obs.features[nm]
        area_px = np.bincount(fid, minlength=obs.info[nm]["n_features"])
        for j in range(obs.info[nm]["n_features"]):
            feats.append(dict(layer=nm, feature=j, area_m2=float(area_px[j] * obs.pixel_area),
                              detected_by=int(detected[nm][j]), detected_share=detected[nm][j] / n,
                              mean_flooded_share=flooded_share[nm][j] / n))
    feat_path = out_dir / f"{tag}_features.csv"
    sensitivity._write_table(feat_path, feats)
    for nm in names:
        d = np.array([f["detected_share"] for f in feats if f["layer"] == nm])
        LOG.info("%s: %d features; detected by all top maps: %d, by at least half: %d, by none: %d", nm, d.size,
                 int(np.sum(d == 1)), int(np.sum(d >= 0.5)), int(np.sum(d == 0)))

    out = dict(geotiff=str(tif), ensemble=str(ens_path), features=str(feat_path),
               maps=[r["map_file"] for r in best], ensemble_scores=ens)
    if figure:
        out["figure"] = draw(counts, base, n, first.transform, layers, obs, map_path(best[0], overlap_dir), ranking, weight,
                             out_dir / tag, formats)
    for k in ("geotiff", "ensemble", "features"):
        LOG.info("wrote %s", out[k])
    return out


def _ens_row(label, s, names, prefix, weight):
    """One row of the ensemble table."""
    row = dict(map=label, score=s[f"{prefix}_hit_pct"] - weight * s[f"{prefix}_false_alarm_pct"])
    for p in [prefix] + [nm for nm in names if nm != prefix]:
        for c in ("hit_pct", "false_alarm_pct", "TSS", "precision", "features_hit_pct"):
            row[f"{p}_{c}"] = s.get(f"{p}_{c}", np.nan)
    row.update(puddles_per_km2=s["puddles_per_km2"], puddle_area_pct=s["puddle_area_pct"])
    return row


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------
def _block(a, f, how="mean"):
    """Downsample a 2-D array by an integer factor (block mean or block maximum), ignoring NaN."""
    if f <= 1:
        return a
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    b = a[:h, :w].reshape(h // f, f, w // f, f)
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        return np.nanmean(b, axis=(1, 3)) if how == "mean" else np.nanmax(b, axis=(1, 3))


def _backdrop(sweep_dir, shape):
    """Pre-flood composite in dB (``mean_before.tif`` of the sweep), or None."""
    path = Path(sweep_dir) / "mean_before.tif"
    if not path.exists():
        return None
    d = raster.read_raster(path).data.astype(np.float32)
    if d.shape != shape:
        return None
    if np.nanmedian(d) > 0:  # linear power (ndfi.mode: linear): to dB
        with np.errstate(divide="ignore", invalid="ignore"):
            d = 10 * np.log10(d)
    d[~np.isfinite(d)] = np.nan
    return d


def _scale_bar(ax, extent, km=None):
    """Simple scale bar in the lower-left corner (extent in metres)."""
    width = extent[1] - extent[0]
    if km is None:  # about a fifth of the panel, rounded
        nice = [0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10]
        km = min(nice, key=lambda v: abs(v * 1000 - width / 5))
    x0 = extent[0] + 0.05 * width
    y0 = extent[2] + 0.05 * (extent[3] - extent[2])
    ax.plot([x0, x0 + km * 1000], [y0, y0], color=sensitivity.INK, lw=2.2, solid_capstyle="butt", zorder=8)
    ax.text(x0 + km * 500, y0 + 0.02 * (extent[3] - extent[2]),
            f"{km * 1000:g} m" if km < 1 else f"{km:g} km", ha="center", va="bottom", fontsize=6.5,
            color=sensitivity.INK, zorder=9,
            bbox=dict(facecolor=sensitivity.SURFACE, edgecolor="none", pad=0.6, alpha=0.8))


def draw_outlines(ax, layers, epsg, lw=0.8):
    """Observed features as outlines with a light halo (visible on dark and light fills alike)."""
    from matplotlib import patheffects
    halo = [patheffects.withStroke(linewidth=lw + 1.6, foreground=sensitivity.SURFACE)]
    for li, ly in enumerate(layers):
        color = OUTLINE_COLORS[li % len(OUTLINE_COLORS)]
        for feat in ly.features:
            for part in (feat if ly.kind == "polygon" else [feat]):
                xy = vector.to_grid_crs(part, ly.crs, epsg)
                if ly.kind == "polygon":
                    xy = np.vstack([xy, xy[:1]])
                    ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw, zorder=6, solid_joinstyle="round",
                            path_effects=halo)
                else:
                    ax.plot(xy[:, 0], xy[:, 1], "o", ms=2, color=color, zorder=6, path_effects=halo)


def map_path(row, overlap_dir):
    """Map file of an overlap row, found even when the overlap step ran from another folder."""
    return _resolve(row["map"], overlap_dir)


def draw(counts, base, n, transform, layers, obs, best_map, ranking, weight, stem, formats):
    """Whole-scene and observation-area panels of the agreement share over the pre-flood scene."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    sensitivity._style()
    share = counts.astype(np.float32) / n
    share[base == ndfi.MASKED] = np.nan
    water = (base == ndfi.PERMANENT_WATER).astype(np.float32)
    back = _backdrop(Path(best_map).parent.parent, counts.shape)
    x0, dx, _, y0, _, dy = transform
    h, w = counts.shape
    r0, r1, c0, c1 = obs.window
    epsg = vector.grid_epsg(obs.crs)
    cmap = ListedColormap(CLASS_COLORS)
    norm = BoundaryNorm(CLASS_EDGES, cmap.N)
    gray_lo, gray_hi = (np.nanpercentile(back, [2, 98]) if back is not None else (0, 1))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.75), gridspec_kw=dict(wspace=0.05, width_ratios=[1, 1]))
    panels = [("Whole scene", (0, h, 0, w), max(1, math.ceil(max(h, w) / 1600))),
              ("Observation area", (r0, r1, c0, c1), max(1, math.ceil(max(r1 - r0, c1 - c0) / 1600)))]
    for ax, (title, (a0, a1, b0, b1), f) in zip(axes, panels):
        ext = (x0 + b0 * dx, x0 + b1 * dx, y0 + a1 * dy, y0 + a0 * dy)  # left, right, bottom, top
        if back is not None:  # faded pre-flood backscatter for context
            ax.imshow(_block(back[a0:a1, b0:b1], f), cmap="gray", vmin=gray_lo, vmax=gray_hi, extent=ext,
                      alpha=0.45, interpolation="nearest", rasterized=True)
        wat = _block(water[a0:a1, b0:b1], f)
        ax.imshow(np.ma.masked_less(wat, 0.5), cmap=ListedColormap([WATER_COLOR]), vmin=0, vmax=1, extent=ext,
                  interpolation="nearest", rasterized=True)
        s = _block(share[a0:a1, b0:b1], f, "max" if f > 1 and title == "Observation area" else "mean")
        im = ax.imshow(np.ma.masked_where(~(s > 0), s), cmap=cmap, norm=norm, extent=ext,
                       interpolation="nearest", rasterized=True)
        draw_outlines(ax, layers, epsg, 0.8 if title != "Whole scene" else 0.5)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for side in ax.spines.values():
            side.set_visible(True)
            side.set_color(sensitivity.AXIS)
            side.set_linewidth(0.6)
        ax.set_title(title, color=sensitivity.INK, loc="left")
        _scale_bar(ax, ext)
    zx0, zx1, zy0, zy1 = x0 + c0 * dx, x0 + c1 * dx, y0 + r1 * dy, y0 + r0 * dy
    axes[0].add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec=sensitivity.INK, lw=0.8, zorder=7))
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.04, aspect=45, shrink=0.6)
    cb.set_ticks([0.1, 0.3, 0.5, 0.7, 0.9], labels=["≤ 20 %", "20–40 %", "40–60 %", "60–80 %", "80–100 %"])
    cb.set_label(f"Share of the top {n} maps flagging flood", color=sensitivity.INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    handles = [Line2D([], [], color=OUTLINE_COLORS[i % 3], lw=1.2) for i in range(len(layers))]
    handles.append(Rectangle((0, 0), 1, 1, fc=WATER_COLOR, ec="none"))
    fig.legend(handles, [ly.name.replace("_", " ") for ly in layers] + ["Permanent water"], loc="lower center",
               ncol=len(handles), bbox_to_anchor=(0.5, 0.93), handlelength=1.6, columnspacing=1.4)
    rank_txt = "all layers together" if ranking == "combined" else ranking.replace("_", " ")
    fig.text(0.5, 1.0, f"Agreement of the {n} best maps for {rank_txt} "
             f"(score = hit − {weight:g} × false alarm){'; background: pre-flood backscatter' if back is not None else ''}",
             ha="center", va="bottom", color=sensitivity.MUTED, fontsize=6.5)
    paths = []
    for fmt in formats:
        p = f"{stem}.{fmt}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def main(argv=None):
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description="Agreement map of the best maps of a scored sweep",
                                 epilog="example: python -m capella_flood.consensus results/event1/overlap --top 20")
    ap.add_argument("overlap_dir", help="output folder of capella_flood.overlap")
    ap.add_argument("-n", "--top", type=int, default=20, help="number of best maps combined (default 20)")
    ap.add_argument("--ranking", default="combined", help="'combined' (default) or a layer name, e.g. Road_Flooding")
    ap.add_argument("-w", "--weight", type=float, default=1.0,
                    help="false-alarm weight of the ranking: score = hit - W x false alarm (default 1 = TSS)")
    ap.add_argument("-s", "--shapefiles", nargs="+", help="observation shapefiles (default: from the overlap run)")
    ap.add_argument("-o", "--out", help="output folder (default: the overlap folder)")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"], help="figure formats (default pdf png)")
    a = ap.parse_args(argv)
    workflow.configure_console_logging()
    build(a.overlap_dir, a.top, a.ranking, a.weight, a.out, a.shapefiles, tuple(a.formats))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
