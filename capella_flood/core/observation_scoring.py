"""Presence-only scoring of flood maps against observed flooding.

Where this fits
---------------
Stage 2 (:mod:`capella_flood.stage2_score_maps`) uses this module to burn
the observation shapefiles onto the map grid (:class:`Observations`),
score each flood map (:func:`score_map`) and rank the maps
(:func:`rank_rows`, :func:`pareto_front`, :func:`winning_weight_ranges`).
The stage 3 programs reuse it to score ensemble maps and to rank maps the
same way. The metrics are explained in the stage 2 module docstring and
in the README.
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Progress messages.
import logging
# ceil / floor.
import math
# Filesystem paths.
from pathlib import Path

# Array math.
import numpy as np
# Distances to the observations; puddle labeling.
from scipy import ndimage

# Building blocks used here (see capella_flood/core).
from . import flood_index, geotiff_io, shapefile_io

# Module logger.
LOG = logging.getLogger(__name__)


# Metrics that can rank the maps.
METRICS = ("TSS", "hit_pct", "features_hit_pct", "precision", "IoU", "F1")


# Evaluation-area modes.
AREAS = ("bbox", "buffer", "scene")


# How layers are combined for the joint ranking.
COMBINES = ("union", "mean")


# Columns written for each layer (and for "all").
LAYER_COLUMNS = ("hit_pct", "false_alarm_pct", "TSS", "precision", "IoU",
                 "F1", "features_hit_pct", "coverage_pct", "observed_m2",
                 "flood_in_observed_m2")


# --------------------------------------------------------------------------
# Observations on the map grid
# --------------------------------------------------------------------------
class Observations:
    """All observation layers burned onto the evaluation window of a grid.

    Only the window around the observations is read from each map, which
    makes scoring hundreds of maps fast.

    Parameters
    ----------
    layers : list of shapefile_io.Layer
        Observed-flooding layers.
    header : Raster
        Header of a flood map (grid definition).
    area : {"bbox", "buffer", "scene"}
        Evaluation area: the bounding box of all features plus
        ``buffer_m``, only pixels within ``buffer_m`` of a feature, or the
        whole map.
    buffer_m : float
        Margin around the features (m).
    point_buffer_m : float
        Disc radius for point features (m).

    Attributes
    ----------
    epsg : int
        EPSG code of the map grid.
    pixel_area : float
        Square meters per pixel.
    window : tuple of int
        ``(row0, row1, col0, col1)`` read from each map.
    transform : tuple of float
        Geotransform of the window.
    shape : tuple of int
        Size of the window.
    crs : object
        CRS of the maps.
    area : numpy.ndarray of bool
        Evaluation area inside the window.
    masks : dict
        Layer name -> bool mask of its features in the window.
    union : numpy.ndarray of bool
        Any layer.
    features : dict
        Layer name -> ``(feature_ids, flat_index)`` in the window.
    info : dict
        Layer name -> rasterization diagnostics (see
        :func:`shapefile_io.rasterize_layer`).
    """

    def __init__(self, layers, header, area="bbox", buffer_m=100.0,
                 point_buffer_m=10.0):
        """Burn the layers and define the evaluation window and area.

        Parameters
        ----------
        layers : list of shapefile_io.Layer
            Observed-flooding layers.
        header : Raster
            Header of a flood map.
        area : {"bbox", "buffer", "scene"}, default "bbox"
            Evaluation area mode.
        buffer_m : float, default 100
            Margin around the features (m).
        point_buffer_m : float, default 10
            Disc radius for point features (m).

        Raises
        ------
        ValueError
            If ``area`` is unknown, the layers are empty, or no feature
            overlaps the maps.
        """
        if area not in AREAS:
            raise ValueError(f"area must be one of {AREAS}")
        # Map CRS.
        self.epsg = shapefile_io.epsg_of_grid(header.crs)
        # Full map grid.
        transform, (h, w) = header.transform, header.shape
        self.pixel_area = abs(transform[1] * transform[5])
        # Buffer in pixels.
        pad = int(math.ceil(buffer_m / abs(transform[1])))
        if area == "scene":
            # The whole map.
            r0, r1, c0, c1 = 0, h, 0, w
        else:
            # Bounding box of every vertex of every layer, plus the
            # buffer. Polygons have several rings per feature; points have
            # one array per feature.
            pts = [shapefile_io.map_to_pixel(
                shapefile_io.transform_to_grid_crs(xy, ly.crs, self.epsg),
                transform)
                for ly in layers for f in ly.features
                for xy in (f if ly.kind == "polygon" else [f])]
            if not pts:
                raise ValueError("the shapefiles contain no features")
            # (col, row) of all vertices.
            pts = np.vstack(pts)
            # Points grow by their disc radius as well.
            pad_pts = pad + int(math.ceil(point_buffer_m
                                          / abs(transform[1])))
            r0 = max(0, math.floor(pts[:, 1].min()) - pad_pts)
            r1 = min(h, math.ceil(pts[:, 1].max()) + pad_pts + 1)
            c0 = max(0, math.floor(pts[:, 0].min()) - pad_pts)
            c1 = min(w, math.ceil(pts[:, 0].max()) + pad_pts + 1)
            if r1 <= r0 or c1 <= c0:
                raise ValueError("none of the shapefile features overlap "
                                 "the flood maps; check their CRS")
        # The window read from each map, with its own transform and size.
        self.window = (r0, r1, c0, c1)
        x0, dx, rx, y0, ry, dy = transform
        self.transform = (x0 + c0 * dx, dx, rx, y0 + r0 * dy, ry, dy)
        self.shape = (r1 - r0, c1 - c0)
        # For writing the inspection raster.
        self.crs = header.crs
        # Per-layer masks, feature pixels and diagnostics.
        self.masks, self.features, self.info = {}, {}, {}
        for ly in layers:
            fid, idx, info = shapefile_io.rasterize_layer(
                ly, self.transform, self.shape, self.epsg, point_buffer_m)
            mask = np.zeros(self.shape, bool)
            mask.flat[idx] = True
            self.masks[ly.name] = mask
            self.features[ly.name] = (fid, idx)
            self.info[ly.name] = info
        # Pixels inside any layer.
        if self.masks:
            self.union = np.logical_or.reduce(list(self.masks.values()))
        else:
            self.union = np.zeros(self.shape, bool)
        if area == "buffer":
            # Pixels within buffer_m of any observation.
            dist = ndimage.distance_transform_edt(
                ~self.union, sampling=(abs(dy), abs(dx)))
            self.area = dist <= buffer_m
        else:
            # The whole window.
            self.area = np.ones(self.shape, bool)

    def log_summary(self):
        """Log what was burned and the size of the evaluation area."""
        for name, mask in self.masks.items():
            i = self.info[name]
            outside = (f", {i['n_outside']} outside the maps"
                       if i["n_outside"] else "")
            tiny = (f", {i['n_tiny']} smaller than a pixel (burned at "
                    "their vertices)" if i["n_tiny"] else "")
            LOG.info("%s: %d feature(s), %.0f m2 on the grid%s%s", name,
                     i["n_features"],
                     np.count_nonzero(mask) * self.pixel_area, outside, tiny)
        LOG.info("evaluation area: %.3f km2 (%d x %d px window), of which "
                 "%.3f km2 observed flooding",
                 np.count_nonzero(self.area) * self.pixel_area / 1e6,
                 *self.shape,
                 np.count_nonzero(self.union & self.area)
                 * self.pixel_area / 1e6)

    def write_geotiff(self, out_dir):
        """Write the burned layers and evaluation area for GIS checking.

        Parameters
        ----------
        out_dir : str or pathlib.Path
            Folder of ``observations.tif``.

        Returns
        -------
        dict
            Layer name -> code in the raster (2, 3, ...).
        """
        # 0 outside the evaluation area, 1 background.
        code = np.zeros(self.shape, np.uint8)
        code[self.area] = 1
        # 2, 3, ...: the layers (later ones on top).
        for i, mask in enumerate(self.masks.values(), start=2):
            code[mask & self.area] = i
        geotiff_io.write_raster(
            Path(out_dir) / "observations.tif",
            geotiff_io.Raster(code, self.transform, self.crs, None),
        )
        # Legend.
        return {name: i for i, name in enumerate(self.masks, start=2)}


def _percent(num, den):
    """Return a percentage, NaN for an empty denominator.

    Parameters
    ----------
    num, den : float
        Numerator and denominator.

    Returns
    -------
    float
        ``100 * num / den`` or NaN.
    """
    return float(100.0 * num / den) if den > 0 else float("nan")


def _presence_only_scores(flood, valid, inside, background, fid, idx,
                          n_features, feature_min_pct, pixel_area):
    """Score one map against one set of features (see module docstring).

    Parameters
    ----------
    flood : numpy.ndarray of bool
        Mapped flood in the window.
    valid : numpy.ndarray of bool
        Evaluated pixels (not masked, inside the evaluation area).
    inside : numpy.ndarray of bool
        Observed pixels of these features.
    background : numpy.ndarray of bool
        Land outside every observation.
    fid, idx : numpy.ndarray of int or None
        Feature id and flat pixel index of every burned pixel; None skips
        the per-feature score.
    n_features : int
        Number of features.
    feature_min_pct : float
        Detection threshold for ``features_hit_pct``.
    pixel_area : float
        Square meters per pixel.

    Returns
    -------
    dict
        ``hit_pct``, ``false_alarm_pct``, ``TSS``, ``precision``,
        ``IoU``, ``F1``, ``coverage_pct``, ``observed_m2``,
        ``flood_in_observed_m2`` and (with features) ``features_hit_pct``.
    """
    # Evaluated observed and background pixels.
    obs = inside & valid
    bg = background & valid
    # Confusion counts.
    tp = int(np.count_nonzero(flood & obs))
    fn = int(np.count_nonzero(obs)) - tp
    fp = int(np.count_nonzero(flood & bg))
    tn = int(np.count_nonzero(bg)) - fp
    # Recall and false-alarm rate.
    hit, fa = _percent(tp, tp + fn), _percent(fp, fp + tn)
    out = dict(hit_pct=hit, false_alarm_pct=fa, TSS=hit - fa,
               precision=_percent(tp, tp + fp),
               IoU=_percent(tp, tp + fn + fp),
               F1=_percent(2 * tp, 2 * tp + fn + fp),
               coverage_pct=_percent(tp + fn, np.count_nonzero(inside)),
               observed_m2=(tp + fn) * pixel_area,
               flood_in_observed_m2=tp * pixel_area)
    if fid is not None:
        # Per feature: evaluated pixels and flooded ones.
        v = valid.ravel()[idx]
        f = flood.ravel()[idx] & v
        n_valid = np.bincount(fid, weights=v.astype(float),
                              minlength=n_features)
        n_flood = np.bincount(fid, weights=f.astype(float),
                              minlength=n_features)
        # Features the map could see at all.
        seen = n_valid > 0
        # Detected: some flood, and more than feature_min_pct of it.
        hit_f = (seen & (n_flood > 0)
                 & (100.0 * n_flood
                    > feature_min_pct * np.maximum(n_valid, 1)))
        out["features_hit_pct"] = _percent(np.count_nonzero(hit_f),
                                           np.count_nonzero(seen))
    return out


def puddle_stats(flood, water, observed, land, pixel_area):
    """Count isolated flood patches (touching no observation or water).

    Parameters
    ----------
    flood : numpy.ndarray of bool
        Evaluated flood pixels.
    water : numpy.ndarray of bool
        Permanent water.
    observed : numpy.ndarray of bool
        Observed features (all layers).
    land : numpy.ndarray of bool
        Evaluated land outside the observations (density denominator).
    pixel_area : float
        Square meters per pixel.

    Returns
    -------
    dict
        ``puddles``, ``puddles_per_km2`` and ``puddle_area_pct``.
    """
    # 8-connectivity, as in the sweep.
    eight = np.ones((3, 3), bool)
    # Flood patches.
    labels, n = ndimage.label(flood, structure=eight)
    # Pixels touching an observation or water.
    anchor = ndimage.binary_dilation(observed | water, structure=eight)
    # Patches connected to them (label 0 is the background).
    attached = np.unique(labels[anchor & flood])
    attached = attached[attached > 0]
    # Pixels per patch, and pixels of the isolated ones.
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    puddle_px = int(sizes[1:].sum() - sizes[attached].sum())
    # Density per km2 of evaluated land.
    land_px = int(np.count_nonzero(land))
    km2 = land_px * pixel_area / 1e6
    n_puddles = n - attached.size
    return dict(puddles=int(n_puddles),
                puddles_per_km2=(n_puddles / km2 if km2 > 0
                                 else float("nan")),
                puddle_area_pct=_percent(puddle_px, land_px))


def score_map(window_data, obs, feature_min_pct=0.0):
    """Score one flood-map window against every layer and their union.

    Parameters
    ----------
    window_data : numpy.ndarray of uint8
        Flood-map codes on ``obs.window`` (1 = flood, 255 = masked).
    obs : Observations
        Burned layers.
    feature_min_pct : float, default 0
        A feature counts as detected when more than this share of its
        area is flood (0 = any flood pixel).

    Returns
    -------
    dict
        ``puddles*`` (see :func:`puddle_stats`), ``<layer>_<metric>``,
        ``all_<metric>`` and ``mean_<metric>`` columns.
    """
    # Evaluated pixels: not masked, inside the evaluation area.
    valid = (window_data != flood_index.MASKED) & obs.area
    # Mapped flood, and permanent water (never flood, not land).
    flood = window_data == flood_index.FLOOD
    water_px = window_data == flood_index.PERMANENT_WATER
    # Land outside every observation.
    background = obs.area & ~obs.union & ~water_px
    row = puddle_stats(flood & valid, water_px, obs.union & obs.area,
                       valid & background, obs.pixel_area)
    # Per-layer scores (also kept for the mean).
    per_layer = []
    for name, mask in obs.masks.items():
        fid, idx = obs.features[name]
        s = _presence_only_scores(flood, valid, mask & obs.area, background,
                                  fid, idx, obs.info[name]["n_features"],
                                  feature_min_pct, obs.pixel_area)
        per_layer.append(s)
        row.update({f"{name}_{k}": v for k, v in s.items()})
    # Union of all layers: feature ids made unique across layers by
    # offsetting each layer's ids by the feature count of earlier layers.
    names = list(obs.masks)
    fid_all = np.concatenate([
        obs.features[n][0]
        + sum(obs.info[m]["n_features"] for m in names[:i])
        for i, n in enumerate(names)])
    idx_all = np.concatenate([obs.features[n][1] for n in obs.masks])
    n_all = sum(i["n_features"] for i in obs.info.values())
    s = _presence_only_scores(flood, valid, obs.union & obs.area, background,
                              fid_all, idx_all, n_all, feature_min_pct,
                              obs.pixel_area)
    row.update({f"all_{k}": v for k, v in s.items()})
    # Equal-weight combination of the layers.
    for k in ("hit_pct", "false_alarm_pct") + METRICS:
        vals = [p[k] for p in per_layer]
        row[f"mean_{k}"] = float(np.mean(vals)) if vals else float("nan")
    return row


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------
def rank_rows(rows, column, top, tiebreak=None):
    """Return the ``top`` rows with the highest ``column`` (NaN last).

    Ties are broken by the lower false-alarm rate (``tiebreak`` column),
    then by file name, so the order is reproducible.

    Parameters
    ----------
    rows : list of dict
        Scored maps (each has a ``map`` entry).
    column : str
        Column to maximize.
    top : int
        Number of rows returned.
    tiebreak : str, optional
        Column to minimize on ties (e.g. the false-alarm rate).

    Returns
    -------
    list of dict
        Best rows first.
    """
    def sort_key(r):
        """Build the ascending sort key of one row.

        Parameters
        ----------
        r : dict
            Scored map.

        Returns
        -------
        tuple
            (is NaN, -score, tie-break value, map path).
        """
        v = r.get(column, float("nan"))
        fa = r.get(tiebreak, float("nan")) if tiebreak else 0.0
        return (np.isnan(v), -v if not np.isnan(v) else 0.0,
                fa if not np.isnan(fa) else np.inf, r["map"])

    return sorted(rows, key=sort_key)[:top]


def pareto_front(rows, gain, cost):
    """Return the rows not dominated in (high ``gain``, low ``cost``).

    A row is on the front when no other row has both a higher (or equal)
    ``gain`` and a lower (or equal) ``cost``, with at least one strictly
    better. Rows with NaN in either value are left out.

    Parameters
    ----------
    rows : list of dict
        Scored maps.
    gain : str
        Column to maximize (e.g. hit rate).
    cost : str
        Column to minimize (e.g. false-alarm rate).

    Returns
    -------
    list of dict
        Front rows sorted by increasing cost.
    """
    # Rows with both values defined.
    ok = [r for r in rows
          if not (np.isnan(r.get(gain, np.nan))
                  or np.isnan(r.get(cost, np.nan)))]
    front, best = [], -np.inf
    # Cheapest first; on equal cost, the highest gain first.
    for r in sorted(ok, key=lambda r: (r[cost], -r[gain], r["map"])):
        # Better than everything that costs less: on the front.
        if r[gain] > best:
            front.append(r)
            best = r[gain]
    return front


def winning_weight_ranges(front, gain, cost):
    """Return the range of W for which each front row maximizes a score.

    The score is ``gain - W * cost``. Only rows on the upper convex hull
    of the front can win for some W; the others get ``(nan, nan)``.

    Parameters
    ----------
    front : list of dict
        Output of :func:`pareto_front`.
    gain, cost : str
        Columns as in :func:`pareto_front`.

    Returns
    -------
    list of tuple of float
        ``(weight_min, weight_max)`` per row of ``front`` (``inf`` for
        the most conservative hull row).
    """
    # (cost, gain) points, sorted by increasing cost and gain.
    pts = [(r[cost], r[gain]) for r in front]
    # Indices on the upper hull (monotone chain).
    hull = []
    for i, (x, y) in enumerate(pts):
        # Drop the last hull point while it lies on or below the chord
        # from the one before it to the new point.
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = pts[hull[-2]], pts[hull[-1]]
            if (y2 - y1) * (x - x1) <= (y - y1) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append(i)

    def slope(a, b):
        """Return the gain per unit cost between two points.

        Parameters
        ----------
        a, b : int
            Indices into ``pts``.

        Returns
        -------
        float
            Slope of the segment from ``a`` to ``b``.
        """
        return (pts[b][1] - pts[a][1]) / (pts[b][0] - pts[a][0])

    out = [(float("nan"), float("nan"))] * len(pts)
    for j, i in enumerate(hull):
        # Above w_max the previous (more conservative) row wins.
        w_max = float("inf") if j == 0 else slope(hull[j - 1], i)
        # Below w_min the next (more liberal) row wins.
        w_min = 0.0 if j == len(hull) - 1 else slope(i, hull[j + 1])
        out[i] = (w_min, w_max)
    return out
