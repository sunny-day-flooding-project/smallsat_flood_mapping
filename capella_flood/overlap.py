"""Rank swept flood maps by their overlap with observed-flooding shapefiles.

The sweep (:mod:`capella_flood.workflow` with ``outputs.write_maps: all``)
writes one flood map per parameter combination. This module scores every
map against one or more shapefiles of observed flooding (for example
reported road flooding and yard flooding), separately for each shapefile and
for all of them together, and lists the best ``top`` combinations of each
ranking::

    python -m capella_flood.overlap results/event1 \\
        --shapefiles data/road_flooding data/yard_flooding --top 20

Observations of this kind are *presence-only*: a polygon says "flooding was
seen here", but the absence of a polygon does not prove the ground was dry.
Scores therefore compare how much of the observed area each map flags
(``hit_pct``) with how much of the surrounding, unobserved area it flags
(``false_alarm_pct``). A map that flags everything has a high hit rate and
an equally high false-alarm rate, so it does not rank well.

Metrics (all in percent; the evaluation area is set with ``--area``)
--------------------------------------------------------------------
Within the evaluation area, on pixels the map did not mask (code 255):

* TP: flood pixels inside the layer's features; FN: other pixels inside them
  (including permanent water, which a map can never call flood)
* FP: flood pixels on land outside *all* layers' features; TN: other land
  pixels outside them. Permanent water (code 2) is not land and is left out,
  so a scene with a lot of open water does not dilute the false-alarm rate.
  Pixels inside another layer's features count for neither.

``hit_pct = TP / (TP + FN)``
    Share of the observed area mapped as flood (recall, "Agr" in Hamidi et
    al. 2023).
``false_alarm_pct = FP / (FP + TN)``
    Share of the unobserved background mapped as flood.
``TSS = hit_pct - false_alarm_pct``
    True skill statistic (Peirce skill score; Youden's J). 0 for a random
    or constant map, 100 for a perfect one. The default ranking metric.
``precision = TP / (TP + FP)``, ``IoU = TP / (TP + FN + FP)``, ``F1``
    Standard overlap scores. They treat every flood pixel outside the
    polygons as wrong, which is only fair if the observations are complete
    inside the evaluation area.
``features_hit_pct``
    Share of features (polygons / points) with more than
    ``feature_min_pct`` of their area mapped as flood.
``coverage_pct``
    Share of the layer's area the map evaluated at all (not masked by
    slope or missing data, inside the scene). Low values mean the scores
    rest on few pixels.

Isolated puddles (per map, all layers together)
-----------------------------------------------
A *puddle* is a connected patch of flood pixels (8-connected, as in the
sweep) that touches neither an observed feature of any layer nor permanent
water. Many puddles are the signature of speckle noise or of a threshold set
too low; real flooding tends to be connected to the water it came from or to
the places where it was reported. ``puddles`` is their number,
``puddles_per_km2`` their density per km2 of evaluated land outside the
observations, and ``puddle_area_pct`` the share of that land they cover.

The ranking can use them in two ways (both off by default):

* ``max_puddles_per_km2``: maps above this density are left out;
* ``puddle_weight`` *w*: maps are ranked by
  ``score = <metric> - w * puddles_per_km2``, i.e. *w* points of the metric
  per puddle per km2.

Without choosing a weight, ``front_<ranking>.csv`` lists the trade-off: the
maps on the Pareto front of "high metric, few puddles" (no other map has both
a higher metric and fewer puddles), from the fewest puddles to the highest
metric.

"Together" is the union of all layers (column prefix ``all_``) and, as an
alternative that weights every layer equally whatever its area, the mean of
the per-layer metric (prefix ``mean_``); ``--combine`` picks which one ranks
the combined table.

References
----------
.. [1] Allouche, O., Tsoar, A., Kadmon, R. (2006). Assessing the accuracy of species
       distribution models: prevalence, kappa and the true skill statistic (TSS). J. Appl.
       Ecol. 43(6), 1223-1232. doi:10.1111/j.1365-2664.2006.01214.x
.. [2] Youden, W. J. (1950). Index for rating diagnostic tests. Cancer 3(1), 32-35
.. [3] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani, H. (2023). Fast flood
       extent monitoring with SAR change detection using Google Earth Engine. IEEE Trans.
       Geosci. Remote Sens. 61, 4201419. doi:10.1109/TGRS.2023.3240097 (eqs. 6-7)
"""

from __future__ import annotations  # postpone annotation evaluation

import argparse  # command-line interface
import csv  # result tables
import json  # summary output
import logging  # progress messages
import math  # ceil / floor
import re  # map file names
import threading  # guard the per-grid cache
import time  # run timing
from concurrent.futures import ThreadPoolExecutor  # parallel map reads
from pathlib import Path  # filesystem paths

import numpy as np  # array maths
from scipy import ndimage  # distance to the observations

from . import ndfi, raster, vector, workflow  # map codes, I/O, shapefiles, sweep keys / logging

LOG = logging.getLogger("capella_flood.overlap")  # explicit: __name__ is "__main__" under python -m

METRICS = ("TSS", "hit_pct", "features_hit_pct", "precision", "IoU", "F1")  # usable for ranking
AREAS = ("bbox", "buffer", "scene")  # evaluation-area modes
COMBINES = ("union", "mean")  # how layers are combined for the joint ranking
TAG_RE = re.compile(r"flood_(?:best_)?r(?P<focal_radius_m>[-\d.e+]+)_k(?P<k>[-\d.e+]+)_a(?P<min_area_m2>[-\d.e+]+)"
                    r"_s(?P<max_slope_deg>[-\d.e+]+)_w(?P<water_buffer_m>[-\d.e+]+)\.tif$")  # workflow._tag
LAYER_COLUMNS = ("hit_pct", "false_alarm_pct", "TSS", "precision", "IoU", "F1", "features_hit_pct",
                 "coverage_pct", "observed_m2", "flood_in_observed_m2")  # per-layer output columns


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def discover_maps(paths):
    """Flood maps to score.

    Parameters
    ----------
    paths : list of str
        Sweep output folders (their ``maps/flood_*.tif`` are used; without a
        ``maps`` folder, the ``flood_*.tif`` files in the folder itself),
        folders of maps, or individual map files.

    Returns
    -------
    list of (str, pathlib.Path)
        ``(run name, map path)``, sorted.
    """
    found = []  # (run, path)
    for p in map(Path, paths):
        if p.is_file():  # explicit map
            found.append((p.parent.name, p))
            continue
        if not p.is_dir():
            raise FileNotFoundError(f"results folder or map not found: {p}")
        folder = p / "maps" if (p / "maps").is_dir() else p  # sweep folder or folder of maps
        maps = sorted(folder.glob("flood_*.tif"))  # per-combination maps
        if not maps:
            raise FileNotFoundError(f"no flood_*.tif maps in {folder}; run the sweep with outputs.write_maps: all")
        found += [(p.name, m) for m in maps]
    return found


def parse_tag(path):
    """Sweep parameters encoded in a map file name, e.g. ``flood_r5_k1.2_a50_s5_w4.tif`` (or {})."""
    m = TAG_RE.search(Path(path).name)  # workflow._tag pattern
    return {k: float(v) for k, v in m.groupdict().items()} if m else {}


def load_sweep_table(run_dir):
    """Rows of ``sweep_results.csv`` keyed by map tag (empty if the table is absent)."""
    table = Path(run_dir) / "sweep_results.csv"  # written by the workflow
    if not table.exists():
        return {}
    out = {}  # tag -> row
    with open(table, newline="") as fh:
        for row in csv.DictReader(fh):
            try:  # rebuild the file-name tag from the parameters
                out[workflow._tag({k: float(row[k]) for k in workflow.SWEEP_KEYS})] = row
            except (KeyError, ValueError):  # foreign or damaged table
                return {}
    return out


# --------------------------------------------------------------------------
# Observations on the map grid
# --------------------------------------------------------------------------
class Observations:
    """All layers burned onto the evaluation window of one map grid.

    Parameters
    ----------
    layers : list of vector.Layer
        Observed-flooding layers.
    header : Raster
        Header of a flood map (grid definition).
    area : {"bbox", "buffer", "scene"}
        Evaluation area: the bounding box of all features plus ``buffer_m``,
        only pixels within ``buffer_m`` of a feature, or the whole map.
    buffer_m : float
        Margin around the features (m).
    point_buffer_m : float
        Disc radius for point features (m).

    Attributes
    ----------
    window : tuple of int
        ``(row0, row1, col0, col1)`` read from each map.
    area : numpy.ndarray of bool
        Evaluation area inside the window.
    masks : dict
        Layer name -> bool mask of its features in the window.
    union : numpy.ndarray of bool
        Any layer.
    features : dict
        Layer name -> ``(feature_ids, flat_index)`` in the window.
    """

    def __init__(self, layers, header, area="bbox", buffer_m=100.0, point_buffer_m=10.0):
        if area not in AREAS:
            raise ValueError(f"area must be one of {AREAS}")
        self.epsg = vector.grid_epsg(header.crs)  # map CRS
        transform, (h, w) = header.transform, header.shape  # full map grid
        self.pixel_area = abs(transform[1] * transform[5])  # m^2 per pixel
        pad = int(math.ceil(buffer_m / abs(transform[1])))  # buffer in pixels
        if area == "scene":  # whole map
            r0, r1, c0, c1 = 0, h, 0, w
        else:  # bounding box of every vertex of every layer, plus the buffer
            pts = [vector._to_pixels(vector.to_grid_crs(xy, ly.crs, self.epsg), transform)
                   for ly in layers for f in ly.features for xy in (f if ly.kind == "polygon" else [f])]  # vertices
            if not pts:
                raise ValueError("the shapefiles contain no features")
            pts = np.vstack(pts)  # (col, row) of all vertices
            pad_pts = pad + int(math.ceil(point_buffer_m / abs(transform[1])))  # points grow by their disc
            r0, r1 = max(0, math.floor(pts[:, 1].min()) - pad_pts), min(h, math.ceil(pts[:, 1].max()) + pad_pts + 1)
            c0, c1 = max(0, math.floor(pts[:, 0].min()) - pad_pts), min(w, math.ceil(pts[:, 0].max()) + pad_pts + 1)
            if r1 <= r0 or c1 <= c0:
                raise ValueError("none of the shapefile features overlap the flood maps; check their CRS")
        self.window = (r0, r1, c0, c1)  # read window
        x0, dx, rx, y0, ry, dy = transform  # window transform
        self.transform = (x0 + c0 * dx, dx, rx, y0 + r0 * dy, ry, dy)
        self.shape = (r1 - r0, c1 - c0)  # window size
        self.crs = header.crs  # for writing the inspection rasters
        self.masks, self.features, self.info = {}, {}, {}  # per layer
        for ly in layers:  # burn every layer
            fid, idx, info = vector.rasterize(ly, self.transform, self.shape, self.epsg, point_buffer_m)
            mask = np.zeros(self.shape, bool)
            mask.flat[idx] = True
            self.masks[ly.name], self.features[ly.name], self.info[ly.name] = mask, (fid, idx), info
        self.union = np.logical_or.reduce(list(self.masks.values())) if self.masks else np.zeros(self.shape, bool)
        if area == "buffer":  # pixels near any observation
            dist = ndimage.distance_transform_edt(~self.union, sampling=(abs(dy), abs(dx)))  # metres to a feature
            self.area = dist <= buffer_m
        else:  # the whole window
            self.area = np.ones(self.shape, bool)

    def describe(self):
        """Log what was burned and the evaluation area."""
        for name, mask in self.masks.items():
            i = self.info[name]
            LOG.info("%s: %d feature(s), %.0f m2 on the grid%s%s", name, i["n_features"],
                     np.count_nonzero(mask) * self.pixel_area,
                     f", {i['n_outside']} outside the maps" if i["n_outside"] else "",
                     f", {i['n_tiny']} smaller than a pixel (burned at their vertices)" if i["n_tiny"] else "")
        LOG.info("evaluation area: %.3f km2 (%d x %d px window), of which %.3f km2 observed flooding",
                 np.count_nonzero(self.area) * self.pixel_area / 1e6, *self.shape,
                 np.count_nonzero(self.union & self.area) * self.pixel_area / 1e6)

    def write(self, out_dir):
        """Write the burned layers and the evaluation area as GeoTIFFs (for checking in a GIS)."""
        code = np.zeros(self.shape, np.uint8)  # 0 outside the evaluation area
        code[self.area] = 1  # background
        for i, mask in enumerate(self.masks.values(), start=2):  # 2, 3, ...: layers (later ones on top)
            code[mask & self.area] = i
        raster.write_raster(Path(out_dir) / "observations.tif",
                            raster.Raster(code, self.transform, self.crs, None))
        return {name: i for i, name in enumerate(self.masks, start=2)}  # legend


def _pct(num, den):
    """Percentage, NaN for an empty denominator."""
    return float(100.0 * num / den) if den > 0 else float("nan")


def _scores(flood, valid, inside, background, fid, idx, n_features, feature_min_pct, pixel_area):
    """Metrics of one map against one set of features (see the module docstring)."""
    obs = inside & valid  # evaluated observed pixels
    bg = background & valid  # evaluated background pixels
    tp = int(np.count_nonzero(flood & obs))
    fn = int(np.count_nonzero(obs)) - tp
    fp = int(np.count_nonzero(flood & bg))
    tn = int(np.count_nonzero(bg)) - fp
    hit, fa = _pct(tp, tp + fn), _pct(fp, fp + tn)  # recall and false-alarm rate
    out = dict(hit_pct=hit, false_alarm_pct=fa, TSS=hit - fa, precision=_pct(tp, tp + fp),
               IoU=_pct(tp, tp + fn + fp), F1=_pct(2 * tp, 2 * tp + fn + fp),
               coverage_pct=_pct(tp + fn, np.count_nonzero(inside)),
               observed_m2=(tp + fn) * pixel_area, flood_in_observed_m2=tp * pixel_area)
    if fid is not None:  # per-feature detection
        v = valid.ravel()[idx]  # evaluated pixels of each feature
        f = flood.ravel()[idx] & v  # flooded ones
        n_valid = np.bincount(fid, weights=v.astype(float), minlength=n_features)  # evaluated pixels per feature
        n_flood = np.bincount(fid, weights=f.astype(float), minlength=n_features)  # flooded pixels per feature
        seen = n_valid > 0  # features the map could see
        hit_f = seen & (n_flood > 0) & (100.0 * n_flood > feature_min_pct * np.maximum(n_valid, 1))
        out["features_hit_pct"] = _pct(np.count_nonzero(hit_f), np.count_nonzero(seen))
    return out


def puddle_stats(flood, water, observed, land, pixel_area):
    """Isolated flood patches: connected to neither an observation nor permanent water.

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
        m^2 per pixel.

    Returns
    -------
    dict
        ``puddles``, ``puddles_per_km2`` and ``puddle_area_pct``.
    """
    eight = np.ones((3, 3), bool)  # 8-connectivity, as in the sweep
    labels, n = ndimage.label(flood, structure=eight)  # flood patches
    anchor = ndimage.binary_dilation(observed | water, structure=eight)  # touching an observation or water
    attached = np.unique(labels[anchor & flood])  # patches connected to them
    attached = attached[attached > 0]
    sizes = np.bincount(labels.ravel(), minlength=n + 1)  # pixels per patch
    puddle_px = int(sizes[1:].sum() - sizes[attached].sum())  # pixels of isolated patches
    land_px = int(np.count_nonzero(land))
    km2 = land_px * pixel_area / 1e6
    return dict(puddles=int(n - attached.size), puddles_per_km2=(n - attached.size) / km2 if km2 > 0 else float("nan"),
                puddle_area_pct=_pct(puddle_px, land_px))


def score_map(window_data, obs, feature_min_pct=0.0):
    """Score one flood-map window against every layer and their union.

    Parameters
    ----------
    window_data : numpy.ndarray of uint8
        Flood-map codes on ``obs.window`` (1 = flood, 255 = masked).
    obs : Observations
        Burned layers.
    feature_min_pct : float, default 0
        A feature counts as detected when more than this share of its area
        is flood (0 = any flood pixel).

    Returns
    -------
    dict
        ``puddles*`` (see :func:`puddle_stats`), ``<layer>_<metric>``,
        ``all_<metric>`` and ``mean_<metric>`` columns.
    """
    valid = (window_data != ndfi.MASKED) & obs.area  # evaluated pixels
    flood = window_data == ndfi.FLOOD  # mapped flood
    water = window_data == ndfi.PERMANENT_WATER  # never flood, not land
    background = obs.area & ~obs.union & ~water  # land outside every observation
    row = puddle_stats(flood & valid, water, obs.union & obs.area, valid & background, obs.pixel_area)
    per_layer = []  # per-layer scores for the mean
    for name, mask in obs.masks.items():
        fid, idx = obs.features[name]
        s = _scores(flood, valid, mask & obs.area, background, fid, idx, obs.info[name]["n_features"],
                    feature_min_pct, obs.pixel_area)
        per_layer.append(s)
        row.update({f"{name}_{k}": v for k, v in s.items()})
    fid_all = np.concatenate([obs.features[n][0] + sum(obs.info[m]["n_features"] for m in list(obs.masks)[:i])
                              for i, n in enumerate(obs.masks)])  # feature ids unique across layers
    idx_all = np.concatenate([obs.features[n][1] for n in obs.masks])
    n_all = sum(i["n_features"] for i in obs.info.values())
    s = _scores(flood, valid, obs.union & obs.area, background, fid_all, idx_all, n_all, feature_min_pct,
                obs.pixel_area)
    row.update({f"all_{k}": v for k, v in s.items()})
    for k in ("hit_pct", "false_alarm_pct") + METRICS:  # equal-weight combination of the layers
        vals = [p[k] for p in per_layer]
        row[f"mean_{k}"] = float(np.mean(vals)) if vals else float("nan")
    return row


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------
def rank(rows, column, top, tiebreak=None):
    """The ``top`` rows with the highest ``column`` (NaN last).

    Ties are broken by the lower false-alarm rate (``tiebreak`` column),
    then by file name, so the order is reproducible.
    """
    def key(r):
        v = r.get(column, float("nan"))
        fa = r.get(tiebreak, float("nan")) if tiebreak else 0.0
        return (np.isnan(v), -v if not np.isnan(v) else 0.0, fa if not np.isnan(fa) else np.inf, r["map"])
    return sorted(rows, key=key)[:top]


def pareto_front(rows, column, cost="puddles_per_km2"):
    """Rows not dominated in (high ``column``, low ``cost``), sorted by increasing cost.

    A row is on the front when no other row has both a higher (or equal)
    ``column`` and a lower (or equal) ``cost``, with at least one strictly
    better. Rows with NaN in either value are left out.
    """
    ok = [r for r in rows if not (np.isnan(r.get(column, np.nan)) or np.isnan(r.get(cost, np.nan)))]
    front, best = [], -np.inf
    for r in sorted(ok, key=lambda r: (r[cost], -r[column], r["map"])):  # cheapest first, best first on ties
        if r[column] > best:  # better than everything with fewer puddles
            front.append(r)
            best = r[column]
    return front


def _fmt(v):
    """Compact number for the console tables."""
    if isinstance(v, float):
        return "nan" if np.isnan(v) else f"{v:.4g}"
    return str(v)


def _log_table(title, rows, columns, strip=""):
    """Log a ranking as an aligned text table (``strip`` is removed from the column names)."""
    header = ["#"] + [c[len(strip):] if strip and c.startswith(strip) else c for c in columns]
    body = [[str(i)] + [_fmt(r.get(c, "")) for c in columns] for i, r in enumerate(rows, start=1)]
    widths = [max(len(x) for x in col) for col in zip(header, *body)]
    LOG.info(title)
    for line in [header] + body:
        LOG.info("  " + "  ".join(x.rjust(w) for x, w in zip(line, widths)))


def _write_csv(path, rows, columns):
    """Write selected columns of rows (with a rank column) to CSV."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank"] + list(columns))
        for i, r in enumerate(rows, start=1):
            w.writerow([i] + [r.get(c, "") for c in columns])


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def compare(results, shapefiles, *, names=None, out_dir=None, top=20, rank_by="TSS", combine="union", area="bbox",
            buffer_m=100.0, point_buffer_m=10.0, feature_min_pct=0.0, shapefile_epsg=None, jobs=4,
            puddle_weight=0.0, max_puddles_per_km2=None):
    """Score every flood map against each shapefile and their union; write rankings.

    Parameters
    ----------
    results : list of str
        Sweep output folders, folders of maps or map files (see
        :func:`discover_maps`).
    shapefiles : list of str
        ``.shp`` files (or folders holding one).
    names : list of str, optional
        Layer names (default: shapefile stems).
    out_dir : str, optional
        Output folder (default: ``<results>/overlap`` for a single results
        folder, otherwise required).
    top : int, default 20
        Rows per ranking.
    rank_by : str, default "TSS"
        One of :data:`METRICS`.
    combine : {"union", "mean"}, default "union"
        Joint ranking on the union of the layers or the mean of their scores.
    area : {"bbox", "buffer", "scene"}, default "bbox"
        Evaluation area (see :class:`Observations`).
    buffer_m : float, default 100
        Margin around the observations for ``bbox`` / ``buffer``.
    point_buffer_m : float, default 10
        Disc radius for point features.
    feature_min_pct : float, default 0
        Detection threshold for ``features_hit_pct``.
    shapefile_epsg : int, optional
        Override the CRS of every shapefile (when a ``.prj`` is missing).
    jobs : int, default 4
        Maps read in parallel.
    puddle_weight : float, default 0
        Rank by ``<metric> - puddle_weight * puddles_per_km2`` (0: metric
        only).
    max_puddles_per_km2 : float, optional
        Leave maps with a higher isolated-puddle density out of the rankings.

    Returns
    -------
    dict
        Settings, layer statistics, output paths and the top rows of every
        ranking (also written to ``overlap_summary.json``).
    """
    t0 = time.time()  # run timer
    if rank_by not in METRICS:
        raise ValueError(f"rank_by must be one of {METRICS}")
    if combine not in COMBINES:
        raise ValueError(f"combine must be one of {COMBINES}")
    results = [str(r) for r in ([results] if isinstance(results, (str, Path)) else results)]
    if out_dir is None:  # default next to the sweep
        if len(results) != 1 or not Path(results[0]).is_dir():
            raise ValueError("set out_dir when comparing several results folders or single maps")
        out_dir = Path(results[0]) / "overlap"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out_dir / "overlap.log", mode="w", encoding="utf-8")  # run log
    handler.setFormatter(workflow._formatter())
    if workflow.PACKAGE_LOGGER.level == logging.NOTSET:  # library use without console set-up
        workflow.PACKAGE_LOGGER.setLevel(logging.INFO)
    workflow.PACKAGE_LOGGER.addHandler(handler)
    try:
        layers = [vector.read_shapefile(p, n) for p, n in zip(shapefiles, names or [None] * len(shapefiles))]
        if len({ly.name for ly in layers}) != len(layers):
            raise ValueError("layer names must be unique; pass names=")
        for ly in layers:
            if shapefile_epsg is not None:  # user override
                ly.crs = vector.crs_from_epsg(shapefile_epsg)
            elif ly.crs["kind"] == "unknown":
                raise ValueError(f"{ly.path} has no .prj file; set shapefile_epsg (--shapefile-epsg)")
            LOG.info("layer %s: %d %s feature(s), CRS %s (%s)", ly.name, len(ly.features), ly.kind,
                     ly.crs["kind"], ly.path)
        maps = discover_maps(results)  # (run, path)
        LOG.info("scoring %d flood map(s) from %d source(s); evaluation area %s (buffer %g m); ranking by %s",
                 len(maps), len(results), area, buffer_m, rank_by)
        tables = {}  # run folder -> sweep_results rows by tag
        for r in results:
            if Path(r).is_dir():
                tables[Path(r).name] = load_sweep_table(r)
        observations, lock = {}, threading.Lock()  # grid key -> Observations

        def grid_obs(path):
            """Observations for the grid of one map (built once per grid)."""
            h = raster.read_header(path)
            key = (tuple(h.transform), tuple(h.shape), vector.grid_epsg(h.crs))
            with lock:
                return _cached(key, h, path)

        def _cached(key, h, path):
            """Build the observations of a new grid (caller holds the lock)."""
            if key not in observations:
                observations[key] = Observations(layers, h, area, buffer_m, point_buffer_m)
                if len(observations) == 1:
                    observations[key].describe()
                    legend = observations[key].write(out_dir)
                    LOG.info("wrote observations.tif (0 outside the evaluation area, 1 background, %s)",
                             ", ".join(f"{v} {k}" for k, v in legend.items()))
                else:
                    LOG.warning("%s is on a different grid; observations burned again for it", path)
            return observations[key]

        def score(item):
            """Read one map window and score it."""
            run, path = item
            obs = grid_obs(path)
            r0, r1, c0, c1 = obs.window
            data = raster.read_window(path, r0, r1, c0, c1).data
            params = parse_tag(path)
            row = dict(run=run, map_file=Path(path).name, map=str(path), tag=workflow._tag(params) if params else Path(path).stem, **params)
            extra = tables.get(run, {}).get(row["tag"])  # scene-wide values from the sweep table
            if extra:
                row["threshold"] = float(extra["threshold"])
                row["scene_flood_area_m2"] = float(extra["flood_area_m2"])
            row.update(score_map(data, obs, feature_min_pct))
            return row

        grid_obs(maps[0][1])  # build (and log) the observations before going parallel
        rows, t_read = [], time.time()
        with ThreadPoolExecutor(max(1, int(jobs))) as pool:  # zlib decoding releases the GIL
            for i, row in enumerate(pool.map(score, maps), start=1):
                rows.append(row)
                if i % 200 == 0 or i == len(maps):
                    LOG.info("scored %d/%d maps (%.1f s)", i, len(maps), time.time() - t_read)

        # tables ------------------------------------------------------------------
        params = [k for k in workflow.SWEEP_KEYS if any(k in r for r in rows)]  # parameter columns
        lead = ["run"] * (len(results) > 1) + params + [c for c in ("threshold", "scene_flood_area_m2")
                                                        if any(c in r for r in rows)]
        layer_names = [ly.name for ly in layers]
        all_cols = ["map_file"] + lead + ["puddles", "puddles_per_km2", "puddle_area_pct"] + \
            [f"{p}_{c}" for p in layer_names + ["all"] for c in LAYER_COLUMNS] + \
            [f"mean_{c}" for c in ("hit_pct", "false_alarm_pct") + METRICS] + ["map"]
        full = out_dir / "overlap_all.csv"
        with open(full, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=all_cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        summary = dict(settings=dict(results=results, shapefiles=[ly.path for ly in layers], names=layer_names,
                                     top=top, rank_by=rank_by, combine=combine, area=area, buffer_m=buffer_m,
                                     point_buffer_m=point_buffer_m, feature_min_pct=feature_min_pct,
                                     puddle_weight=puddle_weight, max_puddles_per_km2=max_puddles_per_km2),
                       n_maps=len(rows), outputs={"overlap_all": str(full), "observations": str(out_dir / "observations.tif")},
                       rankings={})
        dens = np.array([r["puddles_per_km2"] for r in rows], float)
        LOG.info("isolated puddles per km2 of land across the maps: min %.3g, median %.3g, max %.3g%s",
                 np.nanmin(dens), np.nanmedian(dens), np.nanmax(dens),
                 "" if puddle_weight else " (set --puddle-weight or --max-puddles-per-km2 to use them in the ranking; "
                                          "see front_*.csv for the trade-off)")
        candidates = rows  # maps allowed in the rankings
        if max_puddles_per_km2 is not None:
            candidates = [r for r in rows if r["puddles_per_km2"] <= max_puddles_per_km2]
            LOG.info("%d of %d maps have at most %g isolated puddles per km2 and are ranked", len(candidates),
                     len(rows), max_puddles_per_km2)
            if not candidates:
                LOG.warning("no map meets --max-puddles-per-km2 %g; nothing to rank", max_puddles_per_km2)
        if puddle_weight:
            LOG.info("ranking score = %s - %g x puddles_per_km2", rank_by, puddle_weight)
        show = ["hit_pct", "false_alarm_pct", "TSS", "precision", "features_hit_pct"]  # console columns
        p_all = "all" if combine == "union" else "mean"  # joint-ranking column prefix
        for prefix in layer_names + ["combined"]:
            p = p_all if prefix == "combined" else prefix  # column prefix of this ranking
            score_col = f"{p}_{rank_by}"  # what the ranking sorts by
            if puddle_weight:  # penalized score
                score_col = f"score_{prefix}"
                for r in rows:
                    r[score_col] = r[f"{p}_{rank_by}"] - puddle_weight * r["puddles_per_km2"]
            cols = lead + [f"{p}_{c}" for c in show] + ["puddles_per_km2"] + [score_col] * bool(puddle_weight)
            if prefix == "combined":  # how each layer fares under the joint choice
                cols += [f"{n}_{c}" for n in layer_names for c in dict.fromkeys(("hit_pct", rank_by))]
                title = (f"top {top} for all layers together "
                         f"({'union' if p == 'all' else 'mean of the layers'}) by {rank_by}")
            else:
                title = f"top {top} for {prefix} by {rank_by}"
            best = rank(candidates, score_col, top, f"{p}_false_alarm_pct")  # the ranking
            out_cols = ["map_file"] + cols + [f"{p}_{c}" for c in ("IoU", "F1", "coverage_pct") if f"{p}_{c}" in all_cols] + ["map"]
            path = out_dir / f"top_{prefix}.csv"
            _write_csv(path, best, out_cols)
            summary["outputs"][f"top_{prefix}"] = str(path)
            summary["rankings"][prefix] = [{c: r.get(c) for c in out_cols} for r in best]
            fixed = {c for c in params if len({r.get(c) for r in rows}) == 1}  # not swept: hide on the console
            _log_table(title + (f" - {puddle_weight:g} x puddles_per_km2" if puddle_weight else ""), best,
                       [c for c in cols if c not in fixed | {"run", "scene_flood_area_m2"}] + ["map_file"], strip=f"{p}_")
            front = pareto_front(rows, f"{p}_{rank_by}")  # trade-off without a weight
            front_cols = ["map_file"] + lead + ["puddles", "puddles_per_km2", "puddle_area_pct", f"{p}_{rank_by}",
                                 f"{p}_hit_pct", f"{p}_false_alarm_pct", "map"]
            fpath = out_dir / f"front_{prefix}.csv"
            _write_csv(fpath, front, list(dict.fromkeys(front_cols)))
            summary["outputs"][f"front_{prefix}"] = str(fpath)
            LOG.info("trade-off for %s: %d map(s) on the front of %s vs isolated puddles, from %s %.3g at %.3g "
                     "puddles/km2 to %s %.3g at %.3g puddles/km2", prefix, len(front), rank_by,
                     rank_by, front[0][f"{p}_{rank_by}"] if front else float("nan"),
                     front[0]["puddles_per_km2"] if front else float("nan"),
                     rank_by, front[-1][f"{p}_{rank_by}"] if front else float("nan"),
                     front[-1]["puddles_per_km2"] if front else float("nan"))
        summary["runtime_s"] = round(time.time() - t0, 1)
        (out_dir / "overlap_summary.json").write_text(json.dumps(summary, indent=2, default=str))
        for name, path in summary["outputs"].items():
            LOG.info("output %-16s %s", name, path)
        return summary
    except Exception:
        LOG.exception("overlap comparison failed")
        raise
    finally:
        workflow.PACKAGE_LOGGER.removeHandler(handler)
        handler.close()


def main(argv=None):
    """Command-line entry point."""
    ap = argparse.ArgumentParser(
        description="Rank swept flood maps by their overlap with observed-flooding shapefiles",
        epilog="example: python -m capella_flood.overlap results/event1 "
               "--shapefiles data/road_flooding data/yard_flooding --top 20")
    ap.add_argument("results", nargs="+", help="sweep output folder(s) (with maps/), folders of maps or map files")
    ap.add_argument("-s", "--shapefiles", nargs="+", required=True, help=".shp files or folders holding one")
    ap.add_argument("--names", nargs="+", help="layer names (default: shapefile names)")
    ap.add_argument("-n", "--top", type=int, default=20, help="rows per ranking (default 20)")
    ap.add_argument("--rank-by", choices=METRICS, default="TSS", help="ranking metric (default TSS)")
    ap.add_argument("--combine", choices=COMBINES, default="union",
                    help="joint ranking on the union of the layers or the mean of their scores (default union)")
    ap.add_argument("--area", choices=AREAS, default="bbox",
                    help="evaluation area: features' bounding box + buffer, pixels within buffer of a feature, "
                         "or the whole map (default bbox)")
    ap.add_argument("--buffer-m", type=float, default=100.0, help="margin around the features in m (default 100)")
    ap.add_argument("--point-buffer-m", type=float, default=10.0, help="disc radius for point features in m")
    ap.add_argument("--feature-min-pct", type=float, default=0.0,
                    help="a feature is 'hit' when more than this %% of it is flood (default 0: any pixel)")
    ap.add_argument("--shapefile-epsg", type=int, help="CRS of the shapefiles when a .prj is missing")
    ap.add_argument("--puddle-weight", type=float, default=0.0,
                    help="rank by metric - W x isolated puddles per km2 of land (default 0: off)")
    ap.add_argument("--max-puddles-per-km2", type=float,
                    help="leave out maps with more isolated puddles per km2 of land than this")
    ap.add_argument("-o", "--out", help="output folder (default <results>/overlap)")
    ap.add_argument("-j", "--jobs", type=int, default=4, help="maps read in parallel (default 4)")
    ap.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    a = ap.parse_args(argv)
    if a.names and len(a.names) != len(a.shapefiles):
        ap.error("--names needs one name per shapefile")
    workflow.configure_console_logging(a.verbose)
    compare(a.results, a.shapefiles, names=a.names, out_dir=a.out, top=a.top, rank_by=a.rank_by, combine=a.combine,
            area=a.area, buffer_m=a.buffer_m, point_buffer_m=a.point_buffer_m, feature_min_pct=a.feature_min_pct,
            shapefile_epsg=a.shapefile_epsg, jobs=a.jobs,
            puddle_weight=a.puddle_weight, max_puddles_per_km2=a.max_puddles_per_km2)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
