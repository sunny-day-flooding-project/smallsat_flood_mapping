r"""Stage 2: score and rank the flood maps against observed flooding.

Where this fits
---------------
Stage 1 (``stage1_map_flooding`` with ``outputs.write_maps: all``)
writes one flood map per parameter combination. This program scores every
map against one or more shapefiles of observed flooding (for example
reported road flooding and yard flooding), separately for each shapefile
and for all of them together, and lists the best ``top`` combinations of
each ranking::

    python -m capella_flood.stage2_score_maps results/event1 \
        --shapefiles data/road_flooding data/yard_flooding --top 20

Its ``overlap_all.csv`` and ``overlap_summary.json`` are the input of the
stage 3 programs. The scoring itself lives in
:mod:`capella_flood.core.observation_scoring`; this file reads the maps,
writes the tables and provides the command line.

Observations of this kind are *presence-only*: a polygon says "flooding
was seen here", but the absence of a polygon does not prove the ground was
dry. Scores therefore compare how much of the observed area each map flags
(``hit_pct``) with how much of the surrounding, unobserved area it flags
(``false_alarm_pct``). A map that flags everything has a high hit rate and
an equally high false-alarm rate, so it does not rank well.

Metrics (all in percent; the evaluation area is set with ``--area``)
--------------------------------------------------------------------
Within the evaluation area, on pixels the map did not mask (code 255):

* TP: flood pixels inside the layer's features; FN: other pixels inside
  them (including permanent water, which a map can never call flood)
* FP: flood pixels on land outside *all* layers' features; TN: other land
  pixels outside them. Permanent water (code 2) is not land and is left
  out, so a scene with a lot of open water does not dilute the
  false-alarm rate. Pixels inside another layer's features count for
  neither.

``hit_pct = TP / (TP + FN)``
    Share of the observed area mapped as flood (recall, "Agr" in Hamidi
    et al. 2023).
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

Weighting false alarms
----------------------
TSS weighs one point of hit rate against one point of false-alarm rate.
``false_alarm_weight`` *W* ranks by ``score = hit_pct - W *
false_alarm_pct`` instead (*W* = 1 is TSS). It penalizes every flood pixel
on unobserved land, speckle and large over-flooded areas alike, so it
always prefers the cleaner of two maps with the same hit rate. *W* > 1
favors conservative maps.

``front_<ranking>.csv`` shows the whole trade-off without choosing *W*:
the maps on the Pareto front of high hit rate vs low false-alarm rate (no
other map has both a higher hit rate and a lower false-alarm rate), from
the most conservative to the most liberal. Maps on the upper convex hull
of that front are the only ones any *W* can select; ``weight_min`` /
``weight_max`` give the range of *W* for which each one ranks first.

Isolated puddles (information only)
-----------------------------------
A *puddle* is a connected patch of flood pixels (8-connected) that touches
neither an observed feature of any layer nor permanent water:
``puddles``, ``puddles_per_km2`` (per km2 of evaluated land outside the
observations) and ``puddle_area_pct``. They describe speckle noise but are
**not used for ranking**: when a map floods large areas, the specks merge
into regions that reach the water, so the count *falls* as the map gets
worse. Any connectivity measure has this problem; the false-alarm rate
does not.

"Together" is the union of all layers (column prefix ``all_``) and, as an
alternative that weights every layer equally whatever its area, the mean
of the per-layer metric (prefix ``mean_``); ``--combine`` picks which one
ranks the combined table.

References
----------
.. [1] Allouche, O., Tsoar, A., Kadmon, R. (2006). Assessing the accuracy
       of species distribution models: prevalence, kappa and the true
       skill statistic (TSS). J. Appl. Ecol. 43(6), 1223-1232.
       doi:10.1111/j.1365-2664.2006.01214.x
.. [2] Youden, W. J. (1950). Index for rating diagnostic tests. Cancer
       3(1), 32-35
.. [3] Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani,
       H. (2023). Fast flood extent monitoring with SAR change detection
       using Google Earth Engine. IEEE Trans. Geosci. Remote Sens. 61,
       4201419. doi:10.1109/TGRS.2023.3240097 (eqs. 6-7)
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Command-line interface.
import argparse
# Result tables.
import csv
# Summary output.
import json
# Progress messages.
import logging
# Guard the per-grid cache shared by the worker threads.
import threading
# Run timing.
import time
# Read maps in parallel.
from concurrent.futures import ThreadPoolExecutor
# Filesystem paths.
from pathlib import Path

# Array math.
import numpy as np

# Building blocks used here (see capella_flood/core).
from .core import (geotiff_io, observation_scoring, run_logging, shapefile_io,
                   sweep_parameters)


# Explicit logger name: __name__ is "__main__" under "python -m".
LOG = logging.getLogger("capella_flood.stage2_score_maps")


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def find_flood_maps(paths):
    """List the flood maps to score.

    Parameters
    ----------
    paths : list of str
        Sweep output folders (their ``maps/flood_*.tif`` are used; without
        a ``maps`` folder, the ``flood_*.tif`` files in the folder
        itself), folders of maps, or individual map files.

    Returns
    -------
    list of (str, pathlib.Path)
        ``(run name, map path)``, sorted within each folder.

    Raises
    ------
    FileNotFoundError
        If a path does not exist or a folder holds no maps.
    """
    found = []
    for p in map(Path, paths):
        # An explicit map file; its folder name is the run name.
        if p.is_file():
            found.append((p.parent.name, p))
            continue
        if not p.is_dir():
            raise FileNotFoundError(f"results folder or map not found: {p}")
        # A sweep folder (with maps/) or a folder of maps.
        folder = p / "maps" if (p / "maps").is_dir() else p
        maps = sorted(folder.glob("flood_*.tif"))
        if not maps:
            raise FileNotFoundError(
                f"no flood_*.tif maps in {folder}; run the sweep with "
                "outputs.write_maps: all")
        found += [(p.name, m) for m in maps]
    return found


def load_sweep_rows_by_tag(run_dir):
    """Load ``sweep_results.csv`` keyed by combination tag.

    Parameters
    ----------
    run_dir : str or pathlib.Path
        Sweep output folder.

    Returns
    -------
    dict
        Tag -> row (strings), or an empty dict if the table is absent,
        foreign or damaged.
    """
    # Written by stage 1.
    table = Path(run_dir) / "sweep_results.csv"
    if not table.exists():
        return {}
    out = {}
    with open(table, newline="") as fh:
        for row in csv.DictReader(fh):
            # Rebuild the file-name tag from the row's parameters.
            try:
                params = {
                    k: float(row[k]) for k in sweep_parameters.SWEEP_KEYS
                }
                out[sweep_parameters.combination_tag(params)] = row
            except (KeyError, ValueError):
                return {}
    return out


def _format_cell(v):
    """Format one value for the console tables.

    Parameters
    ----------
    v : object
        Cell value.

    Returns
    -------
    str
        Compact text (4 significant digits for floats).
    """
    if isinstance(v, float):
        return "nan" if np.isnan(v) else f"{v:.4g}"
    return str(v)


def _log_table(title, rows, columns, strip=""):
    """Log a ranking as an aligned text table.

    Parameters
    ----------
    title : str
        Line logged above the table.
    rows : list of dict
        Ranked rows.
    columns : list of str
        Columns shown.
    strip : str, optional
        Prefix removed from the column names in the header.
    """
    header = ["#"] + [c[len(strip):] if strip and c.startswith(strip) else c
                      for c in columns]
    body = [[str(i)] + [_format_cell(r.get(c, "")) for c in columns]
            for i, r in enumerate(rows, start=1)]
    # Width of each column = its longest cell.
    widths = [max(len(x) for x in col) for col in zip(header, *body)]
    LOG.info(title)
    for line in [header] + body:
        LOG.info("  " + "  ".join(x.rjust(w) for x, w in zip(line, widths)))


def _write_ranked_csv(path, rows, columns):
    """Write selected columns of ranked rows, with a rank column, to CSV.

    Parameters
    ----------
    path : str or pathlib.Path
        Output file.
    rows : list of dict
        Ranked rows.
    columns : list of str
        Columns written after ``rank``.
    """
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank"] + list(columns))
        for i, r in enumerate(rows, start=1):
            w.writerow([i] + [r.get(c, "") for c in columns])


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def score_and_rank_maps(results, shapefiles, *, names=None, out_dir=None,
                        top=20, rank_by="TSS", combine="union", area="bbox",
                        buffer_m=100.0, point_buffer_m=10.0,
                        feature_min_pct=0.0, shapefile_epsg=None, jobs=4,
                        false_alarm_weight=1.0, include_unlisted=False):
    """Score every flood map against each shapefile; write the rankings.

    Parameters
    ----------
    results : list of str
        Sweep output folders, folders of maps or map files (see
        :func:`find_flood_maps`).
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
        One of :data:`observation_scoring.METRICS`.
    combine : {"union", "mean"}, default "union"
        Joint ranking on the union of the layers or the mean of their
        scores.
    area : {"bbox", "buffer", "scene"}, default "bbox"
        Evaluation area (see :class:`observation_scoring.Observations`).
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
    false_alarm_weight : float, default 1
        Rank by ``hit_pct - W * false_alarm_pct`` (1 = TSS); needs
        ``rank_by="TSS"``.
    include_unlisted : bool, default False
        Also score maps that are missing from their folder's
        ``sweep_results.csv`` (normally left-overs of an earlier run).

    Returns
    -------
    dict
        Settings, layer statistics, output paths and the top rows of every
        ranking (also written to ``overlap_summary.json``).

    Raises
    ------
    ValueError
        For invalid options, missing CRSs or when no map is left to score.
    """
    t0 = time.time()
    # Validate the options.
    if rank_by not in observation_scoring.METRICS:
        raise ValueError(
            f"rank_by must be one of {observation_scoring.METRICS}"
        )
    if combine not in observation_scoring.COMBINES:
        raise ValueError(
            f"combine must be one of {observation_scoring.COMBINES}"
        )
    if false_alarm_weight != 1 and rank_by != "TSS":
        raise ValueError(
            "false_alarm_weight modifies TSS; use it with rank_by='TSS'")
    if false_alarm_weight < 0:
        raise ValueError("false_alarm_weight must be >= 0")
    # Accept a single path as well as a list.
    if isinstance(results, (str, Path)):
        results = [results]
    results = [str(r) for r in results]
    # Default output folder next to a single sweep.
    if out_dir is None:
        if len(results) != 1 or not Path(results[0]).is_dir():
            raise ValueError("set out_dir when comparing several results "
                             "folders or single maps")
        out_dir = Path(results[0]) / "overlap"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Run log.
    handler = run_logging.attach_log_file(out_dir / "overlap.log")
    try:
        # Read the shapefiles (names default to the file stems).
        layers = [shapefile_io.read_shapefile(p, n) for p, n in
                  zip(shapefiles, names or [None] * len(shapefiles))]
        if len({ly.name for ly in layers}) != len(layers):
            raise ValueError("layer names must be unique; pass names=")
        for ly in layers:
            if shapefile_epsg is not None:
                # User override of the CRS.
                ly.crs = shapefile_io.crs_from_epsg(shapefile_epsg)
            elif ly.crs["kind"] == "unknown":
                raise ValueError(f"{ly.path} has no .prj file; set "
                                 "shapefile_epsg (--shapefile-epsg)")
            LOG.info("layer %s: %d %s feature(s), CRS %s (%s)", ly.name,
                     len(ly.features), ly.kind, ly.crs["kind"], ly.path)
        # (run, path) of every map.
        maps = find_flood_maps(results)
        LOG.info("scoring %d flood map(s) from %d source(s); evaluation "
                 "area %s (buffer %g m); ranking by %s", len(maps),
                 len(results), area, buffer_m, rank_by)
        # Run folder -> sweep_results rows by tag.
        tables = {}
        for r in results:
            if Path(r).is_dir():
                tables[Path(r).name] = load_sweep_rows_by_tag(r)

        def is_unlisted(run, m):
            """Return whether a map is missing from its sweep table.

            Parameters
            ----------
            run : str
                Run (folder) name.
            m : pathlib.Path
                Map path.

            Returns
            -------
            bool
                True if the folder has a table that lacks this map.
            """
            params = sweep_parameters.parse_combination_tag(m)
            return bool(tables.get(run) and params
                        and sweep_parameters.combination_tag(params)
                        not in tables[run])

        # Maps the current sweep_results.csv does not describe.
        unlisted = [(run, m) for run, m in maps if is_unlisted(run, m)]
        if unlisted:
            action = ("scoring them anyway (--include-unlisted)"
                      if include_unlisted else
                      "they are skipped (move them out of maps/, or pass "
                      "--include-unlisted)")
            LOG.warning("%d of %d maps are not in their folder's "
                        "sweep_results.csv, so they come from an earlier "
                        "run (possibly with other settings, or another "
                        "meaning of the file-name tags), e.g. %s; %s",
                        len(unlisted), len(maps),
                        Path(unlisted[0][1]).name, action)
            if not include_unlisted:
                skip = set(unlisted)
                maps = [x for x in maps if x not in skip]
                if not maps:
                    raise ValueError("no maps left to score after skipping "
                                     "those missing from sweep_results.csv")
        # Grid key -> Observations, shared by the worker threads.
        observations, lock = {}, threading.Lock()

        def observations_for_map(path):
            """Return the observations for the grid of one map.

            Parameters
            ----------
            path : pathlib.Path
                Map file.

            Returns
            -------
            observation_scoring.Observations
                Built once per distinct grid.
            """
            h = geotiff_io.read_raster_header(path)
            key = (tuple(h.transform), tuple(h.shape),
                   shapefile_io.epsg_of_grid(h.crs))
            with lock:
                return _build_observations_once(key, h, path)

        def _build_observations_once(key, h, path):
            """Build the observations of a new grid (caller holds lock).

            Parameters
            ----------
            key : tuple
                Grid identity (transform, shape, EPSG).
            h : Raster
                Header of the map.
            path : pathlib.Path
                Map file (for the warning message).

            Returns
            -------
            observation_scoring.Observations
                Cached observations for this grid.
            """
            if key not in observations:
                observations[key] = observation_scoring.Observations(
                    layers, h, area, buffer_m, point_buffer_m
                )
                if len(observations) == 1:
                    # First grid: describe it and write observations.tif.
                    observations[key].log_summary()
                    legend = observations[key].write_geotiff(out_dir)
                    LOG.info("wrote observations.tif (0 outside the "
                             "evaluation area, 1 background, %s)",
                             ", ".join(f"{v} {k}"
                                       for k, v in legend.items()))
                else:
                    LOG.warning("%s is on a different grid; observations "
                                "burned again for it", path)
            return observations[key]

        def score_one_map(item):
            """Read one map window and score it.

            Parameters
            ----------
            item : tuple
                ``(run name, map path)``.

            Returns
            -------
            dict
                One row of ``overlap_all.csv``.
            """
            run, path = item
            obs = observations_for_map(path)
            # Only the window around the observations is read.
            r0, r1, c0, c1 = obs.window
            data = geotiff_io.read_window(path, r0, r1, c0, c1).data
            # Parameters from the file name.
            params = sweep_parameters.parse_combination_tag(path)
            tag = (sweep_parameters.combination_tag(params) if params
                   else Path(path).stem)
            row = dict(run=run, map_file=Path(path).name, map=str(path),
                       tag=tag, **params)
            # Scene-wide values from the sweep table.
            extra = tables.get(run, {}).get(row["tag"])
            if extra:
                row["threshold"] = float(extra["threshold"])
                row["scene_flood_area_m2"] = float(extra["flood_area_m2"])
            row.update(
                observation_scoring.score_map(data, obs, feature_min_pct)
            )
            return row

        # Build (and log) the observations before going parallel.
        observations_for_map(maps[0][1])
        rows, t_read = [], time.time()
        # zlib decoding releases the GIL, so threads read in parallel.
        with ThreadPoolExecutor(max(1, int(jobs))) as pool:
            for i, row in enumerate(pool.map(score_one_map, maps), start=1):
                rows.append(row)
                if i % 200 == 0 or i == len(maps):
                    LOG.info("scored %d/%d maps (%.1f s)", i, len(maps),
                             time.time() - t_read)

        # ---- Tables ----------------------------------------------------
        # Parameter columns present in the rows.
        params = [k for k in sweep_parameters.SWEEP_KEYS
                  if any(k in r for r in rows)]
        # Leading columns: run (several sources only), parameters and the
        # values from the sweep table.
        lead = (["run"] * (len(results) > 1) + params
                + [c for c in ("threshold", "scene_flood_area_m2")
                   if any(c in r for r in rows)])
        layer_names = [ly.name for ly in layers]
        # Every column of overlap_all.csv.
        all_cols = (
            ["map_file"]
            + lead
            + ["puddles", "puddles_per_km2", "puddle_area_pct"]
            + [
                f"{p}_{c}"
                for p in layer_names + ["all"]
                for c in observation_scoring.LAYER_COLUMNS
            ]
            + [
                f"mean_{c}"
                for c in ("hit_pct", "false_alarm_pct")
                + observation_scoring.METRICS
            ]
            + ["map"]
        )
        full = out_dir / "overlap_all.csv"
        with open(full, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=all_cols,
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        settings = dict(results=results,
                        shapefiles=[ly.path for ly in layers],
                        names=layer_names, top=top, rank_by=rank_by,
                        combine=combine, area=area, buffer_m=buffer_m,
                        point_buffer_m=point_buffer_m,
                        feature_min_pct=feature_min_pct,
                        false_alarm_weight=false_alarm_weight,
                        include_unlisted=include_unlisted)
        summary = dict(settings=settings, n_maps=len(rows),
                       outputs={"overlap_all": str(full),
                                "observations": str(out_dir
                                                    / "observations.tif")},
                       rankings={})
        if false_alarm_weight != 1:
            LOG.info("ranking score = hit_pct - %g x false_alarm_pct (TSS "
                     "when the weight is 1)", false_alarm_weight)
        # Columns shown on the console.
        show = ["hit_pct", "false_alarm_pct", "TSS", "precision",
                "features_hit_pct"]
        # Column prefix of the joint ranking.
        p_all = "all" if combine == "union" else "mean"
        # One ranking per layer, then the combined one.
        for prefix in layer_names + ["combined"]:
            p = p_all if prefix == "combined" else prefix
            hit, fa = f"{p}_hit_pct", f"{p}_false_alarm_pct"
            # What the ranking sorts by.
            score_col = f"{p}_{rank_by}"
            if false_alarm_weight != 1:
                # Weighted TSS, stored as an extra column.
                score_col = f"score_{prefix}"
                for r in rows:
                    r[score_col] = r[hit] - false_alarm_weight * r[fa]
            cols = (lead + [f"{p}_{c}" for c in show]
                    + [score_col] * (false_alarm_weight != 1)
                    + ["puddles_per_km2"])
            if prefix == "combined":
                # How each layer fares under the joint choice.
                cols += [f"{n}_{c}" for n in layer_names
                         for c in dict.fromkeys(("hit_pct", rank_by))]
                how = "union" if p == "all" else "mean of the layers"
                title = (f"top {top} for all layers together ({how}) by "
                         f"{rank_by}")
            else:
                title = f"top {top} for {prefix} by {rank_by}"
            if false_alarm_weight != 1:
                title += (" with false alarms weighted "
                          f"x{false_alarm_weight:g}")
            # The ranking itself.
            best = observation_scoring.rank_rows(rows, score_col, top, fa)
            out_cols = (["map_file"] + cols
                        + [f"{p}_{c}" for c in ("IoU", "F1", "coverage_pct")
                           if f"{p}_{c}" in all_cols]
                        + ["map"])
            path = out_dir / f"top_{prefix}.csv"
            _write_ranked_csv(path, best, out_cols)
            summary["outputs"][f"top_{prefix}"] = str(path)
            summary["rankings"][prefix] = [{c: r.get(c) for c in out_cols}
                                           for r in best]
            # Parameters that were not swept are hidden on the console.
            fixed = {c for c in params if len({r.get(c) for r in rows}) == 1}
            hidden = fixed | {"run", "scene_flood_area_m2"}
            _log_table(title, best,
                       [c for c in cols if c not in hidden] + ["map_file"],
                       strip=f"{p}_")
            # The hit / false-alarm trade-off.
            front = observation_scoring.pareto_front(rows, hit, fa)
            ranges = observation_scoring.winning_weight_ranges(front, hit, fa)
            for r, (w0, w1) in zip(front, ranges):
                r["weight_min"], r["weight_max"] = w0, w1
            front_cols = (["map_file"] + lead
                          + [hit, fa, f"{p}_TSS", "weight_min",
                             "weight_max", "puddles_per_km2", "map"])
            fpath = out_dir / f"front_{prefix}.csv"
            _write_ranked_csv(fpath, front, list(dict.fromkeys(front_cols)))
            summary["outputs"][f"front_{prefix}"] = str(fpath)
            # Front rows selectable by some weight W.
            hull = [r for r in front if not np.isnan(r["weight_min"])]
            tss_pick = next((r["map_file"] for r in hull
                             if r["weight_min"] <= 1 <= r["weight_max"]),
                            "none")
            LOG.info("trade-off for %s: %d map(s) on the hit / false-alarm "
                     "front, %d selectable by some weight W (front_%s.csv); "
                     "W = 1 (TSS) picks %s", prefix, len(front), len(hull),
                     prefix, tss_pick)
            # Per-ranking helper columns must not leak into the next one.
            for r in rows:
                r.pop("weight_min", None)
                r.pop("weight_max", None)
        summary["runtime_s"] = round(time.time() - t0, 1)
        (out_dir / "overlap_summary.json").write_text(
            json.dumps(summary, indent=2, default=str))
        for name, path in summary["outputs"].items():
            LOG.info("output %-16s %s", name, path)
        return summary
    except Exception:
        LOG.exception("overlap comparison failed")
        raise
    finally:
        run_logging.detach_log_file(handler)


def main(argv=None):
    """Run the overlap ranking from the command line.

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
        description="Rank swept flood maps by their overlap with "
        "observed-flooding shapefiles",
        epilog="example: python -m capella_flood.stage2_score_maps "
        "results/event1 --shapefiles data/road_flooding "
        "data/yard_flooding --top 20",
    )
    ap.add_argument("results", nargs="+",
                    help="sweep output folder(s) (with maps/), folders of "
                         "maps or map files")
    ap.add_argument("-s", "--shapefiles", nargs="+", required=True,
                    help=".shp files or folders holding one")
    ap.add_argument("--names", nargs="+",
                    help="layer names (default: shapefile names)")
    ap.add_argument("-n", "--top", type=int, default=20,
                    help="rows per ranking (default 20)")
    ap.add_argument(
        "--rank-by",
        choices=observation_scoring.METRICS,
        default="TSS",
        help="ranking metric (default TSS)",
    )
    ap.add_argument(
        "--combine",
        choices=observation_scoring.COMBINES,
        default="union",
        help="joint ranking on the union of the layers or the "
        "mean of their scores (default union)",
    )
    ap.add_argument(
        "--area",
        choices=observation_scoring.AREAS,
        default="bbox",
        help="evaluation area: features' bounding box + buffer, "
        "pixels within buffer of a feature, or the whole "
        "map (default bbox)",
    )
    ap.add_argument("--buffer-m", type=float, default=100.0,
                    help="margin around the features in m (default 100)")
    ap.add_argument("--point-buffer-m", type=float, default=10.0,
                    help="disc radius for point features in m")
    ap.add_argument("--feature-min-pct", type=float, default=0.0,
                    help="a feature is 'hit' when more than this %% of it "
                         "is flood (default 0: any pixel)")
    ap.add_argument("--shapefile-epsg", type=int,
                    help="CRS of the shapefiles when a .prj is missing")
    ap.add_argument("-w", "--false-alarm-weight", type=float, default=1.0,
                    help="rank by hit_pct - W x false_alarm_pct (default 1 "
                         "= TSS; >1 favors cleaner maps)")
    ap.add_argument("--include-unlisted", action="store_true",
                    help="also score maps missing from sweep_results.csv "
                         "(left-overs of an earlier run)")
    ap.add_argument("-o", "--out",
                    help="output folder (default <results>/overlap)")
    ap.add_argument("-j", "--jobs", type=int, default=4,
                    help="maps read in parallel (default 4)")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="debug logging")
    a = ap.parse_args(argv)
    # One name per shapefile.
    if a.names and len(a.names) != len(a.shapefiles):
        ap.error("--names needs one name per shapefile")
    run_logging.configure_console_logging(a.verbose)
    score_and_rank_maps(
        a.results, a.shapefiles, names=a.names, out_dir=a.out, top=a.top,
        rank_by=a.rank_by, combine=a.combine, area=a.area,
        buffer_m=a.buffer_m, point_buffer_m=a.point_buffer_m,
        feature_min_pct=a.feature_min_pct, shapefile_epsg=a.shapefile_epsg,
        jobs=a.jobs, false_alarm_weight=a.false_alarm_weight,
        include_unlisted=a.include_unlisted)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
