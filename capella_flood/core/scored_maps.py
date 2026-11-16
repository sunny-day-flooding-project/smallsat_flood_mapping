"""Reading the results of stage 2 back in for the stage 3 analyses.

Where this fits
---------------
Stage 2 writes ``overlap_all.csv`` and ``overlap_summary.json``. The stage
3 programs load those (:func:`load_overlap_rows`), pick the top maps of a
ranking (:func:`select_top_rows`), find the map files again
(:func:`resolve_map_path`) and rebuild the burned observations
(:class:`ScoredRun`).
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Read overlap_all.csv.
import csv
# Read the overlap and sweep summaries.
import json
# Progress messages.
import logging
# Read maps in parallel.
from concurrent.futures import ThreadPoolExecutor
# Filesystem paths.
from pathlib import Path

# Array math.
import numpy as np

# Building blocks used here (see capella_flood/core).
from . import flood_index, geotiff_io, observation_scoring, shapefile_io

# Module logger.
LOG = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def resolve_recorded_path(path, start):
    """Find a path recorded in the overlap summary.

    Stage 2 records paths relative to the folder it ran from,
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
        Output folder of :mod:`capella_flood.stage2_score_maps`.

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

    Uses the same tie-breaks as :func:`observation_scoring.rank_rows`.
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
    return observation_scoring.rank_rows(rows, "_score", top, fa)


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
        Existing map file, found even when stage 2 ran from
        another folder.
    """
    return resolve_recorded_path(row["map"], overlap_dir)


# --------------------------------------------------------------------------
# Context: the stage 2 run, its maps and the observations
# --------------------------------------------------------------------------
class ScoredRun:
    """Everything the figures share about one overlap run.

    Holds the scored rows, the map paths, the burned observations, the
    sweep folder and (lazily) per-feature flood counts of every map.

    Parameters
    ----------
    overlap_dir : str or pathlib.Path
        Output folder of :mod:`capella_flood.stage2_score_maps`.
    shapefiles : list of str, optional
        Observation shapefiles (default: those recorded by the overlap
        run).

    Attributes
    ----------
    overlap_dir : pathlib.Path
        Overlap folder.
    settings : dict
        Settings of the stage 2 run.
    names : list of str
        Layer names.
    combined_prefix : str
        Column prefix of the combined ranking (``all`` or ``mean``).
    rows : list of dict
        Rows of ``overlap_all.csv``.
    paths : list of pathlib.Path
        Map file of each row.
    sweep_dir : pathlib.Path
        Sweep output folder (parent of ``maps/``).
    layers : list of shapefile_io.Layer
        Observation layers.
    obs : observation_scoring.Observations
        Layers burned onto the map grid.
    epsg : int
        EPSG code of the map grid.
    fmin : float
        Feature detection threshold (percent).
    direction : {"low", "high"}
        Flooded side of the NDFI threshold in the sweep.
    """

    def __init__(self, overlap_dir, shapefiles=None):
        """Load the stage 2 run and burn its observations.

        Parameters
        ----------
        overlap_dir : str or pathlib.Path
            Overlap folder.
        shapefiles : list of str, optional
            Observation shapefiles override.
        """
        self.overlap_dir = Path(overlap_dir)
        summary_path = self.overlap_dir / "overlap_summary.json"
        self.settings = json.loads(summary_path.read_text())["settings"]
        self.names = self.settings["names"]
        union = self.settings.get("combine", "union") == "union"
        self.combined_prefix = "all" if union else "mean"
        # Scored rows and their map files.
        self.rows = load_overlap_rows(self.overlap_dir)
        self.paths = [resolve_map_path(r, self.overlap_dir)
                      for r in self.rows]
        # <sweep>/maps/<map>.tif -> <sweep>.
        self.sweep_dir = self.paths[0].parent.parent
        # Observations burned exactly as in the stage 2 run.
        shp = shapefiles or [
            str(resolve_recorded_path(p, self.overlap_dir))
            for p in self.settings["shapefiles"]]
        self.layers = [shapefile_io.read_shapefile(p, nm)
                       for p, nm in zip(shp, self.names)]
        header = geotiff_io.read_raster_header(self.paths[0])
        self.obs = observation_scoring.Observations(
            self.layers, header, self.settings.get("area", "bbox"),
            self.settings.get("buffer_m", 100.0),
            self.settings.get("point_buffer_m", 10.0))
        self.epsg = shapefile_io.epsg_of_grid(header.crs)
        self.fmin = self.settings.get("feature_min_pct", 0.0)
        # NDFI mode of the sweep sets the flood direction.
        cfg = self.sweep_dir / "summary.json"
        mode = None
        if cfg.exists():
            sweep_config = json.loads(cfg.read_text()).get("config", {})
            mode = sweep_config.get("ndfi", {}).get("mode")
        self.direction = flood_index.FLOOD_DIRECTION.get(
            mode or "db_abs", "low"
        )
        # Per-feature counts, computed on first use.
        self._counts = None

    def column_prefix(self, ranking):
        """Return the column prefix of a ranking name.

        Parameters
        ----------
        ranking : str
            ``"combined"`` or a layer name.

        Returns
        -------
        str
            ``all`` / ``mean`` for combined, else the layer name.

        Raises
        ------
        ValueError
            If ``ranking`` is not a known layer.
        """
        if ranking == "combined":
            return self.combined_prefix
        if ranking not in self.names:
            raise ValueError(
                f"ranking must be 'combined' or one of {self.names}")
        return ranking

    def features_of_ranking(self, ranking):
        """List the features used by a ranking.

        Parameters
        ----------
        ranking : str
            ``"combined"`` (all layers) or a layer name.

        Returns
        -------
        list of tuple
            ``(layer name, feature index)`` of every feature.
        """
        names = self.names if ranking == "combined" else [ranking]
        return [(nm, j) for nm in names
                for j in range(self.obs.info[nm]["n_features"])]

    def feature_counts(self, jobs=4):
        """Count flood and evaluated pixels per map and feature (cached).

        Parameters
        ----------
        jobs : int, default 4
            Maps read in parallel.

        Returns
        -------
        dict
            ``tp`` and ``nv`` (maps x features: flooded and evaluated
            pixels), ``feats`` (``(layer, index)`` of each column) and
            ``area`` (burned area per feature, m2).
        """
        if self._counts is not None:
            return self._counts
        r0, r1, c0, c1 = self.obs.window
        feats = self.features_of_ranking("combined")

        def count_one_map(path):
            """Count flooded and evaluated pixels per feature in one map.

            Parameters
            ----------
            path : pathlib.Path
                Map file.

            Returns
            -------
            tp : numpy.ndarray
                Flooded pixels per feature (all layers).
            nv : numpy.ndarray
                Evaluated pixels per feature (all layers).
            """
            # The observation window, flattened.
            win = geotiff_io.read_window(path, r0, r1, c0, c1).data
            flood = (win == flood_index.FLOOD).ravel()
            valid = (win != flood_index.MASKED).ravel()
            tp, nv = [], []
            for nm in self.names:
                fid, idx = self.obs.features[nm]
                nf = self.obs.info[nm]["n_features"]
                nv.append(np.bincount(fid, weights=valid[idx].astype(float),
                                      minlength=nf))
                tp.append(np.bincount(
                    fid, weights=(flood[idx] & valid[idx]).astype(float),
                    minlength=nf))
            return np.concatenate(tp), np.concatenate(nv)

        LOG.info("counting flood pixels in %d observed features for %d "
                 "maps", len(feats), len(self.paths))
        with ThreadPoolExecutor(max(1, jobs)) as pool:
            res = list(pool.map(count_one_map, self.paths))
        tp = np.array([r[0] for r in res])
        nv = np.array([r[1] for r in res])
        # Burned area per feature (m2).
        area = np.concatenate([
            np.bincount(self.obs.features[nm][0],
                        minlength=self.obs.info[nm]["n_features"])
            for nm in self.names]) * self.obs.pixel_area
        self._counts = dict(tp=tp, nv=nv, feats=feats, area=area)
        return self._counts

    def top_rows(self, ranking, weight, top=1):
        """Return the top rows of a ranking (overlap's tie-breaks).

        Parameters
        ----------
        ranking : str
            ``"combined"`` or a layer name.
        weight : float
            False-alarm weight W.
        top : int, default 1
            Number of rows.

        Returns
        -------
        list of dict
            Best rows first.
        """
        return select_top_rows(
            self.rows, self.column_prefix(ranking), top, weight
        )

    def read_sweep_window(self, name):
        """Read the observation window of one of the sweep's rasters.

        Parameters
        ----------
        name : str
            File name in the sweep folder (e.g. ``ndfi_raw.tif``).

        Returns
        -------
        numpy.ndarray or None
            Window pixels, or None if the file was not written.
        """
        path = self.sweep_dir / name
        if not path.exists():
            return None
        r0, r1, c0, c1 = self.obs.window
        return geotiff_io.read_window(path, r0, r1, c0, c1).data


def parameter_label(row):
    """Build a short parameter label of a map.

    Parameters
    ----------
    row : dict
        Overlap row with the sweep parameters.

    Returns
    -------
    str
        Label such as ``"r 8, k 0, area 500"``.
    """
    return (f"r {row['focal_radius_m']:g}, k {row['k']:g}, "
            f"area {row['min_area_m2']:g}")
