"""YAML-driven NDFI flood mapping with parameter sweeps (stage 1).

Where this fits
---------------
This is the first command you run. It turns a pre-flood and a post-flood
Capella scan into flood maps, one per parameter combination of the sweep.
The later stages (:mod:`~capella_flood.overlap`, then
:mod:`~capella_flood.sensitivity`, :mod:`~capella_flood.consensus`,
:mod:`~capella_flood.diagnostics` and :mod:`~capella_flood.landcover`)
all read the folder this command writes.

Run ``python -m capella_flood.workflow config.yaml``; write a commented
template with ``python -m capella_flood.workflow --example config.yaml``.

Pipeline (module in brackets)::

    Capella GEO DN --calibrate--> sigma0 per scan            [raster]
      -> common grid, block averaging (multilooking)         [grid]
      -> mean(pre) / min(post) composites                    [ndfi]
      -> permanent water (vector) and slope                  [water,
                                                              ancillary]
      -> remove the post - pre offset over stable land -> NDFI   [ndfi]
      -> sweep: focal radius x slope x water buffer x k x min area
           focal mean -> min-max -> mean - k std -> masks -> MMU  [ndfi]
      -> optional agreement with a reference flood map      [evaluate]

Sweeps
------
Every entry under ``sweep:`` accepts a single value, a list, or a range
``{start, stop, step}`` (inclusive). All combinations are evaluated. The
loops are nested so expensive work is done as rarely as possible: the
NDFI is smoothed once per radius, regions are labelled once per (radius,
slope, water buffer, k), and each minimum area is then a cheap size
filter.
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Command-line interface.
import argparse
# Deep-copy the default configuration before merging.
import copy
# Write the sweep table.
import csv
# Parameter combinations.
import itertools
# Summary and grid files.
import json
# Progress messages.
import logging
# Run and step timing.
import time
# Filesystem paths.
from pathlib import Path

# Array maths.
import numpy as np
# Configuration files.
import yaml

# Package version (logged at the start of every run).
from . import __version__
# The pipeline modules.
from . import ancillary, evaluate, grid, ndfi, raster, water
from .raster import Raster

# Explicit logger name: __name__ is "__main__" under "python -m".
LOG = logging.getLogger("capella_flood.workflow")
# Parent of every module logger in the package.
PACKAGE_LOGGER = logging.getLogger("capella_flood")
# One consistent line format: timestamp | level | module | message.
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-24s | %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
# Number of logged workflow steps (see _run_pipeline).
N_STEPS = 8

# Sweep parameters in loop order (outermost first).
SWEEP_KEYS = ("focal_radius_m", "max_slope_deg", "water_buffer_m", "k",
              "min_area_m2")

# Every configuration option with its default. A user's YAML file only
# needs the options it changes (see load_config).
DEFAULT_CONFIG = {
    # One or two reference GeoTIFFs.
    "pre_flood": [],
    # The flood GeoTIFF(s).
    "post_flood": [],
    # Where results are written.
    "output_dir": "flood_output",
    # auto | capella_dn | amplitude | intensity | db
    "input_scale": "auto",
    # File name -> Capella scale factor override.
    "scale_factors": {},
    # Extra nodata value for the SAR inputs.
    "nodata": None,
    # Analysis grid spacing (m); None = coarsest input.
    "resolution_m": None,
    "ndfi": {
        # db_abs (GEE code) | linear (Cian et al. 2018).
        "mode": "db_abs",
        # e.g. [0.5, 99.5] for robust rescaling.
        "normalize_percentiles": None,
    },
    # Relative radiometric normalization of the flood composite.
    "normalization": {
        # Remove the scene-wide post - pre offset over stable land.
        "enabled": True,
        # mode (peak of the difference histogram) | median.
        "method": "mode",
        # Leave permanent water out of the estimate.
        "exclude_water": True,
        # Larger estimates are reported but not applied.
        "max_offset_db": 15.0,
    },
    # Each entry: value, list or {start, stop, step}.
    "sweep": {
        # GEE focal_mean radius (0 = no smoothing).
        "focal_radius_m": 50.0,
        # Equation (4) coefficient (paper default 1.5).
        "k": 1.5,
        # Minimum flood region (25 Sentinel-1 pixels).
        "min_area_m2": 2500.0,
        # Steeper terrain is masked.
        "max_slope_deg": 5.0,
        # Grow (+) or shrink (-) the permanent-water mask by this
        # distance.
        "water_buffer_m": 0.0,
    },
    # Region connectivity (GEE connectedPixelCount: 8).
    "connectivity": 8,
    "ancillary": {
        # Downloaded tiles and service responses.
        "cache_dir": "~/.cache/capella_flood",
        "water": {
            # nhd (USGS NHDPlus HR, US) | vector | file | none.
            "source": "nhd",
            # vector: shapefile(s); file: raster(s).
            "path": None,
            # vector polygons are land (e.g. GSHHG): water is outside.
            "invert": False,
            # vector polylines (coastline): [[lon, lat], ...] in water.
            "seeds": None,
            # vector: CRS override when a .prj is missing.
            "epsg": None,
            # file: raster values meaning water (default: any non-zero).
            "classes": None,
            # More water sources added to the mask, e.g.
            # [{source: file, path: <C-CAP water>}].
            "extra": [],
            "nhd": {
                # NHDPlus HR MapServer override.
                "url": None,
                # SeaOcean, BayInlet, StreamRiver, CanalDitch.
                "area_ftypes": list(water.NHD_AREA_FTYPES),
                # LakePond, Reservoir, Estuary.
                "waterbody_ftypes": list(water.NHD_WATERBODY_FTYPES),
            },
        },
        "dem": {
            # usgs_3dep | copernicus_glo30 | file | none.
            "source": "usgs_3dep",
            "path": None,
            "url_template": None,
            # DEM spacing (file source).
            "resolution_m": None,
            # Mask pixels without DEM data (GEE behaviour).
            "mask_missing": False,
        },
    },
    "reference": {
        # Binary flood raster (1 = flood).
        "mask": None,
        # Or an MNDWI raster.
        "mndwi": None,
        # MNDWI water threshold.
        "mndwi_threshold": 0.4,
        # Binary cloud raster (1 = cloud).
        "cloud_mask": None,
        # Minimum region in the MNDWI reference.
        "min_area_m2": 2500.0,
    },
    "outputs": {
        # best | all | none.
        "write_maps": "best",
        # Metric that defines "best" (needs a reference).
        "select_by": "ToAgr",
        # Share of combinations flagging each pixel.
        "frequency_map": True,
        # Aligned scans, composites, NDFI, ancillary layers.
        "write_intermediates": True,
    },
    # Geometry compatibility warning level (degrees).
    "max_incidence_difference_deg": 5.0,
}

# Commented template written by "--example".
EXAMPLE_CONFIG = """\
# Capella NDFI flood mapping (Hamidi et al. 2023 workflow) - example
pre_flood:                      # one or two non-flooded reference scans
  - data/CAPELLA_pre.tif
post_flood:                     # the flood scan
  - data/CAPELLA_post.tif
output_dir: results/event1
input_scale: auto               # auto|capella_dn|amplitude|intensity|db
scale_factors: {}               # e.g. {CAPELLA_post.tif: 0.000123}
resolution_m: 2.0               # analysis grid; coarser pixels average speckle

ndfi:
  mode: db_abs                  # db_abs = GEE code; linear = Cian et al. 2018

normalization:                  # remove the scene-wide offset between scans
  enabled: true
  method: mode                  # mode (robust to large floods) | median

sweep:                          # single value, list, or {start, stop, step}
  focal_radius_m: [25, 50, 75]  # NDFI focal-mean radius (0 = none)
  k: {start: 0.5, stop: 2.0, step: 0.1}
  min_area_m2: [500, 1000, 2500]
  max_slope_deg: 5
  water_buffer_m: 0             # grow (+) / shrink (-) the water mask, metres

ancillary:
  cache_dir: ~/.cache/capella_flood
  water:
    source: nhd                 # nhd (USGS NHDPlus HR) | vector | file | none
    # extra:                    # more water, e.g. NOAA C-CAP 1 m tiles:
    #   - {source: file, path: data/2021_ccap_v2_water_nc_J1488422}
    # source: vector            # your own shapefile(s):
    # path: data/water.shp      #   polygons = water
    # invert: true              #   ...or polygons = land (e.g. GSHHG)
    # seeds: [[-76.40, 34.86]]  #   coastline lines: [lon, lat] in water
  dem: {source: usgs_3dep}      # usgs_3dep | copernicus_glo30 | file | none

reference:                      # optional; enables agreement metrics
  mask: null                    # binary flood raster, 1 = flood
  mndwi: null                   # or an MNDWI raster (water if > threshold)
  cloud_mask: null

outputs:
  write_maps: best              # best | all | none
  select_by: ToAgr              # Agr | ToAgr | precision | F1
"""


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def log_formatter():
    """Return the formatter shared by the console and the log files.

    Returns
    -------
    logging.Formatter
        ``timestamp | level | module | message`` format.
    """
    return logging.Formatter(LOG_FORMAT, LOG_DATEFMT)


def configure_console_logging(verbose=False):
    """Send package log messages to the console (used by the CLIs).

    Parameters
    ----------
    verbose : bool, default False
        Include DEBUG messages.
    """
    # Package verbosity.
    PACKAGE_LOGGER.setLevel(logging.DEBUG if verbose else logging.INFO)
    # Add the console handler only once, even if called repeatedly.
    already = any(getattr(h, "_capella_console", False)
                  for h in PACKAGE_LOGGER.handlers)
    if not already:
        # StreamHandler writes to stderr.
        handler = logging.StreamHandler()
        handler.setFormatter(log_formatter())
        # Mark it as ours so it is recognized next time.
        handler._capella_console = True
        PACKAGE_LOGGER.addHandler(handler)


def attach_log_file(path):
    """Copy every package log message to a file until detached.

    Parameters
    ----------
    path : str or pathlib.Path
        Log file (overwritten).

    Returns
    -------
    logging.FileHandler
        Pass it to :func:`detach_log_file` when the run is over.
    """
    # Library use without console set-up: still record INFO messages.
    if PACKAGE_LOGGER.level == logging.NOTSET:
        PACKAGE_LOGGER.setLevel(logging.INFO)
    # Fresh log per run, same format as the console.
    handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    handler.setFormatter(log_formatter())
    PACKAGE_LOGGER.addHandler(handler)
    return handler


def detach_log_file(handler):
    """Stop writing to a log file attached with :func:`attach_log_file`.

    Parameters
    ----------
    handler : logging.FileHandler
        Handler returned by :func:`attach_log_file`.
    """
    # Do not leak handlers across runs.
    PACKAGE_LOGGER.removeHandler(handler)
    handler.close()


def format_duration(seconds):
    """Format a duration for log messages.

    Parameters
    ----------
    seconds : float
        Duration in seconds.

    Returns
    -------
    str
        Text such as ``"2 min 05 s"`` or ``"4.2 s"``.
    """
    # Whole minutes and remaining seconds.
    m, s = divmod(int(round(seconds)), 60)
    return f"{m} min {s:02d} s" if m else f"{seconds:.1f} s"


class _LoggedStep:
    """Context manager that logs the start, duration and failure of a step.

    Parameters
    ----------
    index : int
        Step number (1 to :data:`N_STEPS`).
    title : str
        Description shown in the log.
    """

    def __init__(self, index, title):
        """Store the step number and title.

        Parameters
        ----------
        index : int
            Step number.
        title : str
            Description shown in the log.
        """
        self.index, self.title = index, title

    def __enter__(self):
        """Log the step start and start its timer.

        Returns
        -------
        _LoggedStep
            This step.
        """
        LOG.info("[%d/%d] %s", self.index, N_STEPS, self.title)
        self.t0 = time.time()
        return self

    def __exit__(self, exc_type, exc, tb):
        """Log the step result and duration.

        Parameters
        ----------
        exc_type : type or None
            Exception type if the step failed.
        exc : BaseException or None
            The exception.
        tb : traceback or None
            Its traceback.

        Returns
        -------
        bool
            Always False, so exceptions propagate.
        """
        took = format_duration(time.time() - self.t0)
        if exc_type is None:
            LOG.info("[%d/%d] done in %s", self.index, N_STEPS, took)
        else:
            # Record why the step failed before the exception propagates.
            LOG.error("[%d/%d] %s failed after %s: %s", self.index,
                      N_STEPS, self.title, took, exc)
        return False


def _percent_true(mask):
    """Return the percentage of True pixels in a boolean array.

    Parameters
    ----------
    mask : numpy.ndarray of bool
        Any boolean array.

    Returns
    -------
    float
        Percentage in ``[0, 100]``.
    """
    return 100.0 * np.count_nonzero(mask) / max(np.size(mask), 1)


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
def _deep_merge(base, override):
    """Recursively merge ``override`` into a copy of ``base``.

    Parameters
    ----------
    base : dict
        Defaults (not modified).
    override : dict or None
        User settings.

    Returns
    -------
    dict
        Merged configuration.
    """
    # Never modify the defaults.
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            # Nested section: merge key by key.
            out[key] = _deep_merge(out[key], value)
        else:
            # A plain value replaces the default.
            out[key] = value
    return out


def _as_list(value):
    """Wrap a single path in a list.

    Parameters
    ----------
    value : str, pathlib.Path, list or None
        One path, several paths or nothing.

    Returns
    -------
    list
        Empty for None, ``[value]`` for a single path, else
        ``list(value)``.
    """
    if value is None:
        return []
    return [value] if isinstance(value, (str, Path)) else list(value)


def load_config(path_or_dict):
    """Load a YAML file (or dict) and fill in the defaults.

    Relative paths are resolved against the YAML file's folder.

    Parameters
    ----------
    path_or_dict : str, pathlib.Path or dict
        YAML file, or an already parsed configuration.

    Returns
    -------
    dict
        Complete configuration (see :data:`DEFAULT_CONFIG`).
    """
    # Already parsed: only merge with the defaults.
    if isinstance(path_or_dict, dict):
        return _deep_merge(DEFAULT_CONFIG, path_or_dict)
    path = Path(path_or_dict)
    cfg = _deep_merge(DEFAULT_CONFIG,
                      yaml.safe_load(path.read_text()) or {})
    # Folder against which relative paths are resolved.
    base = path.parent

    def resolve(p):
        """Resolve one path relative to the YAML folder.

        Parameters
        ----------
        p : str or None
            Path as written in the YAML file.

        Returns
        -------
        str or None
            Absolute (or YAML-relative) path; None stays None.
        """
        if p is None:
            return None
        # Expand "~", then anchor relative paths at the YAML folder.
        p = Path(p).expanduser()
        return str(p if p.is_absolute() else base / p)

    def resolve_one_or_many(p):
        """Resolve a path or a list of paths.

        Parameters
        ----------
        p : str, list or None
            One path or several.

        Returns
        -------
        str, list or None
            Resolved path(s).
        """
        return [resolve(x) for x in p] if isinstance(p, list) else resolve(p)

    # Scans, output folder and download cache.
    cfg["pre_flood"] = [resolve(p) for p in _as_list(cfg["pre_flood"])]
    cfg["post_flood"] = [resolve(p) for p in _as_list(cfg["post_flood"])]
    cfg["output_dir"] = resolve(cfg["output_dir"])
    cfg["ancillary"]["cache_dir"] = resolve(cfg["ancillary"]["cache_dir"])
    # Local ancillary files.
    for key in ("water", "dem"):
        cfg["ancillary"][key]["path"] = resolve_one_or_many(
            cfg["ancillary"][key].get("path"))
    # Additional water sources.
    for extra in cfg["ancillary"]["water"].get("extra") or []:
        extra["path"] = resolve_one_or_many(extra.get("path"))
    # Reference rasters.
    for key in ("mask", "mndwi", "cloud_mask"):
        cfg["reference"][key] = resolve(cfg["reference"][key])
    return cfg


def expand_sweep_spec(spec):
    """Expand one sweep entry into a sorted list of values.

    Parameters
    ----------
    spec : scalar, list or dict
        ``1.5``, ``[25, 50]`` or ``{start: 0.5, stop: 2.0, step: 0.1}``
        (inclusive, free of floating-point drift).

    Returns
    -------
    list of float
        Unique values in ascending order.

    Raises
    ------
    ValueError
        If a range has a non-positive step or ``stop < start``.
    """
    if isinstance(spec, dict):
        # Inclusive range.
        start = float(spec["start"])
        stop = float(spec["stop"])
        step = float(spec["step"])
        if step <= 0 or stop < start:
            raise ValueError(f"invalid range {spec}")
        # Count the steps, then build values from the start (rounded to
        # avoid 0.30000000000000004-style drift).
        n = int(round((stop - start) / step))
        values = [round(start + i * step, 10) for i in range(n + 1)]
    elif isinstance(spec, (list, tuple)):
        # Explicit values.
        values = [float(v) for v in spec]
    else:
        # A single value.
        values = [float(spec)]
    # Unique, ascending.
    return sorted(set(values))


def expand_sweep(cfg):
    """Expand every sweep entry of a configuration.

    Parameters
    ----------
    cfg : dict
        Complete configuration.

    Returns
    -------
    dict
        Parameter name -> list of values, in :data:`SWEEP_KEYS` order.

    Raises
    ------
    ValueError
        If the sweep holds unknown (or removed) parameters.
    """
    # Options of earlier versions, or typos.
    unknown = set(cfg["sweep"]) - set(SWEEP_KEYS)
    if "water_min_months" in unknown:
        raise ValueError(
            "sweep.water_min_months was removed with the JRC water layer; "
            "use sweep.water_buffer_m (metres to grow / shrink the water "
            "mask)")
    if unknown:
        raise ValueError(f"unknown sweep parameter(s) {sorted(unknown)}; "
                         f"valid: {list(SWEEP_KEYS)}")
    return {key: expand_sweep_spec(cfg["sweep"][key]) for key in SWEEP_KEYS}


def _check_inputs_exist(cfg):
    """Fail fast if any configured input file is missing.

    Parameters
    ----------
    cfg : dict
        Complete configuration.

    Raises
    ------
    FileNotFoundError
        Listing every missing file at once.
    """
    # SAR scans.
    paths = _as_list(cfg["pre_flood"]) + _as_list(cfg["post_flood"])
    # Local ancillary files.
    for key in ("water", "dem"):
        if cfg["ancillary"][key].get("source") in ("file", "vector"):
            paths += _as_list(cfg["ancillary"][key].get("path"))
    # Additional water sources.
    for extra in cfg["ancillary"]["water"].get("extra") or []:
        if extra.get("source") in ("file", "vector"):
            paths += _as_list(extra.get("path"))
    # Reference rasters.
    paths += [cfg["reference"][k] for k in ("mask", "mndwi", "cloud_mask")]
    # Configured but absent.
    missing = [str(p) for p in paths if p and not Path(p).exists()]
    if missing:
        raise FileNotFoundError("configured input files not found:\n  "
                                + "\n  ".join(missing))


# --------------------------------------------------------------------------
# SAR input
# --------------------------------------------------------------------------
def inspect_sar_scan(path, cfg):
    """Inspect one SAR scan and build its calibration function.

    Only the header (and, for floating-point files, a small sample of
    rows) is read, so this is cheap even for multi-gigabyte scans.

    Parameters
    ----------
    path : str
        GeoTIFF path.
    cfg : dict
        Workflow configuration.

    Returns
    -------
    header : Raster
        Header-only raster (georeferencing, shape, dtype).
    info : dict
        Input scale, scale factor and acquisition geometry.
    calibrate : callable
        ``calibrate(raw_block)`` -> float32 linear sigma0 with NaN nodata.

    Raises
    ------
    ValueError
        If Capella DNs have no scale factor in metadata or config.
    """
    # Georeferencing without pixels, and the Capella metadata.
    header = raster.read_raster_header(path)
    meta = raster.read_capella_metadata(header, path)
    # Representation of the pixel values.
    scale = cfg["input_scale"]
    if scale == "auto":
        if np.issubdtype(header.meta["dtype"], np.integer):
            # Integer pixels: Capella GEO/GEC digital numbers.
            scale = "capella_dn"
        else:
            # Float pixels: read 512 rows around the image centre and
            # look for negative (dB) values.
            mid = header.shape[0] // 2
            with raster.RowBlockReader(path) as reader:
                sample = reader.read_rows(max(0, mid - 256),
                                          min(header.shape[0], mid + 256))
            scale = raster.infer_input_scale(sample)
    # Scale factor: config override first, then metadata.
    sf = cfg["scale_factors"].get(Path(path).name,
                                  raster.get_scale_factor(meta))
    # Fail now rather than mid-run.
    if scale == "capella_dn" and sf is None:
        raise ValueError(f"{path}: no Capella scale_factor in metadata; "
                         "set scale_factors in the config")
    # Nodata declared in the file.
    file_nodata = header.nodata

    def calibrate(raw):
        """Convert a raw pixel block to float32 sigma0 with NaN nodata.

        Parameters
        ----------
        raw : numpy.ndarray
            Pixel values as stored in the file.

        Returns
        -------
        numpy.ndarray of float32
            Linear sigma0; NaN for nodata.
        """
        # Finite and not equal to the file's nodata.
        valid = Raster(raw, header.transform,
                       nodata=file_nodata).valid_mask()
        # Extra user nodata value.
        if cfg["nodata"] is not None:
            valid &= raw != cfg["nodata"]
        # Capella fills outside the footprint with 0.
        if scale == "capella_dn" and file_nodata is None:
            valid &= raw != 0
        # Linear intensity (float32).
        sigma0 = raster.convert_to_sigma0(raw, scale, sf)
        # dB conversion later needs strictly positive power.
        valid &= np.isfinite(sigma0) & (sigma0 > 0)
        # NaN marks nodata from here on.
        sigma0[~valid] = np.nan
        return sigma0

    # Provenance recorded in summary.json.
    info = dict(path=str(path), input_scale=scale, scale_factor=sf,
                native_shape=list(header.shape),
                native_pixel_size=list(header.res),
                **raster.summarize_acquisition(meta))
    return header, info, calibrate


def load_calibrated_scan(path, cfg):
    """Read one whole SAR scan and calibrate it (small images / tests).

    Parameters
    ----------
    path : str
        GeoTIFF path.
    cfg : dict
        Workflow configuration.

    Returns
    -------
    raster : Raster
        Calibrated float32 sigma0 with NaN nodata.
    info : dict
        As returned by :func:`inspect_sar_scan`.
    """
    # Metadata and calibration function, then all pixels.
    _, info, calibrate = inspect_sar_scan(path, cfg)
    src = raster.read_raster(path)
    calibrated = Raster(calibrate(src.data), src.transform, src.crs,
                        float("nan"), src.description, {"path": str(path)})
    return calibrated, info


def _average_scan_onto_grid(path, header, calibrate, transform, shape, crs):
    """Calibrate one scan and average it onto the analysis grid.

    Streams the scan block by block when it is in the grid CRS (the
    normal case); otherwise reads it whole and reprojects with rasterio.

    Parameters
    ----------
    path : str
        GeoTIFF path.
    header : Raster
        Header of the scan.
    calibrate : callable
        From :func:`inspect_sar_scan`.
    transform : tuple of float
        GDAL geotransform of the analysis grid.
    shape : tuple of int
        ``(rows, cols)`` of the analysis grid.
    crs : object
        CRS of the analysis grid.

    Returns
    -------
    numpy.ndarray of float32
        Linear sigma0 on the grid, NaN where the scan has no data.
    """
    if raster.same_crs(header.crs, crs) and header.is_north_up:
        # Block-wise: never holds the full float image in memory.
        with raster.RowBlockReader(path) as reader:
            def read_calibrated_rows(r0, r1):
                """Read and calibrate source rows ``r0:r1``.

                Parameters
                ----------
                r0, r1 : int
                    First row and end row (exclusive).

                Returns
                -------
                numpy.ndarray of float32
                    Calibrated sigma0.
                """
                return calibrate(reader.read_rows(r0, r1))

            return grid.resample_streaming(header, read_calibrated_rows,
                                           transform, shape, "average")
    LOG.warning("%s uses another CRS; reprojecting in memory (needs ~3x "
                "the file size in RAM)", path)
    # Whole scan, calibrated, then reprojected by rasterio.
    full = Raster(calibrate(raster.read_raster(path).data),
                  header.transform, header.crs, float("nan"))
    return grid.resample(full, transform, shape, crs, "average").data


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------
def _write_grid_raster(out_dir, name, transform, crs, data, dtype=np.float32,
                       nodata=float("nan")):
    """Write an array on the analysis grid as GeoTIFF.

    Parameters
    ----------
    out_dir : str or pathlib.Path
        Output folder.
    name : str
        File name.
    transform : tuple of float
        GDAL geotransform of the analysis grid.
    crs : object
        CRS of the analysis grid.
    data : numpy.ndarray
        Values to write.
    dtype : numpy dtype, default float32
        Output data type.
    nodata : float, default NaN
        Nodata value.

    Returns
    -------
    str
        Path of the written file.
    """
    path = Path(out_dir) / name
    raster.write_raster(
        path, Raster(np.asarray(data).astype(dtype), transform, crs, nodata),
        dtype)
    # File-level detail only with -v.
    LOG.debug("wrote %s (%.1f MB)", path.name, path.stat().st_size / 1e6)
    return str(path)


def combination_tag(params):
    """Build the file-name tag of one parameter combination.

    Parameters
    ----------
    params : dict
        Values of every :data:`SWEEP_KEYS` parameter.

    Returns
    -------
    str
        Tag such as ``"r50_k1.5_a2500_s5_w0"`` (radius, k, area, slope,
        water buffer).
    """
    return (f"r{params['focal_radius_m']:g}_k{params['k']:g}"
            f"_a{params['min_area_m2']:g}_s{params['max_slope_deg']:g}"
            f"_w{params['water_buffer_m']:g}")


def _load_reference_on_grid(cfg, transform, shape, crs, pixel_size):
    """Load the reference flood map and cloud mask on the analysis grid.

    Parameters
    ----------
    cfg : dict
        Complete configuration.
    transform : tuple of float
        GDAL geotransform of the analysis grid.
    shape : tuple of int
        ``(rows, cols)`` of the analysis grid.
    crs : object
        CRS of the analysis grid.
    pixel_size : tuple of float
        ``(xres, yres)`` in metres.

    Returns
    -------
    reference : numpy.ndarray of bool or None
        Reference flood / water, or None if none is configured.
    cloud : numpy.ndarray of bool or None
        Clouded pixels, or None.
    """
    ref_cfg = cfg["reference"]

    def on_grid(path, method):
        """Read a raster and put it on the analysis grid.

        Parameters
        ----------
        path : str
            Raster file.
        method : str
            Resampling method.

        Returns
        -------
        numpy.ndarray
            Values on the grid.
        """
        return grid.warp_to_grid(raster.read_raster(path), transform, shape,
                                 crs, method).data

    # Optional cloud mask (1 = cloud).
    cloud = None
    if ref_cfg["cloud_mask"]:
        values = on_grid(ref_cfg["cloud_mask"], "nearest")
        cloud = np.nan_to_num(values.astype(np.float32)) == 1
    # Binary reference (1 = flood).
    if ref_cfg["mask"]:
        values = on_grid(ref_cfg["mask"], "nearest")
        return np.nan_to_num(values.astype(np.float32)) == 1, cloud
    # Optical water from MNDWI, with its own minimum mapping unit.
    if ref_cfg["mndwi"]:
        min_px = ndfi.min_pixels_for_area(ref_cfg["min_area_m2"], pixel_size)
        water_map = evaluate.reference_from_mndwi(
            on_grid(ref_cfg["mndwi"], "bilinear"),
            ref_cfg["mndwi_threshold"], cloud, min_px)
        return water_map, cloud
    # No reference configured.
    return None, cloud


# --------------------------------------------------------------------------
# Sweep
# --------------------------------------------------------------------------
def run_sweep(ndfi_raw, pixel_size, values, *, mode="db_abs",
              normalize_percentiles=None, water_masks=None, slope=None,
              mask_missing_dem=False, reference=None, cloud=None,
              connectivity=8, on_combination=None, on_radius=None,
              log_progress=True):
    """Evaluate every parameter combination on one NDFI image.

    Parameters
    ----------
    ndfi_raw : numpy.ndarray
        Unsmoothed NDFI (NaN = no data).
    pixel_size : tuple of float
        ``(xres, yres)`` in metres.
    values : dict
        Value lists for :data:`SWEEP_KEYS` (see :func:`expand_sweep`).
    mode : {"db_abs", "linear"}, default "db_abs"
        NDFI domain (sets the flood direction).
    normalize_percentiles : tuple of float, optional
        Robust min-max rescaling (see :func:`ndfi.minmax_normalize`).
    water_masks : dict, optional
        Permanent-water mask (bool array) for each ``water_buffer_m``
        value; None disables water masking.
    slope : numpy.ndarray, optional
        Slope (degrees) on the grid; None disables the slope mask.
    mask_missing_dem : bool, default False
        Mask pixels without DEM data.
    reference : numpy.ndarray of bool, optional
        Reference flood/water map; enables agreement metrics.
    cloud : numpy.ndarray of bool, optional
        Pixels where the reference is blind.
    connectivity : {4, 8}, default 8
        Region connectivity.
    on_combination : callable, optional
        ``on_combination(params, flood, flood_map)`` for every
        combination (e.g. to write maps or accumulate frequencies).
    on_radius : callable, optional
        ``on_radius(radius, norm)`` once per smoothed, rescaled NDFI.
    log_progress : bool, default True
        Log progress and the remaining time after each radius.

    Returns
    -------
    list of dict
        One row per combination: parameters, threshold statistics, flood
        area, region count and (with a reference) agreement metrics.
    """
    # Flooded side of the threshold for this NDFI mode.
    direction = ndfi.FLOOD_DIRECTION[mode]
    # Square metres per pixel.
    pixel_area = abs(pixel_size[0] * pixel_size[1])
    # Minimum mapping unit of every swept area, in pixels.
    min_px = {a: ndfi.min_pixels_for_area(a, pixel_size)
              for a in values["min_area_m2"]}
    # Water mask of every swept buffer (None when masking is off).
    waters = {b: (None if water_masks is None else water_masks[b])
              for b in values["water_buffer_m"]}
    # Slope mask of every swept maximum slope (None when off).
    slopes = {s: (None if slope is None
                  else ndfi.gentle_slope_mask(slope, s, mask_missing_dem))
              for s in values["max_slope_deg"]}
    rows = []
    # Total combinations, for progress messages.
    n_total = int(np.prod([len(v) for v in values.values()]))
    t_sweep = time.time()
    # Outermost loop: the expensive smoothing, once per radius.
    for radius in values["focal_radius_m"]:
        t0 = time.time()
        # GEE focal_mean, then unitScale.
        smoothed = ndfi.focal_mean(ndfi_raw, radius, pixel_size)
        norm, lo, hi = ndfi.minmax_normalize(smoothed, normalize_percentiles)
        # Pixels with an index value.
        valid = np.isfinite(norm)
        # Scene statistics for equation (4).
        mean, std = ndfi.scene_mean_std(norm)
        # e.g. write the smoothed index.
        if on_radius is not None:
            on_radius(radius, norm)
        # Every mask combination for this radius.
        for max_slope, buffer in itertools.product(values["max_slope_deg"],
                                                   values["water_buffer_m"]):
            water_mask, slope_ok = waters[buffer], slopes[max_slope]
            # Pixels that are evaluated (not masked).
            domain = valid if slope_ok is None else (valid & slope_ok)
            # The reference only counts new water.
            if reference is None:
                ref = None
            elif water_mask is not None:
                ref = reference & ~water_mask
            else:
                ref = reference
            for k in values["k"]:
                # Equation (4).
                thr = ndfi.compute_threshold(mean, std, k, direction)
                # Label the candidate regions once per threshold.
                candidates = ndfi.flood_candidates(norm, thr, direction,
                                                   valid, water_mask,
                                                   slope_ok)
                regions = ndfi.ConnectedRegions(candidates, connectivity)
                # Each minimum area is a cheap size filter.
                for area in values["min_area_m2"]:
                    flood = regions.mask_at_least(min_px[area])
                    params = dict(focal_radius_m=radius,
                                  max_slope_deg=max_slope,
                                  water_buffer_m=buffer, k=k,
                                  min_area_m2=area)
                    # One row of sweep_results.csv.
                    row = dict(params, min_pixels=min_px[area],
                               threshold=thr, ndfi_mean=mean, ndfi_std=std,
                               rescale_min=lo, rescale_max=hi,
                               flood_area_m2=float(np.count_nonzero(flood)
                                                   * pixel_area),
                               n_regions=regions.count_at_least(
                                   min_px[area]))
                    # Agreement with the reference.
                    if ref is not None:
                        row.update(evaluate.agreement_metrics(
                            flood, ref, cloud, domain, pixel_area))
                    rows.append(row)
                    # Caller-side outputs (maps, frequencies).
                    if on_combination is not None:
                        flood_map = ndfi.encode_flood_map(flood, valid,
                                                          water_mask,
                                                          slope_ok)
                        on_combination(params, flood, flood_map)
        # e.g. the single-combination rerun of the best map.
        if not log_progress:
            continue
        # Linear estimate of the remaining time.
        elapsed = time.time() - t_sweep
        eta = elapsed / len(rows) * (n_total - len(rows))
        LOG.info("radius %g m: %d/%d combinations (%s for this radius, ~%s "
                 "remaining)", radius, len(rows), n_total,
                 format_duration(time.time() - t0), format_duration(eta))
    return rows


def select_best_row(rows, metric):
    """Return the row with the highest value of a metric.

    Parameters
    ----------
    rows : list of dict
        Sweep rows.
    metric : str
        Column to maximize.

    Returns
    -------
    dict or None
        The best row (NaN never wins; the first row wins ties), or None if
        the metric is unavailable everywhere.
    """
    # Metric per row; missing or NaN values can never win.
    scores = [r.get(metric, float("nan")) for r in rows]
    scores = [-np.inf if (s is None or np.isnan(s)) else s for s in scores]
    if not np.isfinite(max(scores)):
        return None
    # argmax returns the first maximum.
    return rows[int(np.argmax(scores))]


# --------------------------------------------------------------------------
# Workflow
# --------------------------------------------------------------------------
def run_workflow(config):
    """Run the complete flood-mapping workflow (including the sweep).

    Progress is logged with timestamps to the console (command line) and
    always to ``<output_dir>/run.log``.

    Parameters
    ----------
    config : str, pathlib.Path or dict
        YAML path or configuration dictionary (see
        :data:`DEFAULT_CONFIG`).

    Returns
    -------
    dict
        Summary also written to ``summary.json`` in the output folder.

    Raises
    ------
    ValueError
        For invalid settings (checked before any heavy processing).
    FileNotFoundError
        If a configured input is missing.
    """
    cfg = load_config(config)
    # Both stacks of scans are required.
    pre_paths = _as_list(cfg["pre_flood"])
    post_paths = _as_list(cfg["post_flood"])
    if not pre_paths or not post_paths:
        raise ValueError(
            "at least one pre_flood and one post_flood image are required")
    # Validate the options early.
    if cfg["ndfi"]["mode"] not in ndfi.MODES:
        raise ValueError(f"ndfi.mode must be one of {ndfi.MODES}")
    if cfg["outputs"]["select_by"] not in evaluate.METRICS:
        raise ValueError(
            f"outputs.select_by must be one of {evaluate.METRICS}")
    # Water sources, validated before any processing.
    wcfg = cfg["ancillary"]["water"]
    sources = ([wcfg.get("source")]
               + [e.get("source") for e in (wcfg.get("extra") or [])])
    for src in sources:
        removed = src in water.REMOVED_SOURCES
        unknown = src is not None and src not in water.SOURCES
        if removed or unknown:
            raise ValueError(
                f"ancillary.water source {src!r} is not available; use one "
                f"of {water.SOURCES} (C-CAP image-service, NAIP and JRC "
                "water masking were removed)")
    # Expanded sweep (validates the specs).
    values = expand_sweep(cfg)
    # Fail before any heavy processing.
    _check_inputs_exist(cfg)
    # Output folder and its run.log.
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    handler = attach_log_file(out_dir / "run.log")
    try:
        return _run_pipeline(cfg, values, pre_paths, post_paths, out_dir)
    except Exception:
        # Keep the traceback in run.log too.
        LOG.exception("run failed")
        raise
    finally:
        detach_log_file(handler)


def _run_pipeline(cfg, values, pre_paths, post_paths, out_dir):
    """Run the eight workflow steps (body of :func:`run_workflow`).

    Parameters
    ----------
    cfg : dict
        Complete configuration.
    values : dict
        Expanded sweep (see :func:`expand_sweep`).
    pre_paths, post_paths : list of str
        Reference and flood scans.
    out_dir : pathlib.Path
        Output folder (exists; logging is set up).

    Returns
    -------
    dict
        Run summary (also written to ``summary.json``).
    """
    t_start = time.time()
    # Output and ancillary settings, NDFI mode.
    outs, anc = cfg["outputs"], cfg["ancillary"]
    mode = cfg["ndfi"]["mode"]
    # Number of parameter combinations.
    n_comb = int(np.prod([len(v) for v in values.values()]))
    # Run record, written to summary.json at the end.
    summary = {"config": cfg, "warnings": [], "images": [], "outputs": {},
               "n_combinations": n_comb}

    def warn(message):
        """Log a warning now and keep it for the summary.

        Parameters
        ----------
        message : str
            Warning text.
        """
        LOG.warning(message)
        summary["warnings"].append(message)

    LOG.info("capella_flood %s | output folder: %s", __version__, out_dir)
    LOG.info("inputs: %d pre-flood scan(s), %d post-flood scan(s); NDFI "
             "mode %s; %d parameter combination(s)", len(pre_paths),
             len(post_paths), mode, n_comb)

    # ---- 1. Scan headers and metadata ----------------------------------
    with _LoggedStep(1, "Reading scan headers and Capella metadata"):
        # (header, info, calibrate) per scan.
        opened = [inspect_sar_scan(p, cfg) for p in pre_paths + post_paths]
        summary["images"] = [info for _, info, _ in opened]
        # File names as labels for messages.
        names = [Path(p).name for p in pre_paths + post_paths]
        roles = ["pre"] * len(pre_paths) + ["post"] * len(post_paths)
        for role, name, info in zip(roles, names, summary["images"]):
            LOG.info("%-4s %s: %d x %d px at %.2f m, %s, pol %s, incidence "
                     "%s deg, %s, scale factor %s", role, name,
                     *info["native_shape"], info["native_pixel_size"][0],
                     info["input_scale"], info["polarization"],
                     info["incidence_angle"], info["start_time"],
                     info["scale_factor"])
        # Geometry checks.
        for w in raster.check_scan_compatibility(
                summary["images"], names,
                cfg["max_incidence_difference_deg"]):
            warn(w)

    # ---- 2. Analysis grid ----------------------------------------------
    with _LoggedStep(2, "Defining the common analysis grid"):
        transform, shape, crs = grid.compute_common_grid(
            [h for h, _, _ in opened], cfg["resolution_m"])
        epsg = raster.epsg_from_crs(crs)
        # Metres are assumed everywhere below.
        if grid.is_geographic_crs(crs):
            raise ValueError("analysis grid is geographic (degrees); use "
                             "projected (e.g. UTM) inputs")
        # Downloads and vectors are placed with the built-in UTM
        # projection, which raises here if the grid is not WGS84 / UTM.
        if (anc["dem"].get("source") in ("usgs_3dep", "copernicus_glo30")
                or anc["water"].get("source") in ("nhd", "vector")):
            grid.utm_zone_from_epsg(epsg)
        pixel_size = (abs(transform[1]), abs(transform[5]))
        n_px = shape[0] * shape[1]
        # Grid record.
        summary["grid"] = dict(transform=list(transform), shape=list(shape),
                               epsg=epsg, pixel_size_m=list(pixel_size))
        (out_dir / "grid.json").write_text(
            json.dumps(summary["grid"], indent=2))
        LOG.info("grid: %d x %d px at %.2f m (%.2f x %.2f km, EPSG:%s), "
                 "%.1f M pixels, ~%.1f GB working memory", shape[0],
                 shape[1], pixel_size[0], shape[1] * pixel_size[0] / 1e3,
                 shape[0] * pixel_size[1] / 1e3, epsg, n_px / 1e6,
                 n_px * 40 / 1e9)
        LOG.info("the grid is the overlap of the scans' bounding "
                 "rectangles; Capella footprints are tilted inside their "
                 "rectangles, so part of the grid has no data in either "
                 "scan")

    # ---- 3. Calibrate + average each scan; build the composites --------
    with _LoggedStep(3, "Calibrating and averaging scans onto the grid"):
        # Running composites: mean of the pre scans, min of the post scans.
        before = ndfi.TemporalComposite("mean")
        after = ndfi.TemporalComposite("min")
        # Valid grid pixels per scan.
        footprint = {}
        scans = zip(pre_paths + post_paths, names, opened)
        for i, (path, name, (header, _, calibrate)) in enumerate(scans):
            t0 = time.time()
            # Streamed calibration + averaging.
            sigma0 = _average_scan_onto_grid(path, header, calibrate,
                                             transform, shape, crs)
            valid = np.isfinite(sigma0)
            # Native pixels averaged into each grid pixel.
            looks = ((pixel_size[0] * pixel_size[1])
                     / (header.res[0] * header.res[1]))
            if valid.any():
                median_db = 10 * np.log10(np.nanmedian(sigma0))
            else:
                median_db = float("nan")
            LOG.info("%s: %.1f%% of grid covered, median sigma0 %.1f dB, "
                     "~%.0f native px averaged per grid px (%s)", name,
                     _percent_true(valid), median_db, looks,
                     format_duration(time.time() - t0))
            if not valid.any():
                raise ValueError(
                    f"{name} has no valid pixels on the analysis grid")
            footprint[name] = int(np.count_nonzero(valid))
            # Per-scan sigma0 on the grid.
            if outs["write_intermediates"]:
                _write_grid_raster(out_dir, f"sigma0_{Path(name).stem}.tif",
                                   transform, crs, sigma0)
            # GEE averages dB values; the linear mode keeps intensity.
            if mode == "db_abs":
                img = raster.intensity_to_db(sigma0)
            else:
                img = sigma0
            img[~valid] = np.nan
            # Update the right composite.
            (before if i < len(pre_paths) else after).add(img)
            # Free per-scan memory.
            del sigma0, img, valid
        mean_before, min_after = before.result(), after.result()
        del before, after

    # ---- 4. Ancillary layers -------------------------------------------
    title = (f"Preparing permanent water ({anc['water']['source']}) and "
             f"slope ({anc['dem']['source']})")
    with _LoggedStep(4, title):
        # Pixels covered by both the pre and the post composite.
        both = np.isfinite(mean_before) & np.isfinite(min_after)
        n_both = int(np.count_nonzero(both))
        share_of_footprints = ", ".join(f"{100 * n_both / n:.0f}% of {k}"
                                        for k, n in footprint.items())
        LOG.info("pre and post scans overlap on %.1f%% of the grid "
                 "rectangle, i.e. on %s of the scan footprints",
                 _percent_true(both), share_of_footprints)
        # {buffer: mask}, or None when water masking is off.
        water_masks = water.build_water_masks(
            anc["water"], transform, shape, crs, anc["cache_dir"],
            values["water_buffer_m"], pixel_size)
        if water_masks is not None:
            LOG.info("permanent water inside the scan overlap: %s", ", ".join(
                f"{100 * np.count_nonzero(m & both) / max(n_both, 1):.1f}% "
                f"(buffer {b:g} m)" for b, m in water_masks.items()))
        # Slope in degrees (None when off).
        slope = ancillary.slope_on_grid(anc["dem"], transform, shape, crs,
                                        anc["cache_dir"])
        if outs["write_intermediates"] and slope is not None:
            _write_grid_raster(out_dir, "slope_deg.tif", transform, crs,
                               slope)
        if slope is not None and not np.isfinite(slope).any():
            warn("no DEM data covers the grid; slope mask has no effect "
                 "(outside the US use ancillary.dem.source: "
                 "copernicus_glo30)")
        # Reference composite in dB (for the normalization in step 5).
        if mode == "db_abs":
            pre_db = mean_before
        else:
            pre_db = raster.intensity_to_db(mean_before)
        # The final mask(s) used by the sweep, for inspection.
        if water_masks is not None and outs["write_intermediates"]:
            for b, mask in water_masks.items():
                _write_grid_raster(out_dir, f"permanent_water_w{b:g}.tif",
                                   transform, crs, mask, np.uint8, 255)

    # ---- 5. Radiometric normalization and NDFI -------------------------
    with _LoggedStep(5, "Normalizing the scans radiometrically and "
                        "computing the NDFI"):
        norm_cfg = cfg["normalization"]
        # Flood composite in dB.
        if mode == "db_abs":
            post_db = min_after
        else:
            post_db = raster.intensity_to_db(min_after)
        LOG.info("median backscatter before normalization: pre %.1f dB, "
                 "post %.1f dB", float(np.nanmedian(pre_db[both])),
                 float(np.nanmedian(post_db[both])))
        # Relative radiometric normalization (references in
        # ndfi.estimate_radiometric_offset).
        if norm_cfg.get("enabled", True):
            # Pixels allowed in the estimate: covered by both scans ...
            stable = both.copy()
            # ... and not permanent water, using the most inclusive mask
            # (largest buffer).
            if water_masks is not None and norm_cfg.get("exclude_water",
                                                        True):
                stable &= ~water_masks[max(water_masks)]
            offset, info = ndfi.estimate_radiometric_offset(
                pre_db, post_db, stable, norm_cfg.get("method", "mode"))
            summary["normalization"] = info
            if offset is None:
                # Not enough stable land.
                warn(f"radiometric normalization skipped ({info['reason']})")
            else:
                LOG.info("post - pre difference over %d stable pixels: mode "
                         "%.2f dB, median %.2f dB (5-95%%: %.1f to %.1f dB)",
                         info["n_pixels"], info["mode_db"],
                         info["median_db"], info["p05_db"], info["p95_db"])
                if abs(offset) > norm_cfg.get("max_offset_db", 15.0):
                    # Implausible: refuse to apply it.
                    warn(f"estimated offset {offset:.1f} dB exceeds "
                         "max_offset_db; normalization not applied")
                else:
                    if mode == "db_abs":
                        # Composites in dB: subtract the offset.
                        min_after = min_after - np.float32(offset)
                    else:
                        # Linear power: divide by the offset factor.
                        min_after = min_after * np.float32(
                            10 ** (-offset / 10))
                    LOG.info("normalization: removed %+.2f dB from the "
                             "post-flood composite (%s method)", offset,
                             norm_cfg.get("method", "mode"))
                    # Large offsets deserve attention.
                    if abs(offset) > 3:
                        warn(f"the scans differ by {offset:+.1f} dB over "
                             "stable land; incidence angles explain about "
                             "1 dB at most, so check the calibration of "
                             "both products")
        else:
            LOG.info("radiometric normalization disabled "
                     "(normalization.enabled: false)")
        # The dB copies are no longer needed.
        del post_db, pre_db
        # abs() of positive dB is not monotonic: report how many pixels
        # are affected (worst of the two composites).
        if mode == "db_abs":
            frac = max(ndfi.positive_db_fraction(mean_before),
                       ndfi.positive_db_fraction(min_after))
            summary["positive_db_fraction"] = frac
            LOG.info("pixels at or above 0 dB: %.3f%%", 100 * frac)
            if frac > 0.001:
                warn(f"{100 * frac:.2f}% of pixels are >= 0 dB; abs(dB) "
                     "folds them - consider ndfi.mode: linear")
        # Hamidi et al. (2023) eq. 1; Cian et al. (2018) in linear mode.
        ndfi_raw = ndfi.compute_ndfi(mean_before, min_after, mode)
        mean, std = ndfi.scene_mean_std(ndfi_raw)
        LOG.info("NDFI mean %.3f, std %.3f (unchanged pixels should be near "
                 "0); flooded pixels are %s", mean, std,
                 ndfi.FLOOD_DIRECTION[mode])
        # Composites and raw index.
        if outs["write_intermediates"]:
            _write_grid_raster(out_dir, "mean_before.tif", transform, crs,
                               mean_before)
            _write_grid_raster(out_dir, "min_after_normalized.tif",
                               transform, crs, min_after)
            _write_grid_raster(out_dir, "ndfi_raw.tif", transform, crs,
                               ndfi_raw)
        # Only the index is needed from here on.
        del mean_before, min_after, both

    # ---- 6. Optional reference -----------------------------------------
    with _LoggedStep(6, "Loading the reference flood map"):
        reference, cloud = _load_reference_on_grid(cfg, transform, shape,
                                                   crs, pixel_size)
        if reference is None:
            LOG.info("no reference configured: agreement metrics and "
                     "'best' selection are skipped")
        else:
            cloud_note = ("" if cloud is None else
                          f"; clouds cover {_percent_true(cloud):.2f}%")
            LOG.info("reference flood/water covers %.2f%% of the grid%s",
                     _percent_true(reference), cloud_note)
            # Save the reference used.
            if outs["write_intermediates"]:
                _write_grid_raster(out_dir, "reference.tif", transform, crs,
                                   reference, np.uint8, 255)

    # ---- 7. Sweep ------------------------------------------------------
    with _LoggedStep(7, f"Sweeping {n_comb} parameter combination(s)"):
        # Describe the sweep.
        for key in SWEEP_KEYS:
            LOG.info("  %-17s %s", key,
                     ", ".join(f"{v:g}" for v in values[key]))
        # Per-pixel count of combinations that flag flood.
        if outs["frequency_map"] and n_comb > 1:
            freq = np.zeros(shape, dtype=np.uint16)
        else:
            freq = None
        # One map per combination?
        write_all = outs["write_maps"] == "all"
        # Settings shared by the sweep and the rerun of the best map.
        sweep_kw = dict(
            mode=mode,
            normalize_percentiles=cfg["ndfi"]["normalize_percentiles"],
            water_masks=water_masks, slope=slope,
            mask_missing_dem=anc["dem"].get("mask_missing", False),
            connectivity=cfg["connectivity"])

        def on_combination(params, flood, fmap):
            """Accumulate frequencies and write per-combination maps.

            Parameters
            ----------
            params : dict
                Parameters of the combination.
            flood : numpy.ndarray of bool
                Final flood pixels.
            fmap : numpy.ndarray of uint8
                Coded flood map.
            """
            if freq is not None:
                freq[flood] += 1
            if write_all:
                _write_grid_raster(out_dir / "maps",
                                   f"flood_{combination_tag(params)}.tif",
                                   transform, crs, fmap, np.uint8,
                                   ndfi.MASKED)

        def on_radius(radius, norm):
            """Save the smoothed, rescaled NDFI of each radius.

            Parameters
            ----------
            radius : float
                Focal radius (m).
            norm : numpy.ndarray
                Smoothed, rescaled NDFI.
            """
            if outs["write_intermediates"]:
                _write_grid_raster(out_dir, f"ndfi_norm_r{radius:g}.tif",
                                   transform, crs, norm)

        # All combinations.
        rows = run_sweep(ndfi_raw, pixel_size, values, reference=reference,
                         cloud=cloud, on_combination=on_combination,
                         on_radius=on_radius, **sweep_kw)
        # The results table (header from the first row).
        table = out_dir / "sweep_results.csv"
        with open(table, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary["outputs"]["sweep_results"] = str(table)
        # Range of flood areas across combinations.
        areas = [r["flood_area_m2"] for r in rows]
        LOG.info("flood area across combinations: %.3f to %.3f km2 (median "
                 "%.3f km2)", min(areas) / 1e6, max(areas) / 1e6,
                 float(np.median(areas)) / 1e6)
        if write_all:
            LOG.info("wrote %d flood maps to %s", len(rows), out_dir / "maps")
        if freq is not None:
            # Share of combinations that flag each pixel; NaN outside the
            # data.
            share = np.where(np.isfinite(ndfi_raw), freq / np.float32(n_comb),
                             np.nan)
            summary["outputs"]["flood_frequency"] = _write_grid_raster(
                out_dir, "flood_frequency.tif", transform, crs, share)
            km2_per_px = pixel_size[0] * pixel_size[1] / 1e6
            LOG.info("flagged in every combination: %.3f km2; in at least "
                     "half: %.3f km2",
                     np.count_nonzero(freq == n_comb) * km2_per_px,
                     np.count_nonzero(freq * 2 >= n_comb) * km2_per_px)

    # ---- 8. Best map and summary ---------------------------------------
    with _LoggedStep(8, "Writing the best map and the run summary"):
        # With a reference, the best row by the chosen metric; without
        # one, only a single-combination sweep has an obvious "best".
        if reference is not None:
            best = select_best_row(rows, outs["select_by"])
        else:
            best = rows[0] if n_comb == 1 else None
        summary["best"] = best
        if best is not None:
            by_note = (f" by {outs['select_by']}"
                       if reference is not None else "")
            metrics_note = "" if reference is None else "; " + ", ".join(
                f"{m} {best[m]:.1f}%"
                for m in ("Agr", "ToAgr", "precision", "F1"))
            LOG.info("best combination%s: %s -> flood area %.3f km2, "
                     "threshold %.4f%s", by_note,
                     ", ".join(f"{k}={best[k]:g}" for k in SWEEP_KEYS),
                     best["flood_area_m2"] / 1e6, best["threshold"],
                     metrics_note)
        elif outs["write_maps"] == "best":
            # Cannot choose without a reference.
            warn("several combinations and no reference: no single 'best' "
                 "map written; see flood_frequency.tif and "
                 "sweep_results.csv, or set outputs.write_maps: all")
        if best is not None and outs["write_maps"] in ("best", "all"):

            def keep_map(params, flood, fmap):
                """Write the chosen flood map.

                Parameters
                ----------
                params : dict
                    Parameters of the combination.
                flood : numpy.ndarray of bool
                    Final flood pixels (unused).
                fmap : numpy.ndarray of uint8
                    Coded flood map.
                """
                name = f"flood_best_{combination_tag(params)}.tif"
                summary["outputs"]["flood_map"] = _write_grid_raster(
                    out_dir, name, transform, crs, fmap, np.uint8,
                    ndfi.MASKED)

            # Deterministic rerun of one combination.
            run_sweep(ndfi_raw, pixel_size,
                      {k: [best[k]] for k in SWEEP_KEYS},
                      on_combination=keep_map, log_progress=False,
                      **sweep_kw)
        # Total time and the run record.
        summary["runtime_s"] = round(time.time() - t_start, 1)
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, default=str))
        for name, path in summary["outputs"].items():
            LOG.info("output %-16s %s", name, path)
    n_warn = len(summary["warnings"])
    LOG.info("finished in %s with %d warning(s)%s",
             format_duration(time.time() - t_start), n_warn,
             "" if not n_warn else " (listed in summary.json)")
    return summary


def main(argv=None):
    """Run the workflow from the command line.

    Parameters
    ----------
    argv : list of str, optional
        Arguments (default: ``sys.argv[1:]``).

    Returns
    -------
    int
        Exit code 0.
    """
    parser = argparse.ArgumentParser(
        description="Capella NDFI flood mapping with parameter sweeps")
    parser.add_argument("config", help="YAML configuration file")
    parser.add_argument("--example", action="store_true",
                        help="write an example configuration to CONFIG and "
                             "exit")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="debug logging (e.g. every file written)")
    args = parser.parse_args(argv)
    # Timestamped console output.
    configure_console_logging(args.verbose)
    # Template requested: write it and stop.
    if args.example:
        Path(args.config).write_text(EXAMPLE_CONFIG)
        LOG.info("wrote example configuration to %s", args.config)
        return 0
    # Run the pipeline (it logs its own results).
    run_workflow(args.config)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
