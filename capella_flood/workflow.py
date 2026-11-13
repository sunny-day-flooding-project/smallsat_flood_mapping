"""YAML-driven NDFI flood mapping with parameter sweeps.

Pipeline (module in brackets)::

    Capella GEO DN --calibrate--> sigma0 per scan            [raster]
      -> common grid, block averaging (multilooking)         [grid]
      -> mean(pre) / min(post) composites                    [ndfi]
      -> permanent water and slope                           [ancillary]
      -> remove the post - pre offset over stable land -> NDFI   [ndfi]
      -> sweep: focal radius x slope x water months x k x min area
           focal mean -> min-max -> mean - k std -> masks -> MMU   [ndfi]
      -> optional agreement with a reference flood map      [evaluate]

Run ``python -m capella_flood.workflow config.yaml``; write a commented
template with ``python -m capella_flood.workflow --example config.yaml``.

Sweeps
------
Every entry under ``sweep:`` accepts a single value, a list, or a range
``{start, stop, step}`` (inclusive). All combinations are evaluated. The
loops are nested so expensive work is done as rarely as possible: the NDFI
is smoothed once per radius, regions are labelled once per (radius, slope,
water months, k), and each minimum area is then a cheap size filter.
"""

from __future__ import annotations  # postpone annotation evaluation

import argparse  # command-line interface
import copy  # deep-copy default configuration
import csv  # sweep table
import itertools  # parameter combinations
import json  # summary output
import logging  # progress messages
import time  # run timing
from pathlib import Path  # filesystem paths

import numpy as np  # array maths
import yaml  # configuration files

from . import ancillary, evaluate, grid, ndfi, raster  # pipeline modules
from .raster import Raster  # raster container

LOG = logging.getLogger("capella_flood.workflow")  # explicit: __name__ is "__main__" under python -m
PACKAGE_LOGGER = logging.getLogger("capella_flood")  # parent of every module logger
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-24s | %(message)s"  # one consistent line format
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"  # timestamp format
N_STEPS = 8  # numbered workflow steps (see run_workflow)

SWEEP_KEYS = ("focal_radius_m", "max_slope_deg", "water_min_months", "k", "min_area_m2")  # loop order (outer -> inner)

DEFAULT_CONFIG = {
    "pre_flood": [],  # one or two reference GeoTIFFs
    "post_flood": [],  # the flood GeoTIFF(s)
    "output_dir": "flood_output",  # where results are written
    "input_scale": "auto",  # auto | capella_dn | amplitude | intensity | db
    "scale_factors": {},  # file name -> Capella scale factor override
    "nodata": None,  # extra nodata value for the SAR inputs
    "resolution_m": None,  # analysis grid spacing; None = coarsest input
    "ndfi": {
        "mode": "db_abs",  # db_abs (GEE code) | linear
        "normalize_percentiles": None,  # e.g. [0.5, 99.5] for robust rescaling
    },
    "normalization": {  # relative radiometric normalization of the flood composite
        "enabled": True,  # remove the scene-wide post - pre offset over stable land
        "method": "mode",  # mode (peak of the difference histogram) | median
        "exclude_water": True,  # leave permanent water out of the estimate
        "max_offset_db": 15.0,  # larger estimates are reported but not applied
    },
    "sweep": {  # value, list or {start, stop, step}
        "focal_radius_m": 50.0,  # GEE focal_mean radius (0 = no smoothing)
        "k": 1.5,  # equation (4) coefficient (paper default 1.5)
        "min_area_m2": 2500.0,  # minimum flood region (25 Sentinel-1 pixels)
        "max_slope_deg": 5.0,  # steeper terrain is masked
        "water_min_months": 4,  # JRC seasonality >= this is coarse permanent water (no effect for C-CAP pixels)
    },
    "connectivity": 8,  # region connectivity (GEE connectedPixelCount: 8)
    "ancillary": {
        "cache_dir": "~/.cache/capella_flood",  # downloaded tiles
        "water": {"source": "auto", "classes": None, "path": None,  # auto | ccap | naip | jrc_gsw | file | none
                  "url": None, "url_template": None,  # C-CAP endpoint / JRC template overrides
                  "naip": {"url": None,  # NAIP endpoint override
                           "ndwi_threshold": "otsu",  # "otsu" (within ndwi_bounds) or a number
                           "ndwi_bounds": [0.1, 0.5],  # plausible range for the Otsu threshold
                           "min_area_m2": 100.0,  # smaller water specks / land holes removed
                           "smoothing_m": 0.0},  # optional focal mean of NDWI before thresholding
                  "refine": {"enabled": False,  # optionally re-place the shoreline with the pre-flood scan
                             "buffer_m": 60.0,  # shoreline band half-width (two JRC pixels)
                             "smoothing_m": 3.0,  # focal mean before thresholding
                             "min_area_m2": 100.0,  # smaller water specks / land holes removed
                             "min_contrast_db": 3.0}},  # minimum water / land contrast
        "dem": {"source": "usgs_3dep", "path": None, "url_template": None,  # usgs_3dep | copernicus_glo30 | file | none
                "resolution_m": None, "mask_missing": False},  # DEM spacing; mask pixels without DEM
    },
    "reference": {
        "mask": None,  # binary flood raster (1 = flood)
        "mndwi": None,  # or an MNDWI raster
        "mndwi_threshold": 0.4,  # MNDWI water threshold
        "cloud_mask": None,  # binary cloud raster (1 = cloud)
        "min_area_m2": 2500.0,  # minimum region in the MNDWI reference
    },
    "outputs": {
        "write_maps": "best",  # best | all | none
        "select_by": "ToAgr",  # metric that defines "best" (needs a reference)
        "frequency_map": True,  # share of combinations flagging each pixel
        "write_intermediates": True,  # aligned scans, composites, NDFI, ancillary layers
    },
    "max_incidence_difference_deg": 5.0,  # geometry compatibility warning level
}

EXAMPLE_CONFIG = """\
# Capella NDFI flood mapping (Hamidi et al. 2023 workflow) - example configuration
pre_flood:                      # one or two non-flooded reference scans
  - data/CAPELLA_pre.tif
post_flood:                     # the flood scan
  - data/CAPELLA_post.tif
output_dir: results/event1
input_scale: auto               # auto | capella_dn | amplitude | intensity | db
scale_factors: {}               # e.g. {CAPELLA_post.tif: 0.000123} if metadata is missing
resolution_m: 2.0               # analysis grid; averaging to coarser pixels reduces speckle

ndfi:
  mode: db_abs                  # db_abs = GEE code; linear = Cian et al. (2018) form

normalization:                  # remove the scene-wide brightness offset between the scans
  enabled: true
  method: mode                  # mode (robust to large floods) | median

sweep:                          # single value, list, or {start, stop, step} (inclusive)
  focal_radius_m: [25, 50, 75]  # NDFI focal-mean radius (0 = none)
  k: {start: 0.5, stop: 2.0, step: 0.1}
  min_area_m2: [500, 1000, 2500]
  max_slope_deg: 5

ancillary:
  cache_dir: ~/.cache/capella_flood
  water:
    source: auto                # C-CAP 1 m, else NAIP 0.6 m NDWI, else JRC 30 m | ccap | naip | jrc_gsw | file | none
    naip: {ndwi_threshold: otsu, min_area_m2: 100}
  dem: {source: usgs_3dep}      # usgs_3dep (US) | copernicus_glo30 (global) | file (path:) | none

reference:                      # optional; enables agreement metrics and "best" selection
  mask: null                    # binary flood raster, 1 = flood
  mndwi: null                   # or an MNDWI raster (water if > mndwi_threshold)
  cloud_mask: null

outputs:
  write_maps: best              # best | all | none
  select_by: ToAgr              # Agr | ToAgr | precision | F1
"""


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def _formatter():
    """Formatter shared by the console and the run log."""
    return logging.Formatter(LOG_FORMAT, LOG_DATEFMT)  # timestamp | level | module | message


def configure_console_logging(verbose=False):
    """Send package log messages to the console (used by the command line).

    Parameters
    ----------
    verbose : bool, default False
        Include DEBUG messages.
    """
    PACKAGE_LOGGER.setLevel(logging.DEBUG if verbose else logging.INFO)  # package verbosity
    if not any(getattr(h, "_capella_console", False) for h in PACKAGE_LOGGER.handlers):  # add only once
        handler = logging.StreamHandler()  # stderr
        handler.setFormatter(_formatter())  # consistent format
        handler._capella_console = True  # mark as ours
        PACKAGE_LOGGER.addHandler(handler)


def _attach_run_log(out_dir):
    """Write every package message of this run to ``<out_dir>/run.log``; returns the handler."""
    if PACKAGE_LOGGER.level == logging.NOTSET:  # library use without console set-up
        PACKAGE_LOGGER.setLevel(logging.INFO)  # still record INFO messages in the file
    handler = logging.FileHandler(Path(out_dir) / "run.log", mode="w", encoding="utf-8")  # fresh log per run
    handler.setFormatter(_formatter())  # same format as the console
    PACKAGE_LOGGER.addHandler(handler)  # attach to the package logger
    return handler


def _duration(seconds):
    """Human-readable duration, e.g. ``"2 min 05 s"``."""
    m, s = divmod(int(round(seconds)), 60)  # minutes and seconds
    return f"{m} min {s:02d} s" if m else f"{seconds:.1f} s"


class _Step:
    """Log the start, duration and failure of one numbered workflow step."""

    def __init__(self, index, title):
        self.index, self.title = index, title  # step number and description

    def __enter__(self):
        LOG.info("[%d/%d] %s", self.index, N_STEPS, self.title)  # step start
        self.t0 = time.time()  # step timer
        return self

    def __exit__(self, exc_type, exc, tb):
        took = _duration(time.time() - self.t0)  # elapsed time
        if exc_type is None:  # step succeeded
            LOG.info("[%d/%d] done in %s", self.index, N_STEPS, took)
        else:  # step failed: record why before the exception propagates
            LOG.error("[%d/%d] %s failed after %s: %s", self.index, N_STEPS, self.title, took, exc)
        return False  # never swallow exceptions


def _pct(mask):
    """Percentage of True pixels in a boolean array."""
    return 100.0 * np.count_nonzero(mask) / max(np.size(mask), 1)


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
def _deep_merge(base, override):
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)  # never modify the defaults
    for key, value in (override or {}).items():  # each user setting
        if isinstance(value, dict) and isinstance(out.get(key), dict):  # nested section
            out[key] = _deep_merge(out[key], value)
        else:  # plain value replaces the default
            out[key] = value
    return out


def _as_list(value):
    """Wrap a single path in a list."""
    if value is None:  # nothing given
        return []
    return [value] if isinstance(value, (str, Path)) else list(value)  # normalize


def load_config(path_or_dict):
    """Load a YAML file (or dict) and fill in defaults.

    Relative paths are resolved against the YAML file's folder.

    Returns
    -------
    dict
        Complete configuration.
    """
    if isinstance(path_or_dict, dict):  # already parsed
        return _deep_merge(DEFAULT_CONFIG, path_or_dict)
    path = Path(path_or_dict)  # YAML location
    cfg = _deep_merge(DEFAULT_CONFIG, yaml.safe_load(path.read_text()) or {})  # merged settings
    base = path.parent  # folder for relative paths

    def fix(p):
        """Resolve one path relative to the YAML folder."""
        if p is None:  # optional path not given
            return None
        p = Path(p).expanduser()  # expand ~
        return str(p if p.is_absolute() else base / p)

    cfg["pre_flood"] = [fix(p) for p in _as_list(cfg["pre_flood"])]  # reference scans
    cfg["post_flood"] = [fix(p) for p in _as_list(cfg["post_flood"])]  # flood scans
    cfg["output_dir"] = fix(cfg["output_dir"])  # output folder
    cfg["ancillary"]["cache_dir"] = fix(cfg["ancillary"]["cache_dir"])  # tile cache
    for key in ("water", "dem"):  # local ancillary files
        p = cfg["ancillary"][key].get("path")
        cfg["ancillary"][key]["path"] = [fix(x) for x in p] if isinstance(p, list) else fix(p)
    for key in ("mask", "mndwi", "cloud_mask"):  # reference rasters
        cfg["reference"][key] = fix(cfg["reference"][key])
    return cfg


def parse_values(spec):
    """Expand a sweep entry into a sorted list of values.

    Parameters
    ----------
    spec : scalar, list or dict
        ``1.5``, ``[25, 50]`` or ``{start: 0.5, stop: 2.0, step: 0.1}``
        (inclusive, free of floating-point drift).

    Returns
    -------
    list of float
        Unique values in ascending order.
    """
    if isinstance(spec, dict):  # inclusive range
        start, stop, step = float(spec["start"]), float(spec["stop"]), float(spec["step"])  # range bounds
        if step <= 0 or stop < start:  # invalid range
            raise ValueError(f"invalid range {spec}")
        n = int(round((stop - start) / step))  # number of steps
        values = [round(start + i * step, 10) for i in range(n + 1)]  # rounded grid
    elif isinstance(spec, (list, tuple)):  # explicit values
        values = [float(v) for v in spec]
    else:  # single value
        values = [float(spec)]
    return sorted(set(values))  # unique, ascending


def sweep_values(cfg):
    """Value lists of all sweep parameters, in loop order."""
    return {key: parse_values(cfg["sweep"][key]) for key in SWEEP_KEYS}  # expand every entry


def _check_inputs_exist(cfg):
    """Fail fast if any configured input file is missing."""
    paths = _as_list(cfg["pre_flood"]) + _as_list(cfg["post_flood"])  # SAR scans
    for key in ("water", "dem"):  # local ancillary files
        if cfg["ancillary"][key].get("source") == "file":
            paths += _as_list(cfg["ancillary"][key].get("path"))
    paths += [cfg["reference"][k] for k in ("mask", "mndwi", "cloud_mask")]  # reference rasters
    missing = [str(p) for p in paths if p and not Path(p).exists()]  # configured but absent
    if missing:  # report all of them at once
        raise FileNotFoundError("configured input files not found:\n  " + "\n  ".join(missing))


# --------------------------------------------------------------------------
# SAR input
# --------------------------------------------------------------------------
def open_sar(path, cfg):
    """Inspect one SAR scan and build its calibration function.

    Only the header (and, for floating-point files, a small sample of rows)
    is read, so this is cheap even for multi-gigabyte scans.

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
    """
    header = raster.read_header(path)  # georeferencing without pixels
    meta = raster.read_capella_metadata(header, path)  # embedded or sidecar metadata
    scale = cfg["input_scale"]  # representation of the pixel values
    if scale == "auto":  # infer from dtype, or from a sample of rows for float files
        if np.issubdtype(header.meta["dtype"], np.integer):  # Capella GEO/GEC DN
            scale = "capella_dn"
        else:  # dB files contain negative values
            mid = header.shape[0] // 2  # sample around the image centre
            with raster.RowReader(path) as rd:  # read only the sample
                sample = rd.read(max(0, mid - 256), min(header.shape[0], mid + 256))
            scale = raster.infer_input_scale(sample)
    sf = cfg["scale_factors"].get(Path(path).name, raster.scale_factor(meta))  # config override first
    if scale == "capella_dn" and sf is None:  # fail now rather than mid-run
        raise ValueError(f"{path}: no Capella scale_factor in metadata; set scale_factors in the config")
    file_nodata = header.nodata  # nodata declared in the file

    def calibrate(raw):
        """Raw pixel block -> float32 sigma0 with NaN nodata."""
        valid = Raster(raw, header.transform, nodata=file_nodata).valid_mask()  # finite and != file nodata
        if cfg["nodata"] is not None:  # extra user nodata value
            valid &= raw != cfg["nodata"]
        if scale == "capella_dn" and file_nodata is None:  # Capella fills outside the footprint with 0
            valid &= raw != 0
        sigma0 = raster.to_sigma0(raw, scale, sf)  # linear intensity (float32)
        valid &= np.isfinite(sigma0) & (sigma0 > 0)  # dB needs strictly positive power
        sigma0[~valid] = np.nan  # NaN marks nodata from here on
        return sigma0

    info = dict(path=str(path), input_scale=scale, scale_factor=sf, native_shape=list(header.shape),
                native_pixel_size=list(header.res), **raster.acquisition_summary(meta))  # provenance
    return header, info, calibrate


def load_sar(path, cfg):
    """Read one whole SAR scan and calibrate it (small images / tests).

    Returns
    -------
    raster : Raster
        float32 sigma0 with NaN nodata.
    info : dict
        As returned by :func:`open_sar`.
    """
    _, info, calibrate = open_sar(path, cfg)  # metadata and calibration
    src = raster.read_raster(path)  # all pixels
    return Raster(calibrate(src.data), src.transform, src.crs, float("nan"), src.description,
                  {"path": str(path)}), info


def _align_scan(path, header, calibrate, transform, shape, crs):
    """Calibrate and average one scan onto the analysis grid, streaming when possible."""
    if raster.same_crs(header.crs, crs) and header.is_north_up:  # block-wise path (normal case)
        with raster.RowReader(path) as rd:  # windowed reader
            return grid.resample_streaming(header, lambda r0, r1: calibrate(rd.read(r0, r1)),
                                           transform, shape, "average")  # never holds the full float image
    LOG.warning("%s uses another CRS; reprojecting in memory (needs ~3x the file size in RAM)", path)
    full = Raster(calibrate(raster.read_raster(path).data), header.transform, header.crs, float("nan"))  # whole scan
    return grid.resample(full, transform, shape, crs, "average").data  # rasterio reprojection


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------
def _write(out_dir, name, transform, crs, data, dtype=np.float32, nodata=float("nan")):
    """Write an array on the analysis grid as GeoTIFF and return its path."""
    path = Path(out_dir) / name  # output path
    raster.write_raster(path, Raster(np.asarray(data).astype(dtype), transform, crs, nodata), dtype)  # write
    LOG.debug("wrote %s (%.1f MB)", path.name, path.stat().st_size / 1e6)  # file-level detail
    return str(path)


def _tag(params):
    """Compact file-name tag of one parameter combination."""
    return (f"r{params['focal_radius_m']:g}_k{params['k']:g}_a{params['min_area_m2']:g}"
            f"_s{params['max_slope_deg']:g}_w{params['water_min_months']:g}")


def _load_reference(cfg, transform, shape, crs, pixel_size):
    """Reference flood map and cloud mask on the analysis grid (or None, None)."""
    ref_cfg = cfg["reference"]  # reference settings
    on_grid = lambda p, m: grid.warp_to_grid(raster.read_raster(p), transform, shape, crs, m).data  # helper
    cloud = None  # optional cloud mask
    if ref_cfg["cloud_mask"]:  # 1 = cloud
        cloud = np.nan_to_num(on_grid(ref_cfg["cloud_mask"], "nearest").astype(np.float32)) == 1
    if ref_cfg["mask"]:  # binary reference
        return np.nan_to_num(on_grid(ref_cfg["mask"], "nearest").astype(np.float32)) == 1, cloud
    if ref_cfg["mndwi"]:  # optical water from MNDWI
        min_px = ndfi.min_pixels_for_area(ref_cfg["min_area_m2"], pixel_size)  # reference MMU
        water = evaluate.reference_from_mndwi(on_grid(ref_cfg["mndwi"], "bilinear"), ref_cfg["mndwi_threshold"],
                                              cloud, min_px)
        return water, cloud
    return None, cloud  # no reference configured


def _permanent_water(seasonality, pre_db, pixel_size, months_values, water_cfg):
    """Permanent-water mask for each ``water_min_months`` value, refined with the pre-flood scan.

    Parameters
    ----------
    seasonality : numpy.ndarray of uint8
        Months-of-water layer on the grid (255 = no data).
    pre_db : numpy.ndarray
        Pre-flood composite in dB (NaN = no data).
    pixel_size : tuple of float
        Grid spacing in metres.
    months_values : list of float
        Swept ``water_min_months`` values.
    water_cfg : dict
        ``ancillary.water`` settings (``refine`` may be a bool or a dict).

    Returns
    -------
    dict
        ``{months: bool mask}``.
    """
    ref = water_cfg.get("refine", False)  # refinement settings (off by default)
    ref = {"enabled": bool(ref)} if not isinstance(ref, dict) else ref  # accept refine: true / false
    out = {}  # mask per months value
    for months in months_values:  # each swept threshold
        coarse = ndfi.permanent_water_mask(seasonality, months)  # coarse mask
        if not ref.get("enabled", False):  # refinement switched off
            LOG.info("permanent water (>= %g months): %.2f%% of the grid", months, _pct(coarse))
            out[months] = coarse
            continue
        mask, info = ancillary.refine_water_with_sar(
            coarse, pre_db, pixel_size, buffer_m=ref.get("buffer_m", 60.0), smoothing_m=ref.get("smoothing_m", 3.0),
            min_area_m2=ref.get("min_area_m2", 100.0), min_contrast_db=ref.get("min_contrast_db", 3.0))  # refine
        if info["applied"]:  # describe what the refinement did
            LOG.info("permanent water (>= %g months): %.2f%% -> %.2f%% of the grid after shoreline refinement "
                     "(band %.1f%% of grid, Otsu threshold %.1f dB, water %.1f dB vs land %.1f dB, %.2f%% relabelled)",
                     months, _pct(coarse), _pct(mask), info["band_pct"], info["threshold_db"],
                     info["dark_mean_db"], info["bright_mean_db"], info["changed_pct"])
        else:  # coarse mask kept
            LOG.warning("permanent water (>= %g months): shoreline refinement skipped (%s); using the coarse mask",
                        months, info["reason"])
        out[months] = mask
    return out


# --------------------------------------------------------------------------
# Sweep
# --------------------------------------------------------------------------
def run_sweep(ndfi_raw, pixel_size, values, *, mode="db_abs", normalize_percentiles=None, water_masks=None,
              slope=None, mask_missing_dem=False, reference=None, cloud=None, connectivity=8,
              on_combination=None, on_radius=None, log_progress=True):
    """Evaluate every parameter combination on one NDFI image.

    Parameters
    ----------
    ndfi_raw : numpy.ndarray
        Unsmoothed NDFI (NaN = no data).
    pixel_size : tuple of float
        ``(xres, yres)`` in metres.
    values : dict
        Value lists for :data:`SWEEP_KEYS` (see :func:`sweep_values`).
    mode : {"db_abs", "linear"}, default "db_abs"
        NDFI domain (sets the flood direction).
    normalize_percentiles : tuple of float, optional
        Robust min-max rescaling (see :func:`ndfi.minmax_normalize`).
    water_masks : dict, optional
        Permanent-water mask (bool array) for each ``water_min_months``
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
        ``on_combination(params, flood, flood_map)`` for every combination
        (e.g. to write maps or accumulate frequencies).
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
    direction = ndfi.FLOOD_DIRECTION[mode]  # flooded side of the threshold
    pixel_area = abs(pixel_size[0] * pixel_size[1])  # m^2 per pixel
    min_px = {a: ndfi.min_pixels_for_area(a, pixel_size) for a in values["min_area_m2"]}  # MMU in pixels
    waters = {m: (None if water_masks is None else water_masks[m]) for m in values["water_min_months"]}  # per months
    slopes = {s: (None if slope is None else ndfi.slope_ok_mask(slope, s, mask_missing_dem))
              for s in values["max_slope_deg"]}  # slope mask per angle
    rows = []  # results table
    n_total = int(np.prod([len(v) for v in values.values()]))  # combinations to evaluate
    t_sweep = time.time()  # sweep timer for the ETA
    for radius in values["focal_radius_m"]:  # outermost: the expensive smoothing
        t0 = time.time()  # timing for progress messages
        norm, lo, hi = ndfi.minmax_normalize(ndfi.focal_mean(ndfi_raw, radius, pixel_size),
                                             normalize_percentiles)  # GEE focal_mean + unitScale
        valid = np.isfinite(norm)  # pixels with an index value
        mean, std = ndfi.scene_stats(norm)  # scene statistics for equation (4)
        if on_radius is not None:  # e.g. write the smoothed index
            on_radius(radius, norm)
        for max_slope, months in itertools.product(values["max_slope_deg"], values["water_min_months"]):  # masks
            water, slope_ok = waters[months], slopes[max_slope]  # masks for this combination
            domain = valid if slope_ok is None else (valid & slope_ok)  # evaluated (not masked) pixels
            ref = None if reference is None else (reference & ~water if water is not None else reference)  # new water only
            for k in values["k"]:  # threshold coefficients
                thr = ndfi.threshold_value(mean, std, k, direction)  # equation (4)
                regions = ndfi.Regions(ndfi.flood_candidates(norm, thr, direction, valid, water, slope_ok),
                                       connectivity)  # label once per threshold
                for area in values["min_area_m2"]:  # cheap size filters
                    flood = regions.keep(min_px[area])  # final flood pixels
                    params = dict(focal_radius_m=radius, max_slope_deg=max_slope, water_min_months=months,
                                  k=k, min_area_m2=area)  # this combination
                    row = dict(params, min_pixels=min_px[area], threshold=thr, ndfi_mean=mean, ndfi_std=std,
                               rescale_min=lo, rescale_max=hi,
                               flood_area_m2=float(np.count_nonzero(flood) * pixel_area),
                               n_regions=regions.count(min_px[area]))  # table row
                    if ref is not None:  # agreement with the reference
                        row.update(evaluate.agreement_metrics(flood, ref, cloud, domain, pixel_area))
                    rows.append(row)  # store the row
                    if on_combination is not None:  # caller-side outputs
                        on_combination(params, flood, ndfi.flood_map(flood, valid, water, slope_ok))
        if not log_progress:  # e.g. the single-combination rerun of the best map
            continue
        elapsed = time.time() - t_sweep  # time so far
        eta = elapsed / len(rows) * (n_total - len(rows))  # linear estimate of the remaining time
        LOG.info("radius %g m: %d/%d combinations (%s for this radius, ~%s remaining)", radius, len(rows),
                 n_total, _duration(time.time() - t0), _duration(eta))  # progress
    return rows


def best_row(rows, metric):
    """Row with the highest ``metric`` (NaN never wins; first row on ties), or None."""
    scores = [r.get(metric, float("nan")) for r in rows]  # metric per row
    scores = [-np.inf if (s is None or np.isnan(s)) else s for s in scores]  # NaN never wins
    if not np.isfinite(max(scores)):  # metric unavailable everywhere
        return None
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
        YAML path or configuration dictionary (see :data:`DEFAULT_CONFIG`).

    Returns
    -------
    dict
        Summary also written to ``summary.json`` in the output folder.
    """
    cfg = load_config(config)  # complete configuration
    pre_paths, post_paths = _as_list(cfg["pre_flood"]), _as_list(cfg["post_flood"])  # inputs
    if not pre_paths or not post_paths:  # both stacks are required
        raise ValueError("at least one pre_flood and one post_flood image are required")
    if cfg["ndfi"]["mode"] not in ndfi.MODES:  # validate early
        raise ValueError(f"ndfi.mode must be one of {ndfi.MODES}")
    if cfg["outputs"]["select_by"] not in evaluate.METRICS:  # validate early
        raise ValueError(f"outputs.select_by must be one of {evaluate.METRICS}")
    values = sweep_values(cfg)  # expanded sweep (validates the specs)
    _check_inputs_exist(cfg)  # fail before any heavy processing
    out_dir = Path(cfg["output_dir"])  # output folder
    out_dir.mkdir(parents=True, exist_ok=True)  # create it
    handler = _attach_run_log(out_dir)  # run.log next to the results
    try:
        return _run(cfg, values, pre_paths, post_paths, out_dir)  # the actual work
    except Exception:  # keep the traceback in run.log too
        LOG.exception("run failed")
        raise
    finally:
        PACKAGE_LOGGER.removeHandler(handler)  # do not leak handlers across runs
        handler.close()


def _run(cfg, values, pre_paths, post_paths, out_dir):
    """Body of :func:`run_workflow` (logging already set up)."""
    t_start = time.time()  # total run time
    outs, anc = cfg["outputs"], cfg["ancillary"]  # output and ancillary settings
    mode = cfg["ndfi"]["mode"]  # db_abs or linear
    n_comb = int(np.prod([len(v) for v in values.values()]))  # number of combinations
    summary = {"config": cfg, "warnings": [], "images": [], "outputs": {}, "n_combinations": n_comb}  # run record

    def warn(message):
        """Log a warning now and keep it for the summary."""
        LOG.warning(message)
        summary["warnings"].append(message)

    LOG.info("capella_flood %s | output folder: %s", __import__("capella_flood").__version__, out_dir)
    LOG.info("inputs: %d pre-flood scan(s), %d post-flood scan(s); NDFI mode %s; %d parameter combination(s)",
             len(pre_paths), len(post_paths), mode, n_comb)

    # 1. scan headers and metadata --------------------------------------------------
    with _Step(1, "Reading scan headers and Capella metadata"):
        opened = [open_sar(p, cfg) for p in pre_paths + post_paths]  # (header, info, calibrate) per scan
        summary["images"] = [info for _, info, _ in opened]  # provenance
        names = [Path(p).name for p in pre_paths + post_paths]  # labels for messages
        for role, name, info in zip(["pre"] * len(pre_paths) + ["post"] * len(post_paths), names, summary["images"]):
            LOG.info("%-4s %s: %d x %d px at %.2f m, %s, pol %s, incidence %s deg, %s, scale factor %s", role, name,
                     *info["native_shape"], info["native_pixel_size"][0], info["input_scale"], info["polarization"],
                     info["incidence_angle"], info["start_time"], info["scale_factor"])
        for w in raster.compatibility_warnings(summary["images"], names, cfg["max_incidence_difference_deg"]):
            warn(w)  # geometry checks

    # 2. analysis grid --------------------------------------------------------------
    with _Step(2, "Defining the common analysis grid"):
        transform, shape, crs = grid.common_grid([h for h, _, _ in opened], cfg["resolution_m"])  # analysis grid
        epsg = raster.crs_epsg(crs)  # grid EPSG code
        if grid.is_geographic(crs):  # metres are assumed everywhere below
            raise ValueError("analysis grid is geographic (degrees); use projected (e.g. UTM) inputs")
        if any(anc[k].get("source") in ("jrc_gsw", "usgs_3dep", "copernicus_glo30") for k in ("water", "dem")):
            grid.utm_zone_from_epsg(epsg)  # downloaded tiles are warped with the built-in UTM projection
        pixel_size = (abs(transform[1]), abs(transform[5]))  # (xres, yres) in metres
        n_px = shape[0] * shape[1]  # grid size
        summary["grid"] = dict(transform=list(transform), shape=list(shape), epsg=epsg, pixel_size_m=list(pixel_size))
        (out_dir / "grid.json").write_text(json.dumps(summary["grid"], indent=2))  # grid record
        LOG.info("grid: %d x %d px at %.2f m (%.2f x %.2f km, EPSG:%s), %.1f M pixels, ~%.1f GB working memory",
                 shape[0], shape[1], pixel_size[0], shape[1] * pixel_size[0] / 1e3, shape[0] * pixel_size[1] / 1e3,
                 epsg, n_px / 1e6, n_px * 40 / 1e9)
        LOG.info("the grid is the overlap of the scans' bounding rectangles; Capella footprints are tilted inside "
                 "their rectangles, so part of the grid has no data in either scan")

    # 3. calibrate + average each scan; composites built incrementally --------------
    with _Step(3, "Calibrating and averaging scans onto the grid"):
        before, after = ndfi.Composite("mean"), ndfi.Composite("min")  # running composites
        footprint = {}  # valid grid pixels per scan
        for i, (path, name, (header, _, calibrate)) in enumerate(zip(pre_paths + post_paths, names, opened)):
            t0 = time.time()  # per-scan timer
            sigma0 = _align_scan(path, header, calibrate, transform, shape, crs)  # streamed calibration + averaging
            valid = np.isfinite(sigma0)  # pixels with data
            looks = (pixel_size[0] * pixel_size[1]) / (header.res[0] * header.res[1])  # native px per grid px
            LOG.info("%s: %.1f%% of grid covered, median sigma0 %.1f dB, ~%.0f native px averaged per grid px (%s)",
                     name, _pct(valid), 10 * np.log10(np.nanmedian(sigma0)) if valid.any() else float("nan"),
                     looks, _duration(time.time() - t0))
            if not valid.any():  # nothing usable
                raise ValueError(f"{name} has no valid pixels on the analysis grid")
            footprint[name] = int(np.count_nonzero(valid))  # footprint size on the grid
            if outs["write_intermediates"]:  # per-scan sigma0 on the grid
                _write(out_dir, f"sigma0_{Path(name).stem}.tif", transform, crs, sigma0)
            img = raster.intensity_to_db(sigma0) if mode == "db_abs" else sigma0  # GEE averages dB values
            img[~valid] = np.nan  # keep NaN nodata
            (before if i < len(pre_paths) else after).add(img)  # update the right composite
            del sigma0, img, valid  # free per-scan memory
        mean_before, min_after = before.result(), after.result()  # composites
        del before, after  # free the accumulators

    # 4. ancillary layers -----------------------------------------------------------
    with _Step(4, f"Preparing permanent water ({anc['water']['source']}) and slope ({anc['dem']['source']})"):
        both = np.isfinite(mean_before) & np.isfinite(min_after)  # pixels covered by pre and post scans
        n_both = int(np.count_nonzero(both))  # overlap size
        LOG.info("pre and post scans overlap on %.1f%% of the grid rectangle, i.e. on %s of the scan footprints",
                 _pct(both), ", ".join(f"{100 * n_both / n:.0f}% of {k}" for k, n in footprint.items()))
        seasonality = ancillary.water_seasonality(anc["water"], transform, shape, crs, anc["cache_dir"],
                                                  needed=both)  # water where the NDFI will exist
        slope = ancillary.slope(anc["dem"], transform, shape, crs, anc["cache_dir"])  # degrees
        if outs["write_intermediates"]:  # inspectable ancillary layers
            if seasonality is not None:
                _write(out_dir, "water_seasonality.tif", transform, crs, seasonality, np.uint8,
                       ancillary.WATER_NODATA)
            if slope is not None:
                _write(out_dir, "slope_deg.tif", transform, crs, slope)
        if slope is not None and not np.isfinite(slope).any():  # no DEM at all
            warn("no DEM data covers the grid; slope mask has no effect "
                 "(outside the US use ancillary.dem.source: copernicus_glo30)")
        pre_db = mean_before if mode == "db_abs" else raster.intensity_to_db(mean_before)  # reference in dB
        water_masks = None if seasonality is None else _permanent_water(seasonality, pre_db, pixel_size,
                                                                          values["water_min_months"], anc["water"])
        if water_masks is not None and outs["write_intermediates"]:  # final mask(s) used by the sweep
            for months, mask in water_masks.items():
                _write(out_dir, f"permanent_water_w{months:g}.tif", transform, crs, mask, np.uint8, 255)
        if anc["water"].get("source") == "ccap" and len(values["water_min_months"]) > 1:  # sweep has no effect
            warn("water_min_months is swept but has no effect with C-CAP water; drop it from the sweep")

    # 5. radiometric normalization and NDFI ------------------------------------------
    with _Step(5, "Normalizing the scans radiometrically and computing the NDFI"):
        norm_cfg = cfg["normalization"]  # relative radiometric normalization settings
        post_db = min_after if mode == "db_abs" else raster.intensity_to_db(min_after)  # flood composite in dB
        LOG.info("median backscatter before normalization: pre %.1f dB, post %.1f dB",
                 float(np.nanmedian(pre_db[both])), float(np.nanmedian(post_db[both])))
        if norm_cfg.get("enabled", True):  # relative radiometric normalization (refs in ndfi.radiometric_offset)
            stable = both.copy()  # pixels allowed in the estimate
            if water_masks is not None and norm_cfg.get("exclude_water", True):  # permanent water is not land
                stable &= ~water_masks[min(water_masks)]  # most inclusive water mask
            offset, info = ndfi.radiometric_offset(pre_db, post_db, stable, norm_cfg.get("method", "mode"))
            summary["normalization"] = info  # record the estimate
            if offset is None:  # not enough stable land
                warn(f"radiometric normalization skipped ({info['reason']})")
            else:
                LOG.info("post - pre difference over %d stable pixels: mode %.2f dB, median %.2f dB "
                         "(5-95%%: %.1f to %.1f dB)", info["n_pixels"], info["mode_db"], info["median_db"],
                         info["p05_db"], info["p95_db"])
                if abs(offset) > norm_cfg.get("max_offset_db", 15.0):  # implausible: refuse to apply
                    warn(f"estimated offset {offset:.1f} dB exceeds max_offset_db; normalization not applied")
                else:
                    if mode == "db_abs":  # composites are in dB
                        min_after = min_after - np.float32(offset)
                    else:  # linear power: divide by the offset factor
                        min_after = min_after * np.float32(10 ** (-offset / 10))
                    LOG.info("normalization: removed %+.2f dB from the post-flood composite (%s method)", offset,
                             norm_cfg.get("method", "mode"))
                    if abs(offset) > 3:  # large offsets deserve attention
                        warn(f"the scans differ by {offset:+.1f} dB over stable land; incidence angles explain "
                             "about 1 dB at most, so check the calibration of both products")
        else:
            LOG.info("radiometric normalization disabled (normalization.enabled: false)")
        del post_db, pre_db  # dB copies no longer needed
        if mode == "db_abs":  # abs() of positive dB is not monotonic
            frac = max(ndfi.positive_db_fraction(mean_before), ndfi.positive_db_fraction(min_after))  # worst case
            summary["positive_db_fraction"] = frac  # record it
            LOG.info("pixels at or above 0 dB: %.3f%%", 100 * frac)
            if frac > 0.001:  # more than 0.1 % of pixels
                warn(f"{100 * frac:.2f}% of pixels are >= 0 dB; abs(dB) folds them - consider ndfi.mode: linear")
        ndfi_raw = ndfi.compute_ndfi(mean_before, min_after, mode)  # Hamidi et al. (2023) eq. 1; Cian et al. (2018)
        mean, std = ndfi.scene_stats(ndfi_raw)  # raw index statistics
        LOG.info("NDFI mean %.3f, std %.3f (unchanged pixels should be near 0); flooded pixels are %s",
                 mean, std, ndfi.FLOOD_DIRECTION[mode])
        if outs["write_intermediates"]:  # composites and raw index
            _write(out_dir, "mean_before.tif", transform, crs, mean_before)
            _write(out_dir, "min_after_normalized.tif", transform, crs, min_after)
            _write(out_dir, "ndfi_raw.tif", transform, crs, ndfi_raw)
        del mean_before, min_after, both  # only the index is needed from here on

    # 6. optional reference ---------------------------------------------------------
    with _Step(6, "Loading the reference flood map"):
        reference, cloud = _load_reference(cfg, transform, shape, crs, pixel_size)  # reference flood map
        if reference is None:  # nothing configured
            LOG.info("no reference configured: agreement metrics and 'best' selection are skipped")
        else:
            LOG.info("reference flood/water covers %.2f%% of the grid%s", _pct(reference),
                     "" if cloud is None else f"; clouds cover {_pct(cloud):.2f}%")
            if outs["write_intermediates"]:  # save the reference used
                _write(out_dir, "reference.tif", transform, crs, reference, np.uint8, 255)

    # 7. sweep ----------------------------------------------------------------------
    with _Step(7, f"Sweeping {n_comb} parameter combination(s)"):
        for key in SWEEP_KEYS:  # describe the sweep
            LOG.info("  %-17s %s", key, ", ".join(f"{v:g}" for v in values[key]))
        freq = np.zeros(shape, dtype=np.uint16) if (outs["frequency_map"] and n_comb > 1) else None  # counts
        write_all = outs["write_maps"] == "all"  # one map per combination
        sweep_kw = dict(mode=mode, normalize_percentiles=cfg["ndfi"]["normalize_percentiles"], water_masks=water_masks,
                        slope=slope, mask_missing_dem=anc["dem"].get("mask_missing", False),
                        connectivity=cfg["connectivity"])  # shared sweep settings

        def on_combination(params, flood, fmap):
            """Accumulate frequencies and write per-combination maps."""
            if freq is not None:  # frequency of flood detection
                freq[flood] += 1
            if write_all:  # every map
                _write(out_dir / "maps", f"flood_{_tag(params)}.tif", transform, crs, fmap, np.uint8, ndfi.MASKED)

        def on_radius(radius, norm):
            """Save the smoothed, rescaled NDFI of each radius."""
            if outs["write_intermediates"]:
                _write(out_dir, f"ndfi_norm_r{radius:g}.tif", transform, crs, norm)

        rows = run_sweep(ndfi_raw, pixel_size, values, reference=reference, cloud=cloud,
                         on_combination=on_combination, on_radius=on_radius, **sweep_kw)  # all combinations
        table = out_dir / "sweep_results.csv"  # results table
        with open(table, "w", newline="") as fh:  # write the table
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))  # header from the first row
            writer.writeheader()
            writer.writerows(rows)
        summary["outputs"]["sweep_results"] = str(table)  # record the path
        areas = [r["flood_area_m2"] for r in rows]  # flood area per combination
        LOG.info("flood area across combinations: %.3f to %.3f km2 (median %.3f km2)", min(areas) / 1e6,
                 max(areas) / 1e6, float(np.median(areas)) / 1e6)
        if write_all:  # per-combination maps
            LOG.info("wrote %d flood maps to %s", len(rows), out_dir / "maps")
        if freq is not None:  # share of combinations that flag each pixel
            share = np.where(np.isfinite(ndfi_raw), freq / np.float32(n_comb), np.nan)  # NaN outside the data
            summary["outputs"]["flood_frequency"] = _write(out_dir, "flood_frequency.tif", transform, crs, share)
            LOG.info("flagged in every combination: %.3f km2; in at least half: %.3f km2",
                     np.count_nonzero(freq == n_comb) * pixel_size[0] * pixel_size[1] / 1e6,
                     np.count_nonzero(freq * 2 >= n_comb) * pixel_size[0] * pixel_size[1] / 1e6)

    # 8. best map and summary -------------------------------------------------------
    with _Step(8, "Writing the best map and the run summary"):
        best = best_row(rows, outs["select_by"]) if reference is not None else (rows[0] if n_comb == 1 else None)
        summary["best"] = best  # record the chosen combination
        if best is not None:  # describe the choice
            LOG.info("best combination%s: %s -> flood area %.3f km2, threshold %.4f%s",
                     f" by {outs['select_by']}" if reference is not None else "",
                     ", ".join(f"{k}={best[k]:g}" for k in SWEEP_KEYS), best["flood_area_m2"] / 1e6,
                     best["threshold"], "" if reference is None else
                     "; " + ", ".join(f"{m} {best[m]:.1f}%" for m in ("Agr", "ToAgr", "precision", "F1")))
        elif outs["write_maps"] == "best":  # cannot choose without a reference
            warn("several combinations and no reference: no single 'best' map written; "
                 "see flood_frequency.tif and sweep_results.csv, or set outputs.write_maps: all")
        if best is not None and outs["write_maps"] in ("best", "all"):  # rerun the chosen combination

            def keep_map(params, flood, fmap):
                """Write the chosen flood map."""
                summary["outputs"]["flood_map"] = _write(out_dir, f"flood_best_{_tag(params)}.tif", transform,
                                                         crs, fmap, np.uint8, ndfi.MASKED)

            run_sweep(ndfi_raw, pixel_size, {k: [best[k]] for k in SWEEP_KEYS}, on_combination=keep_map,
                      log_progress=False, **sweep_kw)  # deterministic rerun of one combination
        summary["runtime_s"] = round(time.time() - t_start, 1)  # total time
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))  # run record
        for name, path in summary["outputs"].items():  # key outputs
            LOG.info("output %-16s %s", name, path)
    LOG.info("finished in %s with %d warning(s)%s", _duration(time.time() - t_start), len(summary["warnings"]),
             "" if not summary["warnings"] else " (listed in summary.json)")
    return summary


def main(argv=None):
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Capella NDFI flood mapping with parameter sweeps")
    parser.add_argument("config", help="YAML configuration file")  # main input
    parser.add_argument("--example", action="store_true", help="write an example configuration to CONFIG and exit")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging (e.g. every file written)")
    args = parser.parse_args(argv)  # parse arguments
    configure_console_logging(args.verbose)  # timestamped console output
    if args.example:  # template requested
        Path(args.config).write_text(EXAMPLE_CONFIG)  # write the template
        LOG.info("wrote example configuration to %s", args.config)
        return 0
    run_workflow(args.config)  # run the pipeline (it logs its own results)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())
