"""Elevation (slope) tiles and the download cache (no Earth Engine).

Where this fits
---------------
The workflow needs two ancillary layers on the analysis grid: permanent
water (built from vector data in :mod:`capella_flood.water`) and terrain
slope (built here). This module provides

* the HTTPS download cache shared by the DEM tiles and the NHD water
  queries (:func:`download_cached`);
* the tile mosaicking used for elevation and local rasters
  (:func:`mosaic_on_grid`);
* the slope layer itself (:func:`slope_on_grid`).

Elevation sources
-----------------
==================  ======================  ==========  =====================
Source              Product                 Tiles       Name refers to
==================  ======================  ==========  =====================
``usgs_3dep``       USGS 3DEP 1/3 arc-sec   1 x 1 deg   upper-left (NW) corner
                    DEM, ~10 m, bare earth              e.g. ``n30w091``
``copernicus_glo30``Copernicus DEM GLO-30   1 x 1 deg   lower-left (SW) corner
                    ~30 m, global, DSM                  e.g. ``N29_00_W091_00``
==================  ======================  ==========  =====================

Everything is downloaded over HTTPS once, cached on disk and reused. Only
the part of each tile that covers the analysis grid is used; with tifffile
alone, the LZW-compressed 3DEP tiles need the ``imagecodecs`` package.
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Short stable cache names for query URLs.
import hashlib
# Progress messages.
import logging
# Tile index arithmetic.
import math
# Streamed copies of downloads.
import shutil
# Retry back-off and download timing.
import time
# HTTP status handling.
import urllib.error
# Split URLs into cache paths.
import urllib.parse
# HTTPS downloads (honours HTTPS_PROXY).
import urllib.request
# Filesystem paths.
from pathlib import Path

# Array maths.
import numpy as np

# Projection, slope computation and raster I/O.
from . import grid, ndfi, raster
from .raster import Raster

# Module logger.
LOG = logging.getLogger(__name__)

# Download URL template of each DEM source ({tile} is the tile name).
URL_TEMPLATES = {
    # USGS 3DEP 1/3 arc-second.
    "usgs_3dep": ("https://prd-tnm.s3.amazonaws.com/StagedProducts/"
                  "Elevation/13/TIFF/current/{tile}/USGS_13_{tile}.tif"),
    # Copernicus GLO-30.
    "copernicus_glo30": ("https://copernicus-dem-30m.s3.amazonaws.com/"
                         "{tile}/{tile}.tif"),
}
# Tile size of each source in degrees.
TILE_DEG = {"usgs_3dep": 1, "copernicus_glo30": 1}
# Native DEM spacing of each source in metres.
DEM_RESOLUTION_M = {"usgs_3dep": 10.0, "copernicus_glo30": 30.0}


# --------------------------------------------------------------------------
# Tile naming
# --------------------------------------------------------------------------
def tiles_for_bbox(bbox, tile_deg):
    """List the lower-left corners of the tiles intersecting a lon/lat box.

    Parameters
    ----------
    bbox : tuple of float
        ``(lon_min, lat_min, lon_max, lat_max)`` in degrees.
    tile_deg : int
        Tile size in degrees (tiles start at multiples of ``tile_deg``).

    Returns
    -------
    list of tuple of int
        ``(lat_south, lon_west)`` of every intersecting tile.
    """
    lon_min, lat_min, lon_max, lat_max = bbox
    # Southernmost tile edge and northern limit (exclusive).
    lat0 = int(math.floor(lat_min / tile_deg)) * tile_deg
    lat1 = int(math.ceil(lat_max / tile_deg)) * tile_deg
    # Westernmost tile edge and eastern limit (exclusive).
    lon0 = int(math.floor(lon_min / tile_deg)) * tile_deg
    lon1 = int(math.ceil(lon_max / tile_deg)) * tile_deg
    # Every tile row and column; at least one tile even for a box lying
    # exactly on a tile edge.
    return [(la, lo)
            for la in range(lat0, max(lat1, lat0 + tile_deg), tile_deg)
            for lo in range(lon0, max(lon1, lon0 + tile_deg), tile_deg)]


def tile_name(source, lat_south, lon_west):
    """Return the tile identifier used in a download URL.

    Parameters
    ----------
    source : {"usgs_3dep", "copernicus_glo30"}
        Data source.
    lat_south, lon_west : int
        Lower-left corner of the tile in degrees.

    Returns
    -------
    str
        Tile name, e.g. ``"n30w091"`` (3DEP, NW corner) or
        ``"Copernicus_DSM_COG_10_N29_00_W091_00_DEM"`` (Copernicus, SW
        corner).

    Raises
    ------
    ValueError
        If ``source`` is unknown.
    """
    if source == "usgs_3dep":
        # 3DEP names 1-degree tiles by their north-west corner.
        lat_n = lat_south + 1
        ns = "n" if lat_n >= 0 else "s"
        ew = "w" if lon_west < 0 else "e"
        return f"{ns}{abs(lat_n):02d}{ew}{abs(lon_west):03d}"
    if source == "copernicus_glo30":
        # Copernicus names 1-degree tiles by their south-west corner.
        ns = "N" if lat_south >= 0 else "S"
        ew = "E" if lon_west >= 0 else "W"
        return (f"Copernicus_DSM_COG_10_{ns}{abs(lat_south):02d}_00_"
                f"{ew}{abs(lon_west):03d}_00_DEM")
    raise ValueError(f"unknown source {source!r}")


def tile_urls(source, bbox, url_template=None):
    """List the download URLs of all tiles intersecting a lon/lat box.

    Parameters
    ----------
    source : {"usgs_3dep", "copernicus_glo30"}
        Data source.
    bbox : tuple of float
        ``(lon_min, lat_min, lon_max, lat_max)`` in degrees.
    url_template : str, optional
        Override of :data:`URL_TEMPLATES` (must contain ``{tile}``).

    Returns
    -------
    list of str
        One URL per tile.
    """
    # Configured or default template.
    template = url_template or URL_TEMPLATES[source]
    return [template.format(tile=tile_name(source, la, lo))
            for la, lo in tiles_for_bbox(bbox, TILE_DEG[source])]


# --------------------------------------------------------------------------
# Download cache
# --------------------------------------------------------------------------
def cache_path(url, cache_dir, suffix=".tif"):
    """Return where a URL is stored in the download cache.

    Parameters
    ----------
    url : str
        HTTP(S) URL.
    cache_dir : str or pathlib.Path
        Cache root.
    suffix : str, default ".tif"
        Extension used for URLs with a query string.

    Returns
    -------
    pathlib.Path
        ``<cache_dir>/<host>/<path>``, plus a hash of the query string
        (with ``suffix``) when the URL has one.
    """
    # Split the URL into host, path and query.
    parts = urllib.parse.urlparse(url)
    # Host (":" is not allowed in folder names on every OS) and path.
    local = (Path(cache_dir).expanduser()
             / parts.netloc.replace(":", "_") / parts.path.lstrip("/"))
    # Service requests differ only in their query: give each a stable,
    # unique file name.
    if parts.query:
        digest = hashlib.sha1(parts.query.encode()).hexdigest()[:20]
        local = local / (digest + suffix)
    return local


def download_cached(url, cache_dir, timeout=120, retries=2, label=None,
                    suffix=".tif"):
    """Download a file once and return its cached path.

    Parameters
    ----------
    url : str
        HTTP(S) URL.
    cache_dir : str or pathlib.Path
        Cache root (see :func:`cache_path`).
    timeout : float, default 120
        Socket timeout in seconds.
    retries : int, default 2
        Extra attempts for network errors (not for 403 / 404).
    label : str, optional
        Name used in log messages (default: the file name in the URL).
    suffix : str, default ".tif"
        File extension of cached query responses.

    Returns
    -------
    pathlib.Path or None
        Local path, or None if the server reports that the file does not
        exist (HTTP 403 / 404, e.g. open ocean). Missing files are
        remembered with a ``.missing`` marker so they are not requested
        again.

    Raises
    ------
    urllib.error.HTTPError, urllib.error.URLError
        If every attempt fails for another reason.
    """
    # Where the file lives once downloaded, and the negative-cache marker.
    local = cache_path(url, cache_dir, suffix)
    marker = local.with_name(local.name + ".missing")
    # Short name for log messages.
    short = (label or urllib.parse.urlparse(url).path.rsplit("/", 1)[-1]
             or url)
    # Already downloaded.
    if local.exists():
        LOG.info("using cached %s (%.1f MB)", short,
                 local.stat().st_size / 1e6)
        return local
    # Known to be absent.
    if marker.exists():
        LOG.info("skipping %s: known to be unavailable (delete %s to "
                 "retry)", short, marker)
        return None
    # Create the cache folder.
    local.parent.mkdir(parents=True, exist_ok=True)
    # Temporary file while downloading, renamed once complete.
    part = local.with_name(local.name + ".part")
    # A polite user agent.
    request = urllib.request.Request(url,
                                     headers={"User-Agent": "capella_flood"})
    # First try plus retries.
    for attempt in range(retries + 1):
        try:
            t0 = time.time()
            # Very long query URLs are shortened in the log.
            LOG.info("downloading %s",
                     url if len(url) < 160 else url[:157] + "...")
            # Stream to disk in 1 MB chunks.
            with urllib.request.urlopen(request, timeout=timeout) as resp, \
                    open(part, "wb") as fh:
                shutil.copyfileobj(resp, fh, 1 << 20)
            # Atomic rename once complete.
            part.replace(local)
            LOG.info("downloaded %s (%.1f MB in %.1f s)", short,
                     local.stat().st_size / 1e6, time.time() - t0)
            return local
        except urllib.error.HTTPError as err:
            # The server answered. S3 returns 403 for absent keys, so 403
            # and 404 both mean "does not exist".
            if err.code in (403, 404):
                LOG.warning("not available (HTTP %d): %s", err.code, short)
                # Remember the absence.
                marker.touch()
                return None
            LOG.warning("HTTP %d for %s (attempt %d of %d)", err.code,
                        short, attempt + 1, retries + 1)
            # Out of attempts.
            if attempt == retries:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            # Network trouble.
            LOG.warning("network error for %s (attempt %d of %d): %s",
                        short, attempt + 1, retries + 1, err)
            if attempt == retries:
                raise
        finally:
            # Never leave partial files behind.
            part.unlink(missing_ok=True)
        # Exponential back-off before retrying.
        time.sleep(2 ** attempt)
    # Unreachable: the loop always returns or raises.
    return None  # pragma: no cover


# --------------------------------------------------------------------------
# Tiles onto the analysis grid
# --------------------------------------------------------------------------
def _pixel_window_for_bbox(header, bbox, pad=3):
    """Return the pixel window of a raster that covers a bounding box.

    Parameters
    ----------
    header : Raster
        Header of a north-up raster.
    bbox : tuple of float
        ``(left, bottom, right, top)`` in the raster's CRS.
    pad : int, default 3
        Extra pixels added on every side.

    Returns
    -------
    tuple of int
        ``(row0, row1, col0, col1)``, end exclusive (not clipped).
    """
    # Raster origin and pixel size (degrees for geographic tiles).
    x0, dx, _, y0, _, dy = header.transform
    lon_min, lat_min, lon_max, lat_max = bbox
    # Columns spanning the box, plus padding.
    c0 = int(math.floor((lon_min - x0) / dx)) - pad
    c1 = int(math.ceil((lon_max - x0) / dx)) + pad
    # Rows spanning the box (dy < 0: the north edge is row 0).
    r0 = int(math.floor((lat_max - y0) / dy)) - pad
    r1 = int(math.ceil((lat_min - y0) / dy)) + pad
    return r0, r1, c0, c1


def _pixel_window_for_grid(header, transform, shape, pad=3):
    """Return the pixel window of a same-CRS raster that covers a grid.

    Parameters
    ----------
    header : Raster
        Header of a north-up raster in the grid CRS.
    transform : tuple of float
        Grid geotransform.
    shape : tuple of int
        Grid ``(rows, cols)``.
    pad : int, default 3
        Extra pixels added on every side.

    Returns
    -------
    tuple of int
        ``(row0, row1, col0, col1)``, end exclusive (not clipped).
    """
    # Grid bounds as (left, bottom, right, top).
    x0, dx, _, y0, _, dy = transform
    box = (x0, y0 + shape[0] * dy, x0 + shape[1] * dx, y0)
    # Same arithmetic as for a lon/lat box, in projected units.
    return _pixel_window_for_bbox(header, box, pad)


def mosaic_on_grid(paths, transform, shape, crs, method, dtype, fill):
    """Read the relevant window of each raster and combine them on a grid.

    Parameters
    ----------
    paths : list of str or pathlib.Path
        Rasters (tiles or local files) in a geographic CRS or in the grid
        CRS.
    transform : tuple of float
        GDAL geotransform of the analysis grid.
    shape : tuple of int
        ``(rows, cols)`` of the analysis grid.
    crs : object
        CRS of the analysis grid.
    method : {"nearest", "bilinear"}
        Sampling method.
    dtype : numpy dtype
        Output dtype.
    fill : scalar
        Value where no raster has data.

    Returns
    -------
    numpy.ndarray
        Mosaic; earlier rasters take precedence where tiles overlap.
    """
    # Empty mosaic and a record of which pixels are already filled.
    out = np.full(shape, fill, dtype=dtype)
    have = np.zeros(shape, dtype=bool)
    # Lon/lat box of the grid, computed only if a geographic tile appears.
    bbox = None
    for path in paths:
        # Georeferencing only.
        header = raster.read_raster_header(path)
        if grid.is_geographic_crs(header.crs):
            # Tiles in degrees: window covering the grid's lon/lat box.
            if bbox is None:
                bbox = grid.grid_lonlat_bounds(transform, shape,
                                               raster.epsg_from_crs(crs))
            window = _pixel_window_for_bbox(header, bbox)
        elif raster.same_crs(header.crs, crs):
            # Local file in the grid CRS.
            window = _pixel_window_for_grid(header, transform, shape)
        else:
            # Other CRSs: read everything and let rasterio reproject.
            window = (0, header.shape[0], 0, header.shape[1])
        # Only the needed pixels.
        src = raster.read_window(path, *window)
        # The tile does not overlap the grid.
        if src is None:
            continue
        # An integer tile without nodata needs one so that pixels outside
        # the tile are recognizable after warping.
        is_float = np.issubdtype(src.data.dtype, np.floating)
        if src.nodata is None and not is_float:
            # A NaN fill can only be represented in float.
            if isinstance(fill, float) and np.isnan(fill):
                src.data = src.data.astype(np.float32)
            src.nodata = fill
        # Onto the analysis grid.
        warped = grid.warp_to_grid(src, transform, shape, crs, method)
        vals = warped.data
        # Pixels that received data: finite values ...
        if np.issubdtype(vals.dtype, np.floating):
            got = np.isfinite(vals)
        else:
            got = np.ones(shape, bool)
        # ... that are not the (non-NaN) fill value.
        nodata_is_nan = (isinstance(warped.nodata, float)
                         and np.isnan(warped.nodata))
        if warped.nodata is not None and not nodata_is_nan:
            got &= vals != warped.nodata
        # Copy only pixels that no earlier raster filled.
        new = got & ~have
        out[new] = vals[new].astype(dtype)
        have |= new
    return out


def _dem_paths(cfg, source, transform, shape, crs, cache_dir):
    """Return local DEM paths: downloaded tiles or configured files.

    Parameters
    ----------
    cfg : dict
        DEM configuration (``path``, ``url_template``).
    source : str
        ``"file"`` or a key of :data:`URL_TEMPLATES`.
    transform : tuple of float
        GDAL geotransform of the analysis grid.
    shape : tuple of int
        ``(rows, cols)`` of the analysis grid.
    crs : object
        CRS of the analysis grid.
    cache_dir : str or pathlib.Path
        Download cache.

    Returns
    -------
    list of pathlib.Path
        Rasters to mosaic (may be empty if no tile exists).

    Raises
    ------
    ValueError
        If ``source`` is ``"file"`` without a ``path``.
    """
    if source == "file":
        # User-supplied raster(s): one path or a list.
        paths = cfg.get("path")
        if not paths:
            raise ValueError("source 'file' needs 'path'")
        if isinstance(paths, (str, Path)):
            paths = [paths]
        return [Path(p) for p in paths]
    # Area of the grid in degrees, and the tiles covering it.
    bbox = grid.grid_lonlat_bounds(transform, shape,
                                   raster.epsg_from_crs(crs))
    urls = tile_urls(source, bbox, cfg.get("url_template"))
    LOG.info("%s: %d tile(s) cover lon %.3f..%.3f, lat %.3f..%.3f",
             source, len(urls), bbox[0], bbox[2], bbox[1], bbox[3])
    # Download (or reuse) each tile; skip tiles that do not exist.
    paths = [p for p in (download_cached(u, cache_dir) for u in urls)
             if p is not None]
    if not paths:
        LOG.warning("no %s tiles available for this area", source)
    return paths


def slope_on_grid(cfg, transform, shape, crs, cache_dir):
    """Compute terrain slope (degrees) on the analysis grid.

    The DEM is first warped (bilinear) to a grid at the DEM's own
    spacing, slope is computed there (like ``ee.Terrain.slope`` on the
    10 m 3DEP DEM), and the slope is then interpolated onto the analysis
    grid.

    Parameters
    ----------
    cfg : dict
        ``source`` (``usgs_3dep`` | ``copernicus_glo30`` | ``file`` |
        ``none``), optional ``path``, ``url_template`` and
        ``resolution_m`` (DEM spacing for ``file``; default 10).
    transform : tuple of float
        GDAL geotransform of the analysis grid.
    shape : tuple of int
        ``(rows, cols)`` of the analysis grid.
    crs : object
        CRS of the analysis grid.
    cache_dir : str or pathlib.Path
        Download cache.

    Returns
    -------
    numpy.ndarray of float32 or None
        Slope in degrees, NaN where no DEM exists; None for
        ``source: none``.

    References
    ----------
    .. [1] U.S. Geological Survey. 3D Elevation Program 1/3 arc-second
           DEM.
    .. [2] European Space Agency. Copernicus DEM GLO-30.
           doi:10.5270/ESA-c5d3d65
    """
    # Configured source; "none" disables slope masking.
    source = cfg.get("source", "usgs_3dep")
    if source in (None, "none"):
        LOG.info("slope mask disabled (dem.source: none)")
        return None
    # Spacing of the grid on which slope is computed.
    res = float(cfg.get("resolution_m")
                or DEM_RESOLUTION_M.get(source, 10.0))
    # Tiles or files to mosaic.
    paths = _dem_paths(cfg, source, transform, shape, crs, cache_dir)
    # DEM-resolution grid over the analysis grid, with a margin.
    dem_t, dem_shape = grid.padded_grid_at_resolution(transform, shape, res)
    # Elevations (m) on that grid.
    dem = mosaic_on_grid(paths, dem_t, dem_shape, crs, "bilinear",
                         np.float32, np.nan)
    # Slope at the DEM spacing.
    slope_dem = ndfi.slope_from_dem(dem, (res, res))
    # Interpolate the slope onto the analysis grid.
    slope_raster = Raster(slope_dem, dem_t, crs, float("nan"))
    out = grid.resample(slope_raster, transform, shape, crs,
                        "bilinear").data
    # Pixels with DEM data, for the log message.
    finite = np.isfinite(out)
    median = float(np.nanmedian(out)) if finite.any() else float("nan")
    LOG.info("slope (%s, %g m DEM grid): median %.1f deg, %.1f%% without "
             "DEM data", source, res, median, 100 * (1 - finite.mean()))
    return out
