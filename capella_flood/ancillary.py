"""Elevation (slope) tiles and the download cache (no Earth Engine).

Permanent water is built from vector data in :mod:`capella_flood.water`;
this module provides the HTTPS download cache it shares with the DEM, the
tile mosaicking used for elevation and local rasters, and the slope layer.

Elevation
---------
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

from __future__ import annotations  # postpone annotation evaluation

import hashlib  # cache names for query URLs
import logging  # progress messages
import math  # tile index arithmetic
import shutil  # streamed downloads
import time  # retry back-off
import urllib.error  # HTTP status handling
import urllib.parse  # cache paths from URLs
import urllib.request  # HTTPS downloads (honours HTTPS_PROXY)
from pathlib import Path  # filesystem paths

import numpy as np  # array maths

from . import grid, ndfi, raster  # projection, slope, I/O
from .raster import Raster  # raster container

LOG = logging.getLogger(__name__)  # module logger

URL_TEMPLATES = {
    "usgs_3dep": ("https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/"
                  "{tile}/USGS_13_{tile}.tif"),  # USGS 3DEP 1/3 arc-second
    "copernicus_glo30": "https://copernicus-dem-30m.s3.amazonaws.com/{tile}/{tile}.tif",  # Copernicus GLO-30
}
TILE_DEG = {"usgs_3dep": 1, "copernicus_glo30": 1}  # tile size in degrees
DEM_RESOLUTION_M = {"usgs_3dep": 10.0, "copernicus_glo30": 30.0}  # native DEM spacing


# --------------------------------------------------------------------------
# Tile naming
# --------------------------------------------------------------------------
def tiles_for_bbox(bbox, tile_deg):
    """Lower-left corners of the tiles intersecting a lon/lat box.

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
    lon_min, lat_min, lon_max, lat_max = bbox  # unpack the box
    lat0 = int(math.floor(lat_min / tile_deg)) * tile_deg  # southernmost tile edge
    lat1 = int(math.ceil(lat_max / tile_deg)) * tile_deg  # northern limit (exclusive)
    lon0 = int(math.floor(lon_min / tile_deg)) * tile_deg  # westernmost tile edge
    lon1 = int(math.ceil(lon_max / tile_deg)) * tile_deg  # eastern limit (exclusive)
    return [(la, lo) for la in range(lat0, max(lat1, lat0 + tile_deg), tile_deg)  # every tile row
            for lo in range(lon0, max(lon1, lon0 + tile_deg), tile_deg)]  # every tile column


def tile_name(source, lat_south, lon_west):
    """Tile identifier used in the download URL.

    Parameters
    ----------
    source : {"usgs_3dep", "copernicus_glo30"}
        Data source.
    lat_south, lon_west : int
        Lower-left corner of the tile in degrees.

    Returns
    -------
    str
        e.g. ``"n30w091"`` (3DEP, NW corner) or ``"Copernicus_DSM_COG_10_N29_00_W091_00_DEM"``
        (Copernicus, SW corner).
    """
    if source == "usgs_3dep":  # named by the north-west corner, 1-degree tiles
        lat_n = lat_south + 1  # northern edge
        ns = "n" if lat_n >= 0 else "s"  # hemisphere letter
        ew = "w" if lon_west < 0 else "e"  # side of Greenwich
        return f"{ns}{abs(lat_n):02d}{ew}{abs(lon_west):03d}"
    if source == "copernicus_glo30":  # named by the south-west corner, 1-degree tiles
        ns = "N" if lat_south >= 0 else "S"  # hemisphere letter
        ew = "E" if lon_west >= 0 else "W"  # side of Greenwich
        return f"Copernicus_DSM_COG_10_{ns}{abs(lat_south):02d}_00_{ew}{abs(lon_west):03d}_00_DEM"
    raise ValueError(f"unknown source {source!r}")


def tile_urls(source, bbox, url_template=None):
    """Download URLs of all tiles of ``source`` intersecting ``bbox``."""
    template = url_template or URL_TEMPLATES[source]  # configured or default template
    return [template.format(tile=tile_name(source, la, lo)) for la, lo in tiles_for_bbox(bbox, TILE_DEG[source])]


# --------------------------------------------------------------------------
# Download cache
# --------------------------------------------------------------------------
def cache_path(url, cache_dir, suffix=".tif"):
    """Cache location of a URL: ``<host>/<path>``, plus a hash of the query string (and ``suffix``) if any."""
    parts = urllib.parse.urlparse(url)  # split the URL
    local = Path(cache_dir).expanduser() / parts.netloc.replace(":", "_") / parts.path.lstrip("/")  # host + path
    if parts.query:  # image-service requests differ only in their query
        local = local / (hashlib.sha1(parts.query.encode()).hexdigest()[:20] + suffix)  # stable unique name
    return local


def fetch(url, cache_dir, timeout=120, retries=2, label=None, suffix=".tif"):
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
    """
    local = cache_path(url, cache_dir, suffix)  # where the file lives once downloaded
    marker = local.with_name(local.name + ".missing")  # negative-cache marker
    short = label or urllib.parse.urlparse(url).path.rsplit("/", 1)[-1] or url  # short name for messages
    if local.exists():  # already downloaded
        LOG.info("using cached %s (%.1f MB)", short, local.stat().st_size / 1e6)
        return local
    if marker.exists():  # known to be absent
        LOG.info("skipping %s: known to be unavailable (delete %s to retry)", short, marker)
        return None
    local.parent.mkdir(parents=True, exist_ok=True)  # create the cache folder
    part = local.with_name(local.name + ".part")  # temporary file while downloading
    request = urllib.request.Request(url, headers={"User-Agent": "capella_flood"})  # polite user agent
    for attempt in range(retries + 1):  # first try plus retries
        try:
            t0 = time.time()  # download timer
            LOG.info("downloading %s", url if len(url) < 160 else url[:157] + "...")  # progress message
            with urllib.request.urlopen(request, timeout=timeout) as resp, open(part, "wb") as fh:
                shutil.copyfileobj(resp, fh, 1 << 20)  # stream in 1 MB chunks
            part.replace(local)  # atomic rename once complete
            LOG.info("downloaded %s (%.1f MB in %.1f s)", short, local.stat().st_size / 1e6, time.time() - t0)
            return local
        except urllib.error.HTTPError as err:  # the server answered
            if err.code in (403, 404):  # file does not exist (S3 returns 403 for absent keys)
                LOG.warning("not available (HTTP %d): %s", err.code, short)
                marker.touch()  # remember the absence
                return None
            LOG.warning("HTTP %d for %s (attempt %d of %d)", err.code, short, attempt + 1, retries + 1)
            if attempt == retries:  # out of attempts
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:  # network trouble
            LOG.warning("network error for %s (attempt %d of %d): %s", short, attempt + 1, retries + 1, err)
            if attempt == retries:  # out of attempts
                raise
        finally:
            part.unlink(missing_ok=True)  # never leave partial files behind
        time.sleep(2 ** attempt)  # back off before retrying
    return None  # pragma: no cover - loop always returns or raises


# --------------------------------------------------------------------------
# Tiles onto the analysis grid
# --------------------------------------------------------------------------
def _window_for_bbox(header, bbox, pad=3):
    """Pixel window of a geographic raster covering ``bbox`` (+ ``pad`` pixels)."""
    x0, dx, _, y0, _, dy = header.transform  # tile transform (degrees)
    lon_min, lat_min, lon_max, lat_max = bbox  # area of interest
    c0 = int(math.floor((lon_min - x0) / dx)) - pad  # first column
    c1 = int(math.ceil((lon_max - x0) / dx)) + pad  # last column (exclusive)
    r0 = int(math.floor((lat_max - y0) / dy)) - pad  # first row (dy < 0: north is row 0)
    r1 = int(math.ceil((lat_min - y0) / dy)) + pad  # last row (exclusive)
    return r0, r1, c0, c1


def _window_for_grid(header, transform, shape, pad=3):
    """Pixel window of a same-CRS raster covering a grid (+ ``pad`` pixels)."""
    x0, dx, _, y0, _, dy = transform  # analysis grid
    box = (x0, y0 + shape[0] * dy, x0 + shape[1] * dx, y0)  # left, bottom, right, top
    return _window_for_bbox(header, box, pad)  # same arithmetic in projected units


def mosaic_on_grid(paths, transform, shape, crs, method, dtype, fill):
    """Read the relevant window of each raster and combine them on the grid.

    Parameters
    ----------
    paths : list of str or pathlib.Path
        Rasters (tiles or local files) in a geographic CRS or in the grid CRS.
    transform, shape, crs
        Analysis grid.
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
    out = np.full(shape, fill, dtype=dtype)  # empty mosaic
    have = np.zeros(shape, dtype=bool)  # pixels already filled
    bbox = None  # lon/lat box of the grid, computed lazily
    for path in paths:  # every tile / file
        header = raster.read_header(path)  # georeferencing only
        if grid.is_geographic(header.crs):  # tiles in degrees
            if bbox is None:  # geographic box of the grid
                bbox = grid.grid_lonlat_bounds(transform, shape, raster.crs_epsg(crs))
            window = _window_for_bbox(header, bbox)  # tile window
        elif raster.same_crs(header.crs, crs):  # local file in the grid CRS
            window = _window_for_grid(header, transform, shape)
        else:  # other CRSs: read everything, let rasterio reproject
            window = (0, header.shape[0], 0, header.shape[1])
        src = raster.read_window(path, *window)  # only the needed pixels
        if src is None:  # tile does not overlap the grid
            continue
        if src.nodata is None and not np.issubdtype(src.data.dtype, np.floating):  # integer tile without nodata
            if isinstance(fill, float) and np.isnan(fill):  # NaN fill: warp as float so it can be represented
                src.data = src.data.astype(np.float32)
            src.nodata = fill  # so pixels outside the tile are recognizable after warping
        warped = grid.warp_to_grid(src, transform, shape, crs, method)  # onto the analysis grid
        vals = warped.data  # warped values
        got = np.isfinite(vals) if np.issubdtype(vals.dtype, np.floating) else np.ones(shape, bool)  # finite values
        if warped.nodata is not None and not (isinstance(warped.nodata, float) and np.isnan(warped.nodata)):
            got &= vals != warped.nodata  # exclude the fill value
        new = got & ~have  # pixels this raster adds
        out[new] = vals[new].astype(dtype)  # copy them
        have |= new  # mark as filled
    return out


def _source_paths(cfg, source, transform, shape, crs, cache_dir):
    """Local paths for a configured source (download tiles or use given files)."""
    if source == "file":  # user-supplied raster(s)
        paths = cfg.get("path")  # one path or a list
        if not paths:  # misconfiguration
            raise ValueError("source 'file' needs 'path'")
        return [Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]
    bbox = grid.grid_lonlat_bounds(transform, shape, raster.crs_epsg(crs))  # area in degrees
    urls = tile_urls(source, bbox, cfg.get("url_template"))  # tiles to fetch
    LOG.info("%s: %d tile(s) cover lon %.3f..%.3f, lat %.3f..%.3f", source, len(urls), bbox[0], bbox[2], bbox[1], bbox[3])
    paths = [p for p in (fetch(u, cache_dir) for u in urls) if p is not None]  # downloaded tiles
    if not paths:  # nothing available
        LOG.warning("no %s tiles available for this area", source)
    return paths


def slope(cfg, transform, shape, crs, cache_dir):
    """Terrain slope (degrees) on the analysis grid.

    The DEM is first warped (bilinear) to a grid at the DEM's own spacing,
    slope is computed there (like ``ee.Terrain.slope`` on the 10 m 3DEP
    DEM), and the slope is then interpolated onto the analysis grid.

    Parameters
    ----------
    cfg : dict
        ``source`` (``usgs_3dep`` | ``copernicus_glo30`` | ``file`` |
        ``none``), optional ``path``, ``url_template`` and ``resolution_m``
        (DEM spacing for ``file``; default 10).
    transform, shape, crs
        Analysis grid.
    cache_dir : str or pathlib.Path
        Download cache.

    Returns
    -------
    numpy.ndarray of float32 or None
        Slope in degrees, NaN where no DEM exists; None for ``source: none``.

    References
    ----------
    .. [1] U.S. Geological Survey. 3D Elevation Program 1/3 arc-second DEM.
    .. [2] European Space Agency. Copernicus DEM GLO-30. doi:10.5270/ESA-c5d3d65
    """
    source = cfg.get("source", "usgs_3dep")  # configured source
    if source in (None, "none"):  # slope masking disabled
        LOG.info("slope mask disabled (dem.source: none)")
        return None
    res = float(cfg.get("resolution_m") or DEM_RESOLUTION_M.get(source, 10.0))  # slope grid spacing
    paths = _source_paths(cfg, source, transform, shape, crs, cache_dir)  # tiles or files
    dem_t, dem_shape = grid.expand_grid(transform, shape, res)  # DEM-resolution grid with margin
    dem = mosaic_on_grid(paths, dem_t, dem_shape, crs, "bilinear", np.float32, np.nan)  # elevations (m)
    slope_dem = ndfi.slope_degrees(dem, (res, res))  # slope at DEM spacing
    out = grid.resample(Raster(slope_dem, dem_t, crs, float("nan")), transform, shape, crs, "bilinear").data  # onto grid
    finite = np.isfinite(out)  # pixels with DEM data
    LOG.info("slope (%s, %g m DEM grid): median %.1f deg, %.1f%% without DEM data", source, res,
             float(np.nanmedian(out)) if finite.any() else float("nan"), 100 * (1 - finite.mean()))
    return out
