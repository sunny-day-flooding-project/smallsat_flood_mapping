"""Permanent-water and slope layers from public data (no Earth Engine).

Water
-----
``auto`` (default): pixel by pixel, C-CAP where NOAA has released it, NAIP
NDWI where it has not, JRC wherever neither returns data.

``ccap``: NOAA C-CAP High-Resolution Land Cover, 1 m, US coasts where
released. Classes 21 (open water), 22 (palustrine aquatic bed) and 23
(estuarine aquatic bed) are water; 0 is background / no data.

``naip``: USDA NAIP aerial imagery (0.6 m, red / green / blue / near-infrared,
whole conterminous US) from the USGS National Map image service. Water is
``NDWI = (green - NIR) / (green + NIR)`` above a threshold chosen by Otsu's
method on the scene and kept within [0.1, 0.5] (see :func:`naip_water`).

``jrc_gsw``: JRC Global Surface Water v1.5 (2024) seasonality, ~30 m,
global; the layer used by Hamidi et al. (>= 4 months = permanent water).

C-CAP and NAIP are requested from ArcGIS image services already resampled
onto the analysis grid, in blocks within each service's size limit. All
sources are returned as a JRC-style "months of water" layer (water = 12,
land = 0, no data = 255), so the rest of the workflow treats them alike;
``water_min_months`` therefore only changes JRC pixels.

Shoreline refinement with the pre-flood scan (optional, off by default)
-----------------------------------------------------------------------
:func:`refine_water_with_sar` turns the coarse mask into a mask at the
analysis-grid resolution. The coarse map decides *where* permanent water
can be; the pre-flood (reference) SAR composite decides the exact shoreline:

* core: farther than ``buffer_m`` from any coarse land -> water, whatever
  the backscatter (wind-roughened water can be bright at X-band);
* band within ``buffer_m`` of the coarse shoreline -> water if the lightly
  smoothed pre-flood backscatter is dark, with the dark / bright threshold
  chosen by Otsu's method on the band's own histogram (land vs water);
* farther than ``buffer_m`` from coarse water -> never water, so dark land
  (pavement, radar shadow, smooth sand) cannot become "permanent water".

Water is thus defined as water in the non-flooded reference scan, which is
what a change-detection flood map needs: only *new* water counts as flood.
If the band is not clearly bimodal (dark - bright class means below
``min_contrast_db``), the coarse mask is kept and a warning is logged.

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
alone, LZW-compressed tiles (3DEP, JRC) need the ``imagecodecs`` package,
while C-CAP blocks are requested deflate-compressed and need nothing extra.
"""

from __future__ import annotations  # postpone annotation evaluation

import hashlib  # cache names for query URLs
import json  # image-service rendering rule
import logging  # progress messages
import math  # tile index arithmetic
import shutil  # streamed downloads
import time  # retry back-off
import urllib.error  # HTTP status handling
import urllib.parse  # cache paths from URLs
import urllib.request  # HTTPS downloads (honours HTTPS_PROXY)
from pathlib import Path  # filesystem paths

import numpy as np  # array maths
from scipy import ndimage  # buffers around the coarse shoreline

from . import grid, ndfi, raster  # projection, slope, I/O
from .raster import Raster  # raster container

LOG = logging.getLogger(__name__)  # module logger

URL_TEMPLATES = {
    "jrc_gsw": ("https://s3.waw4-1.cloudferro.com/swift/v1/global-surface-water/download2024/"
                "Aggregated/VER1-5/seasonality/seasonality_{tile}_v1_5_2024.tif"),  # JRC GSW v1.5 (2024)
    "usgs_3dep": ("https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/"
                  "{tile}/USGS_13_{tile}.tif"),  # USGS 3DEP 1/3 arc-second
    "copernicus_glo30": "https://copernicus-dem-30m.s3.amazonaws.com/{tile}/{tile}.tif",  # Copernicus GLO-30
}
CCAP_EXPORT_URL = ("https://coast.noaa.gov/arcgisimg/rest/services/Landcover/"
                   "CCAP_High_Resolution_Landcover/ImageServer/exportImage")  # NOAA C-CAP 1 m image service
CCAP_WATER_CLASSES = (21, 22, 23)  # open water, palustrine and estuarine aquatic bed
CCAP_BACKGROUND = 0  # C-CAP background / no data
CCAP_MAX_BLOCK = (4000, 15000)  # rows, cols per request (service limit: 4100 x 15000)
NAIP_EXPORT_URL = ("https://imagery.nationalmap.gov/arcgis/rest/services/"
                   "USGSNAIPImagery/ImageServer/exportImage")  # USGS National Map NAIP (R, G, B, NIR)
NAIP_MAX_BLOCK = (1000, 1000)  # rows, cols per first request (4000 x 4000 timed out on the USGS server)
MIN_BLOCK = 250  # failing requests are split into quarters down to this size (px)
MAX_FAILED_REQUESTS = 12  # give up on a service after this many failed requests (then fall back)
NAIP_GREEN_BAND, NAIP_NIR_BAND = 2, 4  # 1-based band numbers in the R, G, B, NIR service
NDWI_BOUNDS = (0.1, 0.5)  # accepted range of the automatic NDWI threshold (built surfaces sit near 0-0.1)
TILE_DEG = {"jrc_gsw": 10, "usgs_3dep": 1, "copernicus_glo30": 1}  # tile size in degrees
DEM_RESOLUTION_M = {"usgs_3dep": 10.0, "copernicus_glo30": 30.0}  # native DEM spacing
WATER_NODATA = 255  # JRC seasonality "no data"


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
    source : {"jrc_gsw", "usgs_3dep", "copernicus_glo30"}
        Data source.
    lat_south, lon_west : int
        Lower-left corner of the tile in degrees.

    Returns
    -------
    str
        e.g. ``"90W_30N"`` (JRC, NW corner), ``"n30w091"`` (3DEP, NW
        corner) or ``"Copernicus_DSM_COG_10_N29_00_W091_00_DEM"``
        (Copernicus, SW corner).
    """
    if source == "jrc_gsw":  # named by the north-west corner, 10-degree tiles
        lat_n = lat_south + 10  # northern edge
        lon = f"{abs(lon_west)}{'W' if lon_west < 0 else 'E'}"  # e.g. 90W
        lat = f"{abs(lat_n)}{'S' if lat_n < 0 else 'N'}"  # e.g. 30N
        return f"{lon}_{lat}"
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
def cache_path(url, cache_dir):
    """Cache location of a URL: ``<host>/<path>``, plus a hash of the query string if any."""
    parts = urllib.parse.urlparse(url)  # split the URL
    local = Path(cache_dir).expanduser() / parts.netloc.replace(":", "_") / parts.path.lstrip("/")  # host + path
    if parts.query:  # image-service requests differ only in their query
        local = local / (hashlib.sha1(parts.query.encode()).hexdigest()[:20] + ".tif")  # stable unique name
    return local


def fetch(url, cache_dir, timeout=120, retries=2, label=None):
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

    Returns
    -------
    pathlib.Path or None
        Local path, or None if the server reports that the file does not
        exist (HTTP 403 / 404, e.g. open ocean). Missing files are
        remembered with a ``.missing`` marker so they are not requested
        again.
    """
    local = cache_path(url, cache_dir)  # where the file lives once downloaded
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
# NOAA C-CAP high-resolution land cover (image service)
# --------------------------------------------------------------------------
def image_service_url(base_url, transform, shape, epsg, interpolation="RSP_NearestNeighbor"):
    """ArcGIS exportImage request for one grid block, returned on that exact grid.

    Parameters
    ----------
    base_url : str
        ``.../ImageServer/exportImage`` endpoint.
    transform, shape : tuple
        Block of the analysis grid (north-up).
    epsg : int
        EPSG code of the analysis grid (used for the box and the output).
    interpolation : str, default "RSP_NearestNeighbor"
        Server-side resampling (nearest for classes, bilinear for reflectance).

    Returns
    -------
    str
        URL returning a deflate-compressed uint8 GeoTIFF of raw service
        values (all bands), one value per grid pixel.
    """
    x0, dx, _, y0, _, dy = transform  # block transform
    h, w = shape  # block size
    bbox = (x0, y0 + h * dy, x0 + w * dx, y0)  # xmin, ymin, xmax, ymax
    params = {
        "bbox": ",".join(f"{v:.4f}" for v in bbox),  # block extent
        "bboxSR": epsg, "imageSR": epsg,  # box and output in the grid CRS
        "size": f"{w},{h}", "adjustAspectRatio": "false",  # exactly one value per grid pixel
        "format": "tiff", "compression": "LZ77", "pixelType": "U8",  # deflate GeoTIFF, 8-bit values
        "interpolation": interpolation,  # server-side resampling
        "renderingRule": json.dumps({"rasterFunction": "None"}),  # raw values, not a colour display
        "f": "image",  # stream the file
    }
    return base_url + "?" + urllib.parse.urlencode(params)


def ccap_request_url(base_url, transform, shape, epsg):
    """C-CAP request for one block (nearest neighbour: class codes are never blended)."""
    return image_service_url(base_url, transform, shape, epsg, "RSP_NearestNeighbor")


def _split_block(r0, c0, bh, bw):
    """Four quarters of a block (empty quarters dropped)."""
    hh, hw = (bh + 1) // 2, (bw + 1) // 2  # upper / left halves
    quarters = [(r0, c0, hh, hw), (r0, c0 + hw, hh, bw - hw), (r0 + hh, c0, bh - hh, hw),
                (r0 + hh, c0 + hw, bh - hh, bw - hw)]  # row-major quarters
    return [q for q in quarters if q[2] > 0 and q[3] > 0]  # drop zero-size quarters


def _service_blocks(base, transform, shape, crs, cache_dir, max_block, name, interpolation, needed=None,
                    min_block=None):
    """Request the analysis grid from an image service block by block.

    Blocks without any ``needed`` pixel are skipped. A block that fails
    (server error, time-out, error document) is retried once and then split
    into quarters, down to ``min_block`` pixels; large exports are the usual
    cause of ArcGIS server time-outs.

    Parameters
    ----------
    base : str
        exportImage endpoint.
    transform, shape, crs
        Analysis grid.
    cache_dir : str or pathlib.Path
        Download cache.
    max_block : tuple of int
        Rows, cols of the first requests.
    name : str
        Service name for messages.
    interpolation : str
        Server-side resampling.
    needed : numpy.ndarray of bool, optional
        Pixels that need data (e.g. where the NDFI is defined).
    min_block : int, optional
        Smallest block size before giving up (default :data:`MIN_BLOCK`).

    Yields
    ------
    tuple
        ``(r0, c0, rows, cols, path)`` per block; ``path`` is None when the
        service reports the block as unavailable (HTTP 403 / 404).

    Raises
    ------
    RuntimeError
        If a block still fails at ``min_block`` or too many requests fail.
    """
    epsg = raster.crs_epsg(crs)  # the service needs an EPSG code
    if epsg is None:
        raise ValueError(f"{name} requests need a grid CRS with an EPSG code")
    min_block = MIN_BLOCK if min_block is None else min_block  # read at call time (configurable)
    max_r, max_c = max_block  # first request size
    x0, dx, _, y0, _, dy = transform  # analysis grid
    h, w = shape  # grid size
    queue = [(r0, c0, min(max_r, h - r0), min(max_c, w - c0))
             for r0 in range(0, h, max_r) for c0 in range(0, w, max_c)]  # request layout
    n_all = len(queue)  # before skipping
    if needed is not None:  # only blocks that overlap the SAR data
        queue = [b for b in queue if needed[b[0]:b[0] + b[2], b[1]:b[1] + b[3]].any()]
    LOG.info("%s: %d request(s) of up to %d x %d px%s", name, len(queue), max_r, max_c,
             f" ({n_all - len(queue)} block(s) without SAR data skipped)" if len(queue) < n_all else "")
    failures, n_done = 0, 0  # failed requests, finished blocks
    while queue:  # depth-first, so split blocks are finished before moving on
        r0, c0, bh, bw = queue.pop(0)  # next block
        bt = (x0 + c0 * dx, dx, 0.0, y0 + r0 * dy, 0.0, dy)  # block transform
        label = f"{name} block at row {r0}, col {c0} ({bh} x {bw} px)"  # message label
        try:
            path = fetch(image_service_url(base, bt, (bh, bw), epsg, interpolation), cache_dir, timeout=180,
                         retries=1, label=label)  # server-side warp
            if path is not None:  # downloaded: make sure it is an image
                _check_tiff(path)
        except (urllib.error.URLError, TimeoutError, ConnectionError, RuntimeError) as err:  # failed request
            code = getattr(err, "code", None)  # HTTP status if any
            if code is not None and 400 <= code < 500 and code not in (408, 429):  # client error: splitting won't help
                raise
            failures += 1  # count it
            if failures > MAX_FAILED_REQUESTS:  # the service is not usable right now
                raise RuntimeError(f"{name}: {failures} requests failed; last error: {err}") from err
            if max(bh, bw) <= min_block:  # cannot split further
                raise RuntimeError(f"{name}: {bh} x {bw} px request still fails: {err}") from err
            parts = _split_block(r0, c0, bh, bw)  # quarters
            if needed is not None:  # quarters without SAR data are not needed
                parts = [b for b in parts if needed[b[0]:b[0] + b[2], b[1]:b[1] + b[3]].any()]
            LOG.warning("%s failed (%s); retrying as %d smaller request(s)", label, err, len(parts))
            queue[0:0] = parts  # handle the quarters next
            continue
        if path is None:  # service has nothing here
            LOG.warning("%s unavailable; treated as no data", label)
        n_done += 1  # progress
        yield r0, c0, bh, bw, path
    LOG.info("%s: %d block(s) received%s", name, n_done, f", {failures} failed request(s) split" if failures else "")


def _check_tiff(path):
    """Raise with the server's message if a download is not a TIFF (e.g. a JSON error)."""
    with open(path, "rb") as fh:
        head = fh.read(4)  # TIFF magic number
    if head[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):  # classic or BigTIFF
        return
    text = Path(path).read_bytes()[:400].decode("utf-8", "replace")  # likely an error document
    Path(path).unlink()  # do not cache the error
    raise RuntimeError(f"image service returned an error instead of a GeoTIFF: {text}")


def ccap_classes(cfg, transform, shape, crs, cache_dir, needed=None):
    """C-CAP land-cover classes on the analysis grid.

    Parameters
    ----------
    cfg : dict
        Optional ``url`` (exportImage endpoint) and ``max_block``
        (rows, cols per request).
    transform, shape, crs
        Analysis grid (projected, with an EPSG code).
    cache_dir : str or pathlib.Path
        Download cache.

    Returns
    -------
    numpy.ndarray of uint8
        Class codes; 0 where C-CAP has no data.
    """
    out = np.full(shape, CCAP_BACKGROUND, dtype=np.uint8)  # background until filled
    for r0, c0, bh, bw, path in _service_blocks(cfg.get("url") or CCAP_EXPORT_URL, transform, shape, crs, cache_dir,
                                                cfg.get("max_block") or CCAP_MAX_BLOCK, "C-CAP 1 m land cover",
                                                "RSP_NearestNeighbor", needed):  # each block
        if path is None:  # unavailable block stays background
            continue
        data = raster.read_raster(path).data  # class codes
        if data.shape != (bh, bw):  # the request fixes the size, so this means a service change
            raise RuntimeError(f"C-CAP block at row {r0}, col {c0}: expected {bh} x {bw} px, received {data.shape}")
        out[r0:r0 + bh, c0:c0 + bw] = data  # place the block
    return out


def ccap_to_seasonality(classes, water_classes=CCAP_WATER_CLASSES):
    """C-CAP classes as a JRC-style months-of-water layer (12 water, 0 land, 255 no data)."""
    c = np.asarray(classes)  # class codes
    out = np.where(np.isin(c, list(water_classes)), 12, 0).astype(np.uint8)  # water = always wet
    out[c == CCAP_BACKGROUND] = WATER_NODATA  # background / outside coverage
    return out


# --------------------------------------------------------------------------
# USDA NAIP aerial imagery (USGS National Map image service): NDWI water
# --------------------------------------------------------------------------
def naip_ndwi(cfg, transform, shape, crs, cache_dir, needed=None):
    """NDWI from NAIP green and near-infrared bands on the analysis grid.

    ``NDWI = (green - NIR) / (green + NIR)`` (McFeeters, 1996). Bands are
    requested raw (no colour rendering) and resampled bilinearly by the
    server onto the grid.

    Parameters
    ----------
    cfg : dict
        Optional ``url`` (exportImage endpoint) and ``max_block``.
    transform, shape, crs
        Analysis grid (projected, with an EPSG code).
    cache_dir : str or pathlib.Path
        Download cache.

    Returns
    -------
    numpy.ndarray of float32
        NDWI in ``[-1, 1]``; NaN where NAIP has no imagery.

    References
    ----------
    .. [1] McFeeters, S. K. (1996). The use of the Normalized Difference Water Index (NDWI) in
           the delineation of open water features. Int. J. Remote Sens. 17(7), 1425-1432.
           doi:10.1080/01431169608948714
    """
    out = np.full(shape, np.nan, dtype=np.float32)  # no imagery until filled
    for r0, c0, bh, bw, path in _service_blocks(cfg.get("url") or NAIP_EXPORT_URL, transform, shape, crs, cache_dir,
                                                cfg.get("max_block") or NAIP_MAX_BLOCK, "NAIP imagery",
                                                "RSP_BilinearInterpolation", needed):  # each block
        if path is None:  # unavailable block stays NaN
            continue
        try:  # green and NIR of the R, G, B, NIR response
            green = raster.read_raster(path, band=NAIP_GREEN_BAND).data.astype(np.float32)
            nir = raster.read_raster(path, band=NAIP_NIR_BAND).data.astype(np.float32)
        except (ValueError, IndexError) as err:  # fewer bands than expected
            raise RuntimeError(f"NAIP response is not 4-band (R, G, B, NIR) imagery: {err}") from err
        if green.shape != (bh, bw):  # the request fixes the size, so this means a service change
            raise RuntimeError(f"NAIP block at row {r0}, col {c0}: expected {bh} x {bw} px, received {green.shape}")
        total = green + nir  # zero outside the imagery
        with np.errstate(divide="ignore", invalid="ignore"):  # 0 / 0 outside the imagery
            out[r0:r0 + bh, c0:c0 + bw] = np.where(total > 0, (green - nir) / total, np.nan)  # NDWI
    return out


def naip_water(cfg, transform, shape, crs, cache_dir, needed=None):
    """Permanent water from NAIP NDWI as a months-of-water layer (12 water, 0 land, 255 no data).

    The NDWI threshold is chosen with Otsu's method on the scene's NDWI
    histogram and kept within ``ndwi_bounds`` (default 0.1-0.5). The lower
    bound matters: in NAIP, asphalt, roofs and bare sand have NDWI of about
    0-0.1, so a scene with little water would otherwise get a threshold that
    maps built surfaces as water; clear and moderately turbid water lie well
    above 0.1. Water specks and land holes smaller than ``min_area_m2`` are
    removed / filled (shadows, boats, piers).

    Parameters
    ----------
    cfg : dict
        Optional ``url``, ``max_block``, ``ndwi_threshold`` (``"otsu"`` or a
        number), ``ndwi_bounds`` (range for the Otsu threshold, default
        0.1-0.5), ``min_area_m2`` (default 100) and ``smoothing_m`` (focal
        mean radius before thresholding, default 0).
    transform, shape, crs
        Analysis grid.
    cache_dir : str or pathlib.Path
        Download cache.

    Returns
    -------
    numpy.ndarray of uint8
        Months-of-water codes.

    Notes
    -----
    NDWI and Otsu's method come from the references; the 0.1-0.5 bounds on the
    automatic threshold are this package's design choice, based on typical NDWI of
    built surfaces and water in 8-bit NAIP imagery. Use a fixed ``ndwi_threshold``
    if they do not suit a scene.

    References
    ----------
    .. [1] McFeeters, S. K. (1996). Int. J. Remote Sens. 17(7), 1425-1432 (NDWI, zero threshold)
    .. [2] Otsu, N. (1979). IEEE Trans. Syst. Man Cybern. 9(1), 62-66 (automatic threshold)
    """
    pixel_size = (abs(transform[1]), abs(transform[5]))  # grid spacing
    ndwi = naip_ndwi(cfg, transform, shape, crs, cache_dir, needed)  # index on the grid
    if cfg.get("smoothing_m"):  # optional light smoothing
        ndwi = ndfi.focal_mean(ndwi, cfg["smoothing_m"], pixel_size)
    have = np.isfinite(ndwi)  # pixels with imagery
    out = np.full(shape, WATER_NODATA, dtype=np.uint8)  # no data by default
    if not have.any():  # nothing returned
        LOG.warning("NAIP returned no imagery over the grid")
        return out
    setting = cfg.get("ndwi_threshold", "otsu")  # threshold choice
    if setting == "otsu":  # automatic, bounded threshold
        sample = ndwi[have]  # valid NDWI values
        sample = sample[:: max(1, sample.size // 5_000_000)]  # at most ~5 M values for the histogram
        otsu, low, high = otsu_threshold(sample)  # land / water split
        lo_b, hi_b = cfg.get("ndwi_bounds") or NDWI_BOUNDS  # plausible range for water / land
        thr = float(np.clip(otsu, lo_b, hi_b))  # keep the threshold physically plausible
        LOG.info("NAIP NDWI: Otsu threshold %.3f (class means %.2f / %.2f) -> using %.3f", otsu, low, high, thr)
    else:  # fixed threshold from the configuration
        thr = float(setting)
        LOG.info("NAIP NDWI: fixed threshold %.3f", thr)
    with np.errstate(invalid="ignore"):  # NaN compares False
        water = have & (ndwi > thr)  # open water
    min_px = ndfi.min_pixels_for_area(cfg.get("min_area_m2", 100.0), pixel_size)  # clean-up size
    water = ndfi.remove_small_regions(water, min_px)  # drop specks (shadows, dark roofs)
    land = ndfi.remove_small_regions(have & ~water, min_px)  # land regions large enough to keep
    water = have & ~land  # small land holes (boats, piers) become water
    out[have] = np.where(water[have], 12, 0)  # months-of-water convention
    LOG.info("NAIP water: %.2f%% of the grid (imagery on %.1f%%)", 100 * water.mean(), 100 * have.mean())
    return out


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


def water_seasonality(cfg, transform, shape, crs, cache_dir, needed=None):
    """Months-of-water layer (JRC convention) on the analysis grid.

    Parameters
    ----------
    cfg : dict
        ``source`` (``auto`` | ``ccap`` | ``naip`` | ``jrc_gsw`` | ``file`` |
        ``none``), optional ``classes`` (water class codes: default 21, 22,
        23 for C-CAP; set it for a class-coded ``file``), ``path``, ``url``
        (C-CAP endpoint), ``url_template`` (JRC), ``max_block`` and ``naip``
        (settings for :func:`naip_water`).
    transform, shape, crs
        Analysis grid.
    cache_dir : str or pathlib.Path
        Download cache.
    needed : numpy.ndarray of bool, optional
        Pixels that need water information (where the NDFI is defined);
        image-service blocks without any are not requested.

    Returns
    -------
    numpy.ndarray of uint8 or None
        Months of water (0-12), 255 where unknown; None for ``source: none``.
        A local 0/1 water mask also works (``classes: [1]``).

    References
    ----------
    .. [1] NOAA Office for Coastal Management. C-CAP High-Resolution Land Cover.
           https://coast.noaa.gov/digitalcoast/data/ccaphighres.html
    .. [2] USDA Farm Production and Conservation Business Center. National Agriculture Imagery Program
           (NAIP), served by the USGS National Map (USGSNAIPImagery image service)
    .. [3] Pekel, J.-F. et al. (2016). Nature 540, 418-422 (JRC Global Surface Water)
    """
    source = cfg.get("source", "auto")  # configured source
    if source in (None, "none"):  # permanent-water masking disabled
        LOG.info("permanent-water mask disabled (water.source: none)")
        return None
    classes = cfg.get("classes")  # class codes that mean water
    if source in ("ccap", "auto"):  # NOAA 1 m land cover from the image service
        try:
            out = ccap_to_seasonality(ccap_classes(cfg, transform, shape, crs, cache_dir, needed),
                                      classes or CCAP_WATER_CLASSES)
        except Exception as err:  # service down or changed: auto mode carries on
            if source == "ccap":
                raise
            LOG.warning("C-CAP request failed (%s); trying NAIP next", err)
            out = np.full(shape, WATER_NODATA, dtype=np.uint8)  # nothing from C-CAP
        if source == "auto":  # fill C-CAP gaps with NAIP, then JRC
            area = np.ones(shape, bool) if needed is None else needed  # pixels that matter
            gaps = (out == WATER_NODATA) & area  # needed pixels C-CAP does not cover
            LOG.info("water: C-CAP covers %.1f%% of the area with SAR data%s",
                     100 * (1 - gaps.sum() / max(area.sum(), 1)), "; filling the rest with NAIP NDWI" if gaps.any() else "")
            if gaps.any():  # NAIP for the remainder
                try:
                    naip = naip_water(cfg.get("naip") or {}, transform, shape, crs, cache_dir, needed)  # 0.6 m
                    out[gaps] = naip[gaps]  # combine per pixel
                except Exception as err:  # service down or changed
                    LOG.warning("NAIP request failed (%s); using JRC Global Surface Water for the gaps", err)
                gaps = (out == WATER_NODATA) & area  # still uncovered
            if gaps.any():  # JRC for whatever is left
                LOG.info("water: filling %.1f%% of the area with SAR data with JRC Global Surface Water",
                         100 * gaps.sum() / max(area.sum(), 1))
                paths = _source_paths(cfg, "jrc_gsw", transform, shape, crs, cache_dir)  # JRC tiles
                jrc = mosaic_on_grid(paths, transform, shape, crs, "nearest", np.uint8, WATER_NODATA)  # 30 m layer
                out[gaps] = jrc[gaps]  # combine per pixel
    elif source == "naip":  # aerial imagery only
        out = naip_water(cfg.get("naip") or {}, transform, shape, crs, cache_dir, needed)
    else:  # JRC tiles or local file(s)
        paths = _source_paths(cfg, source, transform, shape, crs, cache_dir)  # tiles or files
        out = mosaic_on_grid(paths, transform, shape, crs, "nearest", np.uint8, WATER_NODATA)  # mosaic
        if classes:  # class-coded local raster: translate to months of water
            out = np.where(np.isin(out, list(classes)), 12, np.where(out == WATER_NODATA, WATER_NODATA, 0))
            out = out.astype(np.uint8)
    n = out.size  # grid pixels
    LOG.info("water layer (%s): %.1f%% water all year, %.1f%% without data", source,
             100 * np.count_nonzero(out == 12) / n, 100 * np.count_nonzero(out == WATER_NODATA) / n)
    if np.all(out == WATER_NODATA):  # nothing covered the grid
        LOG.warning("the %s water layer has no data over the grid; no permanent water will be removed", source)
    return out


def otsu_threshold(values, bins=256):
    """Otsu's threshold of a sample, with the means of the two classes.

    Parameters
    ----------
    values : array_like
        Sample (e.g. dB backscatter of the shoreline band).
    bins : int, default 256
        Histogram bins between the 0.5th and 99.5th percentiles.

    Returns
    -------
    threshold : float
        Value that maximizes the between-class variance; when several
        splits tie (classes separated by an empty gap), the middle of the
        gap.
    low_mean, high_mean : float
        Means of the values below / at or above the threshold.

    References
    ----------
    .. [1] Otsu, N. (1979). A threshold selection method from gray-level histograms. IEEE
           Trans. Syst. Man Cybern. 9(1), 62-66. doi:10.1109/TSMC.1979.4310076
    """
    v = np.asarray(values, dtype=np.float64)  # sample
    lo, hi = np.percentile(v, [0.5, 99.5])  # robust histogram range
    hist, edges = np.histogram(np.clip(v, lo, hi), bins=bins, range=(lo, hi))  # class counts
    centres = 0.5 * (edges[:-1] + edges[1:])  # bin centres
    w0 = np.cumsum(hist)  # pixels at or below each bin
    w1 = w0[-1] - w0  # pixels above
    s0 = np.cumsum(hist * centres)  # sums below
    with np.errstate(divide="ignore", invalid="ignore"):  # empty classes at the ends
        between = w0 * w1 * (s0 / w0 - (s0[-1] - s0) / w1) ** 2  # between-class variance (unnormalized)
    between = np.nan_to_num(between[:-1], nan=-1.0)  # candidate splits (empty classes excluded)
    best = np.flatnonzero(between >= between.max() * (1 - 1e-9))  # ties: a flat plateau when classes do not overlap
    thr = float(0.5 * (edges[best[0] + 1] + edges[best[-1] + 1]))  # middle of the plateau (centre of the gap)
    return thr, float(v[v < thr].mean()), float(v[v >= thr].mean())


def refine_water_with_sar(coarse, pre_db, pixel_size, buffer_m=60.0, smoothing_m=3.0, min_area_m2=100.0,
                          min_contrast_db=3.0):
    """Place the coarse permanent-water shoreline using the pre-flood backscatter.

    See the module docstring for the rules (core / shoreline band / outside).

    Parameters
    ----------
    coarse : numpy.ndarray of bool
        Coarse permanent water on the analysis grid (e.g. JRC >= 4 months).
    pre_db : numpy.ndarray
        Pre-flood (reference) composite in dB; NaN where no data.
    pixel_size : tuple of float
        ``(xres, yres)`` in metres.
    buffer_m : float, default 60
        Half-width of the shoreline band (two JRC pixels).
    smoothing_m : float, default 3
        Focal-mean radius applied to ``pre_db`` before thresholding.
    min_area_m2 : float, default 100
        Water specks and land holes smaller than this are removed / filled.
    min_contrast_db : float, default 3
        Minimum separation of the dark and bright class means; below it the
        band is not bimodal and the coarse mask is returned unchanged.

    Returns
    -------
    mask : numpy.ndarray of bool
        Refined permanent water.
    info : dict
        ``applied``, ``threshold_db``, ``dark_mean_db``, ``bright_mean_db``,
        ``band_pct`` (share of grid in the band) and ``changed_pct`` (share
        of grid whose label changed), or ``reason`` when not applied.

    References
    ----------
    .. [1] Otsu, N. (1979). IEEE Trans. Syst. Man Cybern. 9(1), 62-66
    """
    coarse = np.asarray(coarse, dtype=bool)  # coarse water
    if not coarse.any():  # nothing to refine
        return coarse, dict(applied=False, reason="no coarse water on the grid")
    r = max(1, int(math.ceil(buffer_m / abs(pixel_size[0]))))  # buffer in pixels
    w8 = coarse.view(np.uint8)  # 0/1 view for the rank filters (no copy)
    zone = ndimage.maximum_filter(w8, size=2 * r + 1) > 0  # within the buffer of coarse water
    core = ndimage.minimum_filter(w8, size=2 * r + 1) > 0  # farther than the buffer from coarse land
    band = zone & ~core  # shoreline band to classify
    smooth = ndfi.focal_mean(pre_db, smoothing_m, pixel_size) if smoothing_m else np.asarray(pre_db, np.float32)
    have = np.isfinite(smooth)  # pixels with pre-flood data
    sample = smooth[band & have]  # band backscatter
    if sample.size < 1000:  # too few pixels for a histogram
        return coarse, dict(applied=False, reason=f"only {sample.size} pre-flood pixels in the shoreline band")
    thr, dark, bright = otsu_threshold(sample)  # land / water split
    info = dict(threshold_db=thr, dark_mean_db=dark, bright_mean_db=bright, band_pct=100 * band.mean())
    if bright - dark < min_contrast_db:  # not bimodal: refinement would be noise
        return coarse, dict(info, applied=False,
                            reason=f"dark/bright contrast {bright - dark:.1f} dB < {min_contrast_db} dB")
    with np.errstate(invalid="ignore"):  # NaN compares False
        dark_px = smooth < thr  # dark in the reference scan
    water = core | (band & dark_px)  # core always water; band by backscatter
    water |= band & ~have & coarse  # no pre-flood data: keep the coarse label
    min_px = ndfi.min_pixels_for_area(min_area_m2, pixel_size)  # cleanup size
    water = ndfi.remove_small_regions(water, min_px)  # drop water specks
    water |= ~ndfi.remove_small_regions(~water, min_px)  # fill small land holes
    info.update(applied=True, changed_pct=100 * np.count_nonzero(water != coarse) / water.size)
    return water, info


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
