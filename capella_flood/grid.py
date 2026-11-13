"""Analysis grid, resampling and UTM <-> geographic projection.

Every Capella GEO scan has its own map grid, so a pixel-wise change index
needs all inputs on one common grid. The grid is the intersection of the
scan footprints at a chosen resolution. Downsampling with
``method="average"`` on *linear intensity* is spatial multilooking: it
reduces speckle in proportion to the number of averaged pixels, without any
adaptive filtering.

Capella GEO products are delivered in UTM / WGS84, while the ancillary water
and elevation tiles are in geographic coordinates. :func:`warp_geographic`
samples such tiles onto the UTM analysis grid with the Kruger series of the
transverse Mercator projection (see :func:`utm_forward`), accurate to about
a millimetre inside a UTM zone (third-order series). NAD83 (USGS 3DEP) is treated as WGS84;
the ~1-2 m datum difference is irrelevant for 10-30 m ancillary data.
"""

from __future__ import annotations  # postpone annotation evaluation

import math  # floor / ceil for grid sizes

import numpy as np  # array maths
from scipy import ndimage  # interpolation

from . import raster  # Raster container and backend detection
from .raster import Raster, same_crs  # raster type and CRS comparison

METHODS = ("average", "bilinear", "nearest")  # supported resampling methods

# WGS84 ellipsoid and UTM constants
WGS84_A = 6378137.0  # semi-major axis (m)
WGS84_F = 1 / 298.257223563  # flattening
UTM_K0 = 0.9996  # scale on the central meridian
UTM_E0 = 500000.0  # false easting (m)
UTM_N0_SOUTH = 10000000.0  # false northing in the southern hemisphere (m)

_N = WGS84_F / (2 - WGS84_F)  # third flattening n
_A = WGS84_A / (1 + _N) * (1 + _N ** 2 / 4 + _N ** 4 / 64)  # rectifying radius
_ALPHA = (_N / 2 - 2 * _N ** 2 / 3 + 5 * _N ** 3 / 16,  # forward series coefficients
          13 * _N ** 2 / 48 - 3 * _N ** 3 / 5,
          61 * _N ** 3 / 240)
_BETA = (_N / 2 - 2 * _N ** 2 / 3 + 37 * _N ** 3 / 96,  # inverse series coefficients
         _N ** 2 / 48 + _N ** 3 / 15,
         17 * _N ** 3 / 480)
_DELTA = (2 * _N - 2 * _N ** 2 / 3 - 2 * _N ** 3,  # conformal -> geodetic latitude coefficients
          7 * _N ** 2 / 3 - 8 * _N ** 3 / 5,
          56 * _N ** 3 / 15)
_C = 2 * math.sqrt(_N) / (1 + _N)  # constant of the conformal latitude


# --------------------------------------------------------------------------
# UTM projection
# --------------------------------------------------------------------------
def utm_zone_from_epsg(epsg):
    """UTM zone and hemisphere of a WGS84 / UTM EPSG code.

    Parameters
    ----------
    epsg : int
        326zz (north) or 327zz (south).

    Returns
    -------
    zone : int
        UTM zone 1-60.
    south : bool
        True for the southern hemisphere.
    """
    if epsg is not None and 32601 <= epsg <= 32660:  # WGS84 / UTM north
        return epsg - 32600, False
    if epsg is not None and 32701 <= epsg <= 32760:  # WGS84 / UTM south
        return epsg - 32700, True
    raise ValueError(f"EPSG:{epsg} is not a WGS84 UTM zone (326zz / 327zz)")


def central_meridian(zone):
    """Central meridian (degrees) of a UTM zone."""
    return -183.0 + 6.0 * zone  # zone 1 is centred on 177 W


def utm_forward(lat, lon, zone, south=False):
    """Geographic (degrees) to UTM (metres), Kruger series.

    Parameters
    ----------
    lat, lon : array_like
        Latitude and longitude in degrees (WGS84).
    zone : int
        UTM zone.
    south : bool, default False
        Southern hemisphere (false northing 10 000 km).

    Returns
    -------
    easting, northing : numpy.ndarray
        UTM coordinates in metres.

    References
    ----------
    .. [1] Karney, C. F. F. (2011). Transverse Mercator with an accuracy of a few nanometers.
           J. Geod. 85, 475-485. doi:10.1007/s00190-011-0445-3 (Kruger series; truncated
           here at third order in n, ~1 mm within a UTM zone)
    """
    phi = np.radians(np.asarray(lat, dtype=np.float64))  # latitude (rad)
    dlam = np.radians(np.asarray(lon, dtype=np.float64) - central_meridian(zone))  # longitude from the CM (rad)
    s = np.sin(phi)  # sin(latitude)
    t = np.sinh(np.arctanh(s) - _C * np.arctanh(_C * s))  # tan of the conformal latitude
    xi_p = np.arctan2(t, np.cos(dlam))  # xi'
    eta_p = np.arctanh(np.sin(dlam) / np.sqrt(1 + t ** 2))  # eta'
    xi, eta = xi_p.copy(), eta_p.copy()  # series accumulators
    for j, a in enumerate(_ALPHA, start=1):  # Kruger series terms
        xi += a * np.sin(2 * j * xi_p) * np.cosh(2 * j * eta_p)
        eta += a * np.cos(2 * j * xi_p) * np.sinh(2 * j * eta_p)
    easting = UTM_E0 + UTM_K0 * _A * eta  # false easting added
    northing = UTM_K0 * _A * xi + (UTM_N0_SOUTH if south else 0.0)  # false northing in the south
    return easting, northing


def utm_inverse(easting, northing, zone, south=False):
    """UTM (metres) to geographic (degrees), Kruger series.

    Parameters
    ----------
    easting, northing : array_like
        UTM coordinates in metres.
    zone : int
        UTM zone.
    south : bool, default False
        Southern hemisphere.

    Returns
    -------
    lat, lon : numpy.ndarray
        Latitude and longitude in degrees (WGS84).

    References
    ----------
    .. [1] Karney, C. F. F. (2011). J. Geod. 85, 475-485 (inverse Kruger series)
    """
    xi = (np.asarray(northing, np.float64) - (UTM_N0_SOUTH if south else 0.0)) / (UTM_K0 * _A)  # xi
    eta = (np.asarray(easting, np.float64) - UTM_E0) / (UTM_K0 * _A)  # eta
    xi_p, eta_p = xi.copy(), eta.copy()  # series accumulators
    for j, b in enumerate(_BETA, start=1):  # inverse Kruger series
        xi_p -= b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        eta_p -= b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    chi = np.arcsin(np.sin(xi_p) / np.cosh(eta_p))  # conformal latitude
    phi = chi.copy()  # geodetic latitude accumulator
    for j, d in enumerate(_DELTA, start=1):  # conformal -> geodetic latitude
        phi += d * np.sin(2 * j * chi)
    lam = np.arctan2(np.sinh(eta_p), np.cos(xi_p))  # longitude from the CM
    return np.degrees(phi), np.degrees(lam) + central_meridian(zone)


def is_geographic(crs):
    """True for latitude/longitude CRSs (EPSG 4000-4999, e.g. 4326 WGS84, 4269 NAD83)."""
    epsg = raster.crs_epsg(crs)  # EPSG code if known
    return epsg is not None and 4000 <= epsg < 5000


def grid_lonlat_bounds(transform, shape, epsg, n_edge=50):
    """Longitude / latitude bounding box of a UTM grid.

    The four edges are sampled densely because straight UTM edges are
    curved in geographic coordinates.

    Returns
    -------
    tuple of float
        ``(lon_min, lat_min, lon_max, lat_max)`` in degrees.
    """
    zone, south = utm_zone_from_epsg(epsg)  # projection parameters
    x0, dx, _, y0, _, dy = transform  # grid transform
    h, w = shape  # grid size
    s = np.linspace(0.0, 1.0, n_edge)  # positions along each edge
    xs = np.concatenate([x0 + s * w * dx, np.full(n_edge, x0 + w * dx), x0 + s * w * dx, np.full(n_edge, x0)])  # edge x
    ys = np.concatenate([np.full(n_edge, y0), y0 + s * h * dy, np.full(n_edge, y0 + h * dy), y0 + s * h * dy])  # edge y
    lat, lon = utm_inverse(xs, ys, zone, south)  # edges in degrees
    return float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())


# --------------------------------------------------------------------------
# Common grid
# --------------------------------------------------------------------------
def common_grid(rasters, resolution=None):
    """Footprint intersection of several rasters on a north-up grid.

    Parameters
    ----------
    rasters : list of Raster
        Inputs (data or header-only); the first one defines the output CRS.
    resolution : float, optional
        Output pixel size in CRS units (metres for UTM). Defaults to the
        coarsest native pixel size among the inputs.

    Returns
    -------
    transform : tuple
        GDAL geotransform of the grid.
    shape : tuple of int
        ``(rows, cols)``.
    crs : object
        CRS of the grid (that of the first raster).
    """
    ref = rasters[0]  # reference raster
    boxes = []  # bounds in the reference CRS
    for r in rasters:  # collect footprints
        if not r.is_north_up:  # rotated grids need GDAL
            raise ValueError("rotated rasters are not supported; north-up GeoTIFFs are required")
        if same_crs(r.crs, ref.crs):  # bounds already in the reference CRS
            boxes.append(r.bounds)
        elif raster.rasterio is not None:  # reproject the bounds with rasterio
            from rasterio.warp import transform_bounds  # local import: optional dependency
            boxes.append(transform_bounds(r.crs, ref.crs, *r.bounds))
        else:
            raise ValueError("inputs use different CRSs; install rasterio to reproject them")
    left = max(b[0] for b in boxes)  # intersection, left edge
    bottom = max(b[1] for b in boxes)  # intersection, bottom edge
    right = min(b[2] for b in boxes)  # intersection, right edge
    top = min(b[3] for b in boxes)  # intersection, top edge
    if right <= left or top <= bottom:  # disjoint footprints
        raise ValueError("raster footprints do not overlap")
    res = float(resolution) if resolution else max(max(r.res) for r in rasters if same_crs(r.crs, ref.crs))  # pixel size
    cols = int(math.floor((right - left) / res + 1e-9))  # whole pixels across
    rows = int(math.floor((top - bottom) / res + 1e-9))  # whole pixels down
    if rows < 1 or cols < 1:  # overlap smaller than one pixel
        raise ValueError("overlap is smaller than one output pixel")
    return (left, res, 0.0, top, 0.0, -res), (rows, cols), ref.crs  # north-up grid


def expand_grid(transform, shape, resolution, margin_cells=2):
    """Grid covering the same area at another resolution, with a margin.

    Used to compute slope at the DEM's native spacing before resampling it
    onto the (finer) analysis grid.

    Returns
    -------
    transform : tuple
        GDAL geotransform of the new grid.
    shape : tuple of int
        ``(rows, cols)`` of the new grid.
    """
    x0, dx, _, y0, _, dy = transform  # analysis grid
    width, height = shape[1] * abs(dx), shape[0] * abs(dy)  # extent in metres
    m = margin_cells * resolution  # margin in metres
    cols = int(math.ceil((width + 2 * m) / resolution))  # columns incl. margin
    rows = int(math.ceil((height + 2 * m) / resolution))  # rows incl. margin
    return (x0 - m, resolution, 0.0, y0 + m, 0.0, -resolution), (rows, cols)


# --------------------------------------------------------------------------
# Sampling helpers
# --------------------------------------------------------------------------
def _target_centres(transform, shape, r0, r1):
    """Map x / y of the target pixel centres in rows ``r0:r1``."""
    x0, dx, _, y0, _, dy = transform  # target grid
    xs = x0 + (np.arange(shape[1]) + 0.5) * dx  # column-centre x
    ys = y0 + (np.arange(r0, r1) + 0.5) * dy  # row-centre y
    return np.meshgrid(xs, ys)  # (r1 - r0, W) coordinate grids


def _fractional_index(src, x, y):
    """Fractional (row, col) of map points in ``src``, 0 = first pixel centre."""
    sx0, sdx, _, sy0, _, sdy = src.transform  # source grid
    return (y - sy0) / sdy - 0.5, (x - sx0) / sdx - 0.5  # pixel-centre units


def _sample(src, rows, cols, method, out_dtype, fill):
    """Sample ``src`` at fractional pixel positions.

    ``nearest`` copies values (keeping the dtype); ``bilinear`` interpolates
    valid pixels only and needs at least half of the weight from valid data.
    """
    if method == "nearest":  # index lookup
        out = np.full(rows.shape, fill, dtype=out_dtype)  # default: fill value
        ri = np.floor(rows + 0.5).astype(np.int64)  # nearest row
        ci = np.floor(cols + 0.5).astype(np.int64)  # nearest column
        inside = (ri >= 0) & (ri < src.shape[0]) & (ci >= 0) & (ci < src.shape[1])  # within the source
        vals = src.data[ri[inside], ci[inside]]  # candidate values
        ok = src.valid_mask()[ri[inside], ci[inside]]  # skip source nodata
        idx = np.flatnonzero(inside)  # flat positions inside the source
        out.ravel()[idx[ok]] = vals[ok]  # copy valid values
        return out
    valid = src.valid_mask()  # usable source pixels
    data = np.where(valid, src.data, 0.0).astype(np.float64)  # zero-fill invalid pixels
    num = ndimage.map_coordinates(data, [rows, cols], order=1, mode="constant", cval=0.0)  # weighted values
    den = ndimage.map_coordinates(valid.astype(np.float64), [rows, cols], order=1, mode="constant", cval=0.0)  # weights
    ok = den >= 0.5 - 1e-6  # at least half the weight from valid pixels (tolerant of exact ties)
    return np.where(ok, num / np.maximum(den, 1e-12), np.nan).astype(np.float32)  # normalized interpolation


def _fill_value(src, method):
    """Output dtype and fill value for a sampling method."""
    if method == "nearest":  # keep the dtype of categorical data
        dtype = src.data.dtype  # source dtype
        fill = src.nodata if src.nodata is not None else (np.nan if np.issubdtype(dtype, np.floating) else 0)
        return dtype, fill
    return np.float32, np.nan  # continuous output


# --------------------------------------------------------------------------
# Resampling (same CRS)
# --------------------------------------------------------------------------
def resample(src, transform, shape, crs=None, method="average", strip_rows=1024):
    """Resample a raster onto a target grid.

    Parameters
    ----------
    src : Raster
        Source raster (its ``valid_mask`` defines usable pixels).
    transform, shape, crs
        Target grid from :func:`common_grid`.
    method : {"average", "bilinear", "nearest"}
        ``average`` is the mean of all source pixels whose centres fall in
        a target pixel (bilinear where none do, i.e. when upsampling); use
        it for intensities. ``nearest`` keeps the dtype (classes, masks);
        ``bilinear`` suits smooth fields such as slope.
    strip_rows : int, default 1024
        Rows processed per block.

    Returns
    -------
    Raster
        Resampled raster. Continuous methods return float32 with NaN nodata.
    """
    if method not in METHODS:  # validate the method name
        raise ValueError(f"method must be one of {METHODS}")
    crs = src.crs if crs is None else crs  # default to the source CRS
    if not same_crs(src.crs, crs) or not src.is_north_up:  # needs a true reprojection
        return _rasterio_reproject(src, transform, shape, crs, method)
    if method == "average":  # block averaging
        return Raster(_average(src, transform, shape, strip_rows), tuple(transform), crs, float("nan"))
    dtype, fill = _fill_value(src, method)  # output type
    out = np.empty(shape, dtype=dtype)  # target array
    for r0 in range(0, shape[0], strip_rows):  # target strips
        r1 = min(shape[0], r0 + strip_rows)  # strip end
        x, y = _target_centres(transform, shape, r0, r1)  # target centres
        rows, cols = _fractional_index(src, x, y)  # positions in the source
        out[r0:r1] = _sample(src, rows, cols, method, dtype, fill)  # sample
    nodata = fill if (method == "bilinear" or src.nodata is not None or np.issubdtype(dtype, np.floating)) else None
    return Raster(out, tuple(transform), crs, nodata)


def resample_streaming(header, read_rows, transform, shape, method="average", strip_rows=256):
    """Resample a large raster block by block (same CRS, north-up).

    The target grid is processed in strips of ``strip_rows`` rows. For each
    strip only the source rows it covers (plus a one-row margin) are read,
    converted by ``read_rows`` and resampled with the same code as
    :func:`resample`. Every source pixel centre falls in exactly one target
    strip, so ``average`` gives identical results to the in-memory version.
    Peak memory is set by one source block, not by the source image.

    Parameters
    ----------
    header : Raster
        Header of the source (from :func:`raster.read_header`).
    read_rows : callable
        ``read_rows(r0, r1)`` returns source rows ``r0:r1`` as float32 with
        NaN for invalid pixels (e.g. calibrated sigma0).
    transform, shape
        Target grid (same CRS as the source).
    method : {"average", "bilinear"}, default "average"
        Resampling method.
    strip_rows : int, default 256
        Target rows per strip.

    Returns
    -------
    numpy.ndarray of float32
        Resampled image, NaN where no valid source data exists.
    """
    if method not in ("average", "bilinear"):  # nearest is for small categorical rasters
        raise ValueError("streaming supports 'average' and 'bilinear'")
    if not header.is_north_up:  # rotated grids need GDAL
        raise ValueError("rotated rasters are not supported")
    sx0, sdx, _, sy0, _, sdy = header.transform  # source grid
    x0, dx, _, y0, _, dy = transform  # target grid
    src_rows = header.shape[0]  # source height
    out = np.full(shape, np.nan, dtype=np.float32)  # target image
    for d0 in range(0, shape[0], strip_rows):  # target strips
        d1 = min(shape[0], d0 + strip_rows)  # strip end
        a = (y0 + d0 * dy - sy0) / sdy  # fractional source row at the strip top
        b = (y0 + d1 * dy - sy0) / sdy  # fractional source row at the strip bottom
        s0 = max(0, int(math.floor(min(a, b))) - 1)  # first source row needed (one-row margin)
        s1 = min(src_rows, int(math.ceil(max(a, b))) + 1)  # last source row needed (exclusive)
        if s1 <= s0:  # strip outside the source footprint
            continue
        block = Raster(read_rows(s0, s1), (sx0, sdx, 0.0, sy0 + s0 * sdy, 0.0, sdy), header.crs,
                       float("nan"))  # source block with its own transform
        sub_t = (x0, dx, 0.0, y0 + d0 * dy, 0.0, dy)  # transform of the target strip
        sub_shape = (d1 - d0, shape[1])  # size of the target strip
        out[d0:d1] = resample(block, sub_t, sub_shape, block.crs, method, strip_rows).data  # same code as in memory
    return out


def _average(src, transform, shape, strip_rows):
    """Mean of valid source pixels whose centres fall in each target pixel."""
    sx0, sdx, _, sy0, _, sdy = src.transform  # source grid
    x0, dx, y0, dy = transform[0], transform[1], transform[3], transform[5]  # target grid
    h, w = shape  # target size
    sums = np.zeros(h * w, dtype=np.float64)  # value sums per target pixel
    counts = np.zeros(h * w, dtype=np.float64)  # valid source pixels per target pixel
    valid = src.valid_mask()  # usable source pixels
    xs = sx0 + (np.arange(src.shape[1]) + 0.5) * sdx  # source column-centre x
    tc = np.floor((xs - x0) / dx).astype(np.int64)  # target column of each source column
    col_ok = (tc >= 0) & (tc < w)  # source columns landing inside the target
    for r0 in range(0, src.shape[0], strip_rows):  # source rows in blocks
        r1 = min(src.shape[0], r0 + strip_rows)  # block end
        ys = sy0 + (np.arange(r0, r1) + 0.5) * sdy  # source row-centre y
        tr = np.floor((ys - y0) / dy).astype(np.int64)  # target row of each source row
        row_ok = (tr >= 0) & (tr < h)  # source rows landing inside the target
        rr, cc = np.nonzero(valid[r0:r1] & row_ok[:, None] & col_ok[None, :])  # usable source pixels
        flat = tr[rr] * w + tc[cc]  # flat target index of each usable pixel
        sums += np.bincount(flat, weights=src.data[r0:r1][rr, cc].astype(np.float64), minlength=h * w)  # accumulate
        counts += np.bincount(flat, minlength=h * w)  # count contributors
    out = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan).reshape(shape).astype(np.float32)  # block means
    empty = counts.reshape(shape) == 0  # target pixels without a source centre (upsampling)
    if empty.any():  # fill them by interpolation
        out = np.where(empty, resample(src, transform, shape, src.crs, "bilinear", strip_rows).data, out)
    return out


# --------------------------------------------------------------------------
# Reprojection
# --------------------------------------------------------------------------
def warp_geographic(src, transform, shape, crs, method="nearest", strip_rows=512):
    """Sample a latitude/longitude raster onto a UTM grid.

    Each target pixel centre is projected to latitude/longitude with
    :func:`utm_inverse` and the source is sampled there.

    Parameters
    ----------
    src : Raster
        Geographic raster (x = longitude, y = latitude, degrees).
    transform, shape : tuple
        Target UTM grid.
    crs : object
        Target CRS (WGS84 / UTM, EPSG 326zz or 327zz).
    method : {"nearest", "bilinear"}, default "nearest"
        Sampling method (nearest keeps the dtype).
    strip_rows : int, default 512
        Target rows per block.

    Returns
    -------
    Raster
        Source values on the target grid; the fill value where ``src``
        has no (valid) data.
    """
    if method not in ("nearest", "bilinear"):  # averaging is not needed for 10-30 m ancillary data
        raise ValueError("warp_geographic supports 'nearest' and 'bilinear'")
    zone, south = utm_zone_from_epsg(raster.crs_epsg(crs))  # projection parameters
    dtype, fill = _fill_value(src, method)  # output type
    out = np.empty(shape, dtype=dtype)  # target array
    for r0 in range(0, shape[0], strip_rows):  # target strips
        r1 = min(shape[0], r0 + strip_rows)  # strip end
        e, n = _target_centres(transform, shape, r0, r1)  # UTM centres
        lat, lon = utm_inverse(e, n, zone, south)  # geographic centres
        rows, cols = _fractional_index(src, lon, lat)  # positions in the source
        out[r0:r1] = _sample(src, rows, cols, method, dtype, fill)  # sample
    return Raster(out, tuple(transform), crs, fill)


def warp_to_grid(src, transform, shape, crs, method):
    """Put any raster on the analysis grid (same CRS, geographic or other).

    Parameters
    ----------
    src : Raster
        Source raster.
    transform, shape, crs
        Analysis grid.
    method : {"average", "bilinear", "nearest"}
        Resampling method (``average`` is only used for same-CRS sources).

    Returns
    -------
    Raster
        Source values on the analysis grid.
    """
    if same_crs(src.crs, crs) and src.is_north_up:  # plain resampling
        return resample(src, transform, shape, crs, method)
    if is_geographic(src.crs) and src.is_north_up:  # built-in UTM warp
        return warp_geographic(src, transform, shape, crs, "bilinear" if method == "average" else method)
    return _rasterio_reproject(src, transform, shape, crs, method)  # anything else needs GDAL


def _rasterio_reproject(src, transform, shape, crs, method):  # pragma: no cover - needs rasterio
    """Reproject with rasterio.warp (any other CRS combination)."""
    if raster.rasterio is None:  # no GDAL available
        raise ValueError("reprojection between these CRSs requires rasterio (pip install rasterio)")
    from rasterio.transform import Affine  # local import: optional dependency
    from rasterio.warp import Resampling, reproject  # warping engine
    nearest = method == "nearest"  # categorical data keeps its dtype
    dtype = src.data.dtype if nearest else np.float32  # output dtype
    fill = src.nodata if (nearest and src.nodata is not None) else (0 if nearest else np.nan)  # fill value
    out = np.full(shape, fill, dtype=dtype)  # target array
    data = src.data if nearest else np.where(src.valid_mask(), src.data, np.nan).astype(np.float32)  # source
    reproject(source=data, destination=out, src_transform=Affine.from_gdal(*src.transform),
              src_crs=src.crs, src_nodata=src.nodata if nearest else np.nan,
              dst_transform=Affine.from_gdal(*transform), dst_crs=crs, dst_nodata=fill,
              resampling=getattr(Resampling, method))  # GDAL warp
    return Raster(out, tuple(transform), crs, fill)
