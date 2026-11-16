"""Analysis grid, resampling and UTM <-> geographic projection.

Where this fits
---------------
Every Capella GEO scan has its own map grid, so a pixel-wise change index
needs all inputs on one common grid. Stage 1 first calls
:func:`compute_common_grid` to define that grid (the intersection of the
scan footprints at a chosen resolution), then puts every scan and every
ancillary layer onto it with the resampling functions in this module.

Downsampling with ``method="average"`` on *linear intensity* is spatial
multilooking: it reduces speckle in proportion to the number of averaged
pixels, without any adaptive filtering.

Projection
----------
Capella GEO products are delivered in UTM / WGS84, while the ancillary
water and elevation tiles are in geographic coordinates.
:func:`warp_lonlat_to_utm` samples such tiles onto the UTM analysis grid
with the Kruger series of the transverse Mercator projection (see
:func:`latlon_to_utm`), accurate to about a millimeter inside a UTM zone
(third-order series). NAD83 (USGS 3DEP) is treated as WGS84; the ~1-2 m
datum difference is irrelevant for 10-30 m ancillary data.
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# floor / ceil / sqrt for grid sizes and constants.
import math

# Array math.
import numpy as np
# Interpolation (map_coordinates).
from scipy import ndimage

# Building blocks used here (see capella_flood/core).
from . import geotiff_io
from .geotiff_io import Raster, same_crs


# Supported resampling methods.
METHODS = ("average", "bilinear", "nearest")

# --------------------------------------------------------------------------
# WGS84 ellipsoid and UTM constants
# --------------------------------------------------------------------------
# Semi-major axis (m).
WGS84_A = 6378137.0
# Flattening.
WGS84_F = 1 / 298.257223563
# Scale factor on the central meridian.
UTM_K0 = 0.9996
# False easting (m).
UTM_E0 = 500000.0
# False northing in the southern hemisphere (m).
UTM_N0_SOUTH = 10000000.0

# Third flattening n.
_N = WGS84_F / (2 - WGS84_F)
# Rectifying radius A (Karney 2011, eq. 14).
_A = WGS84_A / (1 + _N) * (1 + _N ** 2 / 4 + _N ** 4 / 64)
# Forward Kruger series coefficients alpha_1..3.
_ALPHA = (_N / 2 - 2 * _N ** 2 / 3 + 5 * _N ** 3 / 16,
          13 * _N ** 2 / 48 - 3 * _N ** 3 / 5,
          61 * _N ** 3 / 240)
# Inverse Kruger series coefficients beta_1..3.
_BETA = (_N / 2 - 2 * _N ** 2 / 3 + 37 * _N ** 3 / 96,
         _N ** 2 / 48 + _N ** 3 / 15,
         17 * _N ** 3 / 480)
# Coefficients converting conformal to geodetic latitude.
_DELTA = (2 * _N - 2 * _N ** 2 / 3 - 2 * _N ** 3,
          7 * _N ** 2 / 3 - 8 * _N ** 3 / 5,
          56 * _N ** 3 / 15)
# Constant of the conformal latitude (equals the first eccentricity e).
_C = 2 * math.sqrt(_N) / (1 + _N)


# --------------------------------------------------------------------------
# UTM projection
# --------------------------------------------------------------------------
def utm_zone_from_epsg(epsg):
    """Return the UTM zone and hemisphere of a WGS84 / UTM EPSG code.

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

    Raises
    ------
    ValueError
        If ``epsg`` is not a WGS84 / UTM code.
    """
    # WGS84 / UTM north: EPSG 32601-32660.
    if epsg is not None and 32601 <= epsg <= 32660:
        return epsg - 32600, False
    # WGS84 / UTM south: EPSG 32701-32760.
    if epsg is not None and 32701 <= epsg <= 32760:
        return epsg - 32700, True
    raise ValueError(f"EPSG:{epsg} is not a WGS84 UTM zone (326zz / 327zz)")


def utm_central_meridian(zone):
    """Return the central meridian of a UTM zone.

    Parameters
    ----------
    zone : int
        UTM zone 1-60.

    Returns
    -------
    float
        Longitude in degrees (zone 1 is centered on 177 W).
    """
    # Zones are 6 degrees wide, starting at 180 W.
    return -183.0 + 6.0 * zone


def latlon_to_utm(lat, lon, zone, south=False):
    """Project geographic coordinates to UTM (Kruger series).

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
    easting : numpy.ndarray
        UTM easting in meters.
    northing : numpy.ndarray
        UTM northing in meters.

    References
    ----------
    .. [1] Karney, C. F. F. (2011). Transverse Mercator with an accuracy
           of a few nanometers. J. Geod. 85, 475-485.
           doi:10.1007/s00190-011-0445-3 (Kruger series; truncated here at
           third order in n, ~1 mm within a UTM zone)
    """
    # Latitude in radians.
    phi = np.radians(np.asarray(lat, dtype=np.float64))
    # Longitude relative to the central meridian, in radians.
    dlam = np.radians(np.asarray(lon, dtype=np.float64)
                      - utm_central_meridian(zone))
    # tan of the conformal latitude (Karney 2011, eq. 7-9).
    s = np.sin(phi)
    t = np.sinh(np.arctanh(s) - _C * np.arctanh(_C * s))
    # Gauss-Schreiber coordinates xi', eta' on the sphere.
    xi_p = np.arctan2(t, np.cos(dlam))
    eta_p = np.arctanh(np.sin(dlam) / np.sqrt(1 + t ** 2))
    # Add the Kruger series terms to get xi, eta on the ellipsoid.
    xi, eta = xi_p.copy(), eta_p.copy()
    for j, a in enumerate(_ALPHA, start=1):
        xi += a * np.sin(2 * j * xi_p) * np.cosh(2 * j * eta_p)
        eta += a * np.cos(2 * j * xi_p) * np.sinh(2 * j * eta_p)
    # Scale to meters and add the false easting / northing.
    easting = UTM_E0 + UTM_K0 * _A * eta
    northing = UTM_K0 * _A * xi + (UTM_N0_SOUTH if south else 0.0)
    return easting, northing


def utm_to_latlon(easting, northing, zone, south=False):
    """Unproject UTM coordinates to geographic ones (Kruger series).

    Parameters
    ----------
    easting, northing : array_like
        UTM coordinates in meters.
    zone : int
        UTM zone.
    south : bool, default False
        Southern hemisphere.

    Returns
    -------
    lat : numpy.ndarray
        Latitude in degrees (WGS84).
    lon : numpy.ndarray
        Longitude in degrees (WGS84).

    References
    ----------
    .. [1] Karney, C. F. F. (2011). J. Geod. 85, 475-485 (inverse Kruger
           series)
    """
    # Normalized northing and easting (xi, eta).
    false_northing = UTM_N0_SOUTH if south else 0.0
    xi = ((np.asarray(northing, np.float64) - false_northing)
          / (UTM_K0 * _A))
    eta = (np.asarray(easting, np.float64) - UTM_E0) / (UTM_K0 * _A)
    # Subtract the inverse series to get the spherical xi', eta'.
    xi_p, eta_p = xi.copy(), eta.copy()
    for j, b in enumerate(_BETA, start=1):
        xi_p -= b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        eta_p -= b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    # Conformal latitude chi.
    chi = np.arcsin(np.sin(xi_p) / np.cosh(eta_p))
    # Series from conformal to geodetic latitude.
    phi = chi.copy()
    for j, d in enumerate(_DELTA, start=1):
        phi += d * np.sin(2 * j * chi)
    # Longitude relative to the central meridian.
    lam = np.arctan2(np.sinh(eta_p), np.cos(xi_p))
    return np.degrees(phi), np.degrees(lam) + utm_central_meridian(zone)


def is_geographic_crs(crs):
    """Return whether a CRS uses latitude/longitude degrees.

    Parameters
    ----------
    crs : object
        CRS from either raster backend.

    Returns
    -------
    bool
        True for EPSG codes 4000-4999 (e.g. 4326 WGS84, 4269 NAD83).
    """
    # EPSG code if known.
    epsg = geotiff_io.epsg_from_crs(crs)
    return epsg is not None and 4000 <= epsg < 5000


def grid_lonlat_bounds(transform, shape, epsg, n_edge=50):
    """Return the longitude / latitude bounding box of a UTM grid.

    The four edges are sampled densely because straight UTM edges are
    curved in geographic coordinates.

    Parameters
    ----------
    transform : tuple of float
        GDAL geotransform of the grid.
    shape : tuple of int
        ``(rows, cols)``.
    epsg : int
        WGS84 / UTM EPSG code of the grid.
    n_edge : int, default 50
        Points sampled along each edge.

    Returns
    -------
    tuple of float
        ``(lon_min, lat_min, lon_max, lat_max)`` in degrees.
    """
    # Projection parameters of the grid.
    zone, south = utm_zone_from_epsg(epsg)
    # Grid origin, pixel size and size.
    x0, dx, _, y0, _, dy = transform
    h, w = shape
    # Fractions 0..1 along each edge.
    s = np.linspace(0.0, 1.0, n_edge)
    # x and y of points along the top, right, bottom and left edges.
    xs = np.concatenate([x0 + s * w * dx, np.full(n_edge, x0 + w * dx),
                         x0 + s * w * dx, np.full(n_edge, x0)])
    ys = np.concatenate([np.full(n_edge, y0), y0 + s * h * dy,
                         np.full(n_edge, y0 + h * dy), y0 + s * h * dy])
    # Edge points in degrees, then their extremes.
    lat, lon = utm_to_latlon(xs, ys, zone, south)
    return (float(lon.min()), float(lat.min()),
            float(lon.max()), float(lat.max()))


# --------------------------------------------------------------------------
# Common grid
# --------------------------------------------------------------------------
def compute_common_grid(rasters, resolution=None):
    """Define a north-up grid over the footprint intersection of rasters.

    Parameters
    ----------
    rasters : list of Raster
        Inputs (data or header-only); the first one defines the output
        CRS.
    resolution : float, optional
        Output pixel size in CRS units (meters for UTM). Defaults to the
        coarsest native pixel size among the inputs.

    Returns
    -------
    transform : tuple
        GDAL geotransform of the grid.
    shape : tuple of int
        ``(rows, cols)``.
    crs : object
        CRS of the grid (that of the first raster).

    Raises
    ------
    ValueError
        If an input is rotated, the CRSs differ without rasterio, or the
        footprints do not overlap by at least one output pixel.
    """
    # The first raster is the reference for the output CRS.
    ref = rasters[0]
    # Bounding boxes of every input, expressed in the reference CRS.
    boxes = []
    for r in rasters:
        # Rotated grids would need a full GDAL warp.
        if not r.is_north_up:
            raise ValueError("rotated rasters are not supported; "
                             "north-up GeoTIFFs are required")
        if same_crs(r.crs, ref.crs):
            # Bounds are already in the reference CRS.
            boxes.append(r.bounds)
        elif geotiff_io.rasterio is not None:
            # Reproject the bounds with rasterio (optional dependency).
            from rasterio.warp import transform_bounds
            boxes.append(transform_bounds(r.crs, ref.crs, *r.bounds))
        else:
            raise ValueError("inputs use different CRSs; "
                             "install rasterio to reproject them")
    # Intersection of all boxes.
    left = max(b[0] for b in boxes)
    bottom = max(b[1] for b in boxes)
    right = min(b[2] for b in boxes)
    top = min(b[3] for b in boxes)
    if right <= left or top <= bottom:
        raise ValueError("raster footprints do not overlap")
    # Pixel size: as requested, else the coarsest same-CRS input.
    if resolution:
        res = float(resolution)
    else:
        res = max(max(r.res) for r in rasters if same_crs(r.crs, ref.crs))
    # Whole pixels that fit in the intersection (tolerant of round-off).
    cols = int(math.floor((right - left) / res + 1e-9))
    rows = int(math.floor((top - bottom) / res + 1e-9))
    if rows < 1 or cols < 1:
        raise ValueError("overlap is smaller than one output pixel")
    # North-up grid anchored at the upper-left corner of the intersection.
    return (left, res, 0.0, top, 0.0, -res), (rows, cols), ref.crs


def padded_grid_at_resolution(transform, shape, resolution, margin_cells=2):
    """Define a grid over the same area at another resolution, padded.

    Used to compute slope at the DEM's native spacing before resampling it
    onto the (finer) analysis grid.

    Parameters
    ----------
    transform : tuple of float
        GDAL geotransform of the analysis grid.
    shape : tuple of int
        ``(rows, cols)`` of the analysis grid.
    resolution : float
        Pixel size of the new grid (meters).
    margin_cells : int, default 2
        Extra cells of the new grid added on every side.

    Returns
    -------
    transform : tuple
        GDAL geotransform of the new grid.
    shape : tuple of int
        ``(rows, cols)`` of the new grid.
    """
    # Analysis grid origin and pixel size.
    x0, dx, _, y0, _, dy = transform
    # Extent of the analysis grid in meters.
    width, height = shape[1] * abs(dx), shape[0] * abs(dy)
    # Margin in meters.
    m = margin_cells * resolution
    # Cells needed to cover the extent plus a margin on both sides.
    cols = int(math.ceil((width + 2 * m) / resolution))
    rows = int(math.ceil((height + 2 * m) / resolution))
    # Shift the origin outward by the margin.
    return (x0 - m, resolution, 0.0, y0 + m, 0.0, -resolution), (rows, cols)


# --------------------------------------------------------------------------
# Sampling helpers
# --------------------------------------------------------------------------
def _pixel_center_coords(transform, shape, r0, r1):
    """Return map coordinates of the pixel centers in rows ``r0:r1``.

    Parameters
    ----------
    transform : tuple of float
        North-up geotransform of the target grid.
    shape : tuple of int
        ``(rows, cols)`` of the target grid.
    r0, r1 : int
        First row and end row (exclusive).

    Returns
    -------
    x : numpy.ndarray
        Map x of every center, shape ``(r1 - r0, cols)``.
    y : numpy.ndarray
        Map y of every center, shape ``(r1 - r0, cols)``.
    """
    # Target origin and pixel size.
    x0, dx, _, y0, _, dy = transform
    # x of every column center and y of every row center.
    xs = x0 + (np.arange(shape[1]) + 0.5) * dx
    ys = y0 + (np.arange(r0, r1) + 0.5) * dy
    # Broadcast to 2-D coordinate grids.
    return np.meshgrid(xs, ys)


def _fractional_pixel_index(src, x, y):
    """Convert map coordinates to fractional pixel positions in ``src``.

    Parameters
    ----------
    src : Raster
        North-up source raster.
    x, y : numpy.ndarray
        Map coordinates.

    Returns
    -------
    rows : numpy.ndarray
        Fractional row positions; 0 is the center of the first row.
    cols : numpy.ndarray
        Fractional column positions; 0 is the center of the first
        column.
    """
    # Source origin and pixel size.
    sx0, sdx, _, sy0, _, sdy = src.transform
    # Distance in pixels from the origin, minus half a pixel so integer
    # values fall on pixel centers.
    return (y - sy0) / sdy - 0.5, (x - sx0) / sdx - 0.5


def _sample_at_positions(src, rows, cols, method, out_dtype, fill):
    """Sample ``src`` at fractional pixel positions.

    ``nearest`` copies values (keeping the dtype); ``bilinear``
    interpolates valid pixels only and needs at least half of the weight
    from valid data.

    Parameters
    ----------
    src : Raster
        Source raster.
    rows, cols : numpy.ndarray
        Fractional positions (see :func:`_fractional_pixel_index`).
    method : {"nearest", "bilinear"}
        Sampling method.
    out_dtype : numpy dtype
        Output dtype for ``nearest``.
    fill : scalar
        Value where ``nearest`` finds no valid source pixel.

    Returns
    -------
    numpy.ndarray
        Sampled values; ``bilinear`` returns float32 with NaN for no data.
    """
    if method == "nearest":
        # Start with the fill value everywhere.
        out = np.full(rows.shape, fill, dtype=out_dtype)
        # Round to the nearest pixel (floor(x + 0.5)).
        ri = np.floor(rows + 0.5).astype(np.int64)
        ci = np.floor(cols + 0.5).astype(np.int64)
        # Positions that fall inside the source image.
        inside = ((ri >= 0) & (ri < src.shape[0])
                  & (ci >= 0) & (ci < src.shape[1]))
        # Candidate values and whether each is valid in the source.
        vals = src.data[ri[inside], ci[inside]]
        ok = src.valid_mask()[ri[inside], ci[inside]]
        # Flat output positions of the inside points; copy valid values.
        idx = np.flatnonzero(inside)
        out.ravel()[idx[ok]] = vals[ok]
        return out
    # Bilinear: interpolate the zero-filled data and the validity mask
    # separately, then divide (normalized convolution).
    valid = src.valid_mask()
    data = np.where(valid, src.data, 0.0).astype(np.float64)
    # Weighted sum of valid values.
    num = ndimage.map_coordinates(data, [rows, cols], order=1,
                                  mode="constant", cval=0.0)
    # Sum of the weights that came from valid pixels.
    den = ndimage.map_coordinates(valid.astype(np.float64), [rows, cols],
                                  order=1, mode="constant", cval=0.0)
    # Require at least half the weight from valid pixels (tolerant of
    # exact ties).
    ok = den >= 0.5 - 1e-6
    return np.where(ok, num / np.maximum(den, 1e-12),
                    np.nan).astype(np.float32)


def _output_dtype_and_fill(src, method):
    """Choose the output dtype and fill value of a sampling method.

    Parameters
    ----------
    src : Raster
        Source raster.
    method : {"nearest", "bilinear", "average"}
        Sampling method.

    Returns
    -------
    dtype : numpy dtype
        Output data type.
    fill : scalar
        Value used where there is no data.
    """
    if method == "nearest":
        # Categorical data keeps its dtype and nodata value.
        dtype = src.data.dtype
        if src.nodata is not None:
            fill = src.nodata
        else:
            fill = np.nan if np.issubdtype(dtype, np.floating) else 0
        return dtype, fill
    # Continuous output: float32 with NaN.
    return np.float32, np.nan


# --------------------------------------------------------------------------
# Resampling (same CRS)
# --------------------------------------------------------------------------
def resample(src, transform, shape, crs=None, method="average",
             strip_rows=1024):
    """Resample a raster onto a target grid.

    Parameters
    ----------
    src : Raster
        Source raster (its ``valid_mask`` defines usable pixels).
    transform : tuple of float
        GDAL geotransform of the target grid from :func:`compute_common_grid`.
    shape : tuple of int
        ``(rows, cols)`` of the target grid from :func:`compute_common_grid`.
    crs : object
        CRS of the target grid from :func:`compute_common_grid`.
    method : {"average", "bilinear", "nearest"}
        ``average`` is the mean of all source pixels whose centers fall in
        a target pixel (bilinear where none do, i.e. when upsampling); use
        it for intensities. ``nearest`` keeps the dtype (classes, masks);
        ``bilinear`` suits smooth fields such as slope.
    strip_rows : int, default 1024
        Rows processed per block.

    Returns
    -------
    Raster
        Resampled raster. Continuous methods return float32 with NaN
        nodata.

    Raises
    ------
    ValueError
        If ``method`` is unknown.
    """
    # Validate the method name.
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    # Default to the source CRS.
    crs = src.crs if crs is None else crs
    # Different CRS or rotated source: needs a true reprojection.
    if not same_crs(src.crs, crs) or not src.is_north_up:
        return _rasterio_reproject(src, transform, shape, crs, method)
    # Block averaging (multilooking).
    if method == "average":
        averaged = _block_average(src, transform, shape, strip_rows)
        return Raster(averaged, tuple(transform), crs, float("nan"))
    # Nearest / bilinear: sample at the target pixel centers strip by
    # strip to bound memory.
    dtype, fill = _output_dtype_and_fill(src, method)
    out = np.empty(shape, dtype=dtype)
    for r0 in range(0, shape[0], strip_rows):
        r1 = min(shape[0], r0 + strip_rows)
        # Target centers, then their positions in the source.
        x, y = _pixel_center_coords(transform, shape, r0, r1)
        rows, cols = _fractional_pixel_index(src, x, y)
        out[r0:r1] = _sample_at_positions(src, rows, cols, method, dtype,
                                          fill)
    # Record a nodata value whenever the output can contain fill pixels.
    has_nodata = (method == "bilinear" or src.nodata is not None
                  or np.issubdtype(dtype, np.floating))
    nodata = fill if has_nodata else None
    return Raster(out, tuple(transform), crs, nodata)


def resample_streaming(header, read_rows, transform, shape,
                       method="average", strip_rows=256):
    """Resample a large raster block by block (same CRS, north-up).

    The target grid is processed in strips of ``strip_rows`` rows. For
    each strip only the source rows it covers (plus a one-row margin) are
    read, converted by ``read_rows`` and resampled with the same code as
    :func:`resample`. Every source pixel center falls in exactly one
    target strip, so ``average`` gives identical results to the in-memory
    version. Peak memory is set by one source block, not by the source
    image.

    Parameters
    ----------
    header : Raster
        Header of the source (from :func:`geotiff_io.read_raster_header`).
    read_rows : callable
        ``read_rows(r0, r1)`` returns source rows ``r0:r1`` as float32
        with NaN for invalid pixels (e.g. calibrated sigma0).
    transform : tuple of float
        GDAL geotransform of the target grid (same CRS as the source).
    shape : tuple of int
        ``(rows, cols)`` of the target grid (same CRS as the source).
    method : {"average", "bilinear"}, default "average"
        Resampling method.
    strip_rows : int, default 256
        Target rows per strip.

    Returns
    -------
    numpy.ndarray of float32
        Resampled image, NaN where no valid source data exists.

    Raises
    ------
    ValueError
        If ``method`` is not supported or the source is rotated.
    """
    # Nearest is meant for small categorical rasters, not streaming.
    if method not in ("average", "bilinear"):
        raise ValueError("streaming supports 'average' and 'bilinear'")
    # Rotated grids need GDAL.
    if not header.is_north_up:
        raise ValueError("rotated rasters are not supported")
    # Source and target origins / pixel sizes.
    sx0, sdx, _, sy0, _, sdy = header.transform
    x0, dx, _, y0, _, dy = transform
    src_rows = header.shape[0]
    # Target image, NaN until filled.
    out = np.full(shape, np.nan, dtype=np.float32)
    for d0 in range(0, shape[0], strip_rows):
        d1 = min(shape[0], d0 + strip_rows)
        # Fractional source rows at the top and bottom of the strip.
        a = (y0 + d0 * dy - sy0) / sdy
        b = (y0 + d1 * dy - sy0) / sdy
        # Source rows needed, with a one-row margin, clipped to the image.
        s0 = max(0, int(math.floor(min(a, b))) - 1)
        s1 = min(src_rows, int(math.ceil(max(a, b))) + 1)
        # The strip lies outside the source footprint.
        if s1 <= s0:
            continue
        # The source block with its own transform.
        block = Raster(read_rows(s0, s1),
                       (sx0, sdx, 0.0, sy0 + s0 * sdy, 0.0, sdy),
                       header.crs, float("nan"))
        # Transform and size of the target strip.
        sub_t = (x0, dx, 0.0, y0 + d0 * dy, 0.0, dy)
        sub_shape = (d1 - d0, shape[1])
        # Same code as the in-memory path.
        out[d0:d1] = resample(block, sub_t, sub_shape, block.crs, method,
                              strip_rows).data
    return out


def _block_average(src, transform, shape, strip_rows):
    """Average the valid source pixels whose centers fall in each target.

    Target pixels that contain no source pixel center (when upsampling)
    are filled by bilinear interpolation.

    Parameters
    ----------
    src : Raster
        Source raster in the target CRS.
    transform : tuple of float
        North-up target geotransform.
    shape : tuple of int
        Target ``(rows, cols)``.
    strip_rows : int
        Source rows processed per block.

    Returns
    -------
    numpy.ndarray of float32
        Block means, NaN where no valid data exists.
    """
    # Source and target origins / pixel sizes.
    sx0, sdx, _, sy0, _, sdy = src.transform
    x0, dx, y0, dy = transform[0], transform[1], transform[3], transform[5]
    h, w = shape
    # Running sums of values and of contributing pixels, per target pixel.
    sums = np.zeros(h * w, dtype=np.float64)
    counts = np.zeros(h * w, dtype=np.float64)
    # Usable source pixels.
    valid = src.valid_mask()
    # Target column of every source column center.
    xs = sx0 + (np.arange(src.shape[1]) + 0.5) * sdx
    tc = np.floor((xs - x0) / dx).astype(np.int64)
    col_ok = (tc >= 0) & (tc < w)
    for r0 in range(0, src.shape[0], strip_rows):
        r1 = min(src.shape[0], r0 + strip_rows)
        # Target row of every source row center in this block.
        ys = sy0 + (np.arange(r0, r1) + 0.5) * sdy
        tr = np.floor((ys - y0) / dy).astype(np.int64)
        row_ok = (tr >= 0) & (tr < h)
        # Valid source pixels that land inside the target.
        rr, cc = np.nonzero(valid[r0:r1] & row_ok[:, None]
                            & col_ok[None, :])
        # Flat target index of each of them.
        flat = tr[rr] * w + tc[cc]
        # Accumulate values and counts per target pixel.
        values = src.data[r0:r1][rr, cc].astype(np.float64)
        sums += np.bincount(flat, weights=values, minlength=h * w)
        counts += np.bincount(flat, minlength=h * w)
    # Mean where at least one pixel contributed, NaN elsewhere.
    out = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    out = out.reshape(shape).astype(np.float32)
    # Target pixels without a source center (upsampling): interpolate.
    empty = counts.reshape(shape) == 0
    if empty.any():
        interpolated = resample(src, transform, shape, src.crs, "bilinear",
                                strip_rows).data
        out = np.where(empty, interpolated, out)
    return out


# --------------------------------------------------------------------------
# Reprojection
# --------------------------------------------------------------------------
def warp_lonlat_to_utm(src, transform, shape, crs, method="nearest",
                       strip_rows=512):
    """Sample a latitude/longitude raster onto a UTM grid.

    Each target pixel center is unprojected to latitude/longitude with
    :func:`utm_to_latlon` and the source is sampled there.

    Parameters
    ----------
    src : Raster
        Geographic raster (x = longitude, y = latitude, degrees).
    transform : tuple of float
        GDAL geotransform of the target UTM grid.
    shape : tuple of int
        ``(rows, cols)`` of the target UTM grid.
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

    Raises
    ------
    ValueError
        If ``method`` is not supported.
    """
    # Averaging is not needed for 10-30 m ancillary data.
    if method not in ("nearest", "bilinear"):
        raise ValueError(
            "warp_lonlat_to_utm supports 'nearest' and 'bilinear'")
    # Projection parameters of the target grid.
    zone, south = utm_zone_from_epsg(geotiff_io.epsg_from_crs(crs))
    dtype, fill = _output_dtype_and_fill(src, method)
    out = np.empty(shape, dtype=dtype)
    for r0 in range(0, shape[0], strip_rows):
        r1 = min(shape[0], r0 + strip_rows)
        # UTM centers of the strip, then their lat / lon.
        e, n = _pixel_center_coords(transform, shape, r0, r1)
        lat, lon = utm_to_latlon(e, n, zone, south)
        # Positions in the geographic source (x = lon, y = lat).
        rows, cols = _fractional_pixel_index(src, lon, lat)
        out[r0:r1] = _sample_at_positions(src, rows, cols, method, dtype,
                                          fill)
    return Raster(out, tuple(transform), crs, fill)


def warp_to_grid(src, transform, shape, crs, method):
    """Put any raster on the analysis grid (same CRS, geographic or other).

    Parameters
    ----------
    src : Raster
        Source raster.
    transform : tuple of float
        GDAL geotransform of the analysis grid.
    shape : tuple of int
        ``(rows, cols)`` of the analysis grid.
    crs : object
        CRS of the analysis grid.
    method : {"average", "bilinear", "nearest"}
        Resampling method (``average`` is only used for same-CRS
        sources).

    Returns
    -------
    Raster
        Source values on the analysis grid.
    """
    # Same CRS: plain resampling.
    if same_crs(src.crs, crs) and src.is_north_up:
        return resample(src, transform, shape, crs, method)
    # Lat/lon source: built-in UTM warp (bilinear replaces average).
    if is_geographic_crs(src.crs) and src.is_north_up:
        warp_method = "bilinear" if method == "average" else method
        return warp_lonlat_to_utm(src, transform, shape, crs, warp_method)
    # Anything else needs GDAL.
    return _rasterio_reproject(src, transform, shape, crs, method)


def _rasterio_reproject(src, transform, shape, crs,
                        method):  # pragma: no cover - needs rasterio
    """Reproject with ``rasterio.warp`` (any other CRS combination).

    Parameters
    ----------
    src : Raster
        Source raster.
    transform : tuple of float
        GDAL geotransform of the target grid.
    shape : tuple of int
        ``(rows, cols)`` of the target grid.
    crs : object
        CRS of the target grid.
    method : {"average", "bilinear", "nearest"}
        GDAL resampling method.

    Returns
    -------
    Raster
        Reprojected raster.

    Raises
    ------
    ValueError
        If rasterio is not installed.
    """
    # Without GDAL there is no general reprojection.
    if geotiff_io.rasterio is None:
        raise ValueError("reprojection between these CRSs requires "
                         "rasterio (pip install rasterio)")
    # Local imports: optional dependency.
    from rasterio.transform import Affine
    from rasterio.warp import Resampling, reproject
    # Categorical data (nearest) keeps its dtype; the rest is float32.
    nearest = method == "nearest"
    dtype = src.data.dtype if nearest else np.float32
    # Fill value of the target where there is no source data.
    if nearest and src.nodata is not None:
        fill = src.nodata
    else:
        fill = 0 if nearest else np.nan
    out = np.full(shape, fill, dtype=dtype)
    # Continuous sources: invalid pixels become NaN so GDAL skips them.
    if nearest:
        data = src.data
    else:
        data = np.where(src.valid_mask(), src.data,
                        np.nan).astype(np.float32)
    # GDAL warp.
    reproject(source=data, destination=out,
              src_transform=Affine.from_gdal(*src.transform),
              src_crs=src.crs,
              src_nodata=src.nodata if nearest else np.nan,
              dst_transform=Affine.from_gdal(*transform), dst_crs=crs,
              dst_nodata=fill, resampling=getattr(Resampling, method))
    return Raster(out, tuple(transform), crs, fill)
