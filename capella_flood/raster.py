"""Raster container, GeoTIFF I/O and Capella calibration.

GeoTIFF backends
----------------
* ``rasterio`` (recommended, used automatically when installed): any CRS,
  every compression, windowed reads.
* ``tifffile`` (fallback): reads and writes the GeoTIFF georeferencing tags
  directly. It memory-maps uncompressed files (Capella GEO products are
  uncompressed) and decodes deflate without extra packages. LZW-compressed
  products such as the downloaded water / elevation tiles additionally need
  ``imagecodecs`` when rasterio is absent.

Capella calibration
-------------------
Capella GEO and GEC products store calibrated *amplitude* as 16-bit digital
numbers (DN). Sigma nought follows from the per-image scale factor ``SF`` in
the extended metadata (Capella SAR Products Format Specification)::

    sigma0_dB     = 20 log10(SF * DN)
    sigma0_linear = (SF * DN) ** 2

Because ``SF`` differs between acquisitions, scans must be calibrated before
they are compared. The extended metadata is embedded in the GeoTIFF
ImageDescription tag and delivered as a ``*_extended.json`` sidecar. Paths
used (with recursive fallbacks): ``collect.image.scale_factor``,
``collect.image.center_pixel.incidence_angle``, ``collect.radar.pointing``,
``collect.state.direction``, ``collect.radar.transmit_polarization`` /
``receive_polarization`` and ``collect.start_timestamp``.
"""

from __future__ import annotations  # postpone annotation evaluation

import json  # metadata embedded in the image description / sidecars
from dataclasses import dataclass, field, replace  # raster container
from pathlib import Path  # filesystem paths

import numpy as np  # array maths
import tifffile  # pure-python TIFF reader / writer

try:  # rasterio is optional
    import rasterio  # GDAL-backed raster I/O
    from rasterio.transform import Affine  # affine transform type
    from rasterio.windows import Window  # windowed reads
except ImportError:  # pragma: no cover - depends on the environment
    rasterio = None  # signal that only the tifffile backend is available

# GeoTIFF tag codes used by the tifffile backend
TAG_IMAGE_DESCRIPTION = 270  # free text; Capella stores its metadata JSON here
TAG_MODEL_PIXEL_SCALE = 33550  # (sx, sy, sz)
TAG_MODEL_TIEPOINT = 33922  # (i, j, k, x, y, z)
TAG_MODEL_TRANSFORMATION = 34264  # 4x4 affine matrix, row-major
TAG_GEO_KEY_DIRECTORY = 34735  # GeoKey directory (CRS definition)
TAG_GEO_DOUBLE_PARAMS = 34736  # GeoKey double values
TAG_GEO_ASCII_PARAMS = 34737  # GeoKey string values
TAG_GDAL_NODATA = 42113  # GDAL nodata value as text
KEY_RASTER_TYPE = 1025  # GTRasterTypeGeoKey: 1 = PixelIsArea, 2 = PixelIsPoint
KEY_GEOGRAPHIC_TYPE = 2048  # GeographicTypeGeoKey (EPSG code)
KEY_PROJECTED_TYPE = 3072  # ProjectedCSTypeGeoKey (EPSG code)


@dataclass(frozen=True)
class TiffCRS:
    """CRS as raw GeoTIFF keys (tifffile backend).

    Attributes
    ----------
    geokeys : tuple of int
        GeoKeyDirectory tag values.
    doubles : tuple of float
        GeoDoubleParams tag values.
    ascii : str
        GeoAsciiParams tag value.
    """

    geokeys: tuple  # GeoKeyDirectory
    doubles: tuple = ()  # GeoDoubleParams
    ascii: str = ""  # GeoAsciiParams

    def key(self, key_id):
        """Return the value of one GeoKey stored directly in the directory, or None."""
        g = self.geokeys  # directory values
        for i in range(4, len(g), 4):  # entries follow a 4-value header
            if g[i] == key_id and g[i + 1] == 0:  # location 0 means "value stored inline"
                return g[i + 3]  # the inline value
        return None  # key not present

    def to_epsg(self):
        """EPSG code of the projected or geographic CRS, if declared."""
        return self.key(KEY_PROJECTED_TYPE) or self.key(KEY_GEOGRAPHIC_TYPE)  # projected takes precedence


@dataclass
class Raster:
    """Single-band georeferenced raster.

    Attributes
    ----------
    data : numpy.ndarray, shape (H, W)
        Pixel values.
    transform : tuple of float
        GDAL-style geotransform ``(x0, dx, rx, y0, ry, dy)`` so that
        ``x = x0 + col * dx + row * rx`` and ``y = y0 + col * ry + row * dy``
        at the pixel's upper-left corner.
    crs : object
        ``rasterio.crs.CRS`` or :class:`TiffCRS`; compare with :func:`same_crs`.
    nodata : float or None
        Nodata value (``nan`` for float rasters written by this package).
    description : str or None
        TIFF ImageDescription (Capella embeds its metadata JSON here).
    meta : dict
        Free-form extra information (e.g. source path).
    """

    data: np.ndarray | None  # pixel values (None for a header read with read_header)
    transform: tuple  # GDAL geotransform
    crs: object = None  # coordinate reference system
    nodata: float | None = None  # nodata value
    description: str | None = None  # image description text
    meta: dict = field(default_factory=dict)  # extra information (path, header shape / dtype)

    @property
    def shape(self):
        """(rows, cols) of the raster (also available for header-only rasters)."""
        return self.data.shape[:2] if self.data is not None else tuple(self.meta["shape"])  # data or header

    @property
    def res(self):
        """Absolute pixel size ``(xres, yres)`` in CRS units."""
        return abs(self.transform[1]), abs(self.transform[5])  # |dx|, |dy|

    @property
    def is_north_up(self):
        """True when the transform has no rotation terms and y decreases with row."""
        return self.transform[2] == 0 and self.transform[4] == 0 and self.transform[5] < 0  # no shear, top-down

    @property
    def bounds(self):
        """``(left, bottom, right, top)`` for north-up rasters."""
        x0, dx, _, y0, _, dy = self.transform  # unpack the transform
        h, w = self.shape  # raster size
        xs, ys = (x0, x0 + w * dx), (y0, y0 + h * dy)  # corner coordinates
        return min(xs), min(ys), max(xs), max(ys)  # ordered bounds

    def valid_mask(self):
        """Pixels that are finite and not equal to ``nodata``."""
        d = self.data  # pixel values
        v = np.isfinite(d) if np.issubdtype(d.dtype, np.floating) else np.ones(d.shape, bool)  # finite values
        if self.nodata is not None and not np.isnan(self.nodata):  # explicit nodata value
            v &= d != self.nodata  # exclude nodata
        return v

    def with_data(self, data, nodata=None):
        """Copy of this raster with new pixel values (same georeferencing)."""
        return replace(self, data=data, nodata=nodata, meta=dict(self.meta))  # shallow copy, new data


def same_crs(a, b):
    """Compare two CRS objects from either backend.

    Parameters
    ----------
    a, b : object
        CRS objects (``None`` means "unknown").

    Returns
    -------
    bool
        True if both are equal (or both unknown).
    """
    if a is None or b is None:  # unknown CRS only matches unknown
        return a is None and b is None
    if isinstance(a, TiffCRS) and isinstance(b, TiffCRS):  # raw keys: compare EPSG, then full keys
        ea, eb = a.to_epsg(), b.to_epsg()  # declared EPSG codes
        return ea == eb if (ea and eb) else a == b
    return a == b  # rasterio CRS equality


def crs_epsg(crs):
    """EPSG code of a CRS from either backend, or None."""
    if crs is None:  # unknown CRS
        return None
    try:  # rasterio CRS and TiffCRS both expose to_epsg()
        return crs.to_epsg()
    except Exception:  # pragma: no cover - exotic CRS definitions
        return None


def backend_name(prefer=None):
    """Return the backend that will be used (``"rasterio"`` or ``"tifffile"``)."""
    if prefer == "tifffile" or rasterio is None:  # fallback or forced
        return "tifffile"
    return "rasterio"  # default when installed


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def read_raster(path, band=1, backend=None):
    """Read one band of a GeoTIFF.

    Parameters
    ----------
    path : str or pathlib.Path
        GeoTIFF file.
    band : int, default 1
        1-based band index.
    backend : {"rasterio", "tifffile"}, optional
        Force a backend; defaults to rasterio when installed.

    Returns
    -------
    Raster
        Pixel data with georeferencing.
    """
    path = Path(path)  # normalize the path
    if backend_name(backend) == "rasterio":  # GDAL-backed read
        with rasterio.open(path) as src:  # open the dataset
            data = src.read(band)  # requested band
            desc = src.tags().get("TIFFTAG_IMAGEDESCRIPTION")  # embedded description, if any
            return Raster(data, tuple(src.transform.to_gdal()), src.crs, src.nodata, desc, {"path": str(path)})
    return _read_tifffile(path, band)  # pure-python fallback


def read_header(path, backend=None):
    """Read georeferencing and metadata without decoding any pixels.

    Parameters
    ----------
    path : str or pathlib.Path
        GeoTIFF file.
    backend : {"rasterio", "tifffile"}, optional
        Force a backend.

    Returns
    -------
    Raster
        ``data`` is None; ``meta`` holds ``path``, ``shape`` and ``dtype``.
    """
    path = Path(path)  # normalize the path
    if backend_name(backend) == "rasterio":  # GDAL reads headers lazily
        with rasterio.open(path) as src:  # open without reading pixels
            meta = {"path": str(path), "shape": (src.height, src.width), "dtype": np.dtype(src.dtypes[0])}  # header
            desc = src.tags().get("TIFFTAG_IMAGEDESCRIPTION")  # embedded description
            return Raster(None, tuple(src.transform.to_gdal()), src.crs, src.nodata, desc, meta)
    with tifffile.TiffFile(path) as tif:  # tags are parsed, pixels are not decoded
        page = tif.pages[0]  # first image file directory
        tags = {t.code: t.value for t in page.tags.values()}  # tag code -> value
        meta = {"path": str(path), "shape": tuple(page.shape[:2]), "dtype": np.dtype(page.dtype)}  # header
    return Raster(None, *_georef_from_tags(tags), meta)  # transform, crs, nodata, description


class RowReader:
    """Read blocks of rows of band 1 without loading the whole image.

    Uses rasterio windows when available; otherwise a tifffile memory map
    (uncompressed files) or, as a last resort, a full read of the raw
    (integer) pixels.

    Parameters
    ----------
    path : str or pathlib.Path
        GeoTIFF file.
    backend : {"rasterio", "tifffile"}, optional
        Force a backend.
    """

    def __init__(self, path, backend=None):
        self.path = Path(path)  # source file
        self.header = read_header(path, backend)  # georeferencing, shape, dtype
        self._src, self._arr = None, None  # rasterio dataset or numpy-like array
        if backend_name(backend) == "rasterio":  # windowed reads
            self._src = rasterio.open(self.path)
        else:  # tifffile fallback
            try:  # zero-copy memory map for uncompressed, contiguous images
                self._arr = tifffile.memmap(self.path)
            except (ValueError, OSError):  # compressed / tiled: decode once, keep raw dtype
                self._arr = _decode_tifffile(self.path)
            if self._arr.ndim != 2:  # only single-band images are streamed
                raise ValueError(f"{self.path}: expected a single-band image")

    def read(self, r0, r1):
        """Rows ``r0:r1`` of band 1 in the file's own dtype."""
        if self._src is not None:  # rasterio window read
            return self._src.read(1, window=Window(0, r0, self.header.shape[1], r1 - r0))
        return np.asarray(self._arr[r0:r1])  # slice of the memory map / array

    def close(self):
        """Release the file handle / memory map."""
        if self._src is not None:  # rasterio dataset
            self._src.close()
        self._src, self._arr = None, None  # drop references

    def __enter__(self):
        return self  # context-manager support

    def __exit__(self, *exc):
        self.close()  # always release resources


def _read_tifffile(path, band):
    """tifffile implementation of :func:`read_raster`."""
    with tifffile.TiffFile(path) as tif:  # open the TIFF
        page = tif.pages[0]  # first image file directory
        tags = {t.code: t.value for t in page.tags.values()}  # tag code -> value
        data = page.asarray()  # decode pixels
    if data.ndim == 3:  # multi-band image
        contig = int(getattr(page, "planarconfig", 1)) == 1  # 1 = pixel-interleaved (H, W, B)
        data = data[..., band - 1] if contig else data[band - 1]  # select the band
    elif band != 1:  # single-band file
        raise ValueError(f"{path} has one band")
    return Raster(data, *_georef_from_tags(tags), {"path": str(path)})  # pixels + georeferencing


def _georef_from_tags(tags):
    """Transform, CRS, nodata and description from GeoTIFF tags."""
    transform = _transform_from_tags(tags)  # geotransform from GeoTIFF tags
    crs = None  # CRS unknown unless GeoKeys exist
    if TAG_GEO_KEY_DIRECTORY in tags:  # GeoTIFF CRS definition
        crs = TiffCRS(tuple(int(v) for v in tags[TAG_GEO_KEY_DIRECTORY]),
                      tuple(float(v) for v in tags.get(TAG_GEO_DOUBLE_PARAMS, ())),
                      str(tags.get(TAG_GEO_ASCII_PARAMS, "")))  # raw keys
        if crs.key(KEY_RASTER_TYPE) == 2:  # PixelIsPoint: shift to the corner convention
            x0, dx, rx, y0, ry, dy = transform  # unpack
            transform = (x0 - 0.5 * dx - 0.5 * rx, dx, rx, y0 - 0.5 * ry - 0.5 * dy, ry, dy)  # half-pixel shift
    nodata = None  # nodata unknown by default
    if TAG_GDAL_NODATA in tags:  # GDAL nodata tag
        txt = str(tags[TAG_GDAL_NODATA]).strip().strip("\x00")  # clean the ASCII value
        nodata = float("nan") if txt.lower() == "nan" else float(txt)  # parse number or NaN
    desc = tags.get(TAG_IMAGE_DESCRIPTION)  # embedded description
    desc = desc.decode("utf-8", "replace") if isinstance(desc, bytes) else desc  # bytes -> str
    return transform, crs, nodata, desc


def _transform_from_tags(tags):
    """GDAL geotransform from ModelTransformation or PixelScale + Tiepoint tags."""
    if TAG_MODEL_TRANSFORMATION in tags:  # full affine matrix
        m = [float(v) for v in tags[TAG_MODEL_TRANSFORMATION]]  # 16 row-major values
        return (m[3], m[0], m[1], m[7], m[4], m[5])  # (x0, a, b, y0, d, e)
    if TAG_MODEL_PIXEL_SCALE in tags and TAG_MODEL_TIEPOINT in tags:  # scale + tiepoint
        sx, sy = [float(v) for v in tags[TAG_MODEL_PIXEL_SCALE][:2]]  # pixel size
        i, j, _, x, y, _ = [float(v) for v in tags[TAG_MODEL_TIEPOINT][:6]]  # first tiepoint
        return (x - i * sx, sx, 0.0, y + j * sy, 0.0, -sy)  # north-up transform
    return (0.0, 1.0, 0.0, 0.0, 0.0, 1.0)  # not georeferenced: identity pixel grid


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------
def write_raster(path, raster, dtype=None, backend=None):
    """Write a :class:`Raster` as a compressed single-band GeoTIFF.

    Parameters
    ----------
    path : str or pathlib.Path
        Output file.
    raster : Raster
        Data and georeferencing to write.
    dtype : numpy dtype, optional
        Output data type (defaults to the array's dtype).
    backend : {"rasterio", "tifffile"}, optional
        Force a backend. A raster read with the tifffile backend must also
        be written with it (its CRS is stored as raw GeoKeys).

    Returns
    -------
    pathlib.Path
        The written path.
    """
    path = Path(path)  # normalize the path
    path.parent.mkdir(parents=True, exist_ok=True)  # create the output folder
    data = np.asarray(raster.data)  # pixel values
    data = data.astype(dtype) if dtype is not None else data  # optional cast
    use_rio = backend_name(backend) == "rasterio" and not isinstance(raster.crs, TiffCRS)  # pick backend
    if use_rio:  # GDAL-backed write
        profile = dict(driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
                       dtype=data.dtype.name, crs=raster.crs, transform=Affine.from_gdal(*raster.transform),
                       nodata=raster.nodata, compress="deflate", tiled=True, blockxsize=256,
                       blockysize=256, BIGTIFF="IF_SAFER")  # compressed, tiled GeoTIFF
        with rasterio.open(path, "w", **profile) as dst:  # create the file
            dst.write(data, 1)  # write band 1
            if raster.description:  # keep embedded metadata
                dst.update_tags(TIFFTAG_IMAGEDESCRIPTION=raster.description)
        return path
    extratags = _geotiff_tags(raster, data.dtype)  # georeferencing tags
    tifffile.imwrite(path, data, photometric="minisblack", compression="zlib", extratags=extratags,
                     description=raster.description, metadata=None)  # compressed TIFF
    return path


def _geotiff_tags(raster, dtype):
    """GeoTIFF extratags for the tifffile writer."""
    x0, dx, rx, y0, ry, dy = (float(v) for v in raster.transform)  # unpack the transform
    tags = []  # (code, dtype, count, value, writeonce)
    if rx == 0 and ry == 0:  # north-up: pixel scale + tiepoint
        tags.append((TAG_MODEL_PIXEL_SCALE, "d", 3, (dx, -dy, 0.0), True))  # pixel size (sy positive)
        tags.append((TAG_MODEL_TIEPOINT, "d", 6, (0.0, 0.0, 0.0, x0, y0, 0.0), True))  # upper-left corner
    else:  # rotated grid: full transformation matrix
        m = (dx, rx, 0.0, x0, ry, dy, 0.0, y0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)  # row-major 4x4
        tags.append((TAG_MODEL_TRANSFORMATION, "d", 16, m, True))
    crs = raster.crs  # CRS to encode
    if isinstance(crs, TiffCRS):  # raw keys from a tifffile read
        keys = list(crs.geokeys)  # mutable copy
        for i in range(4, len(keys), 4):  # force PixelIsArea since the transform is corner-based
            if keys[i] == KEY_RASTER_TYPE and keys[i + 1] == 0:
                keys[i + 3] = 1
        tags.append((TAG_GEO_KEY_DIRECTORY, "H", len(keys), tuple(keys), True))  # CRS keys
        if crs.doubles:  # optional double params
            tags.append((TAG_GEO_DOUBLE_PARAMS, "d", len(crs.doubles), crs.doubles, True))
        if crs.ascii:  # optional ascii params
            tags.append((TAG_GEO_ASCII_PARAMS, "s", 0, crs.ascii, True))
    elif crs is not None:  # e.g. a rasterio CRS: encode its EPSG code
        epsg = crs_epsg(crs)  # EPSG code
        if epsg is None:  # cannot express without GDAL
            raise ValueError("tifffile backend can only write CRSs with an EPSG code")
        keys = make_epsg_geokeys(epsg)  # minimal GeoKey directory
        tags.append((TAG_GEO_KEY_DIRECTORY, "H", len(keys), keys, True))
    if raster.nodata is not None:  # GDAL nodata tag
        if np.isnan(raster.nodata):  # NaN nodata (float rasters)
            txt = "nan"
        elif np.issubdtype(dtype, np.integer):  # integer rasters need an integer literal
            txt = str(int(raster.nodata))
        else:  # float rasters
            txt = repr(float(raster.nodata))
        tags.append((TAG_GDAL_NODATA, "s", 0, txt, True))
    return tags


def make_epsg_geokeys(epsg, geographic=None):
    """Minimal GeoKeyDirectory for an EPSG code.

    Parameters
    ----------
    epsg : int
        EPSG code.
    geographic : bool, optional
        Treat the code as geographic (lat/lon). Defaults to ``epsg == 4326``
        or any code in the 4000-4999 range.

    Returns
    -------
    tuple of int
        GeoKeyDirectory values (PixelIsArea).
    """
    geographic = (4000 <= epsg < 5000) if geographic is None else geographic  # heuristic for lat/lon codes
    model = 2 if geographic else 1  # GTModelTypeGeoKey: 1 projected, 2 geographic
    crs_key = KEY_GEOGRAPHIC_TYPE if geographic else KEY_PROJECTED_TYPE  # where the EPSG code goes
    return (1, 1, 0, 3,  # header: version, revision, minor, number of keys
            1024, 0, 1, model,  # GTModelTypeGeoKey
            KEY_RASTER_TYPE, 0, 1, 1,  # GTRasterTypeGeoKey = PixelIsArea
            crs_key, 0, 1, int(epsg))  # EPSG code


def parse_description_json(raster):
    """Parse a JSON document stored in the image description, if any.

    Returns
    -------
    dict or None
        Parsed metadata, or None if the description is absent or not JSON.
    """
    if not raster.description:  # nothing embedded
        return None
    try:  # Capella embeds its extended metadata as JSON
        return json.loads(raster.description)
    except (TypeError, ValueError):  # free text, not JSON
        return None


# --------------------------------------------------------------------------
# Capella metadata and calibration
# --------------------------------------------------------------------------
INPUT_SCALES = ("capella_dn", "amplitude", "intensity", "db")  # supported pixel representations


def get_path(meta, dotted, default=None):
    """Read a nested value by dotted path, e.g. ``"collect.image.scale_factor"``."""
    node = meta  # start at the root
    for part in dotted.split("."):  # walk one level per path element
        if not isinstance(node, dict) or part not in node:  # path broken
            return default
        node = node[part]  # descend
    return node


def find_key(meta, key):
    """Depth-first search for the first occurrence of ``key`` in nested JSON."""
    if isinstance(meta, dict):  # objects: check keys, then recurse
        if key in meta:
            return meta[key]
        for value in meta.values():
            found = find_key(value, key)  # recurse into children
            if found is not None:
                return found
    elif isinstance(meta, list):  # arrays: recurse into elements
        for value in meta:
            found = find_key(value, key)
            if found is not None:
                return found
    return None  # not found


def read_capella_metadata(raster=None, tif_path=None):
    """Load Capella extended metadata from the GeoTIFF or its sidecar.

    Parameters
    ----------
    raster : Raster, optional
        Raster whose ImageDescription may hold the metadata JSON.
    tif_path : str or pathlib.Path, optional
        Image path used to look for ``<stem>_extended.json``.

    Returns
    -------
    dict or None
        Metadata dictionary, or None if nothing was found.
    """
    if raster is not None:  # embedded metadata has priority
        meta = parse_description_json(raster)  # JSON from tag 270
        if isinstance(meta, dict) and "collect" in meta:  # only Capella extended metadata counts
            return meta
        tif_path = tif_path or raster.meta.get("path")  # fall back to the sidecar of the source file
    if tif_path is not None:  # look for the sidecar file
        sidecar = Path(tif_path).with_name(Path(tif_path).stem + "_extended.json")  # Capella naming
        if sidecar.exists():
            return json.loads(sidecar.read_text())  # parse the sidecar
    return None


def scale_factor(meta):
    """Radiometric scale factor of a Capella GEO/GEC image, or None."""
    if not meta:  # no metadata
        return None
    sf = get_path(meta, "collect.image.scale_factor")  # documented location
    sf = find_key(meta, "scale_factor") if sf is None else sf  # tolerant fallback
    return None if sf is None else float(sf)


def acquisition_summary(meta):
    """Geometry summary used to judge whether two scans are comparable.

    Returns
    -------
    dict
        ``incidence_angle`` (deg), ``look_side``, ``orbit_direction``,
        ``polarization`` and ``start_time``; missing values are None.
    """
    if not meta:  # nothing to summarize
        return dict(incidence_angle=None, look_side=None, orbit_direction=None, polarization=None, start_time=None)
    inc = get_path(meta, "collect.image.center_pixel.incidence_angle")  # documented path
    inc = find_key(meta, "incidence_angle") if inc is None else inc  # tolerant fallback
    look = get_path(meta, "collect.radar.pointing") or find_key(meta, "pointing")  # left / right
    orbit = get_path(meta, "collect.state.direction") or find_key(meta, "orbit_direction")  # asc / desc
    tx = get_path(meta, "collect.radar.transmit_polarization") or find_key(meta, "transmit_polarization")
    rx = get_path(meta, "collect.radar.receive_polarization") or find_key(meta, "receive_polarization")
    start = get_path(meta, "collect.start_timestamp") or find_key(meta, "start_timestamp")  # acquisition time
    return dict(
        incidence_angle=None if inc is None else float(inc),  # degrees
        look_side=None if look is None else str(look).lower(),  # "left" / "right"
        orbit_direction=None if orbit is None else str(orbit).lower(),  # "ascending" / "descending"
        polarization=(str(tx) + str(rx)).upper() if (tx and rx) else None,  # e.g. "HH"
        start_time=None if start is None else str(start),  # ISO timestamp
    )


def compatibility_warnings(summaries, names=None, max_incidence_difference=5.0):
    """Warn about geometry differences that mimic or mask flood change.

    Backscatter depends on incidence angle, look side and polarization, so a
    change-detection pair should share them as closely as possible. With a
    single post-flood scan these differences cannot be averaged out.

    Parameters
    ----------
    summaries : list of dict
        Outputs of :func:`acquisition_summary`.
    names : list of str, optional
        Labels used in messages.
    max_incidence_difference : float, default 5.0
        Incidence-angle spread (degrees) above which a warning is raised.

    Returns
    -------
    list of str
        Human-readable warnings (empty if all checks pass or data is missing).
    """
    names = names or [f"image{i}" for i in range(len(summaries))]  # default labels
    warnings = []  # collected messages
    for field_name in ("polarization", "look_side", "orbit_direction"):  # categorical properties
        values = {n: s[field_name] for n, s in zip(names, summaries) if s.get(field_name)}  # known values
        if len(set(values.values())) > 1:  # mixed values
            warnings.append(f"{field_name} differs between scans: {values}")
    angles = [s["incidence_angle"] for s in summaries if s.get("incidence_angle") is not None]  # known angles
    if len(angles) > 1 and (max(angles) - min(angles)) > max_incidence_difference:  # large spread
        warnings.append(f"incidence angles span {min(angles):.1f}-{max(angles):.1f} deg "
                        f"(> {max_incidence_difference} deg); backscatter differences may be geometric")
    return warnings


def infer_input_scale(data):
    """Guess the pixel representation of an image.

    Integer data is treated as Capella DN, floating data with negative values
    as dB, and other floating data as linear intensity.
    """
    if np.issubdtype(data.dtype, np.integer):  # Capella GEO/GEC is uint16 DN
        return "capella_dn"
    finite = data[np.isfinite(data)]  # ignore NaN fill
    return "db" if finite.size and finite.min() < 0 else "intensity"  # dB has negative values


def to_sigma0(data, input_scale, scale_factor_value=None):
    """Convert pixel values to linear sigma nought (intensity).

    Parameters
    ----------
    data : array_like
        Pixel values.
    input_scale : {"capella_dn", "amplitude", "intensity", "db"}
        Representation of ``data``. ``capella_dn`` requires the scale factor.
    scale_factor_value : float, optional
        Capella scale factor for ``capella_dn``.

    Returns
    -------
    numpy.ndarray of float32
        Linear sigma nought.

    References
    ----------
    .. [1] Capella Space (2025). SAR Imagery Products Format Specification, v1.8 (GEO / GEC
           calibration: sigma0_dB = 20 log10(scale_factor * DN))
    """
    if input_scale not in INPUT_SCALES:  # validate before allocating anything
        raise ValueError(f"input_scale must be one of {INPUT_SCALES}")
    if input_scale == "capella_dn" and scale_factor_value is None:  # uncalibrated DNs cannot be compared
        raise ValueError("capella_dn input needs a scale factor (metadata or config)")
    out = np.array(data, dtype=np.float32)  # one float32 working copy (7 significant digits is ample)
    if input_scale == "capella_dn":  # sigma0 = (SF * DN)^2, computed in place
        out *= np.float32(scale_factor_value)  # amplitude
        np.square(out, out=out)  # power
    elif input_scale == "amplitude":  # already calibrated amplitude
        np.square(out, out=out)  # power
    elif input_scale == "db":  # decibels to linear power
        out /= np.float32(10.0)  # dB / 10
        np.power(np.float32(10.0), out, out=out)  # 10^(dB / 10)
    return out  # "intensity" passes through unchanged


def intensity_to_db(intensity, floor=1e-10):
    """Linear power to decibels, flooring non-positive values."""
    x = np.maximum(np.asarray(intensity, dtype=np.float32), np.float32(floor))  # floored float32 copy (NaN kept)
    np.log10(x, out=x)  # in place
    x *= np.float32(10.0)  # power ratio -> dB
    return x


def read_window(path, row0, row1, col0, col1, backend=None):
    """Read a rectangular window of band 1.

    Parameters
    ----------
    path : str or pathlib.Path
        GeoTIFF file.
    row0, row1, col0, col1 : int
        Window bounds (end exclusive); clipped to the image.
    backend : {"rasterio", "tifffile"}, optional
        Force a backend.

    Returns
    -------
    Raster or None
        Window pixels with the window's own transform, or None if the window
        does not intersect the image. With tifffile, compressed files are
        decoded whole before slicing (rasterio reads only the window).
    """
    header = read_header(path, backend)  # georeferencing and size
    h, w = header.shape  # image size
    r0, r1 = max(0, int(row0)), min(h, int(row1))  # clip rows
    c0, c1 = max(0, int(col0)), min(w, int(col1))  # clip columns
    if r1 <= r0 or c1 <= c0:  # nothing to read
        return None
    if backend_name(backend) == "rasterio":  # GDAL windowed read
        with rasterio.open(path) as src:
            data = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
    else:  # memory map or full decode, then slice
        with RowReader(path, backend="tifffile") as rd:
            data = np.array(rd._arr[r0:r1, c0:c1])  # copy so the file can be closed
    x0, dx, rx, y0, ry, dy = header.transform  # full-image transform
    t = (x0 + c0 * dx + r0 * rx, dx, rx, y0 + c0 * ry + r0 * dy, ry, dy)  # window transform
    return Raster(data, t, header.crs, header.nodata, None, {"path": str(path)})


def _decode_tifffile(path):
    """Decode band 1 with tifffile, explaining missing codecs."""
    try:  # tifffile raises when a codec (e.g. LZW) needs imagecodecs
        return _read_tifffile(path, 1).data
    except (KeyError, ValueError) as err:  # codec not available
        if "imagecodecs" in str(err):
            raise RuntimeError(f"{path} uses a compression that needs extra codecs: "
                               "pip install rasterio  (or: pip install imagecodecs)") from err
        raise
