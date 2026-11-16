"""Raster container, GeoTIFF reading/writing and Capella calibration.

Where this fits
---------------
This is the lowest-level module of the package. Every other module uses
the :class:`Raster` container defined here and the functions that read and
write GeoTIFFs. The flood-mapping workflow (:mod:`capella_flood.workflow`)
also uses the Capella-specific functions at the bottom of this file to turn
the raw digital numbers of a Capella scan into calibrated backscatter.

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

# Postpone evaluation of type annotations (allows "X | None" on old Pythons).
from __future__ import annotations

# Parse the metadata JSON embedded in the image description / sidecars.
import json
# Dataclasses give a compact raster container; replace() copies one.
from dataclasses import dataclass, field, replace
# Object-oriented filesystem paths.
from pathlib import Path

# Array maths.
import numpy as np
# Pure-Python TIFF reader / writer (always available).
import tifffile

# rasterio is optional: use it when installed, otherwise fall back to
# tifffile.
try:
    # GDAL-backed raster I/O.
    import rasterio
    # Affine transform type used by rasterio.
    from rasterio.transform import Affine
    # Rectangular windows for partial reads.
    from rasterio.windows import Window
except ImportError:  # pragma: no cover - depends on the environment
    # Signal to the rest of the module that only tifffile is available.
    rasterio = None

# --------------------------------------------------------------------------
# GeoTIFF tag codes used by the tifffile backend
# --------------------------------------------------------------------------
# Free text; Capella stores its metadata JSON here.
TAG_IMAGE_DESCRIPTION = 270
# Pixel size (sx, sy, sz).
TAG_MODEL_PIXEL_SCALE = 33550
# Tie point (i, j, k, x, y, z) linking a pixel to a map coordinate.
TAG_MODEL_TIEPOINT = 33922
# Full 4 x 4 affine matrix, row-major (used for rotated grids).
TAG_MODEL_TRANSFORMATION = 34264
# GeoKey directory (the CRS definition).
TAG_GEO_KEY_DIRECTORY = 34735
# Floating-point values referenced by the GeoKey directory.
TAG_GEO_DOUBLE_PARAMS = 34736
# Text values referenced by the GeoKey directory.
TAG_GEO_ASCII_PARAMS = 34737
# GDAL's nodata value, stored as text.
TAG_GDAL_NODATA = 42113
# GTRasterTypeGeoKey: 1 = PixelIsArea, 2 = PixelIsPoint.
KEY_RASTER_TYPE = 1025
# GeographicTypeGeoKey (EPSG code of a lat/lon CRS).
KEY_GEOGRAPHIC_TYPE = 2048
# ProjectedCSTypeGeoKey (EPSG code of a projected CRS).
KEY_PROJECTED_TYPE = 3072


@dataclass(frozen=True)
class TiffCRS:
    """CRS stored as raw GeoTIFF keys (used by the tifffile backend).

    rasterio describes a CRS with its own ``CRS`` object. Without rasterio
    the CRS is kept exactly as it appears in the GeoTIFF tags, so it can be
    written back unchanged.

    Attributes
    ----------
    geokeys : tuple of int
        GeoKeyDirectory tag values.
    doubles : tuple of float
        GeoDoubleParams tag values.
    ascii : str
        GeoAsciiParams tag value.
    """

    # GeoKeyDirectory tag values.
    geokeys: tuple
    # GeoDoubleParams tag values (may be empty).
    doubles: tuple = ()
    # GeoAsciiParams tag value (may be empty).
    ascii: str = ""

    def geokey_value(self, key_id):
        """Return the value of one GeoKey stored inline in the directory.

        Parameters
        ----------
        key_id : int
            GeoKey identifier, e.g. :data:`KEY_PROJECTED_TYPE`.

        Returns
        -------
        int or None
            The key's value, or None if the key is absent or its value is
            stored in another tag.
        """
        # Shorter name for the directory values.
        keys = self.geokeys
        # The directory has a 4-value header, then 4 values per key:
        # (key id, tag location, count, value or offset).
        for i in range(4, len(keys), 4):
            # Location 0 means the value is stored inline (4th value).
            if keys[i] == key_id and keys[i + 1] == 0:
                return keys[i + 3]
        # The key is not in the directory.
        return None

    def to_epsg(self):
        """Return the EPSG code of the CRS, if the GeoTIFF declares one.

        The method name matches ``rasterio.crs.CRS.to_epsg`` so both CRS
        types can be used interchangeably.

        Returns
        -------
        int or None
            Projected EPSG code if present, else the geographic one, else
            None.
        """
        # A projected CRS code takes precedence over its base geographic
        # CRS code.
        return (self.geokey_value(KEY_PROJECTED_TYPE)
                or self.geokey_value(KEY_GEOGRAPHIC_TYPE))


@dataclass
class Raster:
    """Single-band georeferenced raster.

    Attributes
    ----------
    data : numpy.ndarray or None, shape (H, W)
        Pixel values. None for a header-only raster from
        :func:`read_raster_header`.
    transform : tuple of float
        GDAL-style geotransform ``(x0, dx, rx, y0, ry, dy)`` so that
        ``x = x0 + col * dx + row * rx`` and ``y = y0 + col * ry + row * dy``
        at the pixel's upper-left corner.
    crs : object
        ``rasterio.crs.CRS`` or :class:`TiffCRS`; compare with
        :func:`same_crs`.
    nodata : float or None
        Nodata value (``nan`` for float rasters written by this package).
    description : str or None
        TIFF ImageDescription (Capella embeds its metadata JSON here).
    meta : dict
        Free-form extra information (e.g. source path, header shape and
        dtype).
    """

    # Pixel values (None for a header read with read_raster_header).
    data: np.ndarray | None
    # GDAL geotransform.
    transform: tuple
    # Coordinate reference system.
    crs: object = None
    # Nodata value.
    nodata: float | None = None
    # Image description text.
    description: str | None = None
    # Extra information (path, header shape / dtype).
    meta: dict = field(default_factory=dict)

    @property
    def shape(self):
        """Return the raster size, also for header-only rasters.

        Returns
        -------
        tuple of int
            ``(rows, cols)``.
        """
        # Use the pixel array when it is loaded, otherwise the shape that
        # read_raster_header stored in meta.
        if self.data is not None:
            return self.data.shape[:2]
        return tuple(self.meta["shape"])

    @property
    def res(self):
        """Return the absolute pixel size in CRS units.

        Returns
        -------
        tuple of float
            ``(xres, yres)``, both positive.
        """
        # |dx| and |dy| from the geotransform.
        return abs(self.transform[1]), abs(self.transform[5])

    @property
    def is_north_up(self):
        """Return whether the grid has no rotation and rows go south.

        Returns
        -------
        bool
            True when both rotation terms are zero and ``dy < 0``.
        """
        # No shear terms, and y decreases as the row index increases.
        return (self.transform[2] == 0 and self.transform[4] == 0
                and self.transform[5] < 0)

    @property
    def bounds(self):
        """Return the bounding box of a north-up raster.

        Returns
        -------
        tuple of float
            ``(left, bottom, right, top)`` in CRS units.
        """
        # Unpack the origin and pixel size (rotation terms are ignored).
        x0, dx, _, y0, _, dy = self.transform
        # Raster size in pixels.
        h, w = self.shape
        # x of the left and right edges, y of the top and bottom edges.
        xs, ys = (x0, x0 + w * dx), (y0, y0 + h * dy)
        # Order them so the box is valid whatever the signs of dx / dy.
        return min(xs), min(ys), max(xs), max(ys)

    def valid_mask(self):
        """Return the pixels that hold usable data.

        Returns
        -------
        numpy.ndarray of bool
            True where the value is finite and not equal to ``nodata``.
        """
        # Shorter name for the pixel array.
        d = self.data
        # Float rasters: NaN / inf are invalid. Integer rasters cannot
        # hold NaN, so start with every pixel valid.
        if np.issubdtype(d.dtype, np.floating):
            valid = np.isfinite(d)
        else:
            valid = np.ones(d.shape, bool)
        # An explicit (non-NaN) nodata value marks further invalid pixels.
        if self.nodata is not None and not np.isnan(self.nodata):
            valid &= d != self.nodata
        return valid

    def copy_with_data(self, data, nodata=None):
        """Return a copy of this raster with new pixel values.

        Parameters
        ----------
        data : numpy.ndarray
            New pixel values (same shape as the grid).
        nodata : float, optional
            Nodata value of the new values.

        Returns
        -------
        Raster
            Same georeferencing, new data and nodata, copied ``meta``.
        """
        # dataclasses.replace builds a new object; meta is copied so the
        # two rasters do not share one dictionary.
        return replace(self, data=data, nodata=nodata, meta=dict(self.meta))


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
    # An unknown CRS only matches another unknown CRS.
    if a is None or b is None:
        return a is None and b is None
    # Two raw-key CRSs: compare their EPSG codes when both declare one,
    # otherwise compare every key.
    if isinstance(a, TiffCRS) and isinstance(b, TiffCRS):
        epsg_a, epsg_b = a.to_epsg(), b.to_epsg()
        if epsg_a and epsg_b:
            return epsg_a == epsg_b
        return a == b
    # rasterio CRS objects implement equality themselves.
    return a == b


def epsg_from_crs(crs):
    """Return the EPSG code of a CRS from either backend.

    Parameters
    ----------
    crs : object or None
        ``rasterio.crs.CRS``, :class:`TiffCRS` or None.

    Returns
    -------
    int or None
        EPSG code, or None if the CRS is unknown or has no EPSG code.
    """
    # Unknown CRS.
    if crs is None:
        return None
    # Both CRS types expose to_epsg(); exotic definitions may raise.
    try:
        return crs.to_epsg()
    except Exception:  # pragma: no cover - exotic CRS definitions
        return None


def select_backend(prefer=None):
    """Return the GeoTIFF backend that will be used.

    Parameters
    ----------
    prefer : {"rasterio", "tifffile"}, optional
        Requested backend. ``"tifffile"`` forces the fallback.

    Returns
    -------
    str
        ``"rasterio"`` if installed and not overridden, else
        ``"tifffile"``.
    """
    # Forced fallback, or rasterio is not installed.
    if prefer == "tifffile" or rasterio is None:
        return "tifffile"
    # Default when rasterio is available.
    return "rasterio"


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------
def read_raster(path, band=1, backend=None):
    """Read one band of a GeoTIFF into memory.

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
    # Accept strings and Path objects alike.
    path = Path(path)
    if select_backend(backend) == "rasterio":
        with rasterio.open(path) as src:
            # Decode the requested band.
            data = src.read(band)
            # Embedded description (Capella metadata JSON), if any.
            desc = src.tags().get("TIFFTAG_IMAGEDESCRIPTION")
            # Convert rasterio's Affine to a GDAL tuple for the container.
            return Raster(data, tuple(src.transform.to_gdal()), src.crs,
                          src.nodata, desc, {"path": str(path)})
    # Pure-Python fallback.
    return _read_band_tifffile(path, band)


def read_raster_header(path, backend=None):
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
    # Accept strings and Path objects alike.
    path = Path(path)
    if select_backend(backend) == "rasterio":
        # rasterio reads only the header until pixels are requested.
        with rasterio.open(path) as src:
            meta = {"path": str(path), "shape": (src.height, src.width),
                    "dtype": np.dtype(src.dtypes[0])}
            desc = src.tags().get("TIFFTAG_IMAGEDESCRIPTION")
            return Raster(None, tuple(src.transform.to_gdal()), src.crs,
                          src.nodata, desc, meta)
    # tifffile parses the tags of the first page but decodes no pixels.
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        # Map tag code -> tag value.
        tags = {t.code: t.value for t in page.tags.values()}
        meta = {"path": str(path), "shape": tuple(page.shape[:2]),
                "dtype": np.dtype(page.dtype)}
    # The helper returns (transform, crs, nodata, description).
    return Raster(None, *_georeferencing_from_tags(tags), meta)


class RowBlockReader:
    """Read blocks of rows of band 1 without loading the whole image.

    Capella scans can be several gigabytes, so the workflow processes them
    a block of rows at a time. This class uses rasterio windows when
    available; otherwise a tifffile memory map (uncompressed files) or, as
    a last resort, a full read of the raw (integer) pixels.

    Parameters
    ----------
    path : str or pathlib.Path
        GeoTIFF file.
    backend : {"rasterio", "tifffile"}, optional
        Force a backend.

    Attributes
    ----------
    path : pathlib.Path
        Source file.
    header : Raster
        Header-only raster (georeferencing, shape, dtype).
    """

    def __init__(self, path, backend=None):
        """Open the file and prepare row-block access.

        Parameters
        ----------
        path : str or pathlib.Path
            GeoTIFF file.
        backend : {"rasterio", "tifffile"}, optional
            Force a backend.

        Raises
        ------
        ValueError
            If the tifffile fallback finds more than one band.
        """
        # Remember the source and read its header.
        self.path = Path(path)
        self.header = read_raster_header(path, backend)
        # Exactly one of these is set below: an open rasterio dataset or
        # a numpy-like array (memory map or decoded pixels).
        self._src, self._arr = None, None
        if select_backend(backend) == "rasterio":
            # Keep the dataset open for repeated windowed reads.
            self._src = rasterio.open(self.path)
        else:
            try:
                # Zero-copy memory map for uncompressed, contiguous images.
                self._arr = tifffile.memmap(self.path)
            except (ValueError, OSError):
                # Compressed or tiled: decode once, keeping the raw dtype.
                self._arr = _decode_band1_tifffile(self.path)
            # Only single-band images can be streamed this way.
            if self._arr.ndim != 2:
                raise ValueError(f"{self.path}: expected a single-band image")

    def read_rows(self, r0, r1):
        """Return rows ``r0:r1`` of band 1 in the file's own dtype.

        Parameters
        ----------
        r0, r1 : int
            First row and end row (exclusive).

        Returns
        -------
        numpy.ndarray
            Array of shape ``(r1 - r0, cols)``.
        """
        if self._src is not None:
            # rasterio window: (col_off, row_off, width, height).
            window = Window(0, r0, self.header.shape[1], r1 - r0)
            return self._src.read(1, window=window)
        # Slice of the memory map / array, as an ordinary ndarray.
        return np.asarray(self._arr[r0:r1])

    def close(self):
        """Release the file handle or memory map."""
        # Only rasterio holds an explicit handle.
        if self._src is not None:
            self._src.close()
        # Dropping the references frees a memory map.
        self._src, self._arr = None, None

    def __enter__(self):
        """Enter a ``with`` block.

        Returns
        -------
        RowBlockReader
            This reader.
        """
        return self

    def __exit__(self, *exc):
        """Leave a ``with`` block, always releasing the file.

        Parameters
        ----------
        *exc : tuple
            Exception type, value and traceback (unused).
        """
        self.close()


def _read_band_tifffile(path, band):
    """Read one band with tifffile (implementation of :func:`read_raster`).

    Parameters
    ----------
    path : pathlib.Path
        GeoTIFF file.
    band : int
        1-based band index.

    Returns
    -------
    Raster
        Pixel data with georeferencing.

    Raises
    ------
    ValueError
        If ``band`` is not 1 for a single-band file.
    """
    with tifffile.TiffFile(path) as tif:
        # First image file directory.
        page = tif.pages[0]
        # Map tag code -> tag value.
        tags = {t.code: t.value for t in page.tags.values()}
        # Decode all pixels of the page.
        data = page.asarray()
    if data.ndim == 3:
        # planarconfig 1 means pixel-interleaved, i.e. shape (H, W, B);
        # otherwise the bands come first, i.e. (B, H, W).
        contig = int(getattr(page, "planarconfig", 1)) == 1
        data = data[..., band - 1] if contig else data[band - 1]
    elif band != 1:
        raise ValueError(f"{path} has one band")
    # Combine the pixels with the georeferencing from the tags.
    return Raster(data, *_georeferencing_from_tags(tags), {"path": str(path)})


def _georeferencing_from_tags(tags):
    """Extract transform, CRS, nodata and description from GeoTIFF tags.

    Parameters
    ----------
    tags : dict
        Tag code -> tag value, as read by tifffile.

    Returns
    -------
    transform : tuple of float
        GDAL geotransform (corner convention).
    crs : TiffCRS or None
        Raw GeoKeys, or None if the file declares no CRS.
    nodata : float or None
        GDAL nodata value.
    description : str or None
        ImageDescription text.
    """
    # Geotransform from the pixel-scale / tie-point or matrix tags.
    transform = _geotransform_from_tags(tags)
    # The CRS stays unknown unless the file has a GeoKey directory.
    crs = None
    if TAG_GEO_KEY_DIRECTORY in tags:
        crs = TiffCRS(
            tuple(int(v) for v in tags[TAG_GEO_KEY_DIRECTORY]),
            tuple(float(v) for v in tags.get(TAG_GEO_DOUBLE_PARAMS, ())),
            str(tags.get(TAG_GEO_ASCII_PARAMS, "")))
        # PixelIsPoint files reference pixel centres; shift the origin by
        # half a pixel so the transform refers to the upper-left corner.
        if crs.geokey_value(KEY_RASTER_TYPE) == 2:
            x0, dx, rx, y0, ry, dy = transform
            transform = (x0 - 0.5 * dx - 0.5 * rx, dx, rx,
                         y0 - 0.5 * ry - 0.5 * dy, ry, dy)
    # Nodata is unknown unless GDAL's nodata tag exists.
    nodata = None
    if TAG_GDAL_NODATA in tags:
        # The tag is ASCII and may carry a trailing NUL character.
        txt = str(tags[TAG_GDAL_NODATA]).strip().strip("\x00")
        nodata = float("nan") if txt.lower() == "nan" else float(txt)
    # Image description, decoded from bytes if necessary.
    desc = tags.get(TAG_IMAGE_DESCRIPTION)
    if isinstance(desc, bytes):
        desc = desc.decode("utf-8", "replace")
    return transform, crs, nodata, desc


def _geotransform_from_tags(tags):
    """Build a GDAL geotransform from GeoTIFF tags.

    Parameters
    ----------
    tags : dict
        Tag code -> tag value.

    Returns
    -------
    tuple of float
        ``(x0, dx, rx, y0, ry, dy)``; an identity pixel grid if the file
        is not georeferenced.
    """
    if TAG_MODEL_TRANSFORMATION in tags:
        # Full affine matrix: 16 row-major values.
        m = [float(v) for v in tags[TAG_MODEL_TRANSFORMATION]]
        # Pick (x0, a, b, y0, d, e) out of the 4 x 4 matrix.
        return (m[3], m[0], m[1], m[7], m[4], m[5])
    if TAG_MODEL_PIXEL_SCALE in tags and TAG_MODEL_TIEPOINT in tags:
        # Pixel size (y scale is stored positive).
        sx, sy = [float(v) for v in tags[TAG_MODEL_PIXEL_SCALE][:2]]
        # First tie point: pixel (i, j) sits at map coordinate (x, y).
        i, j, _, x, y, _ = [float(v) for v in tags[TAG_MODEL_TIEPOINT][:6]]
        # Move the tie point to pixel (0, 0); north-up, so dy = -sy.
        return (x - i * sx, sx, 0.0, y + j * sy, 0.0, -sy)
    # Not georeferenced: one map unit per pixel.
    return (0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------
def write_raster(path, raster, dtype=None, backend=None):
    """Write a :class:`Raster` as a compressed single-band GeoTIFF.

    Parameters
    ----------
    path : str or pathlib.Path
        Output file. Missing parent folders are created.
    raster : Raster
        Data and georeferencing to write.
    dtype : numpy dtype, optional
        Output data type (defaults to the array's dtype).
    backend : {"rasterio", "tifffile"}, optional
        Force a backend. A raster read with the tifffile backend is always
        written with it, because its CRS is stored as raw GeoKeys.

    Returns
    -------
    pathlib.Path
        The written path.
    """
    # Normalize the path and create its folder.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Pixel values, cast if requested.
    data = np.asarray(raster.data)
    data = data.astype(dtype) if dtype is not None else data
    # rasterio cannot express a raw-key TiffCRS, so those always go
    # through tifffile.
    use_rasterio = (select_backend(backend) == "rasterio"
                    and not isinstance(raster.crs, TiffCRS))
    if use_rasterio:
        # Compressed, tiled GeoTIFF; BigTIFF only when the file needs it.
        profile = dict(driver="GTiff", height=data.shape[0],
                       width=data.shape[1], count=1, dtype=data.dtype.name,
                       crs=raster.crs,
                       transform=Affine.from_gdal(*raster.transform),
                       nodata=raster.nodata, compress="deflate", tiled=True,
                       blockxsize=256, blockysize=256, BIGTIFF="IF_SAFER")
        with rasterio.open(path, "w", **profile) as dst:
            # Write band 1.
            dst.write(data, 1)
            # Keep embedded metadata (e.g. Capella JSON).
            if raster.description:
                dst.update_tags(TIFFTAG_IMAGEDESCRIPTION=raster.description)
        return path
    # tifffile: georeferencing goes into explicit GeoTIFF tags.
    extratags = _build_geotiff_tags(raster, data.dtype)
    tifffile.imwrite(path, data, photometric="minisblack",
                     compression="zlib", extratags=extratags,
                     description=raster.description, metadata=None)
    return path


def _build_geotiff_tags(raster, dtype):
    """Build the GeoTIFF tags for the tifffile writer.

    Parameters
    ----------
    raster : Raster
        Raster whose transform, CRS and nodata are encoded.
    dtype : numpy.dtype
        Data type of the written pixels (sets the nodata format).

    Returns
    -------
    list of tuple
        ``(code, dtype, count, value, writeonce)`` entries for
        ``tifffile.imwrite(extratags=...)``.

    Raises
    ------
    ValueError
        If the CRS has no EPSG code and is not a :class:`TiffCRS`.
    """
    # Unpack the transform as plain floats.
    x0, dx, rx, y0, ry, dy = (float(v) for v in raster.transform)
    tags = []
    if rx == 0 and ry == 0:
        # North-up: pixel scale (stored positive) plus the upper-left
        # corner as a tie point.
        tags.append((TAG_MODEL_PIXEL_SCALE, "d", 3, (dx, -dy, 0.0), True))
        tags.append((TAG_MODEL_TIEPOINT, "d", 6,
                     (0.0, 0.0, 0.0, x0, y0, 0.0), True))
    else:
        # Rotated grid: the full 4 x 4 transformation matrix, row-major.
        m = (dx, rx, 0.0, x0, ry, dy, 0.0, y0,
             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        tags.append((TAG_MODEL_TRANSFORMATION, "d", 16, m, True))
    crs = raster.crs
    if isinstance(crs, TiffCRS):
        # Raw keys from a tifffile read: copy them, but force PixelIsArea
        # because the transform is corner-based.
        keys = list(crs.geokeys)
        for i in range(4, len(keys), 4):
            if keys[i] == KEY_RASTER_TYPE and keys[i + 1] == 0:
                keys[i + 3] = 1
        tags.append((TAG_GEO_KEY_DIRECTORY, "H", len(keys), tuple(keys),
                     True))
        # Optional referenced values.
        if crs.doubles:
            tags.append((TAG_GEO_DOUBLE_PARAMS, "d", len(crs.doubles),
                         crs.doubles, True))
        if crs.ascii:
            tags.append((TAG_GEO_ASCII_PARAMS, "s", 0, crs.ascii, True))
    elif crs is not None:
        # Any other CRS object (e.g. rasterio's): encode its EPSG code.
        epsg = epsg_from_crs(crs)
        if epsg is None:
            raise ValueError(
                "tifffile backend can only write CRSs with an EPSG code")
        keys = build_epsg_geokeys(epsg)
        tags.append((TAG_GEO_KEY_DIRECTORY, "H", len(keys), keys, True))
    if raster.nodata is not None:
        # GDAL stores nodata as text; integers must not get a ".0".
        if np.isnan(raster.nodata):
            txt = "nan"
        elif np.issubdtype(dtype, np.integer):
            txt = str(int(raster.nodata))
        else:
            txt = repr(float(raster.nodata))
        tags.append((TAG_GDAL_NODATA, "s", 0, txt, True))
    return tags


def build_epsg_geokeys(epsg, geographic=None):
    """Build a minimal GeoKeyDirectory for an EPSG code.

    Parameters
    ----------
    epsg : int
        EPSG code.
    geographic : bool, optional
        Treat the code as geographic (lat/lon). Defaults to True for any
        code in the 4000-4999 range (e.g. 4326 WGS84).

    Returns
    -------
    tuple of int
        GeoKeyDirectory values (PixelIsArea).
    """
    # Codes 4000-4999 are geographic CRSs.
    if geographic is None:
        geographic = 4000 <= epsg < 5000
    # GTModelTypeGeoKey: 1 = projected, 2 = geographic.
    model = 2 if geographic else 1
    # The EPSG code goes into the matching key.
    crs_key = KEY_GEOGRAPHIC_TYPE if geographic else KEY_PROJECTED_TYPE
    return (1, 1, 0, 3,                 # version, revision, minor, n keys
            1024, 0, 1, model,          # GTModelTypeGeoKey
            KEY_RASTER_TYPE, 0, 1, 1,   # GTRasterTypeGeoKey = PixelIsArea
            crs_key, 0, 1, int(epsg))   # the EPSG code


def parse_description_json(raster):
    """Parse a JSON document stored in the image description, if any.

    Parameters
    ----------
    raster : Raster
        Raster whose ``description`` may hold JSON.

    Returns
    -------
    dict or None
        Parsed metadata, or None if the description is absent or not JSON.
    """
    # Nothing embedded.
    if not raster.description:
        return None
    # Capella embeds its extended metadata as JSON; other files hold text.
    try:
        return json.loads(raster.description)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------
# Capella metadata and calibration
# --------------------------------------------------------------------------
# Supported pixel representations of the SAR inputs.
INPUT_SCALES = ("capella_dn", "amplitude", "intensity", "db")


def get_nested_value(meta, dotted, default=None):
    """Read a nested value by dotted path.

    Parameters
    ----------
    meta : dict
        Nested metadata.
    dotted : str
        Path such as ``"collect.image.scale_factor"``.
    default : object, optional
        Returned when the path does not exist.

    Returns
    -------
    object
        The value at the path, or ``default``.
    """
    # Start at the root and descend one level per path element.
    node = meta
    for part in dotted.split("."):
        # The path breaks if a level is missing or not a dictionary.
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def find_nested_key(meta, key):
    """Return the first value stored under ``key`` anywhere in nested JSON.

    Used as a tolerant fallback when a metadata field is not at its
    documented location (product versions differ).

    Parameters
    ----------
    meta : dict or list or object
        Nested metadata.
    key : str
        Key to look for.

    Returns
    -------
    object or None
        The first value found (depth-first), or None.
    """
    if isinstance(meta, dict):
        # Check this level first, then recurse into the children.
        if key in meta:
            return meta[key]
        for value in meta.values():
            found = find_nested_key(value, key)
            if found is not None:
                return found
    elif isinstance(meta, list):
        # Recurse into every element of a list.
        for value in meta:
            found = find_nested_key(value, key)
            if found is not None:
                return found
    # Not found below this node.
    return None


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
    if raster is not None:
        # Embedded metadata has priority.
        meta = parse_description_json(raster)
        # Only Capella extended metadata (with a "collect" section) counts.
        if isinstance(meta, dict) and "collect" in meta:
            return meta
        # Otherwise look for the sidecar of the raster's source file.
        tif_path = tif_path or raster.meta.get("path")
    if tif_path is not None:
        # Capella names the sidecar <image stem>_extended.json.
        sidecar = Path(tif_path).with_name(
            Path(tif_path).stem + "_extended.json")
        if sidecar.exists():
            return json.loads(sidecar.read_text())
    return None


def get_scale_factor(meta):
    """Return the radiometric scale factor of a Capella GEO/GEC image.

    Parameters
    ----------
    meta : dict or None
        Capella extended metadata.

    Returns
    -------
    float or None
        Scale factor, or None if absent.
    """
    # No metadata at all.
    if not meta:
        return None
    # Documented location first, then anywhere in the document.
    sf = get_nested_value(meta, "collect.image.scale_factor")
    if sf is None:
        sf = find_nested_key(meta, "scale_factor")
    return None if sf is None else float(sf)


def summarize_acquisition(meta):
    """Summarize the acquisition geometry of one scan.

    The summary is used to judge whether two scans are comparable (see
    :func:`check_scan_compatibility`).

    Parameters
    ----------
    meta : dict or None
        Capella extended metadata.

    Returns
    -------
    dict
        ``incidence_angle`` (deg), ``look_side``, ``orbit_direction``,
        ``polarization`` and ``start_time``; missing values are None.
    """
    # Without metadata every field is unknown.
    if not meta:
        return dict(incidence_angle=None, look_side=None,
                    orbit_direction=None, polarization=None,
                    start_time=None)
    # Each field: documented path first, then a search for the key name.
    inc = get_nested_value(meta,
                           "collect.image.center_pixel.incidence_angle")
    if inc is None:
        inc = find_nested_key(meta, "incidence_angle")
    # Look side: "left" / "right".
    look = (get_nested_value(meta, "collect.radar.pointing")
            or find_nested_key(meta, "pointing"))
    # Orbit direction: "ascending" / "descending".
    orbit = (get_nested_value(meta, "collect.state.direction")
             or find_nested_key(meta, "orbit_direction"))
    # Transmit and receive polarizations, combined below (e.g. "HH").
    tx = (get_nested_value(meta, "collect.radar.transmit_polarization")
          or find_nested_key(meta, "transmit_polarization"))
    rx = (get_nested_value(meta, "collect.radar.receive_polarization")
          or find_nested_key(meta, "receive_polarization"))
    # Acquisition start time (ISO timestamp).
    start = (get_nested_value(meta, "collect.start_timestamp")
             or find_nested_key(meta, "start_timestamp"))
    return dict(
        incidence_angle=None if inc is None else float(inc),
        look_side=None if look is None else str(look).lower(),
        orbit_direction=None if orbit is None else str(orbit).lower(),
        polarization=(str(tx) + str(rx)).upper() if (tx and rx) else None,
        start_time=None if start is None else str(start),
    )


def check_scan_compatibility(summaries, names=None,
                             max_incidence_difference=5.0):
    """Warn about geometry differences that mimic or mask flood change.

    Backscatter depends on incidence angle, look side and polarization, so
    a change-detection pair should share them as closely as possible. With
    a single post-flood scan these differences cannot be averaged out.

    Parameters
    ----------
    summaries : list of dict
        Outputs of :func:`summarize_acquisition`.
    names : list of str, optional
        Labels used in messages.
    max_incidence_difference : float, default 5.0
        Incidence-angle spread (degrees) above which a warning is raised.

    Returns
    -------
    list of str
        Human-readable warnings (empty if all checks pass or data is
        missing).
    """
    # Default labels image0, image1, ...
    names = names or [f"image{i}" for i in range(len(summaries))]
    warnings = []
    # Categorical properties must be identical across scans.
    for field_name in ("polarization", "look_side", "orbit_direction"):
        # Known values only (missing metadata is not a mismatch).
        values = {n: s[field_name] for n, s in zip(names, summaries)
                  if s.get(field_name)}
        if len(set(values.values())) > 1:
            warnings.append(f"{field_name} differs between scans: {values}")
    # Incidence angles may differ a little, but not by much.
    angles = [s["incidence_angle"] for s in summaries
              if s.get("incidence_angle") is not None]
    if (len(angles) > 1
            and (max(angles) - min(angles)) > max_incidence_difference):
        warnings.append(
            f"incidence angles span {min(angles):.1f}-{max(angles):.1f} deg "
            f"(> {max_incidence_difference} deg); backscatter differences "
            "may be geometric")
    return warnings


def infer_input_scale(data):
    """Guess the pixel representation of an image.

    Integer data is treated as Capella DN, floating data with negative
    values as dB, and other floating data as linear intensity.

    Parameters
    ----------
    data : numpy.ndarray
        Pixel values (a sample of rows is enough).

    Returns
    -------
    {"capella_dn", "db", "intensity"}
        Inferred representation.
    """
    # Capella GEO/GEC products are uint16 digital numbers.
    if np.issubdtype(data.dtype, np.integer):
        return "capella_dn"
    # Ignore NaN fill when looking for negative values.
    finite = data[np.isfinite(data)]
    # Power and amplitude are never negative; dB values usually are.
    return "db" if finite.size and finite.min() < 0 else "intensity"


def convert_to_sigma0(data, input_scale, scale_factor_value=None):
    """Convert pixel values to linear sigma nought (intensity).

    Parameters
    ----------
    data : array_like
        Pixel values.
    input_scale : {"capella_dn", "amplitude", "intensity", "db"}
        Representation of ``data``. ``capella_dn`` requires the scale
        factor.
    scale_factor_value : float, optional
        Capella scale factor for ``capella_dn``.

    Returns
    -------
    numpy.ndarray of float32
        Linear sigma nought.

    Raises
    ------
    ValueError
        If ``input_scale`` is unknown, or ``capella_dn`` lacks a scale
        factor.

    References
    ----------
    .. [1] Capella Space (2025). SAR Imagery Products Format Specification,
           v1.8 (GEO / GEC calibration:
           sigma0_dB = 20 log10(scale_factor * DN))
    """
    # Validate before allocating anything.
    if input_scale not in INPUT_SCALES:
        raise ValueError(f"input_scale must be one of {INPUT_SCALES}")
    # Uncalibrated DNs of different scans cannot be compared.
    if input_scale == "capella_dn" and scale_factor_value is None:
        raise ValueError(
            "capella_dn input needs a scale factor (metadata or config)")
    # One float32 working copy (7 significant digits is ample).
    out = np.array(data, dtype=np.float32)
    if input_scale == "capella_dn":
        # sigma0 = (SF * DN)^2, computed in place: amplitude, then power.
        out *= np.float32(scale_factor_value)
        np.square(out, out=out)
    elif input_scale == "amplitude":
        # Calibrated amplitude: square to get power.
        np.square(out, out=out)
    elif input_scale == "db":
        # Decibels to linear power: 10 ** (dB / 10).
        out /= np.float32(10.0)
        np.power(np.float32(10.0), out, out=out)
    # "intensity" is already linear power and passes through unchanged.
    return out


def intensity_to_db(intensity, floor=1e-10):
    """Convert linear power to decibels.

    Parameters
    ----------
    intensity : array_like
        Linear power values (NaN is kept).
    floor : float, default 1e-10
        Values below this are raised to it before the logarithm, so zero
        and negative values do not produce -inf / NaN.

    Returns
    -------
    numpy.ndarray of float32
        ``10 * log10(max(intensity, floor))``.
    """
    # Floored float32 copy; np.maximum propagates NaN.
    x = np.maximum(np.asarray(intensity, dtype=np.float32),
                   np.float32(floor))
    # log10 in place, then scale to decibels.
    np.log10(x, out=x)
    x *= np.float32(10.0)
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
        Window pixels with the window's own transform, or None if the
        window does not intersect the image. With tifffile, compressed
        files are decoded whole before slicing (rasterio reads only the
        window).
    """
    # Image size from the header.
    header = read_raster_header(path, backend)
    h, w = header.shape
    # Clip the requested window to the image.
    r0, r1 = max(0, int(row0)), min(h, int(row1))
    c0, c1 = max(0, int(col0)), min(w, int(col1))
    # Nothing to read when the window lies outside the image.
    if r1 <= r0 or c1 <= c0:
        return None
    if select_backend(backend) == "rasterio":
        # GDAL reads only the requested window.
        with rasterio.open(path) as src:
            data = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
    else:
        # Memory map (or full decode), then copy the slice so the file
        # can be closed.
        with RowBlockReader(path, backend="tifffile") as reader:
            data = np.array(reader._arr[r0:r1, c0:c1])
    # Shift the full-image transform to the window's upper-left corner.
    x0, dx, rx, y0, ry, dy = header.transform
    window_transform = (x0 + c0 * dx + r0 * rx, dx, rx,
                        y0 + c0 * ry + r0 * dy, ry, dy)
    return Raster(data, window_transform, header.crs, header.nodata, None,
                  {"path": str(path)})


def _decode_band1_tifffile(path):
    """Decode band 1 with tifffile, explaining a missing codec.

    Parameters
    ----------
    path : pathlib.Path
        GeoTIFF file.

    Returns
    -------
    numpy.ndarray
        Pixel values of band 1.

    Raises
    ------
    RuntimeError
        If the compression needs ``imagecodecs`` (or rasterio).
    """
    # tifffile raises KeyError / ValueError when a codec (e.g. LZW) needs
    # the imagecodecs package.
    try:
        return _read_band_tifffile(path, 1).data
    except (KeyError, ValueError) as err:
        if "imagecodecs" in str(err):
            raise RuntimeError(
                f"{path} uses a compression that needs extra codecs: "
                "pip install rasterio  (or: pip install imagecodecs)"
            ) from err
        raise
