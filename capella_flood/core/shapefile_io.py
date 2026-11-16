"""Read shapefiles and burn their polygons, lines and points onto a grid.

Where this fits
---------------
Vector data enters the package in two places, and both use this module:

* stage 2 (``stage2_score_maps``) compares swept flood maps with field
  observations (e.g. reported road or yard flooding) and needs those
  polygons burned onto the map grid;
* ``core.permanent_water`` builds the permanent-water mask from water
  polygons or coastline polylines.

Contents
--------
* :func:`read_shapefile`: pure-Python reader for ESRI shapefiles (polygon,
  polyline, multipoint and point types, with or without Z / M values).
  Attributes in the ``.dbf`` are not needed and are not read.
* :func:`crs_from_prj` / :func:`transform_to_grid_crs`: coordinate
  transformation from the shapefile's CRS (``.prj``) to the map grid.
  WGS84 / NAD83 geographic, Web Mercator (EPSG:3857, the ArcGIS Online
  default) and WGS84 / NAD83 UTM are handled with the projection code in
  ``core.analysis_grid``; any other CRS (e.g. a State Plane system) needs
  ``pyproj``.
* :func:`fill_polygon` / :func:`burn_polygons`: fast, vectorized even-odd
  scan-line fill at pixel centers (handles polygons with hundreds of
  thousands of vertices, such as a coastline-scale water body).
* :func:`burn_lines`: pixels touched by polylines (e.g. a coastline).
* :func:`rasterize_layer`: burns each feature onto the grid at pixel
  centers (even-odd rule, so holes are respected). Features too small to
  contain a pixel center burn the pixels under their vertices, so no
  observation is lost on a coarse grid. Points are burned as discs of
  ``point_buffer_m``.

NAD83 is treated as WGS84 (difference of about 1 m in the conterminous
US), as elsewhere in this package.
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# floor / ceil.
import math
# Regular expressions for parsing WKT text.
import re
# Unpack the binary shapefile records.
import struct
# Feature container.
from dataclasses import dataclass, field
# Filesystem paths.
from pathlib import Path

# Array math.
import numpy as np

# Building blocks used here (see capella_flood/core).
from . import analysis_grid, geotiff_io


# pyproj is optional: only needed for CRSs the built-in code does not
# know.
try:
    import pyproj
except ImportError:  # pragma: no cover - depends on the environment
    pyproj = None

# Shapefile geometry type codes, grouped by family.
# Polygon, PolygonZ, PolygonM.
POLYGON_TYPES = (5, 15, 25)
# PolyLine, PolyLineZ, PolyLineM.
LINE_TYPES = (3, 13, 23)
# Point, PointZ, PointM.
POINT_TYPES = (1, 11, 21)
# MultiPoint, MultiPointZ, MultiPointM.
MULTIPOINT_TYPES = (8, 18, 28)
# Sphere radius used by Web Mercator (m).
WEB_MERCATOR_R = 6378137.0


@dataclass
class Layer:
    """Features of one shapefile.

    Attributes
    ----------
    name : str
        Layer name (shapefile stem unless given).
    path : str
        ``.shp`` path.
    kind : {"polygon", "line", "point"}
        Geometry family.
    features : list
        Polygons: list of rings (each an ``(n, 2)`` array of x, y); lines:
        list of parts (``(n, 2)`` arrays); points: ``(n, 2)`` arrays of x,
        y. One entry per record.
    crs : dict
        Parsed ``.prj`` (see :func:`crs_from_prj`).
    """

    # Layer name.
    name: str
    # Source file.
    path: str
    # polygon | line | point.
    kind: str
    # One entry per record.
    features: list = field(default_factory=list)
    # Source CRS.
    crs: dict = field(default_factory=dict)


def find_shapefile(path):
    """Resolve a path to a ``.shp`` file.

    Parameters
    ----------
    path : str or pathlib.Path
        A ``.shp`` file, the same path without the extension, or a folder
        containing exactly one ``.shp`` file.

    Returns
    -------
    pathlib.Path
        The ``.shp`` file.

    Raises
    ------
    ValueError
        If a folder holds zero or several shapefiles.
    FileNotFoundError
        If the file does not exist.
    """
    # Expand "~" in user paths.
    p = Path(path).expanduser()
    if p.is_dir():
        # A folder, e.g. data/road_flooding: it must hold exactly one.
        shps = sorted(p.glob("*.shp"))
        if len(shps) != 1:
            raise ValueError(f"{p}: expected exactly one .shp file in the "
                             f"folder, found {len(shps)}")
        return shps[0]
    # Accept "Road_Flooding" without the extension.
    if p.suffix.lower() != ".shp":
        p = p.with_suffix(".shp")
    # Fail with the resolved path.
    if not p.exists():
        raise FileNotFoundError(f"shapefile not found: {p}")
    return p


def read_shapefile(path, name=None):
    """Read the geometry of a polygon, polyline or point shapefile.

    Parameters
    ----------
    path : str or pathlib.Path
        ``.shp`` file, or a folder holding exactly one.
    name : str, optional
        Layer name; defaults to the file stem.

    Returns
    -------
    Layer
        Features in the shapefile's own coordinates, plus its CRS.

    Raises
    ------
    ValueError
        If the file is not a shapefile or has an unsupported shape type.

    References
    ----------
    .. [1] ESRI (1998). ESRI Shapefile Technical Description. White paper,
           Environmental Systems Research Institute, Redlands, CA
    """
    # Resolve a folder or a missing extension.
    shp = find_shapefile(path)
    # Shapefiles are small enough to read at once.
    buf = shp.read_bytes()
    # A valid file has a 100-byte header starting with file code 9994.
    if len(buf) < 100 or struct.unpack(">i", buf[:4])[0] != 9994:
        raise ValueError(f"{shp}: not an ESRI shapefile")
    # Geometry type of the layer (little-endian int at byte 32).
    shape_type = struct.unpack("<i", buf[32:36])[0]
    if shape_type in POLYGON_TYPES:
        kind = "polygon"
    elif shape_type in LINE_TYPES:
        kind = "line"
    elif shape_type in POINT_TYPES + MULTIPOINT_TYPES:
        kind = "point"
    else:
        # Multipatches are not supported.
        raise ValueError(f"{shp}: shape type {shape_type} is not "
                         "supported; use polygons, lines or points")
    features = []
    # The first record header follows the 100-byte file header.
    pos = 100
    # Each record: big-endian (record number, content length in 16-bit
    # words), then the content.
    while pos + 8 <= len(buf):
        length = struct.unpack(">i", buf[pos + 4:pos + 8])[0] * 2
        rec = buf[pos + 8:pos + 8 + length]
        # Advance to the next record.
        pos += 8 + length
        # Shape type of this record.
        rtype = struct.unpack("<i", rec[:4])[0]
        # A null shape has no geometry.
        if rtype == 0:
            continue
        if rtype in POINT_TYPES:
            # x, y (optional z / m follow and are ignored).
            features.append(np.array([struct.unpack("<2d", rec[4:20])]))
        elif rtype in MULTIPOINT_TYPES:
            # Bounding box (32 bytes), point count, then the points.
            n = struct.unpack("<i", rec[36:40])[0]
            pts = np.frombuffer(rec, "<f8", 2 * n, 40).reshape(n, 2)
            features.append(pts.copy())
        else:
            # Polygon / polyline: bounding box, part and vertex counts,
            # part start indices, x / y pairs (z / m arrays ignored).
            n_parts, n_pts = struct.unpack("<2i", rec[36:44])
            starts = list(struct.unpack(f"<{n_parts}i",
                                        rec[44:44 + 4 * n_parts]))
            # Append the end so consecutive pairs delimit the parts.
            starts += [n_pts]
            xy = np.frombuffer(rec, "<f8", 2 * n_pts,
                               44 + 4 * n_parts).reshape(n_pts, 2)
            # A ring needs three vertices, a line two.
            min_pts = 2 if kind == "line" else 3
            features.append([xy[a:b].copy()
                             for a, b in zip(starts[:-1], starts[1:])
                             if b - a >= min_pts])
    # The coordinate system lives in the sibling .prj file.
    prj = shp.with_suffix(".prj")
    if prj.exists():
        crs = crs_from_prj(prj.read_text(errors="replace"))
    else:
        crs = {"kind": "unknown", "wkt": None}
    return Layer(name or shp.stem, str(shp), kind, features, crs)


def crs_from_prj(wkt):
    """Identify the coordinate system of a ``.prj`` (ESRI WKT) string.

    Parameters
    ----------
    wkt : str
        Contents of the ``.prj`` file.

    Returns
    -------
    dict
        ``kind`` is ``"geographic"``, ``"web_mercator"``, ``"utm"`` (with
        ``zone`` and ``south``) or ``"other"``; ``wkt`` holds the text.
    """
    # Case-insensitive matching on the trimmed text.
    text = wkt.strip()
    up = text.upper()
    # Without a projection (GEOGCS only) coordinates are lat / lon.
    if not up.startswith("PROJCS") and not up.startswith("PROJCRS"):
        return {"kind": "geographic", "wkt": text}
    # The different spellings of Web Mercator (EPSG:3857 family).
    web_mercator_names = ("MERCATOR_AUXILIARY_SPHERE", "PSEUDO-MERCATOR",
                          "PSEUDO_MERCATOR", "POPULAR VISUALISATION",
                          "WEB_MERCATOR", "WEB MERCATOR")
    if any(s in up for s in web_mercator_names):
        return {"kind": "web_mercator", "wkt": text}
    # UTM zone and hemisphere, e.g. "WGS_1984_UTM_Zone_18N" or
    # "NAD83 / UTM zone 18N".
    m = re.search(r"UTM[ _]ZONE[ _](\d{1,2})([NS])", up)
    # The projected unit must be meters. WKT files spell it either "METER"
    # (ESRI) or "METRE" (EPSG / OGC); both must be accepted.
    unit_m = re.search(r'UNIT\["(METER|METRE)"',
                       up.split("PROJECTION")[-1]) is not None
    # Only WGS84 / NAD83 datums are handled by the built-in code.
    datum_ok = "WGS" in up or "NAD" in up or "NORTH_AMERICAN" in up
    if m and unit_m and datum_ok:
        return {"kind": "utm", "zone": int(m.group(1)),
                "south": m.group(2) == "S", "wkt": text}
    # Anything else needs pyproj.
    return {"kind": "other", "wkt": text}


def crs_from_epsg(epsg):
    """Describe an EPSG code as a CRS dict (as :func:`crs_from_prj`).

    Used to override a missing or wrong ``.prj``.

    Parameters
    ----------
    epsg : int
        EPSG code.

    Returns
    -------
    dict
        ``kind`` (and ``zone`` / ``south`` for UTM) plus ``epsg``.
    """
    epsg = int(epsg)
    # WGS84, NAD83, ETRS89 and GDA94 geographic.
    if epsg in (4326, 4269, 4258, 4283):
        return {"kind": "geographic", "epsg": epsg}
    # Web Mercator and its aliases.
    if epsg in (3857, 900913, 102100):
        return {"kind": "web_mercator", "epsg": epsg}
    # WGS84 / UTM north and south.
    if 32601 <= epsg <= 32660 or 32701 <= epsg <= 32760:
        zone, south = analysis_grid.utm_zone_from_epsg(epsg)
        return {"kind": "utm", "zone": zone, "south": south, "epsg": epsg}
    # NAD83 / UTM north.
    if 26901 <= epsg <= 26923:
        return {"kind": "utm", "zone": epsg - 26900, "south": False,
                "epsg": epsg}
    return {"kind": "other", "epsg": epsg}


def _to_lonlat(x, y, src):
    """Convert source coordinates to longitude / latitude degrees.

    Parameters
    ----------
    x, y : numpy.ndarray
        Coordinates in the source CRS.
    src : dict
        Source CRS (see :func:`crs_from_prj`).

    Returns
    -------
    tuple of numpy.ndarray or None
        ``(lon, lat)``, or None if the built-in projections do not cover
        ``src``.
    """
    # Already degrees.
    if src["kind"] == "geographic":
        return x, y
    # Inverse spherical Mercator.
    if src["kind"] == "web_mercator":
        lon = np.degrees(x / WEB_MERCATOR_R)
        lat = np.degrees(np.arctan(np.sinh(y / WEB_MERCATOR_R)))
        return lon, lat
    # Inverse Kruger series.
    if src["kind"] == "utm":
        lat, lon = analysis_grid.utm_to_latlon(x, y, src["zone"], src["south"])
        return lon, lat
    return None


def transform_to_grid_crs(xy, src, grid_epsg):
    """Transform ``(n, 2)`` coordinates from a shapefile CRS to the grid.

    Parameters
    ----------
    xy : numpy.ndarray, shape (n, 2)
        Source coordinates.
    src : dict
        Source CRS (see :func:`crs_from_prj` / :func:`crs_from_epsg`).
    grid_epsg : int
        EPSG code of the flood maps (WGS84 / UTM for Capella products).

    Returns
    -------
    numpy.ndarray, shape (n, 2)
        Grid coordinates in meters.

    Raises
    ------
    ValueError
        If the transformation needs pyproj and it is not installed.
    """
    # Source x and y as float64 columns.
    x = np.asarray(xy, np.float64)[:, 0]
    y = np.asarray(xy, np.float64)[:, 1]
    # Same CRS: nothing to do.
    if src.get("epsg") is not None and src["epsg"] == grid_epsg:
        return np.column_stack([x, y])
    # The built-in path needs a WGS84 / UTM target grid.
    try:
        zone, south = analysis_grid.utm_zone_from_epsg(grid_epsg)
    except ValueError:
        zone = None
    # Same UTM zone (WGS84 or NAD83): identity within ~1 m.
    same_zone = (zone is not None and src["kind"] == "utm"
                 and src["zone"] == zone and src["south"] == south)
    if same_zone:
        return np.column_stack([x, y])
    # Go through geographic coordinates with the built-in projections.
    ll = _to_lonlat(x, y, src) if zone is not None else None
    if ll is not None:
        e, n = analysis_grid.latlon_to_utm(ll[1], ll[0], zone, south)
        return np.column_stack([e, n])
    # Everything else needs PROJ.
    if pyproj is None:
        raise ValueError(
            f"cannot transform from this CRS ({src['kind']}) to "
            f"EPSG:{grid_epsg} without pyproj: pip install pyproj, or "
            "reproject the shapefile to WGS84 (EPSG:4326) in a GIS")
    # Source CRS from its EPSG code or its WKT text.
    if src.get("epsg"):
        source = pyproj.CRS.from_epsg(src["epsg"])
    else:
        source = pyproj.CRS.from_wkt(src["wkt"])
    # always_xy keeps (x, y) = (lon, lat) order.
    tr = pyproj.Transformer.from_crs(source, pyproj.CRS.from_epsg(grid_epsg),
                                     always_xy=True)
    e, n = tr.transform(x, y)
    return np.column_stack([e, n])


def map_to_pixel(xy, transform):
    """Convert grid coordinates to fractional pixel positions.

    Parameters
    ----------
    xy : numpy.ndarray, shape (n, 2)
        Map coordinates in the grid CRS.
    transform : tuple of float
        North-up geotransform.

    Returns
    -------
    numpy.ndarray, shape (n, 2)
        ``(col, row)``; integer values are pixel corners, so the center of
        pixel (0, 0) is (0.5, 0.5).
    """
    # Grid origin and pixel size.
    x0, dx, _, y0, _, dy = transform
    return np.column_stack([(xy[:, 0] - x0) / dx, (xy[:, 1] - y0) / dy])


def fill_polygon(rings, shape):
    """Fill one polygon at pixel centers (vectorized even-odd scan line).

    Every edge is intersected with all the pixel-center rows it spans at
    once; crossings are sorted by row and column and paired into inside
    spans, which are painted with a running sum. The cost grows with the
    number of edge / row crossings, not with vertices x rows, so coastline
    polygons with hundreds of thousands of vertices fill in about a
    second.

    Parameters
    ----------
    rings : list of numpy.ndarray
        Rings in fractional pixel coordinates ``(col, row)``; holes and
        islands are separate rings (the even-odd rule handles them).
    shape : tuple of int
        ``(rows, cols)`` of the grid.

    Returns
    -------
    row0 : int
        First grid row of ``mask``.
    mask : numpy.ndarray of bool, shape (n, cols)
        Pixels of rows ``row0 : row0 + n`` whose centers are inside.
    """
    h, w = shape
    # Every edge as (x0, y0, x1, y1): each vertex paired with the next one
    # (np.roll wraps the last vertex back to the first).
    e = np.vstack([np.column_stack([r, np.roll(r, -1, axis=0)])
                   for r in rings if len(r) >= 2])
    # Horizontal edges never cross a scan line.
    e = e[e[:, 1] != e[:, 3]]
    if e.size == 0:
        return 0, np.zeros((0, w), bool)
    # Row extent of each edge.
    ylo = np.minimum(e[:, 1], e[:, 3])
    yhi = np.maximum(e[:, 1], e[:, 3])
    # First row whose center (r + 0.5) is >= ylo, and last row whose
    # center is < yhi (half-open, so shared vertices count once).
    first = np.maximum(np.ceil(ylo - 0.5), 0).astype(np.int64)
    last = np.minimum(np.ceil(yhi - 0.5) - 1, h - 1).astype(np.int64)
    # Number of rows each edge crosses.
    n = np.maximum(last - first + 1, 0)
    if n.sum() == 0:
        return 0, np.zeros((0, w), bool)
    # One entry per (edge, row) crossing: which edge, and which row.
    idx = np.repeat(np.arange(len(e)), n)
    offset_in_edge = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    rows = first[idx] + offset_in_edge
    # x position of every crossing (linear interpolation along the edge).
    x0, y0, x1, y1 = (e[idx, i] for i in range(4))
    xs = x0 + (rows + 0.5 - y0) * (x1 - x0) / (y1 - y0)
    # Sort crossings by row, then by column.
    order = np.lexsort((xs, rows))
    rows, xs = rows[order], xs[order]
    # Even-odd rule: every row has an even number of crossings; pairs
    # (1st, 2nd), (3rd, 4th), ... delimit inside spans.
    r_a, a, b = rows[0::2], xs[0::2], xs[1::2]
    # First pixel center >= a, and first pixel center >= b (exclusive).
    c0 = np.clip(np.ceil(a - 0.5), 0, w).astype(np.int64)
    c1 = np.clip(np.ceil(b - 0.5), 0, w).astype(np.int64)
    # Drop spans that contain no pixel center.
    keep = c1 > c0
    r_a, c0, c1 = r_a[keep], c0[keep], c1[keep]
    if r_a.size == 0:
        return 0, np.zeros((0, w), bool)
    # Only rows that are actually painted are stored.
    row0 = int(r_a.min())
    # Mark span starts with +1 and ends with -1, then a running sum along
    # each row is 1 inside a span and 0 outside (spans are disjoint).
    diff = np.zeros((int(r_a.max()) - row0 + 1, w + 1), np.int8)
    np.add.at(diff, (r_a - row0, c0), 1)
    np.add.at(diff, (r_a - row0, c1), -1)
    return row0, np.cumsum(diff[:, :w], axis=1, dtype=np.int8) > 0


def _filled_pixels(rings, shape):
    """Return the pixels inside rings given in fractional pixel coords.

    Parameters
    ----------
    rings : list of numpy.ndarray
        Rings as ``(col, row)`` arrays.
    shape : tuple of int
        ``(rows, cols)`` of the grid.

    Returns
    -------
    rows : numpy.ndarray of int
        Row index of each filled pixel.
    cols : numpy.ndarray of int
        Column index of each filled pixel.
    """
    # Filled rows starting at row0.
    row0, mask = fill_polygon(rings, shape)
    rows, cols = np.nonzero(mask)
    # Shift back to grid rows.
    return rows + row0, cols


def burn_polygons(features, transform, shape, out=None):
    """Fill polygons (in grid coordinates) at pixel centers.

    Parameters
    ----------
    features : list of list of numpy.ndarray
        Polygons as lists of rings in grid-CRS coordinates (meters).
    transform : tuple of float
        North-up GDAL geotransform of the grid.
    shape : tuple of int
        ``(rows, cols)``.
    out : numpy.ndarray of bool, optional
        Mask to add to (modified in place).

    Returns
    -------
    numpy.ndarray of bool
        Pixels inside any polygon (polygons are combined with OR, holes of
        each polygon are respected).
    """
    # Start from an empty mask unless one is given.
    out = np.zeros(shape, bool) if out is None else out
    # One polygon at a time, so overlapping polygons add up instead of
    # canceling under the even-odd rule.
    for rings in features:
        pixel_rings = [map_to_pixel(np.asarray(r, np.float64), transform)
                       for r in rings]
        row0, mask = fill_polygon(pixel_rings, shape)
        out[row0:row0 + mask.shape[0]] |= mask
    return out


def burn_lines(features, transform, shape, out=None):
    """Mark the pixels touched by polylines (in grid coordinates).

    Each segment is sampled every half pixel, so the burned line is
    4-connected and cannot be crossed by a 4-connected region labeling
    (see :func:`capella_flood.core.permanent_water.water_from_vectors`).

    Parameters
    ----------
    features : list of list of numpy.ndarray
        Polylines as lists of parts in grid-CRS coordinates.
    transform : tuple of float
        North-up geotransform.
    shape : tuple of int
        ``(rows, cols)``.
    out : numpy.ndarray of bool, optional
        Mask to add to (modified in place).

    Returns
    -------
    numpy.ndarray of bool
        Line pixels.
    """
    out = np.zeros(shape, bool) if out is None else out
    h, w = shape
    for parts in features:
        for part in parts:
            # Vertices as (col, row) pixel positions.
            p = map_to_pixel(np.asarray(part, np.float64), transform)
            if len(p) < 2:
                continue
            # Segment vectors between consecutive vertices.
            seg = np.diff(p, axis=0)
            # Samples per segment: two per pixel of its longest axis.
            n = np.maximum(np.ceil(np.abs(seg).max(axis=1) * 2),
                           1).astype(np.int64)
            # Which segment every sample belongs to, and its fractional
            # position t in [0, 1) along that segment.
            idx = np.repeat(np.arange(len(seg)), n)
            t = ((np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
                 / n[idx])
            # Sample positions, plus the final vertex.
            pts = np.vstack([p[:-1][idx] + seg[idx] * t[:, None], p[-1:]])
            # Pixel containing each sample.
            c = np.floor(pts[:, 0]).astype(np.int64)
            r = np.floor(pts[:, 1]).astype(np.int64)
            # A diagonal step between samples would leave a gap that a
            # 4-connected region could slip through: add a corner pixel.
            c_prev, r_prev = np.r_[c[:1], c[:-1]], np.r_[r[:1], r[:-1]]
            diag = (c != c_prev) & (r != r_prev)
            c, r = np.r_[c, c[diag]], np.r_[r, r_prev[diag]]
            # Keep pixels inside the grid.
            ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
            out[r[ok], c[ok]] = True
    return out


def _pixels_containing_points(points, shape):
    """Return the grid pixels that contain fractional (col, row) points.

    Parameters
    ----------
    points : numpy.ndarray, shape (n, 2)
        ``(col, row)`` positions.
    shape : tuple of int
        ``(rows, cols)`` of the grid.

    Returns
    -------
    rows : numpy.ndarray of int
        Row index of each pixel inside the grid.
    cols : numpy.ndarray of int
        Column index of each pixel inside the grid.
    """
    # Containing pixel of each point.
    c = np.floor(points[:, 0]).astype(int)
    r = np.floor(points[:, 1]).astype(int)
    # Drop points outside the grid.
    ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])
    return r[ok], c[ok]


def _disc_pixels(point, radius_px, shape):
    """Return pixels whose centers lie within a radius of a point.

    Parameters
    ----------
    point : sequence of float
        ``(col, row)`` center in fractional pixel coordinates.
    radius_px : float
        Radius in pixels.
    shape : tuple of int
        ``(rows, cols)`` of the grid.

    Returns
    -------
    rows : numpy.ndarray of int
        Row index of each disc pixel.
    cols : numpy.ndarray of int
        Column index of each disc pixel. At least the pixel containing
        the point is returned (if it is on the grid).
    """
    cx, cy = point
    # Bounding square of the disc, clipped to the grid.
    r0 = max(0, math.floor(cy - radius_px))
    r1 = min(shape[0], math.ceil(cy + radius_px) + 1)
    c0 = max(0, math.floor(cx - radius_px))
    c1 = min(shape[1], math.ceil(cx + radius_px) + 1)
    # Candidate pixels and whether their centers lie within the radius.
    rr, cc = np.mgrid[r0:r1, c0:c1]
    inside = (cc + 0.5 - cx) ** 2 + (rr + 0.5 - cy) ** 2 <= radius_px ** 2
    rows, cols = rr[inside], cc[inside]
    # A tiny radius catches no center: keep the containing pixel.
    if rows.size == 0:
        return _pixels_containing_points(np.array([point]), shape)
    return rows, cols


def rasterize_layer(layer, transform, shape, grid_epsg, point_buffer_m=10.0):
    """Burn every feature of a layer onto a north-up grid.

    Parameters
    ----------
    layer : Layer
        Features and CRS (from :func:`read_shapefile`).
    transform : tuple of float
        GDAL geotransform of the grid (north-up).
    shape : tuple of int
        ``(rows, cols)`` of the grid.
    grid_epsg : int
        EPSG code of the grid.
    point_buffer_m : float, default 10.0
        Radius of the disc burned for each point feature.

    Returns
    -------
    feature_ids : numpy.ndarray of int
        Feature index of every burned pixel (a pixel appears once per
        feature that covers it).
    flat_index : numpy.ndarray of int
        Flat (row-major) pixel index of every burned pixel.
    info : dict
        ``n_features``, ``n_outside`` (features with no pixel on the grid)
        and ``n_tiny`` (polygons burned at their vertices because they
        contain no pixel center).

    Raises
    ------
    ValueError
        If the grid is rotated or the layer holds lines.
    """
    # Rotated grids are never produced by this package.
    north_up = transform[2] == 0 and transform[4] == 0 and transform[5] < 0
    if not north_up:
        raise ValueError("rasterize_layer needs a north-up grid")
    # Point disc radius in pixels.
    radius_px = point_buffer_m / abs(transform[1])
    # Burned pixels per feature, collected as lists of arrays.
    fids, idx = [], []
    # Diagnostics.
    n_outside = n_tiny = 0
    for i, feat in enumerate(layer.features):
        if layer.kind == "line":
            raise ValueError(f"{layer.path}: line features cannot be "
                             "scored; buffer them into polygons first")
        if layer.kind == "polygon":
            # Rings in fractional pixel coordinates.
            rings = [map_to_pixel(
                transform_to_grid_crs(r, layer.crs, grid_epsg), transform)
                for r in feat]
            if not rings:
                n_outside += 1
                continue
            # Pixel centers inside the polygon.
            rows, cols = _filled_pixels(rings, shape)
            # Narrower than a pixel: keep the pixels under its vertices.
            if rows.size == 0:
                rows, cols = _pixels_containing_points(np.vstack(rings),
                                                       shape)
                n_tiny += int(rows.size > 0)
        else:
            # Points (one or several per record), each burned as a disc.
            pts = map_to_pixel(
                transform_to_grid_crs(feat, layer.crs, grid_epsg), transform)
            parts = [_disc_pixels(p, radius_px, shape) for p in pts]
            rows = np.concatenate([p[0] for p in parts])
            cols = np.concatenate([p[1] for p in parts])
        # Flat indices, each pixel once per feature.
        flat = np.unique(rows * shape[1] + cols)
        # Entirely outside the grid.
        if flat.size == 0:
            n_outside += 1
            continue
        fids.append(np.full(flat.size, i))
        idx.append(flat)
    info = dict(n_features=len(layer.features), n_outside=n_outside,
                n_tiny=n_tiny)
    # No feature touched the grid.
    if not idx:
        return np.empty(0, int), np.empty(0, int), info
    return np.concatenate(fids), np.concatenate(idx), info


def epsg_of_grid(crs):
    """Return the EPSG code of a flood-map grid, which must have one.

    Parameters
    ----------
    crs : object
        Raster CRS (TiffCRS or rasterio).

    Returns
    -------
    int
        EPSG code.

    Raises
    ------
    ValueError
        If the CRS has no EPSG code.
    """
    # Declared EPSG code, if any.
    epsg = geotiff_io.epsg_from_crs(crs)
    if epsg is None:
        raise ValueError("the flood maps have no EPSG code; cannot place "
                         "the shapefiles on them")
    return int(epsg)
