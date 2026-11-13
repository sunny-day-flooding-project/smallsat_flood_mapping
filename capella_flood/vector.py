"""Shapefile polygons, lines and points on the analysis grid.

Used by :mod:`capella_flood.overlap` to compare swept flood maps with field
observations (e.g. reported road or yard flooding), and by
:mod:`capella_flood.water` for vector water masks and coastlines.

* :func:`read_shapefile`: pure-Python reader for ESRI shapefiles (polygon,
  polyline, multipoint and point types, with or without Z / M values).
  Attributes in the ``.dbf`` are not needed and are not read.
* :func:`read_prj` / :func:`to_grid_crs`: coordinate transformation from the
  shapefile's CRS (``.prj``) to the map grid. WGS84 / NAD83 geographic, Web
  Mercator (EPSG:3857, the ArcGIS Online default) and WGS84 / NAD83 UTM are
  handled with the projection code in :mod:`capella_flood.grid`; any other
  CRS (e.g. a State Plane system) needs ``pyproj``.
* :func:`fill_polygon` / :func:`burn_polygons`: fast, vectorized even-odd
  scan-line fill at pixel centres (handles polygons with hundreds of
  thousands of vertices, such as a coastline-scale water body).
* :func:`burn_lines`: pixels touched by polylines (e.g. a coastline).
* :func:`rasterize`: burns each feature onto the grid at pixel centres
  (even-odd rule, so holes are respected). Features too small to contain a
  pixel centre burn the pixels under their vertices, so no observation is
  lost on a coarse grid. Points are burned as discs of ``point_buffer_m``.

NAD83 is treated as WGS84 (difference of about 1 m in the conterminous US),
as elsewhere in this package.
"""

from __future__ import annotations  # postpone annotation evaluation

import math  # floor / ceil
import re  # WKT parsing
import struct  # binary shapefile records
from dataclasses import dataclass, field  # feature container
from pathlib import Path  # filesystem paths

import numpy as np  # array maths

from . import grid, raster  # projection maths, CRS helpers

try:  # pyproj is optional (needed only for CRSs the built-in code does not know)
    import pyproj  # PROJ bindings
except ImportError:  # pragma: no cover - depends on the environment
    pyproj = None

POLYGON_TYPES = (5, 15, 25)  # Polygon, PolygonZ, PolygonM
LINE_TYPES = (3, 13, 23)  # PolyLine, PolyLineZ, PolyLineM
POINT_TYPES = (1, 11, 21)  # Point, PointZ, PointM
MULTIPOINT_TYPES = (8, 18, 28)  # MultiPoint, MultiPointZ, MultiPointM
WEB_MERCATOR_R = 6378137.0  # sphere radius of Web Mercator (m)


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
        list of parts (``(n, 2)`` arrays); points: ``(n, 2)`` arrays of x, y.
        One entry per record.
    crs : dict
        Parsed ``.prj`` (see :func:`read_prj`).
    """

    name: str  # layer name
    path: str  # source file
    kind: str  # polygon | line | point
    features: list = field(default_factory=list)  # one entry per record
    crs: dict = field(default_factory=dict)  # source CRS


def find_shapefile(path):
    """Return the ``.shp`` file for a path that is a ``.shp`` file or a folder containing exactly one."""
    p = Path(path).expanduser()  # user path
    if p.is_dir():  # e.g. data/road_flooding
        shps = sorted(p.glob("*.shp"))  # candidate files
        if len(shps) != 1:  # ambiguous or empty
            raise ValueError(f"{p}: expected exactly one .shp file in the folder, found {len(shps)}")
        return shps[0]
    if p.suffix.lower() != ".shp":  # accept "Road_Flooding" without the extension
        p = p.with_suffix(".shp")
    if not p.exists():  # fail with the resolved path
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

    References
    ----------
    .. [1] ESRI (1998). ESRI Shapefile Technical Description. White paper, Environmental
           Systems Research Institute, Redlands, CA
    """
    shp = find_shapefile(path)  # resolve folder / extension
    buf = shp.read_bytes()  # shapefiles are small; read at once
    if len(buf) < 100 or struct.unpack(">i", buf[:4])[0] != 9994:  # file code
        raise ValueError(f"{shp}: not an ESRI shapefile")
    shape_type = struct.unpack("<i", buf[32:36])[0]  # layer geometry type
    if shape_type in POLYGON_TYPES:
        kind = "polygon"
    elif shape_type in LINE_TYPES:
        kind = "line"
    elif shape_type in POINT_TYPES + MULTIPOINT_TYPES:
        kind = "point"
    else:  # multipatches are not supported
        raise ValueError(f"{shp}: shape type {shape_type} is not supported; use polygons, lines or points")
    features = []  # one entry per record
    pos = 100  # first record header
    while pos + 8 <= len(buf):  # record header: number, content length (16-bit words), big-endian
        length = struct.unpack(">i", buf[pos + 4:pos + 8])[0] * 2  # content bytes
        rec = buf[pos + 8:pos + 8 + length]  # record content
        pos += 8 + length  # next record
        rtype = struct.unpack("<i", rec[:4])[0]  # record shape type
        if rtype == 0:  # null shape: no geometry
            continue
        if rtype in POINT_TYPES:  # x, y (then optional z / m)
            features.append(np.array([struct.unpack("<2d", rec[4:20])]))
        elif rtype in MULTIPOINT_TYPES:  # bbox, count, points
            n = struct.unpack("<i", rec[36:40])[0]  # number of points
            features.append(np.frombuffer(rec, "<f8", 2 * n, 40).reshape(n, 2).copy())
        else:  # polygon / polyline: bbox, parts, points, part starts, xy (then optional z / m arrays)
            n_parts, n_pts = struct.unpack("<2i", rec[36:44])  # part and vertex counts
            starts = list(struct.unpack(f"<{n_parts}i", rec[44:44 + 4 * n_parts])) + [n_pts]  # part offsets
            xy = np.frombuffer(rec, "<f8", 2 * n_pts, 44 + 4 * n_parts).reshape(n_pts, 2)  # vertices
            min_pts = 2 if kind == "line" else 3  # a ring needs three vertices, a line two
            features.append([xy[a:b].copy() for a, b in zip(starts[:-1], starts[1:]) if b - a >= min_pts])
    prj = shp.with_suffix(".prj")  # coordinate system definition
    crs = read_prj(prj.read_text(errors="replace")) if prj.exists() else {"kind": "unknown", "wkt": None}
    return Layer(name or shp.stem, str(shp), kind, features, crs)


def read_prj(wkt):
    """Identify the coordinate system of a ``.prj`` (ESRI WKT) string.

    Returns
    -------
    dict
        ``kind`` is ``"geographic"``, ``"web_mercator"``, ``"utm"`` (with
        ``zone`` and ``south``) or ``"other"``; ``wkt`` holds the text.
    """
    text = wkt.strip()  # WKT text
    up = text.upper()  # case-insensitive matching
    if not up.startswith("PROJCS") and not up.startswith("PROJCRS"):  # GEOGCS only: lat / lon degrees
        return {"kind": "geographic", "wkt": text}
    if any(s in up for s in ("MERCATOR_AUXILIARY_SPHERE", "PSEUDO-MERCATOR", "PSEUDO_MERCATOR",
                             "POPULAR VISUALISATION", "WEB_MERCATOR", "WEB MERCATOR")):  # EPSG:3857 family
        return {"kind": "web_mercator", "wkt": text}
    m = re.search(r"UTM[ _]ZONE[ _](\d{1,2})([NS])", up)  # e.g. WGS_1984_UTM_Zone_18N, NAD83 / UTM zone 18N
    unit_m = re.search(r'UNIT\["(METER|METRE)"', up.split("PROJECTION")[-1]) is not None  # projected unit
    if m and unit_m and ("WGS" in up or "NAD" in up or "NORTH_AMERICAN" in up):  # WGS84 / NAD83 UTM in metres
        return {"kind": "utm", "zone": int(m.group(1)), "south": m.group(2) == "S", "wkt": text}
    return {"kind": "other", "wkt": text}


def crs_from_epsg(epsg):
    """CRS dict (as :func:`read_prj`) for an EPSG code, used to override a missing or wrong ``.prj``."""
    epsg = int(epsg)  # EPSG code
    if epsg in (4326, 4269, 4258, 4283):  # WGS84, NAD83, ETRS89, GDA94 geographic
        return {"kind": "geographic", "epsg": epsg}
    if epsg in (3857, 900913, 102100):  # Web Mercator aliases
        return {"kind": "web_mercator", "epsg": epsg}
    if 32601 <= epsg <= 32660 or 32701 <= epsg <= 32760:  # WGS84 / UTM
        zone, south = grid.utm_zone_from_epsg(epsg)
        return {"kind": "utm", "zone": zone, "south": south, "epsg": epsg}
    if 26901 <= epsg <= 26923:  # NAD83 / UTM north
        return {"kind": "utm", "zone": epsg - 26900, "south": False, "epsg": epsg}
    return {"kind": "other", "epsg": epsg}


def _lonlat(x, y, src):
    """Source coordinates to (lon, lat) degrees with the built-in projections, or None if unsupported."""
    if src["kind"] == "geographic":  # already degrees
        return x, y
    if src["kind"] == "web_mercator":  # spherical Mercator inverse
        return np.degrees(x / WEB_MERCATOR_R), np.degrees(np.arctan(np.sinh(y / WEB_MERCATOR_R)))
    if src["kind"] == "utm":  # Kruger series inverse
        lat, lon = grid.utm_inverse(x, y, src["zone"], src["south"])
        return lon, lat
    return None


def to_grid_crs(xy, src, grid_epsg):
    """Transform ``(n, 2)`` coordinates from a shapefile CRS to the grid CRS.

    Parameters
    ----------
    xy : numpy.ndarray, shape (n, 2)
        Source coordinates.
    src : dict
        Source CRS (see :func:`read_prj` / :func:`crs_from_epsg`).
    grid_epsg : int
        EPSG code of the flood maps (WGS84 / UTM for Capella products).

    Returns
    -------
    numpy.ndarray, shape (n, 2)
        Grid coordinates in metres.
    """
    x, y = np.asarray(xy, np.float64)[:, 0], np.asarray(xy, np.float64)[:, 1]  # source coordinates
    if src.get("epsg") is not None and src["epsg"] == grid_epsg:  # same CRS: nothing to do
        return np.column_stack([x, y])
    try:  # built-in path: target must be WGS84 / UTM
        zone, south = grid.utm_zone_from_epsg(grid_epsg)
    except ValueError:
        zone = None
    if (zone is not None and src["kind"] == "utm" and src["zone"] == zone
            and src["south"] == south):  # same zone (WGS84 or NAD83): identity within ~1 m
        return np.column_stack([x, y])
    ll = _lonlat(x, y, src) if zone is not None else None  # geographic intermediate
    if ll is not None:  # built-in projection
        e, n = grid.utm_forward(ll[1], ll[0], zone, south)
        return np.column_stack([e, n])
    if pyproj is None:  # cannot transform without PROJ
        raise ValueError(f"cannot transform from this CRS ({src['kind']}) to EPSG:{grid_epsg} without pyproj: "
                         "pip install pyproj, or reproject the shapefile to WGS84 (EPSG:4326) in a GIS")
    source = pyproj.CRS.from_epsg(src["epsg"]) if src.get("epsg") else pyproj.CRS.from_wkt(src["wkt"])  # source CRS
    tr = pyproj.Transformer.from_crs(source, pyproj.CRS.from_epsg(grid_epsg), always_xy=True)  # x/y order
    e, n = tr.transform(x, y)
    return np.column_stack([e, n])


def _to_pixels(xy, transform):
    """Grid coordinates to fractional (col, row) on a north-up grid."""
    x0, dx, _, y0, _, dy = transform  # north-up transform
    return np.column_stack([(xy[:, 0] - x0) / dx, (xy[:, 1] - y0) / dy])


def fill_polygon(rings, shape):
    """Even-odd fill of one polygon at pixel centres (vectorized scan-line algorithm).

    Every edge is intersected with all the pixel-centre rows it spans at
    once; crossings are sorted by row and column and paired into inside
    spans, which are painted with a running sum. The cost grows with the
    number of edge / row crossings, not with vertices x rows, so coastline
    polygons with hundreds of thousands of vertices fill in about a second.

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
        Pixels of rows ``row0 : row0 + n`` whose centres are inside.
    """
    h, w = shape  # grid size
    e = np.vstack([np.column_stack([r, np.roll(r, -1, axis=0)]) for r in rings if len(r) >= 2])  # x0 y0 x1 y1
    e = e[e[:, 1] != e[:, 3]]  # horizontal edges never cross a scan line
    if e.size == 0:
        return 0, np.zeros((0, w), bool)
    ylo, yhi = np.minimum(e[:, 1], e[:, 3]), np.maximum(e[:, 1], e[:, 3])  # edge row extent
    first = np.maximum(np.ceil(ylo - 0.5), 0).astype(np.int64)  # first row centre r + 0.5 >= ylo
    last = np.minimum(np.ceil(yhi - 0.5) - 1, h - 1).astype(np.int64)  # last row centre < yhi (half-open)
    n = np.maximum(last - first + 1, 0)  # rows crossed by each edge
    if n.sum() == 0:
        return 0, np.zeros((0, w), bool)
    idx = np.repeat(np.arange(len(e)), n)  # edge of every crossing
    rows = first[idx] + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))  # row of every crossing
    x0, y0, x1, y1 = (e[idx, i] for i in range(4))
    xs = x0 + (rows + 0.5 - y0) * (x1 - x0) / (y1 - y0)  # crossing positions
    order = np.lexsort((xs, rows))  # by row, then column
    rows, xs = rows[order], xs[order]
    r_a, a, b = rows[0::2], xs[0::2], xs[1::2]  # inside spans (even-odd; every row has an even count)
    c0 = np.clip(np.ceil(a - 0.5), 0, w).astype(np.int64)  # first centre >= a
    c1 = np.clip(np.ceil(b - 0.5), 0, w).astype(np.int64)  # first centre >= b (exclusive end)
    keep = c1 > c0
    r_a, c0, c1 = r_a[keep], c0[keep], c1[keep]
    if r_a.size == 0:
        return 0, np.zeros((0, w), bool)
    row0 = int(r_a.min())  # rows actually painted
    diff = np.zeros((int(r_a.max()) - row0 + 1, w + 1), np.int8)  # span starts / ends
    np.add.at(diff, (r_a - row0, c0), 1)
    np.add.at(diff, (r_a - row0, c1), -1)
    return row0, np.cumsum(diff[:, :w], axis=1, dtype=np.int8) > 0  # spans are disjoint: values 0 / 1


def _fill_rings(rings, shape):
    """Even-odd fill of rings in fractional pixel coordinates; returns (rows, cols) of burned pixels."""
    row0, mask = fill_polygon(rings, shape)  # filled rows
    rows, cols = np.nonzero(mask)
    return rows + row0, cols


def burn_polygons(features, transform, shape, out=None):
    """Union of polygons (in grid coordinates) filled at pixel centres.

    Parameters
    ----------
    features : list of list of numpy.ndarray
        Polygons as lists of rings in grid-CRS coordinates (metres).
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
    out = np.zeros(shape, bool) if out is None else out  # result
    for rings in features:  # one polygon at a time, so overlapping polygons add up instead of cancelling
        row0, mask = fill_polygon([_to_pixels(np.asarray(r, np.float64), transform) for r in rings], shape)
        out[row0:row0 + mask.shape[0]] |= mask
    return out


def burn_lines(features, transform, shape, out=None):
    """Pixels touched by polylines (in grid coordinates).

    Each segment is sampled every half pixel, so the burned line is
    4-connected and cannot be crossed by a 4-connected region labelling
    (see :func:`capella_flood.water.vector_water`).

    Returns
    -------
    numpy.ndarray of bool
        Line pixels.
    """
    out = np.zeros(shape, bool) if out is None else out  # result
    h, w = shape
    for parts in features:
        for part in parts:
            p = _to_pixels(np.asarray(part, np.float64), transform)  # (col, row)
            if len(p) < 2:
                continue
            seg = np.diff(p, axis=0)  # segment vectors
            n = np.maximum(np.ceil(np.abs(seg).max(axis=1) * 2), 1).astype(np.int64)  # samples per segment
            idx = np.repeat(np.arange(len(seg)), n)
            t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / n[idx]  # position along the segment
            pts = np.vstack([p[:-1][idx] + seg[idx] * t[:, None], p[-1:]])  # samples incl. the end point
            c, r = np.floor(pts[:, 0]).astype(np.int64), np.floor(pts[:, 1]).astype(np.int64)  # pixels
            # a diagonal step between samples would leave a gap for 4-connected regions: add the corner pixel
            c_prev, r_prev = np.r_[c[:1], c[:-1]], np.r_[r[:1], r[:-1]]
            diag = (c != c_prev) & (r != r_prev)
            c, r = np.r_[c, c[diag]], np.r_[r, r_prev[diag]]
            ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
            out[r[ok], c[ok]] = True
    return out


def _vertex_pixels(points, shape):
    """Pixels containing the given fractional (col, row) points, inside the grid."""
    c, r = np.floor(points[:, 0]).astype(int), np.floor(points[:, 1]).astype(int)  # containing pixel
    ok = (r >= 0) & (r < shape[0]) & (c >= 0) & (c < shape[1])  # inside the grid
    return r[ok], c[ok]


def _disc(point, radius_px, shape):
    """Pixels whose centres lie within ``radius_px`` of a fractional (col, row) point (at least its own pixel)."""
    cx, cy = point  # centre
    r0, r1 = max(0, math.floor(cy - radius_px)), min(shape[0], math.ceil(cy + radius_px) + 1)  # row range
    c0, c1 = max(0, math.floor(cx - radius_px)), min(shape[1], math.ceil(cx + radius_px) + 1)  # col range
    rr, cc = np.mgrid[r0:r1, c0:c1]  # candidate pixels
    inside = (cc + 0.5 - cx) ** 2 + (rr + 0.5 - cy) ** 2 <= radius_px ** 2  # centre within the radius
    rows, cols = rr[inside], cc[inside]
    if rows.size == 0:  # tiny radius: keep the containing pixel
        return _vertex_pixels(np.array([point]), shape)
    return rows, cols


def rasterize(layer, transform, shape, grid_epsg, point_buffer_m=10.0):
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
        contain no pixel centre).
    """
    if not (transform[2] == 0 and transform[4] == 0 and transform[5] < 0):  # rotated grids are not produced here
        raise ValueError("rasterize needs a north-up grid")
    radius_px = point_buffer_m / abs(transform[1])  # point disc radius in pixels
    fids, idx = [], []  # burned pixels per feature
    n_outside = n_tiny = 0  # diagnostics
    for i, feat in enumerate(layer.features):
        if layer.kind == "line":
            raise ValueError(f"{layer.path}: line features cannot be scored; buffer them into polygons first")
        if layer.kind == "polygon":
            rings = [_to_pixels(to_grid_crs(r, layer.crs, grid_epsg), transform) for r in feat]  # rings in pixels
            if not rings:
                n_outside += 1
                continue
            rows, cols = _fill_rings(rings, shape)  # pixel centres inside
            if rows.size == 0:  # narrower than a pixel: keep the pixels under its vertices
                rows, cols = _vertex_pixels(np.vstack(rings), shape)
                n_tiny += int(rows.size > 0)
        else:  # points (one or several per record)
            pts = _to_pixels(to_grid_crs(feat, layer.crs, grid_epsg), transform)  # points in pixels
            parts = [_disc(p, radius_px, shape) for p in pts]  # disc per point
            rows, cols = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        flat = np.unique(rows * shape[1] + cols)  # each pixel once per feature
        if flat.size == 0:  # entirely outside the grid
            n_outside += 1
            continue
        fids.append(np.full(flat.size, i))
        idx.append(flat)
    if not idx:
        return np.empty(0, int), np.empty(0, int), dict(n_features=len(layer.features), n_outside=n_outside,
                                                         n_tiny=n_tiny)
    return (np.concatenate(fids), np.concatenate(idx),
            dict(n_features=len(layer.features), n_outside=n_outside, n_tiny=n_tiny))


def grid_epsg(crs):
    """EPSG code of a raster CRS (TiffCRS or rasterio), or a ValueError if unknown."""
    epsg = raster.crs_epsg(crs)  # declared code
    if epsg is None:
        raise ValueError("the flood maps have no EPSG code; cannot place the shapefiles on them")
    return int(epsg)
