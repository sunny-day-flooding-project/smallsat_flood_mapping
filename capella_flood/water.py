"""Permanent-water mask from vector data, rasterized at the analysis-grid resolution.

Change detection maps *new* water, so water that is there in normal
conditions (the sea, sounds, rivers, ponds) is removed from the flood map.
The mask is built from vector outlines and burned at pixel centres onto the
analysis grid, so it is as sharp as the grid (no 10-30 m raster blocks), and
it never depends on optical imagery or on the SAR backscatter itself:
wind-roughened water can be as bright as land at X-band, and dark built
surfaces can look like water in optical indices.

Sources (``ancillary.water.source``)
------------------------------------
``nhd`` (default; United States)
    USGS NHDPlus High Resolution (1:24,000 or better), queried from the
    National Map ArcGIS service for the scene and cached. Kept feature types
    (``FType``): NHDArea 445 SeaOcean, 312 BayInlet, 460 StreamRiver and
    336 CanalDitch; NHDWaterbody 390 LakePond, 436 Reservoir and 493
    Estuary. Left out on purpose: 466 SwampMarsh and 364 Foreshore
    (intertidal), because marshes and tidal flats are land that can flood.
``vector``
    Your own shapefile(s) (``path``):

    * polygons are water (e.g. digitized open water, NOAA or state
      shoreline polygons);
    * with ``invert: true`` polygons are *land* and everything outside them
      is water (e.g. GSHHG land polygons, a coastline polygon);
    * polylines (e.g. a coastline such as NOAA CUSP) split the grid into
      regions; regions containing one of the ``seeds`` (``[lon, lat]``
      points in WGS84 that lie in water) are water.
``file``
    Raster mask(s) (``path``); pixels whose value is in ``classes`` (default:
    any non-zero value) are water.
``none``
    No water masking.

Several sources can be combined: ``extra`` lists further sources whose water is
added (union) to the main one, e.g. NHDPlus HR plus NOAA C-CAP 1 m water::

    water:
      source: nhd
      extra:
        - {source: file, path: data/2021_ccap_v2_water_nc_J1488422}   # tiles; 1 = water

Buffer (sweep parameter ``water_buffer_m``)
-------------------------------------------
Vector shorelines are not exactly where the water is on the day of the
scans (mapping scale, tide, erosion). ``water_buffer_m`` grows the mask by
that distance into the land (positive values) or shrinks it (negative
values). It can be swept like the other parameters and ranked with
:mod:`capella_flood.overlap`.
"""

from __future__ import annotations  # postpone annotation evaluation

import json  # service responses
import math  # windows
import logging  # progress messages
import urllib.parse  # query strings
from pathlib import Path  # filesystem paths

import numpy as np  # array maths
from scipy import ndimage  # buffers and region labels

from . import ancillary, grid, raster, vector  # downloads / mosaics, projection, CRS, rasterization

LOG = logging.getLogger(__name__)  # module logger

SOURCES = ("nhd", "vector", "file", "none")  # supported water sources
REMOVED_SOURCES = ("auto", "ccap", "naip", "jrc_gsw")  # earlier versions; explained if configured
NHD_URL = "https://hydro.nationalmap.gov/arcgis/rest/services/NHDPlus_HR/MapServer"  # USGS NHDPlus HR
NHD_LAYERS = {"area": 8, "waterbody": 9}  # NHDArea and NHDWaterbody layer ids
NHD_AREA_FTYPES = (445, 312, 460, 336)  # SeaOcean, BayInlet, StreamRiver, CanalDitch
NHD_WATERBODY_FTYPES = (390, 436, 493)  # LakePond, Reservoir, Estuary (not 466 SwampMarsh)
NONE = 255  # "no data" in sampled rasters
NHD_PAGE = 1000  # features per request
NHD_MAX_PAGES = 200  # safety limit on paging


# --------------------------------------------------------------------------
# NHDPlus HR
# --------------------------------------------------------------------------
def nhd_query_url(base, layer, bbox, epsg, ftypes, offset=0):
    """ArcGIS ``query`` request for NHD polygons of some feature types in a lon/lat box.

    Geometry is returned in the grid CRS (``outSR``), so no client-side
    projection is needed.
    """
    params = {
        "where": f"ftype IN ({','.join(str(int(f)) for f in ftypes)})",  # feature types to keep
        "geometry": ",".join(f"{v:.6f}" for v in bbox), "geometryType": "esriGeometryEnvelope",
        "inSR": 4326, "spatialRel": "esriSpatialRelIntersects",  # features touching the scene
        "outFields": "ftype", "returnGeometry": "true", "outSR": int(epsg),  # polygons in the grid CRS
        "resultOffset": int(offset), "resultRecordCount": NHD_PAGE, "orderByFields": "objectid",  # paging
        "f": "json",  # Esri JSON (rings)
    }
    return f"{base.rstrip('/')}/{layer}/query?" + urllib.parse.urlencode(params)


def nhd_polygons(cfg, transform, shape, crs, cache_dir):
    """NHDPlus HR water polygons covering the grid, in grid coordinates.

    Returns
    -------
    list of list of numpy.ndarray
        Polygons as lists of rings.

    References
    ----------
    .. [1] U.S. Geological Survey (2019). National Hydrography Dataset Plus High Resolution
           (NHDPlus HR). https://www.usgs.gov/national-hydrography/nhdplus-high-resolution
    """
    epsg = raster.crs_epsg(crs)  # grid CRS for the server-side projection
    lon0, lat0, lon1, lat1 = grid.grid_lonlat_bounds(transform, shape, epsg)  # scene in degrees
    pad = 0.002  # ~200 m margin so shorelines just outside the grid still close their polygons
    bbox = (lon0 - pad, lat0 - pad, lon1 + pad, lat1 + pad)
    base = cfg.get("url") or NHD_URL  # service (overridable)
    polys, counts = [], {}  # polygons, features per type
    for name, default in (("area", NHD_AREA_FTYPES), ("waterbody", NHD_WATERBODY_FTYPES)):
        ftypes = cfg.get(f"{name}_ftypes", default)  # configured feature types
        if not ftypes:
            continue
        for page in range(NHD_MAX_PAGES):  # follow exceededTransferLimit
            url = nhd_query_url(base, NHD_LAYERS[name], bbox, epsg, ftypes, page * NHD_PAGE)
            path = ancillary.fetch(url, cache_dir, timeout=300, label=f"NHDPlus HR {name} features (page {page + 1})",
                                   suffix=".json")
            if path is None:  # 403 / 404
                raise RuntimeError(f"NHDPlus HR service not available at {base}")
            try:
                doc = json.loads(Path(path).read_text())
            except ValueError as err:
                Path(path).unlink()  # do not cache a broken answer
                raise RuntimeError(f"NHDPlus HR returned an unreadable response: {err}") from err
            if "error" in doc:  # ArcGIS error document (HTTP 200)
                Path(path).unlink()
                raise RuntimeError(f"NHDPlus HR query failed: {doc['error']}")
            feats = doc.get("features", [])
            for f in feats:
                rings = [np.asarray(r, np.float64)[:, :2] for r in (f.get("geometry") or {}).get("rings", [])
                         if len(r) >= 3]
                if rings:
                    polys.append(rings)
                    ft = (f.get("attributes") or {}).get("ftype", (f.get("attributes") or {}).get("FType"))
                    counts[ft] = counts.get(ft, 0) + 1
            if not doc.get("exceededTransferLimit") or not feats:  # last page
                break
    LOG.info("NHDPlus HR: %d water polygon(s) (by FType: %s)", len(polys),
             ", ".join(f"{k}: {v}" for k, v in sorted(counts.items(), key=lambda kv: str(kv[0]))) or "none")
    return polys


# --------------------------------------------------------------------------
# Local vectors and rasters
# --------------------------------------------------------------------------
def _paths(cfg, source):
    """Configured ``path`` as a list."""
    p = cfg.get("path")
    if not p:
        raise ValueError(f"water.source: {source} needs water.path")
    return [p] if isinstance(p, (str, Path)) else list(p)


def vector_water(cfg, transform, shape, crs):
    """Water mask from local shapefiles (polygons, inverted polygons or coastline polylines with seeds)."""
    epsg = vector.grid_epsg(crs)  # grid CRS
    polygons, lines = [], []  # in grid coordinates
    for p in _paths(cfg, "vector"):
        ly = vector.read_shapefile(p)
        if cfg.get("epsg"):  # override a missing / wrong .prj
            ly.crs = vector.crs_from_epsg(cfg["epsg"])
        elif ly.crs["kind"] == "unknown":
            raise ValueError(f"{ly.path} has no .prj file; set water.epsg")
        if ly.kind == "point":
            raise ValueError(f"{ly.path}: point features cannot define water; use polygons or lines")
        target = polygons if ly.kind == "polygon" else lines
        target += [[vector.to_grid_crs(part, ly.crs, epsg) for part in f] for f in ly.features]
        LOG.info("water vector %s: %d %s feature(s)", Path(ly.path).name, len(ly.features), ly.kind)
    mask = vector.burn_polygons(polygons, transform, shape) if polygons else np.zeros(shape, bool)
    if polygons and cfg.get("invert", False):  # polygons are land: water is outside
        mask = ~mask
    if lines:  # coastline: regions on the water side of the lines
        mask |= _water_side(lines, cfg.get("seeds"), transform, shape, epsg)
    return mask


def _water_side(lines, seeds, transform, shape, epsg):
    """Regions separated by polylines that contain a water seed point."""
    if not seeds:
        raise ValueError("coastline polylines need water.seeds: [[lon, lat], ...] points that lie in water")
    barrier = vector.burn_lines(lines, transform, shape)  # 4-connected line pixels
    labels, n = ndimage.label(~barrier)  # 4-connected regions between the lines
    zone, south = grid.utm_zone_from_epsg(epsg)  # seeds are given in lon / lat
    lon, lat = np.asarray(seeds, np.float64).reshape(-1, 2).T
    e, nn = grid.utm_forward(lat, lon, zone, south)
    px = vector._to_pixels(np.column_stack([e, nn]), transform)  # (col, row)
    water_labels = set()
    for (c, r), (lo, la) in zip(px, zip(lon, lat)):
        r, c = int(np.floor(r)), int(np.floor(c))
        if not (0 <= r < shape[0] and 0 <= c < shape[1]):
            LOG.warning("water seed (%.5f, %.5f) is outside the grid; ignored", lo, la)
            continue
        if labels[r, c] == 0:
            LOG.warning("water seed (%.5f, %.5f) lies on a coastline pixel; move it into open water", lo, la)
            continue
        water_labels.add(int(labels[r, c]))
    if not water_labels:
        raise ValueError("none of the water.seeds falls inside the grid")
    mask = np.isin(labels, list(water_labels))
    share = mask.mean()
    if share > 0.95:  # the line does not separate anything: probably a gap in the coastline
        LOG.warning("%.0f%% of the grid is on the water side of the coastline; the line may have a gap "
                    "or not reach the grid edges", 100 * share)
    return mask | (barrier & ndimage.binary_dilation(mask))  # the shoreline pixels next to water are water


def _tif_list(path):
    """A raster file, or every .tif in a folder (tiles)."""
    p = Path(path)
    tifs = sorted(p.glob("*.tif")) if p.is_dir() else [p]
    if not tifs:
        raise FileNotFoundError(f"no .tif files in {p}")
    return tifs


def _to_source(x, y, grid_epsg, src):
    """Grid coordinates to a source CRS (built-in UTM -> UTM; pyproj otherwise)."""
    zone, south = grid.utm_zone_from_epsg(grid_epsg)
    if src["kind"] == "utm":
        lat, lon = grid.utm_inverse(x, y, zone, south)
        return grid.utm_forward(lat, lon, src["zone"], src["south"])
    if src["kind"] == "geographic":
        lat, lon = grid.utm_inverse(x, y, zone, south)
        return lon, lat
    if vector.pyproj is None:
        raise ValueError("this raster CRS needs pyproj")
    tr = vector.pyproj.Transformer.from_crs(grid_epsg, src["epsg"], always_xy=True)
    return tr.transform(x, y)


def sample_rasters(layers, transform, shape, grid_epsg, chunk_rows=256):
    """Nearest-neighbour samples of several (tiled) rasters at the grid pixel centres.

    Parameters
    ----------
    layers : dict
        Name -> list of raster tiles (same CRS within a layer).
    transform, shape : tuple
        North-up analysis grid (or a window of it).
    grid_epsg : int
        Grid CRS (WGS84 / UTM).

    Returns
    -------
    dict
        Name -> uint8 array (:data:`NONE` where no tile has data).

    Notes
    -----
    Only the window of each tile that covers the grid is read, so multi-gigabyte
    tiles are fine. NAD83 is treated as WGS84 (about 1 m).
    """
    x0, dx, _, y0, _, dy = transform
    h, w = shape
    out = {name: np.full(shape, NONE, np.uint8) for name in layers}
    sources = {}  # name -> [(window data, window transform, source CRS)]
    edge = np.linspace(0, 1, 64)
    ex = np.concatenate([x0 + edge * w * dx, np.full(64, x0 + w * dx), x0 + edge * w * dx, np.full(64, x0)])
    ey = np.concatenate([np.full(64, y0), y0 + edge * h * dy, np.full(64, y0 + h * dy), y0 + edge * h * dy])
    for name, tiles in layers.items():
        sources[name] = []
        for t in tiles:
            hd = raster.read_header(t)
            src = vector.crs_from_epsg(raster.crs_epsg(hd.crs))
            sx, sy = _to_source(ex, ey, grid_epsg, src)  # grid outline in the tile CRS
            tx0, tdx, _, ty0, _, tdy = hd.transform
            c0, c1 = math.floor((np.min(sx) - tx0) / tdx) - 2, math.ceil((np.max(sx) - tx0) / tdx) + 2
            r0, r1 = math.floor((np.max(sy) - ty0) / tdy) - 2, math.ceil((np.min(sy) - ty0) / tdy) + 2
            win = raster.read_window(t, r0, r1, c0, c1)
            if win is not None:
                sources[name].append((win.data, win.transform, src))
        LOG.info("%s: %d of %d tile(s) overlap the grid", name, len(sources[name]), len(tiles))
    for a in range(0, h, chunk_rows):  # grid pixel centres, chunk by chunk
        b = min(h, a + chunk_rows)
        cx, cy = np.meshgrid(x0 + (np.arange(w) + 0.5) * dx, y0 + (np.arange(a, b) + 0.5) * dy)
        cache = {}  # projected centres per source CRS
        for name, srcs in sources.items():
            o = out[name][a:b]
            for data, (wx0, wdx, _, wy0, _, wdy), src in srcs:
                key = (src["kind"], src.get("zone"), src.get("south"), src.get("epsg"))
                if key not in cache:
                    cache[key] = _to_source(cx, cy, grid_epsg, src)
                sx, sy = cache[key]
                col = np.floor((sx - wx0) / wdx).astype(np.int64)
                row = np.floor((sy - wy0) / wdy).astype(np.int64)
                ok = (row >= 0) & (row < data.shape[0]) & (col >= 0) & (col < data.shape[1]) & (o == NONE)
                o[ok] = data[row[ok], col[ok]]
    return out


def file_water(cfg, transform, shape, crs):
    """Water mask from local raster(s) or folders of tiles: values in ``classes`` (default: any non-zero) are water.

    Rasters in a WGS84 / NAD83 UTM or geographic CRS are sampled window by window at the
    grid pixel centres (nearest neighbour); others are warped with :func:`ancillary.mosaic_on_grid`.
    """
    tifs = [t for p in _paths(cfg, "file") for t in _tif_list(p)]
    epsg = raster.crs_epsg(crs)
    classes = cfg.get("classes")
    known = [t for t in tifs if vector.crs_from_epsg(raster.crs_epsg(raster.read_header(t).crs) or 0)["kind"]
             in ("utm", "geographic")]
    water = np.zeros(shape, bool)
    have = np.zeros(shape, bool)
    if known:
        v = sample_rasters({"water raster": known}, transform, shape, epsg)["water raster"]
        have |= v != NONE
        water |= (v != NONE) & (np.isin(v, list(classes)) if classes else (v != 0))
    other = [t for t in tifs if t not in known]
    if other:
        vals = ancillary.mosaic_on_grid(other, transform, shape, crs, "nearest", np.float32, np.nan)
        ok = np.isfinite(vals)
        have |= ok
        water |= ok & (np.isin(vals, list(classes)) if classes else (vals != 0))
    if not have.any():
        LOG.warning("the water raster(s) have no data over the grid; no water will be removed")
    return water


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def _single_mask(cfg, transform, shape, crs, cache_dir):
    """Water mask of one source (None for ``none``)."""
    source = cfg.get("source", "nhd")
    if source in REMOVED_SOURCES:
        raise ValueError(f"water.source: {source} was removed (C-CAP / NAIP / JRC water masking); "
                         f"use one of {SOURCES} (nhd is the default)")
    if source not in SOURCES and source is not None:
        raise ValueError(f"water.source must be one of {SOURCES}")
    if source in (None, "none"):
        return None
    if source == "nhd":
        return vector.burn_polygons(nhd_polygons(cfg.get("nhd") or {}, transform, shape, crs, cache_dir),
                                    transform, shape)
    if source == "vector":
        return vector_water(cfg, transform, shape, crs)
    return file_water(cfg, transform, shape, crs)


def base_mask(cfg, transform, shape, crs, cache_dir):
    """Water mask on the analysis grid before any buffer (None when no source is configured).

    ``cfg["extra"]`` lists further sources (each a dict like ``cfg`` itself, e.g.
    ``{source: file, path: <C-CAP water tiles>}``) whose water is added to the main
    source's (union).
    """
    for c in [cfg] + list(cfg.get("extra") or []):  # validate every source before any download or read
        src = c.get("source", "nhd")
        if src in REMOVED_SOURCES:
            raise ValueError(f"water source {src!r} was removed (C-CAP image service / NAIP / JRC water masking); "
                             f"use one of {SOURCES} (nhd is the default)")
        if src is not None and src not in SOURCES:
            raise ValueError(f"water.source must be one of {SOURCES}")
    mask = _single_mask(cfg, transform, shape, crs, cache_dir)
    source = cfg.get("source", "nhd")
    if mask is not None:
        LOG.info("water layer (%s): %.2f%% of the grid", source, 100 * mask.mean())
    for extra in cfg.get("extra") or []:
        if extra.get("extra"):
            raise ValueError("water.extra entries cannot have their own 'extra'")
        add = _single_mask(extra, transform, shape, crs, cache_dir)
        if add is None:
            continue
        new = add if mask is None else add & ~mask
        LOG.info("water layer (%s%s): %.2f%% of the grid, of which %.2f%% not yet water", extra.get("source"),
                 f", {Path(str(extra.get('path'))).name}" if extra.get("path") else "", 100 * add.mean(),
                 100 * new.mean())
        mask = add.copy() if mask is None else (mask | add)
    if mask is None:
        LOG.info("permanent-water mask disabled (water.source: none)")
        return None
    if cfg.get("extra"):
        LOG.info("water mask (all sources): %.2f%% of the grid", 100 * mask.mean())
    return mask


def buffered(mask, buffers_m, pixel_size):
    """The mask grown (positive) or shrunk (negative) by each buffer distance.

    Parameters
    ----------
    mask : numpy.ndarray of bool
        Water.
    buffers_m : list of float
        Distances in metres (0 = unchanged).
    pixel_size : tuple of float
        ``(xres, yres)`` in metres.

    Returns
    -------
    dict
        ``{buffer: mask}``; a pixel is added when its centre is within
        ``buffer`` of a water pixel centre (removed likewise for negative
        values).
    """
    out, d_out, d_in = {}, None, None  # results, distances (computed once)
    sampling = (abs(pixel_size[1]), abs(pixel_size[0]))  # (row, col) spacing
    for b in buffers_m:
        if b == 0:
            out[b] = mask
        elif b > 0:
            if d_out is None:  # distance of land pixels to the nearest water pixel
                d_out = ndimage.distance_transform_edt(~mask, sampling=sampling).astype(np.float32)
            out[b] = d_out <= b
        else:
            if d_in is None:  # distance of water pixels to the nearest land pixel
                d_in = ndimage.distance_transform_edt(mask, sampling=sampling).astype(np.float32)
            out[b] = d_in > -b
    return out


def water_masks(cfg, transform, shape, crs, cache_dir, buffers_m, pixel_size):
    """Permanent-water mask for every swept ``water_buffer_m`` value, or None if disabled."""
    mask = base_mask(cfg, transform, shape, crs, cache_dir)
    if mask is None:
        return None
    masks = buffered(mask, buffers_m, pixel_size)
    for b, m in masks.items():
        if b != 0:
            LOG.info("water buffer %+g m: %.2f%% of the grid", b, 100 * m.mean())
    return masks
