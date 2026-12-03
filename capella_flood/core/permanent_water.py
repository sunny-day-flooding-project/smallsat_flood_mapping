"""Permanent-water mask from vector data, rasterized at grid resolution.

Where this fits
---------------
Change detection maps *new* water, so water that is there in normal
conditions (the sea, sounds, rivers, ponds) is removed from the flood map.
Stage 1 calls :func:`build_water_masks` once (step 4) and the sweep
then uses one mask per ``water_buffer_m`` value.

The mask is built from vector outlines and burned at pixel centers onto
the analysis grid, so it is as sharp as the grid (no 10-30 m raster
blocks), and it never depends on optical imagery or on the SAR
backscatter itself: wind-roughened water can be as bright as land at
X-band, and dark built surfaces can look like water in optical indices.

Sources (``ancillary.water.source``)
------------------------------------
``nhd`` (default; United States)
    USGS NHDPlus High Resolution (1:24,000 or better), queried from the
    National Map ArcGIS service for the scene and cached. Kept feature
    types (``FType``): NHDArea 445 SeaOcean, 312 BayInlet, 460 StreamRiver
    and 336 CanalDitch; NHDWaterbody 390 LakePond, 436 Reservoir and 493
    Estuary. Left out on purpose: 466 SwampMarsh and 364 Foreshore
    (intertidal), because marshes and tidal flats are land that can
    flood.
``vector``
    Your own shapefile(s) (``path``):

    * polygons are water (e.g. digitized open water, NOAA or state
      shoreline polygons);
    * with ``invert: true`` polygons are *land* and everything outside
      them is water (e.g. GSHHG land polygons, a coastline polygon);
    * polylines (e.g. a coastline such as NOAA CUSP) split the grid into
      regions; regions containing one of the ``seeds`` (``[lon, lat]``
      points in WGS84 that lie in water) are water.
``file``
    Raster mask(s) (``path``); pixels whose value is in ``classes``
    (default: any non-zero value) are water.
``none``
    No water masking.

Several sources can be combined: ``extra`` lists further sources whose
water is added (union) to the main one, e.g. NHDPlus HR plus NOAA C-CAP
1 m water::

    water:
      source: nhd
      extra:
        - {source: file, path: data/2021_ccap_v2_water_nc_J1488422}

Buffer (sweep parameter ``water_buffer_m``)
-------------------------------------------
Vector shorelines are not exactly where the water is on the day of the
scans (mapping scale, tide, erosion). ``water_buffer_m`` grows the mask by
that distance into the land (positive values) or shrinks it (negative
values). It can be swept like the other parameters and ranked with
:mod:`capella_flood.stage2_score_maps`.
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Parse the NHD service responses.
import json
# Progress messages.
import logging
# floor / ceil for raster windows.
import math
# Build query strings.
import urllib.parse
# Filesystem paths.
from pathlib import Path

# Array math.
import numpy as np
# Distance transforms (buffers) and region labels (coastlines).
from scipy import ndimage

# Building blocks used here (see capella_flood/core).
from . import (analysis_grid, download_cache, geotiff_io, shapefile_io,
               terrain_slope)


# Module logger.
LOG = logging.getLogger(__name__)

# Supported water sources.
SOURCES = ("nhd", "vector", "file", "none")
# Sources of earlier versions; explained if configured.
REMOVED_SOURCES = ("auto", "ccap", "naip", "jrc_gsw")
# USGS NHDPlus HR MapServer.
NHD_URL = ("https://hydro.nationalmap.gov/arcgis/rest/services/"
           "NHDPlus_HR/MapServer")
# NHDArea and NHDWaterbody layer ids of that service.
NHD_LAYERS = {"area": 8, "waterbody": 9}
# NHDArea feature types kept: SeaOcean, BayInlet, StreamRiver, CanalDitch.
NHD_AREA_FTYPES = (445, 312, 460, 336)
# NHDWaterbody feature types kept: LakePond, Reservoir, Estuary
# (not 466 SwampMarsh).
NHD_WATERBODY_FTYPES = (390, 436, 493)
# "No data" value in rasters sampled with sample_rasters_on_grid.
NODATA_CODE = 255
# Features per NHD request, and the maximum number of pages followed.
NHD_PAGE = 1000
NHD_MAX_PAGES = 200


# --------------------------------------------------------------------------
# NHDPlus HR
# --------------------------------------------------------------------------
def build_nhd_query_url(base, layer, bbox, epsg, ftypes, offset=0):
    """Build an ArcGIS ``query`` request for NHD water polygons.

    Geometry is returned in the grid CRS (``outSR``), so no client-side
    projection is needed.

    Parameters
    ----------
    base : str
        MapServer URL.
    layer : int
        Layer id (see :data:`NHD_LAYERS`).
    bbox : tuple of float
        ``(lon_min, lat_min, lon_max, lat_max)`` in degrees.
    epsg : int
        EPSG code of the analysis grid.
    ftypes : sequence of int
        Feature types to return.
    offset : int, default 0
        Index of the first feature (paging).

    Returns
    -------
    str
        Request URL.
    """
    params = {
        # Feature types to keep.
        "where": f"ftype IN ({','.join(str(int(f)) for f in ftypes)})",
        # Features that intersect the scene box, given in lon/lat.
        "geometry": ",".join(f"{v:.6f}" for v in bbox),
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326, "spatialRel": "esriSpatialRelIntersects",
        # Polygons in the grid CRS, with only the ftype attribute.
        "outFields": "ftype", "returnGeometry": "true", "outSR": int(epsg),
        # Paging in a stable order.
        "resultOffset": int(offset), "resultRecordCount": NHD_PAGE,
        "orderByFields": "objectid",
        # Esri JSON (polygons as rings).
        "f": "json",
    }
    return (f"{base.rstrip('/')}/{layer}/query?"
            + urllib.parse.urlencode(params))


def fetch_nhd_polygons(cfg, transform, shape, crs, cache_dir):
    """Download the NHDPlus HR water polygons covering the grid.

    Parameters
    ----------
    cfg : dict
        ``water.nhd`` settings: ``url``, ``area_ftypes`` and
        ``waterbody_ftypes``.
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
    list of list of numpy.ndarray
        Polygons as lists of rings, in grid coordinates.

    Raises
    ------
    RuntimeError
        If the service is unavailable or answers with an error.

    References
    ----------
    .. [1] U.S. Geological Survey (2019). National Hydrography Dataset Plus
           High Resolution (NHDPlus HR).
           https://www.usgs.gov/national-hydrography/nhdplus-high-resolution
    """
    # Grid CRS for the server-side projection.
    epsg = geotiff_io.epsg_from_crs(crs)
    # Scene box in degrees.
    lon0, lat0, lon1, lat1 = analysis_grid.grid_lonlat_bounds(
        transform, shape, epsg
    )
    # ~200 m margin so shorelines just outside the grid still close their
    # polygons.
    pad = 0.002
    bbox = (lon0 - pad, lat0 - pad, lon1 + pad, lat1 + pad)
    # Service URL (overridable).
    base = cfg.get("url") or NHD_URL
    # Polygons, and feature counts per type for the log.
    polys, counts = [], {}
    for name, default in (("area", NHD_AREA_FTYPES),
                          ("waterbody", NHD_WATERBODY_FTYPES)):
        # Configured feature types; an empty list skips the layer.
        ftypes = cfg.get(f"{name}_ftypes", default)
        if not ftypes:
            continue
        # Follow "exceededTransferLimit" page by page.
        for page in range(NHD_MAX_PAGES):
            url = build_nhd_query_url(base, NHD_LAYERS[name], bbox, epsg,
                                      ftypes, page * NHD_PAGE)
            path = download_cache.download_cached(
                url, cache_dir, timeout=300,
                label=f"NHDPlus HR {name} features (page {page + 1})",
                suffix=".json")
            # 403 / 404: the service is not there.
            if path is None:
                raise RuntimeError(
                    f"NHDPlus HR service not available at {base}")
            # Parse the answer; never keep a broken one in the cache.
            try:
                doc = json.loads(Path(path).read_text())
            except ValueError as err:
                Path(path).unlink()
                raise RuntimeError("NHDPlus HR returned an unreadable "
                                   f"response: {err}") from err
            # ArcGIS reports errors in a JSON document with HTTP 200.
            if "error" in doc:
                Path(path).unlink()
                raise RuntimeError(
                    f"NHDPlus HR query failed: {doc['error']}")
            feats = doc.get("features", [])
            for f in feats:
                # Rings with at least three vertices, x / y only.
                geometry = f.get("geometry") or {}
                rings = [np.asarray(r, np.float64)[:, :2]
                         for r in geometry.get("rings", []) if len(r) >= 3]
                if rings:
                    polys.append(rings)
                    # Count by feature type (field name case varies).
                    attrs = f.get("attributes") or {}
                    ft = attrs.get("ftype", attrs.get("FType"))
                    counts[ft] = counts.get(ft, 0) + 1
            # Last page: no more features, or no transfer limit hit.
            if not doc.get("exceededTransferLimit") or not feats:
                break
    by_type = ", ".join(f"{k}: {v}" for k, v in
                        sorted(counts.items(), key=lambda kv: str(kv[0])))
    LOG.info("NHDPlus HR: %d water polygon(s) (by FType: %s)", len(polys),
             by_type or "none")
    return polys


# --------------------------------------------------------------------------
# Local vectors and rasters
# --------------------------------------------------------------------------
def _configured_paths(cfg, source):
    """Return the configured ``path`` entry as a list.

    Parameters
    ----------
    cfg : dict
        Water-source configuration.
    source : str
        Source name, used in the error message.

    Returns
    -------
    list
        One or more paths.

    Raises
    ------
    ValueError
        If no path is configured.
    """
    p = cfg.get("path")
    if not p:
        raise ValueError(f"water.source: {source} needs water.path")
    # A single path or a list of paths.
    return [p] if isinstance(p, (str, Path)) else list(p)


def water_from_vectors(cfg, transform, shape, crs):
    """Build a water mask from local shapefiles.

    Polygons are water (or land with ``invert: true``); polylines are
    coastlines that need ``seeds`` to say which side is water.

    Parameters
    ----------
    cfg : dict
        Water-source configuration (``path``, ``epsg``, ``invert``,
        ``seeds``).
    transform : tuple of float
        GDAL geotransform of the analysis grid.
    shape : tuple of int
        ``(rows, cols)`` of the analysis grid.
    crs : object
        CRS of the analysis grid.

    Returns
    -------
    numpy.ndarray of bool
        Water pixels.

    Raises
    ------
    ValueError
        If a shapefile lacks a CRS or holds points.
    """
    # Grid CRS.
    epsg = shapefile_io.epsg_of_grid(crs)
    # Polygon and polyline features, in grid coordinates.
    polygons, lines = [], []
    for p in _configured_paths(cfg, "vector"):
        ly = shapefile_io.read_shapefile(p)
        # A configured EPSG code overrides a missing or wrong .prj.
        if cfg.get("epsg"):
            ly.crs = shapefile_io.crs_from_epsg(cfg["epsg"])
        elif ly.crs["kind"] == "unknown":
            raise ValueError(f"{ly.path} has no .prj file; set water.epsg")
        if ly.kind == "point":
            raise ValueError(f"{ly.path}: point features cannot define "
                             "water; use polygons or lines")
        # Collect into the right list, projected to the grid.
        target = polygons if ly.kind == "polygon" else lines
        target += [[shapefile_io.transform_to_grid_crs(part, ly.crs, epsg)
                    for part in f] for f in ly.features]
        LOG.info("water vector %s: %d %s feature(s)", Path(ly.path).name,
                 len(ly.features), ly.kind)
    # Burn the polygons (or start empty).
    if polygons:
        mask = shapefile_io.burn_polygons(polygons, transform, shape)
    else:
        mask = np.zeros(shape, bool)
    # Inverted: the polygons are land, so water is outside them.
    if polygons and cfg.get("invert", False):
        mask = ~mask
    # Coastlines: add the regions on the water side of the lines.
    if lines:
        mask |= _water_side_of_lines(lines, cfg.get("seeds"), transform,
                                     shape, epsg)
    return mask


def _water_side_of_lines(lines, seeds, transform, shape, epsg):
    """Return the regions between polylines that contain a water seed.

    Parameters
    ----------
    lines : list of list of numpy.ndarray
        Polylines in grid coordinates.
    seeds : list of [lon, lat]
        Points (WGS84 degrees) that lie in open water.
    transform : tuple of float
        GDAL geotransform of the analysis grid.
    shape : tuple of int
        ``(rows, cols)`` of the analysis grid.
    epsg : int
        WGS84 / UTM EPSG code of the grid.

    Returns
    -------
    numpy.ndarray of bool
        Water pixels, including shoreline pixels next to water.

    Raises
    ------
    ValueError
        If no seeds are given or none falls inside the grid.
    """
    if not seeds:
        raise ValueError("coastline polylines need water.seeds: "
                         "[[lon, lat], ...] points that lie in water")
    # 4-connected line pixels act as a barrier ...
    barrier = shapefile_io.burn_lines(lines, transform, shape)
    # ... between 4-connected regions.
    labels, n = ndimage.label(~barrier)
    # Seeds are given in lon / lat: project them to the grid.
    zone, south = analysis_grid.utm_zone_from_epsg(epsg)
    lon, lat = np.asarray(seeds, np.float64).reshape(-1, 2).T
    e, nn = analysis_grid.latlon_to_utm(lat, lon, zone, south)
    # Seed positions as (col, row).
    px = shapefile_io.map_to_pixel(np.column_stack([e, nn]), transform)
    # Labels of the regions that contain a seed.
    water_labels = set()
    for (c, r), (lo, la) in zip(px, zip(lon, lat)):
        r, c = int(np.floor(r)), int(np.floor(c))
        if not (0 <= r < shape[0] and 0 <= c < shape[1]):
            LOG.warning("water seed (%.5f, %.5f) is outside the grid; "
                        "ignored", lo, la)
            continue
        # Label 0 is the barrier itself.
        if labels[r, c] == 0:
            LOG.warning("water seed (%.5f, %.5f) lies on a coastline "
                        "pixel; move it into open water", lo, la)
            continue
        water_labels.add(int(labels[r, c]))
    if not water_labels:
        raise ValueError("none of the water.seeds falls inside the grid")
    mask = np.isin(labels, list(water_labels))
    # If nearly everything is water, the line does not separate anything:
    # probably a gap in the coastline.
    share = mask.mean()
    if share > 0.95:
        LOG.warning("%.0f%% of the grid is on the water side of the "
                    "coastline; the line may have a gap or not reach the "
                    "grid edges", 100 * share)
    # The shoreline pixels next to water are water too.
    return mask | (barrier & ndimage.binary_dilation(mask))


def list_tif_files(path):
    """List a raster file, or every ``.tif`` in a folder (tiles).

    Parameters
    ----------
    path : str or pathlib.Path
        A raster file or a folder of tiles.

    Returns
    -------
    list of pathlib.Path
        Sorted file list.

    Raises
    ------
    FileNotFoundError
        If a folder holds no ``.tif`` files.
    """
    p = Path(path)
    tifs = sorted(p.glob("*.tif")) if p.is_dir() else [p]
    if not tifs:
        raise FileNotFoundError(f"no .tif files in {p}")
    return tifs


def _grid_to_source_crs(x, y, grid_epsg, src):
    """Transform grid coordinates to a raster's CRS.

    Parameters
    ----------
    x, y : numpy.ndarray
        Coordinates in the WGS84 / UTM grid CRS.
    grid_epsg : int
        EPSG code of the grid.
    src : dict
        Target CRS (see :func:`shapefile_io.crs_from_epsg`).

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y)`` in the source CRS (lon / lat for geographic CRSs).

    Raises
    ------
    ValueError
        If the CRS needs pyproj and it is not installed.
    """
    zone, south = analysis_grid.utm_zone_from_epsg(grid_epsg)
    # UTM -> UTM (possibly another zone) through lat / lon.
    if src["kind"] == "utm":
        lat, lon = analysis_grid.utm_to_latlon(x, y, zone, south)
        return analysis_grid.latlon_to_utm(lat, lon, src["zone"], src["south"])
    # UTM -> lon / lat.
    if src["kind"] == "geographic":
        lat, lon = analysis_grid.utm_to_latlon(x, y, zone, south)
        return lon, lat
    # Anything else needs PROJ.
    if shapefile_io.pyproj is None:
        raise ValueError("this raster CRS needs pyproj")
    tr = shapefile_io.pyproj.Transformer.from_crs(
        grid_epsg, src["epsg"], always_xy=True
    )
    return tr.transform(x, y)


def sample_rasters_on_grid(layers, transform, shape, grid_epsg,
                           chunk_rows=256):
    """Sample (tiled) rasters at the grid pixel centers (nearest neighbor).

    Parameters
    ----------
    layers : dict
        Name -> list of raster tiles (same CRS within a layer).
    transform : tuple of float
        GDAL geotransform of the north-up analysis grid (or a window of it).
    shape : tuple of int
        ``(rows, cols)`` of the north-up analysis grid (or a window of it).
    grid_epsg : int
        Grid CRS (WGS84 / UTM).
    chunk_rows : int, default 256
        Grid rows processed at a time.

    Returns
    -------
    dict
        Name -> uint8 array (:data:`NODATA_CODE` where no tile has data).

    Notes
    -----
    Only the window of each tile that covers the grid is read, so
    multi-gigabyte tiles are fine. NAD83 is treated as WGS84 (about 1 m).
    """
    x0, dx, _, y0, _, dy = transform
    h, w = shape
    # One output per layer, "no data" until a tile provides a value.
    out = {name: np.full(shape, NODATA_CODE, np.uint8) for name in layers}
    # name -> [(window data, window transform, source CRS)].
    sources = {}
    # 64 points along each edge of the grid outline, used to find the
    # window of each tile that covers the grid.
    edge = np.linspace(0, 1, 64)
    ex = np.concatenate([x0 + edge * w * dx, np.full(64, x0 + w * dx),
                         x0 + edge * w * dx, np.full(64, x0)])
    ey = np.concatenate([np.full(64, y0), y0 + edge * h * dy,
                         np.full(64, y0 + h * dy), y0 + edge * h * dy])
    for name, tiles in layers.items():
        sources[name] = []
        for t in tiles:
            # Tile CRS.
            hd = geotiff_io.read_raster_header(t)
            src = shapefile_io.crs_from_epsg(geotiff_io.epsg_from_crs(hd.crs))
            # Grid outline in the tile CRS.
            sx, sy = _grid_to_source_crs(ex, ey, grid_epsg, src)
            # Tile pixel window enclosing the outline, with 2 px margin.
            tx0, tdx, _, ty0, _, tdy = hd.transform
            c0 = math.floor((np.min(sx) - tx0) / tdx) - 2
            c1 = math.ceil((np.max(sx) - tx0) / tdx) + 2
            r0 = math.floor((np.max(sy) - ty0) / tdy) - 2
            r1 = math.ceil((np.min(sy) - ty0) / tdy) + 2
            # Read only that window (None if the tile misses the grid).
            win = geotiff_io.read_window(t, r0, r1, c0, c1)
            if win is not None:
                sources[name].append((win.data, win.transform, src))
        LOG.info("%s: %d of %d tile(s) overlap the grid", name,
                 len(sources[name]), len(tiles))
    # Sample at the grid pixel centers, chunk by chunk.
    for a in range(0, h, chunk_rows):
        b = min(h, a + chunk_rows)
        cx, cy = np.meshgrid(x0 + (np.arange(w) + 0.5) * dx,
                             y0 + (np.arange(a, b) + 0.5) * dy)
        # Projected centers, computed once per source CRS.
        cache = {}
        for name, srcs in sources.items():
            # View of this layer's output rows (written in place).
            o = out[name][a:b]
            for data, (wx0, wdx, _, wy0, _, wdy), src in srcs:
                key = (src["kind"], src.get("zone"), src.get("south"),
                       src.get("epsg"))
                if key not in cache:
                    cache[key] = _grid_to_source_crs(cx, cy, grid_epsg, src)
                sx, sy = cache[key]
                # Window pixel containing each center.
                col = np.floor((sx - wx0) / wdx).astype(np.int64)
                row = np.floor((sy - wy0) / wdy).astype(np.int64)
                # Inside the window and not yet filled by an earlier tile.
                ok = ((row >= 0) & (row < data.shape[0]) & (col >= 0)
                      & (col < data.shape[1]) & (o == NODATA_CODE))
                o[ok] = data[row[ok], col[ok]]
    return out


def water_from_rasters(cfg, transform, shape, crs):
    """Build a water mask from local raster(s) or folders of tiles.

    Values in ``classes`` (default: any non-zero value) are water. Rasters
    in a WGS84 / NAD83 UTM or geographic CRS are sampled window by window
    at the grid pixel centers (nearest neighbor); others are warped with
    :func:`terrain_slope.mosaic_on_grid`.

    Parameters
    ----------
    cfg : dict
        Water-source configuration (``path``, ``classes``).
    transform : tuple of float
        GDAL geotransform of the analysis grid.
    shape : tuple of int
        ``(rows, cols)`` of the analysis grid.
    crs : object
        CRS of the analysis grid.

    Returns
    -------
    numpy.ndarray of bool
        Water pixels.
    """
    # Every raster file (folders are expanded into their tiles).
    tifs = [t for p in _configured_paths(cfg, "file")
            for t in list_tif_files(p)]
    epsg = geotiff_io.epsg_from_crs(crs)
    classes = cfg.get("classes")

    def _is_utm_or_geographic(t):
        """Return whether a raster's CRS is handled by the built-in code.

        Parameters
        ----------
        t : pathlib.Path
            Raster file.

        Returns
        -------
        bool
            True for UTM or geographic CRSs.
        """
        tile_epsg = geotiff_io.epsg_from_crs(
            geotiff_io.read_raster_header(t).crs
        )
        kind = shapefile_io.crs_from_epsg(tile_epsg or 0)["kind"]
        return kind in ("utm", "geographic")

    # Rasters that can be sampled with the built-in projection.
    known = [t for t in tifs if _is_utm_or_geographic(t)]
    # Water pixels, and pixels any raster has data for.
    water = np.zeros(shape, bool)
    have = np.zeros(shape, bool)
    if known:
        v = sample_rasters_on_grid({"water raster": known}, transform,
                                   shape, epsg)["water raster"]
        have |= v != NODATA_CODE
        is_water = np.isin(v, list(classes)) if classes else (v != 0)
        water |= (v != NODATA_CODE) & is_water
    # Remaining rasters are warped onto the grid.
    other = [t for t in tifs if t not in known]
    if other:
        vals = terrain_slope.mosaic_on_grid(
            other, transform, shape, crs, "nearest", np.float32, np.nan
        )
        ok = np.isfinite(vals)
        have |= ok
        is_water = np.isin(vals, list(classes)) if classes else (vals != 0)
        water |= ok & is_water
    if not have.any():
        LOG.warning("the water raster(s) have no data over the grid; no "
                    "water will be removed")
    return water


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def _water_mask_for_source(cfg, transform, shape, crs, cache_dir):
    """Build the water mask of one configured source.

    Parameters
    ----------
    cfg : dict
        One water-source configuration.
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
    numpy.ndarray of bool or None
        Water pixels; None for ``source: none``.

    Raises
    ------
    ValueError
        If the source is unknown or was removed.
    """
    source = cfg.get("source", "nhd")
    if source in REMOVED_SOURCES:
        raise ValueError(f"water.source: {source} was removed (C-CAP / NAIP "
                         f"/ JRC water masking); use one of {SOURCES} (nhd "
                         "is the default)")
    if source not in SOURCES and source is not None:
        raise ValueError(f"water.source must be one of {SOURCES}")
    if source in (None, "none"):
        return None
    if source == "nhd":
        # Download the polygons, then burn them onto the grid.
        polygons = fetch_nhd_polygons(cfg.get("nhd") or {}, transform,
                                      shape, crs, cache_dir)
        return shapefile_io.burn_polygons(polygons, transform, shape)
    if source == "vector":
        return water_from_vectors(cfg, transform, shape, crs)
    return water_from_rasters(cfg, transform, shape, crs)


def combined_water_mask(cfg, transform, shape, crs, cache_dir):
    """Build the water mask on the analysis grid, before any buffer.

    ``cfg["extra"]`` lists further sources (each a dict like ``cfg``
    itself, e.g. ``{source: file, path: <C-CAP water tiles>}``) whose
    water is added to the main source's (union).

    Parameters
    ----------
    cfg : dict
        ``ancillary.water`` configuration.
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
    numpy.ndarray of bool or None
        Water pixels; None when no source is configured.

    Raises
    ------
    ValueError
        If any source is unknown or removed, or an ``extra`` entry has its
        own ``extra``.
    """
    # Validate every source before any download or read.
    for c in [cfg] + list(cfg.get("extra") or []):
        src = c.get("source", "nhd")
        if src in REMOVED_SOURCES:
            raise ValueError(f"water source {src!r} was removed (C-CAP image "
                             "service / NAIP / JRC water masking); use one "
                             f"of {SOURCES} (nhd is the default)")
        if src is not None and src not in SOURCES:
            raise ValueError(f"water.source must be one of {SOURCES}")
    # The main source.
    mask = _water_mask_for_source(cfg, transform, shape, crs, cache_dir)
    source = cfg.get("source", "nhd")
    if mask is not None:
        LOG.info("water layer (%s): %.2f%% of the grid", source,
                 100 * mask.mean())
    # Add each extra source.
    for extra in cfg.get("extra") or []:
        if extra.get("extra"):
            raise ValueError("water.extra entries cannot have their own "
                             "'extra'")
        add = _water_mask_for_source(extra, transform, shape, crs, cache_dir)
        if add is None:
            continue
        # Pixels this source adds to what is already water (for the log).
        new = add if mask is None else add & ~mask
        path_note = (f", {Path(str(extra.get('path'))).name}"
                     if extra.get("path") else "")
        LOG.info("water layer (%s%s): %.2f%% of the grid, of which %.2f%% "
                 "not yet water", extra.get("source"), path_note,
                 100 * add.mean(), 100 * new.mean())
        mask = add.copy() if mask is None else (mask | add)
    if mask is None:
        LOG.info("permanent-water mask disabled (water.source: none)")
        return None
    if cfg.get("extra"):
        LOG.info("water mask (all sources): %.2f%% of the grid",
                 100 * mask.mean())
    return mask


def buffer_water_mask(mask, buffers_m, pixel_size):
    """Grow (positive) or shrink (negative) a mask by each buffer distance.

    Parameters
    ----------
    mask : numpy.ndarray of bool
        Water.
    buffers_m : list of float
        Distances in meters (0 = unchanged).
    pixel_size : tuple of float
        ``(xres, yres)`` in meters.

    Returns
    -------
    dict
        ``{buffer: mask}``; a pixel is added when its center is within
        ``buffer`` of a water pixel center (removed likewise for negative
        values).
    """
    # Results, and the two distance maps (each computed at most once).
    out, d_out, d_in = {}, None, None
    # (row, col) pixel spacing for the distance transform.
    sampling = (abs(pixel_size[1]), abs(pixel_size[0]))
    for b in buffers_m:
        if b == 0:
            out[b] = mask
        elif b > 0:
            # Distance of land pixels to the nearest water pixel.
            if d_out is None:
                d_out = ndimage.distance_transform_edt(
                    ~mask, sampling=sampling).astype(np.float32)
            out[b] = d_out <= b
        else:
            # Distance of water pixels to the nearest land pixel.
            if d_in is None:
                d_in = ndimage.distance_transform_edt(
                    mask, sampling=sampling).astype(np.float32)
            out[b] = d_in > -b
    return out


def build_water_masks(cfg, transform, shape, crs, cache_dir, buffers_m,
                      pixel_size):
    """Build the permanent-water mask for every swept buffer value.

    Parameters
    ----------
    cfg : dict
        ``ancillary.water`` configuration.
    transform : tuple of float
        GDAL geotransform of the analysis grid.
    shape : tuple of int
        ``(rows, cols)`` of the analysis grid.
    crs : object
        CRS of the analysis grid.
    cache_dir : str or pathlib.Path
        Download cache.
    buffers_m : list of float
        Swept ``water_buffer_m`` values.
    pixel_size : tuple of float
        ``(xres, yres)`` in meters.

    Returns
    -------
    dict or None
        ``{buffer: mask}``, or None if water masking is disabled.
    """
    mask = combined_water_mask(cfg, transform, shape, crs, cache_dir)
    if mask is None:
        return None
    masks = buffer_water_mask(mask, buffers_m, pixel_size)
    # Report how much each non-zero buffer changes the mask.
    for b, m in masks.items():
        if b != 0:
            LOG.info("water buffer %+g m: %.2f%% of the grid", b,
                     100 * m.mean())
    return masks
