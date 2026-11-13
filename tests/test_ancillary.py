"""Tests for the elevation tile sources, downloads and grid assembly."""

import numpy as np  # array maths
import pytest  # test framework

from capella_flood import ancillary, grid  # modules under test
from capella_flood.raster import TiffCRS, make_epsg_geokeys  # raster types
from conftest import UTM_EPSG, write_geographic  # helpers

UTM = TiffCRS(make_epsg_geokeys(UTM_EPSG))  # UTM 15N


def _utm_grid(lat, lon, size_m, res):
    """Square UTM grid whose upper-left corner is at (lat, lon)."""
    e, n = grid.utm_forward(lat, lon, 15)  # corner in UTM
    n_px = int(size_m / res)  # pixels per side
    return (float(e), res, 0.0, float(n), 0.0, -res), (n_px, n_px)


# --------------------------------------------------------------------------
# tile naming (conventions documented by each provider)
# --------------------------------------------------------------------------
def test_tile_names_follow_provider_conventions():
    """3DEP names tiles by the NW corner, Copernicus by the SW corner."""
    assert ancillary.tile_name("usgs_3dep", 37, -103) == "n38w103"  # USGS metadata: W -103, N 38
    assert ancillary.tile_name("copernicus_glo30", 29, -91) == "Copernicus_DSM_COG_10_N29_00_W091_00_DEM"
    assert ancillary.tile_name("copernicus_glo30", -13, 5) == "Copernicus_DSM_COG_10_S13_00_E005_00_DEM"


def test_tiles_for_bbox_covers_box_without_extras():
    """Every intersecting tile is listed once; a box inside one tile gives one tile."""
    assert ancillary.tiles_for_bbox((-93.4, 29.5, -93.1, 29.9), 1) == [(29, -94)]  # single 1-degree tile
    assert sorted(ancillary.tiles_for_bbox((-94.2, 29.5, -93.8, 30.1), 1)) == [(29, -95), (29, -94), (30, -95), (30, -94)]
    assert ancillary.tiles_for_bbox((-94.2, 29.5, -93.8, 30.1), 10) == [(20, -100), (30, -100)]  # 10-degree rows


def test_tile_urls_use_templates():
    """Default templates produce the documented URLs; custom templates are honoured."""
    url = ancillary.tile_urls("usgs_3dep", (-102.9, 37.1, -102.8, 37.2))[0]  # one 3DEP tile
    assert url == ("https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/"
                   "n38w103/USGS_13_n38w103.tif")
    assert ancillary.tile_urls("usgs_3dep", (-84.5, 25.1, -84.4, 25.2), "http://x/{tile}.tif") == ["http://x/n26w085.tif"]


# --------------------------------------------------------------------------
# downloads
# --------------------------------------------------------------------------
def test_fetch_downloads_caches_and_remembers_missing(tmp_path, tile_server):
    """Files are downloaded once; 404 returns None and is not requested again."""
    root, base = tile_server  # served folder and URL
    (root / "a.tif").write_bytes(b"tile-bytes")  # a "tile"
    cache = tmp_path / "cache"  # cache folder
    path = ancillary.fetch(f"{base}/a.tif", cache)  # first download
    assert path.read_bytes() == b"tile-bytes" and "127.0.0.1" in str(path)  # cached under the host name
    (root / "a.tif").unlink()  # remove from the server
    assert ancillary.fetch(f"{base}/a.tif", cache) == path  # served from the cache
    assert ancillary.fetch(f"{base}/missing.tif", cache) is None  # HTTP 404 -> no tile
    assert list(cache.rglob("missing.tif.missing"))  # negative cache marker written
    assert not list(cache.rglob("*.part"))  # no partial files left behind


# --------------------------------------------------------------------------
# layers on the analysis grid
# --------------------------------------------------------------------------
def test_slope_from_downloaded_dem_matches_analytic_plane(tmp_path, tile_server):
    """A DEM rising 6 km per degree of latitude gives a uniform, known slope."""
    root, base = tile_server  # served folder and URL
    step = 1 / 10800  # 1/3 arc-second, as USGS 3DEP
    rows = cols = int(0.12 / step)  # tile subset covering the test area
    lat_c = 29.86 - (np.arange(rows) + 0.5) * step  # pixel-centre latitudes
    dem = np.repeat((6000.0 * (lat_c - 29.0))[:, None], cols, axis=1).astype(np.float32)  # z = 6000 m x (lat - 29)
    write_geographic(root / "n30w094.tif", dem, -93.14, 29.86, step, nodata=-999999.0, epsg=4269)  # NAD83 like 3DEP
    t, shape = _utm_grid(29.84, -93.12, 4000, 5.0)  # 4 km grid at 5 m
    cfg = {"source": "usgs_3dep", "url_template": f"{base}/{{tile}}.tif"}  # local "server"
    s = ancillary.slope(cfg, t, shape, UTM, tmp_path / "cache")  # assembled slope
    m_per_deg = 110860.0  # metres per degree of latitude near 29.8 N (WGS84)
    expected = np.degrees(np.arctan(6000.0 / m_per_deg))  # ~3.1 degrees
    assert np.nanmax(np.abs(s - expected)) < 0.05  # uniform plane slope everywhere


def test_missing_dem_tile_gives_nan_slope_and_file_source(tmp_path, tile_server):
    """No DEM tile -> NaN slope (warning, no crash); a local DEM file works without downloads."""
    _, base = tile_server  # empty server: every tile is a 404
    t, shape = _utm_grid(29.84, -93.12, 1000, 10.0)  # 1 km grid
    s = ancillary.slope({"source": "usgs_3dep", "url_template": f"{base}/{{tile}}.tif"}, t, shape, UTM, tmp_path)
    assert np.all(np.isnan(s))  # nothing available
    flat = write_geographic(tmp_path / "dem.tif", np.full((300, 300), 5.0, np.float32), -93.13, 29.85, 1 / 10800)
    s2 = ancillary.slope({"source": "file", "path": str(flat), "resolution_m": 10}, t, shape, UTM, tmp_path)
    np.testing.assert_allclose(s2, 0.0, atol=1e-6)  # flat local DEM -> zero slope
    assert ancillary.slope({"source": "none"}, t, shape, UTM, tmp_path) is None  # disabled
