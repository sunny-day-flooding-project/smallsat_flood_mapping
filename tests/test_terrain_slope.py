"""Tests for the elevation tile sources, downloads and grid assembly."""

# Array math
import numpy as np

# Building blocks under test
from capella_flood.core import analysis_grid, download_cache, terrain_slope

# Raster types
from capella_flood.core.geotiff_io import TiffCRS, build_epsg_geokeys

# Helpers
from conftest import UTM_EPSG, write_geographic

# UTM 15N
UTM = TiffCRS(build_epsg_geokeys(UTM_EPSG))


def _utm_grid(lat, lon, size_m, res):
    """Square UTM grid whose upper-left corner is at (lat, lon)."""
    # Corner in UTM
    e, n = analysis_grid.latlon_to_utm(lat, lon, 15)
    # Pixels per side
    n_px = int(size_m / res)
    return (float(e), res, 0.0, float(n), 0.0, -res), (n_px, n_px)


# --------------------------------------------------------------------------
# tile naming (conventions documented by each provider)
# --------------------------------------------------------------------------
def test_tile_names_follow_provider_conventions():
    """3DEP names tiles by the NW corner, Copernicus by the SW corner."""
    # USGS metadata: W -103, N 38
    assert terrain_slope.tile_name("usgs_3dep", 37, -103) == "n38w103"
    assert (
        terrain_slope.tile_name("copernicus_glo30", 29, -91)
        == "Copernicus_DSM_COG_10_N29_00_W091_00_DEM"
    )
    assert (
        terrain_slope.tile_name("copernicus_glo30", -13, 5)
        == "Copernicus_DSM_COG_10_S13_00_E005_00_DEM"
    )


def test_tiles_for_bbox_covers_box_without_extras():
    """Every intersecting tile is listed once.

    A box inside one tile gives one tile.
    """
    # Single 1-degree tile
    assert terrain_slope.tiles_for_bbox((-93.4, 29.5, -93.1, 29.9), 1) == [
        (29, -94)
    ]
    assert sorted(
        terrain_slope.tiles_for_bbox((-94.2, 29.5, -93.8, 30.1), 1)
    ) == [
        (29, -95),
        (29, -94),
        (30, -95),
        (30, -94),
    ]
    # 10-degree rows
    assert terrain_slope.tiles_for_bbox((-94.2, 29.5, -93.8, 30.1), 10) == [
        (20, -100),
        (30, -100),
    ]


def test_tile_urls_use_templates():
    """Default templates produce the documented URLs.

    Custom templates are honored.
    """
    # One 3DEP tile
    url = terrain_slope.tile_urls("usgs_3dep", (-102.9, 37.1, -102.8, 37.2))[0]
    assert url == (
        "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/cur"
        "rent/n38w103/USGS_13_n38w103.tif"
    )
    assert terrain_slope.tile_urls(
        "usgs_3dep", (-84.5, 25.1, -84.4, 25.2), "http://x/{tile}.tif"
    ) == ["http://x/n26w085.tif"]


# --------------------------------------------------------------------------
# downloads
# --------------------------------------------------------------------------
def test_download_cached_caches_and_remembers_missing(tmp_path, tile_server):
    """Files are downloaded once.

    404 returns None and is not requested again.
    """
    # Served folder and URL
    root, base = tile_server
    # A "tile"
    (root / "a.tif").write_bytes(b"tile-bytes")
    # Cache folder
    cache = tmp_path / "cache"
    # First download
    path = download_cache.download_cached(f"{base}/a.tif", cache)
    # Cached under the host name
    assert path.read_bytes() == b"tile-bytes" and "127.0.0.1" in str(path)
    # Remove from the server
    (root / "a.tif").unlink()
    # Served from the cache
    assert download_cache.download_cached(f"{base}/a.tif", cache) == path
    # HTTP 404 -> no tile
    assert download_cache.download_cached(f"{base}/missing.tif", cache) is None
    # Negative cache marker written
    assert list(cache.rglob("missing.tif.missing"))
    # No partial files left behind
    assert not list(cache.rglob("*.part"))


# --------------------------------------------------------------------------
# layers on the analysis grid
# --------------------------------------------------------------------------
def test_slope_from_downloaded_dem_matches_analytic_plane(
    tmp_path, tile_server
):
    """A DEM rising 6 km per degree of latitude gives a known slope.

    The slope is uniform over the grid.
    """
    # Served folder and URL
    root, base = tile_server
    # 1/3 arc-second, as USGS 3DEP
    step = 1 / 10800
    # Tile subset covering the test area
    rows = cols = int(0.12 / step)
    # Pixel-center latitudes
    lat_c = 29.86 - (np.arange(rows) + 0.5) * step
    # Z = 6000 m x (lat - 29)
    dem = np.repeat((6000.0 * (lat_c - 29.0))[:, None], cols, axis=1).astype(
        np.float32
    )
    # NAD83 like 3DEP
    write_geographic(
        root / "n30w094.tif",
        dem,
        -93.14,
        29.86,
        step,
        nodata=-999999.0,
        epsg=4269,
    )
    # 4 km grid at 5 m
    t, shape = _utm_grid(29.84, -93.12, 4000, 5.0)
    # Local "server"
    cfg = {"source": "usgs_3dep", "url_template": f"{base}/{{tile}}.tif"}
    # Assembled slope
    s = terrain_slope.slope_on_grid(cfg, t, shape, UTM, tmp_path / "cache")
    # Meters per degree of latitude near 29.8 N (WGS84)
    m_per_deg = 110860.0
    # ~3.1 degrees
    expected = np.degrees(np.arctan(6000.0 / m_per_deg))
    # Uniform plane slope everywhere
    assert np.nanmax(np.abs(s - expected)) < 0.05


def test_missing_dem_tile_gives_nan_slope_and_file_source(
    tmp_path, tile_server
):
    """No DEM tile -> NaN slope (warning, no crash).

    A local DEM file works without downloads.
    """
    # Empty server: every tile is a 404
    _, base = tile_server
    # 1 km grid
    t, shape = _utm_grid(29.84, -93.12, 1000, 10.0)
    s = terrain_slope.slope_on_grid(
        {"source": "usgs_3dep", "url_template": f"{base}/{{tile}}.tif"},
        t,
        shape,
        UTM,
        tmp_path,
    )
    # Nothing available
    assert np.all(np.isnan(s))
    flat = write_geographic(
        tmp_path / "dem.tif",
        np.full((300, 300), 5.0, np.float32),
        -93.13,
        29.85,
        1 / 10800,
    )
    s2 = terrain_slope.slope_on_grid(
        {"source": "file", "path": str(flat), "resolution_m": 10},
        t,
        shape,
        UTM,
        tmp_path,
    )
    # Flat local DEM -> zero slope
    np.testing.assert_allclose(s2, 0.0, atol=1e-6)
    # Disabled
    assert (
        terrain_slope.slope_on_grid(
            {"source": "none"}, t, shape, UTM, tmp_path
        )
        is None
    )
