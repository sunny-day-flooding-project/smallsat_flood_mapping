"""Tests for the water / elevation tile sources, downloads and grid assembly."""

import json  # rendering-rule parsing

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
    """JRC and 3DEP name tiles by the NW corner, Copernicus by the SW corner."""
    assert ancillary.tile_name("jrc_gsw", 20, -90) == "90W_30N"  # covers 90-80 W, 20-30 N
    assert ancillary.tile_name("jrc_gsw", -10, 70) == "70E_0N"  # covers 70-80 E, 10 S - 0
    assert ancillary.tile_name("usgs_3dep", 37, -103) == "n38w103"  # USGS metadata: W -103, N 38
    assert ancillary.tile_name("copernicus_glo30", 29, -91) == "Copernicus_DSM_COG_10_N29_00_W091_00_DEM"
    assert ancillary.tile_name("copernicus_glo30", -13, 5) == "Copernicus_DSM_COG_10_S13_00_E005_00_DEM"


def test_tiles_for_bbox_covers_box_without_extras():
    """Every intersecting tile is listed once; a box inside one tile gives one tile."""
    assert ancillary.tiles_for_bbox((-93.4, 29.5, -93.1, 29.9), 1) == [(29, -94)]  # single 1-degree tile
    assert sorted(ancillary.tiles_for_bbox((-94.2, 29.5, -93.8, 30.1), 1)) == [(29, -95), (29, -94), (30, -95), (30, -94)]
    assert ancillary.tiles_for_bbox((-94.2, 29.5, -93.8, 30.1), 10) == [(20, -100), (30, -100)]  # JRC rows


def test_tile_urls_use_templates():
    """Default templates produce the documented URLs; custom templates are honoured."""
    url = ancillary.tile_urls("usgs_3dep", (-102.9, 37.1, -102.8, 37.2))[0]  # one 3DEP tile
    assert url == ("https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/"
                   "n38w103/USGS_13_n38w103.tif")
    assert ancillary.tile_urls("jrc_gsw", (-85, 25, -84, 26), "http://x/{tile}.tif") == ["http://x/90W_30N.tif"]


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
def test_water_seasonality_mosaics_tiles_across_a_tile_edge(tmp_path, tile_server):
    """Two JRC-style tiles meeting at 90 W are both used; values land in the right place."""
    root, base = tile_server  # served folder and URL
    step = 0.001  # ~100 m test tiles (real JRC: 0.00025 deg)
    west = np.full((200, 200), 0, np.uint8)  # tile west of 90 W: no water
    west[100:, :] = 12  # southern half permanent water (lat < 29.9)
    east = np.full((200, 200), 3, np.uint8)  # tile east of 90 W: 3 months everywhere
    write_geographic(root / "seasonality_90W_30N.tif", east, -90.0, 30.0, step)  # east tile (NW corner -90, 30)
    write_geographic(root / "seasonality_100W_30N.tif", west, -90.2, 30.0, step)  # west tile ending at -90
    t, shape = _utm_grid(29.95, -90.05, 10000, 50.0)  # 10 km grid straddling 90 W
    zone_grid = (t, shape)  # grid in zone 15 (east edge of the zone)
    cfg = {"source": "jrc_gsw", "url_template": f"{base}/seasonality_{{tile}}.tif"}  # local "server"
    s = ancillary.water_seasonality(cfg, *zone_grid, UTM, tmp_path / "cache")  # assembled layer
    lat, lon = grid.utm_inverse(t[0] + (np.arange(shape[1]) + 0.5) * 50, np.full(shape[1], t[3] - 25), 15)  # top row
    assert np.all(s[0][lon > -89.99] == 3) and np.all(s[0][lon < -90.01] == 0)  # each side from its own tile
    lat_c, _ = grid.utm_inverse(np.full(shape[0], t[0] + 25), t[3] - (np.arange(shape[0]) + 0.5) * 50, 15)  # west col
    assert np.all(s[:, 0][lat_c < 29.89] == 12) and np.all(s[:, 0][lat_c > 29.91] == 0)  # water in the south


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


# --------------------------------------------------------------------------
# NOAA C-CAP image service (local mock of ArcGIS exportImage)
# --------------------------------------------------------------------------
CCAP_X0, CCAP_Y0 = 400000.0, 3305000.0  # upper-left corner of the test grid (UTM 15N)


def ccap_truth(x, y):
    """Synthetic C-CAP classes at UTM (x, y): water north of a shoreline, forest south, no data in the east."""
    classes = np.where(y > CCAP_Y0 - 30.5, 21, 11)  # open water | upland forest
    classes = np.where((y <= CCAP_Y0 - 30.5) & (x < CCAP_X0 + 12), 23, classes)  # estuarine aquatic bed
    return np.where(x > CCAP_X0 + 80, 0, classes).astype(np.uint8)  # outside coverage: background


@pytest.fixture
def ccap_server(tmp_path, monkeypatch):
    """Local exportImage endpoint; yields (endpoint URL, list of request query dicts, error switch)."""
    import http.server  # minimal HTTP server
    import threading  # serve in the background
    import urllib.parse  # parse queries

    from capella_flood.raster import Raster  # raster container
    from capella_flood import raster as rio  # GeoTIFF writer

    requests, state = [], {"error": False}  # recorded queries and failure switch
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")  # never send local requests to a proxy
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    class Handler(http.server.BaseHTTPRequestHandler):
        """Answer exportImage like ArcGIS: a GeoTIFF of the requested box and size."""

        def log_message(self, *args):  # keep test output quiet
            pass

        def do_GET(self):
            q = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).items()}  # query
            requests.append(q)  # record it
            if state["error"]:  # ArcGIS reports many errors as HTTP 200 + JSON
                body = b'{"error":{"code":400,"message":"Unable to complete operation."}}'
            else:
                xmin, ymin, xmax, ymax = map(float, q["bbox"].split(","))  # requested box
                w, h = map(int, q["size"].split(","))  # requested size
                dx, dy = (xmax - xmin) / w, (ymax - ymin) / h  # pixel size
                xs, ys = xmin + (np.arange(w) + 0.5) * dx, ymax - (np.arange(h) + 0.5) * dy  # pixel centres
                data = ccap_truth(*np.meshgrid(xs, ys))  # classes at the centres
                path = tmp_path / f"resp_{len(requests)}.tif"  # temporary response file
                rio.write_raster(path, Raster(data, (xmin, dx, 0, ymax, 0, -dy), UTM), backend="tifffile")  # GeoTIFF
                body = path.read_bytes()
            self.send_response(200)  # ArcGIS answers 200 even for errors
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)  # free port
    threading.Thread(target=server.serve_forever, daemon=True).start()  # background thread
    yield f"http://127.0.0.1:{server.server_address[1]}/ImageServer/exportImage", requests, state
    server.shutdown()  # stop serving
    server.server_close()


def test_ccap_to_seasonality_mapping():
    """Water classes 21-23 -> 12 months, other classes -> 0, background 0 -> 255 (no data)."""
    np.testing.assert_array_equal(ancillary.ccap_to_seasonality(np.array([21, 22, 23, 11, 19, 0], np.uint8)),
                                  [12, 12, 12, 0, 0, 255])


def test_ccap_blocks_assemble_onto_the_grid(tmp_path, ccap_server):
    """Blocked requests reproduce the classes at every grid pixel, with the documented parameters."""
    url, requests, _ = ccap_server  # mock endpoint
    t, shape = (CCAP_X0, 1.0, 0.0, CCAP_Y0, 0.0, -1.0), (70, 90)  # 1 m grid
    cfg = {"url": url, "max_block": (30, 40)}  # small blocks: 3 x 3 requests
    classes = ancillary.ccap_classes(cfg, t, shape, UTM, tmp_path / "cache")  # assembled layer
    xs, ys = CCAP_X0 + np.arange(90) + 0.5, CCAP_Y0 - np.arange(70) - 0.5  # grid pixel centres
    np.testing.assert_array_equal(classes, ccap_truth(*np.meshgrid(xs, ys)))  # exact, block seams included
    assert len(requests) == 9  # 3 row blocks x 3 column blocks
    q = requests[0]  # first request
    assert q["bboxSR"] == q["imageSR"] == "32615" and q["size"] == "40,30" and q["f"] == "image"  # grid geometry
    assert q["interpolation"] == "RSP_NearestNeighbor" and q["adjustAspectRatio"] == "false"  # no class blending
    assert json.loads(q["renderingRule"]) == {"rasterFunction": "None"} and q["compression"] == "LZ77"  # raw codes
    ancillary.ccap_classes(cfg, t, shape, UTM, tmp_path / "cache")  # same request again
    assert len(requests) == 9  # served entirely from the cache


def test_ccap_water_layer_and_service_errors(tmp_path, ccap_server, caplog):
    """water.source: ccap gives water/land/no-data codes; a service error is raised, logged and not cached."""
    url, requests, state = ccap_server  # mock endpoint
    t, shape = (CCAP_X0, 2.0, 0.0, CCAP_Y0, 0.0, -2.0), (40, 50)  # 2 m grid
    with caplog.at_level("INFO", logger="capella_flood"):
        s = ancillary.water_seasonality({"source": "ccap", "url": url}, t, shape, UTM, tmp_path / "c1")
    assert s[0, 0] == 12 and s[-1, 10] == 0 and s[0, -1] == 255  # water / forest / outside coverage
    assert any("C-CAP 1 m land cover" in r.message for r in caplog.records)  # request summary logged
    assert any("water layer (ccap)" in r.message for r in caplog.records)  # coverage statistics logged
    state["error"] = True  # the service now fails
    with pytest.raises(RuntimeError, match="Unable to complete operation"):
        ancillary.ccap_classes({"url": url}, t, shape, UTM, tmp_path / "c2")
    assert not list((tmp_path / "c2").rglob("*.tif"))  # the error document was not cached


def test_auto_water_uses_ccap_then_fills_gaps_with_jrc(tmp_path, ccap_server, tile_server, caplog):
    """source: auto takes C-CAP where it has data and JRC elsewhere; a failing C-CAP falls back to JRC."""
    url, _, state = ccap_server  # mock C-CAP endpoint
    root, base = tile_server  # JRC tile server
    lat, lon = grid.utm_inverse(CCAP_X0, CCAP_Y0, 15)  # grid corner in degrees
    write_geographic(root / "seasonality_100W_30N.tif", np.full((300, 300), 7, np.uint8),
                     float(lon) - 0.01, float(lat) + 0.01, 0.0001)  # JRC-like tile: 7 months everywhere
    cfg = {"source": "auto", "url": url, "url_template": f"{base}/seasonality_{{tile}}.tif",  # C-CAP and JRC
           "naip": {"url": f"{base}/no_naip/ImageServer/exportImage"}}  # local NAIP stand-in: 404, no imagery
    t, shape = (CCAP_X0, 2.0, 0.0, CCAP_Y0, 0.0, -2.0), (40, 60)  # 2 m grid; C-CAP ends at x = X0 + 80 m
    s = ancillary.water_seasonality(cfg, t, shape, UTM, tmp_path / "c1")  # combined layer
    assert s[0, 0] == 12 and s[-1, 10] == 0  # C-CAP water / land where C-CAP has data
    assert np.all(s[:, 41:] == 7)  # east of the C-CAP coverage: JRC values
    state["error"] = True  # C-CAP now fails
    with caplog.at_level("WARNING", logger="capella_flood"):
        s2 = ancillary.water_seasonality(cfg, t, shape, UTM, tmp_path / "c2")  # fresh cache
    assert np.all(s2 == 7)  # C-CAP failed, NAIP has no imagery here: JRC everywhere
    assert any("C-CAP request failed" in r.message for r in caplog.records)  # failure explained
