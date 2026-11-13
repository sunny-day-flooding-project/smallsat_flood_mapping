"""Tests for the NAIP NDWI water source and the auto source order (C-CAP -> NAIP -> JRC)."""

import json  # rendering-rule parsing

import numpy as np  # array maths
import pytest  # test framework
import tifffile  # 4-band GeoTIFF responses

from capella_flood import ancillary, grid, raster  # modules under test
from capella_flood.raster import Raster, TiffCRS, make_epsg_geokeys  # raster types
from conftest import UTM_EPSG, write_geographic  # helpers

UTM = TiffCRS(make_epsg_geokeys(UTM_EPSG))  # UTM 15N
X0, Y0 = 400000.0, 3305000.0  # upper-left corner of the test grids
WATER, VEG, URBAN, SHADOW = (70, 15), (90, 160), (100, 95), (20, 5)  # (green, NIR) DNs; NDWI 0.65 / -0.28 / 0.03 / 0.6


def naip_truth(x, y, with_water=True):
    """Synthetic NAIP (green, NIR) at UTM (x, y) and the true water mask."""
    water = (y > Y0 - 40.5) & with_water  # open water in the north
    boat = water & (np.abs(x - X0 - 30) < 2) & (np.abs(y - Y0 + 20) < 2)  # 4 m x 4 m bright boat on the water
    urban = ~water & (x > X0 + 40) & (x < X0 + 70) & (y < Y0 - 60)  # car park / roofs, NDWI ~ 0
    shadow = ~water & (np.abs(x - X0 - 15) < 2.5) & (np.abs(y - Y0 + 75) < 2.5)  # 5 m x 5 m tree shadow
    green = np.select([boat, water, urban, shadow], [VEG[0], WATER[0], URBAN[0], SHADOW[0]], VEG[0])  # green DN
    nir = np.select([boat, water, urban, shadow], [VEG[1], WATER[1], URBAN[1], SHADOW[1]], VEG[1])  # NIR DN
    outside = x > X0 + 90  # beyond the imagery: zeros
    green, nir = np.where(outside, 0, green), np.where(outside, 0, nir)  # no imagery
    return green.astype(np.uint8), nir.astype(np.uint8), water, outside


@pytest.fixture
def services(tmp_path, monkeypatch):
    """Mock ArcGIS exportImage endpoints: C-CAP (no coverage) and NAIP (4-band R, G, B, NIR)."""
    import http.server  # minimal HTTP server
    import threading  # serve in the background
    import urllib.parse  # parse queries

    state = {"naip_error": False, "with_water": True, "requests": []}  # switches and recorded queries
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")  # never send local requests to a proxy
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    class Handler(http.server.BaseHTTPRequestHandler):
        """Answer exportImage like ArcGIS for the requested box and size."""

        def log_message(self, *args):  # keep test output quiet
            pass

        def do_GET(self):
            url = urllib.parse.urlparse(self.path)  # path + query
            q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}  # query
            state["requests"].append((url.path, q))  # record it
            size = max(map(int, q["size"].split(",")))  # larger side of the request
            if "naip" in url.path and state.get("max_px") and size > state["max_px"]:  # server time-out
                self.send_response(500)  # ArcGIS answers large failing exports with HTTP 500
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if "naip" in url.path and state["naip_error"]:  # ArcGIS errors arrive as HTTP 200 + JSON
                body = b'{"error":{"code":500,"message":"Error exporting image"}}'
            else:
                xmin, ymin, xmax, ymax = map(float, q["bbox"].split(","))  # requested box
                w, h = map(int, q["size"].split(","))  # requested size
                dx, dy = (xmax - xmin) / w, (ymax - ymin) / h  # pixel size
                x, y = np.meshgrid(xmin + (np.arange(w) + 0.5) * dx, ymax - (np.arange(h) + 0.5) * dy)  # centres
                t = (xmin, dx, 0, ymax, 0, -dy)  # response transform
                tags = raster._geotiff_tags(Raster(np.zeros((1, 1), np.uint8), t, UTM), np.uint8)  # georeferencing
                path = tmp_path / f"resp_{len(state['requests'])}.tif"  # temporary response file
                if "naip" in url.path:  # 4 bands, pixel-interleaved
                    green, nir, _, _ = naip_truth(x, y, state["with_water"])
                    data = np.stack([green, green, green, nir], axis=-1)  # R, G, B, NIR (R/B unused)
                    tifffile.imwrite(path, data, photometric="minisblack", planarconfig="contig",
                                     compression="zlib", extratags=tags, metadata=None)
                else:  # C-CAP: background everywhere (no coverage, as in North Carolina)
                    tifffile.imwrite(path, np.zeros((h, w), np.uint8), compression="zlib", extratags=tags,
                                     metadata=None)
                body = path.read_bytes()
            self.send_response(200)  # ArcGIS answers 200 even for errors
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)  # free port
    threading.Thread(target=server.serve_forever, daemon=True).start()  # background thread
    base = f"http://127.0.0.1:{server.server_address[1]}"  # server root
    yield f"{base}/ccap/ImageServer/exportImage", f"{base}/naip/ImageServer/exportImage", state
    server.shutdown()  # stop serving
    server.server_close()


def _grid(res=1.0, rows=100, cols=110):
    """Test grid starting at (X0, Y0)."""
    return (X0, res, 0.0, Y0, 0.0, -res), (rows, cols)


def test_naip_water_matches_truth_and_handles_hard_cases(tmp_path, services):
    """Water follows the 1 m shoreline; urban (NDWI ~0) and a shadow stay land; a boat is filled; no-imagery = 255."""
    _, naip_url, state = services  # mock endpoints
    t, shape = _grid()  # 1 m grid, 100 x 110 m
    cfg = {"url": naip_url, "max_block": (40, 50), "min_area_m2": 50.0}  # small blocks: 3 x 3 requests
    s = ancillary.naip_water(cfg, t, shape, UTM, tmp_path / "cache")  # months-of-water codes
    x, y = np.meshgrid(X0 + np.arange(110) + 0.5, Y0 - np.arange(100) - 0.5)  # pixel centres
    _, _, water, outside = naip_truth(x, y)  # truth
    assert np.all(s[outside] == ancillary.WATER_NODATA)  # no imagery -> no data
    inside = ~outside  # pixels with imagery
    np.testing.assert_array_equal(s[inside] == 12, water[inside])  # exact water mask incl. the boat (filled)
    assert len(state["requests"]) == 9  # blocks
    q = state["requests"][0][1]  # first request
    assert q["interpolation"] == "RSP_BilinearInterpolation" and json.loads(q["renderingRule"]) == {"rasterFunction": "None"}
    assert q["bboxSR"] == q["imageSR"] == str(UTM_EPSG) and q["size"] == "50,40"  # grid geometry


def test_otsu_threshold_never_below_zero_in_a_dry_scene(tmp_path, services, caplog):
    """Without water, Otsu would split vegetation from urban; the bounded threshold keeps urban as land."""
    _, naip_url, state = services  # mock endpoints
    state["with_water"] = False  # vegetation + urban only
    t, shape = _grid()  # 1 m grid
    with caplog.at_level("INFO", logger="capella_flood"):
        s = ancillary.naip_water({"url": naip_url}, t, shape, UTM, tmp_path / "cache")  # codes
    assert not np.any(s == 12)  # no water anywhere
    msg = next(r.message for r in caplog.records if "Otsu threshold" in r.message)  # threshold report
    assert "using 0.100" in msg  # clamped to the lower bound


def test_fixed_ndwi_threshold(tmp_path, services):
    """A fixed threshold is honoured (0.7 is above the water NDWI, so nothing is water)."""
    _, naip_url, _ = services  # mock endpoints
    t, shape = _grid()  # 1 m grid
    s = ancillary.naip_water({"url": naip_url, "ndwi_threshold": 0.7}, t, shape, UTM, tmp_path / "cache")
    assert not np.any(s == 12)


def test_auto_order_ccap_then_naip_then_jrc(tmp_path, services, tile_server, caplog):
    """auto: C-CAP has no data -> NAIP fills it; where NAIP has no imagery or fails, JRC fills the rest."""
    ccap_url, naip_url, state = services  # mock endpoints
    root, base = tile_server  # JRC tile server
    lat, lon = grid.utm_inverse(X0, Y0, 15)  # grid corner in degrees
    write_geographic(root / "seasonality_100W_30N.tif", np.full((300, 300), 7, np.uint8),
                     float(lon) - 0.01, float(lat) + 0.01, 0.0001)  # JRC-like tile: 7 months everywhere
    cfg = {"source": "auto", "url": ccap_url, "url_template": f"{base}/seasonality_{{tile}}.tif",
           "naip": {"url": naip_url, "min_area_m2": 50.0}}  # all three sources
    t, shape = _grid()  # 1 m grid
    with caplog.at_level("INFO", logger="capella_flood"):
        s = ancillary.water_seasonality(cfg, t, shape, UTM, tmp_path / "c1")  # combined layer
    assert s[0, 0] == 12 and s[-1, 10] == 0  # NAIP water / land where C-CAP is empty
    assert np.all(s[:, 91:] == 7)  # beyond the NAIP imagery: JRC
    assert any("filling the rest with NAIP NDWI" in r.message for r in caplog.records)  # explained
    state["naip_error"] = True  # NAIP now fails
    caplog.clear()
    with caplog.at_level("WARNING", logger="capella_flood"):
        s2 = ancillary.water_seasonality(cfg, t, shape, UTM, tmp_path / "c2")  # fresh cache
    assert np.all(s2 == 7) and any("NAIP request failed" in r.message for r in caplog.records)  # JRC everywhere


def test_failing_large_requests_are_split_until_they_succeed(tmp_path, services, monkeypatch, caplog):
    """HTTP 500 for requests over 30 px: blocks are split into quarters and the result is still exact."""
    _, naip_url, state = services  # mock endpoints
    state["max_px"] = 30  # the server fails on anything larger
    monkeypatch.setattr(ancillary, "MIN_BLOCK", 10)  # allow splitting below the production minimum
    monkeypatch.setattr(ancillary.time, "sleep", lambda s: None)  # no back-off waits in the test
    t, shape = _grid()  # 100 x 110 px grid
    with caplog.at_level("WARNING", logger="capella_flood"):
        s = ancillary.naip_water({"url": naip_url, "max_block": (100, 110), "min_area_m2": 50.0},
                                 t, shape, UTM, tmp_path / "cache")  # one big request that must be split
    x, y = np.meshgrid(X0 + np.arange(110) + 0.5, Y0 - np.arange(100) - 0.5)  # pixel centres
    _, _, water, outside = naip_truth(x, y)  # truth
    np.testing.assert_array_equal(s[~outside] == 12, water[~outside])  # exact despite the failures
    assert any("retrying as 4 smaller request(s)" in r.message for r in caplog.records)  # splitting logged
    sizes = [max(map(int, q["size"].split(","))) for _, q in state["requests"] if q.get("size")]  # request sizes
    assert max(s for s in sizes if s <= 30) <= 30 and min(sizes) > 10  # succeeded at <= 30 px, never below 10


def test_blocks_without_sar_data_are_not_requested(tmp_path, services):
    """Only blocks overlapping the needed area are requested."""
    _, naip_url, state = services  # mock endpoints
    t, shape = _grid()  # 100 x 110 px grid
    needed = np.zeros(shape, bool)  # SAR data only in the upper-left corner
    needed[:20, :20] = True
    s = ancillary.naip_water({"url": naip_url, "max_block": (50, 55)}, t, shape, UTM, tmp_path / "cache", needed)
    assert len(state["requests"]) == 1  # 1 of 4 blocks requested
    assert np.all(s[60:, 60:] == ancillary.WATER_NODATA)  # unrequested area has no data
