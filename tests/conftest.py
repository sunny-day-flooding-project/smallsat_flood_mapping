"""Shared synthetic data for the test-suite.

Speckle is simulated as unit-mean gamma noise with shape ``L`` (``L``-look
intensity), so every expected value in the tests is known exactly.
"""

import json  # Capella-style metadata

import numpy as np  # array maths
import pytest  # fixtures

from capella_flood import raster  # GeoTIFF writer
from capella_flood.raster import Raster, TiffCRS, make_epsg_geokeys  # raster types

UTM_EPSG = 32615  # UTM zone 15N, a plausible Gulf Coast CRS
LAND, WATER, URBAN = 0.1, 0.003, 0.5  # linear sigma0 values (-10, -25.2, -3 dB)


def speckle(shape, looks, rng):
    """Unit-mean L-look intensity speckle."""
    return rng.gamma(looks, 1.0 / looks, shape)  # Gamma(L, 1/L) has mean 1, variance 1/L


def make_flood_scene(shape=(120, 120), looks=4, n_pre=2, seed=0):
    """Synthetic pre/post scene with permanent water, urban area and a flood.

    Returns
    -------
    dict
        ``pre`` (list of intensity images), ``post`` (intensity image),
        ``flood`` (true new water), ``water`` (permanent water),
        ``seasonality`` (JRC-like months of water).
    """
    rng = np.random.default_rng(seed)  # reproducible noise
    base = np.full(shape, LAND)  # land everywhere
    water = np.zeros(shape, bool)  # permanent water mask
    water[8:20, :] = True  # a river band across the scene
    base[water] = WATER  # dark water
    base[90:110, 70:110] = URBAN  # bright town block
    flood = np.zeros(shape, bool)  # true flood extent
    flood[40:80, 15:75] = True  # flooded field
    post_truth = np.where(flood, WATER, base)  # flood turns land into water
    pre = [base * speckle(shape, looks, rng) for _ in range(n_pre)]  # reference scans
    post = post_truth * speckle(shape, looks, rng)  # flood scan
    seasonality = np.where(water, 12, 0).astype(np.uint8)  # JRC-like seasonality
    return dict(pre=pre, post=post, flood=flood, water=water, seasonality=seasonality)


def capella_metadata(scale_factor, incidence=35.0, pol="H", look="right"):
    """Minimal Capella extended-metadata dictionary."""
    return {"collect": {"image": {"scale_factor": scale_factor, "center_pixel": {"incidence_angle": incidence}},
                        "radar": {"pointing": look, "transmit_polarization": pol, "receive_polarization": pol},
                        "state": {"direction": "ascending"}, "start_timestamp": "2024-09-28T12:00:00Z"}}


def write_capella_geo(path, sigma0, scale_factor, transform, **meta_kwargs):
    """Write intensity as a Capella-like uint16 amplitude GeoTIFF with embedded metadata."""
    dn = np.clip(np.round(np.sqrt(sigma0) / scale_factor), 1, 65535).astype(np.uint16)  # DN = sqrt(sigma0) / SF
    dn[0, :] = 0  # zero fill row, as outside a Capella footprint
    meta = json.dumps(capella_metadata(scale_factor, **meta_kwargs))  # embedded JSON
    r = Raster(dn, transform, TiffCRS(make_epsg_geokeys(UTM_EPSG)), None, meta)  # raster object
    raster.write_raster(path, r, backend="tifffile")  # GeoTIFF on disk
    return path


def write_float(path, data, transform, nodata=float("nan")):
    """Write a float/int raster in the test CRS."""
    r = Raster(np.asarray(data), transform, TiffCRS(make_epsg_geokeys(UTM_EPSG)), nodata)  # raster object
    raster.write_raster(path, r, backend="tifffile")  # GeoTIFF on disk
    return path


def write_geographic(path, data, lon0, lat0, step, nodata=None, epsg=4326):
    """Write a north-up lat/lon raster whose upper-left corner is (lon0, lat0)."""
    r = Raster(np.asarray(data), (lon0, step, 0.0, lat0, 0.0, -step), TiffCRS(make_epsg_geokeys(epsg)), nodata)
    raster.write_raster(path, r, backend="tifffile")  # deflate-compressed GeoTIFF
    return path


@pytest.fixture(autouse=True)
def no_internet(monkeypatch):
    """Refuse every non-local HTTP request so tests never depend on (or hit) real web services.

    A test that forgets to point a data source at a local mock fails loudly
    instead of silently using live data.
    """
    import urllib.error  # error type raised by urlopen
    import urllib.parse  # host extraction
    import urllib.request  # function to guard

    real_urlopen = urllib.request.urlopen  # original implementation

    def guarded(request, *args, **kwargs):
        """Allow localhost only."""
        url = request.full_url if hasattr(request, "full_url") else str(request)  # Request object or string
        host = urllib.parse.urlparse(url).hostname  # target host
        if host not in ("127.0.0.1", "localhost"):  # outside world
            raise AssertionError(f"test tried to reach the internet: {url[:120]}")
        return real_urlopen(request, *args, **kwargs)  # local mock servers

    monkeypatch.setattr(urllib.request, "urlopen", guarded)  # applies to capella_flood.ancillary too


@pytest.fixture
def tile_server(tmp_path, monkeypatch):
    """Serve files from a temporary folder over HTTP on localhost.

    Yields ``(root_folder, base_url)``; unknown files return HTTP 404,
    like missing tiles on S3 / Swift.
    """
    import functools  # bind the served directory
    import http.server  # minimal HTTP server
    import threading  # serve in the background

    root = tmp_path / "server"  # served folder
    root.mkdir()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")  # never send local requests to a proxy
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))  # static files
    handler.log_message = lambda *a, **k: None  # keep test output quiet
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)  # free port
    thread = threading.Thread(target=server.serve_forever, daemon=True)  # background thread
    thread.start()
    yield root, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()  # stop serving
    server.server_close()


@pytest.fixture
def rng():
    """Seeded random generator."""
    return np.random.default_rng(12345)  # fixed seed for reproducibility


@pytest.fixture
def scene():
    """Default synthetic flood scene."""
    return make_flood_scene()  # see make_flood_scene
