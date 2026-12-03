"""Shared synthetic data for the test-suite.

Speckle is simulated as unit-mean gamma noise with shape ``L`` (``L``-look
intensity), so every expected value in the tests is known exactly.
"""

# Capella-style metadata
import json

# Array math
import numpy as np

# Fixtures
import pytest

# Building blocks under test
from capella_flood.core import geotiff_io

# Raster types
from capella_flood.core.geotiff_io import Raster, TiffCRS, build_epsg_geokeys

# UTM zone 15N, a plausible Gulf Coast CRS
UTM_EPSG = 32615
# Linear sigma0 values (-10, -25.2, -3 dB)
LAND, WATER, URBAN = 0.1, 0.003, 0.5


def speckle(shape, looks, rng):
    """Unit-mean L-look intensity speckle."""
    # Gamma(L, 1/L) has mean 1, variance 1/L
    return rng.gamma(looks, 1.0 / looks, shape)


def make_flood_scene(shape=(120, 120), looks=4, n_pre=2, seed=0):
    """Synthetic pre/post scene with permanent water, urban area and a flood.

    Returns
    -------
    dict
        ``pre`` (list of intensity images), ``post`` (intensity image),
        ``flood`` (true new water), ``water`` (permanent water),
        ``seasonality`` (JRC-like months of water).
    """
    # Reproducible noise
    rng = np.random.default_rng(seed)
    # Land everywhere
    base = np.full(shape, LAND)
    # Permanent water mask
    water = np.zeros(shape, bool)
    # A river band across the scene
    water[8:20, :] = True
    # Dark water
    base[water] = WATER
    # Bright town block
    base[90:110, 70:110] = URBAN
    # True flood extent
    flood = np.zeros(shape, bool)
    # Flooded field
    flood[40:80, 15:75] = True
    # Flood turns land into water
    post_truth = np.where(flood, WATER, base)
    # Reference scans
    pre = [base * speckle(shape, looks, rng) for _ in range(n_pre)]
    # Flood scan
    post = post_truth * speckle(shape, looks, rng)
    # JRC-like seasonality
    seasonality = np.where(water, 12, 0).astype(np.uint8)
    return dict(
        pre=pre, post=post, flood=flood, water=water, seasonality=seasonality
    )


def capella_metadata(scale_factor, incidence=35.0, pol="H", look="right"):
    """Minimal Capella extended-metadata dictionary."""
    return {
        "collect": {
            "image": {
                "scale_factor": scale_factor,
                "center_pixel": {"incidence_angle": incidence},
            },
            "radar": {
                "pointing": look,
                "transmit_polarization": pol,
                "receive_polarization": pol,
            },
            "state": {"direction": "ascending"},
            "start_timestamp": "2024-09-28T12:00:00Z",
        }
    }


def write_capella_geo(path, sigma0, scale_factor, transform, **meta_kwargs):
    """Write a Capella-like uint16 amplitude GeoTIFF.

    Intensity is stored as amplitude digital numbers, with Capella metadata
    embedded in the image description.
    """
    # DN = sqrt(sigma0) / SF
    dn = np.clip(np.round(np.sqrt(sigma0) / scale_factor), 1, 65535).astype(
        np.uint16
    )
    # Zero fill row, as outside a Capella footprint
    dn[0, :] = 0
    # Embedded JSON
    meta = json.dumps(capella_metadata(scale_factor, **meta_kwargs))
    # Raster object
    r = Raster(
        dn, transform, TiffCRS(build_epsg_geokeys(UTM_EPSG)), None, meta
    )
    # GeoTIFF on disk
    geotiff_io.write_raster(path, r, backend="tifffile")
    return path


def write_float(path, data, transform, nodata=float("nan")):
    """Write a float/int raster in the test CRS."""
    # Raster object
    r = Raster(
        np.asarray(data),
        transform,
        TiffCRS(build_epsg_geokeys(UTM_EPSG)),
        nodata,
    )
    # GeoTIFF on disk
    geotiff_io.write_raster(path, r, backend="tifffile")
    return path


def write_geographic(path, data, lon0, lat0, step, nodata=None, epsg=4326):
    """Write a north-up lat/lon raster.

    Its upper-left corner is at (lon0, lat0).
    """
    r = Raster(
        np.asarray(data),
        (lon0, step, 0.0, lat0, 0.0, -step),
        TiffCRS(build_epsg_geokeys(epsg)),
        nodata,
    )
    # Deflate-compressed GeoTIFF
    geotiff_io.write_raster(path, r, backend="tifffile")
    return path


@pytest.fixture(autouse=True)
def no_internet(monkeypatch):
    """Refuse every non-local HTTP request.

    Tests therefore never depend on (or hit) real web services.

    A test that forgets to point a data source at a local mock fails loudly
    instead of silently using live data.
    """
    # Error type raised by urlopen
    import urllib.error

    # Host extraction
    import urllib.parse

    # Function to guard
    import urllib.request

    # Original implementation
    real_urlopen = urllib.request.urlopen

    def guarded(request, *args, **kwargs):
        """Allow localhost only."""
        # Request object or string
        url = (
            request.full_url if hasattr(request, "full_url") else str(request)
        )
        # Target host
        host = urllib.parse.urlparse(url).hostname
        # Outside world
        if host not in ("127.0.0.1", "localhost"):
            raise AssertionError(
                f"test tried to reach the internet: {url[:120]}"
            )
        # Local mock servers
        return real_urlopen(request, *args, **kwargs)

    # Applies to capella_flood.core.terrain_slope too
    monkeypatch.setattr(urllib.request, "urlopen", guarded)


@pytest.fixture
def tile_server(tmp_path, monkeypatch):
    """Serve files from a temporary folder over HTTP on localhost.

    Yields ``(root_folder, base_url)``; unknown files return HTTP 404,
    like missing tiles on S3 / Swift.
    """
    # Bind the served directory
    import functools

    # Minimal HTTP server
    import http.server

    # Serve in the background
    import threading

    # Served folder
    root = tmp_path / "server"
    root.mkdir()
    # Never send local requests to a proxy
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    # Static files
    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(root)
    )
    # Keep test output quiet
    handler.log_message = lambda *a, **k: None
    # Free port
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    # Background thread
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield root, f"http://127.0.0.1:{server.server_address[1]}"
    # Stop serving
    server.shutdown()
    server.server_close()


@pytest.fixture
def rng():
    """Seeded random generator."""
    # Fixed seed for reproducibility
    return np.random.default_rng(12345)


@pytest.fixture
def scene():
    """Return the default synthetic flood scene."""
    # See make_flood_scene
    return make_flood_scene()
