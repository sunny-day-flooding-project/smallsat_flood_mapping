"""Tests for the analysis grid, resampling and UTM projection."""

# Array math
import numpy as np

# Test framework
import pytest

# Independent meridian-arc reference
from scipy import integrate

# Building blocks under test
from capella_flood.core import analysis_grid

# Raster types
from capella_flood.core.geotiff_io import Raster, TiffCRS, build_epsg_geokeys

# Test CRS
from conftest import UTM_EPSG

# UTM 15N
UTM = TiffCRS(build_epsg_geokeys(UTM_EPSG))
# Geographic
WGS84 = TiffCRS(build_epsg_geokeys(4326))
# WGS84 ellipsoid
A, F = 6378137.0, 1 / 298.257223563
# First eccentricity squared
E2 = F * (2 - F)


def _raster(data, x0, y0, res, crs=UTM, nodata=float("nan")):
    """North-up test raster."""
    return Raster(np.asarray(data), (x0, res, 0.0, y0, 0.0, -res), crs, nodata)


def snyder_forward(lat, lon, lon0):
    """Independent transverse Mercator (USGS PP 1395, eq.

    8-9 / 8-10), cm-accurate within a zone.
    """
    # UTM scale, second eccentricity squared
    k0, ep2 = 0.9996, E2 / (1 - E2)
    # Radians
    phi, lam = np.radians(lat), np.radians(lon - lon0)
    # Prime-vertical radius
    n = A / np.sqrt(1 - E2 * np.sin(phi) ** 2)
    # Snyder T and C
    t, c = np.tan(phi) ** 2, ep2 * np.cos(phi) ** 2
    # Snyder A
    a = np.cos(phi) * lam
    m = A * (
        (1 - E2 / 4 - 3 * E2**2 / 64 - 5 * E2**3 / 256) * phi
        - (3 * E2 / 8 + 3 * E2**2 / 32 + 45 * E2**3 / 1024) * np.sin(2 * phi)
        + (15 * E2**2 / 256 + 45 * E2**3 / 1024) * np.sin(4 * phi)
        # Meridian arc
        - (35 * E2**3 / 3072) * np.sin(6 * phi)
    )
    x = (
        k0
        * n
        * (
            a
            + (1 - t + c) * a**3 / 6
            + (5 - 18 * t + t**2 + 72 * c - 58 * ep2) * a**5 / 120
        )
    )
    y = k0 * (
        m
        + n
        * np.tan(phi)
        * (
            a**2 / 2
            + (5 - t + 9 * c + 4 * c**2) * a**4 / 24
            + (61 - 58 * t + t**2 + 600 * c - 330 * ep2) * a**6 / 720
        )
    )
    return 500000.0 + x, y


# --------------------------------------------------------------------------
# UTM projection
# --------------------------------------------------------------------------
def test_utm_zone_from_epsg():
    """326zz is north, 327zz south; other codes are rejected."""
    assert analysis_grid.utm_zone_from_epsg(32615) == (
        15,
        False,
    ) and analysis_grid.utm_zone_from_epsg(32718) == (18, True)
    # Zone 15 spans 96-90 W
    assert analysis_grid.utm_central_meridian(15) == -93.0
    with pytest.raises(ValueError):
        analysis_grid.utm_zone_from_epsg(4326)


def test_utm_origin_and_central_meridian_arc():
    """Equator on the CM is (500 km, 0).

    Northing on the CM is k0 x the meridian arc.
    """
    # Projection origin
    assert analysis_grid.latlon_to_utm(0.0, -93.0, 15) == pytest.approx(
        (500000.0, 0.0), abs=1e-6
    )
    # Several latitudes
    for lat in (10.0, 30.0, 60.0):
        # Exact arc
        arc, _ = integrate.quad(
            lambda p: A * (1 - E2) / (1 - E2 * np.sin(p) ** 2) ** 1.5,
            0,
            np.radians(lat),
        )
        # On the central meridian
        e, n = analysis_grid.latlon_to_utm(lat, -93.0, 15)
        # Mm accuracy
        assert e == pytest.approx(500000.0, abs=1e-6) and n == pytest.approx(
            0.9996 * arc, abs=1e-3
        )


def test_utm_matches_independent_series_across_zone():
    """Kruger series agrees with Snyder's series within 5 cm.

    Checked up to 3 degrees from the central meridian.
    """
    # Whole zone 15
    lat, lon = np.meshgrid(np.linspace(-60, 70, 14), np.linspace(-96, -90, 7))
    # Kruger
    e, n = analysis_grid.latlon_to_utm(lat, lon, 15)
    # Snyder
    es, ns = snyder_forward(lat, lon, -93.0)
    # Centimeter agreement
    assert np.max(np.abs(e - es)) < 0.05 and np.max(np.abs(n - ns)) < 0.05


@pytest.mark.parametrize("south", [False, True])
def test_utm_round_trip(rng, south):
    """inverse(forward(x)) returns the input to ~1e-8 degrees (~1 mm)."""
    # Hemisphere
    lat = rng.uniform(0, 70, 500) * (-1 if south else 1)
    # Zone 15
    lon = rng.uniform(-96, -90, 500)
    # Round trip
    back_lat, back_lon = analysis_grid.utm_to_latlon(
        *analysis_grid.latlon_to_utm(lat, lon, 15, south), 15, south
    )
    assert (
        np.max(np.abs(back_lat - lat)) < 1e-8
        and np.max(np.abs(back_lon - lon)) < 1e-8
    )


def test_utm_matches_pyproj_if_installed():
    """Cross-check against PROJ (skipped when pyproj is not installed)."""
    # Optional dependency
    pyproj = pytest.importorskip("pyproj")
    # PROJ reference
    tr = pyproj.Transformer.from_crs(4326, 32615, always_xy=True)
    # Sample points
    lon, lat = np.array([-95.9, -93.0, -90.2, -94.1]), np.array(
        [25.0, 29.8, 33.3, 48.0]
    )
    # PROJ coordinates
    e_ref, n_ref = tr.transform(lon, lat)
    # This module
    e, n = analysis_grid.latlon_to_utm(lat, lon, 15)
    # Within 2 mm
    assert (
        np.max(np.abs(e - e_ref)) < 0.002 and np.max(np.abs(n - n_ref)) < 0.002
    )


def test_grid_lonlat_bounds_contains_all_corners():
    """The lon/lat box of a UTM grid contains every corner of the grid."""
    # 8 km x 5 km grid
    t, shape = (400000.0, 10.0, 0.0, 3300000.0, 0.0, -10.0), (500, 800)
    # Box
    lon_min, lat_min, lon_max, lat_max = analysis_grid.grid_lonlat_bounds(
        t, shape, UTM_EPSG
    )
    # Corners
    for e, n in [
        (400000, 3300000),
        (408000, 3300000),
        (400000, 3295000),
        (408000, 3295000),
    ]:
        lat, lon = analysis_grid.utm_to_latlon(e, n, 15)
        assert lon_min <= lon <= lon_max and lat_min <= lat <= lat_max


# --------------------------------------------------------------------------
# common grid and resampling
# --------------------------------------------------------------------------
def test_compute_common_grid_is_intersection_at_coarsest_resolution():
    """Overlap of two footprints at the coarser of the two pixel sizes."""
    # 0..10 x 0..10, 1 m
    a = _raster(np.zeros((10, 10)), 0, 10, 1.0)
    # 2..10 x 4..12, 2 m
    b = _raster(np.zeros((4, 4)), 2, 12, 2.0)
    # Default resolution
    t, shape, _ = analysis_grid.compute_common_grid([a, b])
    # 2..10 x 4..10 at 2 m
    assert t == (2, 2.0, 0.0, 10, 0.0, -2.0) and shape == (3, 4)


def test_disjoint_footprints_raise():
    """Non-overlapping inputs cannot be aligned."""
    with pytest.raises(ValueError):
        analysis_grid.compute_common_grid(
            [
                _raster(np.zeros((2, 2)), 0, 2, 1.0),
                _raster(np.zeros((2, 2)), 10, 2, 1.0),
            ]
        )


def test_average_resampling_is_block_mean_and_skips_nodata():
    """Downsampling 1 m -> 2 m averages each 2x2 block of valid pixels."""
    # Source values
    data = np.arange(16, dtype=np.float32).reshape(4, 4)
    # Nodata inside the first block
    data[0, 0] = np.nan
    out = analysis_grid.resample(
        _raster(data, 0, 4, 1.0),
        (0, 2.0, 0, 4, 0, -2.0),
        (2, 2),
        method="average",
    ).data
    np.testing.assert_allclose(
        out,
        [
            [np.mean([1, 4, 5]), np.mean([2, 3, 6, 7])],
            # Block means
            [np.mean([8, 9, 12, 13]), np.mean([10, 11, 14, 15])],
        ],
    )


def test_identity_and_bilinear_resampling():
    """Same-grid resampling is the identity.

    Bilinear reproduces a linear ramp exactly.
    """
    # Linear in row and column
    ramp = np.add.outer(np.arange(8.0), 2 * np.arange(8.0))
    # 1 m grid
    r = _raster(ramp, 0, 8, 1.0)
    # Every method
    for method in ("nearest", "bilinear", "average"):
        np.testing.assert_allclose(
            analysis_grid.resample(
                r, r.transform, r.shape, method=method
            ).data,
            ramp,
            rtol=1e-6,
        )
    # Half-pixel shift
    shifted = analysis_grid.resample(
        r, (0.5, 1.0, 0, 7.5, 0, -1.0), (6, 6), method="bilinear"
    ).data
    # Center (i, j) -> source (i+.5, j+.5)
    np.testing.assert_allclose(shifted, ramp[0:6, 0:6] + 1.5, atol=1e-5)


def test_nearest_keeps_dtype_and_nodata():
    """Nearest resampling keeps integer classes and the nodata value."""
    # Classes with nodata
    r = _raster(np.array([[1, 2], [3, 255]], np.uint8), 0, 2, 1.0, nodata=255)
    # 2x upsampling
    out = analysis_grid.resample(
        r, (0, 0.5, 0, 2, 0, -0.5), (4, 4), method="nearest"
    )
    # Dtype and nodata kept
    assert out.data.dtype == np.uint8 and out.nodata == 255
    # Upper-left block
    np.testing.assert_array_equal(out.data[:2, :2], 1)
    # Nodata block stays nodata
    np.testing.assert_array_equal(out.data[2:, 2:], 255)


@pytest.mark.parametrize(
    "method,target_res",
    [("average", 1.0), ("average", 0.2), ("bilinear", 1.0)],
)
def test_streaming_resample_equals_in_memory(rng, method, target_res):
    """Strip-wise resampling equals whole-image resampling."""
    # Speckled intensity
    data = rng.gamma(4, 0.025, (300, 260)).astype(np.float32)
    # A nodata stripe
    data[50:60, 30:200] = np.nan
    # 0.35 m grid, like Capella spot GEO
    src = _raster(data, 1000.0, 5000.0, 0.35)
    # Target grid
    t, shape, _ = analysis_grid.compute_common_grid([src], target_res)
    # Reference (in memory)
    full = analysis_grid.resample(src, t, shape, method=method).data
    # Tiny strips
    stream = analysis_grid.resample_streaming(
        src, lambda a, b: data[a:b], t, shape, method, strip_rows=7
    )
    # Identical
    np.testing.assert_allclose(stream, full, rtol=1e-6, equal_nan=True)


def test_padded_grid_covers_original_with_margin():
    """The DEM-resolution grid covers the analysis grid plus a margin."""
    # 1 m grid
    t, shape = (400000.0, 1.0, 0.0, 3300000.0, 0.0, -1.0), (95, 130)
    # 10 m grid
    t2, shape2 = analysis_grid.padded_grid_at_resolution(
        t, shape, 10.0, margin_cells=2
    )
    # 2-cell margin
    assert t2[0] == 399980.0 and t2[3] == 3300020.0 and t2[1] == 10.0
    # Full coverage
    assert (
        t2[0] + shape2[1] * 10 >= 400130.0 + 20
        and t2[3] - shape2[0] * 10 <= 3299905.0 - 20
    )


# --------------------------------------------------------------------------
# geographic -> UTM warping
# --------------------------------------------------------------------------
def test_warp_lonlat_to_utm_bilinear_reproduces_linear_field():
    """A field linear in lon/lat is reproduced exactly.

    Checked at every UTM pixel center.
    """
    # Geographic raster origin and spacing
    lon0, lat0, step = -93.02, 29.82, 0.0005
    # Pixel-center latitudes
    lat_c = lat0 - (np.arange(100) + 0.5) * step
    # Pixel-center longitudes
    lon_c = lon0 + (np.arange(100) + 0.5) * step
    # Linear in lon / lat
    field = 1000 * lon_c[None, :] + 3000 * lat_c[:, None]
    # Geographic raster
    src = Raster(
        field.astype(np.float64),
        (lon0, step, 0.0, lat0, 0.0, -step),
        WGS84,
        None,
    )
    # Grid origin inside the raster
    e0, n0 = analysis_grid.latlon_to_utm(29.80, -93.00, 15)
    # 20 m UTM grid
    t = (float(e0), 20.0, 0.0, float(n0), 0.0, -20.0)
    # Warped
    out = analysis_grid.warp_lonlat_to_utm(
        src, t, (40, 40), UTM, "bilinear"
    ).data
    # Target centers
    ee, nn = np.meshgrid(
        t[0] + (np.arange(40) + 0.5) * 20, t[3] - (np.arange(40) + 0.5) * 20
    )
    # Their geographic coordinates
    lat, lon = analysis_grid.utm_to_latlon(ee, nn, 15)
    # Bilinear is exact for linear fields
    np.testing.assert_allclose(out, 1000 * lon + 3000 * lat, atol=1e-3)


def test_warp_lonlat_to_utm_nearest_places_block_correctly():
    """A labeled lon/lat box lands at its projected UTM position.

    Elsewhere stays the fill value.
    """
    # ~10 m geographic raster
    lon0, lat0, step = -93.01, 29.81, 0.0001
    # Background class 0
    data = np.zeros((200, 200), np.uint8)
    # Labeled box around (29.80, -93.00)
    data[80:120, 80:120] = 7
    # Geographic raster
    src = Raster(data, (lon0, step, 0.0, lat0, 0.0, -step), WGS84, 255)
    # Box center in UTM
    e, n = analysis_grid.latlon_to_utm(29.80, -93.00, 15)
    # 2 km x 2 km UTM grid around it
    t = (float(e) - 1000, 10.0, 0.0, float(n) + 1000, 0.0, -10.0)
    # Warped
    out = analysis_grid.warp_lonlat_to_utm(src, t, (200, 200), UTM, "nearest")
    # Box center
    assert out.data.dtype == np.uint8 and out.data[100, 100] == 7
    # Outside the box but inside the source
    assert out.data[100, 160] == 0
    # Outside the source: fill (nodata)
    assert out.data[0, 0] == 255
