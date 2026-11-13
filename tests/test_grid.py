"""Tests for the analysis grid, resampling and UTM projection."""

import numpy as np  # array maths
import pytest  # test framework
from scipy import integrate  # independent meridian-arc reference

from capella_flood import grid  # module under test
from capella_flood.raster import Raster, TiffCRS, make_epsg_geokeys  # raster types
from conftest import UTM_EPSG  # test CRS

UTM = TiffCRS(make_epsg_geokeys(UTM_EPSG))  # UTM 15N
WGS84 = TiffCRS(make_epsg_geokeys(4326))  # geographic
A, F = 6378137.0, 1 / 298.257223563  # WGS84 ellipsoid
E2 = F * (2 - F)  # first eccentricity squared


def _raster(data, x0, y0, res, crs=UTM, nodata=float("nan")):
    """North-up test raster."""
    return Raster(np.asarray(data), (x0, res, 0.0, y0, 0.0, -res), crs, nodata)


def snyder_forward(lat, lon, lon0):
    """Independent transverse Mercator (USGS PP 1395, eq. 8-9 / 8-10), cm-accurate within a zone."""
    k0, ep2 = 0.9996, E2 / (1 - E2)  # UTM scale, second eccentricity squared
    phi, lam = np.radians(lat), np.radians(lon - lon0)  # radians
    n = A / np.sqrt(1 - E2 * np.sin(phi) ** 2)  # prime-vertical radius
    t, c = np.tan(phi) ** 2, ep2 * np.cos(phi) ** 2  # Snyder T and C
    a = np.cos(phi) * lam  # Snyder A
    m = A * ((1 - E2 / 4 - 3 * E2 ** 2 / 64 - 5 * E2 ** 3 / 256) * phi
             - (3 * E2 / 8 + 3 * E2 ** 2 / 32 + 45 * E2 ** 3 / 1024) * np.sin(2 * phi)
             + (15 * E2 ** 2 / 256 + 45 * E2 ** 3 / 1024) * np.sin(4 * phi)
             - (35 * E2 ** 3 / 3072) * np.sin(6 * phi))  # meridian arc
    x = k0 * n * (a + (1 - t + c) * a ** 3 / 6 + (5 - 18 * t + t ** 2 + 72 * c - 58 * ep2) * a ** 5 / 120)
    y = k0 * (m + n * np.tan(phi) * (a ** 2 / 2 + (5 - t + 9 * c + 4 * c ** 2) * a ** 4 / 24
                                    + (61 - 58 * t + t ** 2 + 600 * c - 330 * ep2) * a ** 6 / 720))
    return 500000.0 + x, y


# --------------------------------------------------------------------------
# UTM projection
# --------------------------------------------------------------------------
def test_utm_zone_from_epsg():
    """326zz is north, 327zz south; other codes are rejected."""
    assert grid.utm_zone_from_epsg(32615) == (15, False) and grid.utm_zone_from_epsg(32718) == (18, True)
    assert grid.central_meridian(15) == -93.0  # zone 15 spans 96-90 W
    with pytest.raises(ValueError):
        grid.utm_zone_from_epsg(4326)


def test_utm_origin_and_central_meridian_arc():
    """Equator on the CM is (500 km, 0); northing on the CM is k0 x the meridian arc."""
    assert grid.utm_forward(0.0, -93.0, 15) == pytest.approx((500000.0, 0.0), abs=1e-6)  # projection origin
    for lat in (10.0, 30.0, 60.0):  # several latitudes
        arc, _ = integrate.quad(lambda p: A * (1 - E2) / (1 - E2 * np.sin(p) ** 2) ** 1.5, 0, np.radians(lat))  # exact arc
        e, n = grid.utm_forward(lat, -93.0, 15)  # on the central meridian
        assert e == pytest.approx(500000.0, abs=1e-6) and n == pytest.approx(0.9996 * arc, abs=1e-3)  # mm accuracy


def test_utm_matches_independent_series_across_zone():
    """Kruger series agrees with Snyder's series within 5 cm up to 3 degrees from the CM."""
    lat, lon = np.meshgrid(np.linspace(-60, 70, 14), np.linspace(-96, -90, 7))  # whole zone 15
    e, n = grid.utm_forward(lat, lon, 15)  # Kruger
    es, ns = snyder_forward(lat, lon, -93.0)  # Snyder
    assert np.max(np.abs(e - es)) < 0.05 and np.max(np.abs(n - ns)) < 0.05  # centimetre agreement


@pytest.mark.parametrize("south", [False, True])
def test_utm_round_trip(rng, south):
    """inverse(forward(x)) returns the input to ~1e-8 degrees (~1 mm)."""
    lat = rng.uniform(0, 70, 500) * (-1 if south else 1)  # hemisphere
    lon = rng.uniform(-96, -90, 500)  # zone 15
    back_lat, back_lon = grid.utm_inverse(*grid.utm_forward(lat, lon, 15, south), 15, south)  # round trip
    assert np.max(np.abs(back_lat - lat)) < 1e-8 and np.max(np.abs(back_lon - lon)) < 1e-8


def test_utm_matches_pyproj_if_installed():
    """Cross-check against PROJ (skipped when pyproj is not installed)."""
    pyproj = pytest.importorskip("pyproj")  # optional dependency
    tr = pyproj.Transformer.from_crs(4326, 32615, always_xy=True)  # PROJ reference
    lon, lat = np.array([-95.9, -93.0, -90.2, -94.1]), np.array([25.0, 29.8, 33.3, 48.0])  # sample points
    e_ref, n_ref = tr.transform(lon, lat)  # PROJ coordinates
    e, n = grid.utm_forward(lat, lon, 15)  # this module
    assert np.max(np.abs(e - e_ref)) < 0.002 and np.max(np.abs(n - n_ref)) < 0.002  # within 2 mm


def test_grid_lonlat_bounds_contains_all_corners():
    """The lon/lat box of a UTM grid contains every corner of the grid."""
    t, shape = (400000.0, 10.0, 0.0, 3300000.0, 0.0, -10.0), (500, 800)  # 8 km x 5 km grid
    lon_min, lat_min, lon_max, lat_max = grid.grid_lonlat_bounds(t, shape, UTM_EPSG)  # box
    for e, n in [(400000, 3300000), (408000, 3300000), (400000, 3295000), (408000, 3295000)]:  # corners
        lat, lon = grid.utm_inverse(e, n, 15)
        assert lon_min <= lon <= lon_max and lat_min <= lat <= lat_max


# --------------------------------------------------------------------------
# common grid and resampling
# --------------------------------------------------------------------------
def test_common_grid_is_intersection_at_coarsest_resolution():
    """Overlap of two footprints at the coarser of the two pixel sizes."""
    a = _raster(np.zeros((10, 10)), 0, 10, 1.0)  # 0..10 x 0..10, 1 m
    b = _raster(np.zeros((4, 4)), 2, 12, 2.0)  # 2..10 x 4..12, 2 m
    t, shape, _ = grid.common_grid([a, b])  # default resolution
    assert t == (2, 2.0, 0.0, 10, 0.0, -2.0) and shape == (3, 4)  # 2..10 x 4..10 at 2 m


def test_disjoint_footprints_raise():
    """Non-overlapping inputs cannot be aligned."""
    with pytest.raises(ValueError):
        grid.common_grid([_raster(np.zeros((2, 2)), 0, 2, 1.0), _raster(np.zeros((2, 2)), 10, 2, 1.0)])


def test_average_resampling_is_block_mean_and_skips_nodata():
    """Downsampling 1 m -> 2 m averages each 2x2 block of valid pixels."""
    data = np.arange(16, dtype=np.float32).reshape(4, 4)  # source values
    data[0, 0] = np.nan  # nodata inside the first block
    out = grid.resample(_raster(data, 0, 4, 1.0), (0, 2.0, 0, 4, 0, -2.0), (2, 2), method="average").data
    np.testing.assert_allclose(out, [[np.mean([1, 4, 5]), np.mean([2, 3, 6, 7])],
                                     [np.mean([8, 9, 12, 13]), np.mean([10, 11, 14, 15])]])  # block means


def test_identity_and_bilinear_resampling():
    """Same-grid resampling is the identity; bilinear reproduces a linear ramp exactly."""
    ramp = np.add.outer(np.arange(8.0), 2 * np.arange(8.0))  # linear in row and column
    r = _raster(ramp, 0, 8, 1.0)  # 1 m grid
    for method in ("nearest", "bilinear", "average"):  # every method
        np.testing.assert_allclose(grid.resample(r, r.transform, r.shape, method=method).data, ramp, rtol=1e-6)
    shifted = grid.resample(r, (0.5, 1.0, 0, 7.5, 0, -1.0), (6, 6), method="bilinear").data  # half-pixel shift
    np.testing.assert_allclose(shifted, ramp[0:6, 0:6] + 1.5, atol=1e-5)  # centre (i, j) -> source (i+.5, j+.5)


def test_nearest_keeps_dtype_and_nodata():
    """Nearest resampling keeps integer classes and the nodata value."""
    r = _raster(np.array([[1, 2], [3, 255]], np.uint8), 0, 2, 1.0, nodata=255)  # classes with nodata
    out = grid.resample(r, (0, 0.5, 0, 2, 0, -0.5), (4, 4), method="nearest")  # 2x upsampling
    assert out.data.dtype == np.uint8 and out.nodata == 255  # dtype and nodata kept
    np.testing.assert_array_equal(out.data[:2, :2], 1)  # upper-left block
    np.testing.assert_array_equal(out.data[2:, 2:], 255)  # nodata block stays nodata


@pytest.mark.parametrize("method,target_res", [("average", 1.0), ("average", 0.2), ("bilinear", 1.0)])
def test_streaming_resample_equals_in_memory(rng, method, target_res):
    """Strip-wise resampling gives the same result as resampling the whole image at once."""
    data = rng.gamma(4, 0.025, (300, 260)).astype(np.float32)  # speckled intensity
    data[50:60, 30:200] = np.nan  # a nodata stripe
    src = _raster(data, 1000.0, 5000.0, 0.35)  # 0.35 m grid, like Capella spot GEO
    t, shape, _ = grid.common_grid([src], target_res)  # target grid
    full = grid.resample(src, t, shape, method=method).data  # reference (in memory)
    stream = grid.resample_streaming(src, lambda a, b: data[a:b], t, shape, method, strip_rows=7)  # tiny strips
    np.testing.assert_allclose(stream, full, rtol=1e-6, equal_nan=True)  # identical


def test_expand_grid_covers_original_with_margin():
    """The DEM-resolution grid covers the analysis grid plus a margin."""
    t, shape = (400000.0, 1.0, 0.0, 3300000.0, 0.0, -1.0), (95, 130)  # 1 m grid
    t2, shape2 = grid.expand_grid(t, shape, 10.0, margin_cells=2)  # 10 m grid
    assert t2[0] == 399980.0 and t2[3] == 3300020.0 and t2[1] == 10.0  # 2-cell margin
    assert t2[0] + shape2[1] * 10 >= 400130.0 + 20 and t2[3] - shape2[0] * 10 <= 3299905.0 - 20  # full coverage


# --------------------------------------------------------------------------
# geographic -> UTM warping
# --------------------------------------------------------------------------
def test_warp_geographic_bilinear_reproduces_linear_field():
    """A field linear in lon/lat is reproduced exactly at every UTM pixel centre."""
    lon0, lat0, step = -93.02, 29.82, 0.0005  # geographic raster origin and spacing
    lat_c = lat0 - (np.arange(100) + 0.5) * step  # pixel-centre latitudes
    lon_c = lon0 + (np.arange(100) + 0.5) * step  # pixel-centre longitudes
    field = 1000 * lon_c[None, :] + 3000 * lat_c[:, None]  # linear in lon / lat
    src = Raster(field.astype(np.float64), (lon0, step, 0.0, lat0, 0.0, -step), WGS84, None)  # geographic raster
    e0, n0 = grid.utm_forward(29.80, -93.00, 15)  # grid origin inside the raster
    t = (float(e0), 20.0, 0.0, float(n0), 0.0, -20.0)  # 20 m UTM grid
    out = grid.warp_geographic(src, t, (40, 40), UTM, "bilinear").data  # warped
    ee, nn = np.meshgrid(t[0] + (np.arange(40) + 0.5) * 20, t[3] - (np.arange(40) + 0.5) * 20)  # target centres
    lat, lon = grid.utm_inverse(ee, nn, 15)  # their geographic coordinates
    np.testing.assert_allclose(out, 1000 * lon + 3000 * lat, atol=1e-3)  # bilinear is exact for linear fields


def test_warp_geographic_nearest_places_block_correctly():
    """A labelled lon/lat box lands at its projected UTM position; elsewhere stays the fill value."""
    lon0, lat0, step = -93.01, 29.81, 0.0001  # ~10 m geographic raster
    data = np.zeros((200, 200), np.uint8)  # background class 0
    data[80:120, 80:120] = 7  # labelled box around (29.80, -93.00)
    src = Raster(data, (lon0, step, 0.0, lat0, 0.0, -step), WGS84, 255)  # geographic raster
    e, n = grid.utm_forward(29.80, -93.00, 15)  # box centre in UTM
    t = (float(e) - 1000, 10.0, 0.0, float(n) + 1000, 0.0, -10.0)  # 2 km x 2 km UTM grid around it
    out = grid.warp_geographic(src, t, (200, 200), UTM, "nearest")  # warped
    assert out.data.dtype == np.uint8 and out.data[100, 100] == 7  # box centre
    assert out.data[100, 160] == 0  # outside the box but inside the source
    assert out.data[0, 0] == 255  # outside the source: fill (nodata)
