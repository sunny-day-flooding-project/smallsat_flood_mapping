"""Tests of the permanent-water masks.

Covers NHDPlus HR, shapefiles (polygons, land polygons, coastlines), rasters
and buffers.
"""

# Mock service responses
import json

# Request inspection
import urllib.parse

# Array math
import numpy as np

# Test framework
import pytest

# Building blocks under test
from capella_flood.core import (
    analysis_grid,
    geotiff_io,
    permanent_water,
    shapefile_io,
)

# Raster types
from capella_flood.core.geotiff_io import TiffCRS, build_epsg_geokeys

# Helpers
from conftest import UTM_EPSG, write_float

# Minimal shapefile writer
from test_stage2_score_maps import write_shapefile

# UTM 15N
UTM = TiffCRS(build_epsg_geokeys(UTM_EPSG))
# Grid corner (~29.8 N, 94.0 W)
X0, Y0 = 400000.0, 3300000.0
# 1 m grid
T = (X0, 1.0, 0.0, Y0, 0.0, -1.0)
SHAPE = (100, 120)
UTM15_WKT = (
    'PROJCS["WGS_1984_UTM_Zone_15N",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
    'SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],'
    'UNIT["Degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
    'PARAMETER["False_Easting",500000.0],PARAMETER["False_Northing",0.0],'
    'PARAMETER["Central_Meridian",-93.0],PARAMETER["Scale_Factor",0.9996],'
    'PARAMETER["Latitude_Of_Origin",0.0],UNIT["Meter",1.0]]'
)


def rect(c0, r0, c1, r1):
    """Return a ring (UTM meters) around a block of test-grid pixels.

    The block spans pixel columns c0:c1 and rows r0:r1.
    """
    return np.array(
        [
            [X0 + c0, Y0 - r0],
            [X0 + c1, Y0 - r0],
            [X0 + c1, Y0 - r1],
            [X0 + c0, Y0 - r1],
        ],
        float,
    )


def lonlat(col, row):
    """lon, lat of a grid pixel center."""
    lat, lon = analysis_grid.utm_to_latlon(X0 + col + 0.5, Y0 - row - 0.5, 15)
    return [float(lon), float(lat)]


# --------------------------------------------------------------------------
# fast polygon fill
# --------------------------------------------------------------------------
def test_vectorized_fill_matches_point_in_polygon(rng):
    """The scan-line fill equals a brute-force even-odd test.

    Checked at every pixel center for a concave shape with a hole.
    """
    ang = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    # Star-like, jagged outline
    radius = 30 + 12 * np.sin(5 * ang) + rng.normal(0, 1.5, ang.size)
    # (col, row)
    outer = np.column_stack(
        [60 + radius * np.cos(ang), 50 + radius * np.sin(ang)]
    )
    hole = np.array([[55, 45], [65, 45], [65, 55], [55, 55]], float)
    row0, mask = shapefile_io.fill_polygon([outer, hole], SHAPE)
    full = np.zeros(SHAPE, bool)
    full[row0 : row0 + mask.shape[0]] = mask
    cc, rr = np.meshgrid(np.arange(SHAPE[1]) + 0.5, np.arange(SHAPE[0]) + 0.5)
    inside = np.zeros(SHAPE, bool)
    # Even-odd crossing test
    for ring in (outer, hole):
        a, b = ring, np.roll(ring, -1, axis=0)
        for (x0, y0), (x1, y1) in zip(a, b):
            cross = ((y0 <= rr) != (y1 <= rr)) & (
                cc < x0 + (rr - y0) * (x1 - x0) / (y1 - y0 + 1e-300)
            )
            inside ^= cross
    np.testing.assert_array_equal(full, inside)
    # The hole is empty
    assert not full[50, 60]


def test_polygon_clipped_by_the_grid_edge():
    """Polygons extending beyond the grid fill the part inside it."""
    m = shapefile_io.burn_polygons([[rect(-50, -50, 30, 20)]], T, SHAPE)
    assert m[:20, :30].all() and m.sum() == 20 * 30


# --------------------------------------------------------------------------
# NHDPlus HR
# --------------------------------------------------------------------------
def nhd_doc(features, more=False):
    """Esri JSON query response."""
    return {
        "features": [
            {
                "attributes": {"ftype": ft},
                "geometry": {"rings": [r.tolist() for r in rings]},
            }
            for ft, rings in features
        ],
        "exceededTransferLimit": more,
    }


def test_fetch_nhd_polygons_paging_and_mask(tmp_path, monkeypatch):
    """NHD pages are followed and both layers are queried.

    Each layer uses its FType filter, and polygons fill at 1 m.
    """
    # (layer, offset) -> response
    pages = {
        # The sea in the north
        (8, 0): nhd_doc([(445, [rect(0, 0, 120, 30)])], more=True),
        # A river flowing south
        (8, 1000): nhd_doc([(460, [rect(40, 30, 50, 100)])]),
        # Pond with an island
        (9, 0): nhd_doc(
            [(390, [rect(80, 60, 100, 80), rect(85, 65, 95, 75)])]
        ),
    }
    urls = []

    def fake_fetch(url, cache_dir, **kw):
        """Serve the mock pages and record the queries."""
        urls.append(url)
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        layer = int(urllib.parse.urlparse(url).path.split("/")[-2])
        path = tmp_path / f"{layer}_{q['resultOffset'][0]}.json"
        path.write_text(json.dumps(pages[(layer, int(q["resultOffset"][0]))]))
        return path

    monkeypatch.setattr(
        permanent_water.download_cache, "download_cached", fake_fetch
    )
    masks = permanent_water.build_water_masks(
        {"source": "nhd"}, T, SHAPE, UTM, tmp_path, [0.0], (1.0, 1.0)
    )
    m = masks[0.0]
    # Sea and river; land stays land
    assert m[:30].all() and m[30:, 40:50].all() and not m[50, 10]
    # Pond water, island land
    assert m[62, 82] and not m[70, 90]
    assert m.sum() == 30 * 120 + 70 * 10 + 20 * 20 - 10 * 10
    q = [urllib.parse.parse_qs(urllib.parse.urlparse(u).query) for u in urls]
    assert (
        len(urls) == 3
        and q[0]["where"] == ["ftype IN (445,312,460,336)"]
        and q[2]["where"] == ["ftype IN (390,436,493)"]
    )
    # Polygons come back in the grid CRS
    assert all(x["outSR"] == [str(UTM_EPSG)] for x in q)


def test_nhd_error_document_is_raised_and_not_cached(tmp_path, tile_server):
    """An ArcGIS error response stops the run.

    The error (HTTP 200 with an error body) reports the server's message.
    """
    root, base = tile_server
    (root / "nhd" / "8").mkdir(parents=True)
    (root / "nhd" / "8" / "query").write_text(
        json.dumps({"error": {"code": 400, "message": "Invalid query"}})
    )
    with pytest.raises(RuntimeError, match="Invalid query"):
        permanent_water.combined_water_mask(
            {"source": "nhd", "nhd": {"url": f"{base}/nhd"}},
            T,
            SHAPE,
            UTM,
            tmp_path / "cache",
        )
    # Nothing cached
    assert not list((tmp_path / "cache").rglob("*.json"))


# --------------------------------------------------------------------------
# local vectors and rasters
# --------------------------------------------------------------------------
def test_vector_polygons_and_inverted_land_polygons(tmp_path):
    """Water polygons are water.

    With invert: true, land polygons leave water outside them.
    """
    shp = write_shapefile(
        tmp_path / "water.shp", [[rect(0, 0, 120, 30)]], wkt=UTM15_WKT
    )
    m = permanent_water.combined_water_mask(
        {"source": "vector", "path": str(shp)}, T, SHAPE, UTM, tmp_path
    )
    assert m[:30].all() and not m[30:].any()
    # GSHHG-like land
    land = write_shapefile(
        tmp_path / "land.shp", [[rect(-10, 30, 130, 110)]], wkt=UTM15_WKT
    )
    m2 = permanent_water.combined_water_mask(
        {"source": "vector", "path": str(land), "invert": True},
        T,
        SHAPE,
        UTM,
        tmp_path,
    )
    np.testing.assert_array_equal(m, m2)


def write_lines(path, lines, wkt=UTM15_WKT):
    """Polyline shapefile (one part per record)."""
    import struct

    recs = []
    for i, pts in enumerate(lines, start=1):
        pts = np.asarray(pts, float)
        body = struct.pack(
            "<i4d2i", 3, *pts.min(0), *pts.max(0), 1, len(pts)
        ) + struct.pack("<i", 0)
        body += pts.astype("<f8").tobytes()
        recs.append(struct.pack(">2i", i, len(body) // 2) + body)
    allp = np.vstack(lines)
    content = b"".join(recs)
    header = struct.pack(">7i", 9994, 0, 0, 0, 0, 0, (100 + len(content)) // 2)
    header += struct.pack(
        "<2i4d4d", 1000, 3, *allp.min(0), *allp.max(0), 0, 0, 0, 0
    )
    path.write_bytes(header + content)
    path.with_suffix(".prj").write_text(wkt)
    return path


def test_coastline_polyline_with_seed(tmp_path):
    """A wiggly coastline crossing the grid splits it.

    The seeded side is water, the other side land.
    """
    xs = np.linspace(-5, 125, 60)
    # Shoreline row along the grid (with diagonal steps)
    ys = 40 + 10 * np.sin(xs / 9)
    line = np.column_stack([X0 + xs, Y0 - ys])
    shp = write_lines(tmp_path / "coast.shp", [line])
    assert shapefile_io.read_shapefile(shp).kind == "line"
    # A point in the northern sea
    cfg = {"source": "vector", "path": str(shp), "seeds": [lonlat(60, 5)]}
    m = permanent_water.combined_water_mask(cfg, T, SHAPE, UTM, tmp_path)
    rows = np.arange(SHAPE[0])[:, None] + 0.5
    shore = 40 + 10 * np.sin((np.arange(SHAPE[1]) + 0.5) / 9)[None, :]
    # Correct side, no leak through the line
    assert m[rows < shore - 1.5].all() and not m[rows > shore + 1.5].any()
    with pytest.raises(ValueError, match="seeds"):
        permanent_water.combined_water_mask(
            {"source": "vector", "path": str(shp)}, T, SHAPE, UTM, tmp_path
        )


def test_file_raster_classes(tmp_path):
    """A class raster marks listed classes as water.

    Without a class list, any non-zero value is water.
    """
    data = np.zeros(SHAPE, np.uint8)
    data[:30] = 21
    data[30:40] = 11
    path = write_float(tmp_path / "lc.tif", data, T, nodata=None)
    # Grid CRS as the active backend reads it (as in the workflow)
    crs = geotiff_io.read_raster_header(path).crs
    m = permanent_water.combined_water_mask(
        {"source": "file", "path": str(path), "classes": [21]},
        T,
        SHAPE,
        crs,
        tmp_path,
    )
    assert m[:30].all() and not m[30:].any()
    assert permanent_water.combined_water_mask(
        {"source": "file", "path": str(path)}, T, SHAPE, crs, tmp_path
    )[:40].all()


def test_removed_and_unknown_sources():
    """Old raster-based sources fail with an explanation.

    None disables masking.
    """
    with pytest.raises(ValueError, match="removed"):
        permanent_water.combined_water_mask(
            {"source": "naip"}, T, SHAPE, UTM, "."
        )
    with pytest.raises(ValueError, match="must be one of"):
        permanent_water.combined_water_mask(
            {"source": "osm"}, T, SHAPE, UTM, "."
        )
    assert (
        permanent_water.build_water_masks(
            {"source": "none"}, T, SHAPE, UTM, ".", [0.0], (1, 1)
        )
        is None
    )


# --------------------------------------------------------------------------
# buffer
# --------------------------------------------------------------------------
def test_buffer_grows_and_shrinks_by_distance():
    """+b adds land pixels within b meters of water.

    -b removes water pixels within b meters of land.
    """
    m = np.zeros((60, 60), bool)
    # Water rows 0-19
    m[:20] = True
    # 2 m pixels
    out = permanent_water.buffer_water_mask(m, [0.0, 4.0, -4.0], (2.0, 2.0))
    assert out[0.0] is m
    # 2 px more
    assert out[4.0][:22].all() and not out[4.0][22:].any()
    # 2 px less
    assert out[-4.0][:18].all() and not out[-4.0][18:].any()


def test_file_tiles_in_another_utm_zone_and_extra_sources(tmp_path):
    """A folder of NAD83 / UTM 17N tiles is sampled onto the 15N grid.

    Extra sources add to the main mask.
    """
    tiles = tmp_path / "ccap_water"
    tiles.mkdir()
    # Grid corners
    lat, lon = analysis_grid.utm_to_latlon(
        np.array([X0, X0 + 120.0]), np.array([Y0, Y0 - 100.0]), 15
    )
    # The same corners in zone 14 (NAD83 / UTM 14N = EPSG 26914)
    e, n = analysis_grid.latlon_to_utm(lat, lon, 14)
    xmid = 0.5 * (e.min() + e.max())
    # Two side-by-side tiles
    for i, (x0, x1) in enumerate(((e.min() - 50, xmid), (xmid, e.max() + 50))):
        w = int(np.ceil(x1 - x0))
        h = int(np.ceil(n.max() - n.min() + 100))
        data = np.zeros((h, w), np.uint8)
        # Northern half of each tile: water
        data[: h // 2] = 1
        t = (float(x0), 1.0, 0.0, float(n.max() + 50), 0.0, -1.0)
        geotiff_io.write_raster(
            tiles / f"tile{i}.tif",
            geotiff_io.Raster(data, t, TiffCRS(build_epsg_geokeys(26914)), 0),
            backend="tifffile",
        )
    m = permanent_water.combined_water_mask(
        {"source": "file", "path": str(tiles)}, T, SHAPE, UTM, tmp_path
    )
    # Northern part of the grid, both tiles used
    assert m[0].all() and not m[-1].any() and 0.3 < m.mean() < 0.7
    # Southern strip
    shp = write_shapefile(
        tmp_path / "south.shp", [[rect(0, 90, 120, 100)]], wkt=UTM15_WKT
    )
    both = permanent_water.combined_water_mask(
        {
            "source": "vector",
            "path": str(shp),
            "extra": [{"source": "file", "path": str(tiles)}],
        },
        T,
        SHAPE,
        UTM,
        tmp_path,
    )
    np.testing.assert_array_equal(
        both,
        m
        | permanent_water.combined_water_mask(
            {"source": "vector", "path": str(shp)}, T, SHAPE, UTM, tmp_path
        ),
    )
    with pytest.raises(ValueError, match="removed"):
        permanent_water.combined_water_mask(
            {"source": "nhd", "extra": [{"source": "jrc_gsw"}]},
            T,
            SHAPE,
            UTM,
            tmp_path,
        )
