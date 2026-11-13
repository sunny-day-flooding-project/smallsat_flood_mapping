"""Vector permanent-water masks: NHDPlus HR, shapefiles (polygons, land polygons, coastlines), rasters, buffers."""

import json  # mock service responses
import urllib.parse  # request inspection

import numpy as np  # array maths
import pytest  # test framework

from capella_flood import grid, raster, vector, water  # modules under test
from capella_flood.raster import TiffCRS, make_epsg_geokeys  # raster types
from conftest import UTM_EPSG, write_float  # helpers
from test_overlap import write_shapefile  # minimal shapefile writer

UTM = TiffCRS(make_epsg_geokeys(UTM_EPSG))  # UTM 15N
X0, Y0 = 400000.0, 3300000.0  # grid corner (~29.8 N, 94.0 W)
T = (X0, 1.0, 0.0, Y0, 0.0, -1.0)  # 1 m grid
SHAPE = (100, 120)
UTM15_WKT = ('PROJCS["WGS_1984_UTM_Zone_15N",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",'
             '6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],'
             'PROJECTION["Transverse_Mercator"],PARAMETER["False_Easting",500000.0],PARAMETER["False_Northing",0.0],'
             'PARAMETER["Central_Meridian",-93.0],PARAMETER["Scale_Factor",0.9996],'
             'PARAMETER["Latitude_Of_Origin",0.0],UNIT["Meter",1.0]]')


def rect(c0, r0, c1, r1):
    """Ring (UTM metres) of pixel columns c0:c1, rows r0:r1 of the test grid."""
    return np.array([[X0 + c0, Y0 - r0], [X0 + c1, Y0 - r0], [X0 + c1, Y0 - r1], [X0 + c0, Y0 - r1]], float)


def lonlat(col, row):
    """lon, lat of a grid pixel centre."""
    lat, lon = grid.utm_inverse(X0 + col + 0.5, Y0 - row - 0.5, 15)
    return [float(lon), float(lat)]


# --------------------------------------------------------------------------
# fast polygon fill
# --------------------------------------------------------------------------
def test_vectorized_fill_matches_point_in_polygon(rng):
    """The scan-line fill equals a brute-force even-odd test at every pixel centre (concave shape with a hole)."""
    ang = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    radius = 30 + 12 * np.sin(5 * ang) + rng.normal(0, 1.5, ang.size)  # star-like, jagged outline
    outer = np.column_stack([60 + radius * np.cos(ang), 50 + radius * np.sin(ang)])  # (col, row)
    hole = np.array([[55, 45], [65, 45], [65, 55], [55, 55]], float)
    row0, mask = vector.fill_polygon([outer, hole], SHAPE)
    full = np.zeros(SHAPE, bool)
    full[row0:row0 + mask.shape[0]] = mask
    cc, rr = np.meshgrid(np.arange(SHAPE[1]) + 0.5, np.arange(SHAPE[0]) + 0.5)
    inside = np.zeros(SHAPE, bool)
    for ring in (outer, hole):  # even-odd crossing test
        a, b = ring, np.roll(ring, -1, axis=0)
        for (x0, y0), (x1, y1) in zip(a, b):
            cross = ((y0 <= rr) != (y1 <= rr)) & (cc < x0 + (rr - y0) * (x1 - x0) / (y1 - y0 + 1e-300))
            inside ^= cross
    np.testing.assert_array_equal(full, inside)
    assert not full[50, 60]  # the hole is empty


def test_polygon_clipped_by_the_grid_edge():
    """Polygons extending beyond the grid fill the part inside it."""
    m = vector.burn_polygons([[rect(-50, -50, 30, 20)]], T, SHAPE)
    assert m[:20, :30].all() and m.sum() == 20 * 30


# --------------------------------------------------------------------------
# NHDPlus HR
# --------------------------------------------------------------------------
def nhd_doc(features, more=False):
    """Esri JSON query response."""
    return {"features": [{"attributes": {"ftype": ft}, "geometry": {"rings": [r.tolist() for r in rings]}}
                         for ft, rings in features], "exceededTransferLimit": more}


def test_nhd_polygons_paging_and_mask(tmp_path, monkeypatch):
    """Pages are followed, both layers are queried with their FType filters, polygons fill at 1 m."""
    pages = {  # (layer, offset) -> response
        (8, 0): nhd_doc([(445, [rect(0, 0, 120, 30)])], more=True),  # the sea in the north
        (8, 1000): nhd_doc([(460, [rect(40, 30, 50, 100)])]),  # a river flowing south
        (9, 0): nhd_doc([(390, [rect(80, 60, 100, 80), rect(85, 65, 95, 75)])]),  # pond with an island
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

    monkeypatch.setattr(water.ancillary, "fetch", fake_fetch)
    masks = water.water_masks({"source": "nhd"}, T, SHAPE, UTM, tmp_path, [0.0], (1.0, 1.0))
    m = masks[0.0]
    assert m[:30].all() and m[30:, 40:50].all() and not m[50, 10]  # sea and river; land stays land
    assert m[62, 82] and not m[70, 90]  # pond water, island land
    assert m.sum() == 30 * 120 + 70 * 10 + 20 * 20 - 10 * 10
    q = [urllib.parse.parse_qs(urllib.parse.urlparse(u).query) for u in urls]
    assert len(urls) == 3 and q[0]["where"] == ["ftype IN (445,312,460,336)"] and q[2]["where"] == ["ftype IN (390,436,493)"]
    assert all(x["outSR"] == [str(UTM_EPSG)] for x in q)  # polygons come back in the grid CRS


def test_nhd_error_document_is_raised_and_not_cached(tmp_path, tile_server):
    """An ArcGIS error (HTTP 200 with an error body) stops the run with the server's message."""
    root, base = tile_server
    (root / "nhd" / "8").mkdir(parents=True)
    (root / "nhd" / "8" / "query").write_text(json.dumps({"error": {"code": 400, "message": "Invalid query"}}))
    with pytest.raises(RuntimeError, match="Invalid query"):
        water.base_mask({"source": "nhd", "nhd": {"url": f"{base}/nhd"}}, T, SHAPE, UTM, tmp_path / "cache")
    assert not list((tmp_path / "cache").rglob("*.json"))  # nothing cached


# --------------------------------------------------------------------------
# local vectors and rasters
# --------------------------------------------------------------------------
def test_vector_polygons_and_inverted_land_polygons(tmp_path):
    """Water polygons are water; with invert: true, land polygons leave water outside them."""
    shp = write_shapefile(tmp_path / "water.shp", [[rect(0, 0, 120, 30)]], wkt=UTM15_WKT)
    m = water.base_mask({"source": "vector", "path": str(shp)}, T, SHAPE, UTM, tmp_path)
    assert m[:30].all() and not m[30:].any()
    land = write_shapefile(tmp_path / "land.shp", [[rect(-10, 30, 130, 110)]], wkt=UTM15_WKT)  # GSHHG-like land
    m2 = water.base_mask({"source": "vector", "path": str(land), "invert": True}, T, SHAPE, UTM, tmp_path)
    np.testing.assert_array_equal(m, m2)


def write_lines(path, lines, wkt=UTM15_WKT):
    """Polyline shapefile (one part per record)."""
    import struct
    recs = []
    for i, pts in enumerate(lines, start=1):
        pts = np.asarray(pts, float)
        body = struct.pack("<i4d2i", 3, *pts.min(0), *pts.max(0), 1, len(pts)) + struct.pack("<i", 0)
        body += pts.astype("<f8").tobytes()
        recs.append(struct.pack(">2i", i, len(body) // 2) + body)
    allp = np.vstack(lines)
    content = b"".join(recs)
    header = struct.pack(">7i", 9994, 0, 0, 0, 0, 0, (100 + len(content)) // 2)
    header += struct.pack("<2i4d4d", 1000, 3, *allp.min(0), *allp.max(0), 0, 0, 0, 0)
    path.write_bytes(header + content)
    path.with_suffix(".prj").write_text(wkt)
    return path


def test_coastline_polyline_with_seed(tmp_path):
    """A wiggly coastline crossing the grid splits it; the seeded side is water, the other side land."""
    xs = np.linspace(-5, 125, 60)
    ys = 40 + 10 * np.sin(xs / 9)  # shoreline row along the grid (with diagonal steps)
    line = np.column_stack([X0 + xs, Y0 - ys])
    shp = write_lines(tmp_path / "coast.shp", [line])
    assert vector.read_shapefile(shp).kind == "line"
    cfg = {"source": "vector", "path": str(shp), "seeds": [lonlat(60, 5)]}  # a point in the northern sea
    m = water.base_mask(cfg, T, SHAPE, UTM, tmp_path)
    rows = np.arange(SHAPE[0])[:, None] + 0.5
    shore = 40 + 10 * np.sin((np.arange(SHAPE[1]) + 0.5) / 9)[None, :]
    assert m[rows < shore - 1.5].all() and not m[rows > shore + 1.5].any()  # correct side, no leak through the line
    with pytest.raises(ValueError, match="seeds"):
        water.base_mask({"source": "vector", "path": str(shp)}, T, SHAPE, UTM, tmp_path)


def test_file_raster_classes(tmp_path):
    """A class raster on the grid: listed classes (or any non-zero value) are water."""
    data = np.zeros(SHAPE, np.uint8)
    data[:30] = 21
    data[30:40] = 11
    path = write_float(tmp_path / "lc.tif", data, T, nodata=None)
    crs = raster.read_header(path).crs  # grid CRS as the active backend reads it (as in the workflow)
    m = water.base_mask({"source": "file", "path": str(path), "classes": [21]}, T, SHAPE, crs, tmp_path)
    assert m[:30].all() and not m[30:].any()
    assert water.base_mask({"source": "file", "path": str(path)}, T, SHAPE, crs, tmp_path)[:40].all()


def test_removed_and_unknown_sources():
    """Old raster-based sources fail with an explanation; none disables masking."""
    with pytest.raises(ValueError, match="removed"):
        water.base_mask({"source": "naip"}, T, SHAPE, UTM, ".")
    with pytest.raises(ValueError, match="must be one of"):
        water.base_mask({"source": "osm"}, T, SHAPE, UTM, ".")
    assert water.water_masks({"source": "none"}, T, SHAPE, UTM, ".", [0.0], (1, 1)) is None


# --------------------------------------------------------------------------
# buffer
# --------------------------------------------------------------------------
def test_buffer_grows_and_shrinks_by_distance():
    """+b adds land pixels within b metres of water; -b removes water pixels within b metres of land."""
    m = np.zeros((60, 60), bool)
    m[:20] = True  # water rows 0-19
    out = water.buffered(m, [0.0, 4.0, -4.0], (2.0, 2.0))  # 2 m pixels
    assert out[0.0] is m
    assert out[4.0][:22].all() and not out[4.0][22:].any()  # 2 px more
    assert out[-4.0][:18].all() and not out[-4.0][18:].any()  # 2 px less


def test_file_tiles_in_another_utm_zone_and_extra_sources(tmp_path):
    """A folder of NAD83 / UTM 17N tiles is sampled onto the 15N grid; extra sources add to the main mask."""
    tiles = tmp_path / "ccap_water"
    tiles.mkdir()
    lat, lon = grid.utm_inverse(np.array([X0, X0 + 120.0]), np.array([Y0, Y0 - 100.0]), 15)  # grid corners
    e, n = grid.utm_forward(lat, lon, 14)  # the same corners in zone 14 (NAD83 / UTM 14N = EPSG 26914)
    xmid = 0.5 * (e.min() + e.max())
    for i, (x0, x1) in enumerate(((e.min() - 50, xmid), (xmid, e.max() + 50))):  # two side-by-side tiles
        w = int(np.ceil(x1 - x0))
        h = int(np.ceil(n.max() - n.min() + 100))
        data = np.zeros((h, w), np.uint8)
        data[: h // 2] = 1  # northern half of each tile: water
        t = (float(x0), 1.0, 0.0, float(n.max() + 50), 0.0, -1.0)
        raster.write_raster(tiles / f"tile{i}.tif", raster.Raster(data, t, TiffCRS(make_epsg_geokeys(26914)), 0),
                            backend="tifffile")
    m = water.base_mask({"source": "file", "path": str(tiles)}, T, SHAPE, UTM, tmp_path)
    assert m[0].all() and not m[-1].any() and 0.3 < m.mean() < 0.7  # northern part of the grid, both tiles used
    shp = write_shapefile(tmp_path / "south.shp", [[rect(0, 90, 120, 100)]], wkt=UTM15_WKT)  # southern strip
    both = water.base_mask({"source": "vector", "path": str(shp),
                            "extra": [{"source": "file", "path": str(tiles)}]}, T, SHAPE, UTM, tmp_path)
    np.testing.assert_array_equal(both, m | water.base_mask({"source": "vector", "path": str(shp)}, T, SHAPE, UTM,
                                                            tmp_path))
    with pytest.raises(ValueError, match="removed"):
        water.base_mask({"source": "nhd", "extra": [{"source": "jrc_gsw"}]}, T, SHAPE, UTM, tmp_path)
