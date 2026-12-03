"""Land cover of unreported flooding and road cross-sections."""

import csv  # tables

import numpy as np  # array maths
import pytest  # test framework

from capella_flood import grid, landcover, ndfi, raster  # modules under test
from capella_flood.raster import Raster, TiffCRS, make_epsg_geokeys  # raster types
from test_diagnostics import sweep  # noqa: F401  (fixture: scored synthetic sweep)
from test_overlap import EPSG, SHAPE, T  # synthetic grid (UTM 18N, 1 m)
from test_water import write_lines  # polyline shapefile writer

UTM18_WKT = ('PROJCS["WGS_1984_UTM_Zone_18N",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",'
             '6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],'
             'PROJECTION["Transverse_Mercator"],PARAMETER["False_Easting",500000.0],PARAMETER["Central_Meridian",-75.0],'
             'PARAMETER["Scale_Factor",0.9996],PARAMETER["Latitude_Of_Origin",0.0],UNIT["Meter",1.0]]')


def test_sampling_a_raster_from_another_utm_zone(tmp_path):  # the sampler lives in capella_flood.water
    """A NAD83 / UTM 17N raster lands on the WGS84 / UTM 18N grid at the right place (within a pixel)."""
    lat, lon = grid.utm_inverse(T[0] + 100.5, T[3] - 50.5, 18)  # grid pixel (row 50, col 100) centre
    e, n = grid.utm_forward(lat, lon, 17)  # the same point in zone 17
    src_t = (float(e) - 300.0, 1.0, 0.0, float(n) + 300.0, 0.0, -1.0)  # 600 m tile around it
    data = np.zeros((600, 600), np.uint8)
    data[299:302, 299:302] = 1  # 3 x 3 m target around the point
    path = tmp_path / "zone17.tif"
    raster.write_raster(path, Raster(data, src_t, TiffCRS(make_epsg_geokeys(26917)), 0), backend="tifffile")
    out = landcover.sample_rasters({"x": [path]}, T, SHAPE, EPSG)["x"]
    hits = np.argwhere(out == 1)
    assert hits.size and np.abs(hits.mean(axis=0) - [50, 100]).max() <= 1.0
    assert out[0, 0] != landcover.NONE  # inside the tile: sampled (0), not "no data"


def test_category_priority():
    """The paved surface beats roadside, impervious beats land cover; permanent water is never land."""
    imperv = np.array([1, 1, 0, 1, 0, 0, 0])
    lc = np.array([18, 18, 18, 18, 18, 10, 0])
    dist = np.array([1.0, 2.0, 10.0, 30.0, 30.0, 30.0, 30.0])
    mask = np.array([True, False, False, False, False, False, False])  # first pixel: permanent water
    cat = landcover.categories(imperv, lc, mask, dist, 6.0, 15.0)
    assert cat.tolist() == [4, 1, 2, 3, 4, 8, 10]  # water pixel falls to its land cover (excluded later)


def test_cross_section_bins_and_auc():
    """Bins hold the right pixels; a darker flooded group gives AUC 1 in that bin."""
    dist = np.array([0.2, 0.7, 1.5, 1.6, 0.4, 1.2])
    flooded = np.array([True, True, True, False, False, False])
    change = np.array([-5.0, -4.0, 0.0, 0.0, 1.0, 0.0])
    vals = dict(change_db=change, pre_db=change, post_db=change, impervious=np.ones(6), flagged=np.zeros(6))
    rows = landcover.cross_section(dist, flooded, np.ones(6, bool), vals, 2.0, 1.0)
    first = {r["group"]: r for r in rows if r["distance_m"] == 0.5}
    assert first["flooded"]["n_pixels"] == 2 and first["control"]["n_pixels"] == 1
    assert first["flooded"]["auc_flooded_vs_control"] == 1.0


def test_end_to_end(sweep, tmp_path):  # noqa: F811
    """Figures 11 and 12, tables and the category raster from synthetic C-CAP layers and a centerline."""
    pytest.importorskip("matplotlib")
    crs = TiffCRS(make_epsg_geokeys(EPSG))
    lc = np.full(SHAPE, 18, np.uint8)  # marsh everywhere ...
    lc[:, 100:] = 10  # ... evergreen forest in the east
    imperv = np.zeros(SHAPE, np.uint8)
    imperv[22:28, :] = 1  # a 6 m paved road along rows 22-27 (through road features 1 and 2)
    for name, d in (("lc.tif", lc), ("imperv.tif", imperv)):
        raster.write_raster(tmp_path / name, Raster(d, T, crs, 0), backend="tifffile")
    post = np.full(SHAPE, 0.1, np.float32)
    post[20:30, 20:40] = 0.02  # road 1 darker after the flood
    raster.write_raster(sweep.parent / "min_after_normalized.tif", Raster(post, T, crs, float("nan")), backend="tifffile")
    line = np.array([[T[0] - 10, T[3] - 25.0], [T[0] + 210, T[3] - 25.0]])  # centerline along row 25
    cl = write_lines(tmp_path / "centerlines.shp", [line], wkt=UTM18_WKT)
    out = landcover.run(sweep, tmp_path / "lc.tif", tmp_path / "imperv.tif", cl,
                        weights=(1.0, 3.0), formats=("png",))
    assert {"fig11_unreported_flood_landcover", "fig12_road_cross_section", "fig12_schematic", "fig12_combined",
            "landcover_categories"} <= set(out)
    cat = raster.read_raster(out["landcover_categories"][0]).data
    assert cat[25, 50] == 1 and cat[35, 50] == 2 and cat[150, 50] == 4 and cat[150, 150] == 8
    prof = list(csv.DictReader(open(sweep / "figures" / "fig12_road_cross_section.csv")))
    near = [r for r in prof if r["group"] == "flooded" and float(r["distance_m"]) < 3]
    assert near and all(float(r["impervious_pct"]) == 100 for r in near)  # the paved road is found
