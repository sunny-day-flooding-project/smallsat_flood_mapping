"""Land cover of unreported flooding and road cross-sections."""

# Tables
import csv

# Array maths
import numpy as np

# Test framework
import pytest

# Modules under test
from capella_flood import grid, landcover, raster, water

# Raster types
from capella_flood.raster import Raster, TiffCRS, build_epsg_geokeys
# Fixture: scored synthetic sweep (pytest finds it by name, so the
# import looks unused to flake8).
from test_diagnostics import sweep  # noqa: F401

# Synthetic grid (UTM 18N, 1 m)
from test_overlap import EPSG, SHAPE, T

# Polyline shapefile writer
from test_water import write_lines

UTM18_WKT = (
    'PROJCS["WGS_1984_UTM_Zone_18N",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
    'SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],'
    'UNIT["Degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
    'PARAMETER["False_Easting",500000.0],PARAMETER["Central_Meridian",-75.0],'
    'PARAMETER["Scale_Factor",0.9996],PARAMETER["Latitude_Of_Origin",0.0],'
    'UNIT["Meter",1.0]]'
)


# The sampler lives in capella_flood.water
def test_sampling_a_raster_from_another_utm_zone(tmp_path):
    """A NAD83 / UTM 17N raster lands on a UTM 18N grid correctly.

    The WGS84 / UTM 18N position is right to within a pixel.
    """
    # Grid pixel (row 50, col 100) centre
    lat, lon = grid.utm_to_latlon(T[0] + 100.5, T[3] - 50.5, 18)
    # The same point in zone 17
    e, n = grid.latlon_to_utm(lat, lon, 17)
    # 600 m tile around it
    src_t = (float(e) - 300.0, 1.0, 0.0, float(n) + 300.0, 0.0, -1.0)
    data = np.zeros((600, 600), np.uint8)
    # 3 x 3 m target around the point
    data[299:302, 299:302] = 1
    path = tmp_path / "zone17.tif"
    raster.write_raster(
        path,
        Raster(data, src_t, TiffCRS(build_epsg_geokeys(26917)), 0),
        backend="tifffile",
    )
    out = water.sample_rasters_on_grid({"x": [path]}, T, SHAPE, EPSG)["x"]
    hits = np.argwhere(out == 1)
    assert hits.size and np.abs(hits.mean(axis=0) - [50, 100]).max() <= 1.0
    # Inside the tile: sampled (0), not "no data"
    assert out[0, 0] != water.NODATA_CODE


def test_category_priority():
    """The paved surface beats roadside, impervious beats land cover.

    Permanent water is never land.
    """
    imperv = np.array([1, 1, 0, 1, 0, 0, 0])
    lc = np.array([18, 18, 18, 18, 18, 10, 0])
    dist = np.array([1.0, 2.0, 10.0, 30.0, 30.0, 30.0, 30.0])
    # First pixel: permanent water
    mask = np.array([True, False, False, False, False, False, False])
    cat = landcover.classify_land_cover(imperv, lc, mask, dist, 6.0, 15.0)
    # Water pixel falls to its land cover (excluded later)
    assert cat.tolist() == [4, 1, 2, 3, 4, 8, 10]


def test_cross_section_stats_bins_and_auc():
    """Bins hold the right pixels.

    A darker flooded group gives AUC 1 in that bin.
    """
    dist = np.array([0.2, 0.7, 1.5, 1.6, 0.4, 1.2])
    flooded = np.array([True, True, True, False, False, False])
    change = np.array([-5.0, -4.0, 0.0, 0.0, 1.0, 0.0])
    vals = dict(
        change_db=change,
        pre_db=change,
        post_db=change,
        impervious=np.ones(6),
        flagged=np.zeros(6),
    )
    rows = landcover.cross_section_stats(
        dist, flooded, np.ones(6, bool), vals, 2.0, 1.0
    )
    first = {r["group"]: r for r in rows if r["distance_m"] == 0.5}
    assert (
        first["flooded"]["n_pixels"] == 2 and first["control"]["n_pixels"] == 1
    )
    assert first["flooded"]["auc_flooded_vs_control"] == 1.0


def test_end_to_end(sweep, tmp_path):  # noqa: F811
    """Figures 11 and 12, tables and the category raster are written.

    Inputs are synthetic C-CAP layers and a road centerline.
    """
    pytest.importorskip("matplotlib")
    crs = TiffCRS(build_epsg_geokeys(EPSG))
    # Marsh everywhere ...
    lc = np.full(SHAPE, 18, np.uint8)
    # ... evergreen forest in the east
    lc[:, 100:] = 10
    imperv = np.zeros(SHAPE, np.uint8)
    # A 6 m paved road along rows 22-27 (through road features 1 and 2)
    imperv[22:28, :] = 1
    for name, d in (("lc.tif", lc), ("imperv.tif", imperv)):
        raster.write_raster(
            tmp_path / name, Raster(d, T, crs, 0), backend="tifffile"
        )
    post = np.full(SHAPE, 0.1, np.float32)
    # Road 1 darker after the flood
    post[20:30, 20:40] = 0.02
    raster.write_raster(
        sweep.parent / "min_after_normalized.tif",
        Raster(post, T, crs, float("nan")),
        backend="tifffile",
    )
    # Centerline along row 25
    line = np.array([[T[0] - 10, T[3] - 25.0], [T[0] + 210, T[3] - 25.0]])
    cl = write_lines(tmp_path / "centerlines.shp", [line], wkt=UTM18_WKT)
    out = landcover.run_landcover_analysis(
        sweep,
        tmp_path / "lc.tif",
        tmp_path / "imperv.tif",
        cl,
        weights=(1.0, 3.0),
        formats=("png",),
    )
    assert {
        "fig11_unreported_flood_landcover",
        "fig12_road_cross_section",
        "landcover_categories",
    } <= set(out)
    cat = raster.read_raster(out["landcover_categories"][0]).data
    assert (
        cat[25, 50] == 1
        and cat[35, 50] == 2
        and cat[150, 50] == 4
        and cat[150, 150] == 8
    )
    prof = list(
        csv.DictReader(
            open(sweep / "figures" / "fig12_road_cross_section.csv")
        )
    )
    near = [
        r
        for r in prof
        if r["group"] == "flooded" and float(r["distance_m"]) < 3
    ]
    # The paved road is found
    assert near and all(float(r["impervious_pct"]) == 100 for r in near)
