"""Tests of shapefile reading, rasterization and map ranking.

Swept maps are ranked by their overlap with observations.
"""

# Output tables
import csv

# Shapefile writer
import struct

# Array math
import numpy as np

# Test framework
import pytest

# Building blocks under test
from capella_flood.core import (
    analysis_grid,
    flood_index,
    geotiff_io,
    observation_scoring,
    shapefile_io,
    sweep_parameters,
)

# Stage programs under test
from capella_flood import stage2_score_maps

# Raster types
from capella_flood.core.geotiff_io import Raster, TiffCRS, build_epsg_geokeys

# UTM 18N
EPSG = 32618
# Map upper-left corner (~34.9 N, 76.1 W)
X0, Y0 = 400000.0, 3860000.0
# 1 m grid
T = (X0, 1.0, 0.0, Y0, 0.0, -1.0)
# Map size
SHAPE = (200, 200)
UTM_WKT = (
    'PROJCS["WGS_1984_UTM_Zone_18N",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
    'SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],'
    'UNIT["Degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
    'PARAMETER["False_Easting",500000.0],PARAMETER["False_Northing",0.0],'
    'PARAMETER["Central_Meridian",-75.0],PARAMETER["Scale_Factor",0.9996],'
    'PARAMETER["Latitude_Of_Origin",0.0],UNIT["Meter",1.0]]'
)
WEBMERC_WKT = (
    'PROJCS["WGS_1984_Web_Mercator_Auxiliary_Sphere",GEOGCS["GCS_WGS_1984",'
    'DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],'
    'PRIMEM["Greenwich",0.0],UNIT["Degree",0.017453292519943295]],'
    'PROJECTION["Mercator_Auxiliary_Sphere"],PARAMETER["False_Easting",0.0],'
    'PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",0.0],'
    'PARAMETER["Standard_Parallel_1",0.0],PARAMETER["Auxiliary_Sphere_Type",'
    '0.0],UNIT["Meter",1.0]]'
)
GEO_WKT = (
    'GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,'
    '298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",'
    "0.0174532925199433]]"
)


def write_shapefile(path, features, kind="polygon", wkt=UTM_WKT):
    """Minimal ESRI shapefile writer (.shp + .prj) for tests.

    ``features``: polygons as lists of rings ((n, 2) arrays), or points as
    (x, y).
    """
    stype = 5 if kind == "polygon" else 1
    recs = []
    for i, f in enumerate(features, start=1):
        if kind == "polygon":
            rings = [np.asarray(r, float) for r in f]
            # Closed rings
            rings = [
                r if np.array_equal(r[0], r[-1]) else np.vstack([r, r[:1]])
                for r in rings
            ]
            pts = np.vstack(rings)
            starts = np.cumsum([0] + [len(r) for r in rings[:-1]])
            body = struct.pack(
                "<i4d2i", 5, *pts.min(0), *pts.max(0), len(rings), len(pts)
            )
            body += (
                struct.pack(f"<{len(rings)}i", *starts)
                + pts.astype("<f8").tobytes()
            )
        else:
            body = struct.pack("<i2d", 1, *f)
        recs.append(struct.pack(">2i", i, len(body) // 2) + body)
    allpts = np.vstack(
        [
            np.vstack(f) if kind == "polygon" else np.atleast_2d(f)
            for f in features
        ]
    )
    content = b"".join(recs)
    header = struct.pack(">7i", 9994, 0, 0, 0, 0, 0, (100 + len(content)) // 2)
    header += struct.pack(
        "<2i4d4d", 1000, stype, *allpts.min(0), *allpts.max(0), 0, 0, 0, 0
    )
    path.write_bytes(header + content)
    if wkt:
        path.with_suffix(".prj").write_text(wkt)
    return path


def box(c0, r0, c1, r1, transform=T):
    """Ring (UTM meters) of the pixel block rows r0:r1, cols c0:c1."""

    def x(c):
        """Return the map x of column edge ``c``."""
        return transform[0] + c * transform[1]

    def y(r):
        """Return the map y of row edge ``r``."""
        return transform[3] + r * transform[5]

    return np.array(
        [[x(c0), y(r0)], [x(c1), y(r0)], [x(c1), y(r1)], [x(c0), y(r1)]]
    )


def write_map(path, data):
    """Write a uint8 flood map like the workflow does."""
    geotiff_io.write_raster(
        path,
        Raster(
            data.astype(np.uint8),
            T,
            TiffCRS(build_epsg_geokeys(EPSG)),
            flood_index.MASKED,
        ),
        backend="tifffile",
    )
    return path


# --------------------------------------------------------------------------
# vector
# --------------------------------------------------------------------------
def test_prj_detection():
    """ESRI WKT strings are recognized as UTM, Web Mercator or geographic."""
    assert shapefile_io.crs_from_prj(UTM_WKT) == {
        "kind": "utm",
        "zone": 18,
        "south": False,
        "wkt": UTM_WKT,
    }
    assert shapefile_io.crs_from_prj(WEBMERC_WKT)["kind"] == "web_mercator"
    assert shapefile_io.crs_from_prj(GEO_WKT)["kind"] == "geographic"
    assert (
        shapefile_io.crs_from_prj(
            'PROJCS["NAD_1983_StatePlane_North_Carolina_FIPS_3200_Feet",'
            "GEOGCS[]]"
        )["kind"]
        == "other"
    )


def test_read_shapefile_roundtrip(tmp_path):
    """Polygon rings (with a hole) and points come back unchanged.

    A folder path finds its .shp.
    """
    outer, hole = box(10, 10, 30, 30), box(15, 15, 20, 20)
    (tmp_path / "poly").mkdir()
    write_shapefile(
        tmp_path / "poly" / "Obs.shp", [[outer, hole], [box(50, 50, 60, 60)]]
    )
    ly = shapefile_io.read_shapefile(tmp_path / "poly")
    assert (
        ly.name == "Obs"
        and ly.kind == "polygon"
        and len(ly.features) == 2
        and len(ly.features[0]) == 2
    )
    np.testing.assert_allclose(ly.features[0][1][:4], hole)
    write_shapefile(
        tmp_path / "pts.shp",
        [(X0 + 5, Y0 - 5), (X0 + 50, Y0 - 50)],
        kind="point",
        wkt=GEO_WKT,
    )
    pts = shapefile_io.read_shapefile(tmp_path / "pts.shp")
    assert (
        pts.kind == "point"
        and pts.crs["kind"] == "geographic"
        and pts.features[1][0].tolist() == [X0 + 50, Y0 - 50]
    )


def test_web_mercator_and_geographic_to_utm():
    """Web Mercator and lat/lon land on the same UTM point.

    Both agree with a direct projection.
    """
    lat, lon = np.array([34.86, 34.87]), np.array([-76.39, -76.38])
    e, n = analysis_grid.latlon_to_utm(lat, lon, 18)
    wm = np.column_stack(
        [
            np.radians(lon) * shapefile_io.WEB_MERCATOR_R,
            # Forward Mercator
            shapefile_io.WEB_MERCATOR_R
            * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)),
        ]
    )
    np.testing.assert_allclose(
        shapefile_io.transform_to_grid_crs(
            wm, shapefile_io.crs_from_prj(WEBMERC_WKT), EPSG
        ),
        np.column_stack([e, n]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        shapefile_io.transform_to_grid_crs(
            np.column_stack([lon, lat]),
            shapefile_io.crs_from_prj(GEO_WKT),
            EPSG,
        ),
        np.column_stack([e, n]),
        atol=1e-6,
    )
    # Independent check when available
    pyproj = pytest.importorskip("pyproj")
    tr = pyproj.Transformer.from_crs(3857, EPSG, always_xy=True)
    np.testing.assert_allclose(
        shapefile_io.transform_to_grid_crs(
            wm, shapefile_io.crs_from_prj(WEBMERC_WKT), EPSG
        ),
        np.column_stack(tr.transform(wm[:, 0], wm[:, 1])),
        atol=0.01,
    )


def test_rasterize_layer_hole_tiny_polygon_and_points(tmp_path):
    """Pixel-center fill respects holes.

    Sub-pixel polygons keep their vertex pixel; points become discs.
    """
    # Inside pixel (80, 80), misses its center (80.5)
    tiny = box(80.6, 80.6, 80.9, 80.9)
    write_shapefile(
        tmp_path / "p.shp",
        [
            [box(10, 10, 30, 30), box(15, 15, 20, 20)],
            [tiny],
            [box(-50, -50, -40, -40)],
        ],
    )
    fid, idx, info = shapefile_io.rasterize_layer(
        shapefile_io.read_shapefile(tmp_path / "p.shp"), T, SHAPE, EPSG
    )
    # Square minus hole
    assert np.count_nonzero(fid == 0) == 20 * 20 - 5 * 5
    # Vertex pixel
    assert idx[fid == 1].tolist() == [80 * SHAPE[1] + 80]
    # Third polygon off the grid
    assert info == {"n_features": 3, "n_outside": 1, "n_tiny": 1}
    write_shapefile(
        tmp_path / "pt.shp", [(X0 + 100.5, Y0 - 100.5)], kind="point"
    )
    fid, idx, _ = shapefile_io.rasterize_layer(
        shapefile_io.read_shapefile(tmp_path / "pt.shp"),
        T,
        SHAPE,
        EPSG,
        point_buffer_m=3.0,
    )
    # Pixel centers within 3 px of a pixel center
    assert len(idx) == 29


# --------------------------------------------------------------------------
# overlap ranking
# --------------------------------------------------------------------------
@pytest.fixture
def sweep(tmp_path):
    """Build a results folder with five maps and two observation layers.

    The layers are roads and yards.
    """
    roads = write_shapefile(
        tmp_path / "Roads.shp", [[box(20, 20, 40, 30)], [box(60, 20, 80, 30)]]
    )
    yards = write_shapefile(tmp_path / "Yards.shp", [[box(20, 100, 60, 140)]])
    road_px = np.zeros(SHAPE, bool)
    road_px[20:30, 20:40] = road_px[20:30, 60:80] = True
    yard_px = np.zeros(SHAPE, bool)
    yard_px[100:140, 20:60] = True
    # K value -> flood pixels
    maps = {
        # Exactly the roads
        0.5: road_px,
        # Exactly the yards
        1.0: yard_px,
        # Both
        1.5: road_px | yard_px,
        # Everything (high hit, high false alarm)
        2.0: np.ones(SHAPE, bool),
        # Nothing
        2.5: np.zeros(SHAPE, bool),
    }
    out = tmp_path / "run"
    rows = []
    for k, flood in maps.items():
        params = dict(
            focal_radius_m=5.0,
            max_slope_deg=5.0,
            water_buffer_m=4.0,
            k=k,
            min_area_m2=10.0,
        )
        data = np.where(flood, flood_index.FLOOD, flood_index.DRY).astype(
            np.uint8
        )
        # Masked strip
        data[190:, :] = flood_index.MASKED
        write_map(
            out
            / "maps"
            / f"flood_{sweep_parameters.combination_tag(params)}.tif",
            data,
        )
        rows.append(
            dict(params, threshold=0.1 * k, flood_area_m2=float(flood.sum()))
        )
    with open(out / "sweep_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return out, roads, yards


def test_rankings_per_layer_and_combined(sweep):
    """Each layer's best map is the one that floods exactly it.

    Together, the map flooding both wins.
    """
    out, roads, yards = sweep
    s = stage2_score_maps.score_and_rank_maps(
        [str(out)], [str(roads), str(yards)], top=3, area="scene", jobs=2
    )
    best = {name: rows[0]["k"] for name, rows in s["rankings"].items()}
    # Flooding the other layer is not penalized
    assert best["Roads"] in (0.5, 1.5) and best["Yards"] in (1.0, 1.5)
    assert (
        s["rankings"]["Roads"][0]["Roads_hit_pct"] == 100.0
        and s["rankings"]["Roads"][0]["Roads_false_alarm_pct"] == 0
    )
    assert (
        s["rankings"]["combined"][0]["k"] == 1.5
        and s["rankings"]["combined"][0]["all_TSS"] == 100.0
    )
    # Top N respected
    assert all(len(r) == 3 for r in s["rankings"].values())
    table = {
        float(r["k"]): r
        for r in csv.DictReader(open(out / "overlap" / "overlap_all.csv"))
    }
    assert (
        len(table) == 5
        and float(table[2.0]["all_hit_pct"]) == 100
        and float(table[2.0]["all_TSS"]) == 0
    )
    assert (
        float(table[0.5]["Yards_hit_pct"]) == 0
        and float(table[0.5]["Roads_features_hit_pct"]) == 100
    )
    # Joined from sweep_results.csv
    assert float(table[0.5]["scene_flood_area_m2"]) == 400
    assert (out / "overlap" / "top_Roads.csv").exists() and (
        out / "overlap" / "top_combined.csv"
    ).exists()
    obs = geotiff_io.read_raster(out / "overlap" / "observations.tif").data
    # Roads, yards, background
    assert obs[25, 30] == 2 and obs[120, 40] == 3 and obs[5, 5] == 1


def test_mean_combine_bbox_area_and_partial_feature_hits(sweep, tmp_path):
    """The bbox area clips the window.

    Features_hit_pct counts features; mean combines layers equally.
    """
    out, roads, yards = sweep
    half = np.zeros(SHAPE, np.uint8)
    # Only the first road polygon
    half[20:30, 20:40] = flood_index.FLOOD
    write_map(tmp_path / "single" / "flood_custom.tif", half)
    s = stage2_score_maps.score_and_rank_maps(
        [str(tmp_path / "single")],
        [str(roads), str(yards)],
        names=["road", "yard"],
        top=5,
        area="bbox",
        buffer_m=10,
        combine="mean",
        feature_min_pct=50,
    )
    full = next(
        csv.DictReader(
            open(tmp_path / "single" / "overlap" / "overlap_all.csv")
        )
    )
    assert (
        float(full["road_features_hit_pct"]) == 50
        and float(full["road_hit_pct"]) == 50
    )
    # (50 + 0) / 2
    assert float(full["mean_hit_pct"]) == pytest.approx(25)
    assert "overlap_all" in s["outputs"] and s["settings"]["combine"] == "mean"


def test_command_line(sweep, capsys):
    """The overlap command line writes tables and logs rankings.

    Runs ``python -m capella_flood.stage2_score_maps``.
    """
    out, roads, yards = sweep
    assert (
        stage2_score_maps.main(
            [
                str(out),
                "-s",
                str(roads),
                str(yards),
                "-n",
                "2",
                "--rank-by",
                "F1",
                "-o",
                str(out / "cli"),
            ]
        )
        == 0
    )
    log = (out / "cli" / "overlap.log").read_text()
    assert (
        "top 2 for Roads by F1" in log
        and "top 2 for all layers together (union) by F1" in log
    )
    assert len(list(csv.DictReader(open(out / "cli" / "top_Yards.csv")))) == 2


def test_errors(tmp_path, sweep):
    """Bad inputs fail with a clear message.

    Covers missing maps, shapefiles outside the maps and bad options.
    """
    out, roads, _ = sweep
    with pytest.raises(FileNotFoundError, match="write_maps: all"):
        # Folder without maps
        stage2_score_maps.find_flood_maps([str(tmp_path)])
    far = write_shapefile(
        tmp_path / "far.shp", [[box(5000, 5000, 5010, 5010)]]
    )
    with pytest.raises(ValueError, match="overlap the flood maps"):
        stage2_score_maps.score_and_rank_maps([str(out)], [str(far)])
    with pytest.raises(ValueError, match="rank_by"):
        stage2_score_maps.score_and_rank_maps(
            [str(out)], [str(roads)], rank_by="nope"
        )


# --------------------------------------------------------------------------
# isolated puddles
# --------------------------------------------------------------------------
def test_puddle_definition():
    """Patches touching an observation or permanent water are not puddles.

    Diagonal neighbors join patches.
    """
    flood = np.zeros((50, 50), bool)
    observed = np.zeros_like(flood)
    water = np.zeros_like(flood)
    observed[10:20, 10:20] = True
    water[:, 45:] = True
    # Spills out of an observation: attached
    flood[12:18, 12:22] = True
    # Touches the water edge (column 44 next to 45): attached
    flood[30:33, 42:45] = True
    # One diagonal patch: a single puddle
    flood[40, 5] = flood[41, 6] = True
    # Isolated block: a puddle
    flood[2:4, 30:32] = True
    land = ~observed & ~water
    # 10 m pixels
    s = observation_scoring.puddle_stats(
        flood, water, observed, land, pixel_area=100.0
    )
    assert s["puddles"] == 2
    assert s["puddles_per_km2"] == pytest.approx(2 / (land.sum() * 100 / 1e6))
    assert s["puddle_area_pct"] == pytest.approx(100 * 6 / land.sum())


def _speckled_sweep(tmp_path):
    """Build roads + yards observations and three maps.

    The maps are clean but incomplete, complete but speckled, and everything
    flooded.
    """
    roads = write_shapefile(
        tmp_path / "Roads.shp", [[box(20, 20, 40, 30)], [box(60, 20, 80, 30)]]
    )
    yards = write_shapefile(tmp_path / "Yards.shp", [[box(20, 100, 60, 140)]])
    clean = np.zeros(SHAPE, np.uint8)
    # Misses the second road
    clean[20:30, 20:40] = clean[100:140, 20:60] = flood_index.FLOOD
    speckled = clean.copy()
    # Finds every observation...
    speckled[20:30, 60:80] = flood_index.FLOOD
    # ...plus 50 isolated 2 x 2 specks on land
    for i in range(50):
        r, c = 150 + 4 * (i // 10), 100 + 4 * (i % 10)
        speckled[r : r + 2, c : c + 2] = flood_index.FLOOD
    # Everything: no isolated puddles at all
    flooded = np.full(SHAPE, flood_index.FLOOD, np.uint8)
    out = tmp_path / "run"
    for k, data in ((1.0, clean), (2.0, speckled), (0.0, flooded)):
        params = dict(
            focal_radius_m=5.0,
            max_slope_deg=5.0,
            water_buffer_m=0.0,
            k=k,
            min_area_m2=4.0,
        )
        write_map(
            out
            / "maps"
            / f"flood_{sweep_parameters.combination_tag(params)}.tif",
            data,
        )
    return out, [str(roads), str(yards)]


def test_false_alarm_weight_and_front_never_favor_over_flooding(tmp_path):
    """The flood-everything map has no puddles but never wins.

    W trades the clean and the speckled map.
    """
    out, shps = _speckled_sweep(tmp_path)
    s = stage2_score_maps.score_and_rank_maps(
        [str(out)], shps, area="scene", out_dir=tmp_path / "w1"
    )
    table = {
        float(r["k"]): r
        for r in csv.DictReader(open(tmp_path / "w1" / "overlap_all.csv"))
    }
    # Why puddles cannot rank
    assert int(table[0.0]["puddles"]) == 0 and int(table[2.0]["puddles"]) == 50
    # TSS: 100 - 0.53 beats 90 - 0
    assert s["rankings"]["combined"][0]["k"] == 2.0
    # Flooding everything: TSS 0, last
    assert s["rankings"]["combined"][-1]["k"] == 0.0
    front = list(csv.DictReader(open(tmp_path / "w1" / "front_combined.csv")))
    # Over-flooding is dominated: not on the front
    assert [float(r["k"]) for r in front] == [1.0, 2.0]
    # 200 speck pixels on the land background
    fa_speckle = 100 * 200 / (SHAPE[0] * SHAPE[1] - 2000)
    # W at which both score the same
    switch = 10 / fa_speckle
    assert (
        float(front[0]["weight_min"]) == pytest.approx(switch)
        and front[0]["weight_max"] == "inf"
    )
    assert float(front[1]["weight_min"]) == 0 and float(
        front[1]["weight_max"]
    ) == pytest.approx(switch)
    strict = stage2_score_maps.score_and_rank_maps(
        [str(out)],
        shps,
        area="scene",
        out_dir=tmp_path / "w30",
        false_alarm_weight=30,
    )
    assert (
        strict["rankings"]["combined"][0]["k"] == 1.0
        and "score_combined" in strict["rankings"]["combined"][0]
    )
    with pytest.raises(ValueError, match="rank_by='TSS'"):
        stage2_score_maps.score_and_rank_maps(
            [str(out)], shps, rank_by="F1", false_alarm_weight=2
        )


def test_winning_weight_ranges_skip_points_below_the_hull():
    """A front point below its neighbors' chord never wins.

    No false-alarm weight selects it.
    """
    # (55 at FA 2) lies below the line from (1, 50) to (3, 90)
    pts = [(0, 0), (1, 50), (2, 55), (3, 90)]
    front = [dict(fa=x, hit=y) for x, y in pts]
    w = observation_scoring.winning_weight_ranges(front, "hit", "fa")
    assert (
        w[0] == (50.0, float("inf"))
        and w[1] == (20.0, 50.0)
        and np.isnan(w[2][0])
        and w[3] == (0.0, 20.0)
    )


def test_maps_missing_from_the_sweep_table_are_skipped(sweep):
    """Left-over maps of an earlier run are skipped with a warning.

    They are scored only when asked for.
    """
    out, roads, yards = sweep
    stale = dict(
        focal_radius_m=5.0,
        max_slope_deg=5.0,
        water_buffer_m=4.0,
        k=9.0,
        min_area_m2=10.0,
    )
    write_map(
        out / "maps" / f"flood_{sweep_parameters.combination_tag(stale)}.tif",
        np.zeros(SHAPE, np.uint8),
    )
    s = stage2_score_maps.score_and_rank_maps(
        [str(out)], [str(roads)], area="scene"
    )
    assert (
        s["n_maps"] == 5
        and "earlier run" in (out / "overlap" / "overlap.log").read_text()
    )
    s = stage2_score_maps.score_and_rank_maps(
        [str(out)], [str(roads)], area="scene", include_unlisted=True
    )
    assert s["n_maps"] == 6


def test_permanent_water_is_not_background(tmp_path):
    """Open water does not dilute the false-alarm rate.

    Checked with open water inside the evaluation area.
    """
    roads = write_shapefile(tmp_path / "Roads.shp", [[box(20, 20, 40, 30)]])
    dry = np.zeros(SHAPE, np.uint8)
    dry[20:30, 20:40] = flood_index.FLOOD
    # 100 px false alarm on land
    dry[150:160, 150:160] = flood_index.FLOOD
    wet = dry.copy()
    # Half the scene is water
    wet[:, 100:] = np.where(
        wet[:, 100:] == flood_index.FLOOD,
        flood_index.FLOOD,
        flood_index.PERMANENT_WATER,
    )
    write_map(tmp_path / "a" / "flood_dry.tif", dry)
    write_map(tmp_path / "b" / "flood_wet.tif", wet)
    fa = {}
    for name in ("a", "b"):
        stage2_score_maps.score_and_rank_maps(
            [str(tmp_path / name)], [str(roads)], area="scene"
        )
        fa[name] = next(
            csv.DictReader(
                open(tmp_path / name / "overlap" / "overlap_all.csv")
            )
        )["Roads_false_alarm_pct"]
    # The flooded patch is land
    land_bg = {"a": SHAPE[0] * SHAPE[1] - 200, "b": SHAPE[0] * 100 - 200 + 100}
    assert float(fa["a"]) == pytest.approx(100 * 100 / land_bg["a"])
    # Rate on land only: higher
    assert float(fa["b"]) == pytest.approx(100 * 100 / land_bg["b"])


def test_map_file_names_in_every_table(sweep):
    """Each CSV starts with the map's file name so maps are easy to open."""
    out, roads, yards = sweep
    stage2_score_maps.score_and_rank_maps(
        [str(out)], [str(roads), str(yards)], top=2, area="scene"
    )
    for name in (
        "overlap_all.csv",
        "top_Roads.csv",
        "top_combined.csv",
        "front_combined.csv",
    ):
        rows = list(csv.DictReader(open(out / "overlap" / name)))
        assert rows and all(
            r["map_file"] == r["map"].rsplit("/", 1)[-1] for r in rows
        )
        assert rows[0]["map_file"].startswith("flood_r5_k") and rows[0][
            "map_file"
        ].endswith(".tif")
    assert (
        open(out / "overlap" / "top_combined.csv")
        .readline()
        .startswith("rank,map_file,")
    )
