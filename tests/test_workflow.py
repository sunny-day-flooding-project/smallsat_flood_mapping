"""End-to-end tests of the YAML-driven NDFI workflow and parameter sweep."""

import csv  # sweep table
import json  # summary file

import numpy as np  # array maths
import pytest  # test framework
import yaml  # configuration files

from capella_flood import grid, ndfi, raster, workflow  # modules under test
from conftest import make_flood_scene, write_capella_geo, write_float, write_geographic  # synthetic data

X0, Y0 = 400000.0, 3300000.0  # upper-left corner of the synthetic scenes (UTM 15N, ~29.8 N 94.0 W)
TRANSFORM_1M = (X0, 1.0, 0.0, Y0, 0.0, -1.0)  # 1 m grid shared by the synthetic scans
SHAPE = (160, 160)  # scene size in pixels (160 m x 160 m)
STEEP_X = X0 + 135.0  # terrain rises steeply east of this easting


def _geographic_layer(path, value_at, step=1e-5, nodata=None, dtype=np.float32):
    """Write a lat/lon raster covering the scene, with values from a function of UTM (x, y)."""
    lon_min, lat_min, lon_max, lat_max = grid.grid_lonlat_bounds(TRANSFORM_1M, SHAPE, 32615)  # scene box
    lon0, lat0 = lon_min - 20 * step, lat_max + 20 * step  # upper-left corner with a margin
    nx, ny = int((lon_max - lon0) / step) + 40, int((lat0 - lat_min) / step) + 40  # raster size
    lon, lat = np.meshgrid(lon0 + (np.arange(nx) + 0.5) * step, lat0 - (np.arange(ny) + 0.5) * step)  # centres
    x, y = grid.utm_forward(lat, lon, 15)  # their UTM coordinates
    return write_geographic(path, value_at(x, y).astype(dtype), lon0, lat0, step, nodata)


def _write_inputs(tmp_path, scene, scale_factors):
    """Capella-like scans (different scale factors) plus geographic water / DEM files and a reference."""
    paths = [str(write_capella_geo(tmp_path / f"scan{i}.tif", img, scale_factors[i], TRANSFORM_1M))
             for i, img in enumerate(scene["pre"] + [scene["post"]])]  # pre scans then the post scan
    river = lambda x, y: np.where((Y0 - y > 8) & (Y0 - y < 20), 12, 0)  # permanent water rows 8-20
    water = _geographic_layer(tmp_path / "jrc_like.tif", river, nodata=255, dtype=np.uint8)  # JRC-like layer
    hill = lambda x, y: np.where(x > STEEP_X, 0.3 * (x - STEEP_X), 0.0)  # flat, then a 17 deg slope
    dem = _geographic_layer(tmp_path / "dem.tif", hill, step=2e-5)  # ~2 m geographic DEM
    ref = write_float(tmp_path / "reference.tif", scene["flood"].astype(np.uint8), TRANSFORM_1M, nodata=None)  # truth
    return paths, str(water), str(dem), str(ref)


def _config(tmp_path, paths, n_pre, water, dem, **overrides):
    """Small-scene configuration (short focal radii and areas for a 160 m scene)."""
    cfg = dict(pre_flood=paths[:n_pre], post_flood=paths[n_pre:], output_dir=str(tmp_path / "out"),
               resolution_m=2.0,
               sweep=dict(focal_radius_m=[0, 4], k={"start": 0.5, "stop": 2.0, "step": 0.5},
                          min_area_m2=[16, 160], max_slope_deg=5, water_buffer_m=[0, 4]),
               ancillary=dict(water={"source": "file", "path": water},
                              dem={"source": "file", "path": dem, "resolution_m": 2.0}))  # settings
    return workflow._deep_merge(cfg, overrides)  # apply test-specific settings


def _truth_on_grid(mask, factor=2):
    """Majority-downsample a boolean truth mask by ``factor``."""
    h, w = (mask.shape[0] // factor) * factor, (mask.shape[1] // factor) * factor  # whole blocks
    return mask[:h, :w].reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3)) >= 0.5


@pytest.fixture
def event(tmp_path):
    """Synthetic event: two pre scans, one post scan, ancillary layers and a reference."""
    scene = make_flood_scene(shape=SHAPE, looks=4, n_pre=2, seed=3)  # synthetic scene
    return scene, *_write_inputs(tmp_path, scene, [1e-4, 8e-5, 1.2e-4])  # three different scale factors


def test_parse_values():
    """Scalars, lists and inclusive ranges expand to sorted unique values without drift."""
    assert workflow.parse_values(1.5) == [1.5]
    assert workflow.parse_values([50, 25, 50]) == [25.0, 50.0]
    assert workflow.parse_values({"start": 0.0, "stop": 2.0, "step": 0.1})[8] == 0.8  # exactly 0.8
    assert len(workflow.parse_values({"start": 0.0, "stop": 2.0, "step": 0.1})) == 21  # the paper's 21 values
    with pytest.raises(ValueError):
        workflow.parse_values({"start": 2, "stop": 1, "step": 0.1})


def test_sweep_with_reference_and_ancillary(tmp_path, event):
    """Every combination is evaluated; the best map matches the truth, water and slope are applied."""
    scene, paths, water, dem, ref = event  # inputs
    cfg = _config(tmp_path, paths, 2, water, dem, reference={"mask": ref})  # settings
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))  # YAML on disk, as a user would run it
    summary = workflow.run_workflow(tmp_path / "config.yaml")  # run everything
    out = tmp_path / "out"  # output folder
    rows = list(csv.DictReader(open(out / "sweep_results.csv")))  # sweep table
    assert summary["n_combinations"] == len(rows) == 2 * 4 * 2 * 1 * 2  # radius x k x area x slope x months
    assert {"focal_radius_m", "k", "min_area_m2", "threshold", "flood_area_m2", "ToAgr", "F1"} <= set(rows[0])
    best = summary["best"]  # chosen combination
    assert best["ToAgr"] == max(float(r["ToAgr"]) for r in rows) and best["ToAgr"] > 85  # highest IoU, and high
    fmap = raster.read_raster(summary["outputs"]["flood_map"]).data  # best flood map
    truth = _truth_on_grid(scene["flood"])  # truth on the 2 m grid
    flood = fmap == ndfi.FLOOD  # mapped flood
    assert (flood & truth).sum() / flood.sum() > 0.9 and (flood & truth).sum() / truth.sum() > 0.9  # precise, complete
    assert np.mean(fmap[5:9, :60] == ndfi.PERMANENT_WATER) > 0.95  # river (rows 10-18 m) from the water file
    assert np.all(fmap[:, 70:] == ndfi.MASKED)  # steep terrain east of 140 m masked by the DEM file
    freq = raster.read_raster(summary["outputs"]["flood_frequency"]).data  # robustness map
    assert np.nanmin(freq) >= 0 and np.nanmax(freq) <= 1 and np.nanmean(freq[truth]) > 0.5  # flood found often
    assert json.loads((out / "summary.json").read_text())["grid"]["epsg"] == 32615  # run record


def test_write_all_maps_and_no_best_without_reference(tmp_path, event):
    """write_maps: all writes one map per combination; without a reference no 'best' is chosen."""
    _, paths, water, dem, _ = event  # inputs
    cfg = _config(tmp_path, paths, 2, water, dem, sweep={"focal_radius_m": 4, "water_buffer_m": 0},
                  outputs={"write_maps": "all"})  # 1 x 4 x 2 x 1 x 1 combinations
    summary = workflow.run_workflow(cfg)  # run
    assert len(list((tmp_path / "out" / "maps").glob("flood_r4_k*_a*_s5_w0.tif"))) == 8  # one map each
    assert summary["best"] is None and "flood_map" not in summary["outputs"]  # nothing to rank by
    cfg["outputs"]["write_maps"], cfg["output_dir"] = "best", str(tmp_path / "out_best")  # ask for a best map
    summary = workflow.run_workflow(cfg)  # rerun
    assert "flood_map" not in summary["outputs"] and any("no reference" in w for w in summary["warnings"])  # explained


def test_single_pre_scan_single_combination_linear_mode(tmp_path):
    """One pre scan, linear NDFI, no ancillary data and one combination still produce a map."""
    scene = make_flood_scene(shape=SHAPE, looks=4, n_pre=1, seed=5)  # minimal dataset
    paths = [str(write_capella_geo(tmp_path / f"s{i}.tif", img, sf, TRANSFORM_1M))
             for i, (img, sf) in enumerate(zip(scene["pre"] + [scene["post"]], [1e-4, 9e-5]))]  # two scans
    cfg = dict(pre_flood=paths[:1], post_flood=paths[1:], output_dir=str(tmp_path / "out"), resolution_m=2.0,
               ndfi={"mode": "linear"}, sweep={"focal_radius_m": 4, "k": 1.0, "min_area_m2": 40},
               ancillary={"water": {"source": "none"}, "dem": {"source": "none"}})  # settings
    summary = workflow.run_workflow(cfg)  # run
    fmap = raster.read_raster(summary["outputs"]["flood_map"]).data  # the single map
    truth = _truth_on_grid(scene["flood"])  # truth on the grid
    assert summary["n_combinations"] == 1 and ((fmap == ndfi.FLOOD) & truth).sum() / truth.sum() > 0.8


def test_missing_inputs_fail_fast(tmp_path, event):
    """All missing paths are listed before any processing starts."""
    _, paths, _, _, _ = event  # inputs
    cfg = dict(pre_flood=paths[:1], post_flood=paths[2:], output_dir=str(tmp_path / "o"),
               ancillary={"water": {"source": "file", "path": "nope/water.tif"},
                          "dem": {"source": "file", "path": "nope/dem.tif"}})  # bad ancillary paths
    with pytest.raises(FileNotFoundError) as err:
        workflow.run_workflow(cfg)
    assert "water.tif" in str(err.value) and "dem.tif" in str(err.value)  # both listed


def test_example_config_parses(tmp_path):
    """The shipped example configuration is valid and expands to the documented sweep."""
    path = tmp_path / "example.yaml"  # output file
    assert workflow.main([str(path), "--example"]) == 0  # CLI writes the template
    cfg = workflow.load_config(path)  # parse with defaults
    values = workflow.sweep_values(cfg)  # expanded sweep
    assert values["focal_radius_m"] == [25.0, 50.0, 75.0] and len(values["k"]) == 16  # documented values
    assert cfg["ancillary"]["water"]["source"] == "nhd" and values["water_buffer_m"] == [0.0]  # vector water default
    assert 466 not in cfg["ancillary"]["water"]["nhd"]["waterbody_ftypes"]  # marshes are never permanent water
    assert cfg["ancillary"]["dem"]["source"] == "usgs_3dep"


def test_run_log_has_timestamped_steps_and_is_closed(tmp_path, event):
    """run.log records every numbered step with timestamps; its handler is removed after the run."""
    import logging  # handler inspection
    import re  # line format

    _, paths, water, dem, ref = event  # inputs
    cfg = _config(tmp_path, paths, 2, water, dem, reference={"mask": ref}, sweep={"focal_radius_m": 4})  # settings
    workflow.run_workflow(cfg)  # run
    lines = (tmp_path / "out" / "run.log").read_text().splitlines()  # log contents
    stamp = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \| (INFO|WARNING|ERROR|DEBUG) +\| capella_flood\.")  # format
    assert lines and all(stamp.match(line) for line in lines)  # every line timestamped and attributed
    text = "\n".join(lines)  # whole log
    for i in range(1, workflow.N_STEPS + 1):  # every step starts and finishes
        assert f"[{i}/{workflow.N_STEPS}] done in" in text
    assert "best combination by ToAgr" in text and "finished in" in text  # helpful summary lines
    assert "water layer (file)" in text and "slope (file" in text  # ancillary statistics from other modules
    assert "water buffer +4 m" in text and "permanent water inside the scan overlap" in text  # buffered masks
    handlers = logging.getLogger("capella_flood").handlers  # package handlers after the run
    assert not any(isinstance(h, logging.FileHandler) for h in handlers)  # no leaked file handles


def test_failures_are_logged_with_the_reason(tmp_path, event):
    """An error inside a step is written to run.log (step, reason and traceback) and re-raised."""
    _, paths, _, _, _ = event  # inputs
    cfg = dict(pre_flood=paths[:1], post_flood=paths[2:], output_dir=str(tmp_path / "o"),
               scale_factors={"scan0.tif": None},  # override the metadata: scan0 cannot be calibrated
               ancillary={"water": {"source": "none"}, "dem": {"source": "none"}})  # no downloads needed
    with pytest.raises(ValueError, match="scale_factor"):
        workflow.run_workflow(cfg)
    log = (tmp_path / "o" / "run.log").read_text()  # log of the failed run
    assert "[1/8] Reading scan headers and Capella metadata failed after" in log and "Traceback" in log


def test_command_line_logs_every_step(tmp_path, event):
    """``python -m capella_flood.workflow`` logs workflow steps (module runs as __main__) to console and run.log."""
    import subprocess  # run the real command line
    import sys  # current interpreter

    _, paths, water, dem, _ = event  # inputs
    cfg = _config(tmp_path, paths, 2, water, dem, sweep={"focal_radius_m": 4, "k": 1.5})  # small sweep
    (tmp_path / "cli.yaml").write_text(yaml.safe_dump(cfg))  # YAML on disk
    proc = subprocess.run([sys.executable, "-m", "capella_flood.workflow", str(tmp_path / "cli.yaml")],
                          capture_output=True, text=True, timeout=300)  # real CLI
    assert proc.returncode == 0, proc.stderr  # success
    for text in (proc.stderr, (tmp_path / "out" / "run.log").read_text()):  # console and file
        assert "capella_flood.workflow" in text and "[1/8] Reading scan headers" in text and "finished in" in text


def test_normalization_removes_a_calibration_offset(tmp_path):
    """A 7 dB calibration offset in the flood scan is estimated, removed, and improves the flood map."""
    scene = make_flood_scene(shape=SHAPE, looks=4, n_pre=2, seed=11)  # synthetic event
    scene["post"] = scene["post"] * 10 ** (-0.7)  # flood scan 7 dB too dark everywhere (calibration error)
    paths, water, dem, ref = _write_inputs(tmp_path, scene, [1e-4, 8e-5, 1.2e-4])  # inputs
    results = {}  # best agreement with and without normalization
    for enabled in (True, False):
        cfg = _config(tmp_path, paths, 2, water, dem, reference={"mask": ref}, output_dir=str(tmp_path / f"o{enabled}"),
                      normalization={"enabled": enabled}, sweep={"focal_radius_m": 4, "water_buffer_m": 0})
        summary = workflow.run_workflow(cfg)  # run
        results[enabled] = summary["best"]["ToAgr"]  # best IoU over the k / area sweep
        if enabled:  # estimate and log
            assert summary["normalization"]["offset_db"] == pytest.approx(-7.0, abs=0.7)
            assert "removed -" in (tmp_path / "oTrue" / "run.log").read_text()
            assert any("check the calibration" in w for w in summary["warnings"])  # large offset flagged
    assert results[True] > 80 and results[True] > results[False] + 5  # normalization clearly helps


def test_removed_water_options_fail_with_a_clear_message(tmp_path, event):
    """Configurations written for the old C-CAP / NAIP / JRC water masking stop before any processing."""
    _, paths, water, dem, _ = event  # inputs
    cfg = _config(tmp_path, paths, 2, water, dem, ancillary={"water": {"source": "auto"}})
    with pytest.raises(ValueError, match="were removed"):
        workflow.run_workflow(cfg)
    cfg = _config(tmp_path, paths, 2, water, dem)
    cfg["sweep"] = {"water_min_months": 4}
    with pytest.raises(ValueError, match="water_buffer_m"):
        workflow.run_workflow(cfg)


def test_buffered_water_mask_is_applied(tmp_path, event):
    """A positive water buffer widens the permanent-water class in the flood map by that distance."""
    _, paths, water, dem, _ = event  # inputs
    cfg = _config(tmp_path, paths, 2, water, dem, sweep={"focal_radius_m": 4, "k": 1.5, "min_area_m2": 16,
                                                          "water_buffer_m": [0, 6]}, outputs={"write_maps": "all"})
    workflow.run_workflow(cfg)
    maps = {b: raster.read_raster(next((tmp_path / "out" / "maps").glob(f"flood_*_w{b}.tif"))).data for b in (0, 6)}
    n0, n6 = (np.count_nonzero(maps[b][:, :60] == ndfi.PERMANENT_WATER) for b in (0, 6))  # flat western part
    assert n6 - n0 == pytest.approx(2 * 3 * 60, rel=0.15)  # 6 m = 3 px on a 2 m grid, on both banks of the river
