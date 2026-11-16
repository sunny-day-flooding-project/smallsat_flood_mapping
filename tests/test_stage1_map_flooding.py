"""End-to-end tests of the YAML-driven NDFI workflow and parameter sweep."""

# Sweep table
import csv

# Summary file
import json

# Array math
import numpy as np

# Test framework
import pytest

# Configuration files
import yaml

# Building blocks under test
from capella_flood.core import (
    analysis_grid,
    flood_index,
    geotiff_io,
    sweep_parameters,
)

# Stage programs under test
from capella_flood import stage1_map_flooding

# Synthetic data
from conftest import (
    make_flood_scene,
    write_capella_geo,
    write_float,
    write_geographic,
)

# Upper-left corner of the synthetic scenes (UTM 15N, ~29.8 N 94.0 W)
X0, Y0 = 400000.0, 3300000.0
# 1 m grid shared by the synthetic scans
TRANSFORM_1M = (X0, 1.0, 0.0, Y0, 0.0, -1.0)
# Scene size in pixels (160 m x 160 m)
SHAPE = (160, 160)
# Terrain rises steeply east of this easting
STEEP_X = X0 + 135.0


def _geographic_layer(
    path, value_at, step=1e-5, nodata=None, dtype=np.float32
):
    """Write a lat/lon raster covering the scene.

    Its values come from a function of UTM (x, y).
    """
    # Scene box
    lon_min, lat_min, lon_max, lat_max = analysis_grid.grid_lonlat_bounds(
        TRANSFORM_1M, SHAPE, 32615
    )
    # Upper-left corner with a margin
    lon0, lat0 = lon_min - 20 * step, lat_max + 20 * step
    # Raster size
    nx, ny = (
        int((lon_max - lon0) / step) + 40,
        int((lat0 - lat_min) / step) + 40,
    )
    # Centers
    lon, lat = np.meshgrid(
        lon0 + (np.arange(nx) + 0.5) * step,
        lat0 - (np.arange(ny) + 0.5) * step,
    )
    # Their UTM coordinates
    x, y = analysis_grid.latlon_to_utm(lat, lon, 15)
    return write_geographic(
        path, value_at(x, y).astype(dtype), lon0, lat0, step, nodata
    )


def _write_inputs(tmp_path, scene, scale_factors):
    """Build Capella-like scans plus ancillary files and a reference.

    The scans use different scale factors; water and DEM files are geographic.
    """
    paths = [
        str(
            write_capella_geo(
                tmp_path / f"scan{i}.tif", img, scale_factors[i], TRANSFORM_1M
            )
        )
        # Pre scans then the post scan
        for i, img in enumerate(scene["pre"] + [scene["post"]])
    ]

    # Permanent water rows 8-20
    def river(x, y):
        """Return water class 12 on rows 8-20, else 0."""
        return np.where((Y0 - y > 8) & (Y0 - y < 20), 12, 0)

    # JRC-like layer
    water = _geographic_layer(
        tmp_path / "jrc_like.tif", river, nodata=255, dtype=np.uint8
    )

    # Flat, then a 17 deg slope
    def hill(x, y):
        """Return 0 m elevation, rising 0.3 m per m east of STEEP_X."""
        return np.where(x > STEEP_X, 0.3 * (x - STEEP_X), 0.0)

    # ~2 m geographic DEM
    dem = _geographic_layer(tmp_path / "dem.tif", hill, step=2e-5)
    # Truth
    ref = write_float(
        tmp_path / "reference.tif",
        scene["flood"].astype(np.uint8),
        TRANSFORM_1M,
        nodata=None,
    )
    return paths, str(water), str(dem), str(ref)


def _config(tmp_path, paths, n_pre, water, dem, **overrides):
    """Return a configuration for the small test scene.

    Focal radii and areas are short to suit a 160 m scene.
    """
    cfg = dict(
        pre_flood=paths[:n_pre],
        post_flood=paths[n_pre:],
        output_dir=str(tmp_path / "out"),
        resolution_m=2.0,
        sweep=dict(
            focal_radius_m=[0, 4],
            k={"start": 0.5, "stop": 2.0, "step": 0.5},
            min_area_m2=[16, 160],
            max_slope_deg=5,
            water_buffer_m=[0, 4],
        ),
        ancillary=dict(
            water={"source": "file", "path": water},
            # Settings
            dem={"source": "file", "path": dem, "resolution_m": 2.0},
        ),
    )
    # Apply test-specific settings
    return stage1_map_flooding._deep_merge(cfg, overrides)


def _truth_on_grid(mask, factor=2):
    """Majority-downsample a boolean truth mask by ``factor``."""
    # Whole blocks
    h, w = (mask.shape[0] // factor) * factor, (
        mask.shape[1] // factor
    ) * factor
    return (
        mask[:h, :w]
        .reshape(h // factor, factor, w // factor, factor)
        .mean(axis=(1, 3))
        >= 0.5
    )


@pytest.fixture
def event(tmp_path):
    """Build a synthetic event.

    Two pre scans, one post scan, ancillary layers and a reference.
    """
    # Synthetic scene
    scene = make_flood_scene(shape=SHAPE, looks=4, n_pre=2, seed=3)
    # Three different scale factors
    return scene, *_write_inputs(tmp_path, scene, [1e-4, 8e-5, 1.2e-4])


def test_expand_sweep_spec():
    """Sweep entries expand to sorted unique values without drift.

    Covers scalars, lists and inclusive ranges.
    """
    assert sweep_parameters.expand_sweep_spec(1.5) == [1.5]
    assert sweep_parameters.expand_sweep_spec([50, 25, 50]) == [25.0, 50.0]
    # Exactly 0.8
    assert (
        sweep_parameters.expand_sweep_spec(
            {"start": 0.0, "stop": 2.0, "step": 0.1}
        )[8]
        == 0.8
    )
    # The paper's 21 values
    assert (
        len(
            sweep_parameters.expand_sweep_spec(
                {"start": 0.0, "stop": 2.0, "step": 0.1}
            )
        )
        == 21
    )
    with pytest.raises(ValueError):
        sweep_parameters.expand_sweep_spec(
            {"start": 2, "stop": 1, "step": 0.1}
        )


def test_sweep_with_reference_and_ancillary(tmp_path, event):
    """Every combination is evaluated.

    The best map matches the truth, water and slope are applied.
    """
    # Inputs
    scene, paths, water, dem, ref = event
    # Settings
    cfg = _config(tmp_path, paths, 2, water, dem, reference={"mask": ref})
    # YAML on disk, as a user would run it
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    # Run everything
    summary = stage1_map_flooding.run_workflow(tmp_path / "config.yaml")
    # Output folder
    out = tmp_path / "out"
    # Sweep table
    rows = list(csv.DictReader(open(out / "sweep_results.csv")))
    # Radius x k x area x slope x water buffer
    assert summary["n_combinations"] == len(rows) == 2 * 4 * 2 * 1 * 2
    assert {
        "focal_radius_m",
        "k",
        "min_area_m2",
        "threshold",
        "flood_area_m2",
        "ToAgr",
        "F1",
    } <= set(rows[0])
    # Chosen combination
    best = summary["best"]
    # Highest IoU, and high
    assert (
        best["ToAgr"] == max(float(r["ToAgr"]) for r in rows)
        and best["ToAgr"] > 85
    )
    # Best flood map
    fmap = geotiff_io.read_raster(summary["outputs"]["flood_map"]).data
    # Truth on the 2 m grid
    truth = _truth_on_grid(scene["flood"])
    # Mapped flood
    flood = fmap == flood_index.FLOOD
    # Precise, complete
    assert (flood & truth).sum() / flood.sum() > 0.9 and (
        flood & truth
    ).sum() / truth.sum() > 0.9
    # River (rows 10-18 m) from the water file
    assert np.mean(fmap[5:9, :60] == flood_index.PERMANENT_WATER) > 0.95
    # Steep terrain east of 140 m masked by the DEM file
    assert np.all(fmap[:, 70:] == flood_index.MASKED)
    # Robustness map
    freq = geotiff_io.read_raster(summary["outputs"]["flood_frequency"]).data
    # Flood found often
    assert (
        np.nanmin(freq) >= 0
        and np.nanmax(freq) <= 1
        and np.nanmean(freq[truth]) > 0.5
    )
    # Run record
    assert (
        json.loads((out / "summary.json").read_text())["grid"]["epsg"] == 32615
    )


def test_write_all_maps_and_no_best_without_reference(tmp_path, event):
    """write_maps: all writes one map per combination.

    Without a reference no 'best' is chosen.
    """
    # Inputs
    _, paths, water, dem, _ = event
    cfg = _config(
        tmp_path,
        paths,
        2,
        water,
        dem,
        sweep={"focal_radius_m": 4, "water_buffer_m": 0},
        # 1 x 4 x 2 x 1 x 1 combinations
        outputs={"write_maps": "all"},
    )
    # Run
    summary = stage1_map_flooding.run_workflow(cfg)
    # One map each
    assert (
        len(list((tmp_path / "out" / "maps").glob("flood_r4_k*_a*_s5_w0.tif")))
        == 8
    )
    # Nothing to rank by
    assert summary["best"] is None and "flood_map" not in summary["outputs"]
    # Ask for a best map
    cfg["outputs"]["write_maps"], cfg["output_dir"] = "best", str(
        tmp_path / "out_best"
    )
    # Rerun
    summary = stage1_map_flooding.run_workflow(cfg)
    # Explained
    assert "flood_map" not in summary["outputs"] and any(
        "no reference" in w for w in summary["warnings"]
    )


def test_single_pre_scan_single_combination_linear_mode(tmp_path):
    """A minimal configuration still produces a map.

    One pre scan, linear NDFI, no ancillary data and one combination.
    """
    # Minimal dataset
    scene = make_flood_scene(shape=SHAPE, looks=4, n_pre=1, seed=5)
    paths = [
        str(write_capella_geo(tmp_path / f"s{i}.tif", img, sf, TRANSFORM_1M))
        # Two scans
        for i, (img, sf) in enumerate(
            zip(scene["pre"] + [scene["post"]], [1e-4, 9e-5])
        )
    ]
    cfg = dict(
        pre_flood=paths[:1],
        post_flood=paths[1:],
        output_dir=str(tmp_path / "out"),
        resolution_m=2.0,
        ndfi={"mode": "linear"},
        sweep={"focal_radius_m": 4, "k": 1.0, "min_area_m2": 40},
        # Settings
        ancillary={"water": {"source": "none"}, "dem": {"source": "none"}},
    )
    # Run
    summary = stage1_map_flooding.run_workflow(cfg)
    # The single map
    fmap = geotiff_io.read_raster(summary["outputs"]["flood_map"]).data
    # Truth on the grid
    truth = _truth_on_grid(scene["flood"])
    assert (
        summary["n_combinations"] == 1
        and ((fmap == flood_index.FLOOD) & truth).sum() / truth.sum() > 0.8
    )


def test_missing_inputs_fail_fast(tmp_path, event):
    """All missing paths are listed before any processing starts."""
    # Inputs
    _, paths, _, _, _ = event
    cfg = dict(
        pre_flood=paths[:1],
        post_flood=paths[2:],
        output_dir=str(tmp_path / "o"),
        ancillary={
            "water": {"source": "file", "path": "nope/water.tif"},
            # Bad ancillary paths
            "dem": {"source": "file", "path": "nope/dem.tif"},
        },
    )
    with pytest.raises(FileNotFoundError) as err:
        stage1_map_flooding.run_workflow(cfg)
    # Both listed
    assert "water.tif" in str(err.value) and "dem.tif" in str(err.value)


def test_example_config_parses(tmp_path):
    """The shipped example configuration is valid.

    It expands to the documented sweep.
    """
    # Output file
    path = tmp_path / "example.yaml"
    # CLI writes the template
    assert stage1_map_flooding.main([str(path), "--example"]) == 0
    # Parse with defaults
    cfg = stage1_map_flooding.load_config(path)
    # Expanded sweep
    values = stage1_map_flooding.expand_sweep(cfg)
    # Documented values
    assert (
        values["focal_radius_m"] == [25.0, 50.0, 75.0]
        and len(values["k"]) == 16
    )
    # Vector water default
    assert cfg["ancillary"]["water"]["source"] == "nhd" and values[
        "water_buffer_m"
    ] == [0.0]
    # Marshes are never permanent water
    assert 466 not in cfg["ancillary"]["water"]["nhd"]["waterbody_ftypes"]
    assert cfg["ancillary"]["dem"]["source"] == "usgs_3dep"


def test_run_log_has_timestamped_steps_and_is_closed(tmp_path, event):
    """run.log records every numbered step with timestamps.

    Its handler is removed after the run.
    """
    # Handler inspection
    import logging

    # Line format
    import re

    # Inputs
    _, paths, water, dem, ref = event
    # Settings
    cfg = _config(
        tmp_path,
        paths,
        2,
        water,
        dem,
        reference={"mask": ref},
        sweep={"focal_radius_m": 4},
    )
    # Run
    stage1_map_flooding.run_workflow(cfg)
    # Log contents
    lines = (tmp_path / "out" / "run.log").read_text().splitlines()
    # Format
    stamp = re.compile(
        r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \| "
        r"(INFO|WARNING|ERROR|DEBUG) +\| (stage\w+|core\.\w+) +\| "
    )
    # Every line timestamped and attributed
    assert lines and all(stamp.match(line) for line in lines)
    # Whole log
    text = "\n".join(lines)
    # Every step starts and finishes
    for i in range(1, stage1_map_flooding.N_STEPS + 1):
        assert f"[{i}/{stage1_map_flooding.N_STEPS}] done in" in text
    # Helpful summary lines
    assert "best combination by ToAgr" in text and "finished in" in text
    # Ancillary statistics from other modules
    assert "water layer (file)" in text and "slope (file" in text
    # Buffered masks
    assert (
        "water buffer +4 m" in text
        and "permanent water inside the scan overlap" in text
    )
    # Package handlers after the run
    handlers = logging.getLogger("capella_flood").handlers
    # No leaked file handles
    assert not any(isinstance(h, logging.FileHandler) for h in handlers)


def test_failures_are_logged_with_the_reason(tmp_path, event):
    """An error inside a step is logged and re-raised.

    run.log records the step, the reason and the traceback.
    """
    # Inputs
    _, paths, _, _, _ = event
    cfg = dict(
        pre_flood=paths[:1],
        post_flood=paths[2:],
        output_dir=str(tmp_path / "o"),
        # Override the metadata: scan0 cannot be calibrated
        scale_factors={"scan0.tif": None},
        # No downloads needed
        ancillary={"water": {"source": "none"}, "dem": {"source": "none"}},
    )
    with pytest.raises(ValueError, match="scale_factor"):
        stage1_map_flooding.run_workflow(cfg)
    # Log of the failed run
    log = (tmp_path / "o" / "run.log").read_text()
    assert (
        "[1/8] Reading scan headers and Capella metadata failed after" in log
        and "Traceback" in log
    )


def test_command_line_logs_every_step(tmp_path, event):
    """The stage 1 command line logs its steps.

    ``python -m capella_flood.stage1_map_flooding`` runs the module as
    __main__ and logs to the console and run.log.
    """
    # Run the real command line
    import subprocess

    # Current interpreter
    import sys

    # Inputs
    _, paths, water, dem, _ = event
    # Small sweep
    cfg = _config(
        tmp_path, paths, 2, water, dem, sweep={"focal_radius_m": 4, "k": 1.5}
    )
    # YAML on disk
    (tmp_path / "cli.yaml").write_text(yaml.safe_dump(cfg))
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "capella_flood.stage1_map_flooding",
            str(tmp_path / "cli.yaml"),
        ],
        # Real CLI
        capture_output=True,
        text=True,
        timeout=300,
    )
    # Success
    assert proc.returncode == 0, proc.stderr
    # Console and file
    for text in (proc.stderr, (tmp_path / "out" / "run.log").read_text()):
        assert (
            "stage1_map_flooding" in text
            and "[1/8] Reading scan headers" in text
            and "finished in" in text
        )


def test_normalization_removes_a_calibration_offset(tmp_path):
    """A 7 dB calibration offset in the flood scan is removed.

    The offset is estimated and removing it improves the flood map.
    """
    # Synthetic event
    scene = make_flood_scene(shape=SHAPE, looks=4, n_pre=2, seed=11)
    # Flood scan 7 dB too dark everywhere (calibration error)
    scene["post"] = scene["post"] * 10 ** (-0.7)
    # Inputs
    paths, water, dem, ref = _write_inputs(
        tmp_path, scene, [1e-4, 8e-5, 1.2e-4]
    )
    # Best agreement with and without normalization
    results = {}
    for enabled in (True, False):
        cfg = _config(
            tmp_path,
            paths,
            2,
            water,
            dem,
            reference={"mask": ref},
            output_dir=str(tmp_path / f"o{enabled}"),
            normalization={"enabled": enabled},
            sweep={"focal_radius_m": 4, "water_buffer_m": 0},
        )
        # Run
        summary = stage1_map_flooding.run_workflow(cfg)
        # Best IoU over the k / area sweep
        results[enabled] = summary["best"]["ToAgr"]
        # Estimate and log
        if enabled:
            assert summary["normalization"]["offset_db"] == pytest.approx(
                -7.0, abs=0.7
            )
            assert "removed -" in (tmp_path / "oTrue" / "run.log").read_text()
            # Large offset flagged
            assert any(
                "check the calibration" in w for w in summary["warnings"]
            )
    # Normalization clearly helps
    assert results[True] > 80 and results[True] > results[False] + 5


def test_removed_water_options_fail_with_a_clear_message(tmp_path, event):
    """Removed water sources stop the run before any processing.

    Covers configurations for the old C-CAP / NAIP / JRC water masking.
    """
    # Inputs
    _, paths, water, dem, _ = event
    cfg = _config(
        tmp_path, paths, 2, water, dem, ancillary={"water": {"source": "auto"}}
    )
    with pytest.raises(ValueError, match="were removed"):
        stage1_map_flooding.run_workflow(cfg)
    cfg = _config(tmp_path, paths, 2, water, dem)
    cfg["sweep"] = {"water_min_months": 4}
    with pytest.raises(ValueError, match="water_buffer_m"):
        stage1_map_flooding.run_workflow(cfg)


def test_buffered_water_mask_is_applied(tmp_path, event):
    """A positive water buffer widens the permanent-water class.

    The class grows by the buffer distance in the flood map.
    """
    # Inputs
    _, paths, water, dem, _ = event
    cfg = _config(
        tmp_path,
        paths,
        2,
        water,
        dem,
        sweep={
            "focal_radius_m": 4,
            "k": 1.5,
            "min_area_m2": 16,
            "water_buffer_m": [0, 6],
        },
        outputs={"write_maps": "all"},
    )
    stage1_map_flooding.run_workflow(cfg)
    maps = {
        b: geotiff_io.read_raster(
            next((tmp_path / "out" / "maps").glob(f"flood_*_w{b}.tif"))
        ).data
        for b in (0, 6)
    }
    # Flat western part
    n0, n6 = (
        np.count_nonzero(maps[b][:, :60] == flood_index.PERMANENT_WATER)
        for b in (0, 6)
    )
    # 6 m = 3 px on a 2 m grid, on both banks of the river
    assert n6 - n0 == pytest.approx(2 * 3 * 60, rel=0.15)
