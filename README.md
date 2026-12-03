# capella_flood

Flood mapping from **Capella Space X-band SAR** imagery with the Normalized
Difference Flood Index (NDFI) change-detection method of **Hamidi et al.
(2023)**, plus tools to calibrate the method against flooding observed on the
ground.

The paper's Google Earth Engine workflow is reimplemented in plain Python, so it
runs on local Capella GeoTIFFs without an Earth Engine account. Two things are
added to the published method:

* **Parameter sweeps.** Every tuning parameter (smoothing radius, threshold
  coefficient `k`, minimum flood area, slope limit, water-mask buffer) can be
  given as a list or range. One flood map is made per combination.
* **Scoring against observations.** The sweep's maps are ranked against
  shapefiles of flooding seen on the ground (e.g. reported road and yard
  flooding), and the results are analyzed in a set of figures.

> Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani, H. (2023).
> Fast flood extent monitoring with SAR change detection using Google Earth
> Engine. *IEEE Trans. Geosci. Remote Sens.* 61, 4201419.
> doi:10.1109/TGRS.2023.3240097

---

## Contents

1. [How the pieces fit together](#how-the-pieces-fit-together)
2. [Installation](#installation)
3. [Worked example (start here)](#worked-example-start-here)
4. [Stage 1 – Map flooding: `stage1_map_flooding`](#stage-1--map-flooding-stage1_map_flooding)
5. [Stage 2 – Score the maps: `stage2_score_maps`](#stage-2--score-the-maps-stage2_score_maps)
6. [Stage 3 – Analyze: figures and agreement maps](#stage-3--analyze-figures-and-agreement-maps)
7. [Stage 4 – Compare runs: `stage4_compare_runs`](#stage-4--compare-runs-stage4_compare_runs)
8. [Method details](#method-details)
9. [Code guide](#code-guide)
10. [Replicating the paper, and differences from it](#replicating-the-paper-and-differences-from-it)
11. [Practical notes for Capella data](#practical-notes-for-capella-data)
12. [Development: tests and style](#development-tests-and-style)
13. [References](#references)

---

## How the pieces fit together

The work happens in **three stages**, run in order. Each stage is one program
(`python -m capella_flood.<program>`) whose file name starts with its stage
number, and each stage reads the folder the previous one wrote.

```text
STAGE 1  MAP FLOODING          stage1_map_flooding          scans + config.yaml
         one flood map per parameter setting                  -> results/<event>/
                │
                ▼
STAGE 2  SCORE THE MAPS        stage2_score_maps            + observed-flooding shapefiles
         rank the maps against what people saw                -> results/<event>/overlap/
                │
                ▼
STAGE 3  ANALYZE (any order, all optional; each reads results/<event>/overlap/)
   3a    stage3a_sensitivity_figures   figures 1-6:   which parameters matter
   3b    stage3b_consensus_map         agreement map of the best maps
   3c    stage3c_diagnostic_figures    figures 7-10:  what the observations can tell
   3d    stage3d_landcover_figures     figures 11-12: land cover and flooded roads
                                       (+ C-CAP rasters, road centerlines)
   3e    stage3e_evaluation_area       rankings under other evaluation areas
                                       (re-runs stage 2 per area)
                │
                ▼
STAGE 4  COMPARE RUNS          stage4_compare_runs          2-3 finished runs
         e.g. 1 m vs 0.5 m grid                               -> results/<comparison>/
```

Stages 1-3 are the core workflow; stage 4 is only needed to compare runs.

### Repository layout

```text
capella_flood/
  stage1_map_flooding.py          STAGE 1 program: scans -> flood maps (parameter sweep)
  stage2_score_maps.py            STAGE 2 program: score and rank maps against observations
  stage3a_sensitivity_figures.py  STAGE 3 program: figures 1-6 (parameter sensitivity)
  stage3b_consensus_map.py        STAGE 3 program: agreement map of the best maps
  stage3c_diagnostic_figures.py   STAGE 3 program: figures 7-10 (observation diagnostics)
  stage3d_landcover_figures.py    STAGE 3 program: figures 11-12 (land cover, road profiles)
  stage3e_evaluation_area.py      STAGE 3 program: rankings under different evaluation areas
  stage4_compare_runs.py          STAGE 4 program: overlay 2-3 finished runs
  core/                           building blocks; never run directly
    geotiff_io.py                   read/write GeoTIFFs; calibrate Capella pixels to sigma0
    analysis_grid.py                common grid of the scans; resampling; UTM <-> lat/lon
    flood_index.py                  the NDFI method: composites, index, threshold, masks
    permanent_water.py              mask of normal (non-flood) water: NHD, shapefiles, rasters
    terrain_slope.py                slope from downloaded elevation tiles
    download_cache.py               download a file once and reuse it
    reference_agreement.py          agreement with a reference flood map (optional)
    shapefile_io.py                 read shapefiles; burn them onto the grid
    observation_scoring.py          presence-only scores (hit / false-alarm rates), ranking
    sweep_parameters.py             names, labels and file-name tags of the swept parameters
    scored_maps.py                  read stage 2 results back in for stage 3
    finished_runs.py                read finished runs' tables back in for stages 3e and 4
    statistics.py                   sensitivity indices, ROC AUC, Firth logistic fit
    plot_style.py                   shared figure colors, style and map helpers
    run_logging.py                  console and log-file logging
tests/                            one test file per module (test_<module>.py)
sea_level.yaml                    configuration of the September 2025 Core Sound event
setup.cfg                         lint settings (PEP 8, numpy docstrings)
```

### Which program answers which question?

| Program | Question it answers | Reads | Writes |
|---|---|---|---|
| `stage1_map_flooding` | *Where did it flood, for every parameter setting?* | YAML config, scans | `results/<event>/` |
| `stage2_score_maps` | *Which settings agree best with what people saw?* | `results/<event>/maps/`, shapefiles | `results/<event>/overlap/` |
| `stage3a_sensitivity_figures` | *Which parameters matter, and how flat is the optimum?* (figs 1–6) | `overlap/overlap_all.csv` | `overlap/figures/` |
| `stage3b_consensus_map` | *Where do the best settings agree? Does combining them help?* | `overlap/`, maps, shapefiles | `overlap/consensus_*` |
| `stage3c_diagnostic_figures` | *Is flooding separable in the signal? What size can be seen? Is the ranking stable?* (figs 7–10) | `overlap/`, maps, intermediates | `overlap/figures/` |
| `stage3d_landcover_figures` | *What land cover is the unreported flooding on? What does a flooded road look like in the radar?* (figs 11–12) | `overlap/`, C-CAP rasters, centerlines | `overlap/figures/` |
| `stage3e_evaluation_area` | *Does the ranking depend on how much background land is scored?* | sweep folders, shapefiles | `<run>/overlap_<variant>/`, a comparison folder |
| `stage4_compare_runs` | *How do two or three runs (e.g. grid spacings) differ?* | `overlap/` and `overlap/figures/` of each run | a comparison folder |

Every program prints `--help` with all options, and writes a timestamped log
(`run.log` or `overlap.log`) next to its outputs. (Stage 2's output folder is
called `overlap/` because it measures the overlap of maps and observations.)

---

## Installation

Requires Python ≥ 3.10.

```bash
pip install -r requirements.txt     # numpy, scipy, pyyaml, tifffile, rasterio, pytest
pip install matplotlib              # needed for stage 3 (all figures)
pip install pyproj                  # needed if a shapefile is in State Plane or another
                                    # CRS other than lat/lon, Web Mercator or UTM
python -m pytest                    # ~120 tests, about 10 s, no internet needed
```

* `rasterio` is strongly recommended: it reads the compressed elevation tiles
  stage 1 downloads, and reads windows of large files efficiently. Without
  it, install `imagecodecs`.
* The road centerlines in `data/CarteretGIS.CARTERET.Centerlines` are in NC
  State Plane (feet), so **stage 3d needs `pyproj`**.
* The first stage 1 run downloads permanent-water polygons (USGS NHDPlus HR)
  and elevation tiles (USGS 3DEP) and caches them in `~/.cache/capella_flood`.
  Later runs reuse the cache.

---

## Worked example (start here)

`sea_level.yaml` in the repository is a complete configuration for the
September 2025 Core Sound event. Input files live in `data/` (not versioned):

```text
data/
  CAPELLA_C15_SP_GEO_HH_20251229154422_20251229154449.tif   pre-flood (normal conditions) scan
  CAPELLA_C17_SP_GEO_HH_20250912181840_20250912181848.tif   post-flood scan
  2021_ccap_v2_water_nc_J1488422/      NOAA C-CAP 1 m water tiles (extra permanent water)
  2021_CCAP_J1488423/                  NOAA C-CAP 30 m land cover        (stage 3d only)
  2021_ccap_v2_impervious_nc_J1488424/ NOAA C-CAP 1 m impervious         (stage 3d only)
  CarteretGIS.CARTERET.Centerlines/    road centerlines                  (stage 3d only)
  road_flooding/Road_Flooding.shp      observed road flooding
  yard_flooding/Yard_Flooding.shp      observed yard flooding
```

Run the three stages from the repository root:

```bash
# Stage 1 – map: one flood map per parameter combination (needs write_maps: all)
python -m capella_flood.stage1_map_flooding sea_level.yaml

# Stage 2 – score the maps against the observations
python -m capella_flood.stage2_score_maps results/sept2025_decNoFlood \
    --shapefiles data/road_flooding data/yard_flooding --top 20 -w 2.5

# Stage 3 – analyze (any of these, in any order)
python -m capella_flood.stage3a_sensitivity_figures results/sept2025_decNoFlood/overlap -w 2.5
python -m capella_flood.stage3b_consensus_map   results/sept2025_decNoFlood/overlap --top 20 -w 2.5
python -m capella_flood.stage3c_diagnostic_figures results/sept2025_decNoFlood/overlap -w 2.5
python -m capella_flood.stage3d_landcover_figures   results/sept2025_decNoFlood/overlap \
    --landcover data/2021_CCAP_J1488423 \
    --impervious data/2021_ccap_v2_impervious_nc_J1488424 \
    --centerlines data/CarteretGIS.CARTERET.Centerlines
```

`-w 2.5` weights false alarms 2.5 times as heavily as missed flooding when
ranking (see [Balancing hit rate against false alarms](#balancing-hit-rate-against-false-alarms));
leave it out for the default (TSS, `W = 1`).

To start a **new event**, write a commented template and edit the scan paths:

```bash
python -m capella_flood.stage1_map_flooding --example my_event.yaml
```

### Requirements between stages

| Later stage needs | Set in stage 1 config | Default |
|---|---|---|
| Stage 2 needs a map per combination | `outputs.write_maps: all` | `best` |
| Stage 3c (fig 7) and 3d need `ndfi_raw.tif`, `ndfi_norm_r*.tif`, `mean_before.tif`, `min_after_normalized.tif` | `outputs.write_intermediates: true` | `true` |
| Stage 3a needs `focal_radius_m`, `k` and `min_area_m2` each swept over 2+ values | `sweep:` | single values |

---

## Stage 1 – Map flooding: `stage1_map_flooding`

```bash
python -m capella_flood.stage1_map_flooding config.yaml        # run
python -m capella_flood.stage1_map_flooding --example new.yaml # write a commented template
python -m capella_flood.stage1_map_flooding config.yaml -v     # also log every file written
```

### What it does

The run is logged as eight numbered steps (`[1/8]` … `[8/8]`):

| Step | What happens | Why | Code (in `core/` unless noted) |
|---|---|---|---|
| 1 | Read each scan's header and Capella metadata; check the geometries match | Different incidence angles / look sides mimic change | `geotiff_io` |
| 2 | Define the analysis grid: the overlap of the scans at `resolution_m` | A pixel-wise index needs one common grid | `analysis_grid` |
| 3 | Calibrate each scan to σ⁰ = (scale_factor · DN)² and **block-average** it onto the grid (streamed, never loaded whole); mean of pre scans, min of post scans | Calibration makes scans comparable; averaging reduces speckle | `geotiff_io`, `analysis_grid`, `flood_index` |
| 4 | Build the **permanent-water** mask (vector outlines) and **slope** (DEM) on the grid | Only *new* water is flood; steep terrain is unreliable | `permanent_water`, `terrain_slope` |
| 5 | Remove the scene-wide brightness offset between the scans, then compute the NDFI | Calibration differences would shift every NDFI value | `flood_index` |
| 6 | Load the optional reference flood map | Enables the agreement metrics | `reference_agreement` |
| 7 | **Sweep**: focal mean of the NDFI → rescale to [0, 1] → threshold `mean ± k·std` → remove water and steep pixels → drop regions below the minimum area | The paper's method, for every parameter combination | `flood_index`, `stage1_map_flooding` |
| 8 | Pick the best map (with a reference) and write the summary | | `stage1_map_flooding` |

### Inputs

| Input | Required | Notes |
|---|---|---|
| Pre-flood scan(s) | yes | One or more Capella GEO (or GEC) GeoTIFFs of normal conditions. Several are averaged. |
| Post-flood scan(s) | yes | One or more scans during the flood. Several are combined with a per-pixel minimum. |
| Internet access | first run only | Water polygons and elevation are downloaded and cached. Local files can be used instead. |
| Reference flood raster | no | A binary flood map or an MNDWI image. Enables agreement metrics and automatic "best" selection. |

All scans must overlap. The analysis grid is the intersection of their
footprints, in the projected CRS (UTM) of the first scan. Other SAR products
work too if supplied as calibrated amplitude, intensity or dB rasters
(`input_scale`).

### Configuration

Relative paths are resolved against the YAML file's folder. Only options that
differ from the defaults need to be given; the full list with defaults is
`DEFAULT_CONFIG` in [capella_flood/workflow.py](capella_flood/workflow.py).

```yaml
pre_flood:                      # one or more non-flooded reference scans
  - data/CAPELLA_pre.tif
post_flood:                     # the flood scan(s)
  - data/CAPELLA_post.tif
output_dir: results/event1
resolution_m: 2.0               # analysis grid; coarser pixels average out more speckle
input_scale: auto               # auto | capella_dn | amplitude | intensity | db
scale_factors: {}               # e.g. {CAPELLA_post.tif: 0.000123} if metadata is missing

ndfi:
  mode: db_abs                  # db_abs = GEE code; linear = Cian et al. (2018)

normalization:
  enabled: true
  method: mode                  # mode | median
  exclude_water: true
  max_offset_db: 15             # larger estimates are reported, not applied

sweep:                          # single value, list, or {start, stop, step} (inclusive)
  focal_radius_m: [25, 50, 75]  # NDFI focal-mean radius (0 = none); paper: 50
  k: {start: 0.5, stop: 2.0, step: 0.1}   # eq. (4) coefficient; paper: 1.5
  min_area_m2: [500, 1000, 2500]          # minimum flood region; paper: 2500 m²
  max_slope_deg: 5              # slope mask; paper: 5
  water_buffer_m: 0             # grow (+) / shrink (-) the permanent-water mask, meters

ancillary:
  cache_dir: ~/.cache/capella_flood
  water: {source: nhd}          # nhd | vector | file | none  (see "Permanent water")
  dem: {source: usgs_3dep}      # usgs_3dep | copernicus_glo30 | file | none

reference:                      # optional
  mask: null                    # binary flood raster, 1 = flood
  mndwi: null                   # or an MNDWI raster (water if > mndwi_threshold)
  cloud_mask: null

outputs:
  write_maps: all               # best | all | none  (all is needed for stage 2)
  select_by: ToAgr              # Agr | ToAgr | precision | F1 (needs a reference)
  write_intermediates: true
```

**Sweep cost.** All combinations are evaluated. The NDFI is smoothed once per
radius and flood regions are labeled once per threshold, so extra
`min_area_m2` values cost almost nothing; extra radii are the expensive axis.
With `write_maps: all` each combination also writes one compressed map.

### Outputs (in `output_dir`)

| File | Content |
|---|---|
| `maps/flood_<params>.tif` | Flood map of every combination (`write_maps: all`) |
| `sweep_results.csv` | One row per combination: parameters, threshold, flood area, region count and (with a reference) agreement metrics |
| `flood_best_<params>.tif` | Best combination by `select_by` (needs a `reference`) |
| `flood_frequency.tif` | Share of combinations that map each pixel as flood: a robustness map |
| `sigma0_*.tif`, `mean_before.tif`, `min_after_normalized.tif`, `ndfi_raw.tif`, `ndfi_norm_r<radius>.tif`, `permanent_water_w<buffer>.tif`, `slope_deg.tif`, `reference.tif` | Intermediate layers (`write_intermediates: true`) |
| `summary.json`, `grid.json` | Settings, grid, best row, warnings, runtime |
| `run.log` | Timestamped log of every step |

Map file names encode the parameters:
`flood_r<focal_radius_m>_k<k>_a<min_area_m2>_s<max_slope_deg>_w<water_buffer_m>.tif`.

Flood maps are uint8: **0** dry, **1** flood, **2** permanent water, **255**
masked (no data or too steep).

Without a reference there is no objective "best" map: use stage 2.

---

## Stage 2 – Score the maps: `stage2_score_maps`

```bash
python -m capella_flood.stage2_score_maps results/event1 \
    --shapefiles data/road_flooding data/yard_flooding --top 20
```

Scores every map of a sweep against one or more shapefiles of observed
flooding, and ranks the parameter combinations **separately for each
shapefile** and **for all shapefiles together**. Only the window around the
observations is read from each map, so hundreds of maps take seconds.

Each `--shapefiles` entry can be a `.shp` file or a folder that holds exactly
one. Several results folders can be compared in one call (`--out` is then
required), and a `run` column identifies each map's folder.

The same function is available from Python:

```python
from capella_flood import stage2_score_maps
summary = stage2_score_maps.score_and_rank_maps(
    ["results/event1"], ["data/road_flooding", "data/yard_flooding"],
    top=5, rank_by="TSS", combine="mean")
summary["rankings"]["Road_Flooding"][0]      # best combination for road flooding
```

### Shapefile inputs

* **Geometry:** polygons or points (with or without Z/M values). Lines are not
  supported; buffer them into polygons in a GIS first. Points are burned as
  discs of `--point-buffer-m` (default 10 m).
* **Coordinate systems:** read from the `.prj`. WGS84/NAD83 lat-lon, Web
  Mercator (the ArcGIS Online default) and WGS84/NAD83 UTM work without extra
  packages; others need `pyproj`. Use `--shapefile-epsg` when the `.prj` is
  missing.
* **Rasterization:** a pixel belongs to a polygon if its center is inside it
  (holes are respected). A polygon too small to contain any pixel center still
  counts through the pixels under its vertices.

### Scores

Field observations are *presence-only*: a polygon records that flooding was
seen there, but the absence of a polygon does not prove the ground was dry. A
map that marks everything as flood would cover every observation, so the hit
rate alone cannot rank maps. The scores compare the observed area with the
unobserved background around it, within an **evaluation area** and on pixels
the map did not mask:

| Count | Meaning |
|---|---|
| TP | flood pixels inside the shapefile's features |
| FN | non-flood pixels inside them, permanent water included |
| FP | flood pixels on land outside *all* shapefiles' features |
| TN | non-flood land pixels outside all of them |

Pixels inside *another* shapefile's features are neither FP nor TN when a
single shapefile is scored. Permanent water (code 2) is not land and is left
out of FP and TN, so open water does not make every false-alarm rate look small.

| Metric | Formula | Notes |
|---|---|---|
| `hit_pct` | TP / (TP + FN) | Share of the observed area mapped as flood (recall; the paper's Agr) |
| `false_alarm_pct` | FP / (FP + TN) | Share of the background mapped as flood |
| **`TSS`** (default) | hit_pct − false_alarm_pct | True skill statistic. 0 for a random or constant map, 100 for a perfect one |
| `precision` | TP / (TP + FP) | Treats all mapped flood outside the polygons as wrong |
| `IoU` | TP / (TP + FN + FP) | The paper's ToAgr. Same caveat as precision |
| `F1` | 2TP / (2TP + FN + FP) | Same caveat as precision |
| `features_hit_pct` | – | Share of features with more than `--feature-min-pct` of their area flagged (default: any pixel) |
| `coverage_pct` | – | Share of the features' area the map evaluated. Low values mean few pixels |

Precision, IoU and F1 are only meaningful if the observations map *all*
flooding in the evaluation area, which field reports rarely do. TSS does not
need that assumption.

**"Together"** is computed two ways, both written to the tables:
`all_<metric>` treats the union of all shapefiles as one layer (large layers
weigh more); `mean_<metric>` averages the per-shapefile scores (every layer
counts equally). `--combine union` (default) or `--combine mean` selects which
one ranks the combined table.

### Balancing hit rate against false alarms

TSS values one point of hit rate as much as one point of false-alarm rate.
`--false-alarm-weight W` (`-w`) ranks by

```text
score = hit_pct − W × false_alarm_pct          (W = 1 is TSS)
```

so with `W = 2` a point of false alarm has to buy two points of hit rate. A
cleaner map always beats a noisier one with the same hit rate.

**Choosing W.** `front_<layer>.csv` and `front_combined.csv` list the maps on
the Pareto front of hit rate against false-alarm rate (no other map has both a
higher hit rate and a lower false-alarm rate), from the most conservative to
the most liberal. For maps on the front's upper convex hull, `weight_min` and
`weight_max` give the range of W for which they rank first (others: `nan`).
Reading the hull from the top, a sudden drop in hit rate marks the W beyond
which the ranking jumps to timid maps; the map just before that drop is usually
a good compromise.

**Isolated puddles (information only).** The tables also report `puddles`,
`puddles_per_km2` and `puddle_area_pct`: connected flood patches touching
neither an observation nor permanent water. They describe speckle but are
deliberately **not used for ranking**: as a map floods more, its specks merge
into regions that reach the water, so the count *falls* as the map gets worse.

**Left-over maps.** Maps in `maps/` that the folder's `sweep_results.csv` does
not list come from an earlier run into the same folder and are skipped with a
warning. Move them out of `maps/`, or pass `--include-unlisted`.

### Evaluation area

| `--area` | Background used for false alarms |
|---|---|
| `bbox` (default) | Bounding box of all features, plus `--buffer-m` (default 100 m) |
| `buffer` | Only pixels within `--buffer-m` of a feature |
| `scene` | The whole map |

Use an area where observers could plausibly have reported flooding; the whole
scene usually contains flooding nobody surveyed.

### Options

| Option | Default | Meaning |
|---|---|---|
| `-n`, `--top` | 20 | Rows kept per ranking |
| `--rank-by` | `TSS` | `TSS`, `hit_pct`, `features_hit_pct`, `precision`, `IoU` or `F1` |
| `--combine` | `union` | `union` or `mean` for the combined ranking |
| `--area`, `--buffer-m` | `bbox`, 100 | Evaluation area (above) |
| `--names` | file names | Layer names, one per shapefile |
| `--feature-min-pct` | 0 | Detection threshold for `features_hit_pct` |
| `--point-buffer-m` | 10 | Disc radius for point features |
| `--shapefile-epsg` | from `.prj` | CRS override |
| `-o`, `--out` | `<results>/overlap` | Output folder |
| `-w`, `--false-alarm-weight` | 1 (TSS) | Rank by hit_pct − W × false_alarm_pct |
| `--include-unlisted` | off | Also score maps missing from `sweep_results.csv` |
| `-j`, `--jobs` | 4 | Maps read in parallel |

Ties are broken by the lower false-alarm rate, then by file name.

### Outputs (in `<results>/overlap/`)

| File | Content |
|---|---|
| `top_<layer>.csv`, `top_combined.csv` | Top *N* combinations per shapefile and for all together. Each starts with `map_file` and ends with the full path (`map`) |
| `front_<layer>.csv`, `front_combined.csv` | The hit / false-alarm trade-off with the W range for which each map ranks first |
| `overlap_all.csv` | Every map with every metric — **the input of stage 3** |
| `observations.tif` | The burned features on the map grid: 0 outside the evaluation area, 1 background, 2, 3, … one value per layer. Overlay it in a GIS to check placement |
| `overlap_summary.json` | Settings, output paths and rankings — **also read by stage 3** |
| `overlap.log` | The log, including the ranking tables |

---

## Stage 3 – Analyze: figures and agreement maps

All stage 3 programs take the results of stage 2. They need
`matplotlib`. Figures are written as vector PDF and 300-dpi PNG (`--formats`
for others), each with a CSV of the data behind it.

### Stage 3a: `stage3a_sensitivity_figures` — figures 1–6: how the score depends on the parameters

```bash
python -m capella_flood.stage3a_sensitivity_figures results/event1/overlap            # TSS
python -m capella_flood.stage3a_sensitivity_figures results/event1/overlap -w 2.5     # hit − 2.5 × false alarm
```

| Figure | Shows | Question it answers |
|---|---|---|
| `fig1_response_surfaces` | Score over focal radius r × threshold k, one panel per minimum area, one row per layer; best cell ringed | Where is the good region, and how flat is it? |
| `fig2_profiles` | For each value of r, k and minimum area: the best map with that value fixed | How much is lost if a parameter is fixed and the others re-tuned? |
| `fig3_variance_decomposition` | First-order and total sensitivity indices of each swept parameter | Which parameter controls the result, alone and through interactions? |
| `fig4_tradeoff` | Hit vs false-alarm rate for every map, colored by k, with the Pareto front and the picks for W = 1, 2, 3 | What does each weighting give up? |
| `fig5_weight_sensitivity` | The winning map's rates and parameters as W increases | Over which range of W does a choice stay optimal? |
| `fig6_layer_agreement` | Road-flooding score against yard-flooding score for every map | Do the same settings serve both kinds of observation? |

*Methods notes.* The sensitivity indices are the exact variance (ANOVA /
Sobol') decomposition over the full-factorial sweep (Sobol' 2001; Saltelli et
al. 2008); they are relative to the swept ranges, which the figure states. The
profile plot shows the best map at each value rather than a median, which would
mostly reflect the extreme values of k. Rows of `overlap_all.csv` without a
sweep threshold come from an earlier run and are dropped with a warning.

### Stage 3b: `stage3b_consensus_map` — agreement map of the best maps

```bash
python -m capella_flood.stage3b_consensus_map results/event1/overlap --top 20 -w 2.5
python -m capella_flood.stage3b_consensus_map results/event1/overlap --top 10 --ranking Road_Flooding
```

Counts, for every pixel, how many of the top *N* maps of a ranking flag it as
flood.

| Output (in the overlap folder) | Content |
|---|---|
| `consensus_<ranking>_top<N>[_w<W>].tif` | Number of the N maps flagging each pixel (255 = masked), for GIS |
| `consensus_<ranking>_top<N>[_w<W>].pdf/.png` | Whole scene and observation area: agreement in five classes over the faded pre-flood backscatter, with permanent water and observations outlined |
| `…_ensemble.csv` | The agreement map thresholded at "any", ¼, ½, ¾ and all of the N maps, scored like a single map, next to the best single map and the mean of the N maps |
| `…_features.csv` | For each observed feature: its area, and how many of the N maps detect it |

Pixels flagged by nearly all good settings are robust detections. If a
thresholded agreement map scores better than the best single map, combining
settings is more reliable than picking one. Features no top map detects show
where the method reaches its limits (e.g. roads under canopy or in radar shadow).

### Stage 3c: `stage3c_diagnostic_figures` — figures 7–10: testing the observations themselves

```bash
python -m capella_flood.stage3c_diagnostic_figures results/event1/overlap -w 2.5
python -m capella_flood.stage3c_diagnostic_figures results/event1/overlap --ranking Road_Flooding --top 20 --weights 1 2.5 3
```

| Figure | Shows | Question it answers |
|---|---|---|
| `fig7_separability` | Distribution of the flood index (NDFI) inside each observation layer and on all other land of the scene, unsmoothed and after the focal mean of the best map (with its threshold), plus the AUC against that land for every swept radius (r = 0: unsmoothed) | Is minor flooding separable from other land in the SAR signal, and how much does smoothing help? |
| `fig8_detection_vs_size` | Share of the top-N maps detecting each observed feature against its area, with a logistic fit and the area at 50 % detection (bootstrap 95 % interval) | What is the smallest flooded area the method can see? |
| `fig9_ranking_stability` | The observed features resampled with replacement (1,000 times, within each layer) and all maps re-ranked: rank spread and win share of the ten best maps, and how often each parameter value wins | Does the chosen setting depend on which few observations happen to exist? |
| `fig10_weight_examples` | The observation area as mapped by the best map for each false-alarm weight W | What does the weighting look like on the ground? |

*Methods notes.*

* The AUC is the probability that a pixel inside an observation has a more flood-like
  index than a background pixel (0.5 = no separation, 1 = perfect; Hanley and McNeil
  1982). It is unaffected by the min–max rescaling, so radii are comparable. Figure 7
  needs the sweep's intermediate rasters (`outputs.write_intermediates: true`).
* The size curve uses Firth's bias-reduced logistic regression (Firth 1993; Heinze and
  Schemper 2002). It stays finite when small and large features separate perfectly,
  which is common with few observations. The 95 % interval comes from 1,000 bootstrap
  resamples of the features (Efron and Tibshirani 1993).
* In the ranking bootstrap, hit rates are pooled over the resampled features' pixels,
  and each map's false-alarm rate is kept fixed. The background is not resampled.
* `--seed` makes the resampling reproducible (default 0). Each figure draws from its own
  random stream, so `--figures 7` redraws Figure 7 alone without changing Figures 8–9.
* Figure 7 compares the reported pixels with all other land in the scene (outside the
  polygons, excluding permanent water and masked pixels), sampled to 300,000 pixels.
  `--background area` restricts that land to the evaluation area. On the Core Sound run,
  the whole scene gives AUC 0.86 (roads) and 0.93 (yards) after smoothing; the evaluation
  area gives 0.76 and 0.88, because land near the observations includes marsh and
  unreported flooding.
* Figure 7 colors: purple (roads) and green (yards), the two ends of ColorBrewer's PRGn
  scheme, over a light gray fill (other land). The pair stays distinct under simulated
  protanopia, deuteranopia and tritanopia (smallest OKLab difference 20) and both colors
  stand well apart from the gray fill.
* Panels a and b share one NDFI axis (−1 to 1) and identical bins (0.04 NDFI wide). The
  smoothed index is converted back from its 0–1 rescaling using the stretch the sweep
  recorded (`rescale_min`, `rescale_max` in `sweep_results.csv`); the rescaling never
  changes which pixels are flagged, and AUC is unaffected by it. The y-axis is the share
  of each group's pixels in each bin, so heights are comparable across both panels, and
  each curve sums to 100 %. A second axis along the top of panel b gives the same values
  rescaled to 0–1, the units the threshold is applied in.
* Panels carry letters only (a, b, c); the paper's caption describes them.

### Stage 3d: `stage3d_landcover_figures` — figures 11–12: land cover and road cross-sections

```bash
python -m capella_flood.stage3d_landcover_figures results/event1/overlap \
    --landcover data/2021_CCAP_J1488423 \
    --impervious data/2021_ccap_v2_impervious_nc_J1488424 \
    --centerlines data/CarteretGIS.CARTERET.Centerlines
```

* **`fig11_unreported_flood_landcover`**: flood pixels outside every observed
  feature, for the best maps at `--weights` (default 1, 2.5, 3), split into
  land-cover categories, in the evaluation area and over the whole scene. Each
  pixel gets the first category that applies: road surface (impervious and
  within `--road-surface-m`, 6 m, of a centerline); roadside (pervious and
  within `--roadside-m`, 15 m); other impervious; marsh; other wetland;
  developed pervious; grass / agriculture; forest / scrub; bare / shore.
  Permanent water (the sweep's water mask) is excluded. The 1 m impervious raster
  decides categories 1–3. The 30 m land cover only labels the remaining pervious
  pixels. The categories are also written as
  `landcover_categories.tif`, with a legend CSV, for checking in a GIS.
* **`fig12_road_cross_section`** (supplement; styled like Figure 7): every land pixel
  within `--profile-m` (25 m) of a centerline is binned by distance to its nearest
  centerline. Two groups are compared: roads inside reported road-flooding features
  (purple), and all other roads in the evaluation area (gray, the control). Panels:
  * a: impervious cover, which shows where the pavement ends (the vertical line in every
    panel);
  * b: the unsmoothed NDFI (median and interquartile range), in the same units as
    Figure 7a. The flooded roads' peak is labeled with its equivalent change in dB:
    linear NDFI and the post − pre change in dB are one-to-one transforms of each other.
    The table still lists pre, post and change in dB;
  * c: the AUC of flooded vs control roads at each distance, on the NDFI, on the same
    0.45–1 scale as Figure 7c.

  Pixels of other observation layers (for example yards) are left out of the profiles.
* **`fig12_schematic`** (supplement, accompanies Figure 12): how the corridors are built,
  drawn on the real data. Panel a shows the evaluation area with every road's 0–25 m
  corridor: purple where the nearest centerline point lies inside a road-flooding
  polygon, gray otherwise. Panel b zooms on the largest road polygon, with its corridor
  shaded in 5 m distance bands and example pixels joined to the centerline point their
  distance is measured to. The corridor stops where the road leaves the polygon, because
  beyond that point the nearest centerline lies outside it.
* **`fig12_combined`** (one figure combining the schematic and the cross-section): panel a
  is the zoom map over grayscale Esri World Imagery. It shows:
  * the flooded corridor in 5 m distance bands;
  * other roads' corridors lightened;
  * road-flooding polygons in blue hatching and yard polygons in green dot hatching;
  * centerlines in white.

  An inset in its upper left shows the whole evaluation area and the zoom extent. Panels b–d
  are the three cross-section panels; the map keys sit between the two rows, and the figure is
  written at 600 dpi. The imagery is fetched from Esri's export service in
  the grid's CRS and cached with the other downloads (`ancillary.cache_dir`). If it cannot be
  fetched (for example offline), the pre-flood radar image is used instead. Credit the
  imagery as "Esri, Vantor, Earthstar Geographics, and the GIS User Community" (printed on
  the map).
* Figures 7, 12 and the schematic use black axes, ticks, labels and annotations for print;
  gridlines and reference lines stay light.

Rasters in NAD83 / UTM (any zone) are sampled with the built-in projection.
Centerlines in State Plane need `pyproj`.

### Stage 3e: `stage3e_evaluation_area` — how much does the evaluation area matter?

The reported polygons show where flooding was seen, not where it was absent, so the
land around them is a background of unknown status. Every score that uses that
background depends on which land is chosen: the background flagging rate, TSS, and
the weighted score. `stage3e_evaluation_area` re-scores finished runs with
several evaluation areas and compares the rankings:

```bash
python -m capella_flood.stage3e_evaluation_area \
    results/sept2025_decNoFlood results/sept2025_decNoFlood_0.5mRes \
    --labels "1 m" "0.5 m" --shapefiles data/road_flooding data/yard_flooding \
    --variants bbox:50 bbox:100 bbox:250 scene -o results/evaluation_area_comparison
```

Variants:

| Variant | Evaluation area |
|---|---|
| `bbox:<m>` | Bounding box of all polygons plus `<m>` meters |
| `buffer:<m>` | Only pixels within `<m>` meters of a polygon |
| `scene` | The whole map |

Each run is scored into `<run>/overlap_<variant>`. An existing `overlap/` folder with
the same settings is reused.

`area_summary.csv` gives, per run, variant, ranking and W:
* the best map and its parameters;
* its hit rate, background flagging rate and score;
* the size of the evaluation area;
* how much the whole ranking moves relative to `bbox:100`: the Spearman rank
  correlation of all maps' scores, and the overlap of the top 20.

`area_sensitivity_W<w>` plots the best map's score, rates and parameters against the
evaluation area.

---

## Stage 4 – Compare runs: `stage4_compare_runs`

`stage4_compare_runs` overlays the results of two or three finished runs, for
example the same sweep on a 1 m and a 0.5 m grid. Each run needs its overlap step and
figure scripts run first; the comparison only reads their tables:

```bash
python -m capella_flood.stage4_compare_runs \
    results/sept2025_decNoFlood/overlap results/sept2025_decNoFlood_0.5mRes/overlap \
    --labels "1 m" "0.5 m" -o results/resolution_comparison
```

| Output | Content |
|---|---|
| `cmp_summary.csv` | One row per run: grid, number of maps, best map and its hit, false alarm and TSS at W = 1 and at `--weight` (default 2.5) per ranking, AUC raw and best-smoothed, size at 50 % detection, ranking stability, unreported flood and its marsh share |
| `cmp1_profiles` | Best score with each value of r, k and minimum area fixed, per layer |
| `cmp2_separability` | AUC against focal radius per layer (diamond: unsmoothed index) |
| `cmp3_tradeoff` | Hit / false-alarm fronts per layer, with the best maps at W = 1 and `--weight` |
| `cmp4_road_cross_section` | Change, AUC and flagged share against distance from the centerline for flooded roads |

Figures whose input tables are missing in any run are skipped with a warning.

---

## Method details

### The NDFI

```text
NDFI = (mean_before − min_after) / (mean_before + min_after)
```

In `ndfi.mode: db_abs` (the GEE code) both terms are absolute dB values and
flooded pixels have **low** NDFI. In `ndfi.mode: linear` (Cian et al. 2018)
both are linear intensity and flooded pixels have **high** NDFI. The direction
is handled automatically. After smoothing and rescaling to [0, 1], a pixel is a
flood candidate when its NDFI is beyond `mean ± k·std` of the scene. Permanent
water and steep terrain are removed, and connected flood regions smaller than
the minimum area are dropped (8-connectivity, as GEE's `connectedPixelCount`).

### No adaptive speckle filter

Capella's GEO product is already multilooked (about 9 looks), and no
Capella-specific despeckling filter was found in the literature. The only
smoothing is linear and predictable: averaging linear σ⁰ onto the analysis grid
(`resolution_m`), and the paper's focal mean of the NDFI (`focal_radius_m`).

### Radiometric normalization between scans

The NDFI assumes that land which did not flood has about the same backscatter
in both composites. Scans from different geometries, products or seasons can
differ across the whole scene, which shifts every NDFI value. The workflow
therefore estimates the scene-wide `post − pre` difference in dB over **stable
pixels** (covered by both scans, not permanent water) and removes it from the
flood composite before computing the NDFI.

The estimator is the **mode** of the smoothed difference histogram. Unchanged
pixels dominate the histogram's peak even when much of the scene floods,
because flooding only adds a tail of strongly negative differences. In a
synthetic test with 40 % of the scene flooded, the mode recovered a 7.0 dB
offset to within 0.1 dB, while the median was biased by 1.5 dB. Offsets above
3 dB are flagged in the log, because incidence angle alone rarely explains that
much.

Normalizing backscatter between acquisitions is established practice
(Mladenova et al. 2013; Ye et al. 2015; Bauer-Marschallinger et al. 2021; Chen
et al. 2022; Amitrano et al. 2024). The specific estimator, one histogram-mode
offset per scene, is this package's choice.

### Permanent water

Permanent water (sea, sounds, rivers, ponds) is removed from the flood map
because change detection should only report *new* water. The mask is built
from **vector outlines** burned onto the analysis grid at pixel centers, so it
is as sharp as the grid. It does not depend on the SAR backscatter
(wind-roughened water can be as bright as land at X-band) or on optical water
indices (dark roofs and shadows can pass as water).

| `water.source` | Water is | Notes |
|---|---|---|
| `nhd` (default) | USGS **NHDPlus High Resolution** polygons for the scene, downloaded and cached | US only. Kept feature types: NHDArea 445 SeaOcean, 312 BayInlet, 460 StreamRiver, 336 CanalDitch; NHDWaterbody 390 LakePond, 436 Reservoir, 493 Estuary. **Left out on purpose: 466 SwampMarsh and 364 Foreshore**, which are land that can flood. Configurable (`water.nhd.area_ftypes`, `water.nhd.waterbody_ftypes`) |
| `vector` | Your own shapefile(s) (`path:`) | **Polygons** are water. With `invert: true`, polygons are **land** (e.g. GSHHG). **Polylines** such as a coastline split the grid into regions; regions containing one of the `seeds` (`[lon, lat]` points in open water) are water |
| `file` | A raster, or a folder of raster tiles (`path:`) | Values listed in `classes:` are water (default: any non-zero value). WGS84 / NAD83 UTM rasters are read window by window, so multi-gigabyte tiles are fine |
| `none` | – | No water masking |

```yaml
ancillary:
  water: {source: nhd}                                    # default (US)
  water: {source: vector, path: data/open_water.shp}      # your water polygons
  water: {source: vector, path: data/land.shp, invert: true}
  water: {source: vector, path: data/coastline.shp, seeds: [[-76.395, 34.875]]}
```

**Combining sources.** `extra:` adds further sources (union). Example: NHDPlus
HR plus NOAA C-CAP 2021 1 m water, which also catches small ponds and tidal
creeks missing from NHD (on the Core Sound scene, C-CAP added 1.9 % of the
grid):

```yaml
ancillary:
  water:
    source: nhd
    extra:
      - {source: file, path: data/2021_ccap_v2_water_nc_J1488422}   # tiles, 1 = water
```

**Shoreline buffer.** A vector shoreline is never exactly where the water edge
is in a particular scan (mapping scale, tide, erosion). The sweep parameter
`water_buffer_m` grows the mask into the land (positive) or shrinks it
(negative). It can be swept (e.g. `water_buffer_m: [0, 10, 20]`) and ranked in
stage 2. Each value writes `permanent_water_w<buffer>.tif` for inspection.

*Choosing a vector source.* NHDPlus HR was checked against a Capella scan of
Core Sound: its shoreline sits within roughly 10–40 m of the water edge visible
in the SAR. Global coastlines such as GSHHG can be off by a hundred meters or
more. NOAA's Continually Updated Shoreline Product (CUSP) is more detailed but
distributed as polylines, so use it with `seeds`.

### Slope

| `dem.source` | Dataset | Coverage | Notes |
|---|---|---|---|
| `usgs_3dep` (default) | USGS 3DEP 1/3″ DEM, ~10 m, bare earth | US | same DEM as the paper |
| `copernicus_glo30` | Copernicus GLO-30, ~30 m | global | surface model: buildings and canopy raise the slope |
| `file` / `none` | your own raster (`path:`) / disabled | – | – |

Slope is computed at the DEM's own spacing and then interpolated onto the
analysis grid. Pixels without DEM data (mostly open water on coasts) are kept
by default; `dem.mask_missing: true` masks them, as GEE does. Service URLs can
be overridden (`water.nhd.url`, `dem.url_template`) if a provider moves them.

---

## Code guide

The package is in [capella_flood/](capella_flood/) and is split in two:

* **Stage programs** (`stage1_…` to `stage3d_…`) are what you run. Each one
  reads its inputs, calls the building blocks, writes its outputs and has a
  command line. Read these first: their module docstring says where they fit,
  and their main function walks through the steps in order.
* **Building blocks** in [capella_flood/core/](capella_flood/core/) hold the
  actual methods. They never read your configuration and are never run
  directly, and no stage program imports another stage program.

Every function has a numpy-style docstring, and each step of the code has a
comment on the line above it.

### Stage programs

| File | Role | Main function | Other key functions |
|---|---|---|---|
| [stage1_map_flooding.py](capella_flood/stage1_map_flooding.py) | Config, the 8 logged steps, the sweep | `run_workflow` | `load_config`, `expand_sweep`, `run_sweep`, `inspect_sar_scan` |
| [stage2_score_maps.py](capella_flood/stage2_score_maps.py) | Score every map, write the rankings | `score_and_rank_maps` | `find_flood_maps`, `load_sweep_rows_by_tag` |
| [stage3a_sensitivity_figures.py](capella_flood/stage3a_sensitivity_figures.py) | Figures 1–6 | `make_figures` | `ScoredSweep`, `best_map_per_weight` |
| [stage3b_consensus_map.py](capella_flood/stage3b_consensus_map.py) | Agreement map of the top maps | `build_consensus` | `draw_consensus_figure` |
| [stage3c_diagnostic_figures.py](capella_flood/stage3c_diagnostic_figures.py) | Figures 7–10 | `make_figures` | `bootstrap_ranking` |
| [stage3d_landcover_figures.py](capella_flood/stage3d_landcover_figures.py) | Figures 11–12 | `run_landcover_analysis` | `classify_land_cover`, `flood_by_category`, `cross_section_stats` |

### Building blocks (`core/`)

| File | Used by | Key functions / classes |
|---|---|---|
| [geotiff_io.py](capella_flood/core/geotiff_io.py) | all | `Raster`, `read_raster`, `read_raster_header`, `RowBlockReader`, `write_raster`, `convert_to_sigma0` |
| [analysis_grid.py](capella_flood/core/analysis_grid.py) | stage 1 | `compute_common_grid`, `resample`, `resample_streaming`, `warp_to_grid`, `latlon_to_utm`, `utm_to_latlon` |
| [flood_index.py](capella_flood/core/flood_index.py) | stage 1 | `TemporalComposite`, `compute_ndfi`, `estimate_radiometric_offset`, `focal_mean`, `minmax_normalize`, `compute_threshold`, `ConnectedRegions`, `encode_flood_map` |
| [permanent_water.py](capella_flood/core/permanent_water.py) | stage 1 | `build_water_masks`, `combined_water_mask`, `fetch_nhd_polygons`, `buffer_water_mask`, `sample_rasters_on_grid` |
| [terrain_slope.py](capella_flood/core/terrain_slope.py) | stage 1 | `slope_on_grid`, `tile_urls`, `mosaic_on_grid` |
| [download_cache.py](capella_flood/core/download_cache.py) | stage 1 | `download_cached`, `cache_path` |
| [reference_agreement.py](capella_flood/core/reference_agreement.py) | stage 1 | `agreement_metrics`, `reference_from_mndwi`, `compute_mndwi` |
| [shapefile_io.py](capella_flood/core/shapefile_io.py) | stages 1–3 | `read_shapefile`, `transform_to_grid_crs`, `burn_polygons`, `burn_lines`, `rasterize_layer` |
| [sweep_parameters.py](capella_flood/core/sweep_parameters.py) | stages 1–3 | `SWEEP_KEYS`, `expand_sweep_spec`, `combination_tag`, `parse_combination_tag` |
| [observation_scoring.py](capella_flood/core/observation_scoring.py) | stages 2–3 | `Observations`, `score_map`, `rank_rows`, `pareto_front`, `winning_weight_ranges` |
| [scored_maps.py](capella_flood/core/scored_maps.py) | stage 3 | `ScoredRun`, `load_overlap_rows`, `select_top_rows`, `resolve_map_path` |
| [statistics.py](capella_flood/core/statistics.py) | stage 3 | `sensitivity_indices`, `roc_auc`, `firth_logistic_fit` |
| [plot_style.py](capella_flood/core/plot_style.py) | stage 3 | `apply_plot_style`, `save_figure`, `write_table_csv`, `draw_observation_outlines`, `add_scale_bar` |
| [run_logging.py](capella_flood/core/run_logging.py) | all programs | `configure_console_logging`, `attach_log_file`, `detach_log_file` |

<details>
<summary><b>Where did everything go?</b> (for scripts or notebooks written against the earlier layout)</summary>

The files were renamed and regrouped, and many functions were renamed to say
what they do. Behavior, command-line options, configuration keys and output
files are unchanged.

| Old file | New file |
|---|---|
| `workflow.py` | `stage1_map_flooding.py` |
| `overlap.py` | `stage2_score_maps.py` (scoring moved to `core/observation_scoring.py`) |
| `sensitivity.py` | `stage3a_sensitivity_figures.py` (plot style moved to `core/plot_style.py`) |
| `consensus.py` | `stage3b_consensus_map.py` |
| `diagnostics.py` | `stage3c_diagnostic_figures.py` |
| `landcover.py` | `stage3d_landcover_figures.py` |
| `raster.py` | `core/geotiff_io.py` |
| `grid.py` | `core/analysis_grid.py` |
| `ndfi.py` | `core/flood_index.py` |
| `water.py` | `core/permanent_water.py` |
| `vector.py` | `core/shapefile_io.py` |
| `evaluate.py` | `core/reference_agreement.py` |
| `ancillary.py` | `core/terrain_slope.py` and `core/download_cache.py` |
| `evaluation_area.py` | `stage3e_evaluation_area.py` (`run` → `compare_evaluation_areas`, `summarize` → `summarize_variants`) |
| `compare_runs.py` | `stage4_compare_runs.py` (`compare` → `compare_runs`, `summary` → `summarize_runs`; `Run` → `core/finished_runs.FinishedRun`) |

Every public name that moved or was renamed (import path relative to
`capella_flood`). Methods: `TiffCRS.key` → `geokey_value`,
`RowReader.read` → `RowBlockReader.read_rows`, `Regions.keep` / `.count` →
`ConnectedRegions.mask_at_least` / `.count_at_least`,
`Observations.describe` / `.write` → `.log_summary` / `.write_geotiff`,
`Sweep.values` → `ScoredSweep.unique_values`, `Context.prefix` / `.best` /
`.window_of` → `ScoredRun.column_prefix` / `.top_rows` / `.read_sweep_window`,
`Raster.with_data` → `copy_with_data`.

| Old | New |
|---|---|
| `raster.TiffCRS` | `core.geotiff_io.TiffCRS` |
| `raster.Raster` | `core.geotiff_io.Raster` |
| `raster.same_crs` | `core.geotiff_io.same_crs` |
| `raster.crs_epsg` | `core.geotiff_io.epsg_from_crs` |
| `raster.backend_name` | `core.geotiff_io.select_backend` |
| `raster.read_raster` | `core.geotiff_io.read_raster` |
| `raster.read_header` | `core.geotiff_io.read_raster_header` |
| `raster.RowReader` | `core.geotiff_io.RowBlockReader` |
| `raster.write_raster` | `core.geotiff_io.write_raster` |
| `raster.make_epsg_geokeys` | `core.geotiff_io.build_epsg_geokeys` |
| `raster.parse_description_json` | `core.geotiff_io.parse_description_json` |
| `raster.get_path` | `core.geotiff_io.get_nested_value` |
| `raster.find_key` | `core.geotiff_io.find_nested_key` |
| `raster.read_capella_metadata` | `core.geotiff_io.read_capella_metadata` |
| `raster.scale_factor` | `core.geotiff_io.get_scale_factor` |
| `raster.acquisition_summary` | `core.geotiff_io.summarize_acquisition` |
| `raster.compatibility_warnings` | `core.geotiff_io.check_scan_compatibility` |
| `raster.infer_input_scale` | `core.geotiff_io.infer_input_scale` |
| `raster.to_sigma0` | `core.geotiff_io.convert_to_sigma0` |
| `raster.intensity_to_db` | `core.geotiff_io.intensity_to_db` |
| `raster.read_window` | `core.geotiff_io.read_window` |
| `grid.utm_zone_from_epsg` | `core.analysis_grid.utm_zone_from_epsg` |
| `grid.central_meridian` | `core.analysis_grid.utm_central_meridian` |
| `grid.utm_forward` | `core.analysis_grid.latlon_to_utm` |
| `grid.utm_inverse` | `core.analysis_grid.utm_to_latlon` |
| `grid.is_geographic` | `core.analysis_grid.is_geographic_crs` |
| `grid.grid_lonlat_bounds` | `core.analysis_grid.grid_lonlat_bounds` |
| `grid.common_grid` | `core.analysis_grid.compute_common_grid` |
| `grid.expand_grid` | `core.analysis_grid.padded_grid_at_resolution` |
| `grid.resample` | `core.analysis_grid.resample` |
| `grid.resample_streaming` | `core.analysis_grid.resample_streaming` |
| `grid.warp_geographic` | `core.analysis_grid.warp_lonlat_to_utm` |
| `grid.warp_to_grid` | `core.analysis_grid.warp_to_grid` |
| `ndfi.Composite` | `core.flood_index.TemporalComposite` |
| `ndfi.compute_ndfi` | `core.flood_index.compute_ndfi` |
| `ndfi.radiometric_offset` | `core.flood_index.estimate_radiometric_offset` |
| `ndfi.positive_db_fraction` | `core.flood_index.positive_db_fraction` |
| `ndfi.circular_kernel` | `core.flood_index.make_circular_kernel` |
| `ndfi.focal_mean` | `core.flood_index.focal_mean` |
| `ndfi.minmax_normalize` | `core.flood_index.minmax_normalize` |
| `ndfi.scene_stats` | `core.flood_index.scene_mean_std` |
| `ndfi.threshold_value` | `core.flood_index.compute_threshold` |
| `ndfi.apply_threshold` | `core.flood_index.apply_threshold` |
| `ndfi.slope_degrees` | `core.flood_index.slope_from_dem` |
| `ndfi.slope_ok_mask` | `core.flood_index.gentle_slope_mask` |
| `ndfi.min_pixels_for_area` | `core.flood_index.min_pixels_for_area` |
| `ndfi.Regions` | `core.flood_index.ConnectedRegions` |
| `ndfi.remove_small_regions` | `core.flood_index.remove_small_regions` |
| `ndfi.flood_map` | `core.flood_index.encode_flood_map` |
| `ndfi.flood_candidates` | `core.flood_index.flood_candidates` |
| `water.nhd_query_url` | `core.permanent_water.build_nhd_query_url` |
| `water.nhd_polygons` | `core.permanent_water.fetch_nhd_polygons` |
| `water.vector_water` | `core.permanent_water.water_from_vectors` |
| `water.sample_rasters` | `core.permanent_water.sample_rasters_on_grid` |
| `water.file_water` | `core.permanent_water.water_from_rasters` |
| `water.base_mask` | `core.permanent_water.combined_water_mask` |
| `water.buffered` | `core.permanent_water.buffer_water_mask` |
| `water.water_masks` | `core.permanent_water.build_water_masks` |
| `vector.Layer` | `core.shapefile_io.Layer` |
| `vector.find_shapefile` | `core.shapefile_io.find_shapefile` |
| `vector.read_shapefile` | `core.shapefile_io.read_shapefile` |
| `vector.read_prj` | `core.shapefile_io.crs_from_prj` |
| `vector.crs_from_epsg` | `core.shapefile_io.crs_from_epsg` |
| `vector.to_grid_crs` | `core.shapefile_io.transform_to_grid_crs` |
| `vector.fill_polygon` | `core.shapefile_io.fill_polygon` |
| `vector.burn_polygons` | `core.shapefile_io.burn_polygons` |
| `vector.burn_lines` | `core.shapefile_io.burn_lines` |
| `vector.rasterize` | `core.shapefile_io.rasterize_layer` |
| `vector.grid_epsg` | `core.shapefile_io.epsg_of_grid` |
| `evaluate.mndwi` | `core.reference_agreement.compute_mndwi` |
| `evaluate.reference_from_mndwi` | `core.reference_agreement.reference_from_mndwi` |
| `evaluate.agreement_metrics` | `core.reference_agreement.agreement_metrics` |
| `ancillary.tiles_for_bbox` | `core.terrain_slope.tiles_for_bbox` |
| `ancillary.tile_name` | `core.terrain_slope.tile_name` |
| `ancillary.tile_urls` | `core.terrain_slope.tile_urls` |
| `ancillary.cache_path` | `core.download_cache.cache_path` |
| `ancillary.fetch` | `core.download_cache.download_cached` |
| `ancillary.mosaic_on_grid` | `core.terrain_slope.mosaic_on_grid` |
| `ancillary.slope` | `core.terrain_slope.slope_on_grid` |
| `workflow.configure_console_logging` | `core.run_logging.configure_console_logging` |
| `workflow.load_config` | `stage1_map_flooding.load_config` |
| `workflow.parse_values` | `core.sweep_parameters.expand_sweep_spec` |
| `workflow.sweep_values` | `stage1_map_flooding.expand_sweep` |
| `workflow.open_sar` | `stage1_map_flooding.inspect_sar_scan` |
| `workflow.load_sar` | `stage1_map_flooding.load_calibrated_scan` |
| `workflow.run_sweep` | `stage1_map_flooding.run_sweep` |
| `workflow.best_row` | `stage1_map_flooding.select_best_row` |
| `workflow.run_workflow` | `stage1_map_flooding.run_workflow` |
| `workflow.main` | `stage1_map_flooding.main` |
| `overlap.discover_maps` | `stage2_score_maps.find_flood_maps` |
| `overlap.parse_tag` | `core.sweep_parameters.parse_combination_tag` |
| `overlap.load_sweep_table` | `stage2_score_maps.load_sweep_rows_by_tag` |
| `overlap.Observations` | `core.observation_scoring.Observations` |
| `overlap.puddle_stats` | `core.observation_scoring.puddle_stats` |
| `overlap.score_map` | `core.observation_scoring.score_map` |
| `overlap.rank` | `core.observation_scoring.rank_rows` |
| `overlap.pareto_front` | `core.observation_scoring.pareto_front` |
| `overlap.weight_ranges` | `core.observation_scoring.winning_weight_ranges` |
| `overlap.compare` | `stage2_score_maps.score_and_rank_maps` |
| `overlap.main` | `stage1_map_flooding.main` |
| `sensitivity.Sweep` | `stage3a_sensitivity_figures.ScoredSweep` |
| `sensitivity.score_label` | `stage3a_sensitivity_figures.score_axis_label` |
| `sensitivity.sensitivity_indices` | `core.statistics.sensitivity_indices` |
| `sensitivity.weight_winners` | `stage3a_sensitivity_figures.best_map_per_weight` |
| `sensitivity.fig_response_surfaces` | `stage3a_sensitivity_figures.fig_response_surfaces` |
| `sensitivity.fig_profiles` | `stage3a_sensitivity_figures.fig_profiles` |
| `sensitivity.fig_variance_decomposition` | `stage3a_sensitivity_figures.fig_variance_decomposition` |
| `sensitivity.fig_tradeoff` | `stage3a_sensitivity_figures.fig_tradeoff` |
| `sensitivity.fig_weight_sensitivity` | `stage3a_sensitivity_figures.fig_weight_sensitivity` |
| `sensitivity.fig_layer_agreement` | `stage3a_sensitivity_figures.fig_layer_agreement` |
| `sensitivity.make_figures` | `stage3a_sensitivity_figures.make_figures` |
| `sensitivity.main` | `stage1_map_flooding.main` |
| `consensus.load_rows` | `core.scored_maps.load_overlap_rows` |
| `consensus.select_top` | `core.scored_maps.select_top_rows` |
| `consensus.build` | `stage3b_consensus_map.build_consensus` |
| `consensus.draw_outlines` | `core.plot_style.draw_observation_outlines` |
| `consensus.map_path` | `core.scored_maps.resolve_map_path` |
| `consensus.draw` | `stage3b_consensus_map.draw_consensus_figure` |
| `consensus.main` | `stage1_map_flooding.main` |
| `diagnostics.Context` | `core.scored_maps.ScoredRun` |
| `diagnostics.auc` | `core.statistics.roc_auc` |
| `diagnostics.fig_separability` | `stage3c_diagnostic_figures.fig_separability` |
| `diagnostics.firth_logit` | `core.statistics.firth_logistic_fit` |
| `diagnostics.fig_detection_vs_size` | `stage3c_diagnostic_figures.fig_detection_vs_size` |
| `diagnostics.bootstrap_ranking` | `stage3c_diagnostic_figures.bootstrap_ranking` |
| `diagnostics.fig_ranking_stability` | `stage3c_diagnostic_figures.fig_ranking_stability` |
| `diagnostics.fig_weight_examples` | `stage3c_diagnostic_figures.fig_weight_examples` |
| `diagnostics.make_figures` | `stage3a_sensitivity_figures.make_figures` |
| `diagnostics.main` | `stage1_map_flooding.main` |
| `landcover.read_lines` | `stage3d_landcover_figures.read_centerlines` |
| `landcover.distance_to` | `stage3d_landcover_figures.distance_to_mask` |
| `landcover.categories` | `stage3d_landcover_figures.classify_land_cover` |
| `landcover.unreported_stats` | `stage3d_landcover_figures.flood_by_category` |
| `landcover.fig_unreported` | `stage3d_landcover_figures.fig_unreported` |
| `landcover.cross_section` | `stage3d_landcover_figures.cross_section_stats` |
| `landcover.fig_cross_section` | `stage3d_landcover_figures.fig_cross_section` |
| `landcover.run` | `stage3d_landcover_figures.run_landcover_analysis` |
| `landcover.main` | `stage1_map_flooding.main` |

</details>

---

## Replicating the paper, and differences from it

To stay close to Hamidi et al. (2023), use `ndfi.mode: db_abs`,
`focal_radius_m: 50`, `k: 1.5`, `min_area_m2: 2500`, `max_slope_deg: 5`,
`dem.source: usgs_3dep`, `dem.mask_missing: true` and
`normalization.enabled: false`. The paper's permanent-water layer (JRC Global
Surface Water, ≥ 4 months of water) is not built in; export it as a 0/1 raster
and set `water: {source: file, path: ...}`. Every function that implements a
published step has a numpydoc `References` section.

Deliberate differences, all optional:

| Paper / GEE | Here | Why |
|---|---|---|
| Sentinel-1 C-band, 10 m | Capella X-band, 0.3–1 m native, averaged to `resolution_m` | Sensor of interest |
| Fixed parameters | Every parameter can be swept | Calibration for new events and resolutions |
| No radiometric normalization | Histogram-mode offset removed by default | Commercial scans may come from different geometries and products |
| JRC 30 m permanent-water raster | Vector water outlines rasterized at grid resolution, with an optional buffer | JRC is too coarse for 1 m grids; optical water indices confuse dark roofs and shadows with water |
| Minimum area in pixels (25) | Minimum area in m² | Keeps its ground meaning on fine grids |
| Validation with MNDWI (Sentinel-2/Landsat) | Any binary reference raster, or presence-only field shapefiles | Optical images are often clouded during floods |

Design choices of this package that are not taken from a paper are labeled as
such in the docstrings: the histogram-mode offset, the choice of NHD feature
types, the shoreline buffer and the presence-only scoring.

---

## Practical notes for Capella data

* **Calibration is per scan.** The scale factor is read from the GeoTIFF's
  embedded metadata or the `*_extended.json` sidecar. Uncalibrated digital
  numbers are refused; set `scale_factors:` if the metadata is missing.
* **Geometry.** With one post-flood scan, differences in incidence angle or
  look side show up as change. `summary.json` warns when they differ by more
  than `max_incidence_difference_deg`.
* **Ground units.** The focal radius and minimum area are in meters and m², so
  the paper's 50 m and 2500 m² keep their meaning on 1–2 m grids. On fine grids,
  smaller values are usually needed to keep narrow features such as flooded
  roads.
* **Bright urban returns.** In `db_abs` mode, X-band returns above 0 dB are
  folded by `abs()`; the log reports their share. `ndfi.mode: linear` avoids
  this.
* **Footprints.** The grid is the overlap of the scans' bounding rectangles.
  Capella footprints are tilted inside them, so part of the grid has no data.
* **Memory.** Scans are read in row blocks. Peak RAM scales with the analysis
  grid: a 1.25 GB and a 0.39 GB scan on a 1 m grid (25 M pixels) with a
  144-combination sweep peaked at about 1.9 GB and took 1.5–2 minutes.
* **Network services.** If the USGS NHDPlus service is down (e.g. HTTP 504), the
  run stops at step 4. Retry later, or use a local water source
  (`water: {source: file, path: ...}`) for that run.

---

## Development: tests and style

```bash
pip install flake8 pydocstyle                 # linters (not needed to run the package)
python -m pytest                              # offline test suite (~120 tests, ~10 s)
python -m flake8 capella_flood tests          # PEP 8 (settings in setup.cfg)
python -m pydocstyle capella_flood tests      # numpy docstring convention
```

Web services are replaced by local mock servers in the tests, and the tests fail
if any code tries to reach the internet.

* **Verified by the tests:** every module and the full workflow on synthetic
  Capella-like GeoTIFFs with known flood extents. The UTM projection was
  checked against an integrated meridian arc (1 mm) and Snyder's USGS series
  (5 cm across a zone); with `pyproj` installed, the projections are also
  cross-checked against it (1 cm). Tile downloads, caching, error handling and
  NHD queries are checked against local mocks. The polygon rasterizer matched
  GDAL pixel for pixel on the real NHD water layer of a 65-million-pixel scene.
  The overlap ranking was checked on synthetic maps whose correct ranking is
  known.
* **Not covered by the tests:** requests to the real USGS and Copernicus
  servers, and the rasterio code paths. Results on real Capella data depend on
  the event and should be checked against independent observations, for
  example with stage 2.

**Conventions.** Code follows PEP 8 with a 79-character limit. Every function,
class and method has a numpy-style docstring (`Parameters`, `Returns`,
`Raises`, `References` where relevant). Comments sit on their own line above
the code they explain.

---

## References

* Allouche, O., Tsoar, A., Kadmon, R. (2006). Assessing the accuracy of species
  distribution models: prevalence, kappa and the true skill statistic (TSS).
  *J. Appl. Ecol.* 43(6), 1223–1232. doi:10.1111/j.1365-2664.2006.01214.x
* Amitrano, D. et al. (2024). Flood detection with SAR: a review of techniques
  and datasets. *Remote Sensing* 16(4), 656.
* Bauer-Marschallinger, B. et al. (2021). The normalised Sentinel-1 Global
  Backscatter Model, mapping Earth's land surface with C-band microwaves.
  *Scientific Data* 8, 277. doi:10.1038/s41597-021-01059-7
* Chen, X. et al. (2022). Incidence angle normalization of dual-polarized
  Sentinel-1 backscatter data on Greenland Ice Sheet. *Remote Sensing* 14(21),
  5534. doi:10.3390/rs14215534
* Cian, F., Marconcini, M., Ceccato, P. (2018). Normalized Difference Flood
  Index for rapid flood mapping: taking advantage of EO big data. *Remote Sens.
  Environ.* 209, 712–730. doi:10.1016/j.rse.2018.03.006
* Efron, B., Tibshirani, R. J. (1993). *An Introduction to the Bootstrap.*
  Chapman & Hall, New York.
* Firth, D. (1993). Bias reduction of maximum likelihood estimates.
  *Biometrika* 80(1), 27–38. doi:10.1093/biomet/80.1.27
* Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani, H.
  (2023). Fast flood extent monitoring with SAR change detection using Google
  Earth Engine. *IEEE Trans. Geosci. Remote Sens.* 61, 4201419.
  doi:10.1109/TGRS.2023.3240097
* Hanley, J. A., McNeil, B. J. (1982). The meaning and use of the area under a
  receiver operating characteristic (ROC) curve. *Radiology* 143(1), 29–36.
  doi:10.1148/radiology.143.1.7063747
* Heinze, G., Schemper, M. (2002). A solution to the problem of separation in
  logistic regression. *Stat. Med.* 21(16), 2409–2419. doi:10.1002/sim.1047
* Karney, C. F. F. (2011). Transverse Mercator with an accuracy of a few
  nanometers. *J. Geod.* 85, 475–485. doi:10.1007/s00190-011-0445-3
* Mladenova, I. E., Jackson, T. J., Bindlish, R., Hensley, S. (2013). Incidence
  angle normalization of radar backscatter data. *IEEE Trans. Geosci. Remote
  Sens.* 51(3), 1791–1804. doi:10.1109/TGRS.2012.2205264
* Pekel, J.-F., Cottam, A., Gorelick, N., Belward, A. S. (2016).
  High-resolution mapping of global surface water and its long-term changes.
  *Nature* 540, 418–422.
* Saltelli, A., Ratto, M., Andres, T., Campolongo, F., Cariboni, J., Gatelli,
  D., Saisana, M., Tarantola, S. (2008). *Global Sensitivity Analysis: The
  Primer.* Wiley, Chichester.
* Sobol', I. M. (2001). Global sensitivity indices for nonlinear mathematical
  models and their Monte Carlo estimates. *Math. Comput. Simul.* 55(1–3),
  271–280. doi:10.1016/S0378-4754(00)00270-6
* U.S. Geological Survey (2019). National Hydrography Dataset Plus High
  Resolution (NHDPlus HR).
  https://www.usgs.gov/national-hydrography/nhdplus-high-resolution
* Wessel, P., Smith, W. H. F. (1996). A global, self-consistent, hierarchical,
  high-resolution shoreline database. *J. Geophys. Res.* 101(B4), 8741–8743.
  doi:10.1029/96JB00104 (GSHHG)
* Xu, H. (2006). Modification of normalised difference water index (NDWI) to
  enhance open water features in remotely sensed imagery. *Int. J. Remote
  Sens.* 27(14), 3025–3033.
* Ye, N., Walker, J. P., Rüdiger, C. (2015). A cumulative distribution function
  method for normalizing variable-angle microwave observations. *IEEE Trans.
  Geosci. Remote Sens.* 53, 3906–3916. doi:10.1109/TGRS.2014.2387574
* Youden, W. J. (1950). Index for rating diagnostic tests. *Cancer* 3(1),
  32–35.
