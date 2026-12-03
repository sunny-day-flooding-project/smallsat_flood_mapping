# capella_flood

Flood mapping from **Capella Space X-band SAR** imagery with the Normalized Difference
Flood Index (NDFI) change-detection method of **Hamidi et al. (2023)**. This package
reimplements the paper's Google Earth Engine workflow in plain Python, so it runs on
local Capella GeoTIFFs without an Earth Engine account. It adds two things to the
published method:

* **Parameter sweeps.** The paper's tuning parameters (smoothing radius, threshold
  coefficient `k`, minimum flood area, slope and water masks) can be given as lists or
  ranges. Every combination is mapped, so the method can be calibrated for a new
  event, sensor resolution or landscape.
* **Ranking against observed flooding.** The flood maps from a sweep can be scored
  against shapefiles of flooding observed on the ground (for example reported road
  flooding and yard flooding). The command lists the best parameter combinations for
  each shapefile and for all of them together.

> Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani, H. (2023).
> Fast flood extent monitoring with SAR change detection using Google Earth Engine.
> *IEEE Trans. Geosci. Remote Sens.* 61, 4201419. doi:10.1109/TGRS.2023.3240097

---

## Contents

1. [Quick start](#quick-start)
2. [Inputs](#inputs)
3. [Method](#method)
4. [Configuration](#configuration)
5. [Outputs of a run](#outputs-of-a-run)
6. [Ranking maps against observed flooding](#ranking-maps-against-observed-flooding)
7. [Sensitivity figures](#sensitivity-figures)
8. [Replicating the paper, and differences from it](#replicating-the-paper-and-differences-from-it)
9. [Practical notes for Capella data](#practical-notes-for-capella-data)
10. [Testing and validation status](#testing-and-validation-status)
11. [References](#references)

---

## Quick start

Requires Python ≥ 3.10.

```bash
pip install -r requirements.txt
python -m pytest                                   # ~100 tests, about 10 s, no internet needed

# 1. write a commented example configuration, then edit the scan paths in it
python -m capella_flood.workflow --example my_event.yaml
# 2. map the flood: every parameter combination in the sweep
python -m capella_flood.workflow my_event.yaml
# 3. (optional) rank the maps against observed flooding
python -m capella_flood.overlap results/event1 \
    --shapefiles data/road_flooding data/yard_flooding --top 20
```

Step 3 needs `outputs.write_maps: all` in the configuration, so that a map is saved for
every combination.

**Dependencies.** `numpy`, `scipy`, `pyyaml` and `tifffile` are required.
`rasterio` is strongly recommended: it reads the compressed elevation tiles
the workflow downloads, and it reads windows of large files efficiently. Without it,
install `imagecodecs`. `pyproj` is optional. It is only needed when a shapefile uses a
coordinate system other than WGS84/NAD83 latitude-longitude, Web Mercator or UTM (for
example a State Plane system).

---

## Inputs

| Input | Required | Notes |
|---|---|---|
| Pre-flood scan(s) | yes | One or more Capella GEO (or GEC) GeoTIFFs of normal conditions. Several scans are averaged. |
| Post-flood scan(s) | yes | One or more scans during the flood. Several scans are combined with a per-pixel minimum. |
| Internet access | first run only | Water polygons and elevation data are downloaded and cached (see [Ancillary data](#ancillary-data-permanent-water-and-slope)). Local files can be used instead. |
| Reference flood raster | no | A binary flood map or an MNDWI image. Enables agreement metrics and automatic "best" selection in the sweep. |
| Observed-flooding shapefiles | no | Polygon or point shapefiles. Used by the ranking step. |

All scans must overlap. The analysis grid is the intersection of their footprints, in
the projected CRS (UTM) of the first scan. Other SAR products also work if they are
supplied as calibrated amplitude, intensity or dB rasters (`input_scale`).

---

## Method

| Step | What happens | Paper / GEE code | Module |
|---|---|---|---|
| 1 | Calibrate Capella digital numbers to σ⁰ = (scale_factor · DN)², per scan | Capella product specification | `raster` |
| 2 | Put all scans on a common grid by **block averaging** linear σ⁰ (multilooking). Scans are streamed, never loaded whole. | – | `grid` |
| 3 | Mean of the pre-flood scans, minimum of the post-flood scans | GEE lines 66–67 | `ndfi` |
| 4 | Permanent water from vector outlines (USGS NHDPlus HR, or your own shapefile), rasterized at grid resolution; slope (USGS 3DEP) | GEE lines 48–50, 130–131 | `water`, `ancillary` |
| 5 | **Relative radiometric normalization** of the flood composite, then the NDFI, eq. (1) | – / GEE line 76 | `ndfi` |
| 6 | **Sweep:** focal mean of the NDFI → min-max rescaling → threshold `mean − k·std` (eq. 4) → water and slope masks → minimum region size | GEE lines 78–138 | `ndfi`, `workflow` |
| 7 | Optional agreement with a reference flood map: Agr, ToAgr (= IoU), precision, F1 | eqs. (6)–(8) | `evaluate` |
| 8 | Optional ranking of the sweep's maps against observed-flooding shapefiles | – | `overlap`, `vector` |

The NDFI compares the reference composite with the flood composite:

```
NDFI = (mean_before − min_after) / (mean_before + min_after)
```

In `ndfi.mode: db_abs` (the GEE code) both terms are absolute dB values, and flooded
pixels have **low** NDFI. In `ndfi.mode: linear` (Cian et al. 2018) both are linear
intensity, and flooded pixels have **high** NDFI. The direction is handled
automatically. After smoothing and rescaling to [0, 1], a pixel is a flood candidate
when its NDFI is beyond `mean ± k·std` of the scene. Permanent water and steep terrain
are then removed, and connected flood regions smaller than the minimum mapping unit are
dropped (8-connectivity, as in GEE's `connectedPixelCount`).

### No adaptive speckle filter

No despeckling filter specific to Capella was found in the literature, and Capella's
GEO product is already multilooked (about 9 looks). The only smoothing is linear and
predictable: averaging linear σ⁰ onto the analysis grid (`resolution_m`), and the
paper's focal mean of the NDFI (`focal_radius_m`, which can be swept).

### Radiometric normalization between scans

The NDFI assumes that land which did not flood has about the same backscatter in both
composites. Scans from different geometries, products or seasons can differ across the
whole scene, and such an offset shifts every NDFI value and the threshold. The workflow
therefore estimates the scene-wide `post − pre` difference in dB over **stable pixels**
(covered by both scans, not permanent water) and removes it from the flood composite
before computing the NDFI.

The estimator is the **mode** of the smoothed difference histogram. Unchanged pixels
dominate the histogram's peak even when a large share of the scene floods, because
flooding only adds a tail of strongly negative differences. In a synthetic test with
40% of the scene flooded, the mode recovered a 7.0 dB offset to within 0.1 dB, while
the median was biased by 1.5 dB. Offsets above 3 dB are flagged in the log: incidence
angle alone rarely explains that much, so the product calibration is worth checking.

Normalizing backscatter between acquisitions is established practice (Mladenova et al.
2013; Ye et al. 2015; Bauer-Marschallinger et al. 2021; Chen et al. 2022; Amitrano et
al. 2024). The specific estimator, one histogram-mode offset per scene, is this
package's choice. It corrects a global offset, not variation across the swath, which
is small within one Capella spotlight scene.

### Ancillary data: permanent water and slope

Ancillary data are downloaded over HTTPS on first use, cached in
`ancillary.cache_dir` (default `~/.cache/capella_flood`) and reused afterwards.

**Permanent water** is water that is there in normal conditions (the sea, sounds,
rivers, ponds). It is removed from the flood map because change detection should only
report *new* water. The mask is built from **vector outlines** and burned onto the
analysis grid at pixel centres, so it is as sharp as the grid: there are no 10–30 m
raster blocks. It does not depend on the SAR backscatter, because wind-roughened water
can be as bright as land at X-band. It does not depend on optical water indices either,
because dark roofs and shadows can pass as water there.

| `water.source` | Water is | Notes |
|---|---|---|
| `nhd` (default) | USGS **NHDPlus High Resolution** polygons for the scene, queried from the National Map service and cached | United States only; mapped at 1:24,000 or better. Kept feature types (FType): NHDArea 445 SeaOcean, 312 BayInlet, 460 StreamRiver, 336 CanalDitch; NHDWaterbody 390 LakePond, 436 Reservoir, 493 Estuary. **Left out on purpose: 466 SwampMarsh and 364 Foreshore**, because marshes and tidal flats are land that can flood. The lists are configurable (`water.nhd.area_ftypes`, `water.nhd.waterbody_ftypes`). |
| `vector` | Your own shapefile(s) (`path:`) | **Polygons** are water. With `invert: true`, polygons are **land** and everything outside them is water, as with GSHHG land polygons. **Polylines** such as a coastline split the grid into regions, and every region containing one of the `seeds` (`[lon, lat]` points in WGS84 that lie in open water) is water. CRS from the `.prj` (lat/lon, Web Mercator and UTM built in; others need `pyproj`), or `epsg:` |
| `file` | A raster, or a folder of raster tiles (`path:`) | Values listed in `classes:` are water (default: any non-zero value). Rasters in WGS84 / NAD83 UTM (any zone) are read window by window and sampled at the grid pixel centres, so multi-gigabyte tiles are fine |
| `none` | – | No water masking |

Examples:

```yaml
ancillary:
  water: {source: nhd}                                  # default (US)

  water: {source: vector, path: data/open_water.shp}    # your water polygons

  water: {source: vector, path: data/land.shp, invert: true}     # land polygons, e.g. GSHHG L1

  water:                                                # a coastline polyline
    source: vector
    path: data/coastline.shp
    seeds: [[-76.395, 34.875]]                          # a point in the water, lon/lat
```

**Combining sources.** `extra:` lists further sources whose water is added (union) to
the main one. Example: NHDPlus HR plus NOAA C-CAP 2021 1 m water, which also catches
small ponds and tidal creeks missing from NHD:

```yaml
ancillary:
  water:
    source: nhd
    extra:
      - {source: file, path: data/2021_ccap_v2_water_nc_J1488422}   # folder of tiles, 1 = water
```

The log reports how much each extra source adds. On the Core Sound scene, C-CAP added
1.2 km² (1.9 % of the grid) to the NHD mask.

**Shoreline buffer.** A vector shoreline is never exactly where the water edge is in a
particular scan, because of mapping scale, tide and erosion. The sweep parameter
`water_buffer_m` grows the mask into the land (positive values) or shrinks it (negative
values) by that distance. It can be swept like the other parameters (for example
`water_buffer_m: [0, 10, 20]`) and ranked with the overlap step. Each buffer value
writes its mask as `permanent_water_w<buffer>.tif` for inspection.

*Choosing a vector source.* NHDPlus HR was checked against a Capella scan of Core Sound,
North Carolina. Its polygons fill the sound, inlets and creeks with smooth edges, and its
shoreline sits within roughly 10–40 m of the water edge visible in the SAR. Global
coastlines such as GSHHG (derived from the 1:250,000 World Vector Shoreline) can be
off by a hundred metres or more and are too coarse for 1 m grids. NOAA's Continually
Updated Shoreline Product (CUSP) is a much more detailed US shoreline. It is distributed
as polylines, so use it with `seeds`.

**Slope** is computed from a DEM:

| `dem.source` | Dataset | Coverage | Notes |
|---|---|---|---|
| `usgs_3dep` (default) | USGS 3DEP 1/3″ DEM, ~10 m, bare earth | United States | same DEM as the paper |
| `copernicus_glo30` | Copernicus GLO-30, ~30 m | global | surface model: buildings and canopy raise the slope |
| `file` / `none` | your own raster (`path:`) / disabled | – | – |

Pixels without DEM data (mostly open water on coasts) are kept by default;
`dem.mask_missing: true` masks them, as GEE does. Service endpoints can be overridden
(`water.nhd.url`, `dem.url_template`) if a provider moves them.

---

## Configuration

A run is described by one YAML file. `python -m capella_flood.workflow --example
my_event.yaml` writes a commented template. Relative paths are resolved against the
YAML file's folder. The most important settings:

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
  water_buffer_m: 0             # grow (+) / shrink (-) the permanent-water mask, metres

ancillary:
  cache_dir: ~/.cache/capella_flood
  water: {source: nhd}          # nhd | vector | file | none
  dem: {source: usgs_3dep}      # usgs_3dep | copernicus_glo30 | file | none

reference:                      # optional
  mask: null                    # binary flood raster, 1 = flood
  mndwi: null                   # or an MNDWI raster (water if > mndwi_threshold)
  cloud_mask: null

outputs:
  write_maps: all               # best | all | none  (all is needed for the ranking step)
  select_by: ToAgr              # Agr | ToAgr | precision | F1 (needs a reference)
  write_intermediates: true
```

The full list of options and their defaults is `DEFAULT_CONFIG` in
[capella_flood/workflow.py](capella_flood/workflow.py).

**Sweep cost.** All combinations are evaluated. The NDFI is smoothed once per radius,
and flood regions are labelled once per threshold, so extra `min_area_m2` values cost
almost nothing. Extra radii are the expensive axis. With `write_maps: all` each
combination also writes one compressed map; plan disk space accordingly.

---

## Outputs of a run

| File | Content |
|---|---|
| `sweep_results.csv` | One row per combination: parameters, threshold, flood area, region count and (with a reference) agreement metrics |
| `maps/flood_<params>.tif` | Flood map of every combination (`write_maps: all`) |
| `flood_best_<params>.tif` | Best combination by `select_by` (needs a `reference`) |
| `flood_frequency.tif` | Share of combinations that map each pixel as flood: a robustness map |
| `sigma0_*.tif`, `mean_before.tif`, `min_after_normalized.tif`, `ndfi_raw.tif`, `ndfi_norm_r<radius>.tif`, `permanent_water_w<buffer>.tif`, `slope_deg.tif`, `reference.tif` | Intermediate layers (`write_intermediates: true`) |
| `summary.json`, `grid.json` | Settings, grid, best row, warnings, runtime |
| `run.log` | Timestamped log of every step |

Map file names encode the parameters:
`flood_r<focal_radius_m>_k<k>_a<min_area_m2>_s<max_slope_deg>_w<water_buffer_m>.tif`.

Flood maps are uint8: **0** dry, **1** flood, **2** permanent water, **255** masked (no
data or too steep).

Without a reference there is no objective "best" map. Use `flood_frequency.tif` and
`sweep_results.csv`, or rank the maps against field observations (next section).

---

## Ranking maps against observed flooding

`capella_flood.overlap` scores every map of a sweep against one or more shapefiles of
observed flooding. It ranks the parameter combinations **separately for each
shapefile** and **for all shapefiles together**, and it keeps the top *N* of each
ranking.

```bash
python -m capella_flood.overlap results/event1 \
    --shapefiles data/road_flooding data/yard_flooding \
    --top 20
```

Each `--shapefiles` entry can be a `.shp` file or a folder that holds exactly one.
Several results folders can be compared in one call (`--out` is then required), and a
`run` column identifies each map's folder. The command takes seconds for hundreds of
maps, because only the window around the observations is read from each map.

### Inputs

* **Shapefiles:** polygon or point features (with or without Z/M values). Lines are not
  supported; buffer them into polygons in a GIS first. Points are burned as discs of
  `--point-buffer-m` (default 10 m).
* **Coordinate systems:** read from the `.prj`. WGS84/NAD83 latitude-longitude, Web
  Mercator (the ArcGIS Online default) and WGS84/NAD83 UTM are handled without extra
  packages. Other systems need `pyproj`. Use `--shapefile-epsg` when the `.prj` is
  missing.
* **Rasterization:** a pixel belongs to a polygon if its centre is inside the polygon
  (holes are respected). A polygon too small to contain any pixel centre still counts
  through the pixels under its vertices, so no observation is lost on a coarse grid.

### Scores

Field observations are *presence-only*: a polygon records that flooding was seen there,
but the absence of a polygon does not prove the ground was dry. A map that marks
everything as flood would cover every observation, so the hit rate alone cannot rank
maps. The scores therefore compare the observed area with the unobserved background
around it, within an **evaluation area** and on pixels the map did not mask (code 255):

| Count | Meaning |
|---|---|
| TP | flood pixels inside the shapefile's features |
| FN | non-flood pixels inside them, permanent water included |
| FP | flood pixels on land outside *all* shapefiles' features |
| TN | non-flood land pixels outside all of them |

Pixels inside *another* shapefile's features are neither FP nor TN when a single
shapefile is scored, because they are observed flooding too. Permanent water (map code
2) is not land and is left out of FP and TN. Otherwise a scene with a lot of open water
would make every false-alarm rate look small.

| Metric | Formula | Notes |
|---|---|---|
| `hit_pct` | TP / (TP + FN) | Share of the observed area mapped as flood (recall; the paper's Agr) |
| `false_alarm_pct` | FP / (FP + TN) | Share of the background mapped as flood |
| **`TSS`** (default) | hit_pct − false_alarm_pct | True skill statistic (Peirce skill score, Youden's J). 0 for a random or constant map, 100 for a perfect one. Robust to the small share of the scene that observations cover |
| `precision` | TP / (TP + FP) | Treats all mapped flood outside the polygons as wrong |
| `IoU` | TP / (TP + FN + FP) | The paper's ToAgr. Same caveat as precision |
| `F1` | 2TP / (2TP + FN + FP) | Same caveat as precision |
| `features_hit_pct` | – | Share of features with more than `--feature-min-pct` of their area mapped as flood (default: any flood pixel) |
| `coverage_pct` | – | Share of the features' area the map evaluated (not masked, inside the scene). Low values mean the scores rest on few pixels |

Precision, IoU and F1 are only meaningful if the observations map *all* flooding inside
the evaluation area, which field reports rarely do. The default `TSS` does not need
that assumption.

**"Together"** is computed two ways, and both are written to the tables:

* `all_<metric>`: the union of all shapefiles treated as one observation layer. Large
  layers weigh more.
* `mean_<metric>`: the mean of the per-shapefile scores, so every layer counts equally
  whatever its area.

`--combine union` (default) or `--combine mean` selects which one ranks the combined
table.

### Balancing hit rate against false alarms

TSS values one point of hit rate as much as one point of false-alarm rate. When a
lower threshold finds more of the observed flooding faster than it flags extra land,
TSS rewards it, even if the map looks noisy. `--false-alarm-weight W` (`-w`) ranks by

```
score = hit_pct − W × false_alarm_pct          (W = 1 is TSS)
```

so with `W = 2` a point of false alarm has to buy two points of hit rate. The penalty
grows with every flood pixel on unobserved land, whether it sits in a speck or in a
large over-flooded area. A cleaner map therefore always beats a noisier one with the
same hit rate.

**Choosing W from the trade-off.** `front_<layer>.csv` and `front_combined.csv` list the
maps on the Pareto front of hit rate against false-alarm rate. No map outside the front
has both a higher hit rate and a lower false-alarm rate. The list runs from the most
conservative map to the most liberal. Only the maps on the front's upper convex hull can
win for some weight. For those, `weight_min` and `weight_max` give the range of W for
which they rank first. The others have `nan`. Reading the hull from the top, a sudden
drop in hit rate marks the W beyond which the ranking jumps to timid maps; the map just
before that drop is usually a good compromise.

```bash
python -m capella_flood.overlap results/sept2025_v5 \
    --shapefiles data/road_flooding data/yard_flooding --top 20 \
    --false-alarm-weight 2.5
```

**Isolated puddles (information only).** `overlap_all.csv` and the tables also report
`puddles`, `puddles_per_km2` and `puddle_area_pct`. A puddle is a connected flood patch
(8-connected) that touches neither an observed feature nor permanent water. These
columns describe speckle, but they are deliberately **not used for ranking**. When a
map floods large areas, its specks merge into regions that reach the water or the
observations, so the puddle count *falls* as the map gets worse. A map that floods
everything has no puddles at all. Every connectivity-based measure behaves this way; the
false-alarm rate does not.

**Left-over maps.** Maps in `maps/` that the folder's `sweep_results.csv` does not list
are skipped with a warning. They come from an earlier run into the same folder, possibly
with different settings or a different meaning of the file-name tags: before version
0.3, `_w<n>` meant JRC water months, not a buffer in metres. Move them out of `maps/`,
or pass `--include-unlisted` to score them anyway.

### Evaluation area

| `--area` | Background used for false alarms |
|---|---|
| `bbox` (default) | Bounding box of all features, plus `--buffer-m` (default 100 m) |
| `buffer` | Only pixels within `--buffer-m` of a feature |
| `scene` | The whole map |

Use an area where observers could plausibly have reported flooding. The whole scene
usually contains flooding nobody surveyed, which would be counted as false alarms. The
same area is used for every shapefile, so their scores are comparable.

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

Ties are broken by the lower false-alarm rate, then by file name. The same function is
available from Python:

```python
from capella_flood import overlap
summary = overlap.compare(["results/event1"], ["data/road_flooding", "data/yard_flooding"],
                          top=5, rank_by="TSS", combine="mean")
summary["rankings"]["Road_Flooding"][0]          # best combination for road flooding
```

### Outputs

| File | Content |
|---|---|
| `top_<layer>.csv` | Top *N* combinations for each shapefile. Every CSV starts with `map_file`, the map's file name in `maps/`, and ends with its full path (`map`) |
| `top_combined.csv` | Top *N* for all shapefiles together, with each layer's hit rate and score |
| `front_<layer>.csv`, `front_combined.csv` | The hit / false-alarm trade-off (Pareto front), most conservative first, with the range of `--false-alarm-weight` for which each map ranks first |
| `overlap_all.csv` | Every map with every metric, per layer, union (`all_`) and mean (`mean_`), plus the puddle columns |
| `observations.tif` | The burned features on the map grid: 0 outside the evaluation area, 1 background, 2, 3, … one value per layer. Overlay it on the maps in a GIS to check the placement |
| `overlap_summary.json` | Settings, output paths and the rankings |
| `overlap.log` | The log, including the ranking tables printed on the console |

The tables also include each map's NDFI threshold and its flood area over the whole
scene, taken from `sweep_results.csv`.

---


## Sensitivity figures

`capella_flood.sensitivity` turns a scored sweep into figures for a sensitivity analysis
or a supplementary figure, with the data behind each one as CSV. It reads the overlap
step's `overlap_all.csv`:

```bash
python -m capella_flood.sensitivity results/sept2025_v5/overlap            # TSS
python -m capella_flood.sensitivity results/sept2025_v5/overlap -w 2.5     # hit − 2.5 × false alarm
```

Figures are written to `<overlap folder>/figures/` as vector PDF and 300-dpi PNG
(`--formats` for others). It needs `matplotlib`.

| Figure | Shows | Question it answers |
|---|---|---|
| `fig1_response_surfaces` | Score over focal radius r × threshold coefficient k, one panel per minimum area, one row per layer; the best cell is ringed | Where is the good region, and how flat is it? |
| `fig2_profiles` | For each value of r, k and minimum area: the best map with that value fixed (its score, hit rate and false-alarm rate) | How much is lost if a parameter is set to a given value and the others are re-tuned? |
| `fig3_variance_decomposition` | First-order and total sensitivity indices of each swept parameter | Which parameter controls the result, alone and through interactions? |
| `fig4_tradeoff` | Hit rate against false-alarm rate for every map, colored by k, with the Pareto front and the maps chosen by false-alarm weights W = 1, 2, 3 | What does each weighting give up, and where on the trade-off does it sit? |
| `fig5_weight_sensitivity` | The winning map's hit rate, false-alarm rate, TSS, r, k and minimum area as W increases | Over which range of W does a choice stay optimal, and when does it break? |
| `fig6_layer_agreement` | Score for road flooding against score for yard flooding, for every map, colored by k | Do the same settings serve both kinds of observation? |

**Methods notes.**

* The sensitivity indices are the exact variance (ANOVA / Sobol') decomposition over
  the full-factorial sweep. The first-order index is the share of the score's variance
  explained by a parameter alone; the total index adds its interactions (Sobol' 2001;
  Saltelli et al. 2008). The indices are relative to the swept ranges: a range that
  includes implausible values inflates that parameter's share. The figure states the
  ranges.
* The profile plot shows the best map at each parameter value rather than a median
  over the other parameters. A median would mostly reflect the extreme values of k and
  hide the effect of r and the minimum area.
* Rows of `overlap_all.csv` without a sweep threshold come from an earlier run and are
  dropped with a warning.
* Colors: the layers use three categorical colors that remain distinguishable with
  common color-vision deficiencies. Magnitudes (score, k) use a single-hue light-to-dark
  blue ramp. Text and gridlines are neutral grays.


### Agreement map of the best maps

`capella_flood.consensus` combines the top *N* maps of a ranking. For every pixel it
counts how many of them map it as flood:

```bash
python -m capella_flood.consensus results/sept2025_v5/overlap --top 20 -w 2.5
python -m capella_flood.consensus results/sept2025_v5/overlap --top 10 --ranking Road_Flooding
```

| Output (in the overlap folder) | Content |
|---|---|
| `consensus_<ranking>_top<N>.tif` | Number of the N maps flagging each pixel (255 = masked), for GIS |
| `consensus_<ranking>_top<N>.pdf/.png` | Whole scene and observation area. Agreement in five classes over the faded pre-flood backscatter (`mean_before.tif`), with permanent water and the observed features outlined |
| `…_ensemble.csv` | The agreement map thresholded at "any", ¼, ½, ¾ and all of the N maps, scored like a single map, next to the best single map and the mean of the N maps |
| `…_features.csv` | For each observed feature: its area, and how many of the N maps detect it |

Pixels flagged by nearly all good settings are robust detections; pixels flagged by
only a few depend on the exact parameters. If a thresholded agreement map scores better
than the best single map, combining the good settings is more reliable than picking
one. Features detected by none of the top maps show where the method reaches its
limits, for example narrow roads under tree canopy or in radar shadow.


### Diagnostic figures

`capella_flood.diagnostics` adds four figures (7–10) that test the observations
themselves rather than the parameters:

```bash
python -m capella_flood.diagnostics results/sept2025_v5/overlap -w 2.5
python -m capella_flood.diagnostics results/sept2025_v5/overlap --ranking Road_Flooding --top 20 --weights 1 2.5 3
```

| Figure | Shows | Question it answers |
|---|---|---|
| `fig7_separability` | Distribution of the flood index (NDFI) inside each observation layer and on all other land of the scene, unsmoothed and after the focal mean of the best map (with its threshold), plus the AUC against that land for every swept radius (r = 0: unsmoothed) | Is minor flooding separable from other land in the SAR signal, and how much does smoothing help? |
| `fig8_detection_vs_size` | Share of the top-N maps detecting each observed feature against its area, with a logistic fit and the area at 50 % detection (bootstrap 95 % interval) | What is the smallest flooded area the method can see? |
| `fig9_ranking_stability` | The observed features resampled with replacement (1,000 times, within each layer) and all maps re-ranked: rank spread and win share of the ten best maps, and how often each parameter value wins | Does the chosen setting depend on which few observations happen to exist? |
| `fig10_weight_examples` | The observation area as mapped by the best map for each false-alarm weight W | What does the weighting look like on the ground? |

**Methods notes.**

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
* Figure 7 colours: purple (roads) and green (yards), the two ends of ColorBrewer's PRGn
  scheme, over a light grey fill (other land). The pair stays distinct under simulated
  protanopia, deuteranopia and tritanopia (smallest OKLab difference 20) and both colours
  stand well apart from the grey fill.
* Panels a and b share one NDFI axis (−1 to 1) and identical bins (0.04 NDFI wide). The
  smoothed index is converted back from its 0–1 rescaling using the stretch the sweep
  recorded (`rescale_min`, `rescale_max` in `sweep_results.csv`); the rescaling never
  changes which pixels are flagged, and AUC is unaffected by it. The y-axis is the share
  of each group's pixels in each bin, so heights are comparable across both panels, and
  each curve sums to 100 %. A second axis along the top of panel b gives the same values
  rescaled to 0–1, the units the threshold is applied in.
* Panels carry letters only (a, b, c); the paper's caption describes them.


### Land cover of mapped flooding and road cross-sections

`capella_flood.landcover` combines a scored sweep with NOAA C-CAP rasters and road
centerlines (figures 11–12):

```bash
python -m capella_flood.landcover results/sept2025_decNoFlood/overlap \
    --landcover data/2021_CCAP_J1488423 --impervious data/2021_ccap_v2_impervious_nc_J1488424 \
    --centerlines data/CarteretGIS.CARTERET.Centerlines
```

* **`fig11_unreported_flood_landcover`**: flood pixels outside every observed feature,
  for the best maps at `--weights` (default 1, 2.5, 3), split into land-cover
  categories, in the evaluation area and over the whole scene. Each pixel gets the
  first category that applies:
  1. road surface: impervious and within `--road-surface-m` (6 m) of a centerline;
  2. roadside: pervious and within `--roadside-m` (15 m);
  3. other impervious;
  4. marsh (emergent wetland);
  5. other wetland;
  6. developed pervious;
  7. grass / agriculture;
  8. forest / scrub;
  9. bare / shore.

  Permanent water (the sweep's water mask) is excluded. The 1 m impervious raster
  decides categories 1–3. The 30 m land cover only labels the remaining pervious
  pixels. The categories are also written as
  `landcover_categories.tif`, with a legend CSV, for checking in a GIS.
* **`fig12_road_cross_section`** (supplement; styled like Figure 7): every land pixel
  within `--profile-m` (25 m) of a centerline is binned by distance to its nearest
  centerline. Two groups are compared: roads inside reported road-flooding features
  (purple), and all other roads in the evaluation area (grey, the control). Panels:
  * a: impervious cover, which shows where the pavement ends (the vertical line in every
    panel);
  * b: the unsmoothed NDFI (median and interquartile range), in the same units as
    Figure 7a. The flooded roads' peak is labelled with its equivalent change in dB:
    linear NDFI and the post − pre change in dB are one-to-one transforms of each other.
    The table still lists pre, post and change in dB;
  * c: the AUC of flooded vs control roads at each distance, on the NDFI, on the same
    0.45–1 scale as Figure 7c.

  Pixels of other observation layers (for example yards) are left out of the profiles.
* **`fig12_schematic`** (supplement, accompanies Figure 12): how the corridors are built,
  drawn on the real data. Panel a shows the evaluation area with every road's 0–25 m
  corridor: purple where the nearest centerline point lies inside a road-flooding
  polygon, grey otherwise. Panel b zooms on the largest road polygon, with its corridor
  shaded in 5 m distance bands and example pixels joined to the centerline point their
  distance is measured to. The corridor stops where the road leaves the polygon, because
  beyond that point the nearest centerline lies outside it.
* **`fig12_combined`** (one figure combining the schematic and the cross-section): panel a
  is the zoom map over greyscale Esri World Imagery. It shows:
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

Rasters in NAD83 / UTM (any zone) are sampled onto the grid with the built-in projection
(nearest neighbour). Centerlines in State Plane need `pyproj`.


### Comparing runs

`capella_flood.compare_runs` overlays the results of two or three finished runs, for
example the same sweep on a 1 m and a 0.5 m grid. Each run needs its overlap step and
figure scripts run first; the comparison only reads their tables:

```bash
python -m capella_flood.compare_runs \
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


### How much does the evaluation area matter?

The reported polygons show where flooding was seen, not where it was absent, so the
land around them is a background of unknown status. Every score that uses that
background depends on which land is chosen: the background flagging rate, TSS, and
the weighted score. `capella_flood.evaluation_area` re-scores finished runs with
several evaluation areas and compares the rankings:

```bash
python -m capella_flood.evaluation_area results/sept2025_decNoFlood results/sept2025_decNoFlood_0.5mRes \
    --labels "1 m" "0.5 m" --shapefiles data/road_flooding data/yard_flooding \
    --variants bbox:50 bbox:100 bbox:250 scene -o results/evaluation_area_comparison
```

Variants:

| Variant | Evaluation area |
|---|---|
| `bbox:<m>` | Bounding box of all polygons plus `<m>` metres |
| `buffer:<m>` | Only pixels within `<m>` metres of a polygon |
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

## Replicating the paper, and differences from it

To stay close to Hamidi et al. (2023), use `ndfi.mode: db_abs`, `focal_radius_m: 50`,
`k: 1.5`, `min_area_m2: 2500`, `max_slope_deg: 5`, `dem.source: usgs_3dep`,
`dem.mask_missing: true` and `normalization.enabled: false`. The paper's permanent-water
layer (JRC Global Surface Water, ≥ 4 months of water) is not built in. To use it, export
it as a 0/1 raster and set `water: {source: file, path: ...}`. Every function that implements a published step has a
numpydoc `References` section, and inline comments in `workflow.py` point to the
corresponding GEE lines.

Deliberate differences, all optional:

| Paper / GEE | Here | Why |
|---|---|---|
| Sentinel-1 C-band, 10 m | Capella X-band, 0.3–1 m native, averaged to `resolution_m` | Sensor of interest |
| Fixed parameters | Every parameter can be swept | Calibration for new events and resolutions |
| No radiometric normalization | Histogram-mode offset removed by default | Commercial scans may come from different geometries and products |
| JRC 30 m permanent-water raster | Vector water outlines (NHDPlus HR or your own), rasterized at grid resolution, with an optional buffer | JRC is too coarse for 1 m grids; image-based water indices confuse dark roofs and shadows with water |
| Minimum area in pixels (25) | Minimum area in m² | Keeps its ground meaning on fine grids |
| Validation with MNDWI (Sentinel-2/Landsat) | Any binary reference raster, or presence-only field shapefiles | Optical images are often clouded during floods |

Design choices of this package that are not taken from a paper are labelled as such in
the docstrings: the histogram-mode offset, the choice of NHD feature types, the shoreline
buffer and the presence-only scoring.

---

## Practical notes for Capella data

* **Calibration is per scan.** The scale factor is read from the GeoTIFF's embedded
  metadata or the `*_extended.json` sidecar. Uncalibrated digital numbers are refused;
  set `scale_factors:` if the metadata is missing.
* **Geometry.** With one post-flood scan, differences in incidence angle or look side
  between the scans show up as change. `summary.json` warns when they differ by more
  than `max_incidence_difference_deg`.
* **Ground units.** The focal radius and minimum area are in metres and m², so the
  paper's 50 m and 2500 m² keep their meaning on 1–2 m grids. On fine grids, smaller
  values are usually needed to keep narrow features such as flooded roads.
* **Bright urban returns.** In `db_abs` mode, X-band returns above 0 dB are folded by
  `abs()`; the log reports their share. `ndfi.mode: linear` avoids this.
* **Footprints.** The grid is the overlap of the scans' bounding rectangles. Capella
  footprints are tilted inside them, so part of the grid has no data.
* **Memory.** Scans are read in row blocks. Peak RAM scales with the analysis grid. As a
  measured example, a 1.25 GB and a 0.39 GB scan on a 1 m grid (25 M pixels) with a
  144-combination sweep peaked at about 1.9 GB and took 1.5–2 minutes.

**Logging.** Every run writes a timestamped log to the console and to
`<output_dir>/run.log`. It covers the eight numbered steps with their durations,
downloads and cache hits, coverage statistics, sweep progress with an estimate of the
remaining time, the best combination and the output paths. Warnings are repeated in
`summary.json`. Add `-v` for file-level detail.

---

## Testing and validation status

`python -m pytest` runs the test suite offline. Web services are replaced by local mock
servers, and the tests fail if any code tries to reach the internet.

* **Verified by the tests:** every module and the full workflow on synthetic
  Capella-like GeoTIFFs with known flood extents. The UTM projection was checked
  against an integrated meridian arc (1 mm) and Snyder's USGS series (5 cm across a
  zone); if `pyproj` is installed, the UTM and Web Mercator transformations are also
  cross-checked against it (1 cm). Tile downloads, caching, error handling, multi-tile
  mosaics and NHD queries (paging, feature-type filters, error responses) were checked
  against local mocks. The polygon rasterizer matched GDAL pixel for pixel on the real
  NHD water layer of a 65-million-pixel scene.
  The overlap ranking was checked on synthetic maps whose correct ranking is known.
* **Not covered by the tests:** requests to the real USGS (NHD, 3DEP) and
  Copernicus servers, and the rasterio code paths. Results on real Capella data depend
  on the event and should be checked against independent observations, for example
  with the ranking step above.

---

## References

* Allouche, O., Tsoar, A., Kadmon, R. (2006). Assessing the accuracy of species
  distribution models: prevalence, kappa and the true skill statistic (TSS). *J. Appl.
  Ecol.* 43(6), 1223–1232. doi:10.1111/j.1365-2664.2006.01214.x
* Amitrano, D. et al. (2024). Flood detection with SAR: a review of techniques and
  datasets. *Remote Sensing* 16(4), 656.
* Bauer-Marschallinger, B. et al. (2021). The normalised Sentinel-1 Global Backscatter
  Model, mapping Earth's land surface with C-band microwaves. *Scientific Data* 8, 277.
  doi:10.1038/s41597-021-01059-7
* Chen, X. et al. (2022). Incidence angle normalization of dual-polarized Sentinel-1
  backscatter data on Greenland Ice Sheet. *Remote Sensing* 14(21), 5534.
  doi:10.3390/rs14215534
* Cian, F., Marconcini, M., Ceccato, P. (2018). Normalized Difference Flood Index for
  rapid flood mapping: taking advantage of EO big data. *Remote Sens. Environ.* 209,
  712–730. doi:10.1016/j.rse.2018.03.006
* Efron, B., Tibshirani, R. J. (1993). *An Introduction to the Bootstrap.* Chapman & Hall,
  New York.
* Firth, D. (1993). Bias reduction of maximum likelihood estimates. *Biometrika* 80(1),
  27–38. doi:10.1093/biomet/80.1.27
* Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani, H. (2023). Fast
  flood extent monitoring with SAR change detection using Google Earth Engine. *IEEE
  Trans. Geosci. Remote Sens.* 61, 4201419. doi:10.1109/TGRS.2023.3240097
* Hanley, J. A., McNeil, B. J. (1982). The meaning and use of the area under a receiver
  operating characteristic (ROC) curve. *Radiology* 143(1), 29–36.
  doi:10.1148/radiology.143.1.7063747
* Heinze, G., Schemper, M. (2002). A solution to the problem of separation in logistic
  regression. *Stat. Med.* 21(16), 2409–2419. doi:10.1002/sim.1047
* Karney, C. F. F. (2011). Transverse Mercator with an accuracy of a few nanometers.
  *J. Geod.* 85, 475–485. doi:10.1007/s00190-011-0445-3
* Mladenova, I. E., Jackson, T. J., Bindlish, R., Hensley, S. (2013). Incidence angle
  normalization of radar backscatter data. *IEEE Trans. Geosci. Remote Sens.* 51(3),
  1791–1804. doi:10.1109/TGRS.2012.2205264
* Pekel, J.-F., Cottam, A., Gorelick, N., Belward, A. S. (2016). High-resolution mapping
  of global surface water and its long-term changes. *Nature* 540, 418–422.
* Saltelli, A., Ratto, M., Andres, T., Campolongo, F., Cariboni, J., Gatelli, D., Saisana,
  M., Tarantola, S. (2008). *Global Sensitivity Analysis: The Primer.* Wiley, Chichester.
* Sobol', I. M. (2001). Global sensitivity indices for nonlinear mathematical models and
  their Monte Carlo estimates. *Math. Comput. Simul.* 55(1–3), 271–280.
  doi:10.1016/S0378-4754(00)00270-6
* U.S. Geological Survey (2019). National Hydrography Dataset Plus High Resolution
  (NHDPlus HR). https://www.usgs.gov/national-hydrography/nhdplus-high-resolution
* Wessel, P., Smith, W. H. F. (1996). A global, self-consistent, hierarchical,
  high-resolution shoreline database. *J. Geophys. Res.* 101(B4), 8741–8743.
  doi:10.1029/96JB00104 (GSHHG)
* Xu, H. (2006). Modification of normalised difference water index (NDWI) to enhance
  open water features in remotely sensed imagery. *Int. J. Remote Sens.* 27(14),
  3025–3033.
* Ye, N., Walker, J. P., Rüdiger, C. (2015). A cumulative distribution function method
  for normalizing variable-angle microwave observations. *IEEE Trans. Geosci. Remote
  Sens.* 53, 3906–3916. doi:10.1109/TGRS.2014.2387574
* Youden, W. J. (1950). Index for rating diagnostic tests. *Cancer* 3(1), 32–35.
