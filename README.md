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
7. [Replicating the paper, and differences from it](#replicating-the-paper-and-differences-from-it)
8. [Practical notes for Capella data](#practical-notes-for-capella-data)
9. [Testing and validation status](#testing-and-validation-status)
10. [References](#references)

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
| `file` | A raster (`path:`) | Values listed in `classes:` are water (default: any non-zero value) |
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

### Penalizing isolated puddles

Maximizing overlap alone can reward maps that simply flag more land: a lower
threshold finds more of the observed flooding, while the scattered specks it adds
barely raise the false-alarm rate, because each is tiny compared with the background.
Those specks have a recognizable signature, though. They are **isolated**, whereas real
flooding is usually connected to the water it came from or to the places where it was
reported.

For every map, the command counts **puddles**: connected flood patches (8-connected, as
in the sweep) that touch neither an observed feature of any shapefile nor permanent
water.

| Column | Meaning |
|---|---|
| `puddles` | Number of isolated patches in the evaluation area |
| `puddles_per_km2` | Their density per km² of evaluated land outside the observations |
| `puddle_area_pct` | Share of that land they cover |

Puddles can enter the ranking in three ways:

1. **Look at the trade-off first** (always written, no setting needed).
   `front_<layer>.csv` and `front_combined.csv` list the maps on the Pareto front of
   "high score, few puddles": no other map has both a higher score and fewer puddles.
   The list runs from the cleanest map to the highest-scoring one. A long, flat stretch
   at the end means extra overlap is being bought with many more puddles.
2. **Set a limit:** `--max-puddles-per-km2 X` leaves out maps above that density, then
   ranks the rest as usual.
3. **Set a weight:** `--puddle-weight W` ranks by `score = TSS − W × puddles_per_km2`,
   so each puddle per km² costs `W` points of the metric (for example `0.1`: 10 puddles
   per km² cost 1 point of TSS). The log prints the range of puddle densities across
   the sweep to help choose `W`, and the tables gain a `score_<ranking>` column.

```bash
python -m capella_flood.overlap results/sept2025_v5 \
    --shapefiles data/road_flooding data/yard_flooding --top 20 \
    --puddle-weight 0.1            # or: --max-puddles-per-km2 50
```

The puddle count is computed once per map, for all shapefiles together, so it
penalizes the per-shapefile and combined rankings alike. Patches cut by the edge of
the evaluation area are counted as they appear inside it.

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
| `--puddle-weight` | 0 (off) | Rank by metric − W × puddles per km² |
| `--max-puddles-per-km2` | none | Leave out maps with more isolated puddles per km² |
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
| `front_<layer>.csv`, `front_combined.csv` | The trade-off between score and isolated puddles (Pareto front), fewest puddles first |
| `overlap_all.csv` | Every map with every metric, per layer, union (`all_`) and mean (`mean_`), plus the puddle columns |
| `observations.tif` | The burned features on the map grid: 0 outside the evaluation area, 1 background, 2, 3, … one value per layer. Overlay it on the maps in a GIS to check the placement |
| `overlap_summary.json` | Settings, output paths and the rankings |
| `overlap.log` | The log, including the ranking tables printed on the console |

The tables also include each map's NDFI threshold and its flood area over the whole
scene, taken from `sweep_results.csv`.

---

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
* Hamidi, E., Peter, B. G., Munoz, D. F., Moftakhari, H., Moradkhani, H. (2023). Fast
  flood extent monitoring with SAR change detection using Google Earth Engine. *IEEE
  Trans. Geosci. Remote Sens.* 61, 4201419. doi:10.1109/TGRS.2023.3240097
* Karney, C. F. F. (2011). Transverse Mercator with an accuracy of a few nanometers.
  *J. Geod.* 85, 475–485. doi:10.1007/s00190-011-0445-3
* Mladenova, I. E., Jackson, T. J., Bindlish, R., Hensley, S. (2013). Incidence angle
  normalization of radar backscatter data. *IEEE Trans. Geosci. Remote Sens.* 51(3),
  1791–1804. doi:10.1109/TGRS.2012.2205264
* Pekel, J.-F., Cottam, A., Gorelick, N., Belward, A. S. (2016). High-resolution mapping
  of global surface water and its long-term changes. *Nature* 540, 418–422.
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
