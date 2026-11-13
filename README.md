# capella_flood

NDFI flood mapping for **Capella** X-band GEO imagery, following the change-detection
workflow of **Hamidi et al. (2023)**, *Fast Flood Extent Monitoring With SAR Change
Detection Using Google Earth Engine* (IEEE TGRS 61, 4201419). It runs entirely
outside Earth Engine and adds parameter sweeps for calibrating the workflow on
your own events.

## Pipeline

| Step | What happens | Paper / GEE code | Module |
|---|---|---|---|
| 1 | Calibrate Capella DN → σ⁰ = (scale_factor · DN)², per scan | Capella format spec | `raster` |
| 2 | Common UTM grid; **block averaging** of linear σ⁰ (spatial multilooking), streamed | – | `grid` |
| 3 | mean(pre) and min(post) composites | GEE lines 66–67 | `ndfi` |
| 3b | **Relative radiometric normalization** of the flood composite, then **NDFI**, eq. (1) | – / GEE line 76 | `ndfi` |
| 4 | Permanent water (C-CAP 1 m → NAIP 0.6 m NDWI → JRC 30 m), slope (USGS 3DEP) | GEE lines 48–50, 130–131 | `ancillary` |
| 5 | **Sweep:** focal mean on NDFI → min-max → mean − k·std → masks → min. region size | GEE lines 78–138, eq. (4) | `ndfi`, `workflow` |
| 6 | Optional agreement with a reference map: Agr, ToAgr (= IoU), precision, F1 | eq. (6)–(8) | `evaluate` |

**No adaptive despeckling.** I found no Capella-specific despeckling filter in the
literature. Capella's GEO product is already a 9-look multilooked image. The only
smoothing here is linear and predictable: averaging onto `resolution_m` (σ⁰ in linear
units, unbiased) and the paper's focal mean on the NDFI (`focal_radius_m`, swept).

## Install, test, run

```bash
pip install -r requirements.txt          # rasterio recommended (see below)
python -m pytest                         # 95 tests, ~20 s, fully offline (local mock services)
python -m capella_flood.workflow --example my_event.yaml
# edit the scan paths in my_event.yaml, then
python -m capella_flood.workflow my_event.yaml
```

## Parameter sweeps

Every entry under `sweep:` accepts a single value, a list, or an inclusive range:

```yaml
sweep:
  focal_radius_m: [25, 50, 75]             # NDFI focal-mean radius (0 = none)
  k: {start: 0.5, stop: 2.0, step: 0.1}    # equation (4) coefficient
  min_area_m2: [500, 1000, 2500]           # minimum flood region (paper: 2500 m²)
  max_slope_deg: 5                         # slope mask
  water_min_months: 4                      # JRC pixels only (no effect on C-CAP pixels)
  water_min_months: 4                      # JRC permanent-water threshold
```

All combinations are evaluated. The NDFI is smoothed once per radius, and regions are
labelled once per threshold, so extra `min_area_m2` values cost almost nothing.

| Output | Content |
|---|---|
| `sweep_results.csv` | one row per combination: parameters, threshold, flood area, region count, metrics |
| `flood_frequency.tif` | share of combinations that map each pixel as flood (robustness) |
| `flood_best_<params>.tif` | best combination by `select_by` (needs a `reference:`) |
| `maps/flood_<params>.tif` | every combination, with `outputs.write_maps: all` |
| `ndfi_raw.tif`, `ndfi_norm_r<radius>.tif`, `sigma0_*.tif`, `mean_before.tif`, `min_after.tif`, `water_seasonality.tif`, `slope_deg.tif` | intermediates (`write_intermediates`) |
| `summary.json`, `grid.json` | settings, grid, best row, warnings, runtime |

Flood maps are uint8: 0 dry, 1 flood, 2 permanent water, 255 masked. Without a
reference there is no objective "best": use `flood_frequency.tif` and the table, or
`write_maps: all`. A reference can be any binary flood raster (`reference.mask`,
1 = flood) or an MNDWI raster (`reference.mndwi`), plus an optional `cloud_mask`.

## Radiometric normalization between scans

The NDFI assumes that land which did not flood has about the same backscatter in both
scans. Scans from different geometries, products or seasons can differ scene-wide. Such
an offset shifts every NDFI value and the `mean ± k·std` threshold. The workflow
therefore estimates the scene-wide `post − pre` difference in dB over **stable pixels**
(both scans valid, not permanent water) and removes it from the flood composite
before computing the NDFI:

```yaml
normalization:
  enabled: true        # default
  method: mode         # peak of the smoothed difference histogram | median
  exclude_water: true
  max_offset_db: 15    # larger estimates are reported, not applied
```

The mode is used because unchanged pixels dominate the peak of the difference
histogram even when a large part of the scene flooded; flooding only adds a tail of
strongly negative differences. In a test with 40% of the scene flooded, the mode
recovered a 7.0 dB offset to within 0.1 dB, while the median was biased by 1.5 dB.
`run.log` reports the mode, median and percentiles. Offsets above 3 dB are flagged,
because incidence-angle differences alone rarely explain that much, so the product
calibration is worth checking.

Background: backscatter depends on incidence angle and calibration, so scans must be
radiometrically consistent before they are compared. Normalizing backscatter to a common
reference, either physically (cos² / Lambert law) or empirically (histogram / CDF
matching, regression), is established practice:

* Mladenova, I. E., Jackson, T. J., Bindlish, R., Hensley, S. (2013). Incidence angle
  normalization of radar backscatter data. *IEEE Trans. Geosci. Remote Sens.* 51(3),
  1791–1804. doi:10.1109/TGRS.2012.2205264 (compares cosine and histogram-matching
  normalization).
* Ye, N., Walker, J. P., Rüdiger, C. (2015). A cumulative distribution function method for
  normalizing variable-angle microwave observations. *IEEE Trans. Geosci. Remote Sens.*
  53, 3906–3916. doi:10.1109/TGRS.2014.2387574.
* Bauer-Marschallinger, B. et al. (2021). The normalised Sentinel-1 Global Backscatter
  Model, mapping Earth's land surface with C-band microwaves. *Scientific Data* 8, 277.
  doi:10.1038/s41597-021-01059-7 (normalization to 38° is "essential" to compare
  acquisitions from different orbits).
* Chen, X. et al. (2022). Incidence angle normalization of dual-polarized Sentinel-1
  backscatter data on Greenland Ice Sheet. *Remote Sensing* 14(21), 5534.
  doi:10.3390/rs14215534 (incidence-angle dependence "encumbers the direct
  intercomparison of data").
* Amitrano, D. et al. (2024). Flood detection with SAR: a review of techniques and
  datasets. *Remote Sensing* 16(4), 656 (radiometric calibration as a required
  pre-processing step for flood change detection).

The specific estimator (histogram mode over stable land, applied as one scene-wide
offset) is this package's choice. It corrects a global offset, not angle variation
across the swath, which is small within one Capella spotlight scene.

## Water and elevation (no Earth Engine)

Everything is fetched over HTTPS on first use, cached in `ancillary.cache_dir`
(default `~/.cache/capella_flood`) and reused afterwards.

**Permanent water (`water.source: auto`, default), filled pixel by pixel in this order:**

1. **NOAA C-CAP 1 m land cover**, where NOAA has released it (classes 21–23 = water).
   It is not available for North Carolina at the time of writing.
2. **NAIP aerial imagery, 0.6 m, whole conterminous US** (USDA imagery from the USGS
   National Map image service, bands red / green / blue / near-infrared). Water is
   `NDWI = (green − NIR) / (green + NIR)` (McFeeters 1996) above a threshold:
   * chosen automatically with Otsu's method on the scene's NDWI histogram, kept
     within `ndwi_bounds` (default 0.1–0.5). In NAIP, asphalt, roofs and bare sand sit
     at NDWI ≈ 0–0.1, while clear and moderately turbid water lies well above 0.1;
   * cleaned of water specks and land holes smaller than `min_area_m2` (100 m²:
     shadows, boats, piers).

   The bands are requested raw (no colour rendering) and resampled bilinearly by the
   server directly onto your grid. Requests are 1000 × 1000 px, only where the NDFI is
   defined; a request that fails or times out is split into quarters (down to 250 px)
   before the workflow falls back to JRC. `run.log` reports the Otsu value, the
   threshold used and the water share.
3. **JRC Global Surface Water** (30 m, global, the paper's layer, ≥ `water_min_months`)
   wherever neither of the above returned data, or if their services fail.

Single sources can be forced with `water.source: ccap | naip | jrc_gsw`; `file`
(`path:` plus `classes: [1]` for a 0/1 mask) and `none` are also available. The
final mask is written as `permanent_water_w<months>.tif` for inspection.

*Limitations of NAIP water:* NAIP is flown in the leaf-on season every 2–3 years,
so its water extent is a summer snapshot at that day's tide. Large building or
cloud shadows can pass the NDWI test (small ones are removed by `min_area_m2`), and
dense floating vegetation or very turbid water can fail it. Set a fixed
`ndwi_threshold` if the automatic one misbehaves on a scene.

*Optional:* `water.refine.enabled: true` re-places the shoreline with your pre-flood
SAR scan (Otsu on backscatter within `buffer_m` of the coarse shoreline). It is off by
default. Wind-roughened water and differences in look geometry make it less reliable
than NAIP.

| `dem.source` | Dataset | Coverage | Notes |
|---|---|---|---|
| `usgs_3dep` (default) | USGS 3DEP 1/3″ DEM, ~10 m, bare earth | United States | same DEM as the paper |
| `copernicus_glo30` | Copernicus GLO-30, ~30 m | global | surface model: buildings and canopy raise slope |
| `file` / `none` | your own raster (`path:`) / disabled | – | – |

Endpoints can be overridden (`water.url`, `dem.url_template`) if a provider moves its
service. Pixels without DEM data (mostly open water on coasts) are kept by default;
`dem.mask_missing: true` masks them as GEE does. NOAA's terms ask that C-CAP
high-resolution data not be used to train machine-learning models for five years
after creation; thresholding as done here is not affected.

## Logging

Every run writes a timestamped log to the console and to `<output_dir>/run.log`:

```
2026-10-30 11:41:28 | INFO    | capella_flood.workflow   | [3/8] Calibrating and averaging scans onto the grid
2026-10-30 11:41:37 | INFO    | capella_flood.workflow   | pre.tif: 100.0% of grid covered, median sigma0 -10.1 dB, ~8 native px averaged per grid px (8.9 s)
2026-10-30 11:41:55 | INFO    | capella_flood.ancillary  | water layer (ccap): 1.2% water all year, 0.0% without data
2026-10-30 11:42:18 | INFO    | capella_flood.workflow   | radius 25 m: 48/144 combinations (18.1 s for this radius, ~36.1 s remaining)
```

The eight numbered steps each report their duration. Downloads and cache hits, coverage
statistics, sweep progress with the remaining time, the best combination and the
output paths are logged too. Warnings are logged when they occur and repeated in
`summary.json`. Errors are logged with the failing step and a traceback. Use `-v`
for file-level detail.

## Things to know for Capella data

* **Calibration is per scan.** The scale factor is read from the GeoTIFF's embedded
  metadata or the `*_extended.json` sidecar. Uncalibrated DNs are refused; override
  with `scale_factors:` if needed.
* **Geometry.** With one post-flood scan, differences in incidence angle or look side
  show up as change. `summary.json` warns when they differ.
* **Ground units.** The focal radius and minimum area are set in metres and m², so the
  paper's 50 m and 2500 m² keep their ground meaning on 1–2 m grids.
* **`ndfi.mode`.** `db_abs` reproduces the GEE code. X-band urban returns above
  0 dB are folded by `abs()`, and the run reports their share; `linear` avoids this.
  The flood direction is handled automatically.
* **Memory.** Scans are read in row blocks and never loaded whole. Peak RAM scales
  with the analysis grid. Measured: 1.25 GB + 0.39 GB scans on a 1 m grid (25 M pixels),
  144-combination sweep, peaked at ~1.9 GB and took about 1.5–2 min.

## rasterio vs. tifffile

Capella GEO files are uncompressed and work with `tifffile` alone (memory-mapped).
The downloaded JRC and 3DEP tiles are LZW-compressed. Reading them needs
**rasterio** (recommended; reads only the window it needs) or `imagecodecs`. The
error message says so if neither is installed.

## References in the code

Every function that implements a published method has a numpydoc `References` section
(Hamidi et al. 2023; Cian et al. 2018; Otsu 1979; McFeeters 1996; Xu 2006; Pekel et al.
2016; Mladenova et al. 2013; Ye et al. 2015; Bauer-Marschallinger et al. 2021; Amitrano et
al. 2024; Karney 2011; the Capella format specification). Inline comments at each step of
`workflow.py` point to them. Design choices of this package that are not taken from a
paper are labelled as such in the docstrings: the histogram-mode offset estimator, the
0.1–0.5 NDWI bounds and the C-CAP → NAIP → JRC order.

## Verified vs. not verified

* **Verified here:** every module and the full workflow on synthetic Capella-like
  uint16 GeoTIFFs. The UTM projection was checked against an integrated meridian arc
  (1 mm) and Snyder's USGS series (5 cm across a zone). Tile downloads, caching,
  404 handling and multi-tile mosaics were checked against a local HTTP server.
  The C-CAP and NAIP clients were checked against local mocks of the ArcGIS
  exportImage service (block seams, request parameters, caching, error responses,
  fall-back order).
* **Not run here:** requests to the real NOAA / USGS (NAIP, 3DEP) / JRC / Copernicus servers (blocked
  in the build environment), the rasterio code paths, and real Capella data. The
  optional `pyproj` cross-check test runs automatically if `pyproj` is installed.
