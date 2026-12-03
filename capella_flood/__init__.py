"""Capella SAR flood mapping with the NDFI (Hamidi et al., 2023).

Modules
-------
raster     Raster container, GeoTIFF I/O, Capella metadata and calibration
grid       Analysis grid, resampling, UTM <-> geographic projection
ndfi       Composites, NDFI, focal mean, thresholding, masks, minimum area
water      Permanent-water mask from vectors (USGS NHDPlus HR, shapefiles)
ancillary  Download cache, slope (USGS 3DEP / Copernicus) tiles
evaluate   Agreement with a reference flood map (Agr, ToAgr, precision, F1)
workflow   YAML-driven pipeline and parameter sweeps
           (``python -m capella_flood.workflow config.yaml``)
vector     Shapefile reading, reprojection and rasterization
overlap    Rank swept flood maps against observed-flooding shapefiles
           (``python -m capella_flood.overlap results/ --shapefiles a.shp b.shp``)
sensitivity  Sensitivity-analysis figures of a scored sweep
           (``python -m capella_flood.sensitivity results/event1/overlap``)
consensus  Agreement map of the top-ranked maps, ensemble scores, per-feature detection
           (``python -m capella_flood.consensus results/event1/overlap --top 20``)
diagnostics  Separability, detection limit, ranking stability and example maps (figures 7-10)
           (``python -m capella_flood.diagnostics results/event1/overlap``)
landcover  Land cover of unreported flooding; radar cross-section of roads (figures 11-12)
compare_runs  Overlay the results of 2-3 finished runs (e.g. grid resolutions)
evaluation_area  Rankings under different evaluation areas (bbox buffers, whole scene)
"""

__version__ = "0.3.0"  # package version
