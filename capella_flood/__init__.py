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
"""

__version__ = "0.3.0"  # package version
