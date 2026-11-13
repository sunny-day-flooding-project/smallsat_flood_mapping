"""Capella SAR flood mapping with the NDFI (Hamidi et al., 2023).

Modules
-------
raster     Raster container, GeoTIFF I/O, Capella metadata and calibration
grid       Analysis grid, resampling, UTM <-> geographic projection
ndfi       Composites, NDFI, focal mean, thresholding, masks, minimum area
ancillary  Permanent water (JRC GSW) and slope (USGS 3DEP / Copernicus) tiles
evaluate   Agreement with a reference flood map (Agr, ToAgr, precision, F1)
workflow   YAML-driven pipeline and parameter sweeps
           (``python -m capella_flood.workflow config.yaml``)
"""

__version__ = "0.2.0"  # package version
