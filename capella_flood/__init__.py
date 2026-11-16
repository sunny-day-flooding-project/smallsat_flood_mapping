r"""Capella SAR flood mapping with the NDFI (Hamidi et al., 2023).

The package is used in three stages, each a command-line program::

    1. map      python -m capella_flood.workflow config.yaml
    2. score    python -m capella_flood.overlap results/event1 \
                    --shapefiles road.shp yard.shp
    3. analyse  python -m capella_flood.sensitivity results/event1/overlap
                python -m capella_flood.consensus   results/event1/overlap
                python -m capella_flood.diagnostics results/event1/overlap
                python -m capella_flood.landcover   results/event1/overlap \
                    --landcover ... --impervious ... --centerlines ...

Modules
-------
Stage programs:

workflow
    YAML-driven pipeline and parameter sweep: scans in, flood maps out.
overlap
    Score and rank swept flood maps against observed-flooding shapefiles.
sensitivity
    Figures 1-6: how the score depends on the parameters.
consensus
    Agreement map of the top-ranked maps, ensemble scores, per-feature
    detection.
diagnostics
    Figures 7-10: separability, detection limit, ranking stability and
    example maps.
landcover
    Figures 11-12: land cover of unreported flooding; radar cross-section
    of roads.

Building blocks (used by the programs above):

raster
    Raster container, GeoTIFF I/O, Capella metadata and calibration.
grid
    Analysis grid, resampling, UTM <-> geographic projection.
ndfi
    Composites, NDFI, focal mean, thresholding, masks, minimum area.
water
    Permanent-water mask from vectors (USGS NHDPlus HR, shapefiles,
    rasters).
ancillary
    Download cache and slope from DEM tiles (USGS 3DEP / Copernicus).
evaluate
    Agreement with a reference flood map (Agr, ToAgr, precision, F1).
vector
    Shapefile reading, reprojection and rasterization.
"""

# Package version (reported in every run log).
__version__ = "0.3.0"
