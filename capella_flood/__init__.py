r"""Capella SAR flood mapping with the NDFI (Hamidi et al., 2023).

The package is used in stages, each a command-line program whose file
name starts with its stage number::

    1. map      python -m capella_flood.stage1_map_flooding config.yaml
    2. score    python -m capella_flood.stage2_score_maps results/event1 \
                    --shapefiles road.shp yard.shp
    3. analyze  python -m capella_flood.stage3a_sensitivity_figures \
                    results/event1/overlap
                (also stage3b_consensus_map, stage3c_diagnostic_figures,
                stage3d_landcover_figures, stage3e_evaluation_area)
    4. compare  python -m capella_flood.stage4_compare_runs \
                    results/run_a/overlap results/run_b/overlap

Modules
-------
Stage programs:

stage1_map_flooding
    YAML-driven pipeline and parameter sweep: scans in, flood maps out.
stage2_score_maps
    Score and rank swept flood maps against observed-flooding shapefiles.
stage3a_sensitivity_figures
    Figures 1-6: how the score depends on the parameters.
stage3b_consensus_map
    Agreement map of the top-ranked maps, ensemble scores, per-feature
    detection.
stage3c_diagnostic_figures
    Figures 7-10: separability, detection limit, ranking stability and
    example maps.
stage3d_landcover_figures
    Figures 11-12: land cover of unreported flooding; radar cross-section
    of roads.
stage3e_evaluation_area
    Rankings under different evaluation areas (bbox buffers, whole
    scene).
stage4_compare_runs
    Overlay the results of 2-3 finished runs (e.g. grid resolutions).

Building blocks (``capella_flood.core``, used by the programs above):
GeoTIFF I/O, the analysis grid, the flood index, permanent water,
shapefiles, terrain slope, scoring against observations, plot style and
statistics. See the README's "Repository layout" for a map.
"""

# Package version (reported in every run log).
__version__ = "0.3.0"
