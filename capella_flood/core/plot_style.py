"""Shared figure style: colors, matplotlib settings and map helpers.

Where this fits
---------------
Every stage 3 program draws its figures with these colors and settings,
so all figures look alike. It also holds the small helpers they share:
saving a figure in several formats, writing the CSV behind a figure,
drawing observation outlines and a scale bar on a map panel.

matplotlib is imported inside the functions, so the rest of the package
works without it.
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Write the data behind each figure.
import csv
# Filesystem paths.
from pathlib import Path

# Array math.
import numpy as np

# Building blocks used here (see capella_flood/core).
from . import shapefile_io


# Colors (reference data-viz palette, light mode). Layers are categorical
# slots 1-3, which the palette validates for all pairs (CVD dE >= 9.2,
# normal-vision dE >= 24); magnitudes use the single-hue blue ramp; text
# and chrome use the neutral inks.
# Layer colors: blue, orange, aqua.
LAYER_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")


# Sequential blue ramp, steps 100-700 (light = low, dark = high).
BLUE_RAMP = ("#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
             "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
             "#184f95", "#104281", "#0d366b")


# Primary, secondary and muted text.
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"


# Hairlines, baselines and the print surface.
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"


# Cells without data.
EMPTY = "#f0efec"


# --------------------------------------------------------------------------
# Plot helpers (shared with consensus, diagnostics and landcover)
# --------------------------------------------------------------------------
def apply_plot_style():
    """Set matplotlib defaults for print figures.

    Small sans-serif text, hairline axes, a recessive grid and embedded
    TrueType fonts in PDFs.
    """
    import matplotlib as mpl
    mpl.rcParams.update({
        # Text sizes.
        "font.family": "sans-serif", "font.size": 7,
        "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        # Axes and tick colors.
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        # Grid behind the data; no top / right spines.
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "grid.linestyle": "-", "axes.spines.top": False,
        "axes.spines.right": False, "axes.axisbelow": True,
        # White surfaces, frameless legends.
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "legend.frameon": False,
        "text.color": INK,
        # Editable (TrueType) text in PDF / PS.
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


# Publication figures (7 and 12): ColorBrewer PRGn ends, purple (roads)
# and green (yards), then gold; other land as a light gray fill with a
# mid-gray outline.
PUBLICATION_COLORS = ("#7B3294", "#008837", "#DDAA33")
PUBLICATION_BG_FILL, PUBLICATION_BG_EDGE = "#DDDDDD", "#A5A5A5"


# Publication figures (7, 12 and the schematic): black axes, ticks, labels
# and text on top of :func:`apply_plot_style`.
PUBLICATION_RC = {
    "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "text.color": INK, "axes.titlecolor": INK,
}


def publication_style(fn):
    """Draw a figure with :data:`PUBLICATION_RC` (decorator).

    Other figures keep the recessive gray chrome of
    :func:`apply_plot_style`.

    Parameters
    ----------
    fn : callable
        Function that builds and returns a figure.

    Returns
    -------
    callable
        ``fn`` run inside ``matplotlib.rc_context(PUBLICATION_RC)``.
    """
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        """Call ``fn`` with the publication settings."""
        import matplotlib as mpl
        with mpl.rc_context(PUBLICATION_RC):
            return fn(*args, **kwargs)
    return wrapper


def blue_colormap():
    """Return the sequential blue colormap (light = low, dark = high).

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
        Colormap with :data:`EMPTY` for invalid values.
    """
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)
    return cmap.with_extremes(bad=EMPTY)


def save_figure(fig, out_dir, name, formats, dpi=300):
    """Write a figure in every requested format and close it.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    out_dir : str or pathlib.Path
        Destination folder.
    name : str
        File stem.
    formats : sequence of str
        Extensions, e.g. ``("pdf", "png")``.
    dpi : int, default 300
        Resolution of PNGs and of the rasterized parts of PDFs.

    Returns
    -------
    list of str
        Written paths.
    """
    paths = []
    for fmt in formats:
        path = Path(out_dir) / f"{name}.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        paths.append(str(path))
    # Free the figure's memory.
    import matplotlib.pyplot as plt
    plt.close(fig)
    return paths


def write_table_csv(path, rows):
    """Write dict rows to CSV (the data behind a figure).

    Parameters
    ----------
    path : str or pathlib.Path
        Output file.
    rows : list of dict
        Rows; columns are the union of their keys, in first-seen order.
        Nothing is written for an empty list.
    """
    if not rows:
        return
    # Union of the columns, in first-seen order.
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)


# Outline colors of the observation layers: black, orange, aqua.
OUTLINE_COLORS = (INK, "#eb6834", "#1baf7a")


# Permanent water: flat neutral.
WATER_COLOR = "#d3d2cc"


def add_scale_bar(ax, extent, km=None):
    """Draw a simple scale bar in the lower-left corner of a map panel.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Map panel (axes in meters).
    extent : tuple of float
        ``(left, right, bottom, top)`` in meters.
    km : float, optional
        Bar length; default about a fifth of the panel, rounded to a
        "nice" value.
    """
    width = extent[1] - extent[0]
    # About a fifth of the panel, rounded to a nice length.
    if km is None:
        nice = [0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10]
        km = min(nice, key=lambda v: abs(v * 1000 - width / 5))
    # Bar start, 5 % in from the lower-left corner.
    x0 = extent[0] + 0.05 * width
    y0 = extent[2] + 0.05 * (extent[3] - extent[2])
    ax.plot([x0, x0 + km * 1000], [y0, y0], color=INK, lw=2.2,
            solid_capstyle="butt", zorder=8)
    # Label in meters below 1 km, else in km.
    ax.text(x0 + km * 500, y0 + 0.02 * (extent[3] - extent[2]),
            f"{km * 1000:g} m" if km < 1 else f"{km:g} km", ha="center",
            va="bottom", fontsize=6.5, color=INK, zorder=9,
            bbox=dict(facecolor=SURFACE, edgecolor="none",
                      pad=0.6, alpha=0.8))


def draw_observation_outlines(ax, layers, epsg, lw=0.8):
    """Draw observed features as outlines with a light halo.

    The halo keeps them visible on dark and light fills alike.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Map panel (axes in grid coordinates).
    layers : list of shapefile_io.Layer
        Observation layers.
    epsg : int
        EPSG code of the grid.
    lw : float, default 0.8
        Line width.
    """
    from matplotlib import patheffects
    halo = [patheffects.withStroke(linewidth=lw + 1.6,
                                   foreground=SURFACE)]
    for li, ly in enumerate(layers):
        color = OUTLINE_COLORS[li % len(OUTLINE_COLORS)]
        for feat in ly.features:
            # Polygons have several rings; a point feature is one array.
            for part in (feat if ly.kind == "polygon" else [feat]):
                xy = shapefile_io.transform_to_grid_crs(part, ly.crs, epsg)
                if ly.kind == "polygon":
                    # Close the ring.
                    xy = np.vstack([xy, xy[:1]])
                    ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw,
                            zorder=6, solid_joinstyle="round",
                            path_effects=halo)
                else:
                    ax.plot(xy[:, 0], xy[:, 1], "o", ms=2, color=color,
                            zorder=6, path_effects=halo)
