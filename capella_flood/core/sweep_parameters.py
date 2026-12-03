"""Names, labels and file-name tags of the swept parameters.

Where this fits
---------------
Stage 1 sweeps five parameters and writes one map per combination, named
with :func:`combination_tag` (e.g. ``flood_r50_k1.5_a2500_s5_w0.tif``).
Stage 2 reads the parameters back from those names with
:func:`parse_combination_tag`, and the stage 3 figures label their axes
with :data:`LABELS` / :data:`SHORT`.
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Parse parameters from map file names.
import re
# Filesystem paths.
from pathlib import Path


# Sweep parameters in loop order (outermost first).
SWEEP_KEYS = ("focal_radius_m", "max_slope_deg", "water_buffer_m", "k",
              "min_area_m2")


def expand_sweep_spec(spec):
    """Expand one sweep entry into a sorted list of values.

    Parameters
    ----------
    spec : scalar, list or dict
        ``1.5``, ``[25, 50]`` or ``{start: 0.5, stop: 2.0, step: 0.1}``
        (inclusive, free of floating-point drift).

    Returns
    -------
    list of float
        Unique values in ascending order.

    Raises
    ------
    ValueError
        If a range has a non-positive step or ``stop < start``.
    """
    if isinstance(spec, dict):
        # Inclusive range.
        start = float(spec["start"])
        stop = float(spec["stop"])
        step = float(spec["step"])
        if step <= 0 or stop < start:
            raise ValueError(f"invalid range {spec}")
        # Count the steps, then build values from the start (rounded to
        # avoid 0.30000000000000004-style drift).
        n = int(round((stop - start) / step))
        values = [round(start + i * step, 10) for i in range(n + 1)]
    elif isinstance(spec, (list, tuple)):
        # Explicit values.
        values = [float(v) for v in spec]
    else:
        # A single value.
        values = [float(spec)]
    # Unique, ascending.
    return sorted(set(values))


def combination_tag(params):
    """Build the file-name tag of one parameter combination.

    Parameters
    ----------
    params : dict
        Values of every :data:`SWEEP_KEYS` parameter.

    Returns
    -------
    str
        Tag such as ``"r50_k1.5_a2500_s5_w0"`` (radius, k, area, slope,
        water buffer).
    """
    return (f"r{params['focal_radius_m']:g}_k{params['k']:g}"
            f"_a{params['min_area_m2']:g}_s{params['max_slope_deg']:g}"
            f"_w{params['water_buffer_m']:g}")


# Map file names written by combination_tag, e.g.
# flood_r5_k1.2_a50_s5_w4.tif (optionally flood_best_...).
_NUMBER = r"[-\d.e+]+"


TAG_PATTERN = re.compile(
    rf"flood_(?:best_)?r(?P<focal_radius_m>{_NUMBER})_k(?P<k>{_NUMBER})"
    rf"_a(?P<min_area_m2>{_NUMBER})_s(?P<max_slope_deg>{_NUMBER})"
    rf"_w(?P<water_buffer_m>{_NUMBER})\.tif$")


def parse_combination_tag(path):
    """Read the sweep parameters encoded in a map file name.

    Parameters
    ----------
    path : str or pathlib.Path
        Map file, e.g. ``flood_r5_k1.2_a50_s5_w4.tif``.

    Returns
    -------
    dict
        Parameter name -> value, or an empty dict if the name does not
        match :data:`TAG_PATTERN`.
    """
    m = TAG_PATTERN.search(Path(path).name)
    return {k: float(v) for k, v in m.groupdict().items()} if m else {}


# Parameters shown in every figure (they must be swept).
PRIMARY = ("focal_radius_m", "k", "min_area_m2")


# Axis labels of the parameters.
LABELS = {"focal_radius_m": "Focal radius r (m)",
          "k": "Threshold coefficient k",
          "min_area_m2": "Minimum area (m²)",
          "max_slope_deg": "Maximum slope (°)",
          "water_buffer_m": "Water buffer (m)"}


# Short parameter names for tick labels and legends.
SHORT = {"focal_radius_m": "r", "k": "k", "min_area_m2": "Min. area",
         "max_slope_deg": "Max. slope", "water_buffer_m": "Water buffer"}
