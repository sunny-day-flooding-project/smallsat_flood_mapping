"""Tables of finished runs, shared by the run-comparison programs.

Where this fits
---------------
Stage 3e (``stage3e_evaluation_area``) and stage 4
(``stage4_compare_runs``) read back what stages 2 and 3 wrote: the
Pareto fronts of the rankings and the CSV behind every figure. This
module reads those tables and picks the winning map at a given weight.
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Figure tables.
import csv
# Run summaries.
import json
# Progress messages.
import logging
# Filesystem paths.
from pathlib import Path

# Array math.
import numpy as np

# Building blocks used here (see capella_flood/core).
from . import plot_style


LOG = logging.getLogger(__name__)

# One color per run (categorical slots 1-3, validated for all pairs).
RUN_COLORS = plot_style.LAYER_COLORS


def read_numeric_csv(path):
    """Read a CSV with numbers as floats.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV file.

    Returns
    -------
    list of dict or None
        Rows, or None if the file is absent.
    """
    p = Path(path)
    if not p.exists():
        return None
    out = []
    with open(p, newline="") as fh:
        for r in csv.DictReader(fh):
            d = {}
            for k, v in r.items():
                try:
                    d[k] = float(v)
                except (TypeError, ValueError):
                    d[k] = v
            out.append(d)
    return out


class FinishedRun:
    """Tables of one finished run.

    Parameters
    ----------
    overlap_dir : str or pathlib.Path
        Output folder of stage 2 (with stage 3 figures in ``figures/``).
    label : str
        Name of the run in the figures.

    Attributes
    ----------
    dir : pathlib.Path
        Overlap folder.
    label : str
        Run label.
    fig : pathlib.Path
        Figure folder.
    names : list of str
        Observation layer names.
    prefix_all : str
        Column prefix of the combined ranking (``all`` or ``mean``).
    resolution : float
        Grid spacing (m), NaN if unknown.
    n_maps : int or None
        Number of swept maps.
    """

    def __init__(self, overlap_dir, label):
        """Read the run's settings and sweep summary."""
        self.dir = Path(overlap_dir)
        self.label = label
        self.fig = self.dir / "figures"
        summary_path = self.dir / "overlap_summary.json"
        settings = json.loads(summary_path.read_text())["settings"]
        self.names = settings["names"]
        union = settings.get("combine", "union") == "union"
        self.prefix_all = "all" if union else "mean"
        sweep = self.dir.parent / "summary.json"
        info = json.loads(sweep.read_text()) if sweep.exists() else {}
        grid = info.get("grid") or {}
        self.resolution = grid.get("pixel_size_m", [np.nan])[0]
        self.n_maps = info.get("n_combinations")

    def table(self, name):
        """Return a figure table of this run.

        Parameters
        ----------
        name : str
            Figure name (file stem).

        Returns
        -------
        list of dict or None
            Rows, or None if missing.
        """
        return read_numeric_csv(self.fig / f"{name}.csv")

    def front(self, ranking):
        """Return the Pareto front table of a ranking.

        Parameters
        ----------
        ranking : str
            ``"combined"`` or a layer name.

        Returns
        -------
        list of dict or None
            Rows, or None if missing.
        """
        return read_numeric_csv(self.dir / f"front_{ranking}.csv")

    def prefix(self, ranking):
        """Return the column prefix of a ranking.

        Parameters
        ----------
        ranking : str
            ``"combined"`` or a layer name.

        Returns
        -------
        str
            Column prefix.
        """
        return self.prefix_all if ranking == "combined" else ranking


def warn_missing(run, name):
    """Log that a run lacks a figure table.

    Parameters
    ----------
    run : FinishedRun
        The run.
    name : str
        Table name.
    """
    LOG.warning("%s: %s.csv not found; run the figure programs on this run "
                "first", run.label, name)


def best_at_weight(front, w):
    """Return the front row that wins at weight ``w``.

    Parameters
    ----------
    front : list of dict
        Pareto front rows with ``weight_min`` / ``weight_max``.
    w : float
        False-alarm weight W.

    Returns
    -------
    dict or None
        The row whose weight range contains ``w``.
    """
    rows = [r for r in front if isinstance(r.get("weight_min"), float)
            and np.isfinite(r["weight_min"])]
    for r in rows:
        hi = (r["weight_max"] if isinstance(r["weight_max"], float)
              else float("inf"))
        if r["weight_min"] <= w <= hi:
            return r
    return None


def add_run_legend(fig, runs):
    """Add one legend row naming the runs.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure.
    runs : list
        Runs (anything with a ``label``), in color order.
    """
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=RUN_COLORS[i % 3], lw=1.6)
               for i in range(len(runs))]
    fig.legend(handles, [r.label for r in runs], ncol=len(runs),
               handlelength=1.8, loc="outside upper center")
