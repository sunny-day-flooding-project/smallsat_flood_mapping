"""Console and log-file logging shared by every stage program.

Where this fits
---------------
Each stage program calls :func:`configure_console_logging` when run from
the command line, and :func:`attach_log_file` to copy its messages into a
log file next to its outputs (``run.log``, ``overlap.log``). All package
modules log through child loggers of :data:`PACKAGE_LOGGER`.
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Message handlers and formatting.
import logging


# Parent of every module logger in the package.
PACKAGE_LOGGER = logging.getLogger("capella_flood")
# One consistent line format: timestamp | level | module | message. The
# module is shown without the "capella_flood." prefix to keep lines short.
LOG_FORMAT = ("%(asctime)s | %(levelname)-7s | %(short_name)-30s | "
              "%(message)s")
# Timestamp format.
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


class _ShortNameFormatter(logging.Formatter):
    """Log formatter that adds the logger name without the package prefix.

    ``capella_flood.core.permanent_water`` is shown as
    ``core.permanent_water``.
    """

    def format(self, record):
        """Format one record, adding its ``short_name`` attribute.

        Parameters
        ----------
        record : logging.LogRecord
            The message to format.

        Returns
        -------
        str
            The formatted line.
        """
        record.short_name = record.name.removeprefix("capella_flood.")
        return super().format(record)


def log_formatter():
    """Return the formatter shared by the console and the log files.

    Returns
    -------
    logging.Formatter
        ``timestamp | level | module | message`` format.
    """
    return _ShortNameFormatter(LOG_FORMAT, LOG_DATEFMT)


def configure_console_logging(verbose=False):
    """Send package log messages to the console (used by the CLIs).

    Parameters
    ----------
    verbose : bool, default False
        Include DEBUG messages.
    """
    # Package verbosity.
    PACKAGE_LOGGER.setLevel(logging.DEBUG if verbose else logging.INFO)
    # Add the console handler only once, even if called repeatedly.
    already = any(getattr(h, "_capella_console", False)
                  for h in PACKAGE_LOGGER.handlers)
    if not already:
        # StreamHandler writes to stderr.
        handler = logging.StreamHandler()
        handler.setFormatter(log_formatter())
        # Mark it as ours so it is recognized next time.
        handler._capella_console = True
        PACKAGE_LOGGER.addHandler(handler)


def attach_log_file(path):
    """Copy every package log message to a file until detached.

    Parameters
    ----------
    path : str or pathlib.Path
        Log file (overwritten).

    Returns
    -------
    logging.FileHandler
        Pass it to :func:`detach_log_file` when the run is over.
    """
    # Library use without console set-up: still record INFO messages.
    if PACKAGE_LOGGER.level == logging.NOTSET:
        PACKAGE_LOGGER.setLevel(logging.INFO)
    # Fresh log per run, same format as the console.
    handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    handler.setFormatter(log_formatter())
    PACKAGE_LOGGER.addHandler(handler)
    return handler


def detach_log_file(handler):
    """Stop writing to a log file attached with :func:`attach_log_file`.

    Parameters
    ----------
    handler : logging.FileHandler
        Handler returned by :func:`attach_log_file`.
    """
    # Do not leak handlers across runs.
    PACKAGE_LOGGER.removeHandler(handler)
    handler.close()


def format_duration(seconds):
    """Format a duration for log messages.

    Parameters
    ----------
    seconds : float
        Duration in seconds.

    Returns
    -------
    str
        Text such as ``"2 min 05 s"`` or ``"4.2 s"``.
    """
    # Whole minutes and remaining seconds.
    m, s = divmod(int(round(seconds)), 60)
    return f"{m} min {s:02d} s" if m else f"{seconds:.1f} s"
