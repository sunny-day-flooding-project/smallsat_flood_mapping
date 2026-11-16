"""Download files over HTTPS once and keep them in a local cache.

Where this fits
---------------
Stage 1 downloads two kinds of ancillary data: USGS 3DEP / Copernicus
elevation tiles (:mod:`capella_flood.core.terrain_slope`) and NHDPlus HR
water polygons (:mod:`capella_flood.core.permanent_water`). Both go
through :func:`download_cached`, so each file is fetched only once and
later runs reuse it. Files the server reports as missing are remembered
too, so they are not requested again.
"""

# Postpone evaluation of type annotations.
from __future__ import annotations

# Short stable cache names for query URLs.
import hashlib
# Progress messages.
import logging
# Streamed copies of downloads.
import shutil
# Retry back-off and download timing.
import time
# HTTP status handling.
import urllib.error
# Split URLs into cache paths.
import urllib.parse
# HTTPS downloads (honors HTTPS_PROXY).
import urllib.request
# Filesystem paths.
from pathlib import Path

# Module logger.
LOG = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Download cache
# --------------------------------------------------------------------------
def cache_path(url, cache_dir, suffix=".tif"):
    """Return where a URL is stored in the download cache.

    Parameters
    ----------
    url : str
        HTTP(S) URL.
    cache_dir : str or pathlib.Path
        Cache root.
    suffix : str, default ".tif"
        Extension used for URLs with a query string.

    Returns
    -------
    pathlib.Path
        ``<cache_dir>/<host>/<path>``, plus a hash of the query string
        (with ``suffix``) when the URL has one.
    """
    # Split the URL into host, path and query.
    parts = urllib.parse.urlparse(url)
    # Host (":" is not allowed in folder names on every OS) and path.
    local = (Path(cache_dir).expanduser()
             / parts.netloc.replace(":", "_") / parts.path.lstrip("/"))
    # Service requests differ only in their query: give each a stable,
    # unique file name.
    if parts.query:
        digest = hashlib.sha1(parts.query.encode()).hexdigest()[:20]
        local = local / (digest + suffix)
    return local


def download_cached(url, cache_dir, timeout=120, retries=2, label=None,
                    suffix=".tif"):
    """Download a file once and return its cached path.

    Parameters
    ----------
    url : str
        HTTP(S) URL.
    cache_dir : str or pathlib.Path
        Cache root (see :func:`cache_path`).
    timeout : float, default 120
        Socket timeout in seconds.
    retries : int, default 2
        Extra attempts for network errors (not for 403 / 404).
    label : str, optional
        Name used in log messages (default: the file name in the URL).
    suffix : str, default ".tif"
        File extension of cached query responses.

    Returns
    -------
    pathlib.Path or None
        Local path, or None if the server reports that the file does not
        exist (HTTP 403 / 404, e.g. open ocean). Missing files are
        remembered with a ``.missing`` marker so they are not requested
        again.

    Raises
    ------
    urllib.error.HTTPError, urllib.error.URLError
        If every attempt fails for another reason.
    """
    # Where the file lives once downloaded, and the negative-cache marker.
    local = cache_path(url, cache_dir, suffix)
    marker = local.with_name(local.name + ".missing")
    # Short name for log messages.
    short = (label or urllib.parse.urlparse(url).path.rsplit("/", 1)[-1]
             or url)
    # Already downloaded.
    if local.exists():
        LOG.info("using cached %s (%.1f MB)", short,
                 local.stat().st_size / 1e6)
        return local
    # Known to be absent.
    if marker.exists():
        LOG.info("skipping %s: known to be unavailable (delete %s to "
                 "retry)", short, marker)
        return None
    # Create the cache folder.
    local.parent.mkdir(parents=True, exist_ok=True)
    # Temporary file while downloading, renamed once complete.
    part = local.with_name(local.name + ".part")
    # A polite user agent.
    request = urllib.request.Request(url,
                                     headers={"User-Agent": "capella_flood"})
    # First try plus retries.
    for attempt in range(retries + 1):
        try:
            t0 = time.time()
            # Very long query URLs are shortened in the log.
            LOG.info("downloading %s",
                     url if len(url) < 160 else url[:157] + "...")
            # Stream to disk in 1 MB chunks.
            with urllib.request.urlopen(request, timeout=timeout) as resp, \
                    open(part, "wb") as fh:
                shutil.copyfileobj(resp, fh, 1 << 20)
            # Atomic rename once complete.
            part.replace(local)
            LOG.info("downloaded %s (%.1f MB in %.1f s)", short,
                     local.stat().st_size / 1e6, time.time() - t0)
            return local
        except urllib.error.HTTPError as err:
            # The server answered. S3 returns 403 for absent keys, so 403
            # and 404 both mean "does not exist".
            if err.code in (403, 404):
                LOG.warning("not available (HTTP %d): %s", err.code, short)
                # Remember the absence.
                marker.touch()
                return None
            LOG.warning("HTTP %d for %s (attempt %d of %d)", err.code,
                        short, attempt + 1, retries + 1)
            # Out of attempts.
            if attempt == retries:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            # Network trouble.
            LOG.warning("network error for %s (attempt %d of %d): %s",
                        short, attempt + 1, retries + 1, err)
            if attempt == retries:
                raise
        finally:
            # Never leave partial files behind.
            part.unlink(missing_ok=True)
        # Exponential back-off before retrying.
        time.sleep(2 ** attempt)
    # Unreachable: the loop always returns or raises.
    return None  # pragma: no cover
