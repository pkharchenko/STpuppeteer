"""
Geometric operations for spatial simulation — deprecated, kept for backward compatibility.

All prior functions have been moved to
:mod:`STpuppeteer.simulation._legacy.geometry`.  Import from there directly::

    from STpuppeteer.simulation._legacy.geometry import find_polygon_neighbors
"""
import warnings as _warnings

from ._legacy.geometry import (  # noqa: F401
    find_polygon_neighbors,
    select_largest_components,
    compute_connectivity_stats,
)

_warnings.warn(
    "STpuppeteer.simulation.geometry is deprecated and will be removed in a "
    "future release.  Import from STpuppeteer.simulation._legacy.geometry instead.",
    DeprecationWarning,
    stacklevel=2,
)
