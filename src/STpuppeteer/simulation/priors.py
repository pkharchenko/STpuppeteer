"""
Prior distributions — deprecated, kept for backward compatibility.

All prior functions have been moved to
:mod:`STpuppeteer.simulation._legacy.priors`.  Import from there directly::

    from STpuppeteer.simulation._legacy.priors import get_marker_gamma_prior
"""
import warnings as _warnings

from ._legacy.priors import (  # noqa: F401
    get_gamma_prior,
    get_marker_gamma_prior,
    get_hk_gamma_prior,
    get_silence_gamma_prior,
    get_theta_gamma_prior,
)

_warnings.warn(
    "STpuppeteer.simulation.priors is deprecated and will be removed in a "
    "future release.  Import from STpuppeteer.simulation._legacy.priors instead.",
    DeprecationWarning,
    stacklevel=2,
)
