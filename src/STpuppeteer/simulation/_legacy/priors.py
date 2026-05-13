"""
Legacy prior distributions for the old marker/HK/silence NB gene model.

All four gene-type priors share the same parameterisation: a Gamma
distribution characterised by its mean (mu) and coefficient of variation
(cv).  The convenience ``get_gamma_prior`` base function unifies them;
the named wrappers preserve backward-compatible call signatures.

These functions are only used by the archived
:mod:`STpuppeteer.simulation._legacy.gene_model` module.
"""

from __future__ import annotations
from scipy.stats import gamma


def get_gamma_prior(mu: float, cv: float) -> gamma:
    """Return a Gamma prior parameterised by mean and CV.

    Parameters
    ----------
    mu : float
        Mean of the distribution.
    cv : float
        Coefficient of variation (std / mean).

    Returns
    -------
    scipy.stats.gamma
        Frozen gamma distribution with mean ``mu`` and CV ``cv``.

    Notes
    -----
    The shape (alpha) and scale are derived as::

        alpha = 1 / cv²
        scale = mu / alpha

    so that mean = alpha * scale = mu and variance = alpha * scale² = mu² * cv².
    """
    alpha = 1.0 / (cv ** 2)
    scale = mu / alpha
    return gamma(alpha, scale=scale)


def get_marker_gamma_prior(mu: float = 0.75, cv: float = 0.6) -> gamma:
    """Gamma prior for marker gene expression (high, cell-type-specific).

    Parameters
    ----------
    mu : float
        Mean expression level (scale-normalised). Default 0.75.
    cv : float
        Coefficient of variation. Default 0.6.

    Returns
    -------
    scipy.stats.gamma
    """
    return get_gamma_prior(mu, cv)


def get_hk_gamma_prior(mu: float = 0.2, cv: float = 0.3) -> gamma:
    """Gamma prior for housekeeping gene expression (intermediate, consistent).

    Parameters
    ----------
    mu : float
        Mean expression level. Default 0.2.
    cv : float
        Coefficient of variation (low for tight consistency). Default 0.3.

    Returns
    -------
    scipy.stats.gamma
    """
    return get_gamma_prior(mu, cv)


def get_silence_gamma_prior(mu: float = 0.05, cv: float = 1.0) -> gamma:
    """Gamma prior for silent gene expression (near-zero background).

    Parameters
    ----------
    mu : float
        Mean expression level (small, e.g. 0.05). Default 0.05.
    cv : float
        Coefficient of variation. Default 1.0 (high, allows background scatter).

    Returns
    -------
    scipy.stats.gamma
    """
    return get_gamma_prior(mu, cv)


def get_theta_gamma_prior(alpha: float = 2.0, rate: float = 1.0) -> gamma:
    """Gamma prior for the NB dispersion parameter theta.

    Large theta → low overdispersion (Poisson-like).
    Small theta → high overdispersion.

    Parameters
    ----------
    alpha : float
        Shape parameter of the Gamma prior. Default 2.0.
    rate : float
        Rate parameter (inverse scale). Default 1.0.
        Mean = alpha / rate = 2 with these defaults.

    Returns
    -------
    scipy.stats.gamma
    """
    return gamma(alpha, scale=1.0 / rate)
