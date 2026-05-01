"""
Prior distributions for gene expression parameters.

This module defines gamma priors for:
- Marker gene expression (high mean, celltype-specific)
- Housekeeping gene expression (intermediate mean, consistent across celltypes)
- Silent gene expression (low mean)
- Negative binomial dispersion parameter (theta)
"""

from __future__ import annotations
from scipy.stats import gamma

#TODO: Those priors can be combined to just one function. Why keeping them separated?
def get_marker_gamma_prior(mu: float = 0.75, cv: float = 0.6) -> gamma:
    """
    Get gamma prior for marker gene expression.
    
    Marker genes have high expression in their target celltype.
    
    Parameters
    ----------
    mu : float
        Mean expression level (scale-normalized)
    cv : float
        Coefficient of variation (std / mean)
        
    Returns
    -------
    scipy.stats.gamma
        gamma distribution for marker expression
        
    Notes
    -----
    gamma is parameterized by alpha (shape) and rate (inverse scale):
    - alpha = 1 / cv²
    - rate = alpha / mu
    
    Mean = alpha / rate = mu
    Variance = alpha / rate² = mu² * cv²
    """
    alpha = 1.0 / (cv ** 2)
    scale = mu / alpha
    return gamma(alpha, scale=scale)


def get_hk_gamma_prior(mu: float = 0.2, cv: float = 0.3) -> gamma:
    """
    Get gamma prior for housekeeping gene expression.

    Housekeeping genes are expressed at a consistent intermediate level
    across all celltypes — lower than marker genes, higher than silent genes.
    Low CV (0.3) enforces tight, consistent expression across genes.

    Parameters
    ----------
    mu : float
        Mean expression level (scale-normalized); default 0.3
    cv : float
        Coefficient of variation; default 0.3 (tight, consistent)

    Returns
    -------
    scipy.stats.gamma
        gamma distribution for housekeeping expression
    """
    alpha = 1.0 / (cv ** 2)
    scale = mu / alpha
    return gamma(alpha, scale=scale)


def get_silence_gamma_prior(mu: float = 0.05, cv: float = 1.0) -> gamma:
    """
    Get gamma prior for silent gene expression.
    
    Silent genes have very low expression (near zero).
    
    Parameters
    ----------
    mu : float
        Mean expression level (should be small, e.g., 0.05)
    cv : float
        Coefficient of variation
        
    Returns
    -------
    scipy.stats.gamma
        gamma distribution for silent expression
        
    Notes
    -----
    Higher CV allows for more variability in background noise.
    """
    alpha = 1.0 / (cv ** 2)
    scale = mu / alpha
    return gamma(alpha, scale=scale)


def get_theta_gamma_prior(alpha: float = 2.0, rate: float = 1.0) -> gamma:
    """
    Get gamma prior for negative binomial dispersion parameter.
    
    Theta controls overdispersion in the NB model:
    - Large theta → low overdispersion (closer to Poisson)
    - Small theta → high overdispersion
    
    Parameters
    ----------
    alpha : float
        Shape parameter
    rate : float
        Rate parameter (inverse scale)
        
    Returns
    -------
    scipy.stats.gamma
        gamma distribution for theta
        
    Notes
    -----
    Typical values: alpha=2, rate=1 gives mean=2, variance=2.
    This produces moderate overdispersion typical of scRNA-seq.
    """
    return gamma(alpha, scale = 1/rate)

