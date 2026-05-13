"""
Legacy gene model — archived, not used by the current program-based pipeline.

The functions here implement the old per-gene marker/housekeeping/silence
negative-binomial model that preceded the LMC (Linear Model of
Coregionalization) approach.  They are preserved for reference and backward
compatibility only.

Usage
-----
>>> from STpuppeteer.simulation._legacy import (
...     generate_gene_parameters,
...     sample_nb_counts,
...     get_marker_gamma_prior,
... )
"""

from .gene_model import generate_gene_parameters, sample_nb_counts
from .priors import (
    get_gamma_prior,
    get_marker_gamma_prior,
    get_hk_gamma_prior,
    get_silence_gamma_prior,
    get_theta_gamma_prior,
)

__all__ = [
    "generate_gene_parameters",
    "sample_nb_counts",
    "get_gamma_prior",
    "get_marker_gamma_prior",
    "get_hk_gamma_prior",
    "get_silence_gamma_prior",
    "get_theta_gamma_prior",
]
