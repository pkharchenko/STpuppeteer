"""
Legacy per-gene NB expression model — archived.

This module implements the old marker/housekeeping/silence approach where
each gene was assigned a fixed mean (mu) and dispersion (theta) drawn from
gene-type-specific Gamma priors.  It was superseded by the program-based
LMC model in :mod:`STpuppeteer.simulation.gene_params`.

Key differences from the current model
---------------------------------------
- **No gene programs**: expression levels are sampled independently per gene
  per cell type; there is no shared latent structure.
- **Requires ``gpar_df``**: a DataFrame with ``{ct}_mu`` and ``{ct}_theta``
  columns, produced by :func:`generate_gene_parameters`.
- **Fixed gene types**: each gene is a *marker* (for exactly one cell type),
  a *housekeeping* gene, or *silent*.

These functions are preserved for reference and for comparing against the
new program-based model.
"""

from __future__ import annotations
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .priors import (
    get_marker_gamma_prior,
    get_hk_gamma_prior,
    get_silence_gamma_prior,
    get_theta_gamma_prior,
)


def generate_gene_parameters(
    n_genes: int,
    n_markers: Dict[str, int],
    marker_mu: float = 0.75,
    marker_cv: float = 0.6,
    hk_mu: float = 0.2,
    hk_cv: float = 0.3,
    silence_mu: float = 0.05,
    silence_cv: float = 1.0,
    theta_alpha: float = 2.0,
    theta_rate: float = 1.0,
    feature_name_col: str = "feature_name",
    gene_type_col: str = "gene_type",
    seed: Optional[int] = 42,
) -> pd.DataFrame:
    """Generate gene-level parameters for the legacy negative-binomial model.

    For each cell type, samples:
    - ``theta``: dispersion parameter (from a shared Gamma prior) for all genes.
    - ``mu``: mean expression sampled from gene-type-specific Gamma priors:

      * **Marker genes** — high, cell-type-specific expression.
      * **Housekeeping genes** — intermediate, shared across all cell types.
      * **Silent genes** — near-zero background.

    Parameters
    ----------
    n_genes : int
        Total number of genes.
    n_markers : dict
        Number of marker genes per cell type, e.g. ``{"ct_0": 50, "ct_1": 40}``.
    marker_mu : float
        Mean expression for marker genes.
    marker_cv : float
        CV for marker gene expression.
    hk_mu : float
        Mean expression for housekeeping genes.
    hk_cv : float
        CV for housekeeping gene expression (low = tight consistency).
    silence_mu : float
        Mean expression for silent genes (near-zero).
    silence_cv : float
        CV for silent gene expression.
    theta_alpha : float
        Shape parameter for the Gamma prior on theta.
    theta_rate : float
        Rate parameter for the Gamma prior on theta.
    feature_name_col : str
        Column name for gene identifiers in the output DataFrame.
    gene_type_col : str
        Column name for gene type labels in the output DataFrame.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Gene-parameter table with columns:

        - ``feature_name``: gene identifier (e.g. ``"ct_0_mkr_5"``, ``"hk_12"``).
        - ``gene_type``: gene category (e.g. ``"ct_0_mkr"``, ``"hk"``).
        - ``{ct}_mu``: mean expression per cell type.
        - ``{ct}_theta``: dispersion per cell type.

    Raises
    ------
    ValueError
        If the sum of marker counts exceeds ``n_genes``.
    """
    rng = np.random.default_rng(seed)

    total_markers = sum(n_markers.values())
    if total_markers > n_genes:
        raise ValueError(
            f"Sum of marker genes ({total_markers}) exceeds total genes ({n_genes})"
        )

    n_housekeeping = n_genes - total_markers

    mu_marker_prior  = get_marker_gamma_prior(marker_mu, marker_cv)
    mu_hk_prior      = get_hk_gamma_prior(hk_mu, hk_cv)
    mu_silence_prior = get_silence_gamma_prior(silence_mu, silence_cv)
    theta_prior      = get_theta_gamma_prior(theta_alpha, theta_rate)

    feature_names = _generate_feature_names(n_markers, n_housekeeping)
    gene_types = _infer_gene_types(feature_names)

    gpar_df = pd.DataFrame({
        feature_name_col: feature_names,
        gene_type_col: gene_types,
    })

    is_hk = gpar_df[gene_type_col] == "hk"
    n_hk  = int(is_hk.sum())
    celltypes = list(n_markers.keys())

    for ct in celltypes:
        gpar_df[f"{ct}_theta"] = theta_prior.rvs((n_genes,), random_state=rng)
        gpar_df[f"{ct}_mu"]    = mu_silence_prior.rvs((n_genes,), random_state=rng)

        if n_hk > 0:
            gpar_df.loc[is_hk, f"{ct}_mu"] = mu_hk_prior.rvs((n_hk,), random_state=rng)

        is_mkr = gpar_df[gene_type_col] == f"{ct}_mkr"
        n_mkr  = int(is_mkr.sum())
        if n_mkr > 0:
            gpar_df.loc[is_mkr, f"{ct}_mu"] = mu_marker_prior.rvs((n_mkr,), random_state=rng)

    return gpar_df


def sample_nb_counts(
    gpar_df: pd.DataFrame,
    cell_gdf: pd.DataFrame,
    celltype_col: str = "celltype",
    scale_col: str = "scale",
    mu_suffix: str = "_mu",
    theta_suffix: str = "_theta",
    celltypes: Optional[List[str]] = None,
    total_counts: Optional[int] = None,
    dtype=np.int32,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Sample transcript counts from the legacy NB model.

    Uses a two-stage Gamma–Poisson sampling process:

    1. ``lambda ~ Gamma(shape=theta, scale=mu/theta)``
    2. ``counts ~ Poisson(lambda)``

    This is equivalent to ``NB(mu, theta)``.

    Parameters
    ----------
    gpar_df : pd.DataFrame
        Gene-parameter table from :func:`generate_gene_parameters` with
        ``{ct}_mu`` and ``{ct}_theta`` columns.
    cell_gdf : pd.DataFrame
        Per-cell table with cell-type and size-factor columns.
    celltype_col : str
        Column name for cell type labels.
    scale_col : str
        Column name for size factors.
    mu_suffix : str
        Suffix identifying mean columns in ``gpar_df``.
    theta_suffix : str
        Suffix identifying dispersion columns in ``gpar_df``.
    celltypes : list of str, optional
        Ordered cell-type list. Inferred from ``gpar_df`` columns if None.
    total_counts : int, optional
        If set, rescales the count matrix to this total.
    dtype : numpy dtype
        Data type for the returned count matrix.
    seed : int, optional
        Random seed.

    Returns
    -------
    ndarray of shape (n_cells, n_genes)
        Integer count matrix.
    """
    from sklearn.preprocessing import LabelEncoder

    rng = np.random.default_rng(seed)

    if celltypes is None:
        mu_cols = [c for c in gpar_df.columns if c.endswith(mu_suffix)]
        celltypes = [c.replace(mu_suffix, "") for c in mu_cols]

    le = LabelEncoder()
    le.fit(celltypes)
    ct_idx = le.transform(cell_gdf[celltype_col].astype(str))

    mu    = gpar_df[[f"{ct}{mu_suffix}"    for ct in celltypes]].to_numpy(float)
    theta = gpar_df[[f"{ct}{theta_suffix}" for ct in celltypes]].to_numpy(float)
    scale = cell_gdf[scale_col].to_numpy(float)

    mu_cg    = mu[:, ct_idx].T * scale[:, None]
    theta_cg = theta[:, ct_idx].T

    lam    = rng.gamma(shape=theta_cg, scale=mu_cg / theta_cg)
    counts = rng.poisson(lam).astype(dtype, copy=False)

    if total_counts is not None:
        scale_factor = total_counts / np.sum(counts)
        counts = np.round(scale_factor * counts).astype(dtype, copy=False)

    return counts


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _generate_feature_names(
    n_markers: Dict[str, int],
    n_housekeeping: int,
) -> List[str]:
    """Generate gene names: ``{ct}_mkr_{i}`` for markers, ``hk_{i}`` for HK."""
    names: List[str] = []
    for ct, n in n_markers.items():
        for j in range(n):
            names.append(f"{ct}_mkr_{j}")
    for j in range(n_housekeeping):
        names.append(f"hk_{j}")
    return names


def _infer_gene_types(feature_names: List[str]) -> List[str]:
    """Infer gene type label from feature name.

    Examples::

        "ct_0_mkr_7" -> "ct_0_mkr"
        "hk_3"       -> "hk"
    """
    gene_types: List[str] = []
    for name in feature_names:
        parts = name.split("_")
        if parts[0] == "hk":
            gene_type = "hk"
        elif "mkr" in parts:
            mkr_idx   = parts.index("mkr")
            gene_type = "_".join(parts[: mkr_idx + 1])
        else:
            gene_type = "_".join(parts[:-1]) if len(parts) > 1 else parts[0]
        gene_types.append(gene_type)
    return gene_types
