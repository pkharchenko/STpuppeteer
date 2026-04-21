"""
Gene parameter generation for spatial transcriptomics simulation.

This module handles sampling of gene-level parameters (mu, theta) from
prior distributions, with appropriate handling of marker genes, housekeeping
genes, and silenced genes.
"""

from __future__ import annotations
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from .priors import (
    get_marker_gamma_prior,
    get_hk_gamma_prior,
    get_silence_gamma_prior,
    get_theta_gamma_prior
)

__all__ = [
    "generate_gene_parameters",
    "sample_nb_counts",
    "fit_gene_parameters_from_counts",
]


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
    """
    Generate gene-level parameters for negative binomial expression model.

    For each celltype, samples:
    - theta: dispersion parameter (from gamma prior) for all genes
    - mu: mean expression (from gamma prior), with different priors for:
      * Marker genes for this celltype (high, celltype-specific)
      * Housekeeping genes (intermediate, consistent across celltypes)
      * Silent genes (low, near-zero background)

    Parameters
    ----------
    n_genes : int
        Total number of genes
    n_markers : dict
        Number of marker genes per celltype, e.g., {"ct_0": 50, "ct_1": 40}
    marker_mu : float
        Mean expression for marker genes
    marker_cv : float
        Coefficient of variation for marker genes
    hk_mu : float
        Mean expression for housekeeping genes (intermediate level)
    hk_cv : float
        Coefficient of variation for housekeeping genes (low, for consistency)
    silence_mu : float
        Mean expression for silent genes
    silence_cv : float
        Coefficient of variation for silent genes
    theta_alpha : float
        Shape parameter for theta prior
    theta_rate : float
        Rate parameter for theta prior
    feature_name_col : str
        Column name for gene identifiers
    gene_type_col : str
        Column name for gene type labels
        
    Returns
    -------
    pd.DataFrame
        Gene parameter table with columns:
        - feature_name: gene identifier (e.g., "ct_0_mkr_5", "hk_12")
        - gene_type: gene category (e.g., "ct_0_mkr", "hk")
        - {celltype}_mu: mean expression for each celltype
        - {celltype}_theta: dispersion for each celltype
        
    Raises
    ------
    ValueError
        If sum of n_markers exceeds n_genes
        
    Examples
    --------
    >>> n_markers = {"ct_0": 50, "ct_1": 40}
    >>> gpar = generate_gene_parameters(200, n_markers)
    >>> gpar.shape
    (200, 6)  # feature_name, gene_type, ct_0_mu, ct_0_theta, ct_1_mu, ct_1_theta
    """
    
    rng = np.random.default_rng(seed)
                                
    # Validate inputs
    total_markers = sum(n_markers.values())
    if total_markers > n_genes:
        raise ValueError(
            f"Sum of marker genes ({total_markers}) exceeds "
            f"total genes ({n_genes})"
        )
    
    n_housekeeping = n_genes - total_markers
    
    # Build prior distributions
    mu_marker_prior  = get_marker_gamma_prior(marker_mu, marker_cv)
    mu_hk_prior      = get_hk_gamma_prior(hk_mu, hk_cv)
    mu_silence_prior = get_silence_gamma_prior(silence_mu, silence_cv)
    theta_prior      = get_theta_gamma_prior(theta_alpha, theta_rate)

    # Generate feature names
    feature_names = _generate_feature_names(n_markers, n_housekeeping)
    gene_types = _infer_gene_types(feature_names)

    # Initialize dataframe
    gpar_df = pd.DataFrame({
        feature_name_col: feature_names,
        gene_type_col: gene_types
    })

    is_hk = gpar_df[gene_type_col] == "hk"
    n_hk  = int(is_hk.sum())

    celltypes = list(n_markers.keys())

    # Sample parameters for each celltype
    for ct in celltypes:
        # Theta: same prior for all genes
        gpar_df[f"{ct}_theta"] = theta_prior.rvs((n_genes,), random_state=rng)

        # Mu: silence prior as baseline for all genes
        gpar_df[f"{ct}_mu"] = mu_silence_prior.rvs((n_genes,), random_state=rng)

        # Housekeeping: intermediate, consistent level (shared across all celltypes)
        if n_hk > 0:
            gpar_df.loc[is_hk, f"{ct}_mu"] = mu_hk_prior.rvs((n_hk,), random_state=rng)

        # Marker genes for this celltype: high, celltype-specific expression
        is_mkr = gpar_df[gene_type_col] == f"{ct}_mkr"
        n_mkr  = int(is_mkr.sum())
        if n_mkr > 0:
            gpar_df.loc[is_mkr, f"{ct}_mu"] = mu_marker_prior.rvs((n_mkr,), random_state=rng)

    return gpar_df


def _generate_feature_names(
    n_markers: Dict[str, int],
    n_housekeeping: int
) -> List[str]:
    """
    Generate feature names for genes.
    
    Marker genes: "{celltype}_mkr_{index}"
    Housekeeping genes: "hk_{index}"
    
    Parameters
    ----------
    n_markers : dict
        Number of marker genes per celltype
    n_housekeeping : int
        Number of housekeeping genes
        
    Returns
    -------
    list of str
        Feature names in order: all markers, then housekeeping
    """
    names = []
    
    # Marker genes
    for ct, n in n_markers.items():
        for j in range(n):
            names.append(f"{ct}_mkr_{j}")
    
    # Housekeeping genes
    for j in range(n_housekeeping):
        names.append(f"hk_{j}")
    
    return names


def _infer_gene_types(feature_names: List[str]) -> List[str]:
    """
    Infer gene type from feature name.
    
    Examples:
    - "ct_0_mkr_7" -> "ct_0_mkr"
    - "hk_3" -> "hk"
    
    Parameters
    ----------
    feature_names : list of str
        Gene identifiers
        
    Returns
    -------
    list of str
        Gene type labels
    """
    gene_types = []
    
    for name in feature_names:
        parts = name.split("_")

        if parts[0] == "hk":
            # Housekeeping gene: "hk_X" -> "hk"
            gene_type = "hk"
        elif "mkr" in parts:
            # Marker gene: "ct_0_mkr_7" -> "ct_0_mkr"
            mkr_idx = parts.index("mkr")
            gene_type = "_".join(parts[:mkr_idx + 1])
        else:
            # Fallback: remove last component
            gene_type = "_".join(parts[:-1]) if len(parts) > 1 else parts[0]

        gene_types.append(gene_type)
    
    return gene_types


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
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Sample transcript counts from negative binomial distribution.
    
    Uses a two-stage sampling process:
    1. Sample lambda ~ Gamma(shape=theta, scale=mu/theta)
    2. Sample counts ~ Poisson(lambda)
    
    This is equivalent to NB(mu, theta).
    
    Parameters
    ----------
    gpar_df : pd.DataFrame
        Gene parameter table with {ct}_mu and {ct}_theta columns
    cell_gdf : pd.DataFrame
        Cell table with celltype and scale columns
    celltype_col : str
        Column name for celltype in cell_gdf
    scale_col : str
        Column name for size factor in cell_gdf
    mu_suffix : str
        Suffix for mean columns in gpar_df
    theta_suffix : str
        Suffix for theta columns in gpar_df
    celltypes : list of str, optional
        Ordered list of celltypes. If None, inferred from gpar_df columns
    dtype : numpy dtype
        Data type for count array
    seed : int, optional
        Random seed
        
    Returns
    -------
    ndarray
        Count matrix of shape (n_cells, n_genes)
        
    Notes
    -----
    The scale factor accounts for cell size variation within each celltype.
    """
    rng = np.random.default_rng(seed)
    
    # Infer celltypes if not provided
    if celltypes is None:
        mu_cols = [c for c in gpar_df.columns if c.endswith(mu_suffix)]
        celltypes = [c.replace(mu_suffix, "") for c in mu_cols]
    
    # Encode celltypes to indices
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    le.fit(celltypes)
    ct_idx = le.transform(cell_gdf[celltype_col].astype(str))
    
    # Extract parameters
    mu = gpar_df[[f"{ct}{mu_suffix}" for ct in celltypes]].to_numpy(float)      # (G, K)
    theta = gpar_df[[f"{ct}{theta_suffix}" for ct in celltypes]].to_numpy(float)  # (G, K)
    scale = cell_gdf[scale_col].to_numpy(float)  # (C,)
    
    # Broadcast to (C, G)
    mu_cg = mu[:, ct_idx].T * scale[:, None]
    theta_cg = theta[:, ct_idx].T
    
    # Two-stage sampling
    lam = rng.gamma(shape=theta_cg, scale=mu_cg / theta_cg)
    counts = rng.poisson(lam).astype(dtype, copy=False)

    if total_counts is not None:
        scale_factor = total_counts / np.sum(counts)
        counts = np.round(scale_factor * counts).astype(dtype, copy=False)

    return counts


def fit_gene_parameters_from_counts(
    count_matrix: np.ndarray,
    cell_types: np.ndarray,
    gene_names: Optional[List[str]] = None,
    min_theta: float = 0.1,
    max_theta: float = 1000.0,
) -> pd.DataFrame:
    """
    Estimate NB gene parameters (mu, theta) from empirical count data.

    Uses method-of-moments estimation per gene per celltype:
    - mu  = mean expression across cells of that type
    - theta = mu² / (var - mu) when overdispersed, else max_theta (Poisson limit)

    Returns a DataFrame in the same format as ``generate_gene_parameters()``,
    so it is a drop-in replacement for fitting from real scRNA-seq data.

    Parameters
    ----------
    count_matrix : ndarray of shape (n_cells, n_genes)
        Raw count matrix.
    cell_types : array-like of shape (n_cells,)
        Cell type label per cell.
    gene_names : list of str, optional
        Gene identifiers. If None, names are auto-generated as ``gene_0``,
        ``gene_1``, ...
    min_theta : float
        Lower bound for theta (prevents numerical instability at near-Poisson
        genes with very small variance). Default 0.1.
    max_theta : float
        Upper bound used when variance ≤ mean (Poisson or underdispersed
        genes). Default 1000.0.

    Returns
    -------
    pd.DataFrame
        Gene parameter table with columns:
        - ``feature_name``: gene identifier
        - ``gene_type``: ``"external"`` for all genes
        - ``{ct}_mu``, ``{ct}_theta``: parameters for each celltype

    Examples
    --------
    >>> gpar = fit_gene_parameters_from_counts(counts, labels, gene_names=genes)
    >>> sim.gpar_df = gpar          # or use sim.fit_gene_parameters_from_counts()
    >>> sim.simulate_counts()
    """
    count_matrix = np.asarray(count_matrix, dtype=float)
    n_genes = count_matrix.shape[1]
    cell_types = np.asarray(cell_types)
    unique_cts = sorted(set(cell_types))

    if gene_names is None:
        gene_names = [f"gene_{i}" for i in range(n_genes)]

    gpar_df = pd.DataFrame({
        "feature_name": gene_names,
        "gene_type": ["external"] * n_genes,
    })

    for ct in unique_cts:
        # Simple method of moments
        ct_counts = count_matrix[cell_types == ct]
        mu  = ct_counts.mean(axis=0)                       # (n_genes,)
        var = ct_counts.var(axis=0)                        # (n_genes,)

        # Clip the edge case for NB distribution
        overdispersed = var > mu + 1e-8
        theta = np.where(
            overdispersed,
            np.clip(mu ** 2 / np.maximum(var - mu, 1e-8), min_theta, max_theta),
            max_theta,
        )

        gpar_df[f"{ct}_mu"]    = np.maximum(mu, 1e-6)
        gpar_df[f"{ct}_theta"] = theta

    return gpar_df
