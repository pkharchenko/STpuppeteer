"""
Gene parameter generation for spatial transcriptomics simulation.

This module implements the program-based (Linear Model of Coregionalization)
count sampler.  The legacy per-gene NB marker/HK/silence model has been
archived in :mod:`STpuppeteer.simulation._legacy`.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .config import _MU_FLOOR

__all__ = [
    "fit_gene_parameters_from_counts",
    "sample_counts_program_model",
    "build_program_gpar_df",
    "build_loading_matrix",
    "phi_of_mu",
]


def phi_of_mu(
    mu_star: np.ndarray,
    overdispersion_cv: float,
    overdispersion_exponent: float,
) -> np.ndarray:
    """Compute the overdispersion CV as a function of mean expression.

    Implements the power-law mean–dispersion relationship::

        phi(mu*) = overdispersion_cv * mu* ** (-overdispersion_exponent)

    Parameters
    ----------
    mu_star : ndarray
        Mean expression values.  Must be strictly positive (apply
        ``np.maximum(mu_star, _MU_FLOOR)`` before calling).
    overdispersion_cv : float
        φ₀: overdispersion CV at unit mean expression (mu* = 1).
        Higher = noisier data overall.
    overdispersion_exponent : float
        α: controls how rapidly noise decreases as expression rises.
        0 = constant CV; typical values 0.2–0.5.

    Returns
    -------
    ndarray
        Overdispersion CV values, same shape as ``mu_star``.

    Examples
    --------
    >>> phi_of_mu(np.array([1.0]), 0.5, 0.3)
    array([0.5])
    >>> phi_of_mu(np.array([100.0, 10.0, 1.0, 0.1]), 0.5, 0.3)
    array([0.12589..., 0.25119..., 0.5    , 0.99763...])
    """
    mu_star = np.asarray(mu_star, dtype=float)
    return overdispersion_cv * np.power(mu_star, -overdispersion_exponent)


def build_loading_matrix(
    programs: list,
    gene_names: List[str],
) -> np.ndarray:
    """Build the dense loading matrix W of shape (n_genes, n_programs).

    Each ``ProgramSpec`` contributes one column.  Loadings may be specified
    as a dict ``{gene_name_or_index: value}`` or as a 1-D ndarray aligned
    with ``gene_names``.

    Parameters
    ----------
    programs : list of ProgramSpec
        Program specifications with ``loading`` dict or array.
    gene_names : list of str
        Ordered gene name list (defines row order of W).

    Returns
    -------
    ndarray of shape (G, D)
        Loading matrix where W[g, d] is the loading of gene g on program d.
    """
    G = len(gene_names)
    D = len(programs)
    gene_idx: Dict[str, int] = {name: i for i, name in enumerate(gene_names)}
    W = np.zeros((G, D), dtype=float)

    for d, prog in enumerate(programs):
        loading = prog.loading
        if isinstance(loading, np.ndarray):
            n_load = min(len(loading), G)
            W[:n_load, d] = loading[:n_load]
        elif isinstance(loading, dict):
            for gene_id, val in loading.items():
                if isinstance(gene_id, int):
                    if 0 <= gene_id < G:
                        W[gene_id, d] = float(val)
                else:
                    idx = gene_idx.get(gene_id)
                    if idx is not None:
                        W[idx, d] = float(val)
    return W


def sample_counts_program_model(
    cell_gdf: pd.DataFrame,
    config,  # SimulationConfig — avoid circular import with string hint
    rng: np.random.Generator,
    celltype_col: str = "celltype",
    scale_col: str = "scale",
    mu_floor: float = _MU_FLOOR,
    dtype=np.int32,
) -> np.ndarray:
    """Sample transcript counts using the 5-step program-based generative model.

    Implements §2.1 of PROGRAM_MODEL_SPEC.md:

    (i)   z_c  = mu_k + eta_c,  eta_c ~ N(0, diag(sigma^2_{d,k}))
    (ii)  mu*_{c,g} = max(mu_0 + W @ z_c, epsilon)
    (iii) phi_{c,g} = phi_0 * (mu*_{c,g})^(-alpha)
    (iv)  lambda_{c,g} ~ Gamma(shape=1/phi^2, scale=mu* * phi^2)
    (v)   Y_{c,g} ~ Poisson(s_c * lambda_{c,g})

    Parameters
    ----------
    cell_gdf : pd.DataFrame
        Per-cell table with at least ``celltype_col`` and ``scale_col`` columns.
    config : SimulationConfig
        Must have valid ``programs``, ``gene_names``, ``cell_type_specs``,
        ``expression_baseline``, ``overdispersion_cv``,
        ``overdispersion_exponent``, ``overdispersion_jitter``.
    rng : np.random.Generator
        NumPy random generator (use ``np.random.default_rng(seed)``).
    celltype_col : str
        Column name for cell type labels in ``cell_gdf``.
    scale_col : str
        Column name for size factors in ``cell_gdf``.
    mu_floor : float
        Floor applied to mu* before Gamma sampling.  Defaults to _MU_FLOOR.
    dtype : numpy dtype
        Data type for the returned count matrix.

    Returns
    -------
    ndarray of shape (n_cells, n_genes)
        Integer count matrix.
    """
    programs = config.programs
    gene_names = config.resolve_gene_names()

    n_cells = len(cell_gdf)
    G = len(gene_names)
    D = len(programs)

    if G == 0 or D == 0:
        return np.zeros((n_cells, G), dtype=dtype)

    prog_to_idx: Dict[str, int] = {p.name: i for i, p in enumerate(programs)}

    # Build loading matrix W (G × D) from ProgramSpec.loading
    W = build_loading_matrix(programs, gene_names)

    celltypes = cell_gdf[celltype_col].to_numpy()
    size_factors = cell_gdf[scale_col].to_numpy(dtype=float)

    if np.any(size_factors <= 0):
        raise ValueError("All size factors (scale) must be positive.")

    counts = np.zeros((n_cells, G), dtype=dtype)

    for ct_name in np.unique(celltypes):
        ct_mask = celltypes == ct_name
        ct_indices = np.where(ct_mask)[0]
        n_ct = len(ct_indices)
        s_ct = size_factors[ct_indices]  # (n_ct,)

        ct_spec = config.cell_type_specs.get(ct_name, None)
        mu_k = np.zeros(D, dtype=float)
        sigma_k = np.zeros(D, dtype=float)

        if ct_spec is not None:
            for prog_name, activation in ct_spec.program_activations.items():
                if prog_name in prog_to_idx:
                    d_idx = prog_to_idx[prog_name]
                    mu_k[d_idx] = activation
                    sigma_k[d_idx] = ct_spec.get_noise_for_program(prog_name)

        # Step (i): z_c = mu_k + eta_c  (n_ct × D)
        if np.any(sigma_k > 0):
            eta = rng.normal(loc=0.0, scale=sigma_k[None, :], size=(n_ct, D))
        else:
            eta = np.zeros((n_ct, D), dtype=float)
        z_c = mu_k[None, :] + eta  # (n_ct, D)

        # Step (ii): mu*_{c,g} = max(mu_0 + W @ z_c.T, epsilon)
        mu_star = config.expression_baseline + z_c @ W.T  # (n_ct, G)
        np.maximum(mu_star, mu_floor, out=mu_star)

        # Step (iii): phi_{c,g} with optional multiplicative jitter
        phi = phi_of_mu(
            mu_star,
            config.overdispersion_cv,
            config.overdispersion_exponent,
        )  # (n_ct, G)
        if config.overdispersion_jitter > 0:
            jitter = rng.lognormal(
                mean=0.0, sigma=config.overdispersion_jitter, size=phi.shape
            )
            phi = np.maximum(phi * jitter, 1e-4)

        # Step (iv): lambda ~ Gamma(shape=1/phi^2, scale=mu* * phi^2)
        shape = 1.0 / (phi ** 2)
        scale = mu_star * (phi ** 2)
        lam = rng.gamma(shape=shape, scale=scale)  # (n_ct, G)

        # Step (v): Y ~ Poisson(s_c * lambda)
        lam_scaled = lam * s_ct[:, None]  # (n_ct, G)
        y = rng.poisson(lam_scaled).astype(dtype, copy=False)

        counts[ct_indices] = y

    return counts


def build_program_gpar_df(config, mu_floor: float = _MU_FLOOR) -> pd.DataFrame:
    """Build a gene-parameter summary DataFrame for the program-based (LMC) model.

    Returns one row per gene with expected expression statistics computed from
    the program loading matrix and the per-cell-type mean activations (``mu_k``).
    This is analogous to the ``gpar_df`` produced by :func:`generate_gene_parameters`
    for the legacy NB model.

    Columns
    -------
    feature_name : str
        Gene identifier.
    primary_program : str
        Name of the program with the largest absolute loading (``"none"`` for
        silent genes).
    primary_loading : float
        Loading value onto the primary program.
    program_score : float
        L2 norm of the full loading vector — overall expressivity across programs.
    deviation_score : float
        ``|primary_loading| / program_score`` — how concentrated this gene is
        on its primary program.  1.0 = single-program gene; lower = distributed.
    loading_z_score : float
        Z-score of the primary loading relative to all non-zero loadings in that
        program.  Measures relative strength within the program.
    loading_{program_name} : float
        One column per declared program showing the raw loading coefficient.
    {ct}_activation_weight : float
        Expected contribution of the programs to this gene in cell type *ct*:
        ``W[g, :] @ mu_k``.  Positive = cell type up-regulates the gene.
    {ct}_z_score : float
        Expected activation of the *primary* program dimension in cell type *ct*
        (``mu_k[primary_program_dim]``).  Summarises the program-level signal.
    {ct}_mu : float
        Expected mean expression for this gene in cell type *ct*:
        ``max(mu_0 + W[g, :] @ mu_k, mu_floor)``.
    {ct}_phi : float
        Expected dispersion at the mean expression:
        ``phi_0 * mu^(-alpha)``.

    Parameters
    ----------
    config : SimulationConfig
        Must have ``legacy_gene_model=False`` with valid ``programs``, ``genes``,
        and ``cell_type_specs``.

    Returns
    -------
    pd.DataFrame
        Gene parameter table with the columns described above.
    """
    programs = config.programs
    gene_names = config.resolve_gene_names()
    G = len(gene_names)
    D = len(programs)

    if G == 0:
        return pd.DataFrame(columns=["feature_name", "primary_program"])

    prog_to_idx: Dict[str, int] = {p.name: i for i, p in enumerate(programs)}
    prog_names = [p.name for p in programs]

    # Build loading matrix W (G × D) from ProgramSpec.loading
    W = build_loading_matrix(programs, gene_names)

    # Primary program: index with highest |loading| per gene
    abs_W = np.abs(W)
    primary_prog_idx = np.argmax(abs_W, axis=1)  # (G,)
    has_any_loading = abs_W.max(axis=1) > 0
    primary_prog_names = [
        prog_names[primary_prog_idx[g]] if has_any_loading[g] else "none"
        for g in range(G)
    ]
    primary_loadings = W[np.arange(G), primary_prog_idx]
    primary_loadings = np.where(has_any_loading, primary_loadings, 0.0)

    # Program score: L2 norm of loading vector
    program_scores = np.linalg.norm(W, axis=1)  # (G,)

    # Deviation score: concentration on primary program
    deviation_scores = np.where(
        program_scores > 0,
        np.abs(primary_loadings) / (program_scores + 1e-12),
        0.0,
    )

    # Loading z-score: within each program's non-zero loadings
    loading_z_scores = np.zeros(G, dtype=float)
    for d in range(D):
        col = W[:, d]
        nonzero = col != 0
        primary_of_this_prog = (primary_prog_idx == d) & has_any_loading
        genes_to_score = primary_of_this_prog & nonzero
        n_nz = nonzero.sum()
        if n_nz > 1 and genes_to_score.any():
            mean_l = col[nonzero].mean()
            std_l = col[nonzero].std()
            if std_l > 1e-12:
                loading_z_scores[genes_to_score] = (col[genes_to_score] - mean_l) / std_l

    # Assemble base rows
    rows: Dict[str, Any] = {
        "feature_name": gene_names,
        "primary_program": primary_prog_names,
        "primary_loading": primary_loadings,
        "program_score": program_scores,
        "deviation_score": deviation_scores,
        "loading_z_score": loading_z_scores,
    }

    # One loading column per declared program
    for d, pn in enumerate(prog_names):
        rows[f"loading_{pn}"] = W[:, d]

    # Per-cell-type expected statistics
    for ct_name, ct_spec in config.cell_type_specs.items():
        mu_k = np.zeros(D, dtype=float)
        for pn, activation in ct_spec.program_activations.items():
            if pn in prog_to_idx:
                mu_k[prog_to_idx[pn]] = activation

        activation_weight = W @ mu_k  # (G,)
        expected_mu = np.maximum(
            config.expression_baseline + activation_weight, mu_floor
        )
        expected_phi = phi_of_mu(
            expected_mu,
            config.overdispersion_cv,
            config.overdispersion_exponent,
        )

        rows[f"{ct_name}_activation_weight"] = activation_weight
        rows[f"{ct_name}_z_score"] = mu_k[primary_prog_idx]
        rows[f"{ct_name}_mu"] = expected_mu
        rows[f"{ct_name}_phi"] = expected_phi

    return pd.DataFrame(rows)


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
