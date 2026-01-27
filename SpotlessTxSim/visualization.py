import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns

def get_umap(adata):
    """
    Perform total count normalization, log1p transformation, PCA,
    neighbor graph construction, and UMAP dimensionality reduction
    on an AnnData object.

    Parameters
    ----------
    adata : anndata.AnnData
        The annotated data matrix.

    Returns
    -------
    anndata.AnnData
        The annotated data matrix with 'X_pca', 'X_umap' and neighbor graph updated.
    """
    # Data is modified in-place, but we return it for convenience/chaining
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    
    # Basic standard pipeline
    # Note: notebook used defaults for normalization/log1p but specific params for neighbors
    sc.tl.pca(adata)
    sc.pp.neighbors(adata, n_neighbors=20, n_pcs=30)
    sc.tl.umap(adata)
    
    return adata

def plot_umap(adata, color=None, title=None, ax=None, **kwargs):
    """
    Wrapper for scanpy.pl.umap.

    Parameters
    ----------
    adata : anndata.AnnData
        Annotated data matrix.
    color : str or list of str, optional
        Keys for annotations of observations/cells or variables/genes.
    title : str, optional
        Title for the plot.
    ax : matplotlib.axes.Axes, optional
        A matplotlib axes object to plot onto.
    **kwargs
        Additional arguments passed to sc.pl.umap.
    """
    sc.pl.umap(adata, color=color, title=title, ax=ax, **kwargs)

def calculate_reassignment_percentage(cells_df, initial_col, final_col):
    """
    Calculates the percentage of cells that have different values in initial and final columns.

    Parameters
    ----------
    cells_df : pandas.DataFrame
        DataFrame containing cell annotations.
    initial_col : str
        Column name for initial assignment.
    final_col : str
        Column name for final assignment.

    Returns
    -------
    float
        Percentage of mismatched assignments (0-100).
    """
    # Ensure they are comparable types (strings usually safest for categorical)
    init_vals = cells_df[initial_col].astype(str)
    final_vals = cells_df[final_col].astype(str)
    
    mismatch = init_vals != final_vals
    pct = mismatch.sum() / len(mismatch) * 100.0
    return pct

def plot_cell_type_counts_over_time(ct_counts_over_time, ax=None):
    """
    Plots the number of cells per cell type over iterations.

    Parameters
    ----------
    ct_counts_over_time : pandas.DataFrame
        DataFrame where rows are iterations and columns are cell types, values are counts.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Convert to long format for seaborn if needed, or just plot wide
    # ct_counts_over_time should have an 'iter' column or index
    
    # If index is just range, use it as x
    if 'iter' not in ct_counts_over_time.columns:
        ct_counts_over_time = ct_counts_over_time.reset_index(names='iter')
        
    long_df = pd.melt(ct_counts_over_time, id_vars=['iter'], var_name='celltype', value_name='count')
    
    sns.lineplot(data=long_df, x='iter', y='count', hue='celltype', ax=ax)
    ax.set_title("Cell type number over iteration")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Count")
