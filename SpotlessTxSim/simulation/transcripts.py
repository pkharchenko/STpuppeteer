import numpy as np
import pandas as pd
from shapely.geometry import Point

def counts_to_transcript_df(counts, cell_ids=None, gene_ids=None, prefix="tr_"):
    """
    Convert a counts matrix into a transcript-level DataFrame.
    
    Parameters
    ----------
    counts : array-like
        (n_cells, n_genes) array-like (numpy or torch/gpu tensor).
    cell_ids : list or array-like, optional
        List of cell IDs of length n_cells. If None, uses np.arange.
    gene_ids : list or array-like, optional
        List of gene IDs of length n_genes. If None, uses np.arange.
    prefix : str, optional
        Prefix for transcript IDs.
        
    Returns
    -------
    pandas.DataFrame
        DataFrame with columns 'transcript_id', 'cell_id', 'feature_name'.
    """
    # If it's a torch tensor, move to cpu+numpy
    if "torch" in str(type(counts)):
        counts = counts.cpu().numpy()

    counts = np.asarray(counts)
    n_cells, n_genes = counts.shape

    if cell_ids is None:
        cell_ids = np.arange(n_cells)
    if gene_ids is None:
        gene_ids = np.arange(n_genes)

    cell_ids = np.asarray(cell_ids)
    gene_ids = np.asarray(gene_ids)

    # 1. Find indices where counts > 0
    cell_id_idx, gene_id_idx = np.nonzero(counts)
    # counts per (cell, gene) pair
    c_vals = counts[cell_id_idx, gene_id_idx]

    # 2. Expand each (cell, gene) row c_vals[i] times
    # total number of transcripts
    n_tr = int(c_vals.sum())
    if n_tr == 0:
        # nothing expressed
        return pd.DataFrame(columns=["transcript_id", "cell_id", "feature_name"])

    # For each pair index i, it will be repeated c_vals[i] times in the final list
    pair_idx = np.repeat(np.arange(len(c_vals)), c_vals)

    # Map pair indices back to cell & gene indices
    tr_cell_idx = cell_id_idx[pair_idx]
    tr_gene_idx = gene_id_idx[pair_idx]

    # 3. Build transcript IDs
    transcript_id = np.arange(n_tr)
    transcript_id_str = [f"{prefix}{i}" for i in transcript_id]

    # 4. Map to user-friendly cell/gene IDs
    tr_cell_id = cell_ids[tr_cell_idx]
    tr_gene_id = gene_ids[tr_gene_idx]

    df_tr = pd.DataFrame(
        {
            "transcript_id": transcript_id_str,
            "cell_id": tr_cell_id,
            "feature_name": tr_gene_id,
        }
    )

    return df_tr

def sample_points_in_polygon(poly, n_points, rng, batch_factor=2, min_batch=256):
    """
    Uniformly sample n_points inside a given polygon using rejection sampling.

    Parameters
    ----------
    poly : shapely.geometry.Polygon
        Polygon to sample within.
    n_points : int
        Number of points to sample.
    rng : np.random.Generator
        Random number generator.
    batch_factor : float, optional
        How aggressively to over-sample per loop.
    min_batch : int, optional
        Minimum number of proposals per iteration.
        
    Returns
    -------
    tuple
        (xs, ys) arrays of coordinates.
    """
    xs = []
    ys = []
    minx, miny, maxx, maxy = poly.bounds

    while len(xs) < n_points:
        remaining = n_points - len(xs)
        k = max(int(remaining * batch_factor), min_batch)

        x_props = rng.uniform(minx, maxx, size=k)
        y_props = rng.uniform(miny, maxy, size=k)

        # Vectorized containment check is not trivial with standard shapely
        # so we loop or use geopandas/vectorized ops if possible.
        # For simplicity/robustness matching the notebook logic:
        pts = [Point(x, y) for x, y in zip(x_props, y_props)]
        inside = [p for p in pts if poly.contains(p)]

        xs.extend([p.x for p in inside])
        ys.extend([p.y for p in inside])

    return np.array(xs[:n_points]), np.array(ys[:n_points])
