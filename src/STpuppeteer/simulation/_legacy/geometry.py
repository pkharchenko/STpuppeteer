"""
Geometric operations for spatial simulation.

This module handles polygon connectivity, neighbor finding, and spatial
relationship computations.


Complete Archival purpose: #TODO: Is this script still used? Should we delete it? 
"""

from __future__ import annotations
from typing import List, Tuple, Optional
import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import warnings


def find_polygon_neighbors(
    polygons: List[Polygon],
    radius: float,
    return_sparse: bool = False
) -> Tuple[List[int], List[int]] | coo_matrix:
    """
    Find neighboring polygons within a given radius.
    
    Uses spatial indexing (STRtree) for efficient proximity queries,
    then validates with exact distance computation.
    
    Parameters
    ----------
    polygons : list of Polygon
        List of shapely Polygon objects
    radius : float
        Maximum distance for two polygons to be considered neighbors
    return_sparse : bool, optional
        If True, return a sparse adjacency matrix instead of edge lists
        
    Returns
    -------
    rows, cols : list of int (if return_sparse=False)
        Lists of indices forming an edge list (i, j) where i < j
    adjacency : coo_matrix (if return_sparse=True)
        Symmetric sparse adjacency matrix
        
    Notes
    -----
    The returned edge list is upper-triangular (i < j) to avoid duplicates.
    The sparse matrix is symmetric (A + A.T).
    """
    tree = STRtree(polygons)
    n = len(polygons)
    
    rows = []
    cols = []
    
    for i, geom in enumerate(polygons):
        # Query spatial index with buffered bounding box
        candidate_idx = tree.query(geom.buffer(radius))
        
        for j in candidate_idx:
            j = int(j)
            if i >= j:
                # Skip self-loops and duplicates (handle via symmetry)
                continue
            
            # Exact distance check
            other_geom = polygons[j]
            if geom.distance(other_geom) <= radius:
                rows.append(i)
                cols.append(j)
    
    if return_sparse:
        data = np.ones(len(rows), dtype=int)
        A = coo_matrix((data, (rows, cols)), shape=(n, n))
        A = A + A.T  # Make symmetric
        return A
    
    return rows, cols


def select_largest_components(
    polygons: List[Polygon],
    radius: float,
    n_required: int,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, List[Polygon]]:
    """
    Select polygons from the largest connected components.
    
    Builds a connectivity graph based on proximity, identifies connected
    components, and selects n_required polygons from the largest components.
    
    Parameters
    ----------
    polygons : list of Polygon
        Input polygons
    radius : float
        Connectivity radius
    n_required : int
        Number of polygons to select
    seed : int, optional
        Random seed for selection when downsampling
        
    Returns
    -------
    selected_indices : ndarray
        Indices of selected polygons (length n_required)
    selected_polygons : list of Polygon
        Corresponding polygon objects
        
    Raises
    ------
    ValueError
        If total polygons in largest components < n_required
        
    Warnings
    --------
    Warns if fewer polygons are available than requested.
    """
    # Build adjacency matrix
    A = find_polygon_neighbors(polygons, radius, return_sparse=True)
    
    # Find connected components
    n_components, labels = connected_components(A, directed=False)
    
    # Sort components by size (descending)
    unique_labels, counts = np.unique(labels, return_counts=True)
    sorted_idx = np.argsort(-counts)  # Descending order
    
    # Accumulate components until we have enough polygons
    cumsum = np.cumsum(counts[sorted_idx])
    sufficient = np.where(cumsum >= n_required)[0]
    
    if len(sufficient) == 0:
        # Not enough polygons even with all components
        total_available = int(np.sum(counts))
        warnings.warn(
            f"Cannot find {n_required} connected cells. "
            f"Proceeding with {total_available} cells instead."
        )
        selected_labels = unique_labels[sorted_idx]
        ceiling_id = len(sorted_idx)
    else:
        ceiling_id = sufficient[0] + 1
        selected_labels = unique_labels[sorted_idx[:ceiling_id]]
    
    # Get indices of polygons in selected components
    cell_indices = np.where(np.isin(labels, selected_labels))[0]
    
    # Downsample if necessary
    if len(cell_indices) > n_required:
        rng = np.random.default_rng(seed)
        cell_indices = rng.choice(cell_indices, size=n_required, replace=False)
    
    if len(cell_indices) != n_required:
        raise ValueError(
            f"Expected {n_required} cells, but selected {len(cell_indices)}"
        )
    
    selected_polygons = [polygons[i] for i in cell_indices]
    
    return cell_indices, selected_polygons


def compute_connectivity_stats(
    polygons: List[Polygon],
    radius: float
) -> dict:
    """
    Compute connectivity statistics for a set of polygons.
    
    Parameters
    ----------
    polygons : list of Polygon
        Input polygons
    radius : float
        Connectivity radius
        
    Returns
    -------
    dict
        Statistics including:
        - n_polygons: number of polygons
        - n_edges: number of connections
        - n_components: number of connected components
        - component_sizes: array of component sizes
        - largest_component_size: size of largest component
        - mean_degree: average number of neighbors
    """
    A = find_polygon_neighbors(polygons, radius, return_sparse=True)
    n_components, labels = connected_components(A, directed=False)
    
    unique_labels, counts = np.unique(labels, return_counts=True)
    
    # Degree calculation
    degrees = np.asarray(A.sum(axis=1)).flatten()
    
    return {
        "n_polygons": len(polygons),
        "n_edges": A.nnz // 2,  # Symmetric, so divide by 2
        "n_components": n_components,
        "component_sizes": sorted(counts, reverse=True),
        "largest_component_size": int(counts.max()),
        "mean_degree": float(degrees.mean()),
        "median_degree": float(np.median(degrees)),
    }
