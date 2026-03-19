"""
Cell and nucleus generation utilities.

This module handles creation of nucleus and cell polygons, cell type assignment,
and related geometric operations.
"""

from __future__ import annotations
from typing import List, Dict, Union, Optional
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import MultiPoint, box, Polygon, Point
from shapely import voronoi_polygons, total_bounds
from scipy.stats import lognorm

def generate_celltypes(
    n_cells: int,
    ct_def: Dict[str, Union[int, float]],
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Generate cell type labels for a given number of cells.
    
    Parameters
    ----------
    n_cells : int
        Total number of cells
    ct_def : dict
        Cell type definition. Keys are celltype names, values are either:
        - Integers (counts): must sum to n_cells
        - Floats (proportions): must sum to 1.0
    seed : int, optional
        Random seed for shuffling
        
    Returns
    -------
    ndarray
        Array of cell type labels (length n_cells), shuffled
        
    Raises
    ------
    ValueError
        If counts don't sum to n_cells or proportions don't sum to 1.0
        
    Examples
    --------
    >>> ct_def = {"TypeA": 60, "TypeB": 40}
    >>> labels = generate_celltypes(100, ct_def, seed=42)
    >>> np.unique(labels, return_counts=True)
    (array(['TypeA', 'TypeB']), array([60, 40]))
    
    >>> ct_def = {"TypeA": 0.6, "TypeB": 0.4}
    >>> labels = generate_celltypes(100, ct_def, seed=42)
    """
    rng = np.random.default_rng(seed)

    keys = list(ct_def.keys())
    vals = np.array(list(ct_def.values()), dtype=float)

    # Detect mode: counts or proportions
    if np.allclose(vals, vals.astype(int)):
        # Integer counts
        counts = vals.astype(int)
        if counts.sum() != n_cells:
            raise ValueError(
                f"Counts must sum to n_cells ({n_cells}), got {counts.sum()}"
            )
    else:
        # Proportions
        if not np.isclose(vals.sum(), 1.0):
            raise ValueError(
                f"Proportions must sum to 1.0, got {vals.sum()}"
            )
        # Convert to counts
        counts = np.floor(vals * n_cells).astype(int)
        remainder = n_cells - counts.sum()
        
        # Distribute remainder randomly
        if remainder > 0:
            indices = rng.choice(len(counts), size=remainder, replace=False)
            counts[indices] += 1

    # Create label array
    vec = np.repeat(keys, counts)
    rng.shuffle(vec)
    
    return vec

