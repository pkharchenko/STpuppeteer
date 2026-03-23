"""
Cell and nucleus generation utilities.

This module handles creation of nucleus and cell polygons, cell type assignment,
and related geometric operations.
"""

from __future__ import annotations
from typing import List, Dict, Union, Optional
import numpy as np
from scipy.spatial import KDTree
from shapely.geometry import MultiPoint, box, Polygon, Point
from shapely import voronoi_polygons, total_bounds
from scipy.stats import lognorm

def generate_celltypes(
    n_cells: int,
    ct_def: Dict,
    positions: np.ndarray,          # (n, 2) required for spatial assignment
    continuity: float = 100.0,      # avg cells per territory center
    fuzziness: float = 0.0,         # 0 = sharp boundary, 1 = fully random
    seed: Optional[int] = None,
) -> np.ndarray:

    """
    Pipeline:
    1. For each cell type k, sample n_k / continuity seed points
    2. Build KDTree over all seeds, label each seed with its cell type
    3. Assign each cell to nearest seed → territory labels
    4. Identify boundary cells (cells whose nearest neighbor has different label)
    5. Apply fuzziness swap preferentially at boundaries
    6. Correct proportions to match ct_def exactly (scCube-style correction)
    """
    rng = np.random.default_rng(seed)

    # Number of seed for each cell type
    ct_nseeds = [max(1, int(np.round((n_cells * pct) / continuity))) 
                for pct in ct_def.values()]

    # Get the seed locations
    seed_position = positions[rng.choice(positions.shape[0], sum(ct_nseeds))]
    ct_labels = np.repeat(list(ct_def.keys()), repeats = ct_nseeds)

    # Build KDTree of all seeds
    tree = KDTree(seed_position)

    # Assign each cell to nearest seed
    _, indexes = tree.query(positions, k = 1, workers=-1)
    labels = ct_labels[indexes]

    # Identify boundary cells
    cell_tree = KDTree(positions)
    _, nn_id = cell_tree.query(positions, k = 6, workers = -1)
    is_boundary = np.array([
        any(labels[nn_id[i, 1:]] != labels[i])
        for i in range(n_cells)
    ])

    # Apply fuzziness swap preferably at the boundary
    if fuzziness > 0:
        ...




