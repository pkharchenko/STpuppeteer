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
from scipy.spatial import KDTree  # [ADDED] needed for spatial celltype assignment


def generate_celltypes(
    n_cells: int,
    ct_prop: Dict[str, Union[int, float]],
    positions: Optional[np.ndarray] = None,  # [ADDED] (n, 2) cell positions for spatial assignment
    continuity: float = 0.3,                # proportion of total cells each territory seed claims; in (0, 1]
    fuzziness: float = 0.0,                  # [ADDED] boundary blur; 0 = sharp, approaches 1 = random
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate cell type labels for a given number of cells.

    When positions are provided, assigns labels spatially using a capacitated
    Voronoi approach: seed points define territories, cells are assigned to
    their nearest seed in order of assignment confidence, with capacity
    constraints ensuring exact proportions. Fuzziness blurs boundaries via
    pairwise swaps at boundary cells.

    When positions=None, falls back to random shuffled assignment (original
    behavior, backward compatible).

    Parameters
    ----------
    n_cells : int
        Total number of cells.
    ct_prop : dict
        Cell type definition. Keys are celltype names, values are either:
        - Integers (counts): must sum to n_cells
        - Floats (proportions): must sum to 1.0
    positions : np.ndarray of shape (n_cells, 2), optional
        Cell centroid positions. If None, random assignment is used.
    continuity : float, optional
        Proportion of total cells each territory seed claims; in (0, 1].
        Higher = larger blobs. n_seeds ∝ prop_k / continuity². Default 0.3.
    fuzziness : float, optional
        Fraction of boundary cells to swap labels between. 0 = sharp
        boundaries, approaches 1 = very fuzzy. Must be in [0, 1). Default 0.
    seed : int, optional
        Random seed.

    Returns
    -------
    np.ndarray
        Array of cell type labels of length n_cells.

    Raises
    ------
    ValueError
        If counts don't sum to n_cells, proportions don't sum to 1.0,
        or fuzziness is not in [0, 1).
    """
    rng = np.random.default_rng(seed)

    # ── Validate and normalize ct_prop to proportions ──────────────────────
    keys = list(ct_prop.keys())
    vals = np.array(list(ct_prop.values()), dtype=float)

    if np.allclose(vals, vals.astype(int)):
        # Integer counts
        counts = vals.astype(int)
        if counts.sum() != n_cells:
            raise ValueError(
                f"Counts must sum to n_cells ({n_cells}), got {counts.sum()}"
            )
        proportions = counts / n_cells  # [ADDED] convert to proportions for spatial path
    else:
        # Proportions
        if not np.isclose(vals.sum(), 1.0):
            raise ValueError(
                f"Proportions must sum to 1.0, got {vals.sum()}"
            )
        proportions = vals
        counts = np.floor(vals * n_cells).astype(int)
        remainder = n_cells - counts.sum()
        if remainder > 0:
            indices = rng.choice(len(counts), size=remainder, replace=False)
            counts[indices] += 1

    # ── [ADDED] Validate fuzziness ─────────────────────────────────────────
    if not 0 <= fuzziness < 1:
        raise ValueError(f"fuzziness must be in [0, 1), got {fuzziness}")

    # ── Path A: spatial assignment ────────────────────────────────────────
    if positions is not None:

        if len(positions) != n_cells:
            raise ValueError(
                f"positions length {len(positions)} does not match n_cells {n_cells}"
            )

        prop_dict = dict(zip(keys, proportions))

        # Step 1 — number of seeds per cell type, at least 1 each
        cont_prop = continuity ** 2
        ct_nseeds_dict = {
            k: int(np.clip(np.round(prop_dict[k]/cont_prop), a_min = 1, a_max = np.floor(n_cells * prop_dict[k])))
            for k in keys
        }
        ct_nseeds_list = [ct_nseeds_dict[k] for k in keys]
        total_seeds = sum(ct_nseeds_list)

        # Step 2 — sample seed positions without replacement from cell positions
        seed_idx = rng.choice(n_cells, size=total_seeds, replace=False)
        seed_positions = positions[seed_idx]
        seed_labels = np.array(
            [k for k, n in zip(keys, ct_nseeds_list) for _ in range(n)]
        )

        # Step 3 — seed capacities: each seed owns n_cells*prop / n_seeds_of_type cells
        expected = n_cells * np.array([prop_dict[label] / ct_nseeds_dict[label] 
                                for label in seed_labels])
        seed_caps = np.floor(expected).astype(int)
        remainder = n_cells - seed_caps.sum()
        frac_rank = np.argsort(-(expected - seed_caps))
        # Assign the reminder to seed cases with the most discrepency
        seed_caps[frac_rank[:remainder]] += 1
        seed_caps[-1] += n_cells - seed_caps.sum()

        # Step 4 — compute distance from every cell to every seed
        seed_tree = KDTree(seed_positions)
        distances, indices = seed_tree.query(positions, k=total_seeds, workers=-1)

        # Step 5 — convert distances to inverse-distance probabilities
        with np.errstate(divide="ignore"):
            inv_dist = np.where(distances == 0, 1e10, 1.0 / distances)
        row_sums = inv_dist.sum(axis=1, keepdims=True)
        cell_prob = inv_dist / row_sums   # shape (n_cells, total_seeds)

        # Step 6 — process cells in descending order of confidence (max prob)
        cell_prob_rank = np.argsort(-cell_prob[:, 0])  # highest p_max first
        cell_labels = np.empty(n_cells, dtype=object)

        for i in cell_prob_rank:
            assigned = False
            for nb in indices[i]:
                if seed_caps[nb] > 0:
                    cell_labels[i] = seed_labels[nb]
                    seed_caps[nb] -= 1
                    assigned = True
                    break
            if not assigned:
                cell_labels[i] = seed_labels[indices[i][0]]

        # Step 7 — fuzziness: pairwise swap at boundary cells
        if fuzziness > 0:
            cell_tree = KDTree(positions)
            _, nn_id = cell_tree.query(positions, k=6, workers=-1)
            is_boundary = np.array([
                any(cell_labels[nn_id[i, 1:]] != cell_labels[i])
                for i in range(n_cells)
            ])

            boundary_idx = np.where(is_boundary)[0]
            n_swap = int(n_cells * fuzziness / 2)

            if n_swap > 0:
                # Fill swap pool: boundary cells first, top up from interior if needed
                interior_idx = np.where(~is_boundary)[0]
                rng.shuffle(interior_idx)  # avoid any positional bias
                
                n_from_boundary = min(n_swap * 2, len(boundary_idx))
                n_from_interior = n_swap * 2 - n_from_boundary
                
                chosen_boundary = rng.choice(boundary_idx, size=n_from_boundary, replace=False)
                chosen_interior = interior_idx[:n_from_interior]
                chosen = np.concatenate([chosen_boundary, chosen_interior])
                rng.shuffle(chosen)  # mix boundary and interior before splitting into pairs
                
                swap_a = chosen[:n_swap]
                swap_b = chosen[n_swap:]
                temp = cell_labels[swap_a].copy()
                cell_labels[swap_a] = cell_labels[swap_b]
                cell_labels[swap_b] = temp


        return cell_labels

    # ── Path B: original random assignment (no positions) ─────────────────
    vec = np.repeat(keys, counts)
    rng.shuffle(vec)
    return vec