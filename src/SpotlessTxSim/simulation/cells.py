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


def nuclei_to_cells_voronoi(
    nuc_polygons: List[Polygon],
    d_cell: float
) -> List[Polygon]:
    """
    Convert nucleus polygons to cell polygons using Voronoi tessellation.
    
    Each nucleus is expanded by d_cell, then clipped to its Voronoi region
    to prevent overlap with neighboring cells.
    
    Parameters
    ----------
    nuc_polygons : list of Polygon
        Nucleus polygons
    d_cell : float
        Distance from nucleus boundary to cell boundary (µm)
        
    Returns
    -------
    list of Polygon
        Cell polygons (same order as input)
        
    Notes
    -----
    Requires shapely >= 2.0 for voronoi_polygons function.
    """
    # Bounding box extended to ensure finite Voronoi cells
    minx, miny, maxx, maxy = total_bounds(nuc_polygons)
    envelope = box(
        minx - d_cell, 
        miny - d_cell,
        maxx + d_cell, 
        maxy + d_cell
    )

    # Voronoi tessellation on centroids (ordered = same order as input)
    centroids = [geom.centroid for geom in nuc_polygons]
    mp = MultiPoint(centroids)
    vor = voronoi_polygons(mp, extend_to=envelope, ordered=True)
    vor_cells = list(vor.geoms)

    if len(vor_cells) != len(nuc_polygons):
        raise ValueError(
            f"Voronoi tessellation produced {len(vor_cells)} cells "
            f"but expected {len(nuc_polygons)}"
        )

    # Expand nucleus and clip to Voronoi region
    cell_polys = []
    for nuc, vor_cell in zip(nuc_polygons, vor_cells):
        expanded = nuc.buffer(d_cell)
        cell_poly = expanded.intersection(vor_cell)
        cell_polys.append(cell_poly)

    return cell_polys


def generate_nuc_polygons(
    n_cells: int,
    mean_area: float = 50.0,
    cv_area: float = 0.3,
    mean_radius: Optional[float] = None,
    n_vertices: int = 6,
    spacing: float = 15.0,
    seed: Optional[int] = None,
    grid_jitter: float = 0.3
) -> List[Polygon]:
    """
    Generate random nucleus polygons with approximately similar areas.
    
    Nuclei are placed on a jittered hexagonal grid to ensure spatial coverage
    without extreme overlap. Each nucleus is approximated as a regular polygon
    with randomized area.
    
    Parameters
    ----------
    n_cells : int
        Number of nuclei to generate
    mean_area : float, optional
        Mean nucleus area (µm²). Default is 50.
    cv_area : float, optional
        Coefficient of variation for area. Default is 0.3.
    mean_radius : float, optional
        Alternative: specify mean radius instead of area.
        If provided, overrides mean_area.
    n_vertices : int, optional
        Number of vertices for nucleus polygon. Default is 6 (hexagon).
    spacing : float, optional
        Approximate spacing between nucleus centers (µm). Default is 15.
    seed : int, optional
        Random seed
    grid_jitter : float, optional
        Amount of jitter as fraction of spacing. Default is 0.3.
        
    Returns
    -------
    list of Polygon
        Generated nucleus polygons
        
    Notes
    -----
    Areas follow a log-normal distribution to ensure positivity and
    realistic biological variation.
    """
    rng = np.random.default_rng(seed)
    
    # Determine mean area
    if mean_radius is not None:
        mean_area = np.pi * mean_radius ** 2
    
    # Sample areas from log-normal distribution
    # For log-normal: mean = exp(µ + σ²/2), CV² = exp(σ²) - 1
    sigma = np.sqrt(np.log(1 + cv_area ** 2))
    mu = np.log(mean_area) - 0.5 * sigma ** 2
    
    areas = lognorm.rvs(s=sigma, scale=np.exp(mu), size=n_cells, random_state=rng)
    
    # Generate center positions on hexagonal grid with jitter
    centers = _generate_hexagonal_grid_positions(
        n_cells, spacing, jitter=grid_jitter, seed=seed
    )
    
    # Create polygons
    polygons = []
    for center, area in zip(centers, areas):
        radius = np.sqrt(area / np.pi)  # Approximate as circle
        poly = _create_regular_polygon(center, radius, n_vertices, rng)
        polygons.append(poly)
    
    return polygons


def _generate_hexagonal_grid_positions(
    n_points: int,
    spacing: float,
    jitter: float = 0.3,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Generate positions on a hexagonal grid with optional jitter.
    
    Parameters
    ----------
    n_points : int
        Number of positions needed
    spacing : float
        Distance between grid points
    jitter : float
        Fraction of spacing to jitter (0 = no jitter, 1 = full spacing)
    seed : int, optional
        Random seed
        
    Returns
    -------
    ndarray
        Array of shape (n_points, 2) with (x, y) coordinates
    """
    rng = np.random.default_rng(seed)
    
    # Determine grid size (approximately square)
    n_rows = int(np.ceil(np.sqrt(n_points)))
    n_cols = int(np.ceil(n_points / n_rows))
    
    positions = []
    for row in range(n_rows):
        for col in range(n_cols):
            if len(positions) >= n_points:
                break
            
            # Hexagonal offset for even rows
            x_offset = spacing * 0.5 if row % 2 == 1 else 0.0
            x = col * spacing + x_offset
            y = row * spacing * np.sqrt(3) / 2  # Hexagonal packing
            
            # Add jitter
            if jitter > 0:
                dx = rng.uniform(-jitter * spacing, jitter * spacing)
                dy = rng.uniform(-jitter * spacing, jitter * spacing)
                x += dx
                y += dy
            
            positions.append([x, y])
    
    return np.array(positions[:n_points])


def _create_regular_polygon(
    center: np.ndarray,
    radius: float,
    n_vertices: int,
    rng: np.random.Generator
) -> Polygon:
    """
    Create a regular polygon with slight randomization.
    
    Parameters
    ----------
    center : array-like
        (x, y) center coordinates
    radius : float
        Approximate radius
    n_vertices : int
        Number of vertices
    rng : np.random.Generator
        Random number generator
        
    Returns
    -------
    Polygon
        Regular polygon with slight vertex perturbations
    """
    angles = np.linspace(0, 2 * np.pi, n_vertices + 1)[:-1]
    
    # Add small random rotation
    rotation = rng.uniform(0, 2 * np.pi)
    angles += rotation
    
    # Slightly perturb radii for each vertex (±10%)
    radii = radius * rng.uniform(0.9, 1.1, size=n_vertices)
    
    x = center[0] + radii * np.cos(angles)
    y = center[1] + radii * np.sin(angles)
    
    coords = list(zip(x, y))
    return Polygon(coords)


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

