"""
Cell and nucleus generation utilities.

This module handles creation of nucleus and cell polygons, cell type assignment,
and related geometric operations.
"""

from __future__ import annotations
from typing import List, Optional
import numpy as np
from shapely.geometry import MultiPoint, box, Polygon
from shapely import voronoi_polygons, total_bounds
from scipy.stats import lognorm

def generate_nuc_polygons(
    cell_centroids: List[float],
    mean_area: float = 50.0,
    cv_area: float = 0.3,
    n_vertices: int = 6,
    seed: Optional[int] = None,
    boundary_noise_apt: float = 0.1,
    elongation: float = 1,
    orientations: List[float] = 0,
) -> List[Polygon]:
    """
    Generate random nucleus polygons with approximately similar areas.
    
    Nuclei are placed on a jittered hexagonal grid to ensure spatial coverage
    without extreme overlap. Each nucleus is approximated as a regular polygon
    with randomized area.
    
    Parameters
    ----------
    mean_area : float, optional
        Mean nucleus area (µm²). Default is 50.
    cv_area : float, optional
        Coefficient of variation for area. Default is 0.3.
    mean_radius : float, optional
        Alternative: specify mean radius instead of area.
        If provided, overrides mean_area.
    n_vertices : int, optional
        Number of vertices for nucleus polygon. Default is 6 (hexagon).
    seed : int, optional
        Random seed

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
    
    # Sample areas from log-normal distribution
    # For log-normal: mean = exp(µ + σ²/2), CV² = exp(σ²) - 1
    sigma = np.sqrt(np.log(1 + cv_area ** 2))
    mu = np.log(mean_area) - 0.5 * sigma ** 2
    
    areas = lognorm.rvs(s=sigma, scale=np.exp(mu), size=len(cell_centroids), random_state=rng)
    
    # Create polygons
    # Generate center positions on hexagonal grid with jitter
    if isinstance(orientations, (int, float)):
        orientations = np.full(len(cell_centroids), orientations)

    if len(orientations) != len(cell_centroids):
        raise ValueError(f"orientations must be single value float or same length as cell_centroids")

    polygons = []
    for center, area, ori in zip(cell_centroids, areas, orientations):
        radius = np.sqrt(area / np.pi)  # Approximate as circle
        poly = _create_regular_polygon(center, radius, boundary_noise_apt, elongation, ori, n_vertices, rng)
        polygons.append(poly)
    
    return polygons

def _create_regular_polygon(
    center: np.ndarray,
    radius: float,
    noise_apt: float,
    elongation: float, 
    orientation: float,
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
    noise_apt: Aptitude for which to jitter the noise for vertices
    orientation: rotation of the polygon from 0 to 2pi, angle between major axis and positive direction of x axis
    elongation: ratio major / minor axis
        
    Returns
    -------
    Polygon
        Regular polygon with slight vertex perturbations
    """
    angles = np.linspace(0, 2 * np.pi, n_vertices + 1)[:-1]
    
    # Slightly perturb radii for each vertex (±10%)
    b = radius * rng.uniform(1 - noise_apt, 1 + noise_apt, size=n_vertices)
    a = b * elongation

    x = center[0] + a * np.cos(angles) * np.cos(orientation) - b * np.sin(angles) * np.sin(orientation)
    y = center[1] + a * np.cos(angles) * np.sin(orientation) + b * np.sin(angles) * np.cos(orientation)
    
    coords = list(zip(x, y))
    return Polygon(coords)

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




