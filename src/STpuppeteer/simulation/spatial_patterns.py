"""
Spatial pattern generators for prototype cell placement.

Functions
---------
place_cluster   : Dense Gaussian or uniform cluster of cells.
place_ring      : Annular ring of cells.
place_chain     : Linear chain of cells.
get_background_point_pattern : Poisson-disk background fill.
sample_outside  : Background fill avoiding exclusion zones.
compute_orientations : Per-cell orientation vectors.
"""

import numpy as np
import warnings
import shapely
from scipy.spatial import KDTree
from typing import Optional

def place_cluster(
    center: np.array, 
    n_points: int,
    radius: float = 20.0, 
    density_profile = "Gaussian",
    elongation = 1,
    orientation = 0,
    seed: int = 42
):
    rng = np.random.default_rng(seed)

    if density_profile == "Gaussian":
        sigma_x = radius / 2
        sigma_y = radius / (2 * elongation)
        R = np.array([[np.cos(orientation), -np.sin(orientation)],
                [np.sin(orientation),  np.cos(orientation)]])
        S = np.diag([sigma_x**2, sigma_y**2])
        cov = R @ S @ R.T

        points = rng.multivariate_normal(
            mean=center,
            cov=cov,
            size=n_points
        )
    elif density_profile == "Uniform": 
        # Sample in unit disk
        u = rng.uniform(0, 1, n_points)
        phi = rng.uniform(0, 2 * np.pi, n_points)
        r = np.sqrt(u)  # area-corrected

        # Scale by semi-axes
        x = r * np.cos(phi) * radius * elongation
        y = r * np.sin(phi) * radius 

        # Rotate
        R = np.array([[np.cos(orientation), -np.sin(orientation)],
                    [np.sin(orientation),  np.cos(orientation)]])
        points = (R @ np.stack([x, y])).T + center
    
    return points

def place_ring(
    center: np.array,
    n_points: int,
    inner_radius: float = 10.0, 
    outer_radius: float = 20.0,
    orientation: float = 0,
    elongation: float = 1,
    seed: int = 42
):
    rng = np.random.default_rng(seed)

    # Sample in unit disk
    u = rng.uniform(0, 1, n_points)
    phi = rng.uniform(0, 2 * np.pi, n_points)
    r = np.sqrt(u * (outer_radius**2 - inner_radius**2) + inner_radius**2)

    # Scale by semi-axes
    x = r * np.cos(phi) * elongation
    y = r * np.sin(phi)

    # Rotate
    R = np.array([[np.cos(orientation), -np.sin(orientation)],
                [np.sin(orientation),  np.cos(orientation)]])
    points = (R @ np.stack([x, y])).T + center

    return points

def place_chain(
    center: np.ndarray,
    n_points: int,
    width: float = 5.0,
    length: float = 10.0,
    orientation: float = 0,
    width_distribution: str = "uniform",  # "uniform" or "gaussian"
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)

    # Sample in axis-aligned local coordinates
    l = rng.uniform(-1, 1, n_points)
    
    if width_distribution == "uniform":
        w = rng.uniform(-1, 1, n_points)
    elif width_distribution == "gaussian":
        w = rng.normal(0, 0.5, n_points)  # 2-sigma rule: 95% within width
    else:
        raise ValueError(f"Unknown width_distribution: {width_distribution}")

    x = l * length / 2
    y = w * width / 2

    # Rotate then translate
    R = np.array([[np.cos(orientation), -np.sin(orientation)],
                  [np.sin(orientation),  np.cos(orientation)]])
    points = (R @ np.stack([x, y])).T + center

    return points

def _hex_grid_points(
    canvas_size: float,
    spacing: float,
    jitter_factor: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate all jittered hex grid points within [0, canvas_size]².
    Shared basis for get_background_point_pattern and sample_outside.
    """
    cols = int(np.ceil(canvas_size / spacing)) + 1
    rows = int(np.ceil(canvas_size / (spacing * np.sqrt(3) / 2))) + 1

    pts = []
    for row in range(rows):
        for col in range(cols):
            x = col * spacing + (row % 2) * spacing / 2
            y = row * spacing * np.sqrt(3) / 2
            pts.append([x, y])
    pts = np.array(pts)

    jitter = spacing * jitter_factor
    pts += rng.uniform(-jitter, jitter, size=pts.shape)

    inside = (
        (pts[:, 0] >= 0) & (pts[:, 0] <= canvas_size) &
        (pts[:, 1] >= 0) & (pts[:, 1] <= canvas_size)
    )
    return pts[inside]

def _filter_sort_candidate_by_distance(
    existing_points, 
    candidates,
    cutoff: float = 0.5
):
    
    tree = KDTree(existing_points)
    dist, _ = tree.query(candidates, k=1)

    cutoff_mask = dist >= cutoff
    cand_fil = candidates[cutoff_mask]
    dist_fil = dist[cutoff_mask]

    return cand_fil[np.argsort(-dist_fil)]


def get_background_point_pattern(
    n_points: int,
    max_area: float,
    canvas_size: float,
    seed: Optional[int] = None,
    jitter_factor: float = 0.4,
) -> np.ndarray:
    """
    Generate cell centroid positions on a jittered hexagonal grid.

    Parameters
    ----------
    n_points : int
        Number of positions to return.
    max_area : float
        Maximum nucleus area (µm²), sets grid spacing (~cell diameter).
    canvas_size : float
        Side length of the square canvas in µm.
    seed : int, optional
        Random seed.
    jitter_factor : float
        Jitter magnitude as fraction of grid spacing. Default 0.4.

    Returns
    -------
    np.ndarray of shape (n_points, 2)

    Raises
    ------
    ValueError
        If the canvas is too small to place n_points cells.
    """
    rng = np.random.default_rng(seed)
    spacing = np.sqrt(max_area / np.pi) * 2.0  # ≈ cell diameter
    pts = _hex_grid_points(canvas_size, spacing, jitter_factor, rng)

    if len(pts) >= n_points:
        idx = rng.choice(len(pts), size=n_points, replace=False)
        return pts[idx]

    # Step 2: hex grid didn't provide enough — top up with random uniform
    # sampling in the free area
    n_missing = n_points - len(pts)
    warnings.warn(
        f"Hex grid provides only {len(pts)}/{n_points} background positions. "
        f"Filling remaining {n_missing} with random sampling in the free area."
    )
    extra: list = []
    n_attempts = 0
    while len(extra) < n_missing and n_attempts < 20:
        candidates = rng.uniform(0, canvas_size, size=(n_missing * 10, 2))
        if len(extra) > 0:
            existing_points = np.stack([pts, np.array(extra)])
        else:
            existing_points = pts
        candidates_filtered = _filter_sort_candidate_by_distance(existing_points=existing_points, 
                                                        candidates=candidates, 
                                                        cutoff=0.5)
        extra.extend(candidates_filtered.tolist())
        n_attempts += 1

    extra_arr = np.array(extra[:n_missing]) if extra else np.empty((0, 2))

    if len(extra_arr) < n_missing:
        warnings.warn(
            f"Could only place {len(pts) + len(extra_arr)}/{n_points} background cells. "
            f"Consider increasing canvas_size or reducing n_cells/prototypes."
        )

    return np.vstack([pts, extra_arr]) if len(extra_arr) > 0 else pts


def sample_outside(
    n_points: int,
    exclusion_areas: list[shapely.Polygon],
    canvas_size: float,
    max_area: float,
    buffer_radius: Optional[float] = None,
    jitter_factor: float = 0.4,
    seed: int = 42,
) -> np.ndarray:
    """
    Sample background cell positions outside exclusion zones.

    Wraps get_background_point_pattern: builds a hex grid over the full
    canvas, filters out points inside exclusion zones, then subsamples.
    If the free area yields fewer than n_points, tops up with uniform
    random sampling in the free area.

    Parameters
    ----------
    n_points : int
        Number of background positions to return.
    exclusion_areas : list of shapely.Polygon
        Regions where background cells must not be placed.
    canvas_size : float
        Side length of the square canvas in µm.
    max_area : float
        Maximum nucleus area (µm²), sets grid spacing.
    buffer_radius : float, optional
        Extra buffer around exclusion zones. Defaults to cell radius.
    jitter_factor : float
        Jitter magnitude as fraction of grid spacing. Default 0.4.
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray of shape (≤ n_points, 2)
        May return fewer than n_points with a warning if the free area
        is too small even after random top-up.
    """
    rng = np.random.default_rng(seed)
    area_radius = np.sqrt(max_area / np.pi)
    if buffer_radius is None:
        buffer_radius = area_radius

    union_exclusion = shapely.unary_union(exclusion_areas).buffer(buffer_radius)

    # Step 1: hex grid over full canvas, filter by exclusion zone
    spacing = area_radius * 2.0
    pts = _hex_grid_points(canvas_size, spacing, jitter_factor, rng)
    outside_excl = ~shapely.within(shapely.points(pts[:, 0], pts[:, 1]), union_exclusion)
    pts = pts[outside_excl]

    if len(pts) >= n_points:
        idx = rng.choice(len(pts), size=n_points, replace=False)
        return pts[idx]

    # Step 2: hex grid didn't provide enough — top up with random uniform
    # sampling in the free area
    n_missing = n_points - len(pts)
    warnings.warn(
        f"Hex grid provides only {len(pts)}/{n_points} background positions. "
        f"Filling remaining {n_missing} with random sampling in the free area."
    )
    extra: list = []
    n_attempts = 0
    while len(extra) < n_missing and n_attempts < 20:
        candidates = rng.uniform(0, canvas_size, size=(n_missing * 10, 2))
        free = ~shapely.within(
            shapely.points(candidates[:, 0], candidates[:, 1]), union_exclusion
        )
        # Make sure cells are not too close to each other
        candidates_filtered = _filter_sort_candidate_by_distance(existing_points=np.stack([pts, extra]), 
                                                        candidates=candidates[free], 
                                                        cutoff=0.5)
        extra.extend(candidates_filtered.tolist())
        n_attempts += 1

    extra_arr = np.array(extra[:n_missing]) if extra else np.empty((0, 2))

    if len(extra_arr) < n_missing:
        warnings.warn(
            f"Could only place {len(pts) + len(extra_arr)}/{n_points} background cells. "
            f"Consider increasing canvas_size or reducing n_cells/prototypes."
        )

    return np.vstack([pts, extra_arr]) if len(extra_arr) > 0 else pts


def compute_orientations(
    points: np.ndarray,
    mode: str,                          # "radial", "tangential", "aligned"
    center: Optional[np.ndarray] = None,
    axis_angle: Optional[float] = None, # for "aligned"
    orientation_noise: float = 0.1,     # std in radians
    seed: int = 42
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(points)

    if mode == "radial":
        if center is None:
            center = np.mean(points, axis=0)
        vectors = points - center
        angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    elif mode == "tangential":
        if center is None:
            center = np.mean(points, axis=0)
        vectors = points - center
        angles = np.arctan2(vectors[:, 1], vectors[:, 0]) + np.pi / 2
    elif mode == "aligned":
        angles = np.full(n, axis_angle)
    elif mode == "random":
        return rng.uniform(0, 2 * np.pi, size=n)
    else:
        raise ValueError(f"Unknown orientation mode: {mode}. "
                         f"Choose from: 'radial', 'tangential', 'aligned', 'random'")

    # add noise to structured modes only
    angles += rng.normal(0, orientation_noise, size=n)
    return angles