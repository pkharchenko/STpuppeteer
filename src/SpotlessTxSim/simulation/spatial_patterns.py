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
from scipy.stats.qmc import PoissonDisk
from typing import Optional

def place_cluster(
    center: np.array, 
    radius: float, 
    n_points: int,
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
    inner_radius: float, 
    outer_radius: float,
    n_points: int,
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
    width: float,
    length: float,
    n_points: int,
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

def get_background_point_pattern(
    n_points: int,
    max_area: float,
    canvas_size: Optional[float] = None,
    seed: Optional[int] = None,
    dim: int = 2, 
    safety_factor : float = 1.5, 
) -> np.ndarray:
    """
    Generate positions on a hexagonal grid with optional jitter.
    
    Parameters
    ----------
    n_points : int
        Number of positions needed
    max_area: float
        Maximum cell area for the cells in the background
    canvas_size: size of the area
        Size of the simulated area
    seed : int, optional
        Random seed
    safety_factor: emprical factor to ensure enough points can be sampled.
        
    Returns
    -------
    ndarray
        Array of shape (n_points, 2) with (x, y) coordinates
    """
    rng = np.random.default_rng(seed)
    
    area_radius = np.sqrt(max_area / np.pi) * 1.3 # make sure it's relatively larger in nucleus area
    canvas_min = area_radius * 2 * np.sqrt(n_points) * safety_factor

    if canvas_size is not None and canvas_size < area_radius * 2 * np.sqrt(n_points):
        warnings.warn(f"canvas size too small, adjusting to number-based minimum ({canvas_min})")
        canvas_size = canvas_min

    rad_threshold = area_radius / canvas_size

    engine = PoissonDisk(d = dim, radius = rad_threshold, rng = rng)
    points = engine.random(n_points) * canvas_size

    return points


def sample_outside(
    n_points: int,
    exclusion_areas: list[shapely.Polygon],
    canvas_size: float,
    max_area: float,
    max_iter: int = 10,
    buffer_radius: Optional[float] = None,
    min_dist_factor: float = 0.9,
    seed: int = 42,
    safety_factor: float = 1.5
) -> np.ndarray:
    """
    Sample background cell positions outside exclusion zones.

    Uses uniform random sampling (no spatial bias) with a greedy
    minimum-distance filter so cells don't overlap.

    Parameters
    ----------
    n_points : int
        Number of background positions to return.
    exclusion_areas : list of shapely.Polygon
        Regions where background cells must not be placed.
    canvas_size : float
        Side length of the square canvas in µm.
    max_area : float
        Maximum nucleus area across all cell types (µm²), used to derive
        the minimum inter-cell spacing.
    max_iter : int
        Maximum re-sampling rounds if first pool is insufficient.
    buffer_radius : float, optional
        Extra buffer applied to the union of exclusion zones.
        Defaults to area_radius (≈ effective nucleus radius × 1.3).
    min_dist_factor : float
        Fraction of area_radius used as the minimum centre-to-centre
        distance between accepted background points.  1.0 = no overlap;
        lower values allow denser packing.  Default 0.9.
    seed : int
        Random seed.
    safety_factor : float
        Canvas-size safety multiplier (keeps the canvas large enough).
    """
    area_radius = np.sqrt(max_area / np.pi) * 1.3
    if buffer_radius is None:
        buffer_radius = area_radius

    union_exclusion = shapely.unary_union(exclusion_areas).buffer(buffer_radius)
    free_fraction = max((canvas_size**2 - union_exclusion.area) / canvas_size**2, 0.01)
    oversample_factor = 1.0 / free_fraction

    canvas_min = area_radius * 2 * np.sqrt(n_points) * safety_factor
    if canvas_size < canvas_min:
        warnings.warn(f"Canvas size too small, adjusting to {canvas_min:.2f}")
        canvas_size = canvas_min

    min_dist = area_radius * min_dist_factor
    rng = np.random.default_rng(seed)

    # ── vectorised exclusion-zone filter ──────────────────────────────────────
    def _outside(pts: np.ndarray) -> np.ndarray:
        return ~shapely.within(shapely.points(pts[:, 0], pts[:, 1]), union_exclusion)

    # ── greedy min-distance selector (KDTree-accelerated) ─────────────────────
    def _select_min_dist(pool: np.ndarray, n: int, existing: list) -> list:
        """
        Greedily accept points from pool that are at least min_dist apart
        from each other and from any already-accepted point in `existing`.
        """
        from scipy.spatial import KDTree
        accepted = list(existing)
        for pt in pool:
            if len(accepted) == 0:
                accepted.append(pt)
            else:
                d, _ = KDTree(accepted).query(pt, k=1)
                if d >= min_dist:
                    accepted.append(pt)
            if len(accepted) - len(existing) >= n:
                break
        return accepted

    # ── Phase 1: large uniform pool, filter, then min-dist select ─────────────
    n_pool = int(n_points * oversample_factor * 6)
    pool = rng.uniform(0, canvas_size, size=(n_pool, 2))
    pool = pool[_outside(pool)]
    rng.shuffle(pool)
    accepted = _select_min_dist(pool, n_points, existing=[])

    # ── Phase 2: top-up rounds (uniform, no min-dist enforcement) ─────────────
    # Relaxes the spacing constraint to guarantee we always reach n_points.
    n_iter = 0
    while len(accepted) < n_points and n_iter < max_iter:
        n_sample = int((n_points - len(accepted)) * oversample_factor * 4)
        extra = rng.uniform(0, canvas_size, size=(n_sample, 2))
        extra = extra[_outside(extra)]
        accepted.extend(extra[: n_points - len(accepted)])
        n_iter += 1

    if len(accepted) < n_points:
        warnings.warn(
            f"Only {len(accepted)} background points found after {max_iter} iterations. "
            f"Consider increasing canvas_size or reducing n_cells."
        )

    return np.array(accepted[:n_points])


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
        vectors = points - center
        angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    elif mode == "tangential":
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