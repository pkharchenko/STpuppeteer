import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import shapely

def counts_to_transcript_df(counts, cell_ids, gene_ids, prefix="tr_"):
    counts = np.asarray(counts)
    ci, gi = np.nonzero(counts)
    cv = counts[ci, gi].astype(int)

    n_tr = int(cv.sum())
    if n_tr == 0:
        return pd.DataFrame({"transcript_id": [], "cell_id": [], "feature_name": []})

    pair = np.repeat(np.arange(len(cv)), cv)
    df = pd.DataFrame({
        "transcript_id": [f"{prefix}{i}" for i in range(n_tr)],
        "cell_id": np.asarray(cell_ids)[ci[pair]],
        "feature_name": np.asarray(gene_ids)[gi[pair]],
    })
    return df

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

        pts = shapely.points(x_props, y_props)        
        inside = shapely.within(pts, poly)

        xs.extend(x_props[inside])
        ys.extend(y_props[inside])

    return np.array(xs[:n_points]), np.array(ys[:n_points])


def points_within_polygon(xs, ys, poly):
    """
    Returns boolean array for points (xs, ys) within poly.
    Uses vectorized shapely 2.x if available; otherwise falls back to python loop.
    """
    try:
        import shapely
        pts = shapely.points(xs, ys)              # shapely 2.x
        return shapely.within(pts, poly)
    except Exception:
        return np.array([poly.contains(Point(x, y)) for x, y in zip(xs, ys)], dtype=bool)

   
""" 
Archived version

def sample_points_outside_polygon(poly, n_points, rng, max_dist, batch_factor=2, min_batch=256):
    '''
    Sample n_points in the ring: poly.buffer(max_dist) \ poly  (rejection sampling).
    Returns xs, ys arrays.
    '''
    if n_points <= 0:
        return np.empty(0), np.empty(0)

    buf = poly.buffer(max_dist)
    minx, miny, maxx, maxy = buf.bounds

    xs, ys = [], []
    while len(xs) < n_points:
        remaining = n_points - len(xs)
        k = max(int(remaining * batch_factor), min_batch)

        x_props = rng.uniform(minx, maxx, size=k)
        y_props = rng.uniform(miny, maxy, size=k)

        in_buf = points_within_polygon(x_props, y_props, buf)
        in_cell = points_within_polygon(x_props, y_props, poly)
        ok = in_buf & (~in_cell)

        xs.extend(x_props[ok].tolist())
        ys.extend(y_props[ok].tolist())

    return np.asarray(xs[:n_points]), np.asarray(ys[:n_points]) 
"""

def sample_points_outside_polygon(
    poly: shapely.Polygon,
    n_points: int,
    rng: np.random.Generator,
    max_dist: float,
    n_bins: int = 20,
    coverage: float = 0.97,
) -> np.ndarray:
    """
    Sample n_points outside a polygon with exponential decay from boundary.
 
    Points are distributed such that density decreases exponentially with
    distance from the cell boundary, mimicking transcript diffusion.
 
    Parameters
    ----------
    poly : Polygon
        Cell polygon. Points are sampled outside this shape.
    n_points : int
        Number of points to sample.
    rng : np.random.Generator
        Random number generator for reproducibility.
    max_dist : float
        Maximum diffusion distance in canvas units (µm).
    n_bins : int, optional
        Number of distance bins. Default 10.
    coverage : float, optional
        Fraction of exponential distribution mass within max_dist.
        E.g. 0.97 means 97% of points fall within max_dist. Default 0.97.
 
    Returns
    -------
    np.ndarray of shape (n_points, 2)
        Coordinates of sampled points outside the polygon.
 
    Notes
    -----
    Lambda is derived from coverage and max_dist:
        lambda = -ln(1 - coverage) / max_dist
    This ensures the user only needs to think in biological terms
    (max diffusion distance) rather than distribution parameters.
    """
    if n_points <= 0:
        return np.empty((0, 2))
 
    # ── 1. Sample distances from exponential, clipped to max_dist ─────────
    lambda_ = -np.log(1 - coverage) / max_dist
    distances = rng.exponential(scale=1 / lambda_, size=n_points)
    distances = np.clip(distances, 0, max_dist)
 
    # ── 2. Bin distances into shells ──────────────────────────────────────
    bin_edges = np.linspace(0, max_dist, num=n_bins + 1)
    bin_ids = np.digitize(distances, bins=bin_edges, right=False)
    # clip to valid bin range [1, n_bins] — edge cases from linspace/clip
    bin_ids = np.clip(bin_ids, 1, n_bins)
 
    # ── 3. Sample points per bin ──────────────────────────────────────────
    collected = []
 
    for bin_id in range(1, n_bins + 1):
        mask = bin_ids == bin_id
        n_in_bin = int(mask.sum())
 
        if n_in_bin == 0:
            continue
 
        d_inner = bin_edges[bin_id - 1]
        d_outer = bin_edges[bin_id]
 
        # build ring shell: outer buffer minus inner buffer
        outer_ring = poly.buffer(d_outer)
        inner_ring = poly.buffer(d_inner) if d_inner > 0 else poly
        shell = shapely.difference(outer_ring, inner_ring)
 
        # guard against degenerate shells (very thin or empty)
        if shell.is_empty or shell.area < 1e-6:
            continue
 
        pts = gpd.GeoSeries([shell]).sample_points(
            size=n_in_bin,
            rng=rng,
        )
        geom = pts.iloc[0]
        if geom.geom_type == "MultiPoint":
            coords = np.array([(pt.x, pt.y) for pt in geom.geoms])
        else:
            coords = np.array([[geom.x, geom.y]])
        collected.append(coords)
 
    if not collected:
        return np.empty((0, 2))
 
    result = np.vstack(collected)
 
    # warn if we lost points due to degenerate shells
    if len(result) < n_points:
        import warnings
        warnings.warn(
            f"sample_points_outside_polygon: requested {n_points} points "
            f"but only placed {len(result)} due to degenerate shells. "
            f"Consider reducing n_bins or max_dist."
        )
 
    return result[:, 0], result[:, 1]








