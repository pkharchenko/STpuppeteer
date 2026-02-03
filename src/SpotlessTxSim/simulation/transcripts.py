import numpy as np
import pandas as pd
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
    
def sample_points_outside_polygon(poly, n_points, rng, max_dist, batch_factor=2, min_batch=256):
    """
    Sample n_points in the ring: poly.buffer(max_dist) \ poly  (rejection sampling).
    Returns xs, ys arrays.
    """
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
