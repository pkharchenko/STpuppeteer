import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import shapely


def classify_leakage(
    trs_df: pd.DataFrame,
    cell_gdf: pd.DataFrame,
    gpar_df: "pd.DataFrame | None",
    rng: np.random.Generator,
) -> np.ndarray:
    """Per-transcript Bernoulli leak indicator using STpuppeteer's union rule.

    For each transcript, the effective leak probability is

        p_eff = 1 - (1 - p_celltype) * (1 - p_gene)

    where ``p_celltype`` is read from ``cell_gdf["leakage_percentage"]``
    (indexed by ``cell_id``) and ``p_gene`` from ``gpar_df["gene_leakage"]``
    (indexed by ``feature_name``). Missing entries default to 0.

    This is the vectorised implementation that previously lived inline in
    :meth:`SpotlessSimulator.simulate_transcript_locations`; extracted here
    so consumers using STpuppeteer for emission decisions only (e.g. xeSim
    integration via ``emission_stpuppeteer``) can call the same logic
    without going through the full simulator pipeline.

    Parameters
    ----------
    trs_df : pd.DataFrame
        Long transcript table with at least ``cell_id`` and ``feature_name``
        columns (output of :func:`counts_to_transcript_df`).
    cell_gdf : pd.DataFrame
        Per-cell table with ``cell_id`` and ``leakage_percentage`` columns.
    gpar_df : pd.DataFrame or None
        Gene-parameter table with ``feature_name`` and ``gene_leakage``
        columns. Pass ``None`` to disable the per-gene contribution
        (equivalent to ``gene_leakage = 0`` for every gene).
    rng : np.random.Generator
        NumPy random generator (use ``np.random.default_rng(seed)``).

    Returns
    -------
    np.ndarray of shape (len(trs_df),), dtype bool
        ``True`` where the transcript leaked.
    """
    n_tr = len(trs_df)
    if n_tr == 0:
        return np.zeros(0, dtype=bool)

    # Per-gene leakage from gpar_df["gene_leakage"]; default to 0 when
    # gpar_df is not provided or doesn't carry the column.
    if gpar_df is not None and "gene_leakage" in gpar_df.columns:
        gene_leak_series = gpar_df.set_index("feature_name")["gene_leakage"]
        p_gene = trs_df["feature_name"].map(gene_leak_series).fillna(0.0).values.astype(float)
    else:
        p_gene = np.zeros(n_tr, dtype=float)

    # Per-transcript celltype leakage from cell_gdf["leakage_percentage"].
    leak_series = cell_gdf.set_index("cell_id")["leakage_percentage"]
    p_ct = trs_df["cell_id"].map(leak_series).fillna(0.0).values.astype(float)

    # Union rule + single Bernoulli draw for the whole table.
    p_eff = 1.0 - (1.0 - p_ct) * (1.0 - p_gene)
    return rng.random(n_tr) < p_eff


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
    Sample n_points in the ring: poly.buffer(max_dist).difference(poly)  (rejection sampling).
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
    coverage: float = 0.97,
    n_bins: int = 20,
) -> np.ndarray:
    """
    Archived version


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
        Number of distance bins. Default 20.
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
    """archived other attempt
        d_c      = bin_centers[bid - 1]
        # 1 buffer op; sample uniformly on the buffered boundary
        boundary = poly.buffer(d_c).boundary
        t_vals   = rng.uniform(0.0, boundary.length, size=n_bin)
        pts      = shapely.line_interpolate_point(boundary, t_vals)   # vectorised
        coords   = shapely.get_coordinates(pts)
        xs[mask_idx] = coords[:, 0]
        ys[mask_idx] = coords[:, 1]

    return xs, ys
    """

def batch_sample_in_polygons(
    polys: list,
    n_per_poly: np.ndarray,
    rng: np.random.Generator,
) -> tuple:
    """
    Sample points inside multiple polygons simultaneously using STRtree.

    Replaces a per-cell loop of ``sample_points_in_polygon`` calls with a
    single batched operation over all cells at once.

    Parameters
    ----------
    polys : list of Polygon
        Cell polygons in order.
    n_per_poly : array-like of int
        Number of points required per polygon.
    rng : np.random.Generator

    Returns
    -------
    (xs, ys) : 1-D arrays concatenated in polygon order.
    """
    from shapely.strtree import STRtree

    n_per_poly = np.asarray(n_per_poly, dtype=int)
    if int(n_per_poly.sum()) == 0:
        return np.empty(0), np.empty(0)

    tree = STRtree(polys)
    all_bounds = shapely.bounds(np.asarray(polys, dtype=object))
    gminx, gminy = all_bounds[:, 0].min(), all_bounds[:, 1].min()
    gmaxx, gmaxy = all_bounds[:, 2].max(), all_bounds[:, 3].max()

    total_area = sum(p.area for p in polys)
    bbox_area  = (gmaxx - gminx) * (gmaxy - gminy)
    fill_factor = total_area / (bbox_area + 1e-9)
    batch_factor = max(4, int(1.0 / fill_factor) + 1)

    collected_x = [[] for _ in polys]
    collected_y = [[] for _ in polys]
    n_collected  = np.zeros(len(polys), dtype=int)

    while not np.all(n_collected >= n_per_poly):
        needed = int((n_per_poly - n_collected).clip(0).sum())
        k = max(needed * batch_factor, 512)
        xp = rng.uniform(gminx, gmaxx, size=k)
        yp = rng.uniform(gminy, gmaxy, size=k)
        pts = shapely.points(xp, yp)
        pt_idx, poly_idx = tree.query(pts, predicate="within")

        for pi in np.unique(poly_idx):
            quota = int(n_per_poly[pi]) - int(n_collected[pi])
            if quota <= 0:
                continue
            mask = poly_idx == pi
            take = min(int(mask.sum()), quota)
            chosen = pt_idx[mask][:take]
            collected_x[pi].extend(xp[chosen].tolist())
            collected_y[pi].extend(yp[chosen].tolist())
            n_collected[pi] += take

    xs = np.concatenate([np.asarray(c) for c in collected_x])
    ys = np.concatenate([np.asarray(c) for c in collected_y])
    return xs, ys


def batch_sample_outside_polygons(
    polys: list,
    n_per_poly: np.ndarray,
    max_dists: np.ndarray,
    rng: np.random.Generator,
    coverage: float = 0.97,
    n_bins: int = 10
) -> tuple:
    """
    Sample leaked points outside multiple polygons at once.

    Distances are sampled from Exp(λ) per cell, then for each distance bin
    all active cells' shells are computed with **vectorised** ``shapely.buffer``
    (one C-level call per bin level rather than one per cell), and points are
    batch-assigned via STRtree.

    Python-level buffer calls: ``2 × n_bins`` (regardless of n_active cells).
    GEOS-level work is unchanged but Python overhead is eliminated.

    Parameters
    ----------
    polys : list of Polygon
    n_per_poly : array-like of int
    max_dists : array-like of float  (per-cell maximum diffusion distance)
    rng : np.random.Generator
    coverage : float
    n_bins : int   (default 10; reduces per-cell buffer ops vs 20-bin original)

    Returns
    -------
    (xs, ys) : 1-D arrays concatenated in polygon order (cells with n=0 contribute nothing).
    """
    n_per_poly = np.asarray(n_per_poly, dtype=int)
    max_dists  = np.asarray(max_dists,  dtype=float)
    active     = np.where(n_per_poly > 0)[0]
    if len(active) == 0:
        return np.empty(0), np.empty(0)

    polys_arr = np.asarray(polys, dtype=object)
    act_polys = polys_arr[active]
    act_max_d = max_dists[active]
    act_n     = n_per_poly[active]
    lambdas   = -np.log(1.0 - coverage) / act_max_d

    # ── 1. Sample distances per active cell (truncated Exp via inverse CDF) ─
    offsets = np.concatenate([[0], np.cumsum(act_n)])
    total   = int(act_n.sum())
    all_distances = np.empty(total, dtype=float)
    for k, (lam, n_k) in enumerate(zip(lambdas, act_n)):
        u = rng.uniform(0.0, 1.0, size=n_k)
        all_distances[offsets[k]:offsets[k + 1]] = -np.log(1.0 - u * coverage) / lam

    # ── 2. Bin per cell (relative bin fraction of each cell's max_dist) ─────
    all_bin_ids = np.empty(total, dtype=int)
    for k, (max_d, n_k) in enumerate(zip(act_max_d, act_n)):
        edges = np.linspace(0, max_d, n_bins + 1)
        d_k   = all_distances[offsets[k]:offsets[k + 1]]
        all_bin_ids[offsets[k]:offsets[k + 1]] = np.clip(
            np.digitize(d_k, edges, right=False), 1, n_bins
        )

    # ── 3. For each bin level: vectorised buffer → boundary interpolation ───
    # Bin-centre fraction for placement: d_c_frac = (bid - 0.5) / n_bins
    collected_x = [[] for _ in polys]
    collected_y = [[] for _ in polys]

    for bid in range(1, n_bins + 1):
        # Active cells that have transcripts in this bin
        has_bin_k    = []
        has_bin_orig = []
        has_bin_cnt  = []
        for k, orig_i in enumerate(active):
            cnt = int((all_bin_ids[offsets[k]:offsets[k + 1]] == bid).sum())
            if cnt > 0:
                has_bin_k.append(k)
                has_bin_orig.append(orig_i)
                has_bin_cnt.append(cnt)

        if not has_bin_k:
            continue

        hk   = np.array(has_bin_k)
        horig = np.array(has_bin_orig)
        hcnt  = np.array(has_bin_cnt)

        # Per-cell bin-centre distance (shared shell for angular placement)
        d_centers = act_max_d[hk] * (bid - 0.5) / n_bins

        # 1 Python buffer call per bin — places points on the bin-center ring
        bin_boundaries = shapely.boundary(shapely.buffer(act_polys[hk], d_centers))
        boundary_lens  = shapely.length(bin_boundaries)

        # Vectorised boundary interpolation, then radial displacement to each
        # transcript's actual sampled distance (continuous, exponential-distributed)
        for j, (k_j, orig_i, cnt, bnd, blen, d_c) in enumerate(
            zip(hk, horig, hcnt, bin_boundaries, boundary_lens, d_centers)
        ):
            # Angular position on the bin-center shell
            t_vals = rng.uniform(0.0, blen, size=cnt)
            pts    = shapely.line_interpolate_point(bnd, t_vals)
            coords = shapely.get_coordinates(pts)          # (cnt, 2)

            # Actual distances for these transcripts (drawn from truncated Exp)
            cell_slice = slice(offsets[k_j], offsets[k_j + 1])
            d_actuals  = all_distances[cell_slice][all_bin_ids[cell_slice] == bid]

            # Outward unit vector: centroid → ring point
            cx, cy = act_polys[k_j].centroid.x, act_polys[k_j].centroid.y
            dx = coords[:, 0] - cx
            dy = coords[:, 1] - cy
            nrm = np.sqrt(dx * dx + dy * dy)
            nrm[nrm == 0.0] = 1.0          # guard: point coincides with centroid
            dx /= nrm
            dy /= nrm

            # Shift each point from d_c to d_actual along its outward ray
            delta = d_actuals - d_c
            coords[:, 0] += delta * dx
            coords[:, 1] += delta * dy

            collected_x[orig_i].extend(coords[:, 0].tolist())
            collected_y[orig_i].extend(coords[:, 1].tolist())

    xs_parts = [np.asarray(collected_x[i]) for i in range(len(polys)) if collected_x[i]]
    ys_parts = [np.asarray(collected_y[i]) for i in range(len(polys)) if collected_y[i]]
    if not xs_parts:
        return np.empty(0), np.empty(0)
    return np.concatenate(xs_parts), np.concatenate(ys_parts)








