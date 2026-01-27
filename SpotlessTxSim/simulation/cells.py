import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import MultiPoint, box
from shapely import voronoi_polygons

def nuclei_to_cells_voronoi(cell_gdf, d_cell):
    """
    Generate cell boundaries using Voronoi tessellation based on nuclei locations.
    
    Parameters
    ----------
    cell_gdf : geopandas.GeoDataFrame
        GeoDataFrame containing nuclei geometries.
    d_cell : float
        Buffer distance to expand nuclei for intersection with Voronoi cells.
        
    Returns
    -------
    geopandas.GeoDataFrame
        A new GeoDataFrame with an additional 'cell_geometry' column.
    """
    nuclei = cell_gdf.geometry.values
    centroids = [geom.centroid for geom in nuclei]

    # Bounding box extended a bit so Voronoi cells are finite
    minx, miny, maxx, maxy = cell_gdf.total_bounds
    envelope = box(minx - d_cell, miny - d_cell,
                   maxx + d_cell, maxy + d_cell)

    # 1) Voronoi on centroids, ordered = same order as input points
    mp = MultiPoint(centroids)
    # Note: ensure shapely >= 2.0 for voronoi_polygons
    vor = voronoi_polygons(mp, extend_to=envelope, ordered=True)
    vor_cells = list(vor.geoms)

    assert len(vor_cells) == len(nuclei)

    cell_polys = []
    for nuc, vor_cell in zip(nuclei, vor_cells):
        expanded = nuc.buffer(d_cell)
        cell_poly = expanded.intersection(vor_cell)
        cell_polys.append(cell_poly)

    out = cell_gdf.copy()
    out["cell_geometry"] = cell_polys
    return out

def generate_celltypes(n_cells, cell_gdf, n_ct1=None):
    """
    Assign cell types to cells.
    
    Parameters
    ----------
    n_cells : int
        Total number of cells.
    cell_gdf : geopandas.GeoDataFrame
        GeoDataFrame containing cell information.
    n_ct1 : int, optional
        Number of cells to assign to cell type 1. 
        If None, defaults to half of n_cells.
        
    Returns
    -------
    geopandas.GeoDataFrame
        Updated GeoDataFrame with 'cell_type' column.
    """
    if n_ct1 is None:
        n_ct1 = int(n_cells / 2)
        
    n_ct2 = n_cells - n_ct1
    cell_types = np.array(["ct1"] * n_ct1 + ["ct2"] * n_ct2)
    np.random.shuffle(cell_types)
    cell_gdf["cell_type"] = cell_types
    return cell_gdf
