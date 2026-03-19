"""
10x Genomics format compatibility utilities for SpotlessTxSim.

This module provides utilities to ensure simulation outputs are compatible with
industry-standard 10x Genomics formats, specifically Xenium In Situ:

10x Xenium In Situ Format Specifications:
    
    transcripts.parquet - transcript-level data:
        - x_location: float, transcript x position (microns)
        - y_location: float, transcript y position (microns)
        - z_location: float (optional), transcript z position (microns)
        - feature_name: str, gene name
        - qv_score: float (optional), quality value (0-60, higher is better)
        - cell_id: int (optional), assigned cell ID or NaN if unassigned
    
    cells.parquet - cell-level metadata:
        - cell_id: int, unique cell identifier
        - x_centroid: float, cell centroid x position (microns)
        - y_centroid: float, cell centroid y position (microns)
        - z_centroid: float (optional), cell centroid z position (microns)
        - nucleus_area: float (optional), nucleus area (µm²)
        - cell_area: float (optional), total cell area (µm²)
        - classification: str (optional), cell type annotation
    
    cell_boundaries.parquet - polygon boundaries:
        - cell_id: int, cell identifier
        - vertex_x: float array, x coordinates of polygon vertices
        - vertex_y: float array, y coordinates of polygon vertices

References:
    https://support.10xgenomics.com/spatial-gene-expression/software/pipelines/latest/output
    https://www.10xgenomics.com/products/xenium-in-situ
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, spmatrix

# Standard 10x Xenium column names - exact match to spaceranger output
XENIUM_TRANSCRIPTS_COLUMNS = {
    "x_location": "x_location",           # X coordinate (microns)
    "y_location": "y_location",           # Y coordinate (microns)
    "z_location": "z_location",           # Z coordinate (microns, optional)
    "feature_name": "feature_name",       # Gene name
    "cell_id": "cell_id",                 # Cell ID (int64, optional for unassigned)
    "qv_score": "qv_score",               # Quality score 0-60 (optional)
}

XENIUM_CELLS_COLUMNS = {
    "cell_id": "cell_id",                 # Cell ID
    "x_centroid": "x_centroid",           # X centroid (microns)
    "y_centroid": "y_centroid",           # Y centroid (microns)
    "z_centroid": "z_centroid",           # Z centroid (microns, optional)
    "nucleus_area": "nucleus_area",       # Nucleus area (µm²)
    "cell_area": "cell_area",             # Cell area (µm²)
    "classification": "classification",   # Cell type (optional)
}


def convert_to_xenium_transcripts(
    trs_df: pd.DataFrame,
    cell_id_col: str = "cell_id",
    feature_col: str = "feature_name",
    x_col: str = "x",
    y_col: str = "y",
    z_col: Optional[str] = "z",
    qv_score_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Convert transcript dataframe to 10x Xenium format.
    
    Parameters
    ----------
    trs_df : pd.DataFrame
        Transcript dataframe with at minimum x, y, feature columns.
    cell_id_col : str, optional
        Column name for cell_id in input (default: "cell_id").
    feature_col : str, optional
        Column name for feature names in input (default: "feature_name").
    x_col : str, optional
        Column name for x coordinates in input (default: "x").
    y_col : str, optional
        Column name for y coordinates in input (default: "y").
    z_col : str, optional
        Column name for z coordinates in input (default: "z").
        If None, z_location is omitted from output.
    qv_score_col : str, optional
        Column name for quality scores in input (default: None).
        If None, qv_score is omitted from output.
    
    Returns
    -------
    pd.DataFrame
        Transcript dataframe in 10x Xenium format with columns:
        [x_location, y_location, z_location?, feature_name, qv_score?, cell_id?]
    
    Examples
    --------
    >>> trs_df = pd.DataFrame({
    ...     'x': [10.5, 20.3], 'y': [15.2, 25.1],
    ...     'feature_name': ['BRCA1', 'TP53'], 'cell_id': [1, 1]
    ... })
    >>> xenium_trs = convert_to_xenium_transcripts(trs_df)
    >>> xenium_trs.columns
    Index(['x_location', 'y_location', 'z_location', 'feature_name', 'cell_id'], dtype='object')
    """
    output = pd.DataFrame()
    
    # Required columns - preserve numeric precision
    output["x_location"] = trs_df[x_col].astype(float)
    output["y_location"] = trs_df[y_col].astype(float)
    
    # Optional z coordinate
    if z_col is not None and z_col in trs_df.columns:
        output["z_location"] = trs_df[z_col].astype(float)
    
    # Feature name (gene)
    output["feature_name"] = trs_df[feature_col].astype(str)
    
    # Quality score (0-60 scale, higher = better)
    if qv_score_col is not None and qv_score_col in trs_df.columns:
        output["qv_score"] = trs_df[qv_score_col].astype(float)
    
    # Cell assignment (optional, may be unassigned)
    if cell_id_col in trs_df.columns:
        output["cell_id"] = trs_df[cell_id_col].astype("Int64")  # nullable int
    
    return output


def convert_to_xenium_cells(
    cell_gdf: gpd.GeoDataFrame,
    cell_id_col: str = "cell_id",
    centroid_x_col: Optional[str] = None,
    centroid_y_col: Optional[str] = None,
    centroid_z_col: Optional[str] = None,
    cell_type_col: Optional[str] = None,
    nucleus_area_col: Optional[str] = None,
    cell_area_col: Optional[str] = None,
    use_geometry: bool = True,
) -> pd.DataFrame:
    """
    Convert cell dataframe to 10x Xenium format.
    
    Parameters
    ----------
    cell_gdf : gpd.GeoDataFrame
        Cell GeoDataFrame with geometry column and cell metadata.
    cell_id_col : str, optional
        Column name for cell identifiers (default: "cell_id").
    centroid_x_col : str, optional
        Column name for centroid x (default: None, computes from geometry).
    centroid_y_col : str, optional
        Column name for centroid y (default: None, computes from geometry).
    centroid_z_col : str, optional
        Column name for centroid z (default: None, omits from output).
    cell_type_col : str, optional
        Column name for cell type classification (default: None).
    nucleus_area_col : str, optional
        Column name for nucleus area in µm² (default: None, computes from geometry).
    cell_area_col : str, optional
        Column name for cell area in µm² (default: None, computes from geometry).
    use_geometry : bool, optional
        If True, extract centroids and areas from geometry column (default: True).
    
    Returns
    -------
    pd.DataFrame
        Cell dataframe in 10x Xenium format with columns:
        [cell_id, x_centroid, y_centroid, z_centroid?, 
         nucleus_area?, cell_area?, classification?]
    
    Examples
    --------
    >>> from shapely.geometry import Polygon
    >>> cell_gdf = gpd.GeoDataFrame({
    ...     'cell_id': [1, 2],
    ...     'cell_type': ['T cell', 'B cell'],
    ...     'geometry': [Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
    ...                  Polygon([(10, 0), (20, 0), (20, 10), (10, 10)])]
    ... })
    >>> xenium_cells = convert_to_xenium_cells(cell_gdf, cell_type_col='cell_type')
    >>> xenium_cells[['cell_id', 'x_centroid', 'y_centroid', 'classification']]
    """
    output = pd.DataFrame()
    
    # Cell ID (required)
    output["cell_id"] = cell_gdf[cell_id_col].astype("Int64")
    
    # Centroid coordinates
    if use_geometry and cell_gdf.geometry is not None:
        output["x_centroid"] = cell_gdf.geometry.centroid.x.astype(float)
        output["y_centroid"] = cell_gdf.geometry.centroid.y.astype(float)
    else:
        if centroid_x_col is not None and centroid_x_col in cell_gdf.columns:
            output["x_centroid"] = cell_gdf[centroid_x_col].astype(float)
        if centroid_y_col is not None and centroid_y_col in cell_gdf.columns:
            output["y_centroid"] = cell_gdf[centroid_y_col].astype(float)
    
    # Optional z centroid
    if centroid_z_col is not None and centroid_z_col in cell_gdf.columns:
        output["z_centroid"] = cell_gdf[centroid_z_col].astype(float)
    
    # Area (nucleus and cell area from polygon)
    if use_geometry and cell_gdf.geometry is not None:
        # In SpotlessTxSim, geometry contains the cell boundary
        output["nucleus_area"] = cell_gdf.geometry.area.astype(float)
        # cell_area is total area, nucleus_area is nucleus
        # In simulation, we treat them the same (nucleus is dominant)
        output["cell_area"] = cell_gdf.geometry.area.astype(float)
    else:
        if nucleus_area_col is not None and nucleus_area_col in cell_gdf.columns:
            output["nucleus_area"] = cell_gdf[nucleus_area_col].astype(float)
        if cell_area_col is not None and cell_area_col in cell_gdf.columns:
            output["cell_area"] = cell_gdf[cell_area_col].astype(float)
    
    # Cell type classification
    if cell_type_col is not None and cell_type_col in cell_gdf.columns:
        output["classification"] = cell_gdf[cell_type_col].astype(str)
    
    return output


def save_xenium_format(
    cell_gdf: gpd.GeoDataFrame,
    trs_df: pd.DataFrame,
    gpar_df: Optional[pd.DataFrame] = None,
    count_array: Optional[spmatrix | np.ndarray] = None,
    out_dir: str | Path = ".",
    prefix: str = "simulation",
    add_qv_score: bool = True,
    save_boundaries: bool = True,
) -> dict:
    """
    Save simulation in 10x Xenium format.
    
    Creates parquet files compatible with 10x Xenium spaceranger pipeline:
    - {prefix}_transcripts.parquet: All transcripts with optional cell assignments
    - {prefix}_cells.parquet: Cell metadata and centroids
    - {prefix}_cell_boundaries.parquet: Cell boundary polygons (optional)
    
    Parameters
    ----------
    cell_gdf : gpd.GeoDataFrame
        Cell GeoDataFrame with geometry column (polygon boundaries).
    trs_df : pd.DataFrame
        Transcript dataframe with x, y, feature_name, cell_id columns.
    gpar_df : pd.DataFrame, optional
        Gene parameter dataframe with feature metadata (default: None).
    count_array : sparse matrix or array, optional
        Feature x cell count matrix (not saved in basic Xenium format).
        Included for compatibility, typically not used with transcript lists.
    out_dir : str or Path, optional
        Output directory (default: ".").
    prefix : str, optional
        Output file prefix (default: "simulation").
        E.g., prefix="sample_01" creates:
            - sample_01_transcripts.parquet
            - sample_01_cells.parquet
    add_qv_score : bool, optional
        If True, add random quality scores to transcripts (default: True).
    save_boundaries : bool, optional
        If True, save cell_boundaries.parquet with polygon coordinates
        (default: True).
    
    Returns
    -------
    dict
        Dictionary with keys: 'transcripts', 'cells', 'boundaries' (opt)
        Maps to Path objects for saved files.
    
    Examples
    --------
    >>> from pathlib import Path
    >>> out_dir = Path("xenium_output")
    >>> paths = save_xenium_format(
    ...     cell_gdf, trs_df, out_dir=out_dir, prefix="sample_01"
    ... )
    >>> paths['transcripts']
    PosixPath('xenium_output/sample_01_transcripts.parquet')
    
    # Creates standard 10x Xenium output structure
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    saved_files = {}
    
    # Convert transcripts to Xenium format
    # Simulator produces x_location / y_location / z_location; fall back to
    # legacy "x"/"y"/"z" names for externally-supplied dataframes.
    def _col(preferred, fallback, df):
        if preferred in df.columns:
            return preferred
        if fallback in df.columns:
            return fallback
        return None

    x_col_name = _col("x_location", "x", trs_df)
    y_col_name = _col("y_location", "y", trs_df)
    z_col_name = _col("z_location", "z", trs_df)

    if x_col_name is None or y_col_name is None:
        raise KeyError(
            "trs_df must contain 'x_location'/'y_location' (or 'x'/'y') columns."
        )

    xenium_trs = convert_to_xenium_transcripts(
        trs_df,
        cell_id_col="cell_id" if "cell_id" in trs_df.columns else None,
        feature_col="feature_name" if "feature_name" in trs_df.columns else trs_df.columns[2],
        x_col=x_col_name,
        y_col=y_col_name,
        z_col=z_col_name,
    )
    
    # Optionally add quality scores
    if add_qv_score and ("qv_score" not in xenium_trs.columns or xenium_trs["qv_score"].isna().all()):
        # Simulate quality scores from 0-60 (typical Xenium range)
        # Use gamma distribution to simulate realistic QV distribution
        xenium_trs["qv_score"] = np.random.gamma(shape=2.0, scale=10, size=len(xenium_trs))
        xenium_trs["qv_score"] = xenium_trs["qv_score"].clip(0, 60)
    
    # Save transcripts
    trs_path = out_dir / f"{prefix}_transcripts.parquet"
    xenium_trs.to_parquet(trs_path, index=False, compression="snappy")
    saved_files["transcripts"] = trs_path
    print(f"✓ Saved transcripts: {trs_path} ({len(xenium_trs):,} transcripts)")
    
    # Convert cells to Xenium format
    xenium_cells = convert_to_xenium_cells(
        cell_gdf,
        cell_id_col="cell_id" if "cell_id" in cell_gdf.columns else cell_gdf.index.name or "cell_id",
    )
    
    # Save cells
    cells_path = out_dir / f"{prefix}_cells.parquet"
    xenium_cells.to_parquet(cells_path, index=False, compression="snappy")
    saved_files["cells"] = cells_path
    print(f"✓ Saved cells: {cells_path} ({len(xenium_cells):,} cells)")
    
    # Save cell boundaries (polygon coordinates)
    if save_boundaries:
        boundaries = _extract_polygon_vertices(cell_gdf)
        if boundaries is not None and len(boundaries) > 0:
            bounds_path = out_dir / f"{prefix}_cell_boundaries.parquet"
            boundaries.to_parquet(bounds_path, index=False, compression="snappy")
            saved_files["boundaries"] = bounds_path
            print(f"✓ Saved cell boundaries: {bounds_path} ({len(boundaries):,} vertices)")
    
    # Print summary statistics
    print(f"\n10x Xenium format summary:")
    print(f"  Total transcripts: {len(xenium_trs):,}")
    print(f"  Total cells: {len(xenium_cells):,}")
    if "feature_name" in xenium_trs.columns:
        n_features = xenium_trs["feature_name"].nunique()
        print(f"  Total features: {n_features:,}")
    if "cell_id" in xenium_trs.columns:
        assigned = xenium_trs["cell_id"].notna().sum()
        unassigned = xenium_trs["cell_id"].isna().sum()
        if unassigned > 0:
            print(f"  Assigned transcripts: {assigned:,} ({100*assigned/len(xenium_trs):.1f}%)")
            print(f"  Unassigned transcripts: {unassigned:,} ({100*unassigned/len(xenium_trs):.1f}%)")
    
    return saved_files


def _extract_polygon_vertices(
    gdf: gpd.GeoDataFrame,
    cell_id_col: str = "cell_id",
) -> Optional[pd.DataFrame]:
    """
    Extract polygon vertex coordinates from GeoDataFrame.
    
    Converts polygon boundaries into a table format compatible with
    10x Xenium cell_boundaries.parquet format.
    
    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        GeoDataFrame with polygon geometries.
    cell_id_col : str, optional
        Column name for cell identifiers (default: "cell_id").
    
    Returns
    -------
    pd.DataFrame or None
        Dataframe with columns [cell_id, vertex_x, vertex_y, vertex_index]
        mapping each polygon vertex to its cell.
        Returns None if no valid geometries found.
    
    Examples
    --------
    >>> from shapely.geometry import Polygon
    >>> gdf = gpd.GeoDataFrame({
    ...     'cell_id': [1, 2],
    ...     'geometry': [Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
    ...                  Polygon([(2, 0), (3, 0), (3, 1), (2, 1)])]
    ... })
    >>> bounds = _extract_polygon_vertices(gdf)
    >>> bounds.shape
    (8, 4)  # 4 vertices per polygon × 2 polygons
    """
    if gdf.geometry is None or gdf.geometry.empty:
        warnings.warn("No valid geometries found in GeoDataFrame")
        return None
    
    rows = []
    for idx, row in gdf.iterrows():
        geom = row.geometry
        cell_id = row[cell_id_col] if cell_id_col in gdf.columns else idx
        
        if geom is None or geom.is_empty:
            continue
        
        # Handle Polygon and MultiPolygon
        if hasattr(geom, "exterior"):  # Polygon
            coords = list(geom.exterior.coords)
        elif hasattr(geom, "geoms"):  # MultiPolygon
            coords = []
            for poly in geom.geoms:
                coords.extend(list(poly.exterior.coords))
        else:
            continue
        
        # Extract vertices
        for vertex_idx, (x, y) in enumerate(coords):
            rows.append({
                "cell_id": cell_id,
                "vertex_x": float(x),
                "vertex_y": float(y),
                "vertex_index": vertex_idx,
            })
    
    return pd.DataFrame(rows) if rows else None
