"""
Input/Output operations for simulation data.

This module handles saving and loading simulation results in various formats,
including SpatialData, Zarr, and standard formats.
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional, Dict, Any
import numpy as np
import pandas as pd
import geopandas as gpd
import scipy.sparse as sp

try:
    import spatialdata as sd
    from spatialdata.models import ShapesModel, PointsModel, TableModel
    from anndata import AnnData
    HAS_SPATIALDATA = True
except ImportError:
    HAS_SPATIALDATA = False
    sd = None


def _ensure_categorical(df: pd.DataFrame, cols: list[str]) -> None:
    """Convert specified columns to categorical dtype if not already."""
    for c in cols:
        if c in df.columns and not isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype("category")


def save_as_spatialdata(
    cell_gdf: gpd.GeoDataFrame,
    trs_df: pd.DataFrame,
    gpar_df: pd.DataFrame,
    count_array: np.ndarray,
    out_path: str | Path,
    overwrite: bool = True,
    # Column mappings
    cell_id_col: str = "cell_id",
    cell_geom_col: str = "cell_geometry",
    nuc_geom_col: str = "nucleus_geometry",
    gene_col: str = "feature_name",
    x_col: str = "x_location",
    y_col: str = "y_location",
    z_col: str = "z_location",
    # Element names
    shapes_key_cells: str = "cells",
    shapes_key_nuclei: str = "nuclei",
    points_key_transcripts: str = "transcripts",
    table_key_counts: str = "counts",
    table_key_gene_params: str = "gene_params",
    table_key_uns_metadata: str = "simulation_config",
    uns_metadata: Optional[dict] = None,
    add_gene_params_to_var: bool = True
) -> Any:
    """
    Save simulation results as SpatialData.
    
    Creates a SpatialData object containing:
    - Cell and nucleus shapes
    - Transcript point coordinates
    - Count matrix (as AnnData table)
    - Gene parameter table
    
    Parameters
    ----------
    cell_gdf : gpd.GeoDataFrame
        Cell data with geometries and metadata
    trs_df : pd.DataFrame
        Transcript data with locations and assignments
    gpar_df : pd.DataFrame
        Gene parameter table
    count_array : ndarray
        Count matrix (n_cells, n_genes)
    out_path : str or Path
        Output path for Zarr store
    overwrite : bool
        Whether to overwrite existing data
    cell_id_col : str
        Column name for cell IDs
    cell_geom_col : str
        Column name for cell geometries
    nuc_geom_col : str
        Column name for nucleus geometries
    gene_col : str
        Column name for gene identifiers
    x_col, y_col, z_col : str
        Column names for coordinates
    shapes_key_cells : str
        Key for cell shapes in SpatialData
    shapes_key_nuclei : str
        Key for nucleus shapes in SpatialData
    points_key_transcripts : str
        Key for transcript points in SpatialData
    table_key_counts : str
        Key for count table in SpatialData
    table_key_gene_params : str
        Key for gene parameters in SpatialData
    add_gene_params_to_var : bool
        Whether to add gene parameters to count table .var
        
    Returns
    -------
    SpatialData
        Created SpatialData object
        
    Raises
    ------
    ImportError
        If spatialdata is not installed
    KeyError
        If required columns are missing
    ValueError
        If data dimensions don't match
    """
    if not HAS_SPATIALDATA:
        raise ImportError(
            "spatialdata is required for this function. "
            "Install with: pip install spatialdata"
        )
    
    out_path = Path(out_path)
    
    # ========== Shapes (cells + nuclei) ==========
    if cell_id_col not in cell_gdf.columns:
        raise KeyError(f"cell_gdf missing column: {cell_id_col}")
    if cell_geom_col not in cell_gdf.columns or nuc_geom_col not in cell_gdf.columns:
        raise KeyError(
            f"cell_gdf must contain {cell_geom_col} and {nuc_geom_col}"
        )
    
    idx = cell_gdf[cell_id_col].astype(str).to_numpy()
    
    # Cell shapes
    cells_shapes = gpd.GeoDataFrame(
        cell_gdf.drop(columns=[cell_geom_col, nuc_geom_col], errors="ignore").copy(),
        geometry=cell_gdf[cell_geom_col],
    )
    cells_shapes.index = idx
    cells_shapes = ShapesModel.parse(cells_shapes)
    
    # Nucleus shapes
    nuclei_shapes = gpd.GeoDataFrame(
        cell_gdf.drop(columns=[cell_geom_col, nuc_geom_col], errors="ignore").copy(),
        geometry=cell_gdf[nuc_geom_col],
    )
    nuclei_shapes.index = idx
    nuclei_shapes = ShapesModel.parse(nuclei_shapes)
    
    # ========== Points (transcripts) ==========
    for c in [cell_id_col, gene_col, x_col, y_col]:
        if c not in trs_df.columns:
            raise KeyError(f"trs_df missing column: {c}")
    
    pts_df = trs_df.copy()
    pts_df[cell_id_col] = pts_df[cell_id_col].astype(str)
    
    _ensure_categorical(pts_df, [gene_col, cell_id_col])
    
    coord_map = {"x": x_col, "y": y_col}
    if z_col in pts_df.columns:
        coord_map["z"] = z_col
    
    points = PointsModel.parse(
        pts_df,
        coordinates=coord_map,
        feature_key=gene_col,
        instance_key=cell_id_col,
    )
    
    # ========== Table (counts) ==========
    counts = np.asarray(count_array)
    n_cells, n_genes = counts.shape
    
    cell_ids = cell_gdf[cell_id_col].astype(str).to_numpy()
    if len(cell_ids) != n_cells:
        raise ValueError(
            f"count_array has {n_cells} cells, "
            f"but cell_gdf has {len(cell_ids)} cell IDs"
        )
    
    if gpar_df is not None and gene_col in gpar_df.columns:
        gene_ids = gpar_df[gene_col].astype(str).to_numpy()
    else:
        gene_ids = np.array([f"gene_{j}" for j in range(n_genes)], dtype=str)
    
    if len(gene_ids) != n_genes:
        raise ValueError(
            f"count_array has {n_genes} genes, "
            f"but gene_ids has {len(gene_ids)} entries"
        )
    
    X = sp.csr_matrix(counts) if not sp.issparse(counts) else counts.tocsr()
    
    obs = pd.DataFrame(index=cell_ids)
    obs["instance_id"] = cell_ids
    obs["region"] = shapes_key_cells
    
    var = pd.DataFrame(index=gene_ids)
    
    adata = AnnData(X=X, obs=obs, var=var)

    if uns_metadata is not None:
        adata.uns[table_key_uns_metadata] = uns_metadata

    adata = TableModel.parse(
        adata,
        region=shapes_key_cells,
        region_key="region",
        instance_key="instance_id",
    )
    
    # ========== Gene parameters table ==========
    tables: Dict[str, AnnData] = {table_key_counts: adata}
    
    if gpar_df is not None:
        gpar = gpar_df.copy()
        if gene_col not in gpar.columns:
            raise KeyError(f"gpar_df missing {gene_col}")
        gpar[gene_col] = gpar[gene_col].astype(str)
        
        # Gene parameter table
        gp_obs = gpar.set_index(gene_col)
        gp_adata = AnnData(
            X=np.zeros((gp_obs.shape[0], 0), dtype=np.float32),
            obs=gp_obs
        )
        gp_adata = TableModel.parse(gp_adata)
        tables[table_key_gene_params] = gp_adata
        
        # Optionally add to counts.var
        if add_gene_params_to_var:
            aligned = gp_obs.reindex(gene_ids)
            if aligned.isnull().any().any():
                missing = pd.isna(aligned.index)
                if missing.any():
                    raise ValueError(
                        "Gene parameter alignment failed (NA gene IDs)"
                    )
            adata.var = adata.var.join(aligned, how="left")
    
    # ========== Build and write SpatialData ==========
    sdata = sd.SpatialData(
        shapes={shapes_key_cells: cells_shapes, shapes_key_nuclei: nuclei_shapes},
        points={points_key_transcripts: points},
        tables=tables,
    )
    
    sdata.write(out_path, overwrite=overwrite)
    
    return sdata


def save_simulation_simple(
    cell_gdf: gpd.GeoDataFrame,
    trs_df: pd.DataFrame,
    gpar_df: pd.DataFrame,
    count_array: np.ndarray,
    out_dir: str | Path,
    prefix: str = "simulation",
) -> Dict[str, Path]:
    """
    Save simulation results as separate files (CSV, NPY, GeoJSON).
    
    This is a simpler alternative to SpatialData for when you just want
    standard file formats.
    
    Parameters
    ----------
    cell_gdf : gpd.GeoDataFrame
        Cell data
    trs_df : pd.DataFrame
        Transcript data
    gpar_df : pd.DataFrame
        Gene parameters
    count_array : ndarray
        Count matrix
    out_dir : str or Path
        Output directory
    prefix : str
        Filename prefix
        
    Returns
    -------
    dict
        Paths to saved files
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    paths = {}
    
    # Save cell data - geopandas handles geometry to WKB conversion automatically
    cell_path = out_dir / f"{prefix}_cells.parquet"
    cell_gdf.to_parquet(cell_path)
    paths["cells"] = cell_path
    
    # Save transcript data
    trs_path = out_dir / f"{prefix}_transcripts.csv"
    trs_df.to_csv(trs_path, index=False)
    paths["transcripts"] = trs_path
    
    # Save gene parameters
    gpar_path = out_dir / f"{prefix}_gene_params.csv"
    gpar_df.to_csv(gpar_path, index=False)
    paths["gene_params"] = gpar_path
    
    # Save count matrix
    count_path = out_dir / f"{prefix}_counts.npy"
    np.save(count_path, count_array)
    paths["counts"] = count_path
    
    return paths


def load_simulation_simple(
    in_dir: str | Path,
    prefix: str = "simulation",
) -> Dict[str, Any]:
    """
    Load simulation results saved with save_simulation_simple.
    
    Parameters
    ----------
    in_dir : str or Path
        Input directory
    prefix : str
        Filename prefix
        
    Returns
    -------
    dict
        Dictionary with keys: cell_gdf, trs_df, gpar_df, count_array
    """
    in_dir = Path(in_dir)
    
    # Load cell data - geopandas handles WKB to geometry conversion automatically
    cell_gdf = gpd.read_parquet(in_dir / f"{prefix}_cells.parquet")
    
    # Load other data
    trs_df = pd.read_csv(in_dir / f"{prefix}_transcripts.csv")
    gpar_df = pd.read_csv(in_dir / f"{prefix}_gene_params.csv")
    count_array = np.load(in_dir / f"{prefix}_counts.npy")
    
    return {
        "cell_gdf": cell_gdf,
        "trs_df": trs_df,
        "gpar_df": gpar_df,
        "count_array": count_array,
    }
