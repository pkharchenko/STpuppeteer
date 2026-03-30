"""
Main simulation orchestrator for SpotlessTxSim.

This module provides the high-level SpotlessSimulator class that coordinates
all aspects of spatial transcriptomics simulation by delegating to specialized
modules.
"""

from __future__ import annotations
from typing import Optional, List, Dict, Any
from collections import defaultdict
import numpy as np
import pandas as pd
import geopandas as gpd
from pathlib import Path
from shapely.geometry import Polygon

from .config import SimulationConfig
from .cells import (
    generate_celltypes
)
from .morphology import (
    generate_nuc_polygons,
    generate_nuclei_by_celltype,
    get_expansion_radius,
    nuclei_to_cells_voronoi
)
from .spatial_patterns import (
    place_cluster,
    place_chain,
    place_ring,
    compute_orientations,
    sample_outside,
    get_background_point_pattern,
)
from .prototypes import (
    insert_prototypes,
    CellLayout
)
from .gene_params import generate_gene_parameters, sample_nb_counts
from .transcripts import (
    counts_to_transcript_df,
    sample_points_in_polygon,
    sample_points_outside_polygon,
    points_within_polygon
)
from .io import save_as_spatialdata, save_simulation_simple, load_simulation_simple
from .formats import save_xenium_format


class SpotlessSimulator:
    """
    Spatial transcriptomics simulator with NB expression and spatial leakage.
    
    This class orchestrates the simulation workflow:
    1. Generate or use provided nucleus polygons
    2. Select connected components
    3. Generate cell geometries via Voronoi
    4. Assign cell types
    5. Sample gene parameters
    6. Simulate transcript counts
    7. Simulate transcript locations with leakage
    
    Attributes
    ----------
    cfg : SimulationConfig
        Simulation configuration
    nuc_polygons : list of Polygon or None
        Nucleus polygons (generated or provided)
    cell_indices : ndarray or None
        Indices of selected cells
    cell_gdf : GeoDataFrame or None
        Cell data with geometries and metadata
    gpar_df : DataFrame or None
        Gene parameters (mu, theta per celltype)
    count_array : ndarray or None
        Transcript count matrix (n_cells, n_genes)
    trs_df : DataFrame or None
        Transcript locations and assignments
        
    Examples
    --------
    >>> from STpuppeteer.simulation import SimulationConfig, SpotlessSimulator
    >>> 
    >>> # Configure simulation
    >>> config = SimulationConfig(
    ...     n_cells=100,
    ...     n_celltype=3,
    ...     n_genes=300,
    ...     seed=42
    ... )
    >>> 
    >>> # Run simulation
    >>> sim = SpotlessSimulator(config)
    >>> sim.run_full_simulation()
    >>> 
    >>> # Access results
    >>> print(sim.cell_gdf.head())
    >>> print(sim.trs_df.head())
    >>> 
    >>> # Save results
    >>> sim.save_spatialdata("simulation_output.zarr")
    """
    
    def __init__(
        self,
        config: SimulationConfig,
        nuc_polygons: Optional[List[Polygon]] = None
    ):
        """
        Initialize simulator.
        
        Parameters
        ----------
        config : SimulationConfig
            Simulation configuration object
        nuc_polygons : list of Polygon, optional
            Pre-generated nucleus polygons. If None, will be generated.
        """
        self.cfg = config
        self.nuc_polygons = nuc_polygons
        
        # Results (populated by simulation methods)
        self.cell_indices: Optional[np.ndarray] = None
        self.cell_gdf: Optional[gpd.GeoDataFrame] = None
        self.gpar_df: Optional[pd.DataFrame] = None
        self.count_array: Optional[np.ndarray] = None
        self.trs_df: Optional[pd.DataFrame] = None
    
    def generate_gene_parameters(self, inplace: bool = True) -> Optional[pd.DataFrame]:
        """
        Generate gene-wise parameters (mu, theta) for all celltypes.
        
        Parameters
        ----------
        inplace : bool
            If True, store result in self.gpar_df and return None.
            If False, return DataFrame without storing.
            
        Returns
        -------
        pd.DataFrame or None
            Gene parameter table if inplace=False
        """
        gpar_df = generate_gene_parameters(
            n_genes=self.cfg.n_genes,
            n_markers=self.cfg.n_markers,
            marker_mu=self.cfg.marker_mu,
            marker_cv=self.cfg.marker_cv,
            hk_mu=self.cfg.hk_mu,
            hk_cv=self.cfg.hk_cv,
            silence_mu=self.cfg.silence_mu,
            silence_cv=self.cfg.silence_cv,
            theta_alpha=self.cfg.theta_alpha,
            theta_rate=self.cfg.theta_rate,
            seed=self.cfg.seed
        )
        
        if inplace:
            self.gpar_df = gpar_df
            return None
        return gpar_df
    
    def initialize_cells(
        self,
        prototype_instances: Optional[list] = None,
        inplace: bool = True
    ) -> Optional[gpd.GeoDataFrame]:
        """
        Initialize cell geometries and metadata.

        If prototype_instances are provided, prototype cells are inserted and
        background cells are sampled around them (Path A). Otherwise, falls
        back to fully-random generation (Path B).

        Parameters
        ----------
        prototype_instances : list of PrototypeSpecInstance or PrototypeSceneInstance, optional
            Prototype instances to insert. If None, standard generation is used.
        inplace : bool
            If True, store result in self.cell_gdf and return None.

        Returns
        -------
        gpd.GeoDataFrame or None
        """
        # ── Path A: prototype-aware generation ────────────────────────────
        if prototype_instances is not None:

            # max nucleus area across all cell types for Poisson disk spacing
            if self.cfg.celltype_morphology:
                max_area = max(
                    m.resolve(self.cfg.default_morphology).mean_area
                    for m in self.cfg.celltype_morphology.values()
                )
            else:
                max_area = self.cfg.default_morphology.resolve().mean_area

            layout = insert_prototypes(
                instances=prototype_instances,
                n_background=self.cfg.n_cells,
                canvas_size=self.cfg.canvas_size,
                ct_prop=self.cfg.celltype_proportion,
                max_area=max_area,
                celltype_morphology=self.cfg.celltype_morphology,
                default_morphology=self.cfg.default_morphology,
                continuity=self.cfg.continuity,
                fuzziness=self.cfg.fuzziness,
                d_cell_buffer=np.sqrt(max_area/np.pi)*0.5,
                seed=self.cfg.seed,
            )

            nuc_polygons = layout.nuc_polygons
            celltypes = layout.cell_type
            prototype_ids = layout.prototype_id

        # ── Path B: standard generation ───────────────────────────────────
        else:
            max_area = (
                max(
                    m.resolve(self.cfg.default_morphology).mean_area
                    for m in self.cfg.celltype_morphology.values()
                )
                if self.cfg.celltype_morphology
                else self.cfg.default_morphology.resolve().mean_area
            )

            if self.nuc_polygons is None:
                # 1. Sample centroid positions on a jittered hex grid
                centroids = get_background_point_pattern(
                    n_points=self.cfg.n_cells,
                    max_area=max_area,
                    canvas_size=self.cfg.canvas_size,
                    seed=self.cfg.seed,
                )
                # 2. Assign cell types spatially
                celltypes = generate_celltypes(
                    n_cells=self.cfg.n_cells,
                    ct_prop=self.cfg.celltype_proportion,
                    positions=centroids,
                    continuity=self.cfg.continuity,
                    fuzziness=self.cfg.fuzziness,
                    seed=self.cfg.seed,
                )
                # 3. Generate nuclei per cell type using MorphologySpec
                nuc_polygons = generate_nuclei_by_celltype(
                    positions=centroids,
                    cell_types=celltypes,
                    celltype_morphology=self.cfg.celltype_morphology,
                    default_morphology=self.cfg.default_morphology,
                    seed=self.cfg.seed,
                )
            else:
                if not self._validate_polygon_list(self.nuc_polygons):
                    raise ValueError(
                        "nuc_polygons must be a list of shapely Polygon objects"
                    )
                # Use provided polygons as-is; derive positions from centroids
                nuc_polygons = self.nuc_polygons
                positions = np.array(
                    [[p.centroid.x, p.centroid.y] for p in nuc_polygons]
                )
                celltypes = generate_celltypes(
                    n_cells=len(nuc_polygons),
                    ct_prop=self.cfg.celltype_proportion,
                    positions=positions,
                    continuity=self.cfg.continuity,
                    fuzziness=self.cfg.fuzziness,
                    seed=self.cfg.seed,
                )

            prototype_ids = np.zeros(len(nuc_polygons), dtype=int)

        # ── Shared: Voronoi → cell polygons ───────────────────────────────
        d_cells = get_expansion_radius(nuc_polygons=nuc_polygons, 
                                       celltype_labels=celltypes, 
                                       celltype_morphology=self.cfg.celltype_morphology, 
                                       default_morphology=self.cfg.default_morphology)

        nuc_polygons, cell_polygons = nuclei_to_cells_voronoi(nuc_polygons, d_cells=d_cells)
        self.nuc_polygons = nuc_polygons
        nuc_gs = gpd.GeoSeries(nuc_polygons)
        cell_gs = gpd.GeoSeries(cell_polygons)

        n_cells = len(nuc_polygons)

        cell_gdf = gpd.GeoDataFrame({
            "cell_id":          [f"cell_{i}" for i in range(1, n_cells + 1)],
            "celltype":         celltypes[:n_cells],
            "prototype_id":     prototype_ids[:n_cells],
            "centroid_x":       nuc_gs.centroid.x,
            "centroid_y":       nuc_gs.centroid.y,
            "nucleus_geometry": nuc_gs,
            "nucleus_area":     nuc_gs.area,
            "cell_geometry":    cell_gs,
            "cell_area":        cell_gs.area,
        }, geometry="nucleus_geometry")

        # scale factors within cell type
        cell_gdf["scale"] = (
            cell_gdf["cell_area"] /
            cell_gdf.groupby("celltype")["cell_area"].transform("mean")
        )
        cell_gdf["nuc_scale"] = (
            cell_gdf["nucleus_area"] /
            cell_gdf.groupby("celltype")["nucleus_area"].transform("mean")
        )

        if inplace:
            self.cell_gdf = cell_gdf
            return None
        return cell_gdf
    
    def simulate_counts(self, inplace: bool = True) -> Optional[np.ndarray]:
        """
        Simulate transcript counts from negative binomial distribution.
        
        Requires that cell_gdf and gpar_df have been initialized.
        
        Parameters
        ----------
        inplace : bool
            If True, store result in self.count_array and return None.
            If False, return array without storing.
            
        Returns
        -------
        ndarray or None
            Count matrix (n_cells, n_genes) if inplace=False
            
        Raises
        ------
        RuntimeError
            If cell_gdf or gpar_df not initialized
        """
        if self.cell_gdf is None:
            raise RuntimeError("Must run initialize_cells() first")
        if self.gpar_df is None:
            raise RuntimeError("Must run generate_gene_parameters() first")
        
        count_array = sample_nb_counts(
            gpar_df=self.gpar_df,
            cell_gdf=self.cell_gdf,
            celltype_col="celltype",
            scale_col="scale",
            celltypes=self.cfg.celltype_names,
            seed=self.cfg.seed, 
            total_counts=self.cfg.total_counts
        )
        
        if inplace:
            self.count_array = count_array
            return None
        return count_array
    
    def simulate_transcript_locations(
        self,
        leak_dist_factor: Optional[float] = None,
        inplace: bool = True
    ) -> Optional[pd.DataFrame]:
        """
        Simulate spatial locations of transcripts with optional leakage.
        
        For each transcript:
        1. Sample location within cell polygon
        2. With probability p_leak, relocate outside cell (within radius)
        3. Record whether it overlaps nucleus
        
        Parameters
        ----------
        leak_dist_factor : float, optional
            Multiplier for max leakage distance. If None, uses cfg.leak_dist_factor.
        inplace : bool
            If True, store result in self.trs_df and return None.
            If False, return DataFrame without storing.
            
        Returns
        -------
        pd.DataFrame or None
            Transcript data if inplace=False
            
        Raises
        ------
        RuntimeError
            If count_array or cell_gdf not initialized
        """
        if self.count_array is None:
            raise RuntimeError("Must run simulate_counts() first")
        if self.cell_gdf is None:
            raise RuntimeError("Must run initialize_cells() first")
        
        if leak_dist_factor is None:
            leak_dist_factor = self.cfg.leak_dist_factor
        
        rng = np.random.default_rng(self.cfg.seed)
        
        # Convert counts to transcript list
        trs_df = counts_to_transcript_df(
            counts=self.count_array,
            cell_ids=self.cell_gdf["cell_id"],
            gene_ids=self.gpar_df["feature_name"],
            prefix="tr_"
        )
        
        if len(trs_df) == 0:
            # No transcripts
            trs_df["x_location"] = []
            trs_df["y_location"] = []
            trs_df["z_location"] = []
            trs_df["overlaps_nucleus"] = []
            trs_df["is_leaked"] = []
            trs_df["celltype_sim"] = []
            
            if inplace:
                self.trs_df = trs_df
                return None
            return trs_df
        
        # Lookup table for geometries
        lut = self.cell_gdf.set_index("cell_id")[
            ["cell_geometry", "nucleus_geometry", "celltype"]
        ]
        
        n_tr = len(trs_df)
        x = np.empty(n_tr, float)
        y = np.empty(n_tr, float)
        z = rng.uniform(0, 1, size=n_tr)
        overlaps_nuc = np.empty(n_tr, bool)
        is_leaked = np.zeros(n_tr, dtype=bool)
        
        # Process each cell's transcripts
        for cell_id, idx in trs_df.groupby("cell_id", sort=False).indices.items():
            row = lut.loc[cell_id]
            cell_poly = row["cell_geometry"]
            nuc_poly = row["nucleus_geometry"]
            celltype = row["celltype"]
            
            # Get leakage probability
            p_leak = float(self.cfg.leakage_by_celltype.get(celltype, 0.0))
            p_leak = np.clip(p_leak, 0.0, 1.0)
            
            n_pts = len(idx)
            
            # Sample inside cell
            xs, ys = sample_points_in_polygon(cell_poly, n_pts, rng)
            in_nuc = points_within_polygon(xs, ys, nuc_poly)
            
            # Handle leakage
            if p_leak > 0:
                leak_mask = rng.random(n_pts) < p_leak
                n_leak = int(leak_mask.sum())
                
                if n_leak > 0:
                    # Compute max leakage distance
                    cell_area = float(cell_poly.area)
                    r_eff = np.sqrt(cell_area / np.pi)
                    max_dist = leak_dist_factor * r_eff
                    
                    # Sample outside cell
                    xs_out, ys_out = sample_points_outside_polygon(
                        poly=cell_poly,
                        n_points=n_leak,
                        rng=rng,
                        max_dist=max_dist
                    )
                    
                    xs[leak_mask] = xs_out
                    ys[leak_mask] = ys_out
                    in_nuc[leak_mask] = False
                    
                    is_leaked[idx] = leak_mask
            
            x[idx] = xs
            y[idx] = ys
            overlaps_nuc[idx] = in_nuc
        
        # Assign coordinates
        trs_df["x_location"] = x
        trs_df["y_location"] = y
        trs_df["z_location"] = z
        trs_df["overlaps_nucleus"] = overlaps_nuc.astype(np.int8)
        trs_df["is_leaked"] = is_leaked.astype(np.int8)
        
        # Add celltype annotation
        trs_df = trs_df.merge(
            self.cell_gdf[["cell_id", "celltype"]],
            on="cell_id",
            how="left"
        ).rename(columns={"celltype": "celltype_sim"})
        
        if inplace:
            self.trs_df = trs_df
            return None
        return trs_df
    
    def run_full_simulation(
        self,
        prototype_instances: Optional[list] = None,
    ) -> None:
        """
        Run complete simulation pipeline.

        Parameters
        ----------
        prototype_instances : list of PrototypeSpecInstance or PrototypeSceneInstance, optional
            Prototype instances to insert. If None, standard random generation is used.
        """
        print("Generating gene parameters...")
        self.generate_gene_parameters()
        
        print("Initializing cells...")
        self.initialize_cells(prototype_instances=prototype_instances)
        
        print("Simulating transcript counts...")
        self.simulate_counts()
        
        print("Simulating transcript locations...")
        self.simulate_transcript_locations()
        
        print("Simulation complete!")
        print(f"  Cells: {len(self.cell_gdf)}")
        print(f"  Genes: {len(self.gpar_df)}")
        print(f"  Transcripts: {len(self.trs_df)}")
    
    def save_spatialdata(
        self,
        out_path: str | Path,
        overwrite: bool = True,
        **kwargs
    ) -> Any:
        """
        Save simulation as SpatialData.
        
        Parameters
        ----------
        out_path : str or Path
            Output path for Zarr store
        overwrite : bool
            Whether to overwrite existing data
        **kwargs
            Additional arguments passed to save_as_spatialdata
            
        Returns
        -------
        SpatialData
            Created SpatialData object
        """
        if self.cell_gdf is None or self.trs_df is None:
            raise RuntimeError("Simulation not complete. Run run_full_simulation() first.")
        
        return save_as_spatialdata(
            cell_gdf=self.cell_gdf,
            trs_df=self.trs_df,
            gpar_df=self.gpar_df,
            count_array=self.count_array,
            out_path=out_path,
            overwrite=overwrite,
            **kwargs
        )
    
    def save_simple(
        self,
        out_dir: str | Path,
        prefix: str = "simulation"
    ) -> Dict[str, Path]:
        """
        Save simulation as standard file formats.
        
        Parameters
        ----------
        out_dir : str or Path
            Output directory
        prefix : str
            Filename prefix
            
        Returns
        -------
        dict
            Paths to saved files
        """
        if self.cell_gdf is None or self.trs_df is None:
            raise RuntimeError("Simulation not complete. Run run_full_simulation() first.")
        
        return save_simulation_simple(
            cell_gdf=self.cell_gdf,
            trs_df=self.trs_df,
            gpar_df=self.gpar_df,
            count_array=self.count_array,
            out_dir=out_dir,
            prefix=prefix
        )
    
    def save_xenium(
        self,
        out_dir: str | Path,
        prefix: str = "simulation",
        add_qv_score: bool = True,
        save_boundaries: bool = False,
        **kwargs
    ) -> Dict[str, Path]:
        """
        Save simulation in 10x Xenium format.
        
        Creates files compatible with 10x Xenium analysis software:
        - transcripts.parquet
        - cells.parquet
        - cell_feature_matrix.parquet
        - gene_metadata.parquet
        
        Parameters
        ----------
        out_dir : str or Path
            Output directory
        prefix : str
            File prefix (e.g., "simulation" → "simulation_transcripts.parquet")
        add_qv_score : bool
            Whether to add quality scores to transcripts (default: True)
        save_boundaries : bool
            Whether to save cell boundaries as parquet (default: False)
        **kwargs
            Additional arguments passed to save_xenium_format
            
        Returns
        -------
        dict
            Paths to saved files
            
        Examples
        --------
        >>> sim.run_full_simulation()
        >>> paths = sim.save_xenium("output_dir/")
        >>> # Creates: output_dir/simulation_transcripts.parquet
        >>> #          output_dir/simulation_cells.parquet
        >>> #          output_dir/simulation_cell_feature_matrix.parquet
        >>> #          output_dir/simulation_gene_metadata.parquet
        """
        if self.cell_gdf is None or self.trs_df is None:
            raise RuntimeError("Simulation not complete. Run run_full_simulation() first.")
        
        return save_xenium_format(
            cell_gdf=self.cell_gdf,
            trs_df=self.trs_df,
            gpar_df=self.gpar_df,
            count_array=self.count_array,
            out_dir=out_dir,
            prefix=prefix,
            add_qv_score=add_qv_score,
            save_boundaries=save_boundaries,
            **kwargs
        )
    
    @staticmethod
    def load_simple(
        in_dir: str | Path,
        prefix: str = "simulation"
    ) -> Dict[str, Any]:
        """
        Load simulation saved with save_simple.
        
        Parameters
        ----------
        in_dir : str or Path
            Input directory
        prefix : str
            Filename prefix
            
        Returns
        -------
        dict
            Loaded data: cell_gdf, trs_df, gpar_df, count_array
        """
        return load_simulation_simple(in_dir, prefix)
    
    @staticmethod
    def _validate_polygon_list(obj) -> bool:
        """Check if object is a list of Polygon instances."""
        return (
            isinstance(obj, list)
            and len(obj) > 0
            and all(isinstance(g, Polygon) for g in obj)
        )
    
    def summary(self) -> str:
        """
        Generate a summary of the simulation state.
        
        Returns
        -------
        str
            readable summary containing all parameters and output status
        """
        lines = [
            "=" * 60,
            "SpotlessSimulator Summary",
            "=" * 60,
            "",
            "Configuration:",
            f"  Seed: {self.cfg.seed}",
            f"  Cells: {self.cfg.n_cells}",
            f"  Cell types: {self.cfg.n_celltype}",
            f"  Genes: {self.cfg.n_genes}",
            "",
            "Simulation State:",
            f"  Gene parameters: {'✓' if self.gpar_df is not None else '✗'}",
            f"  Cell geometries: {'✓' if self.cell_gdf is not None else '✗'}",
            f"  Transcript counts: {'✓' if self.count_array is not None else '✗'}",
            f"  Transcript locations: {'✓' if self.trs_df is not None else '✗'}",
        ]
        
        if self.trs_df is not None:
            n_leaked = self.trs_df["is_leaked"].sum()
            pct_leaked = 100 * n_leaked / len(self.trs_df)
            lines.extend([
                "",
                "Results:",
                f"  Total transcripts: {len(self.trs_df):,}",
                f"  Leaked transcripts: {n_leaked:,} ({pct_leaked:.1f}%)",
            ])
        
        lines.append("=" * 60)
        return "\n".join(lines)
    
    def __repr__(self) -> str:
        """Rich representation showing slot status, shapes, and key metadata."""
        W = 62

        def _cols(df, max_n=5):
            cols = list(df.columns)
            shown = ", ".join(cols[:max_n])
            if len(cols) > max_n:
                shown += f", … +{len(cols) - max_n} more"
            return shown

        def _tick(obj):
            return "✓" if obj is not None else "✗"

        lines = [
            "SpotlessSimulator",
            "═" * W,
            # Config
            f"  Config      seed={self.cfg.seed}  "
            f"n_cells={self.cfg.n_cells}  "
            f"n_celltype={self.cfg.n_celltype}  "
            f"n_genes={self.cfg.n_genes}",
            f"              continuity={self.cfg.continuity}  "
            f"fuzziness={self.cfg.fuzziness}  "
            f"canvas={self.cfg.canvas_size}",
            "─" * W,
        ]

        # gpar_df
        if self.gpar_df is not None:
            r, c = self.gpar_df.shape
            lines.append(f"  gpar_df      {_tick(self.gpar_df)}  "
                         f"({r:,} × {c})  cols: {_cols(self.gpar_df)}")
        else:
            lines.append(f"  gpar_df      {_tick(self.gpar_df)}  not generated yet")

        # cell_gdf
        if self.cell_gdf is not None:
            r, c = self.cell_gdf.shape
            ct_counts = self.cell_gdf["celltype"].value_counts().sort_index()
            ct_str = "  ".join(f"{k}={v}" for k, v in ct_counts.items())
            lines.append(f"  cell_gdf     {_tick(self.cell_gdf)}  "
                         f"({r:,} × {c})  cols: {_cols(self.cell_gdf)}")
            lines.append(f"                   celltypes: {ct_str}")
        else:
            lines.append(f"  cell_gdf     {_tick(self.cell_gdf)}  not initialized yet")

        # count_array
        if self.count_array is not None:
            r, c = self.count_array.shape
            total = int(self.count_array.sum())
            mean_per_cell = total / r if r > 0 else 0
            sparsity = 100.0 * (self.count_array == 0).mean()
            lines.append(f"  count_array  {_tick(self.count_array)}  "
                         f"({r:,} × {c})  "
                         f"total={total:,}  "
                         f"mean/cell={mean_per_cell:.1f}  "
                         f"zeros={sparsity:.1f}%")
        else:
            lines.append(f"  count_array  {_tick(self.count_array)}  not simulated yet")

        # trs_df
        if self.trs_df is not None:
            r, c = self.trs_df.shape
            n_leaked = int(self.trs_df["is_leaked"].sum())
            pct_leaked = 100.0 * n_leaked / r if r > 0 else 0
            n_nuclear = int(self.trs_df["overlaps_nucleus"].sum())
            pct_nuclear = 100.0 * n_nuclear / r if r > 0 else 0
            lines.append(f"  trs_df       {_tick(self.trs_df)}  "
                         f"({r:,} × {c})  cols: {_cols(self.trs_df)}")
            lines.append(f"                   leaked={n_leaked:,} ({pct_leaked:.1f}%)  "
                         f"nuclear={n_nuclear:,} ({pct_nuclear:.1f}%)")
        else:
            lines.append(f"  trs_df       {_tick(self.trs_df)}  not simulated yet")

        lines.append("═" * W)
        return "\n".join(lines)

    __str__ = __repr__
