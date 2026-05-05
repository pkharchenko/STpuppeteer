"""
Main simulation orchestrator for STpuppeteer.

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
import shapely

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
from .utils import count_prototype_cells, validate_polygon_list
from .gene_params import generate_gene_parameters, sample_nb_counts
from .transcripts import (
    counts_to_transcript_df,
    sample_points_in_polygon,
    sample_points_outside_polygon,
    points_within_polygon,
    batch_sample_in_polygons,
    batch_sample_outside_polygons,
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
        # Gene names when counts are supplied externally (without gpar_df)
        self._gene_names: Optional[List[str]] = None
    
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
            self.gpar_df = self._add_gene_leakage_column(gpar_df)
            return None
        return gpar_df

    def _add_gene_leakage_column(self, gpar_df: pd.DataFrame) -> pd.DataFrame:
        """Resolve cfg.leakage_by_gene into a gene_leakage column on gpar_df.

        Structural validation (list length, value ranges, index bounds) is done
        in SimulationConfig.__post_init__; only dict key-matching happens here.
        """
        import warnings
        raw = self.cfg.leakage_by_gene
        n = len(gpar_df)

        if raw is None:
            gpar_df = gpar_df.copy()
            gpar_df["gene_leakage"] = 0.0
            return gpar_df

        if isinstance(raw, (int, float)):
            gpar_df = gpar_df.copy()
            gpar_df["gene_leakage"] = float(raw)
            return gpar_df

        if isinstance(raw, list):
            gpar_df = gpar_df.copy()
            gpar_df["gene_leakage"] = np.asarray(raw, dtype=float)
            return gpar_df

        if isinstance(raw, dict):
            vals = np.zeros(n, dtype=float)
            if raw:
                first_key = next(iter(raw))
                if isinstance(first_key, int):
                    for idx, v in raw.items():
                        vals[idx] = float(v)
                else:
                    name_to_pos = {nm: pos for pos, nm in enumerate(gpar_df["feature_name"])}
                    for gene_name, v in raw.items():
                        if gene_name not in name_to_pos:
                            warnings.warn(
                                f"leakage_by_gene: gene '{gene_name}' not found in gpar_df, skipping."
                            )
                            continue
                        vals[name_to_pos[gene_name]] = float(v)
            gpar_df = gpar_df.copy()
            gpar_df["gene_leakage"] = vals
            return gpar_df

        raise TypeError("leakage_by_gene must be None, float, list, or dict")

    def fit_gene_parameters_from_counts(
        self,
        count_matrix: np.ndarray,
        cell_types: np.ndarray,
        gene_names: Optional[List[str]] = None,
        inplace: bool = True,
    ) -> Optional[pd.DataFrame]:
        """
        Estimate NB gene parameters (mu, theta) from empirical count data.

        Use this when you have real scRNA-seq counts and want the simulator
        to model expression distributions from that data rather than from
        synthetic priors.  The resulting ``gpar_df`` is compatible with
        :meth:`simulate_counts`.

        Parameters
        ----------
        count_matrix : ndarray of shape (n_cells, n_genes)
            Raw count matrix.
        cell_types : array-like of shape (n_cells,)
            Cell type label per cell (must match the labels used elsewhere).
        gene_names : list of str, optional
            Gene identifiers.  Auto-generated if None.
        inplace : bool
            If True, store result in ``self.gpar_df`` and return None.

        Returns
        -------
        pd.DataFrame or None
        """
        from .gene_params import fit_gene_parameters_from_counts as _fit
        gpar_df = _fit(count_matrix, cell_types, gene_names)
        gpar_df = self._add_gene_leakage_column(gpar_df)
        if inplace:
            self.gpar_df = gpar_df
            return None
        return gpar_df

    def set_counts(
        self,
        count_array: np.ndarray,
        gene_names: Optional[List[str]] = None,
    ) -> None:
        """
        Set the count matrix directly, bypassing :meth:`simulate_counts`.

        Use this when supplying pre-existing expression data (e.g., from
        scRNA-seq).  ``gene_names`` must be supplied here **or** via
        :meth:`generate_gene_parameters` / :meth:`fit_gene_parameters_from_counts`
        before calling :meth:`simulate_transcript_locations`.

        Parameters
        ----------
        count_array : ndarray of shape (n_cells, n_genes)
            Pre-existing count matrix.
        gene_names : list of str, optional
            Gene identifiers corresponding to the columns of ``count_array``.

        Raises
        ------
        ValueError
            If ``count_array`` row count does not match an already-set
            ``cell_gdf``.
        """
        count_array = np.asarray(count_array)
        if self.cell_gdf is not None and count_array.shape[0] != len(self.cell_gdf):
            raise ValueError(
                f"count_array has {count_array.shape[0]} rows but "
                f"cell_gdf has {len(self.cell_gdf)} rows."
            )
        self.count_array = count_array
        if gene_names is not None:
            self._gene_names = list(gene_names)

    def initialize_cells(
        self,
        prototype_instances: Optional[list] = None,
        input_cell_polygons: Optional[List[Polygon]] = None,
        input_nucleus_polygons: Optional[List[Polygon]] = None,
        input_cell_types: Optional[np.ndarray] = None,
        inplace: bool = True,
    ) -> Optional[gpd.GeoDataFrame]:
        """
        Initialize cell geometries and metadata.

        Three generation paths are supported:

        * **Path C** (new): pre-existing polygons — pass ``input_cell_polygons``
          to skip all position/nucleus generation entirely.
        * **Path A**: prototype-aware generation — pass ``prototype_instances``.
        * **Path B**: fully-random generation (default).

        ``input_cell_types`` can be used with Paths A and B to override the
        spatial cell-type assignment step with externally provided labels
        (e.g., from scRNA-seq).

        Parameters
        ----------
        prototype_instances : list of PrototypeSpecInstance or PrototypeSceneInstance, optional
            Prototype instances to insert (Path A). Mutually exclusive with
            ``input_cell_polygons``.
        input_cell_polygons : list of Polygon, optional
            Pre-existing cell boundary polygons (Path C).  When provided,
            position and nucleus generation are skipped entirely.
        input_nucleus_polygons : list of Polygon, optional
            Pre-existing nucleus polygons; only used with ``input_cell_polygons``.
            If None, nuclei are estimated by scaling each cell polygon to 50 % of
            its area (adjustable via :meth:`load_polygons`).
        input_cell_types : array-like, optional
            Cell type label per cell.  When provided, overrides the spatial
            cell-type assignment step in Paths A and B (and is passed through
            in Path C).
        inplace : bool
            If True, store result in self.cell_gdf and return None.

        Returns
        -------
        gpd.GeoDataFrame or None
        """
        # ── Path C: pre-existing polygons ─────────────────────────────────
        if input_cell_polygons is not None or input_nucleus_polygons is not None:
            if prototype_instances is not None:
                raise ValueError(
                    "Cannot combine prototype_instances with input_cell_polygons."
                )
            return self.load_polygons(
                cell_polygons=input_cell_polygons,
                cell_types=input_cell_types,
                nucleus_polygons=input_nucleus_polygons,
                inplace=inplace,
            )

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
            
            n_proto_cells = count_prototype_cells(prototype_instances)
            if n_proto_cells > self.cfg.n_cells:
                import warnings
                warnings.warn(
                    f"Prototype instances account for {n_proto_cells} cells, which "
                    f"exceeds cfg.n_cells={self.cfg.n_cells}. No background cells "
                    f"will be generated. Consider increasing cfg.n_cells.",
                    UserWarning,
                    stacklevel=3,
                )
            n_bg = max(0, self.cfg.n_cells - n_proto_cells)

            layout = insert_prototypes(
                instances=prototype_instances,
                n_background=n_bg,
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
            celltypes = (
                np.asarray(input_cell_types) if input_cell_types is not None
                else layout.cell_type
            )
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
                # 2. Assign cell types spatially (or use provided labels)
                if input_cell_types is not None:
                    celltypes = np.asarray(input_cell_types)
                else:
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
                if not validate_polygon_list(self.nuc_polygons):
                    raise ValueError(
                        "nuc_polygons must be a list of shapely Polygon objects"
                    )
                # Use provided polygons as-is; derive positions from centroids
                nuc_polygons = self.nuc_polygons
                positions = np.array(
                    [[p.centroid.x, p.centroid.y] for p in nuc_polygons]
                )
                if input_cell_types is not None:
                    celltypes = np.asarray(input_cell_types)
                else:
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
        n_cells = len(nuc_polygons)

        cell_gdf = self._build_cell_gdf(
            cell_polygons=cell_polygons,
            nucleus_polygons=nuc_polygons,
            cell_types=celltypes[:n_cells],
            prototype_ids=prototype_ids[:n_cells],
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
        n_bins: Optional[int] = 10,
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
            raise RuntimeError(
                "Count matrix not set. Run simulate_counts() or provide "
                "pre-existing counts via set_counts()."
            )
        if self.cell_gdf is None:
            raise RuntimeError("Must run initialize_cells() or load_polygons() first.")
        
        if leak_dist_factor is None:
            leak_dist_factor = self.cfg.leak_dist_factor
        
        rng = np.random.default_rng(self.cfg.seed)
        
        # Convert counts to transcript list
        trs_df = counts_to_transcript_df(
            counts=self.count_array,
            cell_ids=self.cell_gdf["cell_id"],
            gene_ids=self._get_gene_names(),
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
        
        from shapely.strtree import STRtree

        # Lookup table for geometries + per-cell leakage
        lut = self.cell_gdf.set_index("cell_id")[
            ["cell_geometry", "nucleus_geometry", "celltype", "leakage_percentage"]
        ]

        n_tr = len(trs_df)
        z = rng.uniform(0, 1, size=n_tr)

        # ── Phase 1: vectorised leak assignment ────────────────────────────
        # Per-gene leakage from gpar_df["gene_leakage"]
        if self.gpar_df is not None and "gene_leakage" in self.gpar_df.columns:
            gene_leak_series = self.gpar_df.set_index("feature_name")["gene_leakage"]
            p_gene_arr = trs_df["feature_name"].map(gene_leak_series).fillna(0.0).values.astype(float)
        else:
            p_gene_arr = np.zeros(n_tr, dtype=float)

        # Per-transcript celltype leakage from cell_gdf["leakage_percentage"]
        p_ct_arr = trs_df["cell_id"].map(lut["leakage_percentage"]).fillna(0.0).values.astype(float)

        # Union rule: p_eff = 1 - (1-p_ct)(1-p_gene)
        p_eff_arr = 1.0 - (1.0 - p_ct_arr) * (1.0 - p_gene_arr)

        # Bernoulli draw for ALL transcripts at once
        is_leaked_all = rng.random(n_tr) < p_eff_arr

        # ── Phase 2: per-cell counts + geometry lists ──────────────────────
        group_indices = trs_df.groupby("cell_id", sort=False).indices
        cells_ordered = list(group_indices.keys())

        n_inside_per_cell  = np.array([int((~is_leaked_all[group_indices[c]]).sum()) for c in cells_ordered])
        n_outside_per_cell = np.array([int( is_leaked_all[group_indices[c]].sum())  for c in cells_ordered])

        cell_polys = [lut.loc[c, "cell_geometry"]    for c in cells_ordered]
        nuc_polys  = [lut.loc[c, "nucleus_geometry"] for c in cells_ordered]
        cell_areas = np.array([p.area for p in cell_polys])
        r_effs     = np.sqrt(cell_areas / np.pi)
        max_dists  = leak_dist_factor * r_effs

        # ── Phase 3: batch spatial sampling ───────────────────────────────
        xs_in,  ys_in  = batch_sample_in_polygons(cell_polys, n_inside_per_cell, rng)
        xs_out, ys_out = batch_sample_outside_polygons(cell_polys, n_outside_per_cell, max_dists, rng, n_bins = n_bins)

        # Nucleus overlap for inside-bound transcripts (vectorised STRtree)
        nuc_tree = STRtree(nuc_polys)
        if len(xs_in) > 0:
            in_pts = shapely.points(xs_in, ys_in)
            nuc_poly_idx, pt_nuc_idx = nuc_tree.query(in_pts, predicate="within")
            overlaps_in = np.zeros(len(xs_in), dtype=bool)
            overlaps_in[pt_nuc_idx] = True
        else:
            overlaps_in = np.empty(0, dtype=bool)

        # ── Phase 4: lightweight assembly (no geometry) ────────────────────
        x            = np.empty(n_tr, float)
        y            = np.empty(n_tr, float)
        overlaps_nuc = np.zeros(n_tr,  dtype=bool)
        is_leaked_out = is_leaked_all.copy()

        in_offsets  = np.concatenate([[0], np.cumsum(n_inside_per_cell)])
        out_offsets = np.concatenate([[0], np.cumsum(n_outside_per_cell)])

        for ci, cell_id in enumerate(cells_ordered):
            idx          = group_indices[cell_id]
            inside_mask  = ~is_leaked_all[idx]
            outside_mask =  is_leaked_all[idx]
            n_in  = n_inside_per_cell[ci]
            n_out = n_outside_per_cell[ci]

            if n_in > 0:
                sl = slice(in_offsets[ci], in_offsets[ci] + n_in)
                x[idx[inside_mask]]  = xs_in[sl]
                y[idx[inside_mask]]  = ys_in[sl]
                overlaps_nuc[idx[inside_mask]] = overlaps_in[sl]

            if n_out > 0:
                sl = slice(out_offsets[ci], out_offsets[ci] + n_out)
                x[idx[outside_mask]] = xs_out[sl]
                y[idx[outside_mask]] = ys_out[sl]
                # overlaps_nuc remains False for leaked transcripts

        # ── Assign to DataFrame ────────────────────────────────────────────
        trs_df["x_location"] = x
        trs_df["y_location"] = y
        trs_df["z_location"] = z
        trs_df["overlaps_nucleus"] = overlaps_nuc.astype(np.int8)
        trs_df["is_leaked"] = is_leaked_out.astype(np.int8)
        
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
        if self.gpar_df is None and self.count_array is None:
            print("Generating gene parameters...")
            self.generate_gene_parameters()
        elif self.gpar_df is not None:
            print("Using provided gene parameters.")
        # If only count_array is pre-set (no gpar_df), gene params are not needed.

        if self.cell_gdf is None:
            print("Initializing cells...")
            self.initialize_cells(prototype_instances=prototype_instances)
        else:
            print("Using provided cell layout.")

        if self.count_array is None:
            print("Simulating transcript counts...")
            self.simulate_counts()
        else:
            print("Using provided count matrix.")

        print("Simulating transcript locations...")
        self.simulate_transcript_locations()

        print("Simulation complete!")
        print(f"  Cells: {len(self.cell_gdf)}")
        print(f"  Genes: {len(self._get_gene_names())}")
        print(f"  Transcripts: {len(self.trs_df)}")

    # ── Input-data helpers ─────────────────────────────────────────────────

    def load_polygons(
        self,
        cell_polygons: Optional[List[Polygon]] = None,
        cell_types: Optional[np.ndarray] = None,
        nucleus_polygons: Optional[List[Polygon]] = None,
        nucleus_scale: float = 0.5,
        cell_ids: Optional[List[str]] = None,
        inplace: bool = True,
    ) -> Optional[gpd.GeoDataFrame]:
        """
        Set cell layout from pre-existing polygon boundaries.

        Use this when spatial data (e.g., from segmentation or microscopy)
        already exist and the goal is to simulate expression and transcript
        locations on top of them.

        Parameters
        ----------
        cell_polygons : list of Polygon
            Cell boundary polygons.
        cell_types : array-like, optional
            Cell type label per cell.  If None, labels are assigned spatially
            using the proportions and continuity settings in ``cfg``.
        nucleus_polygons : list of Polygon, optional
            Nucleus boundary polygons.  If None, each nucleus is estimated by
            scaling the corresponding cell polygon so that its area equals
            ``nucleus_scale`` × cell area (applied as a linear scale of
            ``sqrt(nucleus_scale)`` on each axis).
        nucleus_scale : float
            Fraction of cell area used when estimating nucleus size.
            Default 0.5 (nucleus ≈ 50 % of cell area).
        cell_ids : list of str, optional
            Cell identifiers.  Auto-generated (``"cell_1"``, …) if None.
        inplace : bool
            If True, store result in ``self.cell_gdf`` and return None.

        Returns
        -------
        gpd.GeoDataFrame or None
        """
        from shapely import affinity

        if nucleus_polygons is None and cell_polygons is None:
            raise ValueError("`nucleus_polygons` or `cell_polygons` cannot both be None")

        if nucleus_polygons is not None and cell_polygons is not None:
            if len(nucleus_polygons) != len(cell_polygons):
                raise ValueError(
                    f"nucleus_polygons ({len(nucleus_polygons)}) and "
                    f"cell_polygons ({len(cell_polygons)}) must have the same length."
                )

        if cell_types is None:
            usable_polygon = nucleus_polygons if nucleus_polygons is not None else cell_polygons
            positions = np.array([[p.centroid.x, p.centroid.y] for p in usable_polygon])
            cell_types = generate_celltypes(
                n_cells=len(usable_polygon),
                ct_prop=self.cfg.celltype_proportion,
                positions=positions,
                continuity=self.cfg.continuity,
                fuzziness=self.cfg.fuzziness,
                seed=self.cfg.seed,
            )

        if nucleus_polygons is None and cell_polygons is not None:
            linear_scale = np.sqrt(nucleus_scale)
            nucleus_polygons = [
                affinity.scale(p, xfact=linear_scale, yfact=linear_scale)
                for p in cell_polygons
            ]
        elif nucleus_polygons is not None and cell_polygons is None:
            d_cells = get_expansion_radius(nuc_polygons=nucleus_polygons,
                                           celltype_labels=cell_types,
                                           celltype_morphology=self.cfg.celltype_morphology,
                                           default_morphology=self.cfg.default_morphology)
            # nuclei_to_cells_voronoi also clips nuclei to their Voronoi regions;
            # capture the updated nuclei so cell_gdf stays consistent.
            nucleus_polygons, cell_polygons = nuclei_to_cells_voronoi(nucleus_polygons, d_cells=d_cells)

        cell_gdf = self._build_cell_gdf(
            cell_polygons=cell_polygons,
            nucleus_polygons=nucleus_polygons,
            cell_types=np.asarray(cell_types),
            cell_ids=cell_ids,
        )

        if inplace:
            self.cell_gdf = cell_gdf
            self.nuc_polygons = list(nucleus_polygons)
            return None
        return cell_gdf

    def _get_gene_names(self) -> List[str]:
        """Return gene identifiers from whichever source is available."""
        if self.gpar_df is not None:
            return self.gpar_df["feature_name"].tolist()
        if self._gene_names is not None:
            return self._gene_names
        raise RuntimeError(
            "Gene names are unavailable. Run generate_gene_parameters(), "
            "fit_gene_parameters_from_counts(), or supply gene_names to set_counts()."
        )

    def _build_cell_gdf(
        self,
        cell_polygons: List[Polygon],
        nucleus_polygons: List[Polygon],
        cell_types: np.ndarray,
        cell_ids: Optional[List[str]] = None,
        prototype_ids: Optional[np.ndarray] = None,
    ) -> gpd.GeoDataFrame:
        """
        Construct a cell GeoDataFrame from polygon components.

        Used by both :meth:`initialize_cells` (Paths A/B) and
        :meth:`load_polygons` (Path C) to avoid duplicated logic.
        """
        n_cells = len(cell_polygons)
        if cell_ids is None:
            cell_ids = [f"cell_{i}" for i in range(1, n_cells + 1)]
        if prototype_ids is None:
            prototype_ids = np.zeros(n_cells, dtype=int)

        nuc_gs  = gpd.GeoSeries(nucleus_polygons)
        cell_gs = gpd.GeoSeries(cell_polygons)

        cell_gdf = gpd.GeoDataFrame({
            "cell_id":          cell_ids,
            "celltype":         cell_types,
            "prototype_id":     prototype_ids,
            "centroid_x":       nuc_gs.centroid.x,
            "centroid_y":       nuc_gs.centroid.y,
            "nucleus_geometry": nuc_gs,
            "nucleus_area":     nuc_gs.area,
            "cell_geometry":    cell_gs,
            "cell_area":        cell_gs.area,
        }, geometry="nucleus_geometry")

        cell_gdf["scale"] = (
            cell_gdf["cell_area"] /
            cell_gdf.groupby("celltype")["cell_area"].transform("mean")
        )
        cell_gdf["nuc_scale"] = (
            cell_gdf["nucleus_area"] /
            cell_gdf.groupby("celltype")["nucleus_area"].transform("mean")
        )
        cell_gdf["nuc_area_pct"] = cell_gdf["nucleus_area"] / cell_gdf["cell_area"]
        leak_lut: Dict[str, float] = dict(self.cfg.leakage_by_celltype)  # always dict after __post_init__
        cell_gdf["leakage_percentage"] = (
            pd.Series(cell_types, dtype=str)
            .map(leak_lut)
            .fillna(0.0)
            .values
        )
        return cell_gdf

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
            uns_metadata=self.cfg.to_dict(),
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
