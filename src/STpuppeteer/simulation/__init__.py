"""
SpotlessTxSim Simulation Module

This module provides a complete framework for simulating spatial transcriptomics
data with realistic transcript distributions, cell type heterogeneity, and
technical effects like transcript leakage.

Main Classes
------------
SpotlessSimulator
    Main orchestrator for running simulations
SimulationConfig
    Configuration dataclass with validation and defaults

Quick Start
-----------
>>> from STpuppeteer.simulation import SimulationConfig, SpotlessSimulator
>>> 
>>> # Configure simulation
>>> config = default_program_config(n_cells=100, n_celltype=3, seed=42)
>>> 
>>> # Run simulation
>>> sim = SpotlessSimulator(config)
>>> sim.run_full_simulation()
>>> 
>>> # Save results
>>> sim.save_spatialdata("output.zarr")

Modules
-------
config
    Configuration management with validation
simulation
    Main simulator class
cells
    Cell and nucleus generation
geometry
    Spatial connectivity and polygon operations
gene_params
    Gene parameter sampling
transcripts
    Transcript location sampling
priors
    Prior distribution definitions
io
    Save/load operations
"""

from .config import (
    SimulationConfig, SpotlessConfig, MorphologySpec,
    ProgramSpec, CellTypeSpec, GeneSpec, ConfigValidationError,
    make_gene_programs, make_celltype_specs, default_program_config,
    _MU_FLOOR,
)
from .simulation import SpotlessSimulator
from .cells import (
    generate_celltypes
)
from .morphology import (
    generate_nuc_polygons,
    nuclei_to_cells_voronoi,
)
from .geometry import (
    find_polygon_neighbors,
    select_largest_components,
    compute_connectivity_stats
)
from .gene_params import (
    generate_gene_parameters,
    sample_nb_counts,
    fit_gene_parameters_from_counts,
    sample_counts_program_model,
    build_program_gpar_df,
    build_loading_matrix,
    phi_of_mu,
)
from .transcripts import (
    counts_to_transcript_df,
    sample_points_in_polygon,
    sample_points_outside_polygon,
    points_within_polygon
)
from .priors import (
    get_marker_gamma_prior,
    get_silence_gamma_prior,
    get_theta_gamma_prior,
    get_hk_gamma_prior
)
from .io import (
    save_as_spatialdata,
    save_simulation_simple,
    load_simulation_simple
)
from .formats import (
    save_xenium_format,
    convert_to_xenium_transcripts,
    convert_to_xenium_cells,
    XENIUM_TRANSCRIPTS_COLUMNS,
    XENIUM_CELLS_COLUMNS,
)
from .utils import count_prototype_cells

__all__ = [
    # Main classes
    "SimulationConfig",
    "SpotlessConfig",
    "SpotlessSimulator",
    # Program model
    "ProgramSpec",
    "CellTypeSpec",
    "GeneSpec",
    "ConfigValidationError",
    "sample_counts_program_model",
    "build_program_gpar_df",
    "build_loading_matrix",
    "phi_of_mu",
    "make_gene_programs",
    "make_celltype_specs",
    "default_program_config",
    "_MU_FLOOR",
    
    # Cell generation
    "generate_nuc_polygons",
    "nuclei_to_cells_voronoi",
    "generate_celltypes",
    
    # Geometry operations
    "find_polygon_neighbors",
    "select_largest_components",
    "compute_connectivity_stats",
    
    # Gene parameters
    "generate_gene_parameters",
    "sample_nb_counts",
    "fit_gene_parameters_from_counts",
    
    # Transcripts
    "counts_to_transcript_df",
    "sample_points_in_polygon",
    "sample_points_outside_polygon",
    "points_within_polygon",
    
    # Priors
    "get_marker_gamma_prior",
    "get_silence_gamma_prior",
    "get_theta_gamma_prior",
    "get_hk_gamma_prior",
    
    # I/O
    "save_as_spatialdata",
    "save_simulation_simple",
    "load_simulation_simple",
    "save_xenium_format",
    "convert_to_xenium_transcripts",
    "convert_to_xenium_cells",
    "XENIUM_TRANSCRIPTS_COLUMNS",
    "XENIUM_CELLS_COLUMNS",
    "count_prototype_cells",
]

