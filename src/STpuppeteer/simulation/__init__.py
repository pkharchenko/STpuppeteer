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
    Gene parameter sampling (program-based LMC model)
transcripts
    Transcript location sampling
_legacy
    Archived marker/HK/silence NB model (for reference)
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
# Legacy geometry — use STpuppeteer.simulation._legacy.geometry directly
from .gene_params import (
    fit_gene_parameters_from_counts,
    sample_counts_program_model,
    build_program_gpar_df,
    build_loading_matrix,
    phi_of_mu,
)
from .transcripts import (
    classify_leakage,
    counts_to_transcript_df,
    sample_points_in_polygon,
    sample_points_outside_polygon,
    points_within_polygon
)
# Legacy priors — use STpuppeteer.simulation._legacy.priors directly
from .io import (
    save_as_spatialdata,
    save_simulation_simple,
    load_simulation_simple
)
# Legacy formats — use STpuppeteer.simulation._legacy.formats directly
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
    
    # Gene parameters
    "fit_gene_parameters_from_counts",

    # Transcripts
    "classify_leakage",
    "counts_to_transcript_df",
    "sample_points_in_polygon",
    "sample_points_outside_polygon",
    "points_within_polygon",
    
    # I/O
    "save_as_spatialdata",
    "save_simulation_simple",
    "load_simulation_simple",
    "count_prototype_cells",
]

