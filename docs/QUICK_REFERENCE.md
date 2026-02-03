# SpotlessTxSim Quick Reference Guide

## Installation

```bash
cd /path/to/SpotlessTxSim
pip install -e .
```

## Basic Usage

### 1. Simple Simulation

```python
from SpotlessTxSim.simulation import SimulationConfig, SpotlessSimulator

# Configure and run
config = SimulationConfig(n_cells=100, n_genes=300, seed=42)
sim = SpotlessSimulator(config)
sim.run_full_simulation()

# Save results
sim.save_simple("output/")
```

### 2. Custom Configuration

```python
config = SimulationConfig(
    # Random seed
    seed=42,
    
    # Cell/Tissue (all distances in µm)
    n_cells=200,
    n_celltype=3,
    celltype_def=[0.5, 0.3, 0.2],  # Proportions (must sum to 1)
    buffer_radius=15.0,             # Neighborhood connectivity
    d_cell=5.0,                     # Nucleus to cell boundary
    
    # Genes
    n_genes=500,
    n_markers=100,                  # Same for all celltypes
    # OR per-celltype: n_markers=[100, 80, 60]
    # OR explicit: n_markers={"ct_0": 100, "ct_1": 80, "ct_2": 60}
    
    marker_mu=0.75,                 # Mean expression for markers
    marker_cv=0.6,                  # Coefficient of variation
    silence_mu=0.05,                # Mean for silent genes
    silence_cv=1.0,
    
    theta_alpha=2.0,                # NB dispersion prior
    theta_rate=1.0,
    
    # Transcripts
    leakage_by_celltype=0.1,        # Leakage probability
    # OR per-celltype: [0.1, 0.15, 0.05]
    leak_dist_factor=1.0,           # Max leak distance (× cell radius)
)
```

### 3. Step-by-Step Control

```python
sim = SpotlessSimulator(config)

# Run individual steps
sim.generate_gene_parameters()      # Sample mu, theta for genes
sim.initialize_cells()               # Create cell geometries
sim.simulate_counts()                # Sample NB counts
sim.simulate_transcript_locations()  # Place transcripts spatially

# Access intermediate results
print(sim.gpar_df.head())           # Gene parameters
print(sim.cell_gdf.head())          # Cell data
print(sim.count_array.shape)        # Count matrix
print(sim.trs_df.head())            # Transcript locations
```

## Configuration Parameters

### Cell/Tissue Structure

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_cells` | int | 100 | Number of cells |
| `n_celltype` | int | 3 | Number of cell types |
| `celltype_def` | list/dict | [0.4,0.3,0.3] | Cell type proportions or counts |
| `buffer_radius` | float | 15.0 | Connectivity radius (µm) |
| `d_cell` | float | 5.0 | Nucleus-to-cell distance (µm) |

### Gene Expression

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `n_genes` | int | 300 | Total genes |
| `n_markers` | int/list/dict | 50 | Marker genes per celltype |
| `marker_mu` | float | 0.75 | Marker expression mean |
| `marker_cv` | float | 0.6 | Marker CV |
| `silence_mu` | float | 0.05 | Silent gene mean |
| `silence_cv` | float | 1.0 | Silent gene CV |
| `theta_alpha` | float | 2.0 | NB dispersion α |
| `theta_rate` | float | 1.0 | NB dispersion rate |

### Transcript Behavior

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `leakage_by_celltype` | float/list/dict | 0.1 | Leakage probability |
| `leak_dist_factor` | float | 1.0 | Max leak distance factor |

### Other

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `seed` | int | 42 | Random seed |

## Common Patterns

### Flexible Celltype Parameters

```python
# Same value for all celltypes
config = SimulationConfig(n_markers=50)

# List (one per celltype, must match n_celltype)
config = SimulationConfig(
    n_celltype=3,
    n_markers=[100, 80, 60]
)

# Explicit dictionary
config = SimulationConfig(
    n_celltype=3,
    n_markers={"ct_0": 100, "ct_1": 80, "ct_2": 60}
)
```

### Celltype Definitions

```python
# Proportions (sum to 1.0)
celltype_def=[0.5, 0.3, 0.2]

# Counts (sum to n_cells)
celltype_def=[50, 30, 20]  # if n_cells=100

# Explicit dictionary
celltype_def={"TypeA": 50, "TypeB": 30, "TypeC": 20}
```

### Accessing Results

```python
# After simulation
sim.run_full_simulation()

# Cell data (GeoDataFrame)
cells = sim.cell_gdf
print(cells[['cell_id', 'celltype', 'cell_area']].head())

# Gene parameters (DataFrame)
genes = sim.gpar_df
print(genes[['feature_name', 'gene_type']].head())

# Count matrix (ndarray)
counts = sim.count_array  # Shape: (n_cells, n_genes)
print(f"Total transcripts: {counts.sum()}")

# Transcript locations (DataFrame)
transcripts = sim.trs_df
print(transcripts[['cell_id', 'feature_name', 'x_location', 'y_location']].head())
```

### Saving Data

```python
# Simple format (CSV, NPY, GeoJSON)
paths = sim.save_simple("output_dir/", prefix="my_sim")
# Creates:
#   output_dir/my_sim_cells.geojson
#   output_dir/my_sim_transcripts.csv
#   output_dir/my_sim_gene_params.csv
#   output_dir/my_sim_counts.npy

# SpatialData format (requires spatialdata package)
sdata = sim.save_spatialdata("output.zarr", overwrite=True)
```

### Loading Data

```python
# Load simple format
data = SpotlessSimulator.load_simple("output_dir/", prefix="my_sim")
cell_gdf = data["cell_gdf"]
trs_df = data["trs_df"]
gpar_df = data["gpar_df"]
count_array = data["count_array"]
```

## Diagnostic Methods

```python
# View configuration
print(config.summary())

# View simulation state
print(sim.summary())

# Check number of housekeeping genes
print(f"Housekeeping genes: {config.n_housekeeping_genes}")

# Get celltype names
print(f"Celltypes: {config.celltype_names}")

# Serialize config to dict
config_dict = config.to_dict()
```

## Module Reference

### Main Classes

- `SimulationConfig`: Configuration with validation
- `SpotlessSimulator`: Main simulation orchestrator

### Core Functions

#### Cells (`cells.py`)
- `generate_nuc_polygons()`: Create nucleus polygons
- `nuclei_to_cells_voronoi()`: Convert nuclei to cells
- `generate_celltypes()`: Assign cell types

#### Geometry (`geometry.py`)
- `find_polygon_neighbors()`: Find spatial neighbors
- `select_largest_components()`: Select connected cells
- `compute_connectivity_stats()`: Compute spatial statistics

#### Gene Parameters (`gene_params.py`)
- `generate_gene_parameters()`: Sample gene params
- `sample_nb_counts()`: Sample NB counts

#### Transcripts (`transcripts.py`)
- `counts_to_transcript_df()`: Convert counts to transcript list
- `sample_points_in_polygon()`: Sample locations in polygon
- `sample_points_outside_polygon()`: Sample leaked locations
- `points_within_polygon()`: Check point containment

#### Priors (`priors.py`)
- `get_marker_gamma_prior()`: Marker expression prior
- `get_silence_gamma_prior()`: Silent expression prior
- `get_theta_gamma_prior()`: Dispersion prior

#### I/O (`io.py`)
- `save_as_spatialdata()`: Save as SpatialData
- `save_simulation_simple()`: Save as simple formats
- `load_simulation_simple()`: Load simple format data

## Tips

1. **Reproducibility**: Always set a `seed` in config
2. **Memory**: For large simulations, use `inplace=True` (default)
3. **Validation**: Config validates automatically on creation
4. **Defaults**: Check `config.summary()` to see all parameters
5. **Debugging**: Use step-by-step execution to isolate issues
6. **Custom polygons**: Pass `nuc_polygons` to `SpotlessSimulator()`
7. **Performance**: Profile with `%%timeit` in notebooks

## Common Issues

### "Total marker genes exceeds n_genes"
```python
# Fix: Increase n_genes or reduce n_markers
config = SimulationConfig(
    n_genes=500,  # Increased
    n_markers=[100, 80, 60]  # Sum = 240 < 500 ✓
)
```

### "celltype_def values must sum to 1.0 or n_cells"
```python
# Proportions must sum to 1.0
celltype_def=[0.5, 0.3, 0.2]  # ✓

# OR counts must sum to n_cells
celltype_def=[50, 30, 20]  # If n_cells=100 ✓
```

### "Must run initialize_cells() first"
```python
# Run steps in order
sim.generate_gene_parameters()  # 1
sim.initialize_cells()           # 2
sim.simulate_counts()            # 3
sim.simulate_transcript_locations()  # 4

# OR use
sim.run_full_simulation()  # Runs all steps
```

## Example Workflows

See `example_usage.py` for complete examples including:
- Basic full simulation
- Step-by-step control
- Custom configuration
- Saving and loading
- Result examination
