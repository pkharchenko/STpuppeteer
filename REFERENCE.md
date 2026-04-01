# SpotlessTxSim Reference

## SimulationConfig parameters

### Tissue structure

| Parameter | Type | Default | Description |
|---|---|---|---|
| `n_cells` | int | 100 | Target number of cells |
| `n_celltype` | int | 3 | Number of cell types |
| `celltype_proportion` | list[float] | equal | Proportion of each cell type (length = n_celltype) |
| `d_cell` | float | 5.0 | Minimum nucleus separation (µm) |
| `tissue_size` | float | auto | Side length of the square tissue region |

### Gene expression

| Parameter | Type | Default | Description |
|---|---|---|---|
| `n_genes` | int | 300 | Total number of genes |
| `n_markers` | int or list[int] | 30 | Marker genes per cell type |
| `marker_mu` | float | 0.75 | Mean expression level for marker genes |
| `marker_cv` | float | 0.6 | CV of expression for marker genes |
| `silence_mu` | float | 0.05 | Mean expression for silent genes |
| `silence_cv` | float | 1.0 | CV of expression for silent genes |

### Spatial / technical effects

| Parameter | Type | Default | Description |
|---|---|---|---|
| `leakage_by_celltype` | float or list[float] | 0.1 | Transcript leakage probability per cell type |
| `leak_dist_factor` | float | 1.0 | Controls how far leaked transcripts stray |

### Morphology

| Parameter | Type | Default | Description |
|---|---|---|---|
| `morphology` | MorphologySpec or dict | defaults | Per-cell-type morphology overrides (see below) |

#### MorphologySpec fields

| Field | Default | Description |
|---|---|---|
| `mean_area` | 24.0 | Mean nucleus area (µm²) |
| `cv_area` | 0.5 | Coefficient of variation for nucleus area |
| `elongation` | 0.0 | Elongation factor [0, 1] |
| `boundary_noise` | 0.1 | Polygon boundary roughness |
| `orientation` | `"random"` | `"random"`, `"radial"`, `"tangential"`, `"aligned"` |

### Reproducibility

| Parameter | Type | Default | Description |
|---|---|---|---|
| `seed` | int or None | None | Random seed |

---

## SpotlessSimulator methods

### Running the simulation

```python
sim = SpotlessSimulator(config)

# All-in-one
sim.run_full_simulation()

# Step by step (for custom control between steps)
sim.generate_gene_parameters()
sim.initialize_cells()
sim.simulate_counts()
sim.simulate_transcript_locations()
```

### Saving results

```python
sim.save_simple(output_dir, prefix="sim")
# → {prefix}_transcripts.parquet, {prefix}_cells.parquet,
#   {prefix}_counts.npy, {prefix}_gene_params.csv

sim.save_spatialdata(path)           # SpatialData/Zarr (requires spatialdata)
sim.save_xenium(output_dir)          # 10x Xenium-compatible CSVs

sim.summary()                        # Print simulation state
```

### Result attributes

| Attribute | Type | Description |
|---|---|---|
| `sim.cell_gdf` | GeoDataFrame | Cell polygons with metadata (cell_id, celltype, nucleus_area, cell_area, scale) |
| `sim.gpar_df` | DataFrame | Gene parameters (feature_name, gene_type, mu_ct_*, theta_ct_*) |
| `sim.count_array` | ndarray | Count matrix, shape (n_cells, n_genes) |
| `sim.trs_df` | DataFrame | Transcripts (x, y, cell_id, feature_name, celltype_sim, is_leaked, overlaps_nucleus) |

---

## Module architecture

```
STpuppeteer/
├── simulation/
│   ├── config.py        — SimulationConfig, MorphologySpec, SpotlessConfig
│   ├── simulation.py    — SpotlessSimulator (orchestrator)
│   ├── cells.py         — cell-type assignment, spatial clustering
│   ├── morphology.py    — nucleus polygon generation, Voronoi cell boundaries
│   ├── spatial_patterns.py — cluster / ring / chain placement patterns
│   ├── geometry.py      — polygon neighbor-finding, connectivity stats
│   ├── gene_params.py   — gene parameter sampling, NB count sampling
│   ├── priors.py        — Gamma prior definitions for marker/silent/theta
│   ├── transcripts.py   — transcript coordinate placement, leakage
│   ├── io.py            — save/load (SpatialData, CSV, Parquet, NPY)
│   ├── formats.py       — 10x Xenium format conversion
│   └── prototypes.py    — prototype niche insertion
├── visualization.py     — plotting utilities
└── utils.py             — shared utilities
```

### Data flow

```
config
  → gene_params.py  → gpar_df (μ, θ per gene per cell type)
  → morphology.py   → nuclei polygons
  → cells.py        → cell type assignments
  → morphology.py   → Voronoi cell polygons → cell_gdf
  → gene_params.py  → count_array (NB sampling with scale factors)
  → transcripts.py  → trs_df (spatial coordinates + leakage)
  → io.py / formats.py → output files
```

---

## Supported output formats

| Format | Method | Notes |
|---|---|---|
| CSV + Parquet + NPY | `save_simple()` | No extra dependencies |
| SpatialData (Zarr) | `save_spatialdata()` | Requires `pip install spatialdata` |
| 10x Xenium | `save_xenium()` | Standard Xenium transcript/cell CSV columns |
