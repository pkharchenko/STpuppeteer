# STPuppeteer Reference

## SimulationConfig parameters

### Tissue structure

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `n_cells` | int | 100 | Target number of cells |
| `n_celltype` | int | 3 | Number of cell types |
| `celltype_proportion` | list[float] or dict | `[0.4, 0.3, 0.3]` | Proportion of each cell type (length = n_celltype); can also sum to n_cells for absolute counts |
| `canvas_size` | float | 200.0 | Side length of the square tissue canvas (µm) |
| `continuity` | float | 0.2 | Controls spatial blob size; proportion of cells per territory seed. Higher = larger contiguous regions |
| `fuzziness` | float | 0.05 | Boundary blur between cell type regions; 0 = sharp, approaching 1 = completely random |
| `celltype_morphology` | dict[str, MorphologySpec] | `{}` | Per-cell-type morphology overrides (keyed by celltype name) |
| `default_morphology` | MorphologySpec | defaults | Fallback morphology for cell types not in `celltype_morphology` |

### Gene expression

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `n_genes` | int | 300 | Total number of genes |
| `n_markers` | int or list[int] | 50 | Marker genes per cell type |
| `marker_mu` | float | 0.75 | Mean expression level for marker genes |
| `marker_cv` | float | 0.6 | CV of expression for marker genes (across genes) |
| `hk_mu` | float | 0.2 | Mean expression for housekeeping genes |
| `hk_cv` | float | 0.3 | CV of expression for housekeeping genes |
| `silence_mu` | float | 0.05 | Mean expression for silent genes |
| `silence_cv` | float | 1.0 | CV of expression for silent genes |
| `theta_alpha` | float | 2.0 | Shape parameter for the NB dispersion (theta) Gamma prior |
| `theta_rate` | float | 1.0 | Rate parameter for the NB dispersion prior (mean theta = alpha/rate) |

### Spatial / technical effects

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `leakage_by_celltype` | float or list[float] or dict | 0.1 | Transcript leakage probability per cell type |
| `leakage_by_gene` | float or list[float] or dict or None | None | Per-gene leakage probability; combined with `leakage_by_celltype` via union rule |
| `leak_dist_factor` | float | 1.0 | Controls how far leaked transcripts stray (multiplier on effective cell radius) |
| `total_counts` | int or None | None | If set, rescales the count matrix so total transcripts equals this value |

### Reproducibility

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `seed` | int | 42 | Random seed |

---

## Morphology

### MorphologySpec fields

| Field | Default | Description |
| --- | --- | --- |
| `mean_area` | 24.0 | Mean nucleus area (µm²) |
| `cv_area` | 0.5 | Coefficient of variation for nucleus area |
| `elongation` | 1.2 | Elongation factor (>= 1.0; 1.0 = circular, higher = more elongated) |
| `boundary_noise_apt` | 0.1 | Polygon boundary roughness [0, 1] |
| `n_vertices` | 12 | Number of polygon vertices used to approximate the nucleus shape |
| `orientation_mode` | `"random"` | Nucleus orientation mode: `"random"`, `"radial"`, `"tangential"`, `"aligned"` |
| `orientation_noise` | 0.1 | Standard deviation of orientation jitter (radians) |
| `orientation_axis` | None | Reference angle (radians) for `"aligned"` mode; None = use scene orientation |
| `expansion_ratio` | 1.8 | Ratio of cell radius to nucleus radius for Voronoi clipping |

All fields default to `None` when constructing a partial spec; call `.resolve()` to fill gaps from a parent spec or the built-in defaults.

```python
# Full default spec
morph = MorphologySpec.default()

# Partial override — only elongation changed
morph = MorphologySpec(elongation=2.0)

# Resolve against a parent
resolved = morph.resolve(default=MorphologySpec(mean_area=80.0))
```

---

## Prototype configuration

### PrototypeSpec

Template for a single spatial pattern (cluster, ring, or chain).

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `pattern` | str | — | `"cluster"`, `"ring"`, or `"chain"` |
| `pattern_params` | dict | `{}` | Pattern-specific geometry params (e.g., `radius`, `inner_radius`) |
| `cell_type_composition` | dict[str, float] or None | None | Per-type fractions summing to 1.0; if None, uses global proportions |
| `morphology` | MorphologySpec | defaults | Morphology for cells in this spec |
| `n_cells` | int | 30 | Target cell count for this spec |
| `spatial_bias` | dict or None | None | Per-type centroid offsets within the pattern |

### PrototypeScene

Groups multiple `PrototypeSpec` objects sharing a centre point.

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `name` | str | — | Scene identifier |
| `specs` | list[PrototypeSpec] | — | Component specs |
| `scale_range` | tuple | `(0.5, 1.5)` | Uniform range for random scale at instantiation |
| `orientation_range` | tuple | `(0, 2π)` | Uniform range for random orientation offset |

Use `.sample_instance(center, seed)` to produce a `PrototypeSceneInstance` at a given position.

---

## SpotlessSimulator methods

### Running the simulation

```python
sim = SpotlessSimulator(config)

# All-in-one
sim.run_full_simulation()

# All-in-one with spatial prototypes
from STpuppeteer.simulation import PrototypeSpec, PrototypeSpecInstance
spec = PrototypeSpec(pattern="cluster", n_cells=30, pattern_params={"radius": 20})
inst = PrototypeSpecInstance(spec=spec, center=np.array([100, 100]))
sim.run_full_simulation(prototype_instances=[inst])

# Step by step
sim.generate_gene_parameters()         # sample μ, θ per gene per cell type
sim.initialize_cells()                 # place nuclei, assign cell types, build Voronoi cells
sim.simulate_counts()                  # draw NB counts per cell per gene
sim.simulate_transcript_locations()    # assign spatial coordinates + leakage
```

### Alternative input paths

```python
# Use empirical scRNA-seq counts instead of synthetic priors
sim.fit_gene_parameters_from_counts(count_matrix, cell_types, gene_names=None)

# Supply a pre-existing count matrix directly
sim.set_counts(count_array, gene_names=None)

# Supply pre-segmented cell / nucleus polygons (skip geometry generation)
sim.load_polygons(
    cell_polygons=cell_polys,           # list of Shapely Polygon
    nucleus_polygons=nuc_polys,         # optional
    cell_types=cell_type_array,         # optional; inferred spatially if None
    nucleus_scale=0.5,                  # nucleus area fraction when nuclei not provided
    cell_ids=None,                      # optional list of IDs
)

# Pass pre-existing polygons through initialize_cells
sim.initialize_cells(
    input_cell_polygons=cell_polys,
    input_nucleus_polygons=nuc_polys,
    input_cell_types=cell_type_array,
)
```

### Saving and loading results

```python
sim.save_simple(output_dir, prefix="simulation")
# → {prefix}_transcripts.parquet, {prefix}_cells.parquet,
#   {prefix}_counts.npy, {prefix}_gene_params.csv

sim.save_spatialdata(path)           # SpatialData/Zarr (requires spatialdata)
sim.save_xenium(output_dir)          # 10x Xenium-compatible Parquet files

data = SpotlessSimulator.load_simple(output_dir, prefix="simulation")
# → dict with keys: cell_gdf, trs_df, gpar_df, count_array

sim.summary()                        # Print simulation state
```

### Result attributes

| Attribute | Type | Description |
| --- | --- | --- |
| `sim.cell_gdf` | GeoDataFrame | Cell and nucleus polygons with metadata — see columns below |
| `sim.gpar_df` | DataFrame | Gene parameters (`feature_name`, `gene_type`, `mu_ct_*`, `theta_ct_*`, `gene_leakage`) |
| `sim.count_array` | ndarray | Count matrix, shape `(n_cells, n_genes)` |
| `sim.trs_df` | DataFrame | Transcripts — see columns below |

#### cell_gdf columns

| Column | Description |
| --- | --- |
| `cell_id` | Unique cell identifier |
| `celltype` | Cell type label |
| `prototype_id` | Prototype instance ID (0 = background) |
| `centroid_x`, `centroid_y` | Nucleus centroid coordinates (µm) |
| `nucleus_geometry` | Shapely Polygon (nucleus boundary) — primary geometry |
| `nucleus_area` | Nucleus area (µm²) |
| `cell_geometry` | Shapely Polygon (Voronoi cell boundary) |
| `cell_area` | Cell area (µm²) |
| `scale` | Per-cell size scaling factor (relative to celltype mean cell area) |
| `nuc_scale` | Nucleus-level size scaling factor |
| `nuc_area_pct` | Nucleus area as a fraction of cell area |
| `leakage_percentage` | Cell-type leakage probability for this cell |

#### trs_df columns

| Column | Description |
| --- | --- |
| `cell_id` | Originating cell |
| `feature_name` | Gene name |
| `x_location`, `y_location` | Transcript coordinates (µm) |
| `z_location` | Uniform random z-depth in [0, 1] |
| `celltype_sim` | Cell type of the originating cell |
| `is_leaked` | 1 if transcript was placed outside its cell polygon |
| `overlaps_nucleus` | 1 if transcript location falls within the nucleus |

---

## Module architecture

```text
STpuppeteer/
└── simulation/
    ├── config.py           — SimulationConfig, MorphologySpec, PrototypeSpec, PrototypeScene, SpotlessConfig
    ├── simulation.py       — SpotlessSimulator (orchestrator)
    ├── cells.py            — cell-type assignment, spatial clustering
    ├── morphology.py       — nucleus polygon generation, Voronoi cell boundaries
    ├── spatial_patterns.py — cluster / ring / chain placement patterns
    ├── geometry.py         — polygon neighbor-finding, connectivity stats
    ├── gene_params.py      — gene parameter sampling, NB count sampling
    ├── priors.py           — Gamma prior definitions for marker/silent/theta
    ├── transcripts.py      — transcript coordinate placement, leakage
    ├── prototypes.py       — prototype niche insertion, CellLayout
    ├── io.py               — save/load (SpatialData, Parquet, NPY)
    ├── formats.py          — 10x Xenium format conversion
    └── utils.py            — shared helpers (polygon validation, prototype cell counting)
```

### Data flow

```text
config
  → gene_params.py     → gpar_df (μ, θ per gene per cell type)
  → spatial_patterns.py → cell centroid positions
  → cells.py           → cell type assignments
  → morphology.py      → nuclei polygons → Voronoi cell polygons → cell_gdf
  → gene_params.py     → count_array (NB sampling with scale factors)
  → transcripts.py     → trs_df (spatial coordinates + leakage)
  → io.py / formats.py → output files
```

---

## Supported output formats

| Format | Method | Notes |
| --- | --- | --- |
| Parquet + NPY + CSV | `save_simple()` | No extra dependencies |
| SpatialData (Zarr) | `save_spatialdata()` | Requires `pip install spatialdata` |
| 10x Xenium | `save_xenium()` | Xenium-compatible Parquet files |
