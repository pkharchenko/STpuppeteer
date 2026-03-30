# SpotlessTxSim 

## Quick Start

```python
from STpuppeteer.simulation import SimulationConfig, SpotlessSimulator

# Configure simulation
config = SimulationConfig(
    n_cells=100,
    n_celltype=3,
    n_genes=300,
    seed=42
)

# Run simulation
sim = SpotlessSimulator(config)
sim.run_full_simulation()

# Save results
sim.save_simple("output/")
```

See [`example_usage.py`](examples/example_usage.py) for complete examples.


## Documentation

**Start here:**
- **[QUICK_REFERENCE.md](docs/QUICK_REFERENCE.md)** - API reference and usage guide
- **[example_usage.py](examples/example_usage.py)** - Working code examples

**For developers:**
- **[ARCHITECTURE.txt](ARCHITECTURE.txt)** - Visual architecture diagram
- **[CHECKLIST.md](CHECKLIST.md)** - Completion checklist


## Installation

```bash
cd /path/to/SpotlessTxSim
pip install -e .
```

Optional dependencies:
```bash
# For SpatialData export
pip install spatialdata

# For UMAP visualization
pip install scanpy
```

---

## Features

### Simulation Components

1. **Cell Generation**
   - Realistic nucleus polygons
   - Voronoi cell boundaries
   - Multiple cell types

2. **Gene Expression**
   - Negative binomial counts
   - Cell-type-specific markers
   - Housekeeping genes

3. **Spatial Distribution**
   - Transcript locations within cells
   - Nuclear vs. cytoplasmic distribution
   - Configurable leakage

4. **Technical Effects**
   - Size-dependent expression
   - Transcript leakage
   - Background noise

### Output Formats

- **SpatialData** - Modern spatial omics format
- **Simple formats** - CSV, parquet, NPY
- **10x compatible** - parquet with specified columns (see [10x_FORMAT.md](docs/10x_FORMAT.md))

---

## Simulation Workflow

SpotlessTxSim generates SRT data in four sequential stages:

```
 CONFIG
   │
   ├──────────────────────────────────────┐
   ▼                                      ▼
STEP 1  Gene Parameters          STEP 2  Tissue Geometry
  • Marker genes  → high μ          • Poisson-disk nucleus centroids
  • Housekeeping  → mid  μ          • Log-normal nucleus polygons
  • Silent genes  → low  μ          • Voronoi cell boundaries
  • θ ~ Gamma prior (overdispersion) • Cell-type assignment + size factors
   │                                      │
   └──────────────────┬───────────────────┘
                      ▼
             STEP 3  Count Matrix  [C × G]
               μ_ig = μ_{g,ct} × scale_i
               λ_ig ~ Gamma(θ_g, μ_ig/θ_g)
               count_ig ~ Poisson(λ_ig)          ← NB distribution
                      │
                      ▼
             STEP 4  Spatial Placement
               • Sample (x, y) inside cell polygon
               • Leakage: Bernoulli → relocate outside cell
               • Nuclear overlap check; z ~ Uniform[0,1]
               • Output: transcript DataFrame with ground-truth labels
                      │
                      ▼
             OUTPUT
               SpatialData (Zarr) · CSV/Parquet/NPY · 10x Xenium format
```

**Key effects modelled:** cell morphology, cell-type-specific expression,
negative-binomial noise, size-dependent counts, transcript leakage,
sub-cellular (nuclear/cytoplasmic) localisation.

See [ARCHITECTURE.txt](ARCHITECTURE.txt) for full code architecture.

---

## Examples

### Basic Simulation

```python
from STpuppeteer.simulation import SimulationConfig, SpotlessSimulator

config = SimulationConfig(n_cells=100, n_genes=300, seed=42)
sim = SpotlessSimulator(config)
sim.run_full_simulation()
```

### Custom Configuration

```python
config = SimulationConfig(
    n_cells=200,
    n_celltype=3,
    celltype_proportion=[0.5, 0.3, 0.2],  # Proportions
    n_genes=500,
    n_markers=[100, 80, 60],        # Per celltype
    leakage_by_celltype=[0.1, 0.15, 0.05],
    seed=42
)
```

### Step-by-Step Control

```python
sim = SpotlessSimulator(config)
sim.generate_gene_parameters()
sim.initialize_cells()
sim.simulate_counts()
sim.simulate_transcript_locations()

# Access intermediate results
print(sim.cell_gdf.head())
print(sim.count_array.shape)
```

---


## Contributing

The modular architecture makes it easy to:
- Add new cell types or distributions
- Implement new prior specifications
- Add visualization tools
- Extend I/O formats

Each module is independent and testable.

---

## Citation

If you use SpotlessTxSim in your research, please cite:

```bibtex
@software{spotlesstxsim2026,
  title={SpotlessTxSim: Spatial Transcriptomics Simulation},
  author={[Your Name]},
  year={2026},
  url={https://github.com/yourusername/SpotlessTxSim}
}
```

---

## License

See [LICENSE](LICENSE) file for details.

---

## Support

- 📖 Documentation: See markdown files in this directory
- 🐛 Issues: [Create an issue](https://github.com/yourusername/SpotlessTxSim/issues)
- 💬 Questions: See [QUICK_REFERENCE.md](docs/QUICK_REFERENCE.md) for common patterns