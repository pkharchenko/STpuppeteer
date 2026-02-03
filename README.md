# SpotlessTxSim 

## Quick Start

```python
from SpotlessTxSim.simulation import SimulationConfig, SpotlessSimulator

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

📖 **Start here:**
- **[QUICK_REFERENCE.md](docs/QUICK_REFERENCE.md)** - API reference and usage guide
- **[example_usage.py](examples/example_usage.py)** - Working code examples

🔧 **For developers:**
- **[ARCHITECTURE.txt](ARCHITECTURE.txt)** - Visual architecture diagram
- **[CHECKLIST.md](CHECKLIST.md)** - Completion checklist


## Original Description

SpotlessTxSim simulates spatial transcriptomics data at the transcript level.

Useful for:
- Analyzing segmentation methods
- Benchmarking algorithms
- Understanding spatial patterns
- Testing segmentation-free approaches

### Current Notebooks

1. `10_Ideal_Case_simulation.ipynb`: Generate counts and spatial locations
2. `11_Simulation_visualization.ipynb`: Visualize simulation results

**Note:** Old notebooks may require updates to use the new API. See migration guide in [REFACTORING.md](REFACTORING.md).

---

## Installation

```bash
cd /path/to/SpotlessTxSim
pip install -e .
```

Optional dependencies:
```bash
# For SpatialData export
pip install spatialdata

# For visualization
pip install matplotlib seaborn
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

## Architecture

```
SpotlessSimulator (Orchestrator)
        │
        ├─► Config Management (SimulationConfig)
        ├─► Cell Generation (cells.py)
        ├─► Spatial Operations (geometry.py)
        ├─► Gene Parameters (gene_params.py)
        ├─► Transcript Sampling (transcripts.py)
        ├─► Prior Distributions (priors.py)
        └─► I/O Operations (io.py)
```

See [ARCHITECTURE.txt](ARCHITECTURE.txt) for detailed diagram.

---

## Examples

### Basic Simulation

```python
from SpotlessTxSim.simulation import SimulationConfig, SpotlessSimulator

config = SimulationConfig(n_cells=100, n_genes=300, seed=42)
sim = SpotlessSimulator(config)
sim.run_full_simulation()
```

### Custom Configuration

```python
config = SimulationConfig(
    n_cells=200,
    n_celltype=3,
    celltype_def=[0.5, 0.3, 0.2],  # Proportions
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
- 💬 Questions: See [QUICK_REFERENCE.md](QUICK_REFERENCE.md) for common patterns

---

## Acknowledgments

Built on top of:
- `shapely` for geometric operations
- `geopandas` for spatial data
- `torch` for probability distributions
- `scipy` for graph algorithms
- `spatialdata` for modern spatial omics format (optional)

---

**Ready to use!** See [QUICK_REFERENCE.md](QUICK_REFERENCE.md) to get started.
