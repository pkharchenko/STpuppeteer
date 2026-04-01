# STPuppeteer

**STPuppeteer** generates synthetic spatial transcriptomics datasets with ground-truth cell annotations, transcript locations, and expression profiles — designed for benchmarking deconvolution, cell segmentation, and transcript-to-cell assignment methods.

---

## How it works

The simulator builds a synthetic tissue section in four stages:

```
SimulationConfig
      │
      ▼
1. Gene Parameters     — sample μ (expression level) and θ (overdispersion)
                          per gene per cell type using Gamma priors
      │
      ▼
2. Cell Geometry       — place nuclei via Poisson-disk sampling,
                          grow log-normal polygons, tile boundaries with Voronoi
      │
      ▼
3. Count Matrix        — draw transcript counts from NegBinom(μ·scale, θ)
                          per cell per gene
      │
      ▼
4. Transcript Locations — place each transcript inside its cell polygon;
                           a configurable fraction leaks outside (leakage model)
```

**Key design choices:**

- Cell-type-specific marker, housekeeping, and silent gene classes
- Per-cell size scaling so larger cells receive more transcripts proportionally
- Per-cell-type leakage probability for realistic cross-boundary contamination
- Shapely 2.x vector geometry throughout — no rasterisation

---

## Installation

```bash
pip install STpuppeteer
```

Or, to install with SpatialData output support:

```bash
pip install "STpuppeteer[spatialdata]"
```

For a fully reproducible conda environment (recommended for development):

```bash
conda env create -f environment.yml
conda activate STPuppeteer
```

---

## Quickstart

```python
from STpuppeteer.simulation import SimulationConfig, SpotlessSimulator

config = SimulationConfig(
    n_cells=200,
    n_celltype=3,
    celltype_proportion=[0.5, 0.3, 0.2],
    n_genes=500,
    n_markers=[100, 80, 60],           # marker genes per cell type
    leakage_by_celltype=[0.1, 0.15, 0.05],
    seed=42,
)

sim = SpotlessSimulator(config)
sim.run_full_simulation()

sim.save_simple("output/")           # CSV, Parquet, NPY
sim.save_spatialdata("output.zarr")  # SpatialData/Zarr
sim.save_xenium("output_xenium/")    # 10x Xenium-compatible format
```

---

## Tutorials

| Tutorial | Description |
|---|---|
| [Simulation Tutorial](notebooks/simulation_tutorial.ipynb) | Step-by-step walkthrough of the full pipeline — from configuration to spatial transcript placement, with figures at each stage |
| [Prototype Explorer](notebooks/prototype_explorer.ipynb) | Visual parameter scans for spatial patterns (cluster, ring, chain) and nucleus morphology |
| [Parameter Scan](notebooks/param_scan.ipynb) | How key parameters affect tissue composition, cell-type mixing, leakage, and marker gene discriminability |
