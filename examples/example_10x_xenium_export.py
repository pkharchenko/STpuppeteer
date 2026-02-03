#!/usr/bin/env python3
"""
Example: Save SpotlessTxSim output in 10x Xenium format.

This script demonstrates how to run a SpotlessTxSim simulation and export
the results in industry-standard 10x Xenium format, compatible with:
- 10x Xenium spaceranger (alignment)
- 10x Xenium Explorer (visualization)
- Standard analysis frameworks (Scanpy, Seurat, etc.)
"""

from pathlib import Path
import sys

# Import SpotlessTxSim
from SpotlessTxSim import SpotlessSimulator, SimulationConfig


def main():
    """Run simulation and save in 10x Xenium format."""
    
    # === CONFIGURATION ===
    print("=" * 70)
    print("SpotlessTxSim → 10x Xenium Format Example")
    print("=" * 70)
    
    # Create output directory
    output_dir = Path("xenium_output")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # === STEP 1: Configure Simulation ===
    print("\n[1/3] Configuring simulation...")
    config = SimulationConfig(
        # Spatial domain
        dom_size_x=500.0,              # Microns
        dom_size_y=500.0,              # Microns
        
        # Cell populations
        n_cells=500,                    # Total cells
        n_nucleus=400,                  # Nuclei (some cells may not have)
        n_celltypes=4,                  # Cell types: T, B, Macrophage, Endothelial
        
        # Gene expression
        n_genes=100,                    # Features to simulate
        
        # Parameters
        celltype_params={
            "T": {"n_cells": 250, "avg_counts": 50},
            "B": {"n_cells": 150, "avg_counts": 45},
            "Mac": {"n_cells": 80, "avg_counts": 60},
            "EC": {"n_cells": 20, "avg_counts": 35},
        },
        
        # Spatial leakage
        spatial_leakage_prob=0.05,      # 5% of transcripts outside cell
        leakage_range_um=5.0,           # Max 5 µm away from boundary
        
        # Expression parameters
        mu_avg=200.0,                   # Average counts per gene
        theta_prior=5.0,                # NB dispersion
        
        # Random seed for reproducibility
        seed=42
    )
    
    print(f"  Domain: {config.dom_size_x} × {config.dom_size_y} µm")
    print(f"  Cells: {config.n_cells} ({config.n_celltypes} types)")
    print(f"  Genes: {config.n_genes}")
    print(f"  Spatial leakage: {config.spatial_leakage_prob*100:.1f}%")
    
    # === STEP 2: Run Simulation ===
    print("\n[2/3] Running simulation...")
    sim = SpotlessSimulator(config)
    sim.run_full_simulation()
    
    # Print statistics
    print(f"  Generated {len(sim.cell_gdf):,} cells")
    print(f"  Generated {len(sim.trs_df):,} transcripts")
    print(f"  Count matrix shape: {sim.count_array.shape}")
    
    # === STEP 3: Save in 10x Xenium Format ===
    print("\n[3/3] Saving in 10x Xenium format...")
    saved_files = sim.save_xenium(
        out_dir=output_dir,
        prefix="sample_xenium_01",
        add_qv_score=True,              # Auto-generate quality scores
        save_boundaries=True             # Save polygon boundaries
    )
    
    print(f"\n✓ Success! Files saved to: {output_dir}")
    print(f"\nGenerated Files:")
    for name, path in saved_files.items():
        size_mb = path.stat().st_size / (1024**2)
        print(f"  {name:20s}: {path.name:45s} ({size_mb:7.2f} MB)")
    
    # === DEMONSTRATION: Load and Inspect ===
    print("\n" + "=" * 70)
    print("Dataset Summary (10x Xenium Format)")
    print("=" * 70)
    
    import pandas as pd
    import geopandas as gpd
    
    # Load files
    transcripts = pd.read_parquet(saved_files["transcripts"])
    cells = pd.read_parquet(saved_files["cells"])
    boundaries = pd.read_parquet(saved_files["boundaries"]) if "boundaries" in saved_files else None
    
    # Display transcripts
    print("\nTranscripts (first 5 rows):")
    print(transcripts.head().to_string(index=False))
    
    print(f"\nTranscript Statistics:")
    print(f"  Total: {len(transcripts):,}")
    print(f"  Features: {transcripts['feature_name'].nunique():,}")
    print(f"  Assigned to cells: {transcripts['cell_id'].notna().sum():,}")
    print(f"  Unassigned: {transcripts['cell_id'].isna().sum():,}")
    
    # Display cells
    print("\nCells (first 5 rows):")
    print(cells.head().to_string(index=False))
    
    print(f"\nCell Statistics:")
    print(f"  Total: {len(cells):,}")
    print(f"  Mean area: {cells['nucleus_area'].mean():.2f} µm²")
    print(f"  Area range: {cells['nucleus_area'].min():.2f} - {cells['nucleus_area'].max():.2f} µm²")
    
    # Display boundaries
    if boundaries is not None:
        print(f"\nCell Boundaries:")
        print(f"  Total vertices: {len(boundaries):,}")
        print(f"  Cells with boundaries: {boundaries['cell_id'].nunique():,}")
        print(f"  Avg vertices per cell: {len(boundaries) / boundaries['cell_id'].nunique():.1f}")
    
    # === NEXT STEPS ===
    print("\n" + "=" * 70)
    print("Next Steps")
    print("=" * 70)
    print("""
1. **Visualization**:
   - Load in 10x Xenium Explorer
   - Use: `xenium_explore --input xenium_output/`
   - Or load parquet files in custom visualization tools

2. **Analysis**:
   - Load in Scanpy/AnnData:
     ```python
     import pandas as pd
     import anndata as ad
     transcripts = pd.read_parquet('xenium_output/sample_xenium_01_transcripts.parquet')
     cells = pd.read_parquet('xenium_output/sample_xenium_01_cells.parquet')
     # Create AnnData object...
     ```
   
   - Load in Seurat (R):
     ```r
     library(Seurat)
     transcripts <- arrow::read_parquet('xenium_output/sample_xenium_01_transcripts.parquet')
     cells <- arrow::read_parquet('xenium_output/sample_xenium_01_cells.parquet')
     # Create Seurat object...
     ```

3. **Processing**:
   - Use spaceranger for alignment (if real imaging data available)
   - Run cell type clustering/annotation
   - Perform spatial analysis (hotspots, co-localization, etc.)

4. **Publication**:
   - Format is compatible with GEO, SRA submission
   - Can share raw simulation files
   - Reproducible workflows

See `docs/10x_FORMAT.md` for detailed format specifications.
""")
    
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
        sys.exit(exit_code)
    except Exception as e:
        print(f"\n✗ Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
