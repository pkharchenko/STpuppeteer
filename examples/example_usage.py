"""
Example: Basic SpotlessTxSim Usage

This script demonstrates the refactored SpotlessTxSim API with a simple
spatial transcriptomics simulation.
"""

from SpotlessTxSim.simulation import SimulationConfig, SpotlessSimulator
import numpy as np

def main():
    print("=" * 70)
    print("SpotlessTxSim - Spatial Transcriptomics Simulation")
    print("=" * 70)
    print()
    
    # ========== Step 1: Configure Simulation ==========
    print("Step 1: Configuring simulation...")
    
    config = SimulationConfig(
        # Random seed for reproducibility
        seed=42,
        
        # Cell/Tissue structure
        n_cells=200,
        n_celltype=3,
        celltype_def=[0.5, 0.3, 0.2],  # Proportions
        buffer_radius=15.0,             # µm
        d_cell=5.0,                     # µm
        
        # Gene expression
        n_genes=500,
        n_markers=[100, 80, 60],        # Per celltype
        marker_mu=0.75,
        marker_cv=0.6,
        silence_mu=0.05,
        silence_cv=1.0,
        
        # Transcript behavior
        leakage_by_celltype=[0.1, 0.15, 0.05],  # Per celltype
        leak_dist_factor=1.0,
    )
    
    print(config.summary())
    print()
    
    # ========== Step 2: Run Simulation ==========
    print("Step 2: Running simulation...")
    print("-" * 70)
    
    sim = SpotlessSimulator(config)
    sim.run_full_simulation()
    
    print()
    print(sim.summary())
    print()
    
    # ========== Step 3: Examine Results ==========
    print("Step 3: Examining results...")
    print("-" * 70)
    
    # Cell data
    print("\nCell data (first 5 rows):")
    print(sim.cell_gdf[['cell_id', 'celltype', 'nucleus_area', 'cell_area', 'scale']].head())
    
    # Gene parameters
    print("\nGene parameters (first 5 rows):")
    print(sim.gpar_df[['feature_name', 'gene_type']].head())
    
    # Transcript counts
    print(f"\nCount matrix shape: {sim.count_array.shape}")
    print(f"Total transcripts: {sim.count_array.sum():,}")
    print(f"Mean transcripts per cell: {sim.count_array.sum(axis=1).mean():.1f}")
    print(f"Mean transcripts per gene: {sim.count_array.sum(axis=0).mean():.1f}")
    
    # Transcript locations
    print(f"\nTranscript locations: {len(sim.trs_df):,} transcripts")
    print(f"Leaked transcripts: {sim.trs_df['is_leaked'].sum()} "
          f"({100 * sim.trs_df['is_leaked'].mean():.1f}%)")
    print(f"Nuclear transcripts: {sim.trs_df['overlaps_nucleus'].sum()} "
          f"({100 * sim.trs_df['overlaps_nucleus'].mean():.1f}%)")
    
    # Celltype breakdown
    print("\nTranscripts per celltype:")
    ct_counts = sim.trs_df.groupby('celltype_sim').size()
    for ct, count in ct_counts.items():
        leaked = sim.trs_df[sim.trs_df['celltype_sim'] == ct]['is_leaked'].sum()
        print(f"  {ct}: {count:,} transcripts ({leaked} leaked, {100*leaked/count:.1f}%)")
    
    print()
    
    # ========== Step 4: Save Results ==========
    print("Step 4: Saving results...")
    print("-" * 70)
    
    # Save as simple formats
    output_dir = "example_output"
    paths = sim.save_simple(output_dir, prefix="example_sim")
    
    print(f"\nSaved simulation to '{output_dir}/':")
    for key, path in paths.items():
        print(f"  {key}: {path.name}")
    
    # Optionally save as SpatialData (requires spatialdata package)
    try:
        sdata_path = "example_output.zarr"
        sdata = sim.save_spatialdata(sdata_path, overwrite=True)
        print(f"\nSaved SpatialData to '{sdata_path}'")
        print(f"  Elements: {list(sdata.shapes.keys())} (shapes), "
              f"{list(sdata.points.keys())} (points), "
              f"{list(sdata.tables.keys())} (tables)")
    except ImportError:
        print("\nNote: Install 'spatialdata' to save in SpatialData format")
        print("  pip install spatialdata")
    
    print()
    print("=" * 70)
    print("Simulation complete!")
    print("=" * 70)


def example_step_by_step():
    """
    Example: Step-by-step simulation for fine-grained control.
    """
    print("\n" + "=" * 70)
    print("Advanced Example: Step-by-Step Simulation")
    print("=" * 70)
    print()
    
    # Configure
    config = SimulationConfig(
        n_cells=50,
        n_celltype=2,
        n_genes=100,
        seed=123
    )
    
    # Initialize simulator
    sim = SpotlessSimulator(config)
    
    # Step 1: Generate gene parameters
    print("1. Generating gene parameters...")
    sim.generate_gene_parameters()
    print(f"   Created parameters for {len(sim.gpar_df)} genes")
    
    # Step 2: Initialize cells
    print("2. Initializing cell geometries...")
    sim.initialize_cells()
    print(f"   Created {len(sim.cell_gdf)} cells")
    print(f"   Celltypes: {sim.cell_gdf['celltype'].value_counts().to_dict()}")
    
    # Step 3: Simulate counts
    print("3. Simulating transcript counts...")
    sim.simulate_counts()
    print(f"   Generated {sim.count_array.sum():,} total transcripts")
    
    # Step 4: Simulate locations
    print("4. Simulating transcript locations...")
    sim.simulate_transcript_locations()
    print(f"   Positioned {len(sim.trs_df):,} transcripts")
    
    print("\nDone!")


if __name__ == "__main__":
    # Run basic example
    main()
    
    # Uncomment to run advanced example
    # example_step_by_step()
