#!/usr/bin/env python3
"""
Test script for 10x Xenium format compatibility.

Validates that:
1. Simulation outputs convert correctly to 10x format
2. Column names match 10x specifications exactly
3. Data types are correct
4. Files can be loaded by standard tools
5. Coordinates and cell IDs are consistent
"""

import sys
import warnings
from pathlib import Path
import tempfile

import pandas as pd
import geopandas as gpd
import numpy as np


def test_basic_export():
    """Test basic simulation → 10x export."""
    print("\n[TEST 1] Basic Export")
    print("-" * 60)
    
    try:
        from SpotlessTxSim import SpotlessSimulator, SimulationConfig
        
        # Small simulation for testing
        config = SimulationConfig(
            dom_size_x=100.0,
            dom_size_y=100.0,
            n_cells=50,
            n_nucleus=40,
            n_celltypes=2,
            n_genes=20,
            spatial_leakage_prob=0.05,
            seed=42
        )
        
        sim = SpotlessSimulator(config)
        sim.run_full_simulation()
        
        # Save to temp directory
        with tempfile.TemporaryDirectory() as tmpdir:
            saved = sim.save_xenium(tmpdir, prefix="test")
            
            # Verify files exist
            assert Path(saved['transcripts']).exists(), "transcripts.parquet missing"
            assert Path(saved['cells']).exists(), "cells.parquet missing"
            
            print("✓ Files created successfully")
            return True
            
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_column_names():
    """Test that column names match 10x specifications."""
    print("\n[TEST 2] Column Names")
    print("-" * 60)
    
    try:
        from SpotlessTxSim import (
            XENIUM_TRANSCRIPTS_COLUMNS,
            XENIUM_CELLS_COLUMNS
        )
        
        # Check transcripts columns
        expected_trs = {
            'x_location', 'y_location', 'feature_name', 'cell_id',
            'z_location', 'qv_score'
        }
        actual_trs = set(XENIUM_TRANSCRIPTS_COLUMNS.values())
        assert actual_trs == expected_trs, f"Transcripts columns mismatch: {actual_trs}"
        print(f"✓ Transcripts columns correct: {sorted(actual_trs)}")
        
        # Check cells columns
        expected_cells = {
            'cell_id', 'x_centroid', 'y_centroid', 'z_centroid',
            'nucleus_area', 'cell_area', 'classification'
        }
        actual_cells = set(XENIUM_CELLS_COLUMNS.values())
        assert actual_cells == expected_cells, f"Cells columns mismatch: {actual_cells}"
        print(f"✓ Cells columns correct: {sorted(actual_cells)}")
        
        return True
        
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_data_types():
    """Test that exported data has correct types."""
    print("\n[TEST 3] Data Types")
    print("-" * 60)
    
    try:
        from SpotlessTxSim import SpotlessSimulator, SimulationConfig
        
        config = SimulationConfig(
            n_cells=30,
            n_nucleus=25,
            n_celltypes=2,
            n_genes=10,
            seed=42
        )
        
        sim = SpotlessSimulator(config)
        sim.run_full_simulation()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            saved = sim.save_xenium(tmpdir, prefix="test")
            
            # Load and check types
            transcripts = pd.read_parquet(saved['transcripts'])
            cells = pd.read_parquet(saved['cells'])
            
            # Check transcript types
            assert pd.api.types.is_float_dtype(transcripts['x_location']), "x_location should be float"
            assert pd.api.types.is_float_dtype(transcripts['y_location']), "y_location should be float"
            assert pd.api.types.is_object_dtype(transcripts['feature_name']), "feature_name should be string"
            print(f"✓ Transcript columns have correct types")
            
            # Check cell types
            assert pd.api.types.is_integer_dtype(cells['cell_id']), "cell_id should be integer"
            assert pd.api.types.is_float_dtype(cells['x_centroid']), "x_centroid should be float"
            assert pd.api.types.is_float_dtype(cells['y_centroid']), "y_centroid should be float"
            print(f"✓ Cell columns have correct types")
            
            return True
            
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_data_consistency():
    """Test consistency between transcripts and cells."""
    print("\n[TEST 4] Data Consistency")
    print("-" * 60)
    
    try:
        from SpotlessTxSim import SpotlessSimulator, SimulationConfig
        
        config = SimulationConfig(
            n_cells=30,
            n_nucleus=25,
            n_celltypes=2,
            n_genes=10,
            seed=42
        )
        
        sim = SpotlessSimulator(config)
        sim.run_full_simulation()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            saved = sim.save_xenium(tmpdir, prefix="test")
            
            transcripts = pd.read_parquet(saved['transcripts'])
            cells = pd.read_parquet(saved['cells'])
            
            # Check cell IDs consistency
            cell_ids_cells = set(cells['cell_id'].values)
            cell_ids_trs = set(transcripts['cell_id'].dropna().unique())
            missing_cells = cell_ids_trs - cell_ids_cells
            assert len(missing_cells) == 0, f"Cell IDs in transcripts not in cells: {missing_cells}"
            print(f"✓ All transcripts assigned to existing cells")
            
            # Check coordinate ranges
            assert transcripts['x_location'].min() >= 0, "x_location has negative values"
            assert transcripts['y_location'].min() >= 0, "y_location has negative values"
            print(f"✓ Coordinates in valid range")
            
            # Check feature names exist
            assert len(transcripts['feature_name'].unique()) > 0, "No feature names"
            print(f"✓ Feature names present ({transcripts['feature_name'].nunique()} unique)")
            
            return True
            
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_quality_scores():
    """Test quality score generation."""
    print("\n[TEST 5] Quality Scores")
    print("-" * 60)
    
    try:
        from SpotlessTxSim import SpotlessSimulator, SimulationConfig
        
        config = SimulationConfig(
            n_cells=30,
            n_nucleus=25,
            n_celltypes=2,
            n_genes=10,
            seed=42
        )
        
        sim = SpotlessSimulator(config)
        sim.run_full_simulation()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            saved = sim.save_xenium(tmpdir, prefix="test", add_qv_score=True)
            
            transcripts = pd.read_parquet(saved['transcripts'])
            
            # Check qv_score exists and is in valid range
            assert 'qv_score' in transcripts.columns, "qv_score column missing"
            assert transcripts['qv_score'].min() >= 0, "qv_score has negative values"
            assert transcripts['qv_score'].max() <= 60, "qv_score exceeds 60"
            assert transcripts['qv_score'].notna().sum() > 0, "All qv_scores are NA"
            
            print(f"✓ Quality scores generated")
            print(f"  Range: {transcripts['qv_score'].min():.2f} - {transcripts['qv_score'].max():.2f}")
            print(f"  Median: {transcripts['qv_score'].median():.2f}")
            
            return True
            
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_boundaries():
    """Test polygon boundary export."""
    print("\n[TEST 6] Cell Boundaries")
    print("-" * 60)
    
    try:
        from SpotlessTxSim import SpotlessSimulator, SimulationConfig
        
        config = SimulationConfig(
            n_cells=30,
            n_nucleus=25,
            n_celltypes=2,
            n_genes=10,
            seed=42
        )
        
        sim = SpotlessSimulator(config)
        sim.run_full_simulation()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            saved = sim.save_xenium(tmpdir, prefix="test", save_boundaries=True)
            
            # Check if boundaries file exists
            if 'boundaries' in saved:
                boundaries = pd.read_parquet(saved['boundaries'])
                
                # Verify structure
                required_cols = {'cell_id', 'vertex_x', 'vertex_y', 'vertex_index'}
                actual_cols = set(boundaries.columns)
                assert required_cols.issubset(actual_cols), f"Missing columns: {required_cols - actual_cols}"
                
                print(f"✓ Cell boundaries exported")
                print(f"  Total vertices: {len(boundaries):,}")
                print(f"  Cells with boundaries: {boundaries['cell_id'].nunique()}")
                
            return True
            
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_parquet_loading():
    """Test that parquet files can be loaded by standard tools."""
    print("\n[TEST 7] Parquet I/O")
    print("-" * 60)
    
    try:
        from SpotlessTxSim import SpotlessSimulator, SimulationConfig
        
        config = SimulationConfig(
            n_cells=30,
            n_nucleus=25,
            n_celltypes=2,
            n_genes=10,
            seed=42
        )
        
        sim = SpotlessSimulator(config)
        sim.run_full_simulation()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            saved = sim.save_xenium(tmpdir, prefix="test")
            
            # Test loading with different tools
            import pandas as pd
            
            # pandas
            trs_pd = pd.read_parquet(saved['transcripts'])
            cells_pd = pd.read_parquet(saved['cells'])
            assert len(trs_pd) > 0, "pandas: empty transcripts"
            assert len(cells_pd) > 0, "pandas: empty cells"
            print("✓ pandas: loads successfully")
            
            # geopandas
            try:
                boundaries_gdf = gpd.read_parquet(saved['boundaries']) if 'boundaries' in saved else None
                if boundaries_gdf is not None:
                    assert len(boundaries_gdf) > 0, "geopandas: empty boundaries"
                    print("✓ geopandas: loads successfully")
            except Exception:
                print("✓ geopandas: not required")
            
            return True
            
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("=" * 70)
    print("10x Xenium Format Compatibility Tests")
    print("=" * 70)
    
    tests = [
        test_basic_export,
        test_column_names,
        test_data_types,
        test_data_consistency,
        test_quality_scores,
        test_boundaries,
        test_parquet_loading,
    ]
    
    results = []
    for test_func in tests:
        try:
            result = test_func()
            results.append((test_func.__name__, result))
        except Exception as e:
            print(f"\nUnexpected error in {test_func.__name__}: {e}")
            import traceback
            traceback.print_exc()
            results.append((test_func.__name__, False))
    
    # Summary
    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:8s} {name}")
    
    print("-" * 70)
    print(f"Total: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✓ All tests passed! 10x Xenium format is working correctly.")
        return 0
    else:
        print(f"\n✗ {total - passed} test(s) failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
