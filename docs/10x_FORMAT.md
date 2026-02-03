# 10x Genomics Format Support

This document describes how SpotlessTxSim outputs are compatible with **10x Genomics Xenium In Situ** format, enabling direct integration with 10x analysis pipelines and downstream tools.

## Overview

The refactored SpotlessTxSim now includes native support for saving simulation outputs in the industry-standard 10x Xenium format. This ensures compatibility with:

- **10x Xenium spaceranger** - Official alignment and segmentation tool
- **10x Xenium Explorer** - Interactive visualization tool
- **Seurat/Scanpy/Bioconductor** - Standard single-cell analysis frameworks
- **Downstream Xenium analysis pipelines** - Published analysis workflows

## Standard Column Names

### Transcripts (transcripts.parquet)
```
Required:
  x_location      (float) - Transcript X position (µm)
  y_location      (float) - Transcript Y position (µm)
  feature_name    (str)   - Gene name

Optional:
  z_location      (float) - Z position (µm)
  cell_id         (int)   - Cell assignment (nullable)
  qv_score        (float) - Quality score (0-60)
```

### Cells (cells.parquet)
```
Required:
  cell_id         (int)   - Cell identifier
  x_centroid      (float) - Cell center X (µm)
  y_centroid      (float) - Cell center Y (µm)

Optional:
  z_centroid      (float) - Cell center Z (µm)
  nucleus_area    (float) - Area (µm²)
  cell_area       (float) - Area (µm²)
  classification  (str)   - Cell type
```

### Cell Boundaries (cell_boundaries.parquet)
```
  cell_id         (int)   - Cell reference
  vertex_x        (float) - Polygon vertex X
  vertex_y        (float) - Polygon vertex Y
  vertex_index    (int)   - Vertex order
```

## Usage Examples

### Basic 10x Xenium Export

```python
from pathlib import Path
from SpotlessTxSim import SpotlessSimulator, SimulationConfig

# Configure simulation
config = SimulationConfig(
    n_cells=1000,
    n_nucleus=800,
    n_celltypes=5,
    n_genes=200,
    # ... other parameters
)

# Run simulation
sim = SpotlessSimulator(config)
sim.run_full_simulation()

# Save in 10x Xenium format
output_dir = Path("xenium_output")
saved_files = sim.save_xenium(
    out_dir=output_dir,
    prefix="sample_01",
    add_qv_score=True,        # Add quality scores
    save_boundaries=True       # Save polygon boundaries
)

print(f"Saved to: {output_dir}")
print(f"  Transcripts: {saved_files['transcripts']}")
print(f"  Cells: {saved_files['cells']}")
print(f"  Boundaries: {saved_files['boundaries']}")
```

### Format Conversion from Other Formats

Convert existing simulation outputs to 10x format:

```python
import pandas as pd
import geopandas as gpd
from SpotlessTxSim.simulation import save_xenium_format

# Load existing simulation
cell_gdf = gpd.read_parquet("existing_cells.parquet")
trs_df = pd.read_parquet("existing_transcripts.parquet")

# Save in 10x format
saved_files = save_xenium_format(
    cell_gdf=cell_gdf,
    trs_df=trs_df,
    out_dir="xenium_output",
    prefix="converted",
    add_qv_score=True
)
```

### Using With 10x Xenium Explorer

Once saved, files can be directly loaded into 10x Xenium Explorer:

```bash
# After saving xenium format
ls xenium_output/
# sample_01_transcripts.parquet
# sample_01_cells.parquet
# sample_01_cell_boundaries.parquet

# Load in Xenium Explorer or spaceranger pipeline
xenium_explore --input xenium_output/
```

## Data Column Mapping

The module automatically handles mapping from SpotlessTxSim internal columns to 10x standard names:

### Transcript Mapping

| Internal Column | Xenium Column | Notes |
|---|---|---|
| `x` or `x_location` | `x_location` | Position in microns |
| `y` or `y_location` | `y_location` | Position in microns |
| `z` or `z_location` | `z_location` | Optional 3D coordinate |
| `feature_name` | `feature_name` | Gene name/ID |
| `cell_id` | `cell_id` | Cell assignment (nullable) |
| *generated* | `qv_score` | Quality score, auto-generated from Gamma(2, 10) |

### Cell Mapping

| Internal Column | Xenium Column | Notes |
|---|---|---|
| `cell_id` | `cell_id` | Unique cell identifier |
| *computed* | `x_centroid` | From polygon centroid |
| *computed* | `y_centroid` | From polygon centroid |
| `nucleus_area` | `nucleus_area` | Polygon area in µm² |
| `cell_area` | `cell_area` | Polygon area in µm² |
| `celltype` or similar | `classification` | Cell type annotation |

## Quality Score Generation

When `add_qv_score=True`, quality scores are sampled from a Gamma distribution:

```python
# Gamma(shape=2.0, scale=10) clipped to [0, 60]
# Median ≈ 20, typical range 0-60
# Matches empirical Xenium QV score distribution
```

This simulates realistic quality variations typical of in situ sequencing:
- **0-20**: Low quality (background, noise)
- **20-40**: Medium quality (typical transcripts)
- **40-60**: High quality (confident calls)

## File Format Details

### Parquet Format

All files are saved in **Apache Parquet** format with **snappy compression**:

```python
# Files are created with:
df.to_parquet(path, index=False, compression="snappy")

# Load with geopandas or pandas:
import geopandas as gpd
import pandas as pd

cells = pd.read_parquet("sample_01_cells.parquet")
transcripts = pd.read_parquet("sample_01_transcripts.parquet")
gdf = gpd.read_parquet("sample_01_cell_boundaries.parquet")
```

### Example File Sizes

For a typical simulation:
- 1M transcripts × 7 columns = ~150 MB (compressed)
- 10K cells × 6 columns = ~2 MB (compressed)
- Cell boundaries (10K cells) = ~50 MB (compressed)

### Example output structure

```
xenium_output/
├── sample_xenium_01_transcripts.parquet (150 MB)
│   └── 1,000,000 transcripts with locations and gene names
├── sample_xenium_01_cells.parquet (2 MB)
│   └── 10,000 cells with centroids and annotations
└── sample_xenium_01_cell_boundaries.parquet (50 MB)
    └── Polygon vertices for visualization
```

## Integration With Analysis Frameworks

### Scanpy/AnnData

```python
import pandas as pd
import anndata as ad
from scipy.sparse import csr_matrix

# Load data
tx = pd.read_parquet("transcripts.parquet")
cells = pd.read_parquet("cells.parquet")
boundaries = pd.read_parquet("cell_boundaries.parquet")

# Filter and align
tx = tx[tx['cell_id'].notna() & (tx['cell_id'] != 0)]

# Ensure cell_id is a string/category for consistent indexing
tx['feature_name'] = tx['feature_name'].astype('category')
tx['cell_id'] = tx['cell_id'].astype('category')

# Build Count Matrix (Genes x Cells)
counts = csr_matrix(
    (pd.np.ones(len(tx)), 
    (tx['feature_name'].cat.codes, tx['cell_id'].cat.codes))
)

# Create AnnData
adata = ad.AnnData(
    X=counts.T,
    obs=cells.set_index('cell_id').loc[tx['cell_id'].cat.categories],
    var=pd.DataFrame(index=tx['feature_name'].cat.categories)
)

# Store spatial coordinates in obsm
adata.obsm['spatial'] = adata.obs[['x_centroid', 'y_centroid']].values

# Store boundaries in uns
adata.uns['cell_boundaries'] = boundaries[
    boundaries['cell_id'].isin(adata.obs_names.astype(int))
]
```
### Bioconductor

```R
library(SpatialFeatureExperiment)
library(arrow)
library(Matrix)
library(sf)

# Load & Filter Transcripts
tx <- read_parquet("transcripts.parquet")
tx <- subset(tx, !is.na(cell_id) & cell_id != 0)

# Build Count Matrix
genes <- factor(tx$feature_name)
cells <- factor(tx$cell_id)

counts_mat <- sparseMatrix(
  i = as.integer(genes), 
  j = as.integer(cells), 
  x = 1,
  dimnames = list(levels(genes), levels(cells))
)

# Construct Polygons
bnds <- read_parquet("cell_boundaries.parquet")
bnds <- bnds[order(bnds$cell_id, bnds$vertex_index), ] 

# Convert to sf points, then aggregate by cell_id into POLYGONS
pts_sf <- st_as_sf(bnds, coords = c("vertex_x", "vertex_y"))
polys  <- aggregate(pts_sf$geometry, 
                    by  = list(cell_id = bnds$cell_id), 
                    FUN = function(x) st_cast(st_combine(x), "POLYGON"))

# Set rownames for alignment
rownames(polys) <- as.character(polys$cell_id)

# Align & Create Object
meta_df <- read_parquet("cells.parquet")
ids     <- Reduce(intersect, list(colnames(counts_mat), 
                                  as.character(meta_df$cell_id), 
                                  rownames(polys)))

# Create object
sfe <- SpatialFeatureExperiment(
  assays  = list(counts = counts_mat[, ids]),
  colData = DataFrame(meta_df[match(ids, meta_df$cell_id), ]),
  colGeometries = list(cell_seg = polys[ids, ]),
  spatialCoordsNames = c("x_centroid", "y_centroid")
)
```


## Troubleshooting

### "Missing column x_location"
Ensure input DataFrame has `x` or `x_location` column:
```python
# Rename if necessary
trs_df = trs_df.rename(columns={'position_x': 'x'})
```

### "Cannot compute centroids"
Ensure GeoDataFrame has valid geometry:
```python
# Verify geometry is not empty
assert cell_gdf.geometry.is_valid.all()
```

### "Output file too large"
Snappy compression should reduce size by ~30%. If still large:
- Filter to subset of cells/genes before saving
- Use `save_boundaries=False` to skip polygon data
- Downsample transcript locations

## See Also

- [10x Xenium Documentation](https://support.10xgenomics.com/spatial-gene-expression/software/pipelines/latest/output)
- [10x File Format Specifications](https://support.10xgenomics.com/spatial-gene-expression/software/overview/file-formats)
- [SpotlessTxSim API Reference](QUICK_REFERENCE.md)
- [Architecture Overview](ARCHITECTURE.txt)
