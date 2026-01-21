# Multi-Modal Photography Style Clustering Guide

This guide explains how to use the improved multi-modal feature extraction and clustering system for better photography style analysis.

## Overview

The new approach combines multiple feature types to capture photography style more comprehensively:

1. **Content/Semantic Features** - DinoV3 embeddings (what's in the photo)
2. **Color Style** - HSV and Lab color histograms (color palette)
3. **Texture Features** - Local Binary Patterns (LBP) and Gabor filters (texture patterns)
4. **Edge Statistics** - Edge density and orientation (composition style)

## Workflow

### Step 1: Extract Multi-Modal Features

```bash
cd /home/sonanhbui/projects/photographer-matching-poc
python src/scripts/encode_multimodal_features.py
```

**What this does:**
- Loads your existing DinoV3 features (from `image_features_dinov3.npz`)
- Extracts color histograms (HSV + Lab color spaces)
- Extracts texture features (LBP + Gabor filters)
- Extracts edge statistics (composition analysis)
- **Saves progress every 500 images** (incremental saving)
- **Resumes from where it left off** if interrupted
- Normalizes each feature type (L2 normalization)
- Combines them into a unified embedding
- Saves final output to `image_features_multimodal.npz`

**Resumable Processing:**
The script now saves progress incrementally, so you can:
- Stop and resume processing at any time
- Recover from crashes without losing progress
- Process large datasets in multiple sessions
- Progress is saved to `image_features_multimodal_temp.npz` and cleaned up when complete

**Configuration:**

Edit the `FEATURE_CONFIG` in the script to enable/disable features:

```python
FEATURE_CONFIG = {
    'use_dinov3': True,      # Semantic/content features
    'use_color_hsv': True,   # HSV color histogram
    'use_color_lab': True,   # Lab color histogram  
    'use_lbp': True,         # Local Binary Patterns
    'use_gabor': True,       # Gabor texture filters
    'use_edge_stats': True,  # Edge statistics
}
```

Adjust feature weights in the `main()` function:

```python
feature_weights = {
    'visual_style': 1.0,      # Color + texture + edge
    'semantic_content': 0.5,  # DinoV3 (reduce if focusing on style over content)
}
```

### Step 2: Cluster Multi-Modal Features

```bash
python src/scripts/cluster_multimodal_features.py
```

**What this does:**
- Loads multi-modal features
- Optionally applies PCA for dimensionality reduction
- Performs clustering (KMeans or HDBSCAN)
- Computes clustering quality metrics
- Generates visualizations
- Saves cluster assignments

**Configuration:**

```python
# Choose clustering method
CLUSTERING_METHOD = 'kmeans'  # or 'hdbscan'

# PCA configuration
USE_PCA = True
PCA_COMPONENTS = 128  # Reduce high-dimensional features

# KMeans configuration
MIN_K = 10

# HDBSCAN configuration (if using HDBSCAN)
HDBSCAN_CONFIG = {
    'min_cluster_size': 50,
    'min_samples': 10,
    'cluster_selection_epsilon': 0.0,
}
```

## Key Improvements Over Original Approach

### 1. Multi-Modal Features
- **Before:** Only DinoV3 (semantic content)
- **After:** Content + Color + Texture + Composition
- **Result:** Better captures "style" vs just "content"

### 2. Clustering Quality Metrics
The new script computes three metrics:

- **Silhouette Score** (0 to 1, higher is better)
  - Measures how similar objects are to their own cluster vs other clusters
  - > 0.5 is good, > 0.7 is excellent

- **Davies-Bouldin Index** (lower is better)
  - Measures average similarity between clusters
  - Lower values mean better separated clusters

- **Calinski-Harabasz Score** (higher is better)
  - Ratio of between-cluster to within-cluster variance
  - Higher means better defined clusters

### 3. HDBSCAN Support
- Density-based clustering (alternative to KMeans)
- Automatically finds number of clusters
- Handles clusters of varying density
- Identifies outliers/noise points
- Better for photography where some styles are rare

### 4. PCA Dimensionality Reduction
- Reduces feature dimensions before clustering
- Speeds up clustering
- Can improve cluster quality by removing noise
- Preserves most variance (typically >90%)

### 5. Better Visualizations
- Elbow curves with silhouette scores
- Interactive 3D UMAP plots (HTML)
- Clustering metrics summary

## Output Files

After running both scripts, you'll have:

```
results_multimodal_YYYYMMDD_HHMMSS/
├── clusters/
│   ├── clusters_kmeans_genre_1.csv          # Cluster assignments
│   ├── centroid_images_genre_1.csv          # Representative images
│   └── ...
├── visualizations/
│   ├── elbow_silhouette_genre_1.png         # Optimal k analysis
│   ├── cluster_plot_3d_kmeans_genre_1.html  # Interactive 3D plot
│   ├── cluster_plot_3d_kmeans_genre_1.png   # Static 3D plot
│   └── ...
└── clustering_metrics_summary.csv            # Quality metrics per genre
```

## Recommended Settings for Different Goals

### Focus on Color Style
```python
feature_weights = {
    'visual_style': 2.0,      # Emphasize color/texture
    'semantic_content': 0.5,  # De-emphasize content
}

# Or disable content entirely
FEATURE_CONFIG['use_dinov3'] = False
```

### Focus on Texture/Composition
```python
FEATURE_CONFIG = {
    'use_dinov3': True,
    'use_color_hsv': False,
    'use_color_lab': False,
    'use_lbp': True,
    'use_gabor': True,
    'use_edge_stats': True,
}
```

### Balance Content and Style
```python
feature_weights = {
    'visual_style': 1.0,
    'semantic_content': 1.0,
}
```

## Troubleshooting

### GPU Memory Issues
```python
# Reduce batch size
BATCH_SIZE = 16

# Use PCA with fewer components
PCA_COMPONENTS = 64

# Process fewer images at once
```

### Poor Clustering Quality
Check metrics in `clustering_metrics_summary.csv`:
- Low silhouette score (<0.3): Try different k or HDBSCAN
- High Davies-Bouldin (>2.0): Clusters may be overlapping
- Try different feature combinations
- Adjust feature weights

### HDBSCAN Finds Too Many Noise Points
```python
# Reduce min_cluster_size
HDBSCAN_CONFIG['min_cluster_size'] = 25

# Reduce min_samples  
HDBSCAN_CONFIG['min_samples'] = 5
```

### HDBSCAN Finds Too Few Clusters
```python
# Increase min_cluster_size
HDBSCAN_CONFIG['min_cluster_size'] = 100

# Use cluster_selection_epsilon for merging
HDBSCAN_CONFIG['cluster_selection_epsilon'] = 0.1
```

## Dependencies

Make sure you have these installed:

```bash
uv add numpy pandas scikit-learn opencv-python scikit-image scipy matplotlib plotly kaleido kneed tqdm
```

For GPU acceleration:
```bash
# cuML is already in your environment
# Make sure CUDA is available
```

## Performance Tips

1. **Use PCA** - Reduces computation time significantly
2. **Use GPU** - cuML is much faster than sklearn
3. **GPU-Accelerated Feature Extraction** - The multi-modal script now uses GPU for all operations:
   - Color histogram computation
   - Texture feature extraction (LBP, Gabor)
   - Edge detection and statistics
   - Feature normalization and concatenation
4. **Batch Processing** - Increase BATCH_SIZE if you have GPU memory
5. **Incremental Processing** - Process one genre at a time for very large datasets
6. **Memory Management** - GPU acceleration requires more memory but is much faster

## Next Steps

1. **Compare Results**: Run both old and new clustering, compare metrics
2. **Tune Weights**: Experiment with feature weights based on your use case
3. **Validate Clusters**: Manually check representative images in each cluster
4. **Iterate**: Adjust configurations based on clustering quality metrics

## Testing GPU Acceleration

Before running the full pipeline, test that GPU acceleration is working:

```bash
python src/scripts/test_gpu_acceleration.py
```

This will:
- Verify GPU libraries are available
- Benchmark feature extraction performance
- Show feature dimensions for each type
- Confirm GPU acceleration is enabled

## Example: Quick Start

```bash
# 1. Test GPU acceleration
python src/scripts/test_gpu_acceleration.py

# 2. Extract multi-modal features (GPU-accelerated)
python src/scripts/encode_multimodal_features.py

# 3. Try KMeans clustering
python src/scripts/cluster_multimodal_features.py

# 4. Check results
cat results_multimodal_*/clustering_metrics_summary.csv

# 5. Try HDBSCAN for comparison
# Edit cluster_multimodal_features.py:
#   CLUSTERING_METHOD = 'hdbscan'
python src/scripts/cluster_multimodal_features.py
```

## Questions?

- Silhouette scores: How well separated are clusters?
- Too many/few clusters: Adjust MIN_K or try HDBSCAN
- Style not captured well: Try different feature weights
- Want more color focus: Increase color histogram bins
- Want more texture detail: Add more Gabor frequencies/orientations

