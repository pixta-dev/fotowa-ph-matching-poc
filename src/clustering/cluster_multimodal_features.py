"""
Clustering script for multi-modal photography style features.

This script supports:
- KMeans clustering (GPU-accelerated)
- HDBSCAN for density-based clustering
- Multiple clustering quality metrics
- PCA for dimensionality reduction before clustering
"""

import os
import pandas as pd
import numpy as np
import sqlite3
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA as SKPCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import warnings
import argparse
import math
from datetime import datetime
from kneed import KneeLocator
import plotly.express as px
import logging

# --- GPU Setup and cuML Import ---
try:
    from cuml.cluster import KMeans, HDBSCAN
    from cuml.manifold import UMAP
    from cuml.decomposition import PCA as cuPCA
    import cupy
    
    cuda_devices = os.environ.get('CUDA_VISIBLE_DEVICES')
    if cuda_devices:
        print(f"Using GPU specified by CUDA_VISIBLE_DEVICES: {cuda_devices}")
    else:
        print("CUDA_VISIBLE_DEVICES not set. Using default GPU (usually GPU 0).")
    
    device_id = cupy.cuda.runtime.getDevice()
    print(f"Successfully imported cuML. Using GPU: {device_id}")
    GPU_AVAILABLE = True
except ImportError:
    print("WARNING: cuML not available. Falling back to CPU-based sklearn.")
    from sklearn.cluster import KMeans, HDBSCAN
    from sklearn.manifold import UMAP
    from sklearn.decomposition import PCA as cuPCA
    GPU_AVAILABLE = False

# --- Configuration ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

DB_PATH = os.path.join(PROJECT_ROOT, "data", "photographer.db")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "embeddings", "image_features_multimodal.npz")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "style", f"results_multimodal_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
CLUSTERS_DIR = os.path.join(RESULTS_DIR, "clusters")
VISUALIZATIONS_DIR = os.path.join(RESULTS_DIR, "visualizations")

# Clustering configuration
CLUSTERING_METHOD = 'kmeans'  # 'kmeans' or 'hdbscan'
USE_PCA = True  # Use PCA for dimensionality reduction before clustering
PCA_COMPONENTS = 128  # Number of PCA components (if USE_PCA=True)
MIN_K = 6  # Minimum number of clusters for KMeans

# HDBSCAN configuration
HDBSCAN_CONFIG = {
    'min_cluster_size': 50,
    'min_samples': 10,
    'cluster_selection_epsilon': 0.0,
    'metric': 'euclidean'
}

# Feature weights for combination
FEATURE_WEIGHTS = {
    'visual_style': 1.0,      # Color, texture, edge features
    'semantic_content': 0.5,  # DinoV3 semantic features
    'composition': 0.8,       # Main object position
}


def create_output_dirs():
    """Create directories to store results and visualizations."""
    os.makedirs(CLUSTERS_DIR, exist_ok=True)
    os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)


def load_data(db_path, features_path):
    """Load portfolio data from database and multimodal features."""
    print("Loading data...")
    
    # Load portfolio data from database
    conn = sqlite3.connect(db_path)
    portfolios_df = pd.read_sql_query("SELECT id, genre_id, photographer_id FROM portfolios", conn)
    conn.close()
    
    # Load multimodal features
    data = np.load(features_path, allow_pickle=True)
    image_ids = data['ids']
    
    feature_groups = {}
    if 'visual_style' in data:
        feature_groups['visual_style'] = data['visual_style']
    if 'semantic_content' in data:
        feature_groups['semantic_content'] = data['semantic_content']
    if 'composition' in data:
        feature_groups['composition'] = data['composition']

    # Fallback to 'features' key if individual groups are not present
    if not feature_groups:
        print("Individual feature groups not found, falling back to 'features' array.")
        features = data['features']
        features_df = pd.DataFrame(features)
    else:
        print("Found individual feature groups. They will be combined using configured weights.")
        # Placeholder DataFrame to be filled after feature combination
        num_samples = len(image_ids)
        # The number of columns will be determined after combination
        features_df = pd.DataFrame(index=range(num_samples))

    
    # Print metadata if available
    if 'metadata' in data:
        print("\nFeature metadata from source:")
        metadata = str(data['metadata'])
        print(metadata)
    
    features_df['id'] = image_ids
    
    # Merge with portfolio data
    merged_df = pd.merge(features_df, portfolios_df, on='id', how='inner')
    print(f"Data loaded and merged successfully. Total samples: {len(merged_df)}")
    
    # Return feature groups separately for combination
    if feature_groups:
        return merged_df, feature_groups
    else:
        return merged_df, None


def get_genre_mappings(db_path):
    """Get genre ID to slug mappings from database."""
    try:
        conn = sqlite3.connect(db_path)
        query = "SELECT id, slug FROM genres"
        df = pd.read_sql_query(query, conn)
        conn.close()
        return pd.Series(df.slug.values, index=df.id).to_dict()
    except Exception as e:
        print(f"Database connection failed: {e}")
        return {}


def normalize_features(features, method='l2'):
    """Normalize features to balance their influence."""
    # This is a simplified, CPU-only version for the clustering script
    if method == 'l2':
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        return features / (norms + 1e-7)
    elif method == 'standard':
        mean = np.mean(features, axis=0)
        std = np.std(features, axis=0)
        return (features - mean) / (std + 1e-7)
    return features


def combine_feature_groups(feature_groups, weights, normalization='l2'):
    """Combine multiple feature groups with weighting."""
    combined_features = []
    print("\nCombining features with the following weights:")
    
    for name, features in feature_groups.items():
        if name not in weights or weights[name] == 0:
            print(f"  - Skipping {name} (weight 0 or not specified)")
            continue

        if features.ndim == 1:
            features = features.reshape(-1, 1)

        features_norm = normalize_features(features, method=normalization)
        weight = weights.get(name, 1.0)
        features_weighted = features_norm * weight
        combined_features.append(features_weighted)
        print(f"  - {name}: shape={features.shape}, weight={weight}")

    if not combined_features:
        raise ValueError("No feature groups to combine. Check weights and feature names.")

    combined = np.hstack(combined_features)
    print(f"\nFinal combined feature dimension: {combined.shape[1]}")
    return combined


def apply_pca(features, n_components, use_gpu=True):
    """Apply PCA for dimensionality reduction."""
    print(f"Applying PCA to reduce dimensions from {features.shape[1]} to {n_components}...")
    
    if use_gpu and GPU_AVAILABLE:
        pca = cuPCA(n_components=n_components)
        features_reduced = pca.fit_transform(features.astype('float32'))
        explained_variance = pca.explained_variance_ratio_.sum()
        if hasattr(features_reduced, 'get'):
            features_reduced = features_reduced.get()  # Convert to numpy if CuPy array
    else:
        pca = SKPCA(n_components=n_components, random_state=42)
        features_reduced = pca.fit_transform(features)
        explained_variance = pca.explained_variance_ratio_.sum()
    
    print(f"PCA complete. Explained variance: {explained_variance:.2%}")
    return features_reduced


def compute_clustering_metrics(features, labels):
    """Compute multiple clustering quality metrics."""
    # Filter out noise points (label -1 from HDBSCAN)
    mask = labels >= 0
    if mask.sum() < 2:
        return None
    
    features_filtered = features[mask]
    labels_filtered = labels[mask]
    
    # Need at least 2 clusters for silhouette score
    n_clusters = len(np.unique(labels_filtered))
    if n_clusters < 2:
        return None
    
    try:
        metrics = {
            'silhouette': silhouette_score(features_filtered, labels_filtered),
            'davies_bouldin': davies_bouldin_score(features_filtered, labels_filtered),
            'calinski_harabasz': calinski_harabasz_score(features_filtered, labels_filtered),
            'n_clusters': n_clusters,
            'n_noise': (labels == -1).sum(),
        }
        return metrics
    except Exception as e:
        print(f"Error computing metrics: {e}")
        return None


def find_optimal_k_with_metrics(data, max_k=15):
    """Find optimal k using elbow method + silhouette score."""
    print(f"Finding optimal k with metrics (max_k={max_k})...")
    distortions = []
    silhouette_scores = []
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(2, max_k + 1):  # Start from 2 for silhouette score
            km = KMeans(n_clusters=k, n_init=10, max_iter=300, random_state=42)
            labels = km.fit_predict(data)
            
            # Inertia
            distortions.append(km.inertia_)
            
            # Silhouette score
            try:
                score = silhouette_score(data, labels)
                silhouette_scores.append(score)
            except:
                silhouette_scores.append(0)
    
    return range(2, max_k + 1), distortions, silhouette_scores


def auto_find_elbow(k_range, distortions, genre_id, min_k=2):
    """Find optimal k using kneed library."""
    print(f"Automatically finding elbow for Genre ID: {genre_id}...")
    try:
        kneedle = KneeLocator(
            k_range,
            distortions,
            curve='convex',
            direction='decreasing',
            S=1.0
        )
        optimal_k = kneedle.elbow
        
        if optimal_k is None:
            print(f"Warning: Could not find elbow for genre {genre_id}. Defaulting to k=3.")
            optimal_k = 3
        else:
            print(f"Found optimal k = {optimal_k} for genre {genre_id}.")
            knee_plot_path = os.path.join(VISUALIZATIONS_DIR, f"knee_plot_genre_{genre_id}.png")
            kneedle.plot_knee()
            plt.savefig(knee_plot_path)
            plt.close()
    except Exception as e:
        print(f"Error finding elbow for genre {genre_id}: {e}. Defaulting to k=3.")
        optimal_k = 3
    
    if optimal_k < min_k:
        print(f"Warning: Auto-detected k={optimal_k} < min_k={min_k}. Using k={min_k}.")
        return min_k
    
    return optimal_k


def plot_elbow_and_silhouette(k_range, distortions, silhouette_scores, genre_id, save_path, optimal_k=None):
    """Plot elbow curve and silhouette scores side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Elbow curve
    axes[0].plot(k_range, distortions, 'bx-')
    axes[0].set_xlabel('Number of clusters (k)')
    axes[0].set_ylabel('Distortion (Inertia)')
    axes[0].set_title(f'Elbow Method - Genre ID: {genre_id}')
    
    if optimal_k:
        axes[0].axvline(x=optimal_k, linestyle='--', color='r', label=f'Optimal k = {optimal_k}')
        axes[0].legend()
    
    # Silhouette scores
    axes[1].plot(k_range, silhouette_scores, 'gx-')
    axes[1].set_xlabel('Number of clusters (k)')
    axes[1].set_ylabel('Silhouette Score')
    axes[1].set_title(f'Silhouette Analysis - Genre ID: {genre_id}')
    
    if optimal_k:
        axes[1].axvline(x=optimal_k, linestyle='--', color='r', label=f'Optimal k = {optimal_k}')
        axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def perform_hdbscan_clustering(features):
    """Perform HDBSCAN clustering."""
    print("Performing HDBSCAN clustering...")
    
    if GPU_AVAILABLE:
        clusterer = HDBSCAN(
            min_cluster_size=HDBSCAN_CONFIG['min_cluster_size'],
            min_samples=HDBSCAN_CONFIG['min_samples'],
            cluster_selection_epsilon=HDBSCAN_CONFIG['cluster_selection_epsilon'],
            metric=HDBSCAN_CONFIG['metric']
        )
    else:
        from sklearn.cluster import HDBSCAN as SKHDBSCAN
        clusterer = SKHDBSCAN(
            min_cluster_size=HDBSCAN_CONFIG['min_cluster_size'],
            min_samples=HDBSCAN_CONFIG['min_samples'],
            cluster_selection_epsilon=HDBSCAN_CONFIG['cluster_selection_epsilon'],
            metric=HDBSCAN_CONFIG['metric']
        )
    
    labels = clusterer.fit_predict(features.astype('float32'))
    
    # Convert to numpy if needed
    if hasattr(labels, 'get'):
        labels = labels.get()
    
    n_clusters = len(np.unique(labels[labels >= 0]))
    n_noise = (labels == -1).sum()
    
    print(f"HDBSCAN found {n_clusters} clusters with {n_noise} noise points")
    
    return labels, n_clusters


def create_and_save_3d_plot(features_3d, labels, cluster_df, genre_id, genre_name, method='kmeans'):
    """Create and save interactive 3D plot."""
    try:
        plot_df = cluster_df.copy()
        plot_df.rename(columns={'id': 'portfolio_id'}, inplace=True)
        plot_df['umap_x'] = features_3d[:, 0]
        plot_df['umap_y'] = features_3d[:, 1]
        plot_df['umap_z'] = features_3d[:, 2]
        plot_df['cluster'] = labels
        
        # Mark noise points for HDBSCAN
        if method == 'hdbscan':
            plot_df['cluster_label'] = plot_df['cluster'].apply(
                lambda x: 'Noise' if x == -1 else f'Cluster {x}'
            )
        else:
            plot_df['cluster_label'] = plot_df['cluster'].apply(lambda x: f'Cluster {x}')
        
        fig = px.scatter_3d(
            plot_df,
            x='umap_x',
            y='umap_y',
            z='umap_z',
            color='cluster_label',
            hover_data=['photographer_id', 'portfolio_id'],
            title=f'3D UMAP - {method.upper()} - Genre: {genre_name}',
            labels={'umap_x': 'UMAP 1', 'umap_y': 'UMAP 2', 'umap_z': 'UMAP 3'},
            height=800
        )
        fig.update_traces(marker=dict(size=2))
        
        # Save PNG
        output_path_png = os.path.join(
            VISUALIZATIONS_DIR, f"cluster_plot_3d_{method}_genre_{genre_id}.png"
        )
        fig.write_image(output_path_png)
        
        # Save HTML
        output_path_html = os.path.join(
            VISUALIZATIONS_DIR, f"cluster_plot_3d_{method}_genre_{genre_id}.html"
        )
        fig.write_html(output_path_html, full_html=False, include_plotlyjs='cdn')
        
        logging.info(f"Saved 3D plot to {output_path_png} and {output_path_html}")
        
    except Exception as e:
        logging.error(f"Failed to create 3D plot: {e}")


def main():
    """Main clustering function."""
    print("\n" + "="*70)
    print("  Multi-Modal Photography Style Clustering")
    print("="*70 + "\n")
    
    create_output_dirs()
    data_df, feature_groups = load_data(DB_PATH, FEATURES_PATH)
    genre_map = get_genre_mappings(DB_PATH)
    
    print(f"\nClustering configuration:")
    print(f"  Method: {CLUSTERING_METHOD}")
    print(f"  Use PCA: {USE_PCA}")
    if USE_PCA:
        print(f"  PCA components: {PCA_COMPONENTS}")
    if CLUSTERING_METHOD == 'hdbscan':
        print(f"  HDBSCAN config: {HDBSCAN_CONFIG}")
    
    # If feature groups are loaded, combine them using the specified weights
    if feature_groups:
        combined_features = combine_feature_groups(feature_groups, FEATURE_WEIGHTS)
        # Replace placeholder columns in data_df with combined features
        feature_columns = [f'f_{i}' for i in range(combined_features.shape[1])]
        features_df = pd.DataFrame(combined_features, columns=feature_columns, index=data_df.index)
        # Drop old placeholder columns if any, and join new features
        data_df = data_df.drop(data_df.columns.drop(['id', 'genre_id', 'photographer_id']), axis=1)
        data_df = data_df.join(features_df)
    
    print()
    
    all_metrics = {}
    
    # Process each genre
    for genre_id, group in data_df.groupby('genre_id'):
        print(f"\n{'='*70}")
        print(f"  Processing Genre ID: {genre_id} ({genre_map.get(genre_id, 'Unknown')})")
        print(f"{'='*70}\n")
        
        # Extract features
        features = group.drop(columns=['id', 'genre_id', 'photographer_id']).values
        
        if len(features) < 2:
            print(f"Skipping genre {genre_id}: insufficient data.")
            continue
        
        # Scale features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        features_scaled = features_scaled.astype('float32')
        
        # Apply PCA if configured
        if USE_PCA and features_scaled.shape[1] > PCA_COMPONENTS:
            features_for_clustering = apply_pca(features_scaled, PCA_COMPONENTS, use_gpu=GPU_AVAILABLE)
        else:
            features_for_clustering = features_scaled
        
        # Perform clustering
        if CLUSTERING_METHOD == 'kmeans':
            # Find optimal k
            max_k = min(15, len(features) - 1)
            if max_k < 2:
                print(f"Skipping genre {genre_id}: insufficient samples for clustering.")
                continue
            
            k_range, distortions, silhouette_scores = find_optimal_k_with_metrics(
                features_for_clustering, max_k=max_k
            )
            
            k_range_list = list(k_range)
            optimal_k = auto_find_elbow(k_range_list, distortions, genre_id, min_k=MIN_K)
            
            # Plot elbow + silhouette
            plot_path = os.path.join(VISUALIZATIONS_DIR, f"elbow_silhouette_genre_{genre_id}.png")
            plot_elbow_and_silhouette(k_range_list, distortions, silhouette_scores, 
                                     genre_id, plot_path, optimal_k=optimal_k)
            
            # Perform KMeans
            print(f"Performing KMeans with k={optimal_k}...")
            kmeans = KMeans(n_clusters=optimal_k, n_init=10, max_iter=300, random_state=42)
            clusters = kmeans.fit_predict(features_for_clustering)
            
            if hasattr(clusters, 'get'):
                clusters = clusters.get()
            
            n_clusters = optimal_k
            
        elif CLUSTERING_METHOD == 'hdbscan':
            clusters, n_clusters = perform_hdbscan_clustering(features_for_clustering)
        
        else:
            raise ValueError(f"Unknown clustering method: {CLUSTERING_METHOD}")
        
        # Compute metrics
        metrics = compute_clustering_metrics(features_for_clustering, clusters)
        if metrics:
            all_metrics[genre_id] = metrics
            print("\nClustering Quality Metrics:")
            print(f"  Silhouette Score: {metrics['silhouette']:.3f} (higher is better)")
            print(f"  Davies-Bouldin Index: {metrics['davies_bouldin']:.3f} (lower is better)")
            print(f"  Calinski-Harabasz Score: {metrics['calinski_harabasz']:.1f} (higher is better)")
            print(f"  Number of clusters: {metrics['n_clusters']}")
            if 'n_noise' in metrics:
                print(f"  Noise points: {metrics['n_noise']}")
        
        # Save clustering results
        result_df = pd.DataFrame({'id': group['id'], 'cluster': clusters})
        result_path = os.path.join(CLUSTERS_DIR, f"clusters_{CLUSTERING_METHOD}_genre_{genre_id}.csv")
        result_df.to_csv(result_path, index=False)
        print(f"\nClustering results saved to {result_path}")
        
        # Find and save centroid images (only for KMeans)
        if CLUSTERING_METHOD == 'kmeans':
            centroid_images = {}
            centroids = kmeans.cluster_centers_
            
            for i in range(n_clusters):
                cluster_mask = clusters == i
                if cluster_mask.sum() == 0:
                    continue
                
                cluster_points = features_for_clustering[cluster_mask]
                centroid = centroids[i]
                distances = np.linalg.norm(cluster_points - centroid, axis=1)
                closest_idx = np.argmin(distances)
                
                original_idx = np.where(cluster_mask)[0][closest_idx]
                image_id = group['id'].iloc[original_idx]
                centroid_images[i] = image_id
            
            centroid_df = pd.DataFrame(list(centroid_images.items()), 
                                      columns=['cluster', 'centroid_image_id'])
            centroid_path = os.path.join(CLUSTERS_DIR, f"centroid_images_genre_{genre_id}.csv")
            centroid_df.to_csv(centroid_path, index=False)
            print(f"Centroid images saved to {centroid_path}")
        
        # Visualize with UMAP
        print("\nReducing dimensionality with UMAP for 3D visualization...")
        if GPU_AVAILABLE:
            umap = UMAP(n_components=3, random_state=42)
            features_3d = umap.fit_transform(features_for_clustering)
            if hasattr(features_3d, 'get'):
                features_3d = features_3d.get()
        else:
            from sklearn.manifold import UMAP as SKUMAP
            umap = SKUMAP(n_components=3, random_state=42)
            features_3d = umap.fit_transform(features_for_clustering)
        
        genre_name = genre_map.get(genre_id, f"Unknown ({genre_id})")
        cluster_info_df = pd.DataFrame({
            'id': group['id'],
            'photographer_id': group['photographer_id'],
        })
        
        create_and_save_3d_plot(features_3d, clusters, cluster_info_df, 
                               genre_id, genre_name, method=CLUSTERING_METHOD)
    
    # Save summary metrics
    if all_metrics:
        metrics_df = pd.DataFrame(all_metrics).T
        metrics_path = os.path.join(RESULTS_DIR, "clustering_metrics_summary.csv")
        metrics_df.to_csv(metrics_path)
        print(f"\n{'='*70}")
        print(f"Clustering metrics summary saved to {metrics_path}")
        print(f"{'='*70}\n")
    
    print("\nClustering process complete!")
    print(f"Results saved to: {RESULTS_DIR}\n")


if __name__ == "__main__":
    main()

