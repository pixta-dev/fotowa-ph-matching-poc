import os
import pandas as pd
import numpy as np
import sqlite3
# No longer importing KMeans from sklearn
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Import for 3D plotting
import warnings
import argparse
import sys
import math
from datetime import datetime
from kneed import KneeLocator
import plotly.express as px
import logging


# --- GPU Setup and cuML Import ---
from cuml.cluster import KMeans
from cuml.manifold import UMAP  # Switched from TSNE to UMAP
import cupy

# Check for CUDA_VISIBLE_DEVICES to provide clear feedback
cuda_devices = os.environ.get('CUDA_VISIBLE_DEVICES')
if cuda_devices:
    print(f"Attempting to use GPU specified by CUDA_VISIBLE_DEVICES: {cuda_devices}")
else:
    print("CUDA_VISIBLE_DEVICES is not set. CUDA will use its default device (usually GPU 0).")

# This line will confirm cuML can access the GPU and print which one.
device_id = cupy.cuda.runtime.getDevice()
print(f"Successfully imported cuML KMeans. Using GPU: {device_id}")


# --- Configuration ---
# Construct paths relative to the script's location to make it runnable from anywhere
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

DB_PATH = os.path.join(PROJECT_ROOT, "data", "photographer.db")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "src", "image_features_dinov3_dinov3_vith16plus_pretrain_lvd1689m.npz")
RESULTS_DIR = os.path.join(PROJECT_ROOT, f"results__{FEATURES_PATH.split('/')[-1].split('.')[0]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}") # with feature file name
CLUSTERS_DIR = os.path.join(RESULTS_DIR, "clusters")
VISUALIZATIONS_DIR = os.path.join(RESULTS_DIR, "visualizations")

MIN_K = 10  # Set a minimum number of clusters


def create_output_dirs():
    """Create directories to store results and visualizations if they don't exist."""
    os.makedirs(CLUSTERS_DIR, exist_ok=True)
    os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)


def load_data(db_path, features_path):
    """
    Loads portfolio data from the SQLite database and image features from the .npz file,
    then merges them.
    """
    print("Loading data...")
    # Connect to SQLite and load portfolio data
    conn = sqlite3.connect(db_path)
    # You may need to adjust the table name
    portfolios_df = pd.read_sql_query("SELECT id, genre_id, photographer_id FROM portfolios", conn)
    conn.close()

    # Load image features
    data = np.load(features_path)
    image_ids = data['ids']
    features = data['features']

    # Create a DataFrame for features
    features_df = pd.DataFrame(features)
    features_df['id'] = image_ids

    # Merge features with portfolio data
    merged_df = pd.merge(features_df, portfolios_df, on='id', how='inner')
    print("Data loaded and merged successfully.")
    return merged_df


def get_genre_mappings(db_path):
    """Connects to the DB and gets the genre ID to slug mappings."""
    try:
        conn = sqlite3.connect(db_path)
        query = "SELECT id, slug FROM genres"
        df = pd.read_sql_query(query, conn)
        conn.close()
        return pd.Series(df.slug.values, index=df.id).to_dict()
    except Exception as e:
        print(f"Database connection failed: {e}")
        return {}


def find_optimal_k(data, max_k=15):
    """
    Finds the optimal number of clusters (k) for a given dataset using the elbow method.
    Uses cuML on the GPU.
    """
    print(f"Finding optimal k (max_k={max_k})...")
    distortions = []
    
    # Suppress UserWarning about memory leak on Windows with MKL
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(1, max_k + 1):
            km = KMeans(n_clusters=i, n_init=10, max_iter=300, random_state=42)
            km.fit(data)
            # cuML's inertia_ is a standard float, no .get() is needed.
            inertia = km.inertia_
            distortions.append(inertia)

    return range(1, max_k + 1), distortions


def auto_find_elbow(k_range, distortions, genre_id, min_k=2):
    """
    Finds the optimal k using the kneed library, which implements the "elbow" method.
    It also saves a diagnostic plot from the library.
    """
    print(f"Automatically finding elbow for Genre ID: {genre_id}...")
    try:
        kneedle = KneeLocator(
            k_range,
            distortions,
            curve='convex',
            direction='decreasing',
            S=1.0  # Sensitivity parameter, 1.0 is default, can be tuned.
        )
        optimal_k = kneedle.elbow

        if optimal_k is None:
            print(f"Warning: Could not automatically find elbow for genre {genre_id}. Defaulting to k=3.")
            optimal_k = 3
        else:
            print(f"Found optimal k = {optimal_k} for genre {genre_id}.")
            # Save the diagnostic plot from kneed
            knee_plot_path = os.path.join(VISUALIZATIONS_DIR, f"knee_plot_genre_{genre_id}.png")
            kneedle.plot_knee()
            plt.savefig(knee_plot_path)
            plt.close()
            print(f"Knee plot saved to {knee_plot_path}")

    except Exception as e:
        print(f"Error finding elbow for genre {genre_id}: {e}. Defaulting to k=3.")
        optimal_k = 3

    # Ensure k is at least min_k.
    if optimal_k < min_k:
        print(f"Warning: Auto-detected elbow is at k={optimal_k}, which is less than the minimum of {min_k}. Using k={min_k} instead.")
        return min_k

    return optimal_k


def plot_elbow_curve(k_range, distortions, genre_id, save_path, optimal_k=None):
    """Plots and saves the elbow curve, marking the chosen k."""
    plt.figure(figsize=(10, 5))
    plt.plot(k_range, distortions, 'bx-')
    plt.xlabel('Number of clusters (k)')
    plt.ylabel('Distortion (Inertia)')
    plt.title(f'Elbow Method for Genre ID: {genre_id}')

    if optimal_k:
        # Get distortion value for the optimal_k to draw the line correctly
        optimal_k_index = k_range.index(optimal_k)
        distortion_at_k = distortions[optimal_k_index]
        
        plt.vlines(optimal_k, plt.ylim()[0], distortion_at_k, 
                   linestyles='dashed', colors='r', label=f'Optimal k = {optimal_k}')
        plt.legend()

    plt.savefig(save_path)
    plt.close()


def create_and_save_3d_plot(features_3d, labels, cluster_df, genre_id, genre_name):
    """Creates and saves a 3D scatter plot using Plotly for interactivity."""
    try:
        # Add UMAP coordinates and cluster labels to the DataFrame for hover info
        plot_df = cluster_df.copy()
        plot_df.rename(columns={'id': 'portfolio_id'}, inplace=True) # Rename for hover tooltip
        plot_df['umap_x'] = features_3d[:, 0]
        plot_df['umap_y'] = features_3d[:, 1]
        plot_df['umap_z'] = features_3d[:, 2]
        plot_df['cluster'] = labels

        fig = px.scatter_3d(
            plot_df,
            x='umap_x',
            y='umap_y',
            z='umap_z',
            color='cluster',
            hover_data=['photographer_id', 'portfolio_id', 'cluster'],
            title=f'3D UMAP Projection of Image Features for Genre: {genre_name}',
            labels={'umap_x': 'UMAP 1', 'umap_y': 'UMAP 2', 'umap_z': 'UMAP 3'},
            height=800
        )
        fig.update_traces(marker=dict(size=2))

        # Save to PNG
        output_path_png = os.path.join(
            VISUALIZATIONS_DIR, f"cluster_plot_3d_genre_{genre_id}.png"
        )
        fig.write_image(output_path_png)

        # Save to HTML
        output_path_html = os.path.join(
            VISUALIZATIONS_DIR, f"cluster_plot_3d_genre_{genre_id}.html"
        )
        fig.write_html(output_path_html, full_html=False, include_plotlyjs='cdn')

        logging.info(f"Saved 3D cluster plot (PNG and HTML) to {output_path_png} and {output_path_html}")

    except Exception as e:
        logging.error(f"Failed to create or save 3D plot for genre {genre_name}: {e}")


def plot_summary_elbows(elbow_data, save_path):
    """Plots a grid of all elbow curves in a single summary image."""
    num_genres = len(elbow_data)
    if num_genres == 0:
        return
    
    cols = int(math.ceil(math.sqrt(num_genres)))
    rows = int(math.ceil(num_genres / cols))
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
    axes = axes.flatten()
    
    for i, (genre_id, (k_range, distortions, optimal_k)) in enumerate(elbow_data.items()):
        ax = axes[i]
        ax.plot(k_range, distortions, 'bx-')
        ax.set_title(f'Genre ID: {genre_id}')
        ax.set_xlabel('k')
        ax.set_ylabel('Inertia')

        if optimal_k:
            ax.axvline(x=optimal_k, linestyle='--', color='r', label=f'k={optimal_k}')
            ax.legend()
        
    for j in range(num_genres, len(axes)):
        axes[j].set_visible(False)
        
    fig.suptitle('Elbow Method Comparison Across Genres', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path)
    plt.close()


def plot_summary_clusters_3d(cluster_data, save_path):
    """Plots a grid of all 3D cluster visualizations in a single summary image."""
    num_genres = len(cluster_data)
    if num_genres == 0:
        return

    cols = int(math.ceil(math.sqrt(num_genres)))
    rows = int(math.ceil(num_genres / cols))

    fig = plt.figure(figsize=(cols * 6, rows * 5))
    fig.suptitle('3D UMAP Visualization Comparison Across Genres', fontsize=16)

    for i, (genre_id, (features, labels)) in enumerate(cluster_data.items()):
        ax = fig.add_subplot(rows, cols, i + 1, projection='3d')
        ax.scatter(features[:, 0], features[:, 1], features[:, 2], c=labels, cmap='viridis', s=5)
        ax.set_title(f'Genre ID: {genre_id}')
        ax.set_xlabel('Dim 1')
        ax.set_ylabel('Dim 2')
        ax.set_zlabel('Dim 3')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path)
    plt.close()


def main():
    """Main function to run the clustering process."""
    create_output_dirs()
    data_df = load_data(DB_PATH, FEATURES_PATH)
    genre_map = get_genre_mappings(DB_PATH)

    elbow_data = {}
    cluster_data = {}

    # Group by genre and perform clustering for each
    for genre_id, group in data_df.groupby('genre_id'):
        print(f"\n--- Processing Genre ID: {genre_id} ---")
        
        # Exclude non-feature columns
        features = group.drop(columns=['id', 'genre_id', 'photographer_id']).values

        if len(features) < 2:
            print(f"Skipping genre {genre_id} due to insufficient data (less than 2 samples).")
            continue

        # Scale features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)

        # cuML requires float32 for performance
        features_scaled = features_scaled.astype('float32')

        # Find optimal k and plot elbow curve
        max_k = min(15, len(features) - 1) # k cannot be larger than n_samples
        if max_k < 2:
            print(f"Skipping genre {genre_id} as k cannot be determined (less than 2 samples).")
            continue

        k_range, distortions = find_optimal_k(features_scaled, max_k=max_k)

        # Automatically determine the optimal k
        k_range_list = list(k_range)
        optimal_k = auto_find_elbow(k_range_list, distortions, genre_id, min_k=MIN_K)
        
        # Plot and save the elbow curve with the optimal k marked
        plot_path = os.path.join(VISUALIZATIONS_DIR, f"elbow_genre_{genre_id}.png")
        plot_elbow_curve(k_range_list, distortions, genre_id, plot_path, optimal_k=optimal_k)
        print(f"Elbow curve saved to {plot_path}")

        # Perform KMeans with the dynamically found k
        print(f"Performing KMeans with k={optimal_k}...")
        
        kmeans = KMeans(n_clusters=optimal_k, n_init=10, max_iter=300, random_state=42)
        clusters = kmeans.fit_predict(features_scaled)
        centroids = kmeans.cluster_centers_

        # clusters is returned as a NumPy array from cuML when the input is NumPy
        clusters_cpu = clusters

        # Find the image closest to each centroid
        centroid_images = {}
        for i in range(optimal_k):
            # Get all points in the current cluster
            cluster_points_indices = np.where(clusters_cpu == i)[0]
            if len(cluster_points_indices) == 0:
                continue
            
            cluster_points = features_scaled[cluster_points_indices]
            
            # Calculate distance from each point to the centroid
            centroid = centroids[i]
            distances = np.linalg.norm(cluster_points - centroid, axis=1)
            
            # Find the index of the point with the minimum distance
            closest_point_index_in_cluster = np.argmin(distances)
            original_index = cluster_points_indices[closest_point_index_in_cluster]
            
            # Get the ID of that image
            image_id = group['id'].iloc[original_index]
            centroid_images[i] = image_id
        
        # Save the centroid image mappings
        centroid_df = pd.DataFrame(list(centroid_images.items()), columns=['cluster', 'centroid_image_id'])
        centroid_path = os.path.join(CLUSTERS_DIR, f"centroid_images_genre_{genre_id}.csv")
        centroid_df.to_csv(centroid_path, index=False)
        print(f"Centroid images mapping saved to {centroid_path}")

        # Save the results
        result_df = pd.DataFrame({'id': group['id'], 'cluster': clusters_cpu})
        result_path = os.path.join(CLUSTERS_DIR, f"clusters_genre_{genre_id}.csv")
        result_df.to_csv(result_path, index=False)
        print(f"Clustering results saved to {result_path}")

        # --- Visualize Clusters with UMAP ---
        print("Reducing dimensionality with UMAP for 3D visualization...")
        umap = UMAP(n_components=3, random_state=42)
        features_3d = umap.fit_transform(features_scaled)
        
        # UMAP results are also returned as a NumPy array
        features_3d_cpu = features_3d

        # Get genre name for plot title
        genre_name = genre_map.get(genre_id, f"Unknown Genre ({genre_id})")

        # Create a DataFrame for the current genre group to pass to the plotting function
        cluster_info_df = pd.DataFrame({
            'id': group['id'],
            'photographer_id': group['photographer_id'], # Assuming photographer_id is in the original df
        })

        # Create and save the interactive 3D plot
        create_and_save_3d_plot(features_3d_cpu, clusters_cpu, cluster_info_df, genre_id, genre_name)
        logging.info(f"3D Cluster visualization saved for genre {genre_name}")


        # Store data for summary plots, including the optimal k
        elbow_data[genre_id] = (k_range_list, distortions, optimal_k)
        cluster_data[genre_id] = (features_3d_cpu, clusters_cpu)

    # --- Generate Summary Plots ---
    print("\n--- Generating Summary Visualizations ---")
    summary_elbow_path = os.path.join(VISUALIZATIONS_DIR, "summary_elbow_plots.png")
    plot_summary_elbows(elbow_data, summary_elbow_path)
    print(f"Elbow summary plot saved to {summary_elbow_path}")

    summary_cluster_path = os.path.join(VISUALIZATIONS_DIR, "summary_cluster_plots_3d.png")
    plot_summary_clusters_3d(cluster_data, summary_cluster_path)
    print(f"3D cluster summary plot saved to {summary_cluster_path}")

    print("\nClustering process complete.")


if __name__ == "__main__":
    main()
