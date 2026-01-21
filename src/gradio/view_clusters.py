import gradio as gr
import sqlite3
import os
import pandas as pd
from glob import glob
import html
import math
import argparse

# --- Configuration ---
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DB_PATH = os.path.join(ROOT_DIR, "data", "photographer.db")
IMAGE_ROOT_DIR = "/mnt/md0/data/sonanh/fotowa_images"  # Base path for images

# --- Dynamic Path for Results ---
def find_latest_results_dir(root_dir):
    """Finds the latest multimodal results directory."""
    style_results_dir = os.path.join(root_dir, "results", "style")
    print(f"Searching for results in: {style_results_dir}")
    search_path = os.path.join(style_results_dir, "results_multimodal_*")
    result_dirs = sorted([d for d in glob(search_path) if os.path.isdir(d)])
    if not result_dirs:
        return None
    return result_dirs[-1]

def get_results_dir(input_dir=None):
    """Gets the results directory from input or finds the latest."""
    if input_dir:
        # Allow both full paths and paths relative to the project root
        if os.path.isabs(input_dir):
            path = input_dir
        else:
            path = os.path.join(ROOT_DIR, input_dir)
            
        if os.path.isdir(path):
            print(f"✅ Using specified results directory: {input_dir}")
            return path
        else:
            print(f"⚠️ Warning: Specified directory '{input_dir}' not found.")
            # Fallback to latest
    
    latest_dir = find_latest_results_dir(ROOT_DIR)
    if latest_dir:
        print(f"✅ Found latest results directory: {os.path.basename(latest_dir)}")
        return latest_dir
    
    print("⚠️ Warning: No results directory found. The app may not function correctly.")
    return os.path.join(ROOT_DIR, "results", "style", "results_multimodal_dummy")


# --- Database and Data Loading ---
def get_genre_mappings():
    """Connects to the DB and gets the genre ID to slug mappings."""
    try:
        conn = sqlite3.connect(DB_PATH)
        query = "SELECT id, slug FROM genres"
        df = pd.read_sql_query(query, conn)
        conn.close()
        return pd.Series(df.slug.values, index=df.id).to_dict()
    except Exception as e:
        print(f"Database connection failed: {e}")
        return {}

def get_image_paths():
    """Connects to the DB and gets the portfolio ID to image path mappings."""
    try:
        conn = sqlite3.connect(DB_PATH)
        query = "SELECT id, image_path FROM portfolios_with_s3_path"
        df = pd.read_sql_query(query, conn)
        conn.close()
        return pd.Series(df.image_path.values, index=df.id).to_dict()
    except Exception as e:
        print(f"Database connection failed while fetching image paths: {e}")
        return {}

# --- Global variables that will be initialized ---
RESULTS_DIR = None
PLOT_FILE_3D = None
genre_map = {}
image_path_map = {}
genre_names = {}

# --- Gradio UI Functions ---
def get_cluster_data(genre_name):
    """Loads cluster data for a given genre."""
    genre_id = [gid for gid, name in genre_names.items() if name == genre_name][0]
    # Assuming 'kmeans' as the clustering method
    data_path = os.path.join(RESULTS_DIR, "clusters", f"clusters_kmeans_genre_{genre_id}.csv")
    if not os.path.exists(data_path):
        return pd.DataFrame(), f"Could not find data for genre {genre_name}"
    return pd.read_csv(data_path), ""

def get_centroid_data(genre_name):
    """Loads centroid data for a given genre."""
    genre_id = [gid for gid, name in genre_names.items() if name == genre_name][0]
    centroid_path = os.path.join(RESULTS_DIR, "clusters", f"centroid_images_genre_{genre_id}.csv")
    if not os.path.exists(centroid_path):
        return {}
    centroid_df = pd.read_csv(centroid_path)
    return pd.Series(centroid_df.centroid_image_id.values, index=centroid_df.cluster).to_dict()

def get_images_for_cluster(df, cluster_id, max_images=8):
    """Gets a list of image file paths for a specific cluster."""
    cluster_df = df[df["cluster"] == cluster_id]
    cluster_df['image_path'] = cluster_df['id'].map(image_path_map)
    image_paths = cluster_df["image_path"].dropna().tolist()
    
    full_paths = []
    for img_path in image_paths[:max_images]:
        if not os.path.isabs(img_path):
            img_path = os.path.join(IMAGE_ROOT_DIR, img_path)
        if os.path.exists(img_path):
            full_paths.append(img_path)
    return full_paths

def get_centroid_image(centroid_map, cluster_id):
    """Gets the file path for the centroid image of a cluster."""
    if cluster_id in centroid_map:
        centroid_image_id = centroid_map[cluster_id]
        centroid_image_path = image_path_map.get(centroid_image_id)
        if centroid_image_path:
            if not os.path.isabs(centroid_image_path):
                centroid_image_path = os.path.join(IMAGE_ROOT_DIR, centroid_image_path)
            if os.path.exists(centroid_image_path):
                return centroid_image_path
    return None


def view_clusters(genre_name, selected_clusters):
    """Generates the outputs for the cluster inspector tab."""
    df, error_msg = get_cluster_data(genre_name)
    outputs = []
    max_clusters_to_show = 20 # Increased limit

    if not error_msg and selected_clusters:
        centroid_map = get_centroid_data(genre_name)
        
        for cluster_id in selected_clusters:
            if len(outputs) >= max_clusters_to_show:
                break
            
            rep_image = get_centroid_image(centroid_map, cluster_id)
            sample_images = get_images_for_cluster(df, cluster_id)
            
            # Start with sample images and add the representative image only if it's not already included
            all_images = list(sample_images)
            if rep_image and rep_image not in all_images:
                all_images.insert(0, rep_image)
            
            num_images = len(all_images)
            # Determine number of columns for a squarish grid
            cols = math.ceil(math.sqrt(num_images)) if num_images > 0 else 1

            outputs.append(gr.Gallery.update(value=all_images, label=f"Cluster {cluster_id}", visible=True, columns=cols))

    while len(outputs) < max_clusters_to_show:
        outputs.append(gr.Gallery.update(value=[], visible=False))

    return outputs


def show_3d_plot(genre_name):
    """Loads and displays the 3D plot for the selected genre."""
    if not genre_name:
        return None 
    
    genre_id = [gid for gid, name in genre_names.items() if name == genre_name][0]
    # Assuming 'kmeans' as the clustering method, based on the clustering script.
    plot_path = os.path.join(RESULTS_DIR, "visualizations", f"cluster_plot_3d_kmeans_genre_{genre_id}.html")

    if os.path.exists(plot_path):
        with open(plot_path, "r", encoding="utf-8") as f:
            content = f.read()
            # Wrap the content in an iframe to ensure it renders correctly
            return f'<iframe srcdoc="{html.escape(content)}" width="100%" height="800px" style="border:none;"></iframe>'
            
    return "<p>3D plot not found. Please run the clustering script again to generate HTML plots.</p>"

# --- UI Layout ---
def setup_app_paths(input_dir=None):
    """Sets up the global RESULTS_DIR and other paths."""
    global RESULTS_DIR, PLOT_FILE_3D, genre_map, image_path_map, genre_names
    
    RESULTS_DIR = get_results_dir(input_dir)
    PLOT_FILE_3D = os.path.join(RESULTS_DIR, "3d_scatter_plot.html")
    
    genre_map = get_genre_mappings()
    image_path_map = get_image_paths()

    # --- UI Layout ---
    # Find available genres
    genre_files = glob(os.path.join(RESULTS_DIR, "clusters", "clusters_kmeans_genre_*.csv"))
    genres_ids = sorted([os.path.basename(f).split("_")[3].replace(".csv", "") for f in genre_files])
    genre_names = {gid: genre_map.get(float(gid), f"Unknown Genre ({gid})") for gid in genres_ids}


with gr.Blocks() as demo:
    gr.Markdown("# Photographer Image Analysis")

    with gr.Tab("Cluster Inspector"):
        with gr.Row():
            genre_dropdown = gr.Dropdown(label="Select Genre")
            
        with gr.Row():
            select_all_checkbox = gr.Checkbox(label="Select All")
            # This will be populated based on genre selection
            cluster_multiselect = gr.CheckboxGroup(label="Select Clusters", interactive=True)
            cluster_choices_state = gr.State([])


        # Define a list of gallery components for output
        gallery_outputs = []
        max_clusters_to_show = 20
        num_columns = 4

        for i in range(0, max_clusters_to_show, num_columns):
            with gr.Row():
                # In each row, create `num_columns` galleries
                for j in range(num_columns):
                    gallery_index = i + j
                    if gallery_index < max_clusters_to_show:
                        gallery = gr.Gallery(
                            label=f"Cluster Output {gallery_index + 1}", 
                            visible=False
                        )
                        gallery_outputs.append(gallery)


        def update_cluster_choices(genre_name):
            df, _ = get_cluster_data(genre_name)
            if not df.empty:
                choices = sorted([int(c) for c in df["cluster"].unique()])
                return gr.CheckboxGroup.update(choices=choices, value=choices[:2], visible=True), gr.Checkbox.update(value=False), choices
            return gr.CheckboxGroup.update(choices=[], value=[], visible=False), gr.Checkbox.update(value=False), []

        def toggle_select_all(is_checked, choices):
            if is_checked:
                return gr.CheckboxGroup.update(value=choices)
            return gr.CheckboxGroup.update(value=[])

        def sync_select_all_checkbox(selected_list, choices):
            if choices and len(selected_list) == len(choices):
                return gr.Checkbox.update(value=True)
            return gr.Checkbox.update(value=False)


        genre_dropdown.change(
            update_cluster_choices, 
            inputs=genre_dropdown, 
            outputs=[cluster_multiselect, select_all_checkbox, cluster_choices_state]
        )
        
        select_all_checkbox.change(
            toggle_select_all, 
            inputs=[select_all_checkbox, cluster_choices_state], 
            outputs=cluster_multiselect
        )

        cluster_multiselect.change(
            sync_select_all_checkbox,
            inputs=[cluster_multiselect, cluster_choices_state],
            outputs=select_all_checkbox
        )
        
        # This button will trigger the main cluster view function
        btn = gr.Button("View Clusters")
        btn.click(view_clusters, inputs=[genre_dropdown, cluster_multiselect], outputs=gallery_outputs)


    with gr.Tab("3D Visualization"):
        with gr.Row():
            plot_genre_dropdown = gr.Dropdown(label="Select Genre for 3D Plot")
        
        plot_output = gr.HTML(label="3D Cluster Plot")
        plot_genre_dropdown.change(show_3d_plot, inputs=plot_genre_dropdown, outputs=plot_output)

    def populate_initial_data():
        """Populates the dropdowns with available genres when the app loads."""
        choices = list(genre_names.values())
        return gr.Dropdown.update(choices=choices), gr.Dropdown.update(choices=choices)
    
    demo.load(populate_initial_data, outputs=[genre_dropdown, plot_genre_dropdown])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gradio app for viewing clustering results.")
    parser.add_argument(
        "--results_dir",
        type=str,
        help="Path to the results directory to visualize."
    )
    args = parser.parse_args()
    
    # Setup paths and load initial data
    setup_app_paths(args.results_dir)
    
    demo.launch(server_name="192.168.100.141")
