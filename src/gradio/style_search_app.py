import gradio as gr
import pandas as pd
from collections import defaultdict
from src.utils.milvus import MilvusSearch

# --- Configuration ---
PORTFOLIO_DATA_PATH = "data/portfolios_with_s3_path.csv"
IMAGE_PATH_PREFIX = "/mnt/md0/data/sonanh/fotowa_images/"
TOP_K_IMAGES = 1600
TOP_N_PHOTOGRAPHERS = 50
COLLECTION_NAME = "fotowa_ph_images"

# --- Load Data ---
print("Loading portfolio data...")
portfolio_df = pd.read_csv(PORTFOLIO_DATA_PATH)
portfolio_df['full_path'] = IMAGE_PATH_PREFIX + portfolio_df['image_path']
# Create a mapping from image ID to photographer ID and full path
image_id_to_info = portfolio_df.set_index('id')[['photographer_id', 'full_path']].to_dict('index')
print("Portfolio data loaded.")

# --- Initialize Milvus Search ---
milvus_search = MilvusSearch()

# --- Load Genres for Dropdown ---
try:
    genres_df = pd.read_csv("data/genres.csv")
    GENRE_CHOICES = ["All"] + sorted(
        [row["slug"] for _, row in genres_df.iterrows() if pd.notna(row['slug'])]
    )
except FileNotFoundError:
    GENRE_CHOICES = ["All"]


def search_photographers(visual_style, people_focus, genre):
    if not visual_style and not people_focus:
        return "Please select at least one style or focus option to begin.", [], []

    # 1. Combine user's choices into a single query string.
    query_parts = []
    if visual_style:
        query_parts.append(", ".join(visual_style))
    if people_focus:
        query_parts.append(f"with a focus on being {', '.join(people_focus)}")
    
    query = ". ".join(query_parts) + "."
    
    # 2. Perform search in Milvus.
    try:
        results = milvus_search.text_search(query, top_k=TOP_K_IMAGES, genre=genre)
    except Exception as e:
        return f"An error occurred during search: {e}", [], []

    # 3. Rank photographers based on search results.
    photographer_scores = defaultdict(float)

    if not results or not results[0]:
        return "No matching photographers found.", [], []

    for hit in results[0]:
        image_id = hit.id
        score = hit.distance
        
        if image_id in image_id_to_info:
            info = image_id_to_info[image_id]
            photographer_id = info['photographer_id']
            photographer_scores[photographer_id] += score

    if not photographer_scores:
        return "No matching photographers found.", [], []

    # Sort photographers by their aggregated score.
    sorted_photographers = sorted(photographer_scores.items(), key=lambda item: item[1], reverse=True)
    
    # 4. Prepare the output.
    top_photographers_output = f"### Search Query\n`{query}`\n\n### Top Photographers\n"
    gallery_images = []
    
    for i, (photographer_id, total_score) in enumerate(sorted_photographers[:TOP_N_PHOTOGRAPHERS]):
        top_photographers_output += f"**{i+1}. Photographer ID: {photographer_id}** (Total Score: {total_score:.4f})\n"
        
    for hit in results[0][:21]:
        image_id = hit.id
        score = hit.distance
        if image_id in image_id_to_info:
            info = image_id_to_info[image_id]
            photographer_id = info['photographer_id']
            image_path = info['full_path']
            gallery_images.append((image_path, f"Photographer {photographer_id}\nScore: {score:.4f}"))

    return top_photographers_output, gallery_images


with gr.Blocks(css="footer {display: none !important}") as demo:
    gr.Markdown("# Find Your Photography Style")
    gr.Markdown("Answer these questions to help us understand your visual preferences. Pick the one option from each category that you are most drawn to.")
    
    genre = gr.Dropdown(
        label="First, select a photography genre (optional)",
        choices=GENRE_CHOICES,
        value="All"
    )
    
    with gr.Row():
        visual_style = gr.CheckboxGroup(
            label="Question 1: Overall Visual Style & Mood\n(The 'look' of the photo: color, light, and editing combined)",
            choices=[
                "Light, Soft & Dreamy",
                "Bright, Vibrant & Clear",
                "Warm, Golden & Nostalgic",
                "Film & Vintage",
                "Dark, Moody & Dramatic",
                "Clean, Natural & Authentic",
                "High-Key & Minimalist",
                "Classic & Timeless"
            ],
            value=["Clean, Natural & Authentic"]
        )
        people_focus = gr.CheckboxGroup(
            label="Question 2: Focus on the People & Energy\n(The 'feeling' of the subjects: posing, interaction, and emotion)",
            choices=[
                "Candid & Spontaneous",
                "Intimate & Connected",
                "Posed & Elegant",
                "Playful & Energetic",
                "Quiet & Calm",
                "Environmental & Storytelling"
            ],
            value=["Candid & Spontaneous"]
        )
    
    search_button = gr.Button("Search")
    
    results_text = gr.Markdown(label="Search Results")
    results_gallery = gr.Gallery(label="Top Images", columns=3, height="auto")
    
    search_button.click(
        fn=search_photographers,
        inputs=[visual_style, people_focus, genre],
        outputs=[results_text, results_gallery]
    )

if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="192.168.100.141")
