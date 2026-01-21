import pandas as pd
import sys
import os
import logging
from itertools import product, combinations
from tqdm import tqdm
from PIL import Image
from io import BytesIO
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.utils.milvus import MilvusSearch
from src.personality.matching_logic import load_data as load_personality_data, get_config as get_personality_config

# --- Configuration ---
PORTFOLIO_DATA_PATH = "data/portfolios_with_s3_path.csv"
IMAGE_PATH_PREFIX = "/mnt/md0/data/sonanh/fotowa_images/"
GENRES_PATH = "data/genres.csv"

# Weighted Scoring & Top K
W_PERSONALITY = 0.25
W_VISUAL = 0.75
TOP_K_PHOTOGRAPHERS = 10
N_REPRESENTATIVE_IMAGES = 5 # Number of images to sample for hybrid search

# Dynamic results paths
RESULTS_BASE_DIR = "results"
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
BASE_FILENAME = f"top{TOP_K_PHOTOGRAPHERS}_v{int(W_VISUAL*100)}_p{int(W_PERSONALITY*100)}"
RESULTS_DIR = os.path.join(RESULTS_BASE_DIR, f"{BASE_FILENAME}_{TIMESTAMP}")

# Create the unique directory for this run
os.makedirs(RESULTS_DIR, exist_ok=True)

RESULTS_PATH = os.path.join(RESULTS_DIR, f"combined_coverage_summary.txt")
UNCOVERED_CSV_PATH = os.path.join(RESULTS_DIR, f"uncovered_photographers.csv")
COVERED_CSV_PATH = os.path.join(RESULTS_DIR, f"covered_photographers.csv")
LOG_PATH = os.path.join(RESULTS_DIR, "combined_coverage_test.log")
PH_COVERAGE_PLOT_PATH = os.path.join(RESULTS_DIR, "photographer_coverage_by_genre.png")
IMG_COVERAGE_PLOT_PATH = os.path.join(RESULTS_DIR, "image_coverage_by_genre.png")


# Facets (same as app)
# FACETS = {
#     "Color": ["Red", "Blue", "Green", "Yellow", "Purple", "Pink", "Brown", "Black", "White"],
#     "Style": ["Natural", "Soft & Dreamy", "Bold & Vibrant", "Cinematic", "Minimalist"],
#     "Background": ["Studio", "Urban", "Nature", "Indoor", "Outdoor"],
#     "Composition": ["Close-up", "Half-body", "Full-body", "Candid", "Posed"],
# }
# FACETS = {
#     "Atmosphere": [
#         "Bright & Airy", 
#         "Dark & Cinematic", 
#         "Warm & Golden",      # Renamed for clarity
#         "True to Life",       # NEW: Captures the "Standard/Professional" middle cluster
#         "Black & White",      # NEW: Major distinct cluster often missed by color prompts
#         "Soft & Dreamy"
#     ],
#     "Background": [
#         "Green Nature", 
#         "Beach & Water", 
#         "Urban & Street", 
#         "Architecture", 
#         "Indoor & Cozy",      # Merged Home/Studio to make room for Texture
#         "Texture & Details"   # NEW: Captures ring shots, hands, flowers (no background)
#     ],
#     "Posing": [
#         "Candid & Laughing",  # More specific than "Natural"
#         "Classic Portrait", 
#         "Artistic & Abstract", 
#         "Couple & Intimate", 
#         "Party & Motion",     # NEW: Captures blurred dance floor/energy shots
#         "Family & Group"      # NEW: Captures shots with 3+ people (distinct vector space)
#     ],
#     "Composition": [          # NEW FACET: The Coverage Multiplier
#         "Wide Epic Shot",     # Tiny person, big landscape
#         "Full Body Shot",     # Standard fashion/lifestyle framing
#         "Waist Up Portrait",  # The most common human photo type
#         "Close-Up Face",      # Emotions, eyes, makeup
#         "Macro Details",      # Rings, lashes, fabric
#         "Overhead & Flatlay"  # Drone shots or food/table layouts
#     ]
# }
FACETS = {
    "Atmosphere": [
        "Bright & Airy", 
        "Dark & Moody", 
        "Warm & Vintage", 
        "Clean & Commercial", 
        "Soft & Dreamy",
        "Vivid & Pop"
    ],
    "Background": [
        "Green Nature", 
        "Beach & Water",
        "Urban & Street", 
        "Architecture",
        "Studio & Minimal", 
        "Home & Cozy"
    ],
    "Posing": [
        "Candid & Natural", 
        "Classic & Posed", 
        "Artistic & Abstract", 
        "Fun & Dynamic", 
        "Romantic & Intimate",
        "Fashion & Editorial"
    ],
}
FACET_ORDER = list(FACETS.keys())

# --- Setup Logging ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_PATH, mode='w'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def generate_all_possible_combinations():
    """
    Generate all possible progressive combinations of choices that a user can make.
    This includes:
    1. Single choices from any facet.
    2. Combinations of one choice from any two facets.
    3. Combinations of one choice from all available facets (a full query).
    This ensures we test coverage not just for final, fully-specified queries,
    but for every step of the user's decision process.
    """
    all_queries = set()
    
    # 1. Combinations of 1 facet
    for facet_key in FACET_ORDER:
        for choice in FACETS[facet_key]:
            all_queries.add(choice)

    # 2. Combinations of 2 facets
    for facet_keys in combinations(FACET_ORDER, 2):
        choices_list = [FACETS[key] for key in facet_keys]
        for combo in product(*choices_list):
            all_queries.add(", ".join(combo))

    # 3. Combinations of all facets
    list_of_all_choices = [FACETS[key] for key in FACET_ORDER]
    for combo in product(*list_of_all_choices):
        all_queries.add(", ".join(combo))
        
    return sorted(list(all_queries))

def test_combined_coverage():
    logger.info("Loading data...")
    
    # Load Visual Data
    try:
        portfolio_df = pd.read_csv(PORTFOLIO_DATA_PATH)
        portfolio_df["full_path"] = IMAGE_PATH_PREFIX + portfolio_df["image_path"]
        
        # Load genre_id from the correct file and merge it
        portfolio_genres_df = pd.read_csv("data/portfolios_filled_llm_genres.csv")
        portfolio_df = pd.merge(portfolio_df, portfolio_genres_df[['id', 'genre_id']], on='id', how='left')

        # Load and merge genre data
        genres_df = pd.read_csv(GENRES_PATH)
        # Assuming `portfolio_df` has a 'genre_id' and `genres_df` has 'id' and 'slug'
        if 'genre_id' in portfolio_df.columns and 'id' in genres_df.columns:
            portfolio_df = pd.merge(portfolio_df, genres_df[['id', 'slug']], left_on='genre_id', right_on='id', how='left')
            portfolio_df.rename(columns={'slug': 'genre_slug'}, inplace=True)
            # Drop the redundant 'id' column from the merge
            if 'id_y' in portfolio_df.columns:
                portfolio_df.drop('id_y', axis=1, inplace=True)
                portfolio_df.rename(columns={'id_x': 'id'}, inplace=True)
        else:
            logger.warning("Could not merge genre data. Genre-specific analysis will be skipped.")
            return

        image_id_to_info = portfolio_df.set_index("id")[["photographer_id", "full_path"]].to_dict("index")

    except Exception as e:
        logger.error(f"Error loading portfolio data: {e}")
        return

    # Load Personality Data
    photographer_data, _ = load_personality_data()
    questions, tag_mapping = get_personality_config()
    
    # Initialize Milvus
    logger.info("Initializing Milvus...")
    milvus_search = MilvusSearch()
    
    # --- Start Genre-based Testing ---
    genres_to_test = ["All"] + sorted(portfolio_df['genre_slug'].dropna().unique().tolist())
    genre_results = {}

    for genre in genres_to_test:
        logger.info(f"\n{'='*20} TESTING GENRE: {genre} {'='*20}")

        is_all_genres = (genre == "All")

        # Filter data for the current genre
        if is_all_genres:
            genre_portfolio_df = portfolio_df
        else:
            genre_portfolio_df = portfolio_df[portfolio_df['genre_slug'] == genre]

        if genre_portfolio_df.empty:
            logger.warning(f"No portfolio data found for genre '{genre}'. Skipping.")
            continue

        all_photographers_in_genre = set(genre_portfolio_df['photographer_id'].astype(str).unique())
        all_images_in_genre_count = len(genre_portfolio_df)

        if not all_photographers_in_genre:
            logger.warning(f"No photographers found for genre '{genre}'. Skipping.")
            continue
    
        # Generate Scenarios
        visual_queries = generate_all_possible_combinations()
        answer_options = ['Yes', 'No']
        personality_combinations = list(product(answer_options, repeat=len(questions)))
        
        logger.info("Test Configuration for this Genre:")
        logger.info(f"- Visual Queries: {len(visual_queries)}")
        logger.info(f"- Personality Combinations: {len(personality_combinations)}")
        logger.info(f"- Total Scenarios: {len(visual_queries) * len(personality_combinations)}")
        
        covered_photographers = set()
        
        # --- Phase 1: Pre-calculate all visual search results for the current genre ---
        visual_candidates_cache = {}
        milvus_genre = None if is_all_genres else genre

        for query in tqdm(visual_queries, desc=f"Phase 1: Visual Search ({genre})"):
            cache_key = (query, genre)
            try:
                text_results = milvus_search.text_search(query, top_k=20, genre=milvus_genre)
                if not text_results or not text_results[0]:
                    visual_candidates_cache[cache_key] = {}
                    continue
                    
                representative_image_paths = []
                for hit in text_results[0]:
                    img_id = hit.id
                    if img_id in image_id_to_info:
                        path = image_id_to_info[img_id]["full_path"]
                        if os.path.exists(path):
                            representative_image_paths.append(path)
                    if len(representative_image_paths) >= N_REPRESENTATIVE_IMAGES:
                        break
                
                if not representative_image_paths:
                    visual_candidates_cache[cache_key] = {}
                    continue
                    
                aggregated_candidates = {}
                for rep_path in representative_image_paths:
                    image_content = Image.open(rep_path).convert("RGB")
                    img_bytes = BytesIO()
                    image_content.save(img_bytes, format="PNG")
                    img_bytes.seek(0)
                    
                    hybrid_results = milvus_search.hybrid_search(query, img_bytes, top_k=50, genre=milvus_genre)
                    
                    if not hybrid_results or not hybrid_results[0]:
                        continue
                        
                    for hit in hybrid_results[0]:
                        img_id = hit.id
                        if img_id in image_id_to_info:
                            p_id = str(image_id_to_info[img_id]["photographer_id"])
                            visual_dist = hit.distance
                            if p_id not in aggregated_candidates or visual_dist < aggregated_candidates[p_id]:
                                aggregated_candidates[p_id] = visual_dist
                
                visual_candidates_cache[cache_key] = aggregated_candidates

            except Exception as e:
                logger.error(f"Error processing visual query '{query}' for genre '{genre}': {e}")
                visual_candidates_cache[cache_key] = {}
                continue

        # --- Phase 2: Iterate through all scenarios for the current genre ---
        all_scenarios = list(product(visual_queries, personality_combinations))
        
        for query, answers in tqdm(all_scenarios, desc=f"Phase 2: Scoring ({genre})"):
            candidates = visual_candidates_cache.get((query, genre))
            
            if not candidates:
                continue

            target_photographers = [p for p in photographer_data if str(p["photographer_id"]) in candidates]
            
            if not target_photographers:
                continue

            desired_tags = set()
            for i, answer in enumerate(answers):
                q_key = questions[i][0]
                tags = tag_mapping[q_key].get(answer, [])
                desired_tags.update(tags)
            
            scores = []
            for p in target_photographers:
                p_id = str(p["photographer_id"])
                
                p_tags = set(p.get("tags", []))
                if len(desired_tags) == 0 and len(p_tags) == 0:
                    p_score = 1.0
                elif len(desired_tags.union(p_tags)) > 0:
                    recall = len(desired_tags.intersection(p_tags)) / len(desired_tags) if len(desired_tags) > 0 else 0
                    precision = len(desired_tags.intersection(p_tags)) / len(p_tags) if len(p_tags) > 0 else 0
                    p_score = (recall + precision) / 2 if (recall + precision) > 0 else 0
                else:
                    p_score = 0
                
                visual_dist = candidates.get(p_id, 1.0)
                visual_sim = max(0, 1 - visual_dist)
                
                final_score = (W_PERSONALITY * p_score) + (W_VISUAL * visual_sim)
                scores.append((p_id, final_score))
            
            top_photographers = sorted(scores, key=lambda x: x[1], reverse=True)[:TOP_K_PHOTOGRAPHERS]
            
            for p_id, _ in top_photographers:
                covered_photographers.add(p_id)

        # --- Calculate and store results for the genre ---
        total_photographers_in_genre = len(all_photographers_in_genre)
        covered_count = len(covered_photographers)
        ph_coverage_pct = (covered_count / total_photographers_in_genre * 100) if total_photographers_in_genre > 0 else 0

        images_of_covered_ph = genre_portfolio_df[genre_portfolio_df['photographer_id'].astype(str).isin(covered_photographers)]
        img_coverage_pct = (len(images_of_covered_ph) / all_images_in_genre_count * 100) if all_images_in_genre_count > 0 else 0

        genre_results[genre] = {
            "total_photographers": total_photographers_in_genre,
            "covered_photographers": covered_count,
            "photographer_coverage_pct": ph_coverage_pct,
            "total_images": all_images_in_genre_count,
            "covered_images": len(images_of_covered_ph),
            "image_coverage_pct": img_coverage_pct,
        }

        if genre == "All":
            # Save uncovered photographers for the "All" case
            uncovered_photographers = all_photographers_in_genre - covered_photographers
            if uncovered_photographers:
                uncovered_data = [{"photographer_id": p_id, "tags": ", ".join(next((p.get('tags', []) for p in photographer_data if str(p['photographer_id']) == p_id), []))} for p_id in sorted(list(uncovered_photographers))]
                pd.DataFrame(uncovered_data).to_csv(UNCOVERED_CSV_PATH, index=False)
                logger.info(f"Saved {len(uncovered_photographers)} uncovered photographers (overall) to {UNCOVERED_CSV_PATH}")

            # Save covered photographers for the "All" case
            if covered_photographers:
                covered_data = [{"photographer_id": p_id, "tags": ", ".join(next((p.get('tags', []) for p in photographer_data if str(p['photographer_id']) == p_id), []))} for p_id in sorted(list(covered_photographers))]
                pd.DataFrame(covered_data).to_csv(COVERED_CSV_PATH, index=False)
                logger.info(f"Saved {len(covered_photographers)} covered photographers (overall) to {COVERED_CSV_PATH}")


    # --- Final Report Generation ---
    logger.info("\n" + "="*50)
    logger.info("FINAL COMBINED COVERAGE TEST RESULTS")
    logger.info("="*50)
    logger.info(f"Results saved in: {RESULTS_DIR}")
    logger.info(f"Weights: Visual={W_VISUAL}, Personality={W_PERSONALITY}")
    logger.info("\n--- Coverage Summary by Genre ---")

    summary_lines = [f"Results from run at {TIMESTAMP}", f"Weights: V={W_VISUAL}, P={W_PERSONALITY}\n"]
    for genre, data in genre_results.items():
        line = (
            f"Genre: {genre}\n"
            f"  - Photographer Coverage: {data['covered_photographers']}/{data['total_photographers']} ({data['photographer_coverage_pct']:.2f}%)\n"
            f"  - Image Coverage: {data['covered_images']}/{data['total_images']} ({data['image_coverage_pct']:.2f}%)\n"
        )
        logger.info(line)
        summary_lines.append(line)

    with open(RESULTS_PATH, "w") as f:
        f.write("\n".join(summary_lines))
    logger.info(f"\nSummary saved to {RESULTS_PATH}")

    # --- Plotting ---
    plot_data = pd.DataFrame.from_dict(genre_results, orient='index').reset_index().rename(columns={'index': 'genre'})
    
    # Photographer Coverage Plot
    plt.figure(figsize=(12, 8))
    sns.barplot(data=plot_data, x='photographer_coverage_pct', y='genre', color='skyblue')
    plt.title('Photographer Coverage by Genre (%)')
    plt.xlabel('Coverage (%)')
    plt.ylabel('Genre')
    plt.tight_layout()
    plt.savefig(PH_COVERAGE_PLOT_PATH)
    logger.info(f"Photographer coverage plot saved to {PH_COVERAGE_PLOT_PATH}")

    # Image Coverage Plot
    plt.figure(figsize=(12, 8))
    sns.barplot(data=plot_data, x='image_coverage_pct', y='genre', color='salmon')
    plt.title('Image Coverage by Genre (%)')
    plt.xlabel('Coverage (%)')
    plt.ylabel('Genre')
    plt.tight_layout()
    plt.savefig(IMG_COVERAGE_PLOT_PATH)
    logger.info(f"Image coverage plot saved to {IMG_COVERAGE_PLOT_PATH}")


if __name__ == "__main__":
    test_combined_coverage()

