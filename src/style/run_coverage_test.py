import pandas as pd
from itertools import chain, combinations, product
import logging
import os
import sys
from tqdm import tqdm

# Add project root to path to allow imports from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from src.utils.milvus import MilvusSearch

# --- Configuration ---
PORTFOLIO_DATA_PATH = "data/portfolios_with_s3_path.csv"
PORTFOLIOS_FULL_PATH = "data/portfolios.csv"
GENRES_PATH = "data/genres.csv"
TOP_K_IMAGES = 1600
RESULTS_PATH = "results/style/coverage_results.txt"
# Thresholds for minimum images and photographers per combination
MIN_IMAGES_THRESHOLD = 10
MIN_PHOTOGRAPHERS_THRESHOLD = 3

# --- Setup Logging ---
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.FileHandler('style_coverage_test.log', mode='w')
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)

def test_coverage():
    """
    Calculates photographer and image coverage across all combinations of style and focus choices, for each genre.
    """
    # --- Load Data ---
    print("Loading data...")
    try:
        portfolio_df = pd.read_csv(PORTFOLIO_DATA_PATH)
        portfolios_full_df = pd.read_csv(PORTFOLIOS_FULL_PATH)
        genres_df = pd.read_csv(GENRES_PATH)

        genre_id_to_slug = genres_df.set_index('id')['slug'].to_dict()
        portfolios_full_df['genre_slug'] = portfolios_full_df['genre_id'].map(genre_id_to_slug).fillna('unknown')
        portfolio_df = pd.merge(portfolio_df, portfolios_full_df[['id', 'genre_slug']], on='id', how='left')
        
        image_id_to_photographer = portfolio_df.set_index('id')['photographer_id'].to_dict()
        print("Data loaded successfully.")
    except FileNotFoundError as e:
        print(f"Error loading data: {e}. Please ensure data files are in the 'data/' directory.")
        return

    # --- Initialize Milvus ---
    print("Initializing Milvus Search...")
    milvus_search = MilvusSearch()
    print("Milvus Search initialized.")

    # --- Define choices ---
    visual_style_choices = [
        "Light, Soft & Dreamy", "Bright, Vibrant & Clear", "Warm, Golden & Nostalgic",
        "Film & Vintage", "Dark, Moody & Dramatic", "Clean, Natural & Authentic",
        "High-Key & Minimalist", "Classic & Timeless"
    ]
    people_focus_choices = [
        "Candid & Spontaneous", "Intimate & Connected", "Posed & Elegant",
        "Playful & Energetic", "Quiet & Calm", "Environmental & Storytelling"
    ]

    def powerset(iterable):
        s = list(iterable)
        return chain.from_iterable(combinations(s, r) for r in range(len(s) + 1))

    vs_power_set = list(powerset(visual_style_choices))
    pf_power_set = list(powerset(people_focus_choices))
    all_combinations = [c for c in product(vs_power_set, pf_power_set) if c[0] or c[1]]
    
    final_report = "### Overall Coverage Test Results\n\n"
    genres_to_test = [slug for slug in genres_df['slug'].dropna().unique()]

    for genre in tqdm(genres_to_test, desc="Testing All Genres"):
        genre_df = portfolio_df[portfolio_df['genre_slug'] == genre]

        if genre_df.empty:
            report_part = f"--- Genre: {genre} ---\nNo images or photographers found for this genre.\n\n"
            final_report += report_part
            continue

        covered_photographers = set()
        covered_images = set()
        total_photographers = genre_df['photographer_id'].nunique()
        total_images = len(genre_df)
        
        # Track per-combination results
        combination_results = []
        below_threshold_count = 0
        
        for i, (vs_selection, pf_selection) in enumerate(tqdm(all_combinations, desc=f"Genre: {genre}", leave=False)):
            query_parts = []
            if vs_selection:
                query_parts.append(", ".join(vs_selection))
            if pf_selection:
                query_parts.append(f"with a focus on being {', '.join(pf_selection)}")
            query = ". ".join(query_parts) + "."

            combo_images = set()
            combo_photographers = set()
            
            try:
                results = milvus_search.text_search(query, top_k=TOP_K_IMAGES, genre=genre)
                if results and results[0]:
                    for hit in results[0]:
                        if hit.id in image_id_to_photographer:
                            photographer_id = image_id_to_photographer[hit.id]
                            combo_photographers.add(photographer_id)
                            combo_images.add(hit.id)
                            covered_photographers.add(photographer_id)
                            covered_images.add(hit.id)
            except Exception as e:
                error_message = f"Error during test for query '{query}' in genre '{genre}'"
                print(f"\n{error_message}: {e}", flush=True)
                logger.exception(error_message)
                handler.flush()

            # Track this combination's results
            num_images = len(combo_images)
            num_photographers = len(combo_photographers)
            below_threshold = (num_images < MIN_IMAGES_THRESHOLD) or (num_photographers < MIN_PHOTOGRAPHERS_THRESHOLD)
            
            if below_threshold:
                below_threshold_count += 1
            
            combination_results.append({
                'query': query,
                'vs_selection': vs_selection,
                'pf_selection': pf_selection,
                'num_images': num_images,
                'num_photographers': num_photographers,
                'below_threshold': below_threshold
            })

            if (i + 1) % 100 == 0:
                # Optional: Monitor memory usage
                # process = psutil.Process(os.getpid())
                # mem_info = process.memory_info()
                # logger.info(f"Genre: {genre}, Combo {i+1}/{len(all_combinations)} - Memory: {mem_info.rss / 1024 ** 2:.2f} MB")
                pass

        ph_coverage_count = len(covered_photographers)
        ph_percentage = (ph_coverage_count / total_photographers) * 100 if total_photographers > 0 else 0
        img_coverage_count = len(covered_images)
        img_percentage = (img_coverage_count / total_images) * 100 if total_images > 0 else 0
        
        # Calculate per-combination statistics
        if combination_results:
            image_counts = [r['num_images'] for r in combination_results]
            photographer_counts = [r['num_photographers'] for r in combination_results]
            
            min_images = min(image_counts)
            max_images = max(image_counts)
            avg_images = sum(image_counts) / len(image_counts)
            
            min_photographers = min(photographer_counts)
            max_photographers = max(photographer_counts)
            avg_photographers = sum(photographer_counts) / len(photographer_counts)
            
            below_threshold_pct = (below_threshold_count / len(combination_results)) * 100
            
            # Get worst performing combinations (below threshold)
            below_threshold_combos = [r for r in combination_results if r['below_threshold']]
            below_threshold_combos.sort(key=lambda x: (x['num_images'], x['num_photographers']))
        else:
            min_images = max_images = avg_images = 0
            min_photographers = max_photographers = avg_photographers = 0
            below_threshold_pct = 0
            below_threshold_combos = []
    
        report_part = (
            f"--- Genre: {genre} ---\n"
            f"**Overall Coverage**\n"
            f"- Photographers: {ph_coverage_count} / {total_photographers} ({ph_percentage:.2f}%)\n"
            f"- Images: {img_coverage_count} / {total_images} ({img_percentage:.2f}%)\n\n"
            f"**Per-Combination Statistics**\n"
            f"- Total combinations tested: {len(combination_results)}\n"
            f"- Images per combination:\n"
            f"  - Min: {min_images}, Max: {max_images}, Avg: {avg_images:.2f}\n"
            f"- Photographers per combination:\n"
            f"  - Min: {min_photographers}, Max: {max_photographers}, Avg: {avg_photographers:.2f}\n"
            f"- Combinations below threshold: {below_threshold_count} / {len(combination_results)} ({below_threshold_pct:.2f}%)\n"
            f"  - Threshold: >= {MIN_IMAGES_THRESHOLD} images AND >= {MIN_PHOTOGRAPHERS_THRESHOLD} photographers\n"
        )
        
        # Add worst performing combinations if any
        if below_threshold_combos:
            report_part += "\n**Worst Performing Combinations (Top 10)**\n"
            for combo in below_threshold_combos[:10]:
                vs_str = ", ".join(combo['vs_selection']) if combo['vs_selection'] else "(none)"
                pf_str = ", ".join(combo['pf_selection']) if combo['pf_selection'] else "(none)"
                report_part += (
                    f"- Images: {combo['num_images']}, Photographers: {combo['num_photographers']}\n"
                    f"  - Visual Style: {vs_str}\n"
                    f"  - People Focus: {pf_str}\n"
                )
        
        report_part += "\n"
        final_report += report_part
        print(f"\n{report_part}") # Print results for the genre as they complete
    
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        f.write(final_report.replace("### ", "").replace("**", ""))
    
    print(f"\nFinal report saved to {RESULTS_PATH}")

if __name__ == "__main__":
    test_coverage()
