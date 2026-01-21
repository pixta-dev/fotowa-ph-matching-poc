import pandas as pd
from itertools import product, combinations, chain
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
RESULTS_PATH = "results/style/facet_coverage_results.txt"

# Facets from visual_style_search_app.py
FACETS = {
    "Color": ["Red", "Blue", "Green", "Yellow", "Purple", "Pink", "Brown", "Black", "White"],
    "Style": ["Natural", "Soft & Dreamy", "Bold & Vibrant", "Cinematic", "Minimalist"],
    "Background": ["Studio", "Urban", "Nature", "Indoor", "Outdoor"],
    "Composition": ["Close-up", "Half-body", "Full-body", "Candid", "Posed"],
}
FACET_ORDER = list(FACETS.keys())

# Thresholds for minimum images and photographers per combination
MIN_IMAGES_THRESHOLD = 10
MIN_PHOTOGRAPHERS_THRESHOLD = 3

# Test mode: "progressive" (matches app behavior) or "all" (all combinations - can be very slow)
TEST_MODE = "progressive"  # Change to "all" to test all combinations

# --- Setup Logging ---
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
handler = logging.FileHandler('facet_coverage_test.log', mode='w')
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)


def powerset(iterable):
    """Generate all possible combinations (powerset) of an iterable."""
    s = list(iterable)
    return chain.from_iterable(combinations(s, r) for r in range(len(s) + 1))


def build_query_from_facet_selections(facet_selections):
    """
    Build a query string from facet selections.
    facet_selections is a dict: {facet_name: [choice1, choice2, ...], ...}
    """
    query_parts = []
    for facet in FACET_ORDER:
        if facet in facet_selections and facet_selections[facet]:
            choices = facet_selections[facet]
            if len(choices) == 1:
                query_parts.append(choices[0])
            else:
                query_parts.append(", ".join(choices))
    
    return ", ".join(query_parts) if query_parts else ""


def generate_progressive_combinations():
    """
    Generate progressive combinations as the app builds them.
    Tests queries like: "Red", "Red, Natural", "Red, Natural, Studio", etc.
    This matches how the visual_style_search_app.py builds queries incrementally.
    
    The app builds queries by:
    1. Starting with a choice from facet 1
    2. Adding a choice from facet 2 to the previous query
    3. Adding a choice from facet 3 to the previous query
    4. etc.
    """
    all_queries = []
    seen_queries = set()  # Avoid duplicates
    
    def build_progressive(facet_index, previous_query, previous_selections):
        """Recursively build progressive combinations."""
        if facet_index >= len(FACET_ORDER):
            return
        
        current_facet = FACET_ORDER[facet_index]
        
        # Test each choice from current facet
        for choice in FACETS[current_facet]:
            # Build new query by appending current choice
            if previous_query:
                new_query = f"{previous_query}, {choice}"
            else:
                new_query = choice
            
            # Skip if we've seen this exact query before
            if new_query in seen_queries:
                continue
            seen_queries.add(new_query)
            
            # Build facet selections dict
            new_selections = previous_selections.copy()
            new_selections[current_facet] = [choice]
            
            all_queries.append({
                'query': new_query,
                'facet_selections': new_selections,
                'facet_path': list(new_selections.keys())
            })
            
            # Continue to next facet with this query
            build_progressive(facet_index + 1, new_query, new_selections)
    
    # Start building from the first facet
    build_progressive(0, "", {})
    
    return all_queries


def generate_all_facet_combinations():
    """
    Generate all possible combinations of facet choices.
    For each facet, we can select any subset of its choices (including empty).
    Returns a list of dicts with 'query', 'facet_selections', and 'facet_path'.
    WARNING: This can generate a very large number of combinations!
    """
    all_queries = []
    
    # For each facet, generate all possible subsets of choices
    facet_choice_subsets = {}
    for facet_name, choices in FACETS.items():
        facet_choice_subsets[facet_name] = list(powerset(choices))
    
    # Generate all combinations across facets
    # We want at least one facet to have a non-empty selection
    for combo in product(*[facet_choice_subsets[f] for f in FACET_ORDER]):
        facet_selections = {FACET_ORDER[i]: list(combo[i]) for i in range(len(FACET_ORDER))}
        # Only include if at least one facet has selections
        if any(facet_selections[f] for f in FACET_ORDER):
            query = build_query_from_facet_selections(facet_selections)
            facet_path = [f for f in FACET_ORDER if facet_selections.get(f)]
            all_queries.append({
                'query': query,
                'facet_selections': facet_selections,
                'facet_path': facet_path
            })
    
    return all_queries


def test_coverage():
    """
    Calculates photographer and image coverage across all combinations of facet choices, for each genre.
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

    # --- Generate all facet combinations ---
    print(f"Generating facet combinations (mode: {TEST_MODE})...")
    if TEST_MODE == "progressive":
        all_combinations = generate_progressive_combinations()
    else:
        all_combinations = generate_all_facet_combinations()
    print(f"Total combinations to test: {len(all_combinations)}")
    
    final_report = "### Facet-Based Coverage Test Results\n\n"
    genres_to_test = [slug for slug in genres_df['slug'].dropna().unique()]

    # Track unique photographers across all genres
    all_genres_covered_photographers = set()
    photographer_coverage_data = []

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
        
        for i, combo_data in enumerate(tqdm(all_combinations, desc=f"Genre: {genre}", leave=False)):
            query = combo_data['query']
            facet_selections = combo_data['facet_selections']
            
            if not query:
                continue  # Skip empty queries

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
                'facet_selections': facet_selections,
                'num_images': num_images,
                'num_photographers': num_photographers,
                'below_threshold': below_threshold
            })

            if (i + 1) % 100 == 0:
                # Optional: Monitor progress
                pass

        # Update cross-genre coverage data
        all_genres_covered_photographers.update(covered_photographers)
        
        genre_photographer_ids = set(genre_df['photographer_id'].unique())
        for photographer_id in genre_photographer_ids:
            photographer_coverage_data.append({
                'photographer_id': photographer_id,
                'genre': genre,
                'covered': photographer_id in covered_photographers
            })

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
                facet_strs = []
                for facet in FACET_ORDER:
                    if facet in combo['facet_selections'] and combo['facet_selections'][facet]:
                        choices_str = ", ".join(combo['facet_selections'][facet])
                        facet_strs.append(f"{facet}: {choices_str}")
                facets_display = "; ".join(facet_strs) if facet_strs else "(none)"
                report_part += (
                    f"- Images: {combo['num_images']}, Photographers: {combo['num_photographers']}\n"
                    f"  - Query: {combo['query']}\n"
                    f"  - Facets: {facets_display}\n"
                )
        
        report_part += "\n"
        final_report += report_part
        print(f"\n{report_part}")  # Print results for the genre as they complete
    
    # --- Final Report and CSV Export ---

    # Calculate and add overall summary
    total_unique_photographers_all_genres = portfolio_df['photographer_id'].nunique()
    total_covered_all_genres = len(all_genres_covered_photographers)
    overall_percentage = (total_covered_all_genres / total_unique_photographers_all_genres) * 100 if total_unique_photographers_all_genres > 0 else 0

    overall_summary = (
        f"--- Overall Summary Across All Genres ---\n"
        f"Total Unique Photographers Covered: {total_covered_all_genres} / {total_unique_photographers_all_genres} ({overall_percentage:.2f}%)\n\n"
    )
    final_report = "### Facet-Based Coverage Test Results\n\n" + overall_summary + final_report.replace("### Facet-Based Coverage Test Results\n\n", "")

    # Save photographer coverage CSV
    coverage_df = pd.DataFrame(photographer_coverage_data)
    COVERAGE_CSV_PATH = "results/style/photographer_coverage.csv"
    os.makedirs(os.path.dirname(COVERAGE_CSV_PATH), exist_ok=True)
    coverage_df.to_csv(COVERAGE_CSV_PATH, index=False)
    print(f"\nPhotographer coverage data saved to {COVERAGE_CSV_PATH}")

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        f.write(final_report.replace("### ", "").replace("**", ""))
    
    print(f"\nFinal report saved to {RESULTS_PATH}")


if __name__ == "__main__":
    test_coverage()

