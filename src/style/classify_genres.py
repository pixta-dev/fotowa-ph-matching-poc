import pandas as pd
from tqdm import tqdm
import os
import logging
import time
from functools import wraps
from src.utils.llm import VertexAIGemini

# --- Retry Decorator ---
def retry(tries=3, delay=5, backoff=2):
    """A simple retry decorator."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            mtries, mdelay = tries, delay
            while mtries > 1:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    msg = f"Retrying in {mdelay} seconds... ({mtries-1} tries left)"
                    tqdm.write(msg)
                    logging.warning(msg)
                    time.sleep(mdelay)
                    mtries -= 1
                    mdelay *= backoff
            return func(*args, **kwargs)
        return wrapper
    return decorator

# Configure paths
PORTFOLIOS_PATH = "data/portfolios.csv"
PORTFOLIOS_S3_PATH = "data/portfolios_with_s3_path.csv"
GENRES_PATH = "data/genres.csv"
OUTPUT_PATH = "data/portfolios_filled_llm_genres.csv"
IMAGE_PATH_PREFIX = "/mnt/md0/data/sonanh/fotowa_images/"
SAVE_INTERVAL = 100  # Save progress every 100 images


def classify_unknown_genres():
    """
    Uses a VQA model to classify images with missing genres and updates the portfolio data.
    """
    # Load data
    print("Loading data...")
    if os.path.exists(OUTPUT_PATH):
        print(f"Resuming from previously saved progress file: {OUTPUT_PATH}")
        portfolios_df = pd.read_csv(OUTPUT_PATH)
    else:
        print(f"Starting from original portfolios file: {PORTFOLIOS_PATH}")
        portfolios_df = pd.read_csv(PORTFOLIOS_PATH)
        
    portfolios_s3_df = pd.read_csv(PORTFOLIOS_S3_PATH)
    genres_df = pd.read_csv(GENRES_PATH)

    # Merge to get image_path
    portfolios_df = pd.merge(portfolios_df, portfolios_s3_df[['id', 'image_path']], on='id', how='left')

    # Prepare genre list for the LLM
    valid_genres = genres_df['slug'].dropna().unique().tolist()
    genre_slug_to_id = genres_df.set_index('slug')['id'].to_dict()
    
    # --- Identify images to classify ---
    unknown_genre_mask = portfolios_df['genre_id'].isna()
    unknown_genre_df = portfolios_df[unknown_genre_mask]
    print(f"Found {len(unknown_genre_df)} images with unknown genres to classify.")

    if unknown_genre_df.empty:
        print("No images with unknown genres to classify.")
        return

    # --- LLM Classification & Costing ---
    print("Initializing LLM for VQA...")
    llm = VertexAIGemini()

    # Pricing for Gemini 1.5 Flash on Vertex AI, based on official pricing page.
    # Source: https://cloud.google.com/vertex-ai/generative-ai/pricing
    COST_PER_IMAGE = 0.0001315       # $ per image
    COST_PER_INPUT_TOKEN = 0.35 / 1_000_000  # $ per 1M input tokens
    COST_PER_OUTPUT_TOKEN = 1.05 / 1_000_000 # $ per 1M output tokens
    total_cost = 0.0
    
    # Setup logging
    logging.basicConfig(filename='genre_classification.log', level=logging.INFO, 
                        format='%(asctime)s - %(message)s', filemode='w')
    logging.info("Starting genre classification process.")
    
    prompt_template = (
        "Please classify the genre of this photograph. The image is from a professional photographer's portfolio.\n"
        "Choose one most fitting genre from the following list of slugs: {}.\n"
        "Only return the single best-fitting slug from the list, NO OTHER TEXT. For example: 'family'"
    )
    prompt = prompt_template.format(', '.join(valid_genres))

    classified_count = 0
    for index, row in tqdm(unknown_genre_df.iterrows(), total=len(unknown_genre_df), desc="Classifying Images"):
        image_path = os.path.join(IMAGE_PATH_PREFIX, row['image_path'])
        
        if not os.path.exists(image_path):
            continue
            
        try:
            max_slug_retries = 3
            current_prompt = prompt
            for attempt in range(max_slug_retries):
                predicted_slug, usage_metadata = classify_image_with_retry(llm, image_path, current_prompt)
                predicted_slug = predicted_slug.strip().lower()

                # Cost calculation
                input_tokens = usage_metadata.prompt_token_count
                output_tokens = usage_metadata.candidates_token_count
                call_cost = COST_PER_IMAGE + (input_tokens * COST_PER_INPUT_TOKEN) + (output_tokens * COST_PER_OUTPUT_TOKEN)
                total_cost += call_cost
                
                log_message = (f"Image ID: {row['id']}, Attempt: {attempt + 1}, Predicted Slug: '{predicted_slug}', "
                               f"Input Tokens: {input_tokens}, Output Tokens: {output_tokens}, Cost: ${call_cost:.6f}, "
                               f"Accumulated Cost: ${total_cost:.6f}")
                logging.info(log_message)

                if predicted_slug in genre_slug_to_id:
                    genre_id = genre_slug_to_id[predicted_slug]
                    portfolios_df.loc[index, 'genre_id'] = genre_id
                    classified_count += 1
                    
                    # --- Save progress intermittently ---
                    if classified_count % SAVE_INTERVAL == 0:
                        tqdm.write(f"Saving progress... ({classified_count} images classified)")
                        portfolios_df.drop(columns=['image_path']).to_csv(OUTPUT_PATH, index=False)
                    break  # Success, exit retry loop
                else:
                    log_warning = (f"LLM returned an invalid slug '{predicted_slug}' for image ID {row['id']}. "
                                   f"Retrying ({attempt + 1}/{max_slug_retries}).")
                    logging.warning(log_warning)
                    tqdm.write(f"Warning: {log_warning}")
                    
                    current_prompt = (
                        f"Your previous response '{predicted_slug}' was invalid. Please try again.\n" + prompt
                    )
                    
                    if attempt == max_slug_retries - 1:
                        final_warning = f"Failed to get a valid slug for image ID {row['id']} after {max_slug_retries} attempts."
                        logging.error(final_warning)
                        tqdm.write(f"ERROR: {final_warning}")

        except Exception as e:
            error_message = f"An error occurred while classifying image ID {row['id']}: {e}"
            logging.error(error_message)
            print(error_message)

    # --- Update DataFrame and save ---
    final_summary = (f"\nSuccessfully classified {classified_count} out of {len(unknown_genre_df)} images.\n"
                     f"Total estimated cost for classification: ${total_cost:.4f}")
    print(final_summary)
    logging.info(final_summary)

    portfolios_df.drop(columns=['image_path'], inplace=True) # Clean up merged column before saving
    portfolios_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Updated portfolio data saved to {OUTPUT_PATH}")

@retry(tries=3, delay=5)
def classify_image_with_retry(llm, image_path, prompt):
    return llm.invoke_vqa(image_path=image_path, prompt=prompt)

if __name__ == "__main__":
    classify_unknown_genres()
