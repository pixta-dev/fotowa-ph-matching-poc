from src.utils.milvus import MilvusSearch
from typing import Optional
from collections import defaultdict
import pandas as pd
import numpy as np
from PIL import Image
from io import BytesIO


MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"
COLLECTION_NAME = "fotowa_ph_images"
FACETS = {
    "Color": ["Red", "Blue", "Green", "Yellow", "Black", "White"],
    "Style": ["Realistic", "Minimalist", "Cinematic", "Classic", "Modern"],
    "Background": ["Studio", "Urban", "Nature", "Indoor", "Outdoor"],
    "Composition": ["Close-up", "Half-body", "Full-body", "Candid", "Posed"],
}
PORTFOLIO_DATA_PATH = "data/portfolios_with_s3_path.csv"
IMAGE_PATH_PREFIX = "/mnt/md0/data/sonanh/fotowa_images/"
TOP_K_IMAGES = 1600
FINAL_TOP_K = 50  # number of final similar images

# =========================
# LOAD DATA
# =========================
print("Loading portfolio data...")
portfolio_df = pd.read_csv(PORTFOLIO_DATA_PATH)
portfolio_df["full_path"] = IMAGE_PATH_PREFIX + portfolio_df["image_path"]
image_id_to_info = portfolio_df.set_index("id")[["photographer_id", "full_path"]].to_dict("index")
# invert: full_path -> image id (we need ids when user clicks)
path_to_image_id = {info["full_path"]: img_id for img_id, info in image_id_to_info.items()}
print("Portfolio data loaded.")

milvus_search = MilvusSearch()

try:
    genres_df = pd.read_csv("data/genres.csv")
    GENRE_CHOICES = ["All"] + sorted(
        [row["slug"] for _, row in genres_df.iterrows() if pd.notna(row["slug"])]
    )
except FileNotFoundError:
    GENRE_CHOICES = ["All"]

milvus_search = MilvusSearch()

def top_images_for_choice(choice_text: str, genre: Optional[str], k: int = 40):
    """
    Retrieve some exemplar images for this choice.
    Returns [[full_path, "Facet:Choice"], ...] later wrapped by tiles_for_facet.
    """
    try:
        results = milvus_search.text_search(
            choice_text, top_k=k, genre=None if genre in (None, "All") else genre
        )
        if not results or not results[0]:
            return []
        out = []
        seen_p = defaultdict(int)
        for hit in results[0]:
            img_id = hit.id
            if img_id not in image_id_to_info:
                continue
            info = image_id_to_info[img_id]
            p = info["photographer_id"]
            if seen_p[p] >= 2:
                continue
            seen_p[p] += 1
            out.append(info["full_path"])
            if len(out) >= k:
                break
        return out
    except Exception as e:
        print(f"[top_images_for_choice] error for '{choice_text}': {e}")
        return []

def get_images_for_a_facet(facet: str, genre: Optional[str], k: int = 1, 
                           previous_choice: Optional[str] = None,
                           closest_choice: Optional[str] = None,
                           previous_image: Optional[str] = None):
    """
    Get images for a facet.
    If previous_choice is provided, combine it with each choice of the current facet.
    If closest_choice matches a choice, use previous_image directly instead of searching.
    """
    out = []
    choices = FACETS[facet]
    for choice in choices:
        # Combine previous choice with current choice if previous_choice exists
        if previous_choice:
            query = f"{previous_choice} {choice}"
            label = f"{facet}:{query}"
        else:
            query = choice
            label = f"{facet}:{choice}"
        
        # If this choice matches the closest choice and we have a previous image, use it directly
        if closest_choice and choice == closest_choice and previous_image:
            out.append([previous_image, label])
        else:
            # Otherwise, search for images
            paths = top_images_for_choice(query, genre, k=k)
            if paths:
                out.extend([[path, label] for path in paths])
    return out

def facet_choosing_step(facet: str, genre: Optional[str], k: int = 1, 
                       previous_choice: Optional[str] = None,
                       closest_choice: Optional[str] = None,
                       previous_image: Optional[str] = None):
    """
    Choose a image for a facet.
    """
    images = get_images_for_a_facet(facet, genre, k=k, previous_choice=previous_choice,
                                    closest_choice=closest_choice, previous_image=previous_image)
    if not images:
        raise ValueError(f"No images available for facet '{facet}'")
    
    # Display available images
    print(f"\n{facet} - Available images:")
    if previous_choice:
        print(f"  (Combined with previous choice: {previous_choice})")
    if closest_choice:
        print(f"  (Using previous image for closest choice: {closest_choice})")
    for i, (path, label) in enumerate(images):
        print(f"  [{i}] {label} - {path}")
    
    # let user choose 1 image from the list
    chosen_idx = int(input(f"Choose an image (0-{len(images)-1}): "))
    if chosen_idx < 0 or chosen_idx >= len(images):
        raise ValueError(f"Invalid choice: {chosen_idx}. Must be between 0 and {len(images)-1}")

    return images[chosen_idx]

def closet_choice_of_facet_for_image(image: str, facet: str, genre: Optional[str], k: int = 1):
    """
    Get the closet choice of a facet for an image.
    """
    # calculate the cosine similarity between the image and the text embeddings of the choices of the facet
    text_vectors = [milvus_search.encode_text(choice) for choice in FACETS[facet]]
    image_content = Image.open(image).convert("RGB")
    # Convert PIL Image to bytes
    img_bytes = BytesIO()
    image_content.save(img_bytes, format='PNG')
    img_bytes.seek(0)
    image_vector = milvus_search.encode_image(img_bytes)
    similarities = [np.dot(image_vector, text_vector) / (np.linalg.norm(image_vector) * np.linalg.norm(text_vector)) for text_vector in text_vectors]
    return FACETS[facet][np.argmax(similarities)], max(similarities)

def choosing_flow(genre: Optional[str], k: int = 1):
    """
    Choose a image for each facet in sequence.
    Each facet's choices are combined with the chosen choice from the previous facet.
    If the previous image is closest to a choice in the next facet, use that image directly.
    """
    chosen_choice = None
    previous_image = None
    facet_list = list(FACETS.keys())
    
    closest_choice = None  # Will be calculated at the end of each iteration
    
    for i, facet in enumerate(facet_list):
        # Get images for current facet (combined with previous choice if any)
        # If closest_choice matches a choice, use previous_image directly for that choice
        chosen_image = facet_choosing_step(facet, genre, k=k, 
                                          previous_choice=chosen_choice,
                                          closest_choice=closest_choice,
                                          previous_image=previous_image)
        # chosen_image is [path, "Facet:Query"] where Query might be "Red Realistic" or just "Realistic"
        image_path = chosen_image[0]
        label = chosen_image[1]
        print(f"Chosen image: {image_path}")
        print(f"Chosen label: {label}")
        
        # Extract the query from the label for the next iteration
        # Label format: "Facet:Query" where Query might be "Red Realistic" or just "Realistic"
        if ":" in label:
            query_part = label.split(":", 1)[1].strip()
        else:
            query_part = label
        
        # For the next facet, we'll use this full query combined with the next facet's choices
        # So if user chose "Red" from Color, next facet will search for "Red Realistic", "Red Minimalist", etc.
        # If user chose "Red Realistic" from Style, next facet will search for "Red Realistic Studio", etc.
        chosen_choice = query_part
        previous_image = image_path
        
        # Calculate closest choice for next facet if not the last facet
        if i < len(facet_list) - 1:
            next_facet = facet_list[i + 1]
            closest_choice, similarity = closet_choice_of_facet_for_image(image_path, next_facet, genre, k=k)
            print(f"Chosen image is closest to '{closest_choice}' in next facet '{next_facet}' (similarity: {similarity:.4f})")
            print(f"Combined choice for next facet: {chosen_choice}")
        else:
            closest_choice = None
        
    return chosen_image

def get_similar_images(image: str, genre: Optional[str], k: int = 1):
    """
    Get similar images for an image.
    """
    image_content = Image.open(image).convert("RGB")
    # Convert PIL Image to bytes
    img_bytes = BytesIO()
    image_content.save(img_bytes, format='PNG')
    img_bytes.seek(0)
    results = milvus_search.image_search(img_bytes, top_k=k)
    return results


if __name__ == "__main__":
    final_chosen_image = choosing_flow(genre="couple", k=1)
    print(f"Final chosen image: {final_chosen_image[0]}")

    similar_images = get_similar_images(final_chosen_image[0], genre="couple", k=10)
    print(f"Similar images: {similar_images}")

 