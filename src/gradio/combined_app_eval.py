import gradio as gr
import pandas as pd
import numpy as np
import random
import sys
import os
from collections import defaultdict
from typing import Optional, List, Dict, Any, Tuple, Set
from PIL import Image
from io import BytesIO

from src.utils.db_utils import init_db, create_session, update_session, save_ratings

# Add parent directory to path to allow imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.utils.milvus import MilvusSearch
from src.personality.matching_logic import load_data as load_personality_data, get_config as get_personality_config

# =========================
# CONFIG & CONSTANTS
# =========================

MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"
COLLECTION_NAME = "fotowa_ph_images"

# Initialize the database
init_db()

# =========================
# EXPANDED 6-CHOICE CONFIGURATION
# =========================

FACETS: Dict[str, List[str]] = {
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

FACET_QUERIES: Dict[str, str] = {
    # --- 1. ATMOSPHERE ---
    "Bright & Airy": "high key lighting, overexposed, white background, soft shadows, optimistic, pastel tones, joy",
    "Dark & Moody": "low key, cinematic lighting, chiaroscuro, dramatic shadows, emotional, deep blacks, mystery",
    "Warm & Vintage": "golden hour, retro film, kodak portra, grain, nostalgia, sepia, 70s style, warm color temperature",
    "Clean & Commercial": "professional headshot lighting, sharp focus, neutral colors, balanced exposure, corporate, high definition",
    "Soft & Dreamy": "hazy, ethereal, glow effect, shallow depth of field, romantic lighting, muted tones, fairytale aesthetic",
    "Vivid & Pop": "high saturation, bold colors, strong contrast, punchy, colorful clothing, harsh light, flash photography",

    # --- 2. BACKGROUND ---
    "Green Nature": "forest, trees, grass, garden, park, bokeh of leaves, sunlight through trees, wilderness",
    "Beach & Water": "ocean, sea, sand, blue water, horizon, lake, riverside, open sky, coastal",
    "Urban & Street": "city street, crosswalk, busy background, cafe exterior, downtown life, candid street photography",
    "Architecture": "modern buildings, concrete lines, stairs, columns, geometric patterns, structural background, landmarks",
    "Studio & Minimal": "solid color wall, paper backdrop, plain background, negative space, studio flash, no distractions",
    "Home & Cozy": "bedroom, sofa, kitchen, window light, indoor lifestyle, intimate setting, messy but cute",

    # --- 3. POSING ---
    "Candid & Natural": "laughing, looking away, walking, talking, messy hair, unposed, documentary style, raw moment",
    "Classic & Posed": "looking at camera, standing still, family portrait, formal pose, symmetrical, smiling at camera, traditional",
    "Artistic & Abstract": "silhouette, reflection, motion blur, out of focus, prism, through glass, creative framing, mystery",
    "Fun & Dynamic": "jumping, running, shouting, wide angle, movement, party vibe, high energy, playful interaction",
    "Romantic & Intimate": "hugging, forehead touch, closed eyes, holding hands, quiet moment, emotional connection, whisper",
    "Fashion & Editorial": "serious expression, model pose, chin up, aloof, magazine style, stylish outfit, cool vibe",
}


PORTFOLIO_DATA_PATH = "data/portfolios_with_s3_path.csv"
IMAGE_PATH_PREFIX = "/mnt/md0/data/sonanh/fotowa_images/"

TOP_K_IMAGES = 1600
FINAL_TOP_K = 50
K_PER_CHOICE = 2

# =========================
# LOAD DATA
# =========================

print("Loading portfolio data...")
portfolio_df = pd.read_csv(PORTFOLIO_DATA_PATH)
portfolio_df["full_path"] = IMAGE_PATH_PREFIX + portfolio_df["image_path"]
image_id_to_info = portfolio_df.set_index("id")[["photographer_id", "full_path"]].to_dict("index")
path_to_image_id = {info["full_path"]: img_id for img_id, info in image_id_to_info.items()}
print("Portfolio data loaded.")

photographer_to_images = defaultdict(list)
for _, row in portfolio_df.iterrows():
    p_id_str = str(row["photographer_id"])
    photographer_to_images[p_id_str].append(row["full_path"])

print("Loading photographer info...")
photographers_info_df = pd.read_csv("data/photographers.csv", usecols=["user_id", "slug", "self_promotion"])
photographers_info_df['user_id'] = photographers_info_df['user_id'].astype(str)
photographer_info_map = photographers_info_df.set_index("user_id").to_dict("index")
print("Photographer info loaded.")

print("Loading personality data...")
photographer_data, photographer_feedback = load_personality_data()
personality_questions, personality_tag_mapping = get_personality_config()
print("Personality data loaded.")

milvus_search = MilvusSearch()

try:
    genres_df = pd.read_csv("data/genres.csv")
    GENRE_CHOICES = ["All"] + sorted(
        [row["slug"] for _, row in genres_df.iterrows() if pd.notna(row["slug"])]
    )
except FileNotFoundError:
    GENRE_CHOICES = ["All"]

# =========================
# VISUAL SEARCH HELPERS
# =========================

def extract_image_path(image_input: Any) -> str:
    if isinstance(image_input, str):
        return image_input
    elif isinstance(image_input, dict):
        if "name" in image_input:
            return image_input["name"]
        elif "data" in image_input:
            data = image_input["data"]
            if isinstance(data, str) and data.startswith("http") and "/file=" in data:
                return data.split("/file=")[1]
            return data
    raise ValueError(f"Unable to extract image path from: {image_input}")

def top_images_for_choice(
    choice_text: str,
    genre: Optional[str],
    seen_ids: Set[int],
    k: int = 40,
) -> List[Tuple[str, int]]:
    try:
        search_k = 1000
        results = milvus_search.text_search(
            choice_text,
            top_k=search_k,
            genre=None if genre in (None, "All") else genre,
        )
        if not results or not results[0]:
            return []

        candidates: List[Tuple[str, int]] = []
        seen_p = defaultdict(int)
        
        for hit in results[0][:200]:
            img_id = hit.id
            if img_id not in image_id_to_info:
                continue
            if img_id in seen_ids:
                continue

            info = image_id_to_info[img_id]
            p = info["photographer_id"]

            if seen_p[p] >= 2:
                continue

            seen_p[p] += 1
            candidates.append((info["full_path"], img_id))

        if len(candidates) <= k:
            return candidates
        else:
            return random.sample(candidates, k)

    except Exception as e:
        print(f"[top_images_for_choice] error for '{choice_text}': {e}")
        return []

def get_images_for_a_facet(
    facet: str,
    genre: Optional[str],
    seen_ids: Set[int],
    k: int = 1,
    previous_labels: Optional[str] = None,
) -> List[List[str]]:
    out: List[List[str]] = []
    choices = FACETS[facet].copy()

    # Reconstruct the base detailed query from previous labels
    previous_query = ""
    if previous_labels:
        prev_labels_list = previous_labels.split(", ")
        prev_queries_list = [FACET_QUERIES[label] for label in prev_labels_list]
        previous_query = ", ".join(prev_queries_list)

    random.shuffle(choices) 
    for choice in choices:
        detailed_choice_query = FACET_QUERIES[choice]
        if previous_query:
            milvus_query = f"{previous_query}, {detailed_choice_query}"
        else:
            milvus_query = detailed_choice_query
        
        if previous_labels:
            ui_label = f"{previous_labels}, {choice}"
        else:
            ui_label = choice
        
        final_label = f"{facet}:{ui_label}"

        img_items = top_images_for_choice(milvus_query, genre, seen_ids, k=k)

        for path, img_id in img_items:
            out.append([path, final_label])
            seen_ids.add(img_id)
    
    return out

def closet_choice_of_facet_for_image(
    image_path: str,
    facet: str,
    genre: Optional[str],
    k: int = 1,
) -> Tuple[str, float]:
    text_vectors = [milvus_search.encode_text(choice) for choice in FACETS[facet]]

    actual_path = extract_image_path(image_path)
    image_content = Image.open(actual_path).convert("RGB")
    img_bytes = BytesIO()
    image_content.save(img_bytes, format="PNG")
    img_bytes.seek(0)
    image_vector = milvus_search.encode_image(img_bytes)

    similarities = []
    for text_vector in text_vectors:
        sim = np.dot(image_vector, text_vector) / (
            np.linalg.norm(image_vector) * np.linalg.norm(text_vector)
        )
        similarities.append(sim)

    idx = int(np.argmax(similarities))
    return FACETS[facet][idx], float(similarities[idx])

def get_similar_images(
    image_path: str,
    query_semantic: str,
    genre: Optional[str],
    k: int = FINAL_TOP_K,
    seen_ids: Optional[Set[int]] = None,
) -> List[List[str]]:
    actual_path = extract_image_path(image_path)
    image_content = Image.open(actual_path).convert("RGB")
    img_bytes = BytesIO()
    image_content.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    expr = None
    if seen_ids and len(seen_ids) > 0:
        expr = f"id not in {list(seen_ids)}"

    try:
        results = milvus_search.hybrid_search(
            query_semantic, img_bytes, top_k=k, genre=genre, expr=expr
        )
    except Exception as e:
        print(f"[get_similar_images] error: {e}")
        return []

    if not results or not results[0]:
        return []

    out: List[List[str]] = []
    seen = set()
    for hit in results[0]:
        img_id = hit.id
        if img_id not in image_id_to_info:
            continue
        if img_id in seen:
            continue
        seen.add(img_id)
        info = image_id_to_info[img_id]
        out.append([info["full_path"], f"Score {hit.distance:.4f}"])
    return out

def step_title(index: int) -> str:
    facet = FACET_ORDER[index]
    return f"### To get your preferred photo style, please select the image that best matches the <span style='color: #FFB200; font-weight: bold;'>{facet.lower()}</span> you like."

# =========================
# AUTO-SKIP / ADVANCE LOGIC
# =========================

def advance_to_next_interactive_facet(
    start_index: int,
    genre: Optional[str],
    seen_ids: Set[int],
    current_chosen_choice: Optional[str],
    current_previous_image: Optional[str],
    status_text: str
) -> Tuple[Optional[int], Optional[str], Optional[str], Set[int], str, List[List[str]]]:
    """
    Recursively checks facets starting from start_index.
    Uses `get_images_for_a_facet` to simulate exactly what the UI would show.
    - If 0 unique choices: Skip (no data).
    - If 1 unique choice: Auto-select and loop.
    - If >1 unique choices: Return index and the generated images.
    """
    curr_index = start_index

    while curr_index < len(FACET_ORDER):
        facet = FACET_ORDER[curr_index]
        
        # Actually generate the images. 
        # CAUTION: This MODIFIES seen_ids in place.
        # If we discard these images (skip), we are fine because seen_ids tracks usage.
        # If we keep these images (show UI), we pass them out so we don't regenerate.
        
        # We need a checkpoint of seen_ids in case we want to revert? 
        # No, because if we auto-select, we WANT them seen. 
        # If we skip because empty, nothing was added.
        
        facet_images = get_images_for_a_facet(
            facet,
            genre,
            seen_ids,
            k=K_PER_CHOICE,
            previous_labels=current_chosen_choice
        )
        
        # Extract unique choice labels from the results
        # Label format: "Facet:Choice Name, Other Labels"
        # We need the part after "Facet:" and before any appended context if logic changes
        # Currently label is f"{facet}:{ui_label}" where ui_label is comma separated history + choice
        
        unique_choices_found = set()
        first_valid_image_path = None
        first_valid_choice_name = None

        if facet_images:
            first_valid_image_path = extract_image_path(facet_images[0][0])
            
            for _, label in facet_images:
                if ":" in label:
                    # Parse out the current choice part
                    # label is like "Atmosphere:Bright & Airy" or "Background:Bright & Airy, Green Nature"
                    # The `get_images_for_a_facet` constructs ui_label as "prev, current".
                    # We need the 'current' part.
                    # Wait, logic is: ui_label = f"{previous_labels}, {choice}"
                    content = label.split(":", 1)[1]
                    parts = [p.strip() for p in content.split(",")]
                    # The LAST part is the current choice
                    current_choice_part = parts[-1]
                    unique_choices_found.add(current_choice_part)
                    
                    if first_valid_choice_name is None:
                        first_valid_choice_name = current_choice_part

        count = len(unique_choices_found)
        
        if count == 0:
            # Case 0: No images. Skip.
            status_text = (status_text or "") + f"\n\nSkipped '{facet}' (no images available)."
            curr_index += 1
            continue

        elif count == 1:
            # Case 1: Only one visual choice available. Auto-select.
            choice_name = first_valid_choice_name
            img_path = first_valid_image_path
            
            # Update label
            if current_chosen_choice:
                current_chosen_choice += f", {choice_name}"
            else:
                current_chosen_choice = choice_name
            
            # Update image state
            current_previous_image = img_path
            # seen_ids is ALREADY updated by get_images_for_a_facet call above.
            
            status_text = (status_text or "") + f"\n\nAuto-selected '{choice_name}' in '{facet}' (only valid option)."
            
            # Advance loop
            curr_index += 1
            continue

        else:
            # Case >1: Interactive. Return everything.
            return curr_index, current_chosen_choice, current_previous_image, seen_ids, status_text, facet_images

    # End of facets
    return None, current_chosen_choice, current_previous_image, seen_ids, status_text, []


# =========================
# FLOW LOGIC
# =========================

def init_flow(genre: str, session_id: str):
    update_session(session_id, genre=genre)
    seen_ids = set()
    status_text = f"### Genre: {genre or 'All'}"
    
    # Use the advancer. It returns the images if interactive mode is found.
    facet_index, chosen_choice, previous_image, seen_ids, status_text, images = advance_to_next_interactive_facet(
        0, genre, seen_ids, None, None, status_text
    )
    
    if facet_index is None:
        final_status = status_text + "\n\nNo interactive facets found."
        return (
            None, None, None, None, [], [], None, seen_ids, [], # States
            "", final_status, gr.update(value=[]), [], # Visual UI
            gr.update(visible=False) # Personality Group
        )

    # We are at an interactive facet. 'images' is already populated.
    closest_choice = None 
    history: List[Any] = []
    pending_index = None
    candidate_photographers = []
    
    step_md = step_title(facet_index)

    return (
        facet_index,       # facet_index_state
        chosen_choice,     # chosen_choice_state
        previous_image,    # previous_image_state
        closest_choice,    # closest_choice_state
        images,            # current_images_state (PRE-CALCULATED)
        history,           # history_state
        pending_index,     # pending_index_state
        seen_ids,          # seen_ids_state
        candidate_photographers, # candidate_photographers_state
        step_md,          # step_markdown
        status_text,       # status_markdown
        gr.update(value=images),  # facet_gallery
        [],                # similar_gallery
        gr.update(visible=False) # Personality Group
    )

def on_tile_select(
    evt: gr.SelectData,
    current_images: List[List[str]],
    pending_index: Optional[int],
):
    current_images = current_images or []
    n = len(current_images)
    if evt is None or evt.index is None or evt.index < 0 or evt.index >= n:
        return pending_index
    return int(evt.index)

def advance_step(
    pending_index: Optional[int],
    current_images: List[List[str]],
    facet_index: int,
    chosen_choice: Optional[str],
    previous_image: Optional[str],
    closest_choice: Optional[str],
    history: List[Any],
    seen_ids: Set[int],
    genre: str,
    status_text: str,
    session_id: str,
):
    current_images = current_images or []
    n = len(current_images)

    if pending_index is None or pending_index < 0 or pending_index >= n:
        gr.Warning("Please choose an image before continuing.")
        new_step_title = step_title(facet_index)
        return (
            facet_index, chosen_choice, previous_image, closest_choice, current_images, history, pending_index, seen_ids, [],
            "", # chosen_query
            new_step_title, status_text, gr.update(value=current_images), gr.update(value=[], visible=False), False
        )

    clicked = current_images[pending_index]
    image_path_raw, label = clicked
    image_path = extract_image_path(image_path_raw)

    if not isinstance(label, str) or ":" not in label:
        gr.Warning("Invalid image label. This is a bug.")
        new_step_title = step_title(facet_index)
        return (
            facet_index, chosen_choice, previous_image, closest_choice, current_images, history, pending_index, seen_ids, [],
            "", # chosen_query
            new_step_title, status_text, gr.update(value=current_images), gr.update(value=[], visible=False), False
        )

    facet_name, query_part = [s.strip() for s in label.split(":", 1)]

    # Update session data
    if facet_name == "Atmosphere":
        update_session(session_id, atmosphere_imgs=current_images, chosen_atmosphere_imgs=image_path)
    elif facet_name == "Background":
        # Assuming we save the chosen background image. If the whole gallery is needed, use current_images
        update_session(session_id, background_imgs=[image_path])


    # Save history BEFORE modifying state for the next step
    history = history or []
    history.append(
        (
            facet_index,
            chosen_choice,
            previous_image,
            closest_choice,
            current_images,
            seen_ids.copy()
        )
    )

    chosen_choice = query_part 
    previous_image = image_path
    log_line = f"Chosen: {label} ({image_path})"
    status_text = (status_text or "") + "\n\n" + log_line

    # === USE NEW AUTO-SKIP LOGIC ===
    next_facet_index, chosen_choice, previous_image, seen_ids, status_text, next_images = advance_to_next_interactive_facet(
        facet_index + 1,
        genre,
        seen_ids,
        chosen_choice,
        previous_image,
        status_text
    )
    
    final_labels = chosen_choice.split(", ")
    final_detailed_query = ", ".join([FACET_QUERIES[label] for label in final_labels])

    if next_facet_index is None:
        # Final Step: Get Similar Images
        
        # Compile a set of all images the user explicitly chose to not exclude them
        chosen_image_paths = set()
        if previous_image:
            chosen_image_paths.add(extract_image_path(previous_image))
        if history:
            for past_step in history:
                past_image = past_step[2]  # previous_image_state is at index 2
                if past_image:
                    chosen_image_paths.add(extract_image_path(past_image))

        # Convert paths to IDs
        chosen_image_ids = {path_to_image_id.get(p) for p in chosen_image_paths}
        chosen_image_ids = {i for i in chosen_image_ids if i is not None}

        # Exclude only the images that were displayed but NOT chosen
        ids_to_exclude = seen_ids - chosen_image_ids
        
        similar = get_similar_images(
            previous_image, final_detailed_query, genre, k=FINAL_TOP_K, seen_ids=ids_to_exclude
        )
        step_text = "**Visual Search Complete! Now, let's find your personality match.**"
        final_images = [[image_path, label]]
        pending_index = None
        
        candidates = defaultdict(lambda: {"score": 0.0, "images": []})
        for item in similar:
            path = extract_image_path(item[0])
            score_str = item[1] 
            try:
                visual_score = float(score_str.split(" ")[1])
            except (IndexError, ValueError):
                visual_score = 0.0
                
            img_id = path_to_image_id.get(path)
            if img_id and img_id in image_id_to_info:
                p_id = str(image_id_to_info[img_id]["photographer_id"])
                
                # Add image to this photographer's list of matched images
                candidates[p_id]["images"].append(path)
                
                # Keep the best (highest) score for this photographer
                if visual_score > candidates[p_id]["score"]:
                    candidates[p_id]["score"] = visual_score
        
        candidate_list = dict(candidates)
        status_text += f"\n\nFound {len(candidate_list)} photographers matching your style."

        return (
            facet_index, 
            chosen_choice,
            previous_image,
            closest_choice,
            final_images,
            history,
            pending_index,
            seen_ids,
            candidate_list, 
            final_detailed_query, 
            step_text,
            status_text,
            gr.update(value=final_images),
            gr.update(value=similar, visible=True),
            True 
        )

    # We found a valid next facet. 'next_images' is already populated by the advancer.
    
    # Just need to calculate closest choice for stats, though it's less critical now that images are pre-fetched.
    # Note: closest_choice calculation assumes previous_image is set.
    next_facet = FACET_ORDER[next_facet_index]
    
    if previous_image:
        closest_choice_next, similarity = closet_choice_of_facet_for_image(
            previous_image, next_facet, genre, k=1
        )
        closest_choice = closest_choice_next
        status_text += f"\nClosest to '{closest_choice}' in facet '{next_facet}' (sim={similarity:.4f})"
    else:
        closest_choice = None

    # We don't need to loop FACETS here anymore, advance_to_next_interactive_facet did it.
    
    # Insert previous image to the start of the list
    actual_prev_path = extract_image_path(previous_image)
    if chosen_choice:
        # Since we pre-fetched images with labels, we just need to construct a label for the prev image.
        # But 'closest_choice' logic above is just a stat. 
        # The labels in next_images are already correct relative to history.
        # We just need a generic label for the prev image.
        
        # We can extract the "latest" choice part from the first image in next_images to make a consistent label?
        # Or just use the closest choice stat.
        if closest_choice:
             prev_image_label = f"{next_facet}:{chosen_choice}, {closest_choice}"
        else:
             prev_image_label = f"{next_facet}:{chosen_choice}"
    else:
        prev_image_label = f"{next_facet}:{closest_choice}"
    
    next_images.insert(0, [actual_prev_path, prev_image_label])

    step_text = step_title(next_facet_index)
    pending_index = None

    return (
        next_facet_index,
        chosen_choice,
        previous_image,
        closest_choice,
        next_images,
        history,
        pending_index,
        seen_ids,
        [], 
        "", 
        step_text,
        status_text,
        gr.update(value=next_images),
        gr.update(value=[], visible=False),
        False 
    )

def on_back(
    history: List[Any],
    status_text: str,
):
    """
    Back button: restore previous state from history stack.
    """
    if not history:
        return None  # sentinel

    facet_index_prev, chosen_prev, prev_image_prev, closest_prev, images_prev, seen_ids_prev = history.pop()
    
    query_prev = ""
    if chosen_prev:
        prev_labels_list = chosen_prev.split(", ")
        prev_queries_list = [FACET_QUERIES[label] for label in prev_labels_list if label in FACET_QUERIES]
        query_prev = ", ".join(prev_queries_list)

    facet_name = FACET_ORDER[facet_index_prev]
    step_text = step_title(facet_index_prev)
    status_text = (status_text or "") + f"\n\n⬅ Back to {facet_name}"

    pending_index = None 

    return (
        facet_index_prev,
        chosen_prev,
        prev_image_prev,
        closest_prev,
        images_prev,
        history,
        pending_index,
        seen_ids_prev,
        [], 
        query_prev, 
        step_text,
        status_text,
        gr.update(value=images_prev),
        gr.update(value=[], visible=False),
        gr.update(visible=False)
    )

def refresh_images(facet_index, genre, seen_ids, chosen_choice, history):
    """
    Refreshes the images for the current facet, fetching new ones.
    If it runs out of new images, it loops and shows images from the beginning of the pool.
    """
    if facet_index is None:
        return gr.update(), gr.update(), gr.update(), gr.update()

    facet = FACET_ORDER[facet_index]
    
    new_images = get_images_for_a_facet(
        facet,
        genre,
        seen_ids,
        k=K_PER_CHOICE,
        previous_labels=chosen_choice,
    )

    if not new_images:
        if history:
            seen_ids_at_step_start = history[-1][5]
        else:
            seen_ids_at_step_start = set()

        new_seen_ids = seen_ids_at_step_start.copy()

        new_images = get_images_for_a_facet(
            facet,
            genre,
            new_seen_ids,
            k=K_PER_CHOICE,
            previous_labels=chosen_choice,
        )

        if not new_images:
            gr.Warning(f"Couldn't find any images for {facet}, even after reset. There might be no images in this category.")
            return gr.update(), gr.update(), gr.update(), gr.update()

        return new_images, new_seen_ids, gr.update(value=new_images), None

    return new_images, seen_ids, gr.update(value=new_images), None

# =========================
# PERSONALITY MATCHING LOGIC
# =========================

def find_photographers_combined(genre, chosen_choice, candidates_data, final_image_path, query_semantic, session_id, *answers):
    """
    Finds and ranks photographers, restricted to candidate_ids if provided.
    Updated with Balanced Personality Scoring (Recall + Precision).
    """
    def make_error_return(message):
        error_updates = []
        for _ in range(10):
            error_updates.extend([gr.update(visible=False), gr.update(), gr.update(value=""), gr.update(), gr.update(value=""), gr.update(value=[]), gr.update(), gr.update(value="")])
        return [gr.update(value=message)] + error_updates

    if not photographer_data:
        return make_error_return("⚠️ Photographer data not found.")

    answer_dict = {personality_questions[i][0]: answer for i, answer in enumerate(answers)}
    all_neutral = all(v == 3 for v in answer_dict.values())
    
    if candidates_data:
        candidate_set = set(map(str, candidates_data.keys()))
        target_photographers = [p for p in photographer_data if str(p["photographer_id"]) in candidate_set]
    else:
        target_photographers = photographer_data

    if not target_photographers:
         return make_error_return("⚠️ No matching photographers found from the visual search.")

    w_personality = 0.4
    w_visual = 0.6
    
    scores = []
    
    score_map = {
        5: 2,   # Strongly Agree
        4: 1,   # Agree
        3: 0,   # Neutral
        2: -1,  # Disagree
        1: -2   # Strongly Disagree
    }

    max_score = len(personality_questions) * 2

    for p in target_photographers:
        p_id = str(p["photographer_id"])
        p_tags = set(p.get("tags", []))
        
        raw_p_score = 0
        matching_tags = set()
        
        for q_key, answer in answer_dict.items():
            user_score = score_map.get(answer, 0)
            if user_score == 0:
                continue

            agree_tags = set(personality_tag_mapping[q_key].get("Agree", []))
            disagree_tags = set(personality_tag_mapping[q_key].get("Disagree", []))

            if user_score > 0:
                if not agree_tags.isdisjoint(p_tags):
                    raw_p_score += user_score
                    matching_tags.update(agree_tags.intersection(p_tags))
                if not disagree_tags.isdisjoint(p_tags):
                    raw_p_score -= user_score
            elif user_score < 0:
                if not disagree_tags.isdisjoint(p_tags):
                    raw_p_score += abs(user_score)
                    matching_tags.update(disagree_tags.intersection(p_tags))
                if not agree_tags.isdisjoint(p_tags):
                    raw_p_score -= abs(user_score)

        p_score = (raw_p_score + max_score) / (2 * max_score) if max_score > 0 else 0
        p_score = max(0, min(1, p_score)) 

        visual_sim = candidates_data.get(p_id, {}).get("score", 0.0)
        
        final_score = (w_personality * p_score) + (w_visual * visual_sim)
        
        scores.append((p["photographer_id"], final_score, p_score, visual_sim, matching_tags, p_tags))
        
    sorted_photographers = sorted(scores, key=lambda item: item[1], reverse=True)

    # Re-rank to ensure max 2 photographers without feedback are in the top 5
    if len(sorted_photographers) > 5:
        top_5 = sorted_photographers[:5]
        rest = sorted_photographers[5:]

        no_feedback_photographers_in_top_5 = [
            (i, p) for i, p in enumerate(top_5) if str(p[0]) not in photographer_feedback
        ]
        
        num_no_feedback_in_top_5 = len(no_feedback_photographers_in_top_5)
        max_no_feedback_in_top_5 = 2

        if num_no_feedback_in_top_5 > max_no_feedback_in_top_5:
            num_to_swap = num_no_feedback_in_top_5 - max_no_feedback_in_top_5
            
            photographers_to_move = [p for i, p in no_feedback_photographers_in_top_5[-num_to_swap:]]

            replacements = []
            rest_without_replacements = []
            for p in rest:
                if len(replacements) < num_to_swap and str(p[0]) in photographer_feedback:
                    replacements.append(p)
                else:
                    rest_without_replacements.append(p)
            
            if replacements:
                photographers_to_move_ids = {p[0] for p in photographers_to_move}
                new_top_5 = [p for p in top_5 if p[0] not in photographers_to_move_ids]
                new_top_5.extend(replacements)
                
                new_top_5.sort(key=lambda item: item[1], reverse=True)
                
                new_rest = photographers_to_move + rest_without_replacements
                
                sorted_photographers = new_top_5 + new_rest

    desired_tags_summary = set()
    if all_neutral:
        summary_md = "### Based on your answers, you have no preference for the photographer's personality.\n\n---\n\n## 🏆 Top Photographer Matches\n\n"
    else:
        for q_key, answer in answer_dict.items():
            if answer >= 4:  # Agree or Strongly Agree
                desired_tags_summary.update(personality_tag_mapping[q_key].get("Agree", []))
            elif answer <= 2:  # Disagree or Strongly Disagree
                desired_tags_summary.update(personality_tag_mapping[q_key].get("Disagree", []))

        if desired_tags_summary:
            desired_tags_text = ", ".join(sorted(list(desired_tags_summary)))
            desired_tags_text = desired_tags_text.replace("_", " ")
            summary_md = f"### Based on your answers, you are looking for a photographer who is: \n_{desired_tags_text}_\n\n---\n\n## 🏆 Top Photographer Matches\n\n"
        else:
            summary_md = "## 🏆 Top Photographer Matches\n\n"
        
    result_updates = []
    photographers_found = 0
    photographer_ids_for_state = [""] * 10
    photographers_for_db = []

    for i in range(10):
        if i < len(sorted_photographers) and sorted_photographers[i][1] > 0:
            photographers_found += 1
            p_id, score, p_score, v_score, matching_tags, p_all_tags = sorted_photographers[i]
            
            p_id_str = str(p_id)
            photographers_for_db.append(p_id_str)
            photographer_ids_for_state[i] = p_id_str
            photog_info = photographer_info_map.get(p_id_str, {})
            photog_name = photog_info.get("slug", f"Photographer {p_id_str}")
            photog_promo = photog_info.get("self_promotion", "No self-promotion available.")
            if pd.isna(photog_promo):
                photog_promo = "No self-promotion available."

            accordion_title = f"🏆 Rank #{i+1}: {photog_name}"
            
            feedbacks = photographer_feedback.get(str(p_id), ["No feedback available."])[:5]
            feedback_md = "\n\n---\n\n".join([f"**Feedback {j+1}:**\n_{fb}_" for j, fb in enumerate(feedbacks)])
            
            # Use the pre-filtered images that contributed to the visual match score
            p_images = candidates_data.get(p_id_str, {}).get("images", [])

            # Fallback to random images if the pre-filtered list is empty for some reason
            if not p_images:
                p_images = photographer_to_images.get(p_id_str, [])
                random.shuffle(p_images)
            
            p_images = [img for img in p_images if os.path.exists(img)][:8]
            
            has_feedback = p_id_str in photographer_feedback

            if all_neutral:
                trait_md_update = gr.update(value="", visible=False)
            elif not has_feedback:
                trait_md_content = "We couldn't find any matching traits but this photographer is still a good fit for your desired style."
                trait_md_update = gr.update(value=trait_md_content, visible=True)
            else:
                if matching_tags:
                    matching_tags_text = ", ".join(sorted(list(matching_tags)))
                    matching_tags_text = matching_tags_text.replace("_", " ")
                    trait_md_content = f"Based on the feedbacks, this photographer can be described as: **{matching_tags_text}**"
                else:
                    trait_md_content = "We couldn't find any matching traits but this photographer is still a good fit for your desired style."
                trait_md_update = gr.update(value=trait_md_content, visible=True)

            result_updates.extend([
                gr.update(label=accordion_title, visible=True),
                gr.update(),
                gr.update(value=f"_{photog_promo}_"),
                trait_md_update,
                gr.update(value=p_images),
                gr.update(),
                gr.update(value=feedback_md),
                gr.update(value=None)  # Reset rating radio
            ])
        else:
            result_updates.extend([
                gr.update(visible=False),
                gr.update(),
                gr.update(value=""),
                gr.update(value=""),
                gr.update(value=[]),
                gr.update(),
                gr.update(value=""),
                gr.update(value=None)  # Reset rating radio
            ])

    if photographers_found == 0:
        summary_md += "\n\n😔 No photographers found matching your personality traits among the visual matches."
    
    try:
        update_session(
            session_id,
            found_photographers=photographers_for_db,
            desired_traits=list(desired_tags_summary),
            visual_style_query=query_semantic,
            w_visual=w_visual,
            w_personality=w_personality
        )
    except Exception as e:
        print(f"Error updating session in DB: {e}")

    return [gr.update(value=summary_md)] + result_updates + photographer_ids_for_state

def restart_flow():
    """Resets the entire UI to its initial state."""
    states = [
        None,  # facet_index
        None,  # chosen_choice
        None,  # previous_image
        None,  # closest_choice
        [],    # current_images
        [],    # history
        None,  # pending_index
        set(), # seen_ids
        [],    # candidate_photographers
        ""     # chosen_query
    ]
    
    ui_updates = [
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(value="All"),  
        gr.update(value=""),     
        gr.update(value=""),     
        gr.update(value=[]),     
        gr.update(value=[]),     
        *[gr.update(value=3) for _ in personality_questions],
        gr.update(value=""),     
        *[update for _ in range(10) for update in [gr.update(visible=False), gr.update(), gr.update(value=""), gr.update(value=""), gr.update(value=[]), gr.update(), gr.update(value=""), gr.update(value=None)]],
        *["" for _ in range(10)] # Clear photographer_id_states
    ]
    
    new_session_id, new_session_db_id = create_session()
    
    # Return states first, then UI updates, then new session info
    return states + ui_updates + [new_session_id, new_session_db_id]

def full_restart():
    """Resets the entire UI to its initial state and creates a new session."""
    returned_from_restart_flow = restart_flow()
    
    states_len = 10
    session_ids_len = 2

    # Correctly partition the returned list
    states = returned_from_restart_flow[:states_len]
    ui_updates = returned_from_restart_flow[states_len:-session_ids_len]
    new_session_id, new_session_db_id = returned_from_restart_flow[-session_ids_len:]

    # Append the updates for the extra buttons
    ui_updates.append(gr.update(interactive=True, value="Start Visual Discovery ➜")) # start_btn
    ui_updates.append(gr.update(visible=False)) # loading_md
    
    # Return states, then ui_updates, then new session ids
    return states + ui_updates + [new_session_id, new_session_db_id]

# =========================
# GRADIO UI
# =========================

css_styles = """
footer {display:none !important;} 
.error {color: red; font-weight: bold;} 
.photographer-accordion { margin-bottom: 20px !important; }

#facet_gallery_choices .caption-label { display: none !important; }

/* FIX FOR GALLERY LABELS */
.caption-label {
    white-space: normal !important;
    overflow: visible !important;
    line-height: 1.2 !important;
    height: auto !important;
    font-size: 0.9em !important;
}

/* --- CLEAN SLIDER STYLES --- */
.clean-slider input[type="number"] {
    display: none !important;
}
.clean-slider button { 
    display: none !important; 
}
.clean-slider .wrap .head .icon-button-wrapper {
    display: none !important;
}
"""

with gr.Blocks(theme=gr.themes.Soft(), title="Photographer Matcher Combined", css=css_styles) as demo:
    with gr.Row():
        gr.Column(scale=1) 

        with gr.Column(scale=3): 
            gr.Markdown("<h1 style='text-align: center'>📸 Photographer Matcher: Style & Personality</h1>")
    
            # --- Page 1: Genre Selection ---
            with gr.Column() as genre_group:
                gr.Markdown("## Welcome! Let's start by selecting a genre for your photoshoot.")
                genre = gr.Dropdown(
                    label="Genre",
                    choices=GENRE_CHOICES,
                    value="All",
                )
                loading_md = gr.Markdown("### ⏳ Loading initial images... Please wait.", visible=False)
                with gr.Column(scale=3):
                    start_btn = gr.Button("Start Visual Discovery ➜", variant="primary")

            # --- Page 2: Visual Search Section ---
            with gr.Column(visible=False) as visual_search_group:
                gr.Markdown("## Step 1: Visual Style Discovery", visible=False)

                step_md = gr.Markdown()
                status_md = gr.Markdown(visible=False)

                facet_gallery = gr.Gallery(
                    label="Choose one image, then click Next",
                    columns=3,
                    height="100%",
                    allow_preview=False,
                    elem_id="facet_gallery_choices",
                    object_fit="contain",
                )

                with gr.Row():
                    back_btn = gr.Button("⬅ Back")
                    refresh_btn = gr.Button("🔄 Show Different Images")
                    next_btn = gr.Button("Next ➜", variant="primary")

                similar_gallery = gr.Gallery(
                    label="Similar images to final choice",
                    columns=6,
                    height="auto",
                    allow_preview=True,
                    visible=False 
                )

            # --- Page 3: Personality Matching Section ---
            with gr.Column(visible=False) as personality_group:
                gr.Markdown("## Step 2: Personality Matching")
                gr.Markdown("To better understand your personality and find the most suitable photographers, please rate how much you agree with each statement: **1 (Strongly Disagree)** to **3 (Neutral)** to **5 (Strongly Agree)**")
                personality_error_md = gr.Markdown(visible=False, elem_classes=["error"])
                
                question_components = []
                num_questions_col1 = (len(personality_questions) + 1) // 2
                with gr.Row():
                    with gr.Column():
                        for key, q_text in personality_questions[:num_questions_col1]:
                            question_components.append(gr.Slider(minimum=1, maximum=5, step=1, label=q_text, value=3, elem_id=key, elem_classes=["clean-slider"]))
                    with gr.Column():
                        for key, q_text in personality_questions[num_questions_col1:]:
                            question_components.append(gr.Slider(minimum=1, maximum=5, step=1, label=q_text, value=3, elem_id=key, elem_classes=["clean-slider"]))

                with gr.Row():
                    personality_back_btn = gr.Button("⬅ Back to Visual Search")
                    submit_btn = gr.Button("Find My Photographer", variant="primary", elem_id="submit_personality_btn")

            # --- Page 4: Results Section ---
            with gr.Column(visible=False) as results_group:
                output_summary = gr.Markdown(label="Your Recommendations")
                
                output_slots = []
                for i in range(10):
                    with gr.Accordion(f"Match #{i+1}", open=True, visible=False, elem_classes="photographer-accordion") as group:
                        with gr.Accordion("Self Description", open=False) as promo_accordion:
                            promo_md = gr.Markdown()
                        trait_analysis_md = gr.Markdown()
                        gallery = gr.Gallery(
                            label="Portfolio", 
                            show_label=True,       
                            columns=5,           
                            height="100%", 
                            allow_preview=True, 
                            object_fit="scale-down",     
                        )
                        with gr.Accordion("Show Feedback", open=False) as feedback_accordion:
                            feedback = gr.Markdown()
                        
                        rating = gr.Radio(
                            ["Not Relevant", "Quite Relevant", "Very Relevant"],
                            label="How relevant is this photographer?",
                            interactive=True,
                        )
                    output_slots.append({'group': group, 'promo_accordion': promo_accordion, 'promo': promo_md, 'trait_md': trait_analysis_md, 'gallery': gallery, 'feedback_accordion': feedback_accordion, 'feedback': feedback, 'rating': rating})
                
                with gr.Row():
                    submit_ratings_btn = gr.Button("Submit All Ratings", variant="primary", interactive=False)
                
                with gr.Row():
                    results_back_btn = gr.Button("⬅ Back to Personality Quiz")
                    restart_btn = gr.Button("Start Over")

                notification_box = gr.Textbox(label="Status", visible=False)

        gr.Column(scale=1) 

    # --- States ---
    facet_index_state = gr.State()
    chosen_choice_state = gr.State()
    previous_image_state = gr.State()
    closest_choice_state = gr.State()
    current_images_state = gr.State()
    history_state = gr.State()
    pending_index_state = gr.State()
    seen_ids_state = gr.State()
    candidate_photographers_state = gr.State()
    chosen_query_state = gr.State() 
    session_id_state = gr.State()
    session_db_id_state = gr.State()
    photographer_id_states = [gr.State() for _ in range(10)]

    # --- Event Wiring ---

    state_outputs = [
        facet_index_state, chosen_choice_state, previous_image_state, closest_choice_state,
        current_images_state, history_state, pending_index_state, seen_ids_state, candidate_photographers_state,
        chosen_query_state
    ]
    
    page_visibility_outputs = [
        genre_group, visual_search_group, personality_group, results_group
    ]

    visual_search_ui_outputs = [
        step_md, status_md, facet_gallery, similar_gallery
    ]
    
    personality_ui_outputs = question_components

    result_ui_outputs = [output_summary]
    for slot in output_slots:
        result_ui_outputs.extend([slot['group'], slot['promo_accordion'], slot['promo'], slot['trait_md'], slot['gallery'], slot['feedback_accordion'], slot['feedback'], slot['rating']])
    
    # --- Page Navigation Functions ---

    def show_start_loading():
        return {
            loading_md: gr.update(visible=True),
            start_btn: gr.update(interactive=False, value="⏳ Loading...")
        }

    def start_visual_search(genre_selection, session_id):
        """Hides genre page, shows visual search page, and initializes the visual flow."""
        (
            facet_index, chosen_choice, previous_image, closest_choice, images, history, 
            pending_index, seen_ids, candidates, step_text, status_text, 
            facet_gallery_update, similar_gallery_update, _
        ) = init_flow(genre_selection, session_id)
        
        page_visibility = [
            gr.update(visible=False), 
            gr.update(visible=True),  
            gr.update(visible=False), 
            gr.update(visible=False)  
        ]
        
        states = [
            facet_index, chosen_choice, previous_image, closest_choice, images, 
            history, pending_index, seen_ids, candidates, "" 
        ]
        
        visual_ui = [step_text, status_text, facet_gallery_update, similar_gallery_update]

        return page_visibility + states + visual_ui

    def advance_to_personality(
        facet_index, chosen_choice, previous_image, closest_choice, final_images, 
        history, pending_index, seen_ids, candidate_list, step_text, status_text, 
        facet_gallery_update, similar_gallery_update
    ):
        """Hides visual search page and shows personality page."""
        page_visibility = [
            gr.update(visible=False), 
            gr.update(visible=False), 
            gr.update(visible=True),  
            gr.update(visible=False)  
        ]
        states = [
            facet_index, chosen_choice, previous_image, closest_choice, final_images, 
            history, pending_index, seen_ids, candidate_list
        ]
        visual_ui = [step_text, status_text, facet_gallery_update, similar_gallery_update]
        return page_visibility + states + visual_ui

    def show_results(genre, chosen_choice, candidate_ids, final_image_path, query_semantic, session_id, *answers):
        """Hides personality page, shows results page, and populates results."""
        
        result_updates = find_photographers_combined(genre, chosen_choice, candidate_ids, final_image_path, query_semantic, session_id, *answers)

        page_visibility = [
            gr.update(visible=False), 
            gr.update(visible=False), 
            gr.update(visible=False), 
            gr.update(visible=True)   
        ]
        error_update = gr.update(value="", visible=False)
        
        summary_update = result_updates[0]
        photog_ui_updates = result_updates[1:1+8*10] # 8 components per photographer
        photog_id_updates = result_updates[1+8*10:]
        
        return page_visibility + [error_update] + [summary_update] + photog_ui_updates + photog_id_updates
    
    def go_back_to_personality():
        """Hides the results page and shows the personality quiz page, clearing old results."""
        page_visibility = [
            gr.update(visible=False), 
            gr.update(visible=False), 
            gr.update(visible=True),  
            gr.update(visible=False), 
        ]

        error_update = gr.update(value="", visible=False)

        clear_results_updates = [gr.update(value="")] 
        for _ in range(10):
            clear_results_updates.extend([
                gr.update(visible=False),
                gr.update(),
                gr.update(value=""),
                gr.update(value=""),
                gr.update(value=[]),
                gr.update(),
                gr.update(value=""),
                gr.update(value=None) # for rating radio
            ])
        
        # Clear the photographer ID states by returning a list of empty strings
        clear_photog_ids = [""] * 10
        
        return page_visibility + [error_update] + clear_results_updates + clear_photog_ids

    def go_back_to_visual(genre, history, status_text, *current_states):
        """Hides personality page and goes back to the last step of visual search."""
        if not history:
            initial_flow_outputs = init_flow("All", session_id_state.value) 
            initial_states = list(initial_flow_outputs[:9])
            initial_states.append("") 
            initial_visual_ui = list(initial_flow_outputs[9:13])
            page_vis = [gr.update(visible=True), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)]
            return page_vis + initial_states + initial_visual_ui


        page_visibility = [
            gr.update(visible=False), 
            gr.update(visible=True),  
            gr.update(visible=False), 
            gr.update(visible=False), 
        ]
        
        (facet_index, chosen_choice, previous_image, closest_choice, images, 
         hist, pending, seen, candidates, chosen_query) = current_states
        
        states = list(current_states)
        
        step_text = "**Visual Search Complete! Now, let's find your personality match.**"
        status_text = (status_text or "") + "\n\n⬅ Back to Visual Search"
        
        # Compile a set of all images the user explicitly chose to not exclude them
        chosen_image_paths = set()
        if previous_image:
            chosen_image_paths.add(extract_image_path(previous_image))
        if hist:
            for past_step in hist:
                past_image = past_step[2]  # previous_image_state is at index 2
                if past_image:
                    chosen_image_paths.add(extract_image_path(past_image))

        # Convert paths to IDs
        chosen_image_ids = {path_to_image_id.get(p) for p in chosen_image_paths}
        chosen_image_ids = {i for i in chosen_image_ids if i is not None}

        # Exclude only the images that were displayed but NOT chosen
        ids_to_exclude = seen - chosen_image_ids
        
        similar_images = get_similar_images(previous_image, chosen_query, genre, seen_ids=ids_to_exclude)
        
        visual_ui = [
            step_text, status_text, gr.update(value=images), gr.update(value=similar_images, visible=True)
        ]
        
        return page_visibility + states + visual_ui

    # --- Event Wiring ---
    
    start_btn.click(
        fn=show_start_loading,
        outputs=[loading_md, start_btn]
    ).then(
        fn=start_visual_search,
        inputs=[genre, session_id_state],
        outputs=page_visibility_outputs + state_outputs + visual_search_ui_outputs
    )

    # genre.change(
    #     fn=start_visual_search,
    #     inputs=[genre],
    #     outputs=page_visibility_outputs + state_outputs + visual_search_ui_outputs
    # )

    facet_gallery.select(
        fn=on_tile_select,
        inputs=[current_images_state, pending_index_state],
        outputs=[pending_index_state],
    )

    def next_btn_wrapper(
        pending_index, current_images, facet_index, chosen_choice, previous_image, 
        closest_choice, history, seen_ids, genre_selection, status_text, session_id
    ):
        outputs = advance_step(
            pending_index, current_images, facet_index, chosen_choice, previous_image,
            closest_choice, history, seen_ids, genre_selection, status_text, session_id
        )

        (
            new_facet_index, new_chosen_choice, new_previous_image, new_closest_choice, 
            new_images, new_history, new_pending_index, new_seen_ids, new_candidates,
            new_detailed_query, new_step_text, new_status_text, new_facet_gallery_update, 
            new_similar_gallery_update, show_personality
        ) = outputs

        states = [
            new_facet_index, new_chosen_choice, new_previous_image, new_closest_choice,
            new_images, new_history, new_pending_index, new_seen_ids, new_candidates,
            new_detailed_query
        ]
        visual_ui = [new_step_text, new_status_text, new_facet_gallery_update, new_similar_gallery_update]

        if show_personality:
            page_visibility = [gr.update(visible=False), gr.update(visible=False), gr.update(visible=True), gr.update(visible=False)]
        else:
            page_visibility = [gr.update(visible=False), gr.update(visible=True), gr.update(visible=False), gr.update(visible=False)]
        
        return page_visibility + states + visual_ui

    next_btn.click(
        fn=next_btn_wrapper,
        inputs=[
            pending_index_state, current_images_state, facet_index_state, chosen_choice_state,
            previous_image_state, closest_choice_state, history_state, seen_ids_state, genre, status_md,
            session_id_state
        ],
        outputs=page_visibility_outputs + state_outputs + visual_search_ui_outputs
    )

    refresh_btn.click(
        fn=refresh_images,
        inputs=[facet_index_state, genre, seen_ids_state, chosen_choice_state, history_state],
        outputs=[current_images_state, seen_ids_state, facet_gallery, pending_index_state]
    )

    def visual_back_wrapper(history, status_text):
        if not history:
            page_vis = [gr.update(visible=True), gr.update(visible=False), gr.update(visible=False), gr.update(visible=False)]
            initial_states = list(init_flow("All", session_id_state.value)[:9]) 
            initial_states.append("") 
            initial_visual_ui = list(init_flow("All", session_id_state.value)[9:13])
            return page_vis + initial_states + initial_visual_ui
        
        back_outputs = on_back(history, status_text)
        (
            facet_index_prev, chosen_prev, prev_image_prev, closest_prev, 
            images_prev, new_history, pending_prev, seen_ids_prev, candidates_prev,
            query_prev, step_text, status_text_new, facet_gallery_update, 
            similar_gallery_update, _
        ) = back_outputs

        page_visibility = [
            gr.update(visible=False), gr.update(visible=True), 
            gr.update(visible=False), gr.update(visible=False)
        ]
        states = [
            facet_index_prev, chosen_prev, prev_image_prev, closest_prev, 
            images_prev, new_history, pending_prev, seen_ids_prev, candidates_prev,
            query_prev
        ]
        visual_ui = [step_text, status_text_new, facet_gallery_update, similar_gallery_update]
        
        return page_visibility + states + visual_ui

    back_btn.click(
        fn=visual_back_wrapper,
        inputs=[history_state, status_md],
        outputs=page_visibility_outputs + state_outputs + visual_search_ui_outputs
    )

    personality_back_btn.click(
        fn=go_back_to_visual,
        inputs=[genre, history_state, status_md] + state_outputs,
        outputs=page_visibility_outputs + state_outputs + visual_search_ui_outputs
    )

    submit_btn.click(
        fn=show_results,
        inputs=[genre, chosen_choice_state, candidate_photographers_state, previous_image_state, chosen_query_state, session_id_state] + question_components,
        outputs=page_visibility_outputs + [personality_error_md] + result_ui_outputs + photographer_id_states
    )
    
    results_back_btn.click(
        fn=go_back_to_personality,
        inputs=[],
        outputs=page_visibility_outputs + [personality_error_md] + result_ui_outputs + photographer_id_states
    )

    def full_restart_wrapper():
        # This wrapper is to align the outputs with what the Gradio 'outputs' list expects
        outputs = full_restart()
        
        # Ensure that the value for markdown is a string
        # full_restart returns: states (10), ui_updates(...), session_ids(2)
        # restart_flow returns for ui: 4 vis, 1 genre, 4 visual, ...
        # The 5th ui update is for step_md (index 4 of ui_updates)
        # states + ui_updates
        
        # The states go to state components, the ui updates go to ui components.
        # The list from restart_flow for ui_updates starts with 4 visibility updates, then genre, then visual search.
        # visual_search_ui_outputs = [step_md, status_md, facet_gallery, similar_gallery]
        # The updates for these start at index 5 in ui_updates list from restart_flow.
        # Let's adjust restart_flow to return strings for markdown.
        return outputs

    restart_btn.click(
        fn=full_restart_wrapper,
        inputs=[],
        outputs= state_outputs + page_visibility_outputs + [genre] + visual_search_ui_outputs + personality_ui_outputs + result_ui_outputs + photographer_id_states + [start_btn, loading_md, session_id_state, session_db_id_state]
    )

    def save_rating_and_give_feedback(rating_str, session_db_id, photographer_id):
        if not photographer_id:
            gr.Warning("Photographer ID not found for rating.")
            return

        rating_map = {"Not Relevant": 0, "Quite Relevant": 1, "Very Relevant": 2}
        rating = rating_map.get(rating_str)

        if rating is None:
            return 
        
        try:
            save_ratings(session_db_id, {photographer_id: rating})
            gr.Info(f"Rating '{rating_str}' for photographer {photographer_id} saved.")
        except Exception as e:
            gr.Error(f"Failed to save rating: {e}")

    # Remove the old on-change rating handlers
    # for i in range(10):
    #     output_slots[i]['rating'].change(
    #         fn=save_rating_and_give_feedback,
    #         inputs=[output_slots[i]['rating'], session_db_id_state, photographer_id_states[i]],
    #         outputs=[]
    #     )

    def submit_ratings_handler(session_id, *ids_and_ratings):
        yield "Submitting...", gr.update(value="Submitting...", interactive=False)

        if not session_id:
            gr.Warning("Session ID not found. Cannot save ratings.")
            yield "Session ID not found. Cannot save ratings.", gr.update(value="Submit All Ratings", interactive=True)
            return

        p_ids = ids_and_ratings[:10]
        ratings = ids_and_ratings[10:]

        rating_map = {"Not Relevant": 0, "Quite Relevant": 1, "Very Relevant": 2}
        
        ratings_to_save = {}
        for i, p_id in enumerate(p_ids):
            if p_id and ratings[i] is not None:
                # Ensure no duplicate photographer_id for the session
                if p_id not in ratings_to_save:
                    rating_val = rating_map.get(ratings[i])
                    if rating_val is not None:
                        ratings_to_save[p_id] = rating_val

        if not ratings_to_save:
            gr.Info("No new ratings to submit.")
            yield "No new ratings to submit.", gr.update(value="Submit All Ratings", interactive=True)
            return

        try:
            save_ratings(session_id, ratings_to_save)
            gr.Info("All ratings have been successfully submitted.")
            yield "All ratings have been successfully submitted.", gr.update(value="Submit All Ratings", interactive=False)
        except Exception as e:
            gr.Error(f"An error occurred while submitting ratings: {e}")
            yield f"An error occurred while submitting ratings: {e}", gr.update(value="Submit All Ratings", interactive=True)

    def check_all_rated_and_update_button(*ids_and_ratings):
        p_ids = ids_and_ratings[:10]
        ratings = ids_and_ratings[10:]

        active_photographers = [p_id for p_id in p_ids if p_id]
        num_active = len(active_photographers)

        if num_active == 0:
            return gr.update(interactive=False)

        num_rated = sum(1 for i, r in enumerate(ratings) if r is not None and p_ids[i] in active_photographers)

        if num_active > 0 and num_active == num_rated:
            return gr.update(interactive=True)
        else:
            return gr.update(interactive=False)

    all_rating_components = [slot['rating'] for slot in output_slots]

    for rating_component in all_rating_components:
        rating_component.change(
            fn=check_all_rated_and_update_button,
            inputs=photographer_id_states + all_rating_components,
            outputs=[submit_ratings_btn]
        )
    
    submit_ratings_btn.click(
        fn=submit_ratings_handler,
        inputs=[session_id_state] + photographer_id_states + all_rating_components,
        outputs=[notification_box, submit_ratings_btn]
    )

    js_string = """
        function() {
            const observer = new MutationObserver((mutations_list, observer) => {
                const btn = document.getElementById('submit_personality_btn');
                if (btn) {
                    btn.addEventListener('click', () => {
                        setTimeout(() => {
                            btn.innerText = 'Finding Matches...';
                            btn.disabled = true;
                        }, 0);
                    });
                    observer.disconnect(); 
                }
            });
            observer.observe(document.body, { childList: true, subtree: true });
        }
        """
    demo.load(fn=None, js=js_string)

    def on_app_load():
        session_id, session_db_id = create_session()
        return session_id, session_db_id

    demo.load(on_app_load, outputs=[session_id_state, session_db_id_state])

if __name__ == "__main__":
    demo.queue()
    demo.launch(
        server_name="192.168.100.141",
        allowed_paths=["/mnt/md0/data/sonanh/fotowa_images/"],
        share=False
    )