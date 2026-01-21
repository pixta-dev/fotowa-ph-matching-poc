import gradio as gr
import pandas as pd
import numpy as np
import random
from collections import defaultdict
from typing import Optional, List, Dict, Any, Tuple, Set
from PIL import Image
from io import BytesIO

from src.utils.milvus import MilvusSearch

# =========================
# CONFIG & CONSTANTS
# =========================

MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"
COLLECTION_NAME = "fotowa_ph_images"

FACETS: Dict[str, List[str]] = {
    "Color": ["Red", "Blue", "Green", "Yellow", "Purple", "Pink", "Brown", "Black", "White"],
    "Style": ["Natural", "Soft & Dreamy", "Bold & Vibrant", "Cinematic", "Minimalist"],
    "Background": ["Studio", "Urban", "Nature", "Indoor", "Outdoor"],
    "Composition": ["Close-up", "Half-body", "Full-body", "Candid", "Posed"],
}
FACET_ORDER = list(FACETS.keys())

PORTFOLIO_DATA_PATH = "data/portfolios_with_s3_path.csv"
IMAGE_PATH_PREFIX = "/mnt/md0/data/sonanh/fotowa_images/"

TOP_K_IMAGES = 1600
FINAL_TOP_K = 50  # number of final similar images
K_PER_CHOICE = 2  # how many images per choice we show in the gallery

# Track seen images to avoid duplicates
SEEN_IMAGE_IDS: Set[int] = set()

# =========================
# LOAD DATA
# =========================

print("Loading portfolio data...")
portfolio_df = pd.read_csv(PORTFOLIO_DATA_PATH)
portfolio_df["full_path"] = IMAGE_PATH_PREFIX + portfolio_df["image_path"]
image_id_to_info = portfolio_df.set_index("id")[["photographer_id", "full_path"]].to_dict("index")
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


# =========================
# MILVUS HELPERS (YOUR LOGIC)
# =========================

def top_images_for_choice(
    choice_text: str,
    genre: Optional[str],
    k: int = 40,
) -> List[Tuple[str, int]]:
    """
    Retrieve some exemplar images for this choice.
    Gets top 10 results, then randomly selects 2 from them.
    Returns a list of (full image path, image_id).
    Skips images that have already been shown (in SEEN_IMAGE_IDS).
    """
    try:
        # Get top 10 results (or more to account for filtering)
        search_k = 50  # Get enough to filter and still have options

        results = milvus_search.text_search(
            choice_text,
            top_k=search_k,
            genre=None if genre in (None, "All") else genre,
        )
        if not results or not results[0]:
            return []

        # Collect all valid candidates (first 10 from search results)
        candidates: List[Tuple[str, int]] = []
        seen_p = defaultdict(int)
        
        # Process first 10 results from search
        for hit in results[0][:10]:
            img_id = hit.id

            # Skip images not in our metadata
            if img_id not in image_id_to_info:
                continue

            # Skip images we've already shown in previous steps / facets
            if img_id in SEEN_IMAGE_IDS:
                continue

            info = image_id_to_info[img_id]
            p = info["photographer_id"]

            # Keep your per-photographer limit
            if seen_p[p] >= 2:
                continue

            seen_p[p] += 1
            candidates.append((info["full_path"], img_id))

        # Randomly select k images (or all if fewer than k)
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
    k: int = 1,
    previous_choice: Optional[str] = None,
) -> List[List[str]]:
    """
    Get images for a facet.
    If previous_choice is provided, combine it with each choice of the current facet.
    Returns gallery items: [[path, label], ...] where label = "Facet:Query".

    Ensures:
    - No duplicate images in the returned gallery
    - No images that have been shown in previous steps/facets (via SEEN_IMAGE_IDS)
    """
    global SEEN_IMAGE_IDS

    out: List[List[str]] = []
    choices = FACETS[facet]

    for choice in choices:
        if previous_choice:
            query = f"{previous_choice}, {choice}"
            label = f"{facet}:{query}"
        else:
            query = f"{choice}"
            label = f"{facet}:{choice}"

        img_items = top_images_for_choice(query, genre, k=k)

        for path, img_id in img_items:
            # Mark this image as seen globally so it won't be reused later
            SEEN_IMAGE_IDS.add(img_id)
            out.append([path, label])

    return out



def extract_image_path(image_input: Any) -> str:
    """
    Extract file path from Gradio image input.
    Handles both string paths and Gradio dict format.
    """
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


def closet_choice_of_facet_for_image(
    image_path: str,
    facet: str,
    genre: Optional[str],
    k: int = 1,
) -> Tuple[str, float]:
    """
    Get the closest choice of a facet for an image using cosine similarity
    between image embedding and text embeddings of choices.
    """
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
) -> List[List[str]]:
    """
    Get similar images for a given image using hybrid_search (combining semantic query and image).
    Returns gallery items: [[path, caption], ...].
    """
    actual_path = extract_image_path(image_path)
    image_content = Image.open(actual_path).convert("RGB")
    img_bytes = BytesIO()
    image_content.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    try:
        results = milvus_search.hybrid_search(query_semantic, img_bytes, top_k=k, genre=genre)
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


# =========================
# FLOW HELPERS
# =========================

def step_title(index: int) -> str:
    facet = FACET_ORDER[index]
    return f"Step {index+1}/{len(FACET_ORDER)} – Choose the {facet.lower()} you like."


def facet_has_images(
    facet: str,
    genre: Optional[str],
    previous_choice: Optional[str] = None,
    previous_image_path: Optional[str] = None,
) -> bool:
    """
    Check if a facet has images for at least one choice, excluding the previous image.
    This is a lightweight check that doesn't mark images as seen.
    Returns True only if there are images available beyond the previous image.
    """
    # Get the image_id of the previous image to exclude it
    previous_image_id = None
    if previous_image_path:
        actual_prev_path = extract_image_path(previous_image_path)
        previous_image_id = path_to_image_id.get(actual_prev_path)
    
    choices = FACETS[facet]
    
    for choice in choices:
        if previous_choice:
            query = f"{previous_choice}, {choice}"
        else:
            query = f"{choice}"
        
        # Get images and check if there are any that are NOT the previous image
        img_items = top_images_for_choice(query, genre, k=10)  # Get more to check
        
        # Check if there are images that are not the previous image
        for path, img_id in img_items:
            if previous_image_id is None or img_id != previous_image_id:
                return True  # Found at least one image that's not the previous one
    return False


def find_next_facet_with_images(
    start_index: int,
    genre: Optional[str],
    previous_choice: Optional[str] = None,
    previous_image_path: Optional[str] = None,
) -> Optional[int]:
    """
    Find the next facet (starting from start_index) that has images for at least one choice,
    excluding the previous image.
    Returns the facet index, or None if no facets have images.
    """
    for i in range(start_index, len(FACET_ORDER)):
        facet = FACET_ORDER[i]
        if facet_has_images(facet, genre, previous_choice, previous_image_path):
            return i
    return None


def init_flow(genre: str):
    """
    Initialize the flow: start at the first facet, no previous choice/image.
    Skips facets that have no images.
    """
    global SEEN_IMAGE_IDS
    SEEN_IMAGE_IDS = set()

    # Find the first facet that has images
    facet_index = find_next_facet_with_images(0, genre, previous_choice=None)
    
    if facet_index is None:
        # No facets have images
        status = "No images available for any facet."
        return (
            None,           # facet_index_state
            None,           # chosen_choice_state
            None,           # previous_image_state
            None,           # closest_choice_state
            [],             # current_images_state
            [],             # history_state
            None,           # pending_index_state
            "",             # step_markdown
            status,         # status_markdown
            gr.update(value=[]),  # facet_gallery
            [],             # similar_gallery
        )

    facet = FACET_ORDER[facet_index]
    chosen_choice = None
    previous_image = None
    closest_choice = None
    history: List[Any] = []  # stack of previous states
    pending_index = None     # nothing clicked yet

    images = get_images_for_a_facet(
        facet,
        genre,
        k=K_PER_CHOICE,
        previous_choice=None,
    )

    status = f"Genre: {genre or 'All'}\n\n{step_title(facet_index)}"

    return (
        facet_index,       # facet_index_state
        chosen_choice,     # chosen_choice_state
        previous_image,    # previous_image_state
        closest_choice,    # closest_choice_state
        images,            # current_images_state
        history,           # history_state
        pending_index,     # pending_index_state
        step_title(facet_index),  # step_markdown
        status,            # status_markdown
        gr.update(value=images),  # facet_gallery
        [],                # similar_gallery
    )


def on_tile_select(
    evt: gr.SelectData,
    current_images: List[List[str]],
    pending_index: Optional[int],
):
    """
    Just remember which index the user clicked.
    Does NOT advance the step.
    """
    current_images = current_images or []
    n = len(current_images)
    if evt is None or evt.index is None or evt.index < 0 or evt.index >= n:
        return pending_index

    idx = int(evt.index)
    return idx


def advance_step(
    pending_index: Optional[int],
    current_images: List[List[str]],
    facet_index: int,
    chosen_choice: Optional[str],
    previous_image: Optional[str],
    closest_choice: Optional[str],
    history: List[Any],
    genre: str,
    status_text: str,
):
    """
    Move to the next facet (or final similar search) based on the CURRENTLY SELECTED index.
    This is basically your on_image_click logic, but triggered by a 'Next' button.
    """
    current_images = current_images or []
    n = len(current_images)

    if pending_index is None or pending_index < 0 or pending_index >= n:
        # Nothing selected -> ask user to click
        status_text = (status_text or "") + "\n\nPlease choose an image before continuing."
        return (
            facet_index,
            chosen_choice,
            previous_image,
            closest_choice,
            current_images,
            history,
            pending_index,
            step_title(facet_index),
            status_text,
            gr.update(value=current_images),
            [],
        )

    clicked = current_images[pending_index]
    image_path_raw, label = clicked
    image_path = extract_image_path(image_path_raw)

    # Expect "Facet:Query"
    if not isinstance(label, str) or ":" not in label:
        status_text = (status_text or "") + "\n\nInvalid label format, please pick another image."
        return (
            facet_index,
            chosen_choice,
            previous_image,
            closest_choice,
            current_images,
            history,
            pending_index,
            step_title(facet_index),
            status_text,
            gr.update(value=current_images),
            [],
        )

    facet_name, query_part = [s.strip() for s in label.split(":", 1)]

    # Safety: facet_name should match current facet
    if facet_name != FACET_ORDER[facet_index]:
        status_text = (status_text or "") + "\n\nInternal facet mismatch, please pick another image."
        return (
            facet_index,
            chosen_choice,
            previous_image,
            closest_choice,
            current_images,
            history,
            pending_index,
            step_title(facet_index),
            status_text,
            gr.update(value=current_images),
            [],
        )

    # Push current state to history BEFORE we change it
    history = history or []
    history.append(
        (
            facet_index,
            chosen_choice,
            previous_image,
            closest_choice,
            current_images,
        )
    )

    # Update chosen_choice and previous_image following your logic
    chosen_choice = query_part
    previous_image = image_path
    log_line = f"Chosen: {label} ({image_path})"
    status_text = (status_text or "") + "\n\n" + log_line

    # Find the next facet with images (skip empty facets)
    # Exclude the previous image from the check - we only want facets with other images
    next_facet_index = find_next_facet_with_images(
        facet_index + 1,
        genre,
        previous_choice=chosen_choice,
        previous_image_path=previous_image,
    )
    
    # If no next facet has images, go to final similar images
    if next_facet_index is None:
        similar = get_similar_images(previous_image, chosen_choice, genre, k=FINAL_TOP_K)
        step_text = "**All steps complete. Here are similar images.**"
        final_images = [[image_path, label]]
        pending_index = None  # reset
        return (
            facet_index,
            chosen_choice,
            previous_image,
            closest_choice,
            final_images,
            history,
            pending_index,
            step_text,
            status_text,
            gr.update(value=final_images),
            similar,
        )

    # Otherwise, move to next facet
    next_facet = FACET_ORDER[next_facet_index]

    # Compute closest choice for the next facet (for logging / potential future use)
    closest_choice_next, similarity = closet_choice_of_facet_for_image(
        previous_image, next_facet, genre, k=1
    )
    closest_choice = closest_choice_next
    status_text += f"\nClosest to '{closest_choice}' in facet '{next_facet}' (sim={similarity:.4f})"

    # Build images for the next facet (combine with chosen_choice)
    next_images = get_images_for_a_facet(
        next_facet,
        genre,
        k=K_PER_CHOICE,
        previous_choice=chosen_choice,
    )

    # Always add the previously chosen image to the next facet's gallery
    # with the label showing which choice it belongs to
    actual_prev_path = extract_image_path(previous_image)
    if chosen_choice:
        prev_image_label = f"{next_facet}:{chosen_choice}, {closest_choice_next}"
    else:
        prev_image_label = f"{next_facet}:{closest_choice_next}"
    
    # Insert at the beginning so it's prominently displayed
    next_images.insert(0, [actual_prev_path, prev_image_label])

    step_text = step_title(next_facet_index)
    pending_index = None  # user must pick again on next facet

    return (
        next_facet_index,
        chosen_choice,
        previous_image,
        closest_choice,
        next_images,
        history,
        pending_index,
        step_text,
        status_text,
        gr.update(value=next_images),
        [],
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

    facet_index_prev, chosen_prev, prev_image_prev, closest_prev, images_prev = history.pop()
    facet_name = FACET_ORDER[facet_index_prev]
    step_text = step_title(facet_index_prev)
    status_text = (status_text or "") + f"\n\n⬅ Back to {facet_name}"

    pending_index = None  # force user to click again on this step

    return (
        facet_index_prev,
        chosen_prev,
        prev_image_prev,
        closest_prev,
        images_prev,
        history,
        pending_index,
        step_text,
        status_text,
        gr.update(value=images_prev),
        [],
    )


# =========================
# GRADIO UI
# =========================

with gr.Blocks(css="footer {display:none !important;}") as demo:
    gr.Markdown("# Portrait Style Finder — Step by Step")

    genre = gr.Dropdown(
        label="Genre",
        choices=GENRE_CHOICES,
        value="All",
    )

    step_md = gr.Markdown()
    status_md = gr.Markdown()

    facet_gallery = gr.Gallery(
        label="Choose one image, then click Next",
        columns=5,
        height="auto",
        allow_preview=False,
    )

    next_btn = gr.Button("Next ➜", variant="primary")

    similar_gallery = gr.Gallery(
        label="Similar images to final choice",
        columns=5,
        height="auto",
        allow_preview=False,
    )

    # States
    facet_index_state = gr.State()
    chosen_choice_state = gr.State()
    previous_image_state = gr.State()
    closest_choice_state = gr.State()
    current_images_state = gr.State()
    history_state = gr.State()
    pending_index_state = gr.State()

    # ---------- INIT / RESET ----------
    demo.load(
        init_flow,
        inputs=[genre],
        outputs=[
            facet_index_state,
            chosen_choice_state,
            previous_image_state,
            closest_choice_state,
            current_images_state,
            history_state,
            pending_index_state,
            step_md,
            status_md,
            facet_gallery,
            similar_gallery,
        ],
    )

    genre.change(
        init_flow,
        inputs=[genre],
        outputs=[
            facet_index_state,
            chosen_choice_state,
            previous_image_state,
            closest_choice_state,
            current_images_state,
            history_state,
            pending_index_state,
            step_md,
            status_md,
            facet_gallery,
            similar_gallery,
        ],
    )

    # ---------- TILE SELECT (JUST REMEMBER INDEX) ----------
    facet_gallery.select(
        fn=on_tile_select,
        inputs=[current_images_state, pending_index_state],
        outputs=[pending_index_state],
    )

    # ---------- NEXT BUTTON (ADVANCE STEP) ----------

    next_btn.click(
        fn=advance_step,
        inputs=[
            pending_index_state,
            current_images_state,
            facet_index_state,
            chosen_choice_state,
            previous_image_state,
            closest_choice_state,
            history_state,
            genre,
            status_md,
        ],
        outputs=[
            facet_index_state,
            chosen_choice_state,
            previous_image_state,
            closest_choice_state,
            current_images_state,
            history_state,
            pending_index_state,
            step_md,
            status_md,
            facet_gallery,
            similar_gallery,
        ],
    )

    # ---------- BACK BUTTON ----------
    back_btn = gr.Button("⬅ Back")

    def back_wrapper(
        history,
        facet_index,
        chosen_choice,
        previous_image,
        closest_choice,
        current_images,
        pending_index,
        status_text,
    ):
        result = on_back(history, status_text)
        if result is None:
            # No history; keep current state, just clear pending_index
            step_text = step_title(facet_index) if facet_index is not None else ""
            pending_index = None
            return (
                facet_index,
                chosen_choice,
                previous_image,
                closest_choice,
                current_images,
                history,
                pending_index,
                step_text,
                status_text,
                gr.update(value=current_images),
                [],
            )
        return result

    back_btn.click(
        fn=back_wrapper,
        inputs=[
            history_state,
            facet_index_state,
            chosen_choice_state,
            previous_image_state,
            closest_choice_state,
            current_images_state,
            pending_index_state,
            status_md,
        ],
        outputs=[
            facet_index_state,
            chosen_choice_state,
            previous_image_state,
            closest_choice_state,
            current_images_state,
            history_state,
            pending_index_state,
            step_md,
            status_md,
            facet_gallery,
            similar_gallery,
        ],
    )

if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="192.168.100.141")
