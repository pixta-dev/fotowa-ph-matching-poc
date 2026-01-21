import os
import sys
import torch
import pandas as pd
from PIL import Image
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

# --- Configuration ---
ROOT_PATH = "/mnt/md0/data/sonanh/fotowa_images"
CSV_FILE_PATH = "/home/sonanhbui/projects/photographer-matching-poc/data/portfolios_with_s3_path.csv"
DEVICE = "cuda:0"
SAVE_INTERVAL = 1000  # Save progress every N images
BATCH_SIZE = 64
NUM_WORKERS = 8

# --- Robust Path Setup ---
# This makes the script runnable from any directory by constructing absolute paths
WEIGHTS_FILE = "/home/sonanhbui/projects/photographer-matching-poc/model/dinov3_vith16plus_pretrain_lvd1689m.pth"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
OUTPUT_FILE = os.path.join(PROJECT_ROOT, "src", f"image_features_dinov3_{WEIGHTS_FILE.split('/')[-1].split('.')[0]}.npz")
DINOV3_REPO_PATH = os.path.join(PROJECT_ROOT, "repos", "dinov3")

# Add the cloned DinoV3 repository to Python's path
# We use insert(0, ...) to make sure it's checked first
sys.path.insert(0, DINOV3_REPO_PATH)

# Now we can import the correct function from the cloned repo
from dinov3.data.transforms import make_classification_eval_transform  # noqa: E402


class ImageDataset(Dataset):
    """Custom PyTorch Dataset for loading and transforming images."""
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        image_id, image_path = self.records[idx]
        try:
            with Image.open(image_path) as img:
                image = img.convert("RGB")
            transformed_image = self.transform(image)
            return image_id, transformed_image
        except Exception:
            # Return None for images that fail to load.
            # The custom collate function will filter these out.
            return None


class DinoV3Encoder:
    """A wrapper class to encode images using a local DinoV3 model via torch.hub."""
    def __init__(self, repo_path: str, weights_path: str, device: str):
        self.device = torch.device(device)
        
        # Automatically detect model architecture from weights filename
        weights_filename = os.path.basename(weights_path).lower()
        if 'vitb16' in weights_filename:
            model_name = 'dinov3_vitb16'
        elif 'vitl16' in weights_filename:
            model_name = 'dinov3_vitl16'
        elif 'vith16plus' in weights_filename:
            model_name = 'dinov3_vith16plus'
        else:
            raise ValueError(f"Could not detect model type from weights filename: {weights_filename}. "
                           f"Expected 'vitb16', 'vitl16', or 'vith16plus' in filename.")
        
        print(f"Loading DinoV3 model architecture from local repo: {repo_path}")
        print(f"Detected model type: {model_name}")

        # Load the model architecture using torch.hub from the local clone
        self.model = torch.hub.load(repo_path, model_name, source='local', pretrained=False, force_reload=True)
        self.model = self.model.to(self.device)
        self.model.eval()

        print(f"Loading local weights from: {weights_path}")
        try:
            state_dict = torch.load(weights_path)
            self.model.load_state_dict(state_dict, strict=True)
            print("Weights loaded successfully.")
        except Exception as e:
            print("Error loading state dictionary. The weights file might be corrupt or incompatible.")
            raise e
        
        # Create the specific preprocessing pipeline using the official helper function
        self.transform = make_classification_eval_transform()

    @torch.inference_mode()
    def encode_image(self, image: Image.Image) -> np.ndarray:
        """Encodes a single PIL image and returns a numpy array."""
        # The transform pipeline now handles everything: resizing, cropping, tensor conversion, and normalization
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Get the feature embedding. For Dino models, the class token (at index 0)
        # is the global image representation.
        features = self.model(img_tensor)
        
        return features.squeeze().cpu().numpy()

    @torch.inference_mode()
    def encode_batch(self, image_batch: torch.Tensor) -> np.ndarray:
        """Encodes a batch of image tensors and returns a numpy array."""
        image_batch = image_batch.to(self.device)
        features = self.model(image_batch)
        return features.cpu().numpy()


def get_all_images(csv_file_path: str):
    """Loads image paths from the CSV file."""
    df = pd.read_csv(csv_file_path)
    df["image_path"] = df["image_path"].apply(lambda x: os.path.join(ROOT_PATH, x))
    return df[["id", "image_path"]].to_records(index=False)

def save_features(output_path, ids, features):
    """Saves features and IDs to a compressed NPZ file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez_compressed(
        output_path, 
        ids=np.array(ids), 
        features=np.array(features, dtype=np.float32)
    )

if __name__ == "__main__":
    if not os.path.exists(WEIGHTS_FILE):
        print(f"FATAL: Weights file not found at {WEIGHTS_FILE}")
        sys.exit(1)

    all_images = get_all_images(CSV_FILE_PATH)
    image_ids = []
    feature_list = []
    processed_ids = set()

    # --- Resume from previously saved file ---
    if os.path.exists(OUTPUT_FILE):
        print(f"Found existing features file: {OUTPUT_FILE}. Resuming...")
        try:
            with np.load(OUTPUT_FILE) as data:
                if 'ids' in data and 'features' in data:
                    image_ids = data['ids'].tolist()
                    feature_list = data['features'].tolist()
                    processed_ids = set(image_ids)
                    print(f"Resuming with {len(processed_ids)} images already processed.")
                else:
                    print(f"Warning: {OUTPUT_FILE} is missing 'ids' or 'features' keys. Starting fresh.")
        except Exception as e:
            print(f"Warning: Could not load {OUTPUT_FILE} ({e}). Starting fresh.")
    
    # Filter out images that have already been processed
    unprocessed_images = [
        (img_id, path) for img_id, path in all_images if img_id not in processed_ids
    ]
    
    if not unprocessed_images:
        print("No new images to process. Exiting.")
        sys.exit(0)
    
    print(f"Found {len(unprocessed_images)} new images to process.")
    
    encoder = DinoV3Encoder(
        repo_path=DINOV3_REPO_PATH,
        weights_path=WEIGHTS_FILE,
        device=DEVICE
    )

    dataset = ImageDataset(records=unprocessed_images, transform=encoder.transform)

    def collate_fn_filter_none(batch):
        """A collate function that filters out None values from the dataset."""
        batch = [b for b in batch if b is not None]
        if not batch:
            return None, None
        return torch.utils.data.default_collate(batch)

    data_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        collate_fn=collate_fn_filter_none,
        prefetch_factor=2
    )

    newly_processed_since_save = 0
    pbar = tqdm(data_loader, desc="Encoding Image Batches with DinoV3")

    for batch in pbar:
        if batch is None or batch[0] is None:
            continue  # Skip batches where all images failed to load

        batch_ids, image_batch = batch
        
        batch_features = encoder.encode_batch(image_batch)
        
        image_ids.extend(batch_ids)
        feature_list.extend(list(batch_features))
        newly_processed_since_save += len(batch_ids)

        if newly_processed_since_save >= SAVE_INTERVAL:
            pbar.set_postfix_str("Saving progress...")
            save_features(OUTPUT_FILE, image_ids, feature_list)
            newly_processed_since_save = 0
            pbar.set_postfix_str(f"Saved {len(image_ids)} total features.")


    # --- Final Save ---
    print("\nEncoding complete.")
    print(f"Total number of image features: {len(feature_list)}")
    if feature_list:
        print(f"Feature dimension: {feature_list[0].shape[0]}")
    
    print(f"Saving final features to {OUTPUT_FILE}...")
    save_features(OUTPUT_FILE, image_ids, feature_list)
    print("Image features and IDs saved successfully.")