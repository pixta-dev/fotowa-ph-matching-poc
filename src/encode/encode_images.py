import os

import pandas as pd
from PIL import Image
import numpy as np
from tqdm import tqdm

from utils.clip import CLIP

root_path = "/mnt/md0/data/sonanh/fotowa_images"
csv_file_path = "/home/sonanhbui/projects/photographer-matching-poc/data/portfolios_with_s3_path.csv"

def get_all_images(csv_file_path):
    df = pd.read_csv(csv_file_path)

    # Append with root path
    df["image_path"] = df["image_path"].apply(lambda x: os.path.join(root_path, x))
    return df[["id", "image_path"]].to_records(index=False)


if __name__ == "__main__":
    images = get_all_images(csv_file_path)
    image_ids = []
    feature_list = []
    clip = CLIP()  # Initialize clip once
    for image_id, image_path in tqdm(images):
        try:
            image = Image.open(image_path).convert("RGB")
        except FileNotFoundError:
            print(f"Image not found, skipping: {image_path}")
            continue
        except Exception as e:
            print(f"Error processing image {image_path}: {e}")
            continue

        image_feature = clip.encode_image(image)
        image_ids.append(image_id)
        feature_list.append(image_feature)

    # Convert lists to numpy arrays
    image_ids = np.array(image_ids)
    feature_array = np.array(feature_list)

    print(f"Number of image features: {len(feature_array)}")
    # Save both arrays into a single compressed .npz file
    np.savez_compressed(
        "image_features_clip_dfn5b.npz", ids=image_ids, features=feature_array
    )
    print("Image features and IDs saved to image_features.npz")