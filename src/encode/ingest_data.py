import argparse
import numpy as np
import pandas as pd
from pymilvus import utility
from tqdm import tqdm

from src.utils.milvus import MilvusSearch

COLLECTION_NAME = "fotowa_ph_images_clip"

def main(npz_file_path, recreate):
    # Connect to Milvus
    milvus_search = MilvusSearch()

    # Recreate collection if flag is set
    if recreate and utility.has_collection(COLLECTION_NAME):
        print(f"Recreating collection: '{COLLECTION_NAME}'...")
        utility.drop_collection(COLLECTION_NAME)

    # Load data
    print(f"Loading data from {npz_file_path}...")
    data = np.load(npz_file_path)
    
    # Load portfolio and genre data
    print("Loading portfolio and genre data...")
    portfolios_df = pd.read_csv("data/portfolios_filled_llm_genres.csv")
    genres_df = pd.read_csv("data/genres.csv")
    
    # Create mappings
    genre_id_to_slug = genres_df.set_index('id')['slug'].to_dict()
    image_id_to_genre_slug = portfolios_df.set_index('id')['genre_id'].map(genre_id_to_slug).fillna('unknown').to_dict()
    
    # --- Inspect the data ---
    print("Keys in the NPZ file:", list(data.keys()))
    
    # Assuming keys are 'features' and 'image_paths' based on common practice
    # Adjust these if the inspection reveals different keys.
    try:
        features = data['features']
        ids = data['ids']
    except KeyError:
        print("Error: Expected keys 'features' and 'ids' not found in the NPZ file.")
        print(f"Available keys are: {list(data.keys())}")
        return

    if features.shape[0] != len(ids):
        print(f"Error: Mismatch between number of features ({features.shape[0]}) and ids ({len(ids)}).")
        return
        
    embedding_dim = features.shape[1]

    # Create collection and index
    collection = milvus_search.create_collection(COLLECTION_NAME, embedding_dim)
    milvus_search.create_index(collection)

    print(f"Embedding dimension: {embedding_dim}")



    # Insert data in batches
    print(f"Inserting {len(ids)} vectors in batches of {milvus_search.BATCH_SIZE}...")
    for i in tqdm(range(0, len(ids), milvus_search.BATCH_SIZE)):
        batch_ids = list(ids[i:i+milvus_search.BATCH_SIZE])
        batch_vectors = features[i:i+milvus_search.BATCH_SIZE].tolist()
        batch_genres = [image_id_to_genre_slug.get(img_id, "unknown") for img_id in batch_ids]

        # Milvus expects a list of lists/entities
        entities = [
            batch_ids,
            batch_genres,
            batch_vectors
        ]
        
        collection.insert(entities)
    
    # Flush data to make it searchable
    collection.flush()
    print("Data flushed to Milvus.")

    # Load collection into memory for searching
    collection.load()
    print("Collection loaded into memory.")
    
    print(f"Total entities in collection: {collection.num_entities}")
    print("Data ingestion complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest image features into Milvus.")
    parser.add_argument("npz_file", help="Path to the .npz file containing image features and ids.")
    parser.add_argument("--recreate", action="store_true", help="Recreate the collection if it already exists.")
    args = parser.parse_args()
    
    main(args.npz_file, args.recreate)
