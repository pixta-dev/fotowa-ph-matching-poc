import json
import pandas as pd
import os
import sys
from collections import defaultdict, Counter
from typing import List, Dict, Set, Tuple

# Add src to path to allow imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

# from src.personality.create_tags import PREDEFINED_TAGS

def load_genre_map(genres_path: str) -> Dict[int, str]:
    """Loads genre CSV and returns a map of id -> slug."""
    df = pd.read_csv(genres_path)
    # Filter out genres that might not be useful if needed, but for now keep all
    return df.set_index('id')['slug'].to_dict()

def load_photographer_genres(portfolios_path: str, genre_map: Dict[int, str]) -> Dict[str, Set[str]]:
    """
    Loads portfolios CSV and returns a map of photographer_id -> set of genre slugs.
    """
    df = pd.read_csv(portfolios_path)
    
    # Ensure photographer_id is string to match JSON data
    df['photographer_id'] = df['photographer_id'].astype(str)
    
    # Drop rows with missing genre_id
    df = df.dropna(subset=['genre_id'])
    
    # Convert genre_id to int
    df['genre_id'] = df['genre_id'].astype(int)
    
    photographer_genres = defaultdict(set)
    
    for _, row in df.iterrows():
        p_id = row['photographer_id']
        g_id = row['genre_id']
        if g_id in genre_map:
            photographer_genres[p_id].add(genre_map[g_id])
            
    return photographer_genres

def load_existing_tags(tags_path: str) -> Dict[str, List[str]]:
    """Loads existing tags from JSON."""
    if not os.path.exists(tags_path):
        return {}
    
    with open(tags_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    return {item['photographer_id']: item['tags'] for item in data}

def calculate_tag_lift(
    photographer_genres: Dict[str, Set[str]], 
    existing_tags: Dict[str, List[str]]
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
    """
    Calculates Lift(tag, genre) = P(tag | genre) / P(tag).
    Returns:
        - lift_scores: {genre: {tag: lift_score}}
        - global_probs: {tag: probability} (for reference)c
    """
    genre_tag_counts = defaultdict(Counter)
    genre_counts = Counter()
    global_tag_counts = Counter()
    total_photographers = 0
    
    # Only consider photographers who have both genres and existing tags (feedback)
    common_ids = set(photographer_genres.keys()) & set(existing_tags.keys())
    
    print(f"Training on {len(common_ids)} photographers with both genres and feedback.")
    
    for p_id in common_ids:
        genres = photographer_genres[p_id]
        tags = existing_tags[p_id]
        
        total_photographers += 1
        for tag in tags:
            global_tag_counts[tag] += 1
            
        for genre in genres:
            genre_counts[genre] += 1
            for tag in tags:
                genre_tag_counts[genre][tag] += 1
                
    # Calculate global probabilities P(tag)
    # Note: P(tag) is the probability that a random photographer has this tag
    global_probs = {tag: count / total_photographers for tag, count in global_tag_counts.items()}
    
    lift_scores = defaultdict(dict)
    
    for genre, genre_total in genre_counts.items():
        for tag, count in genre_tag_counts[genre].items():
            # P(tag | genre)
            prob_tag_given_genre = count / genre_total
            
            # Lift = P(tag | genre) / P(tag)
            # Avoid division by zero if global_probs is somehow 0 (shouldn't happen here)
            if global_probs.get(tag, 0) > 0:
                lift = prob_tag_given_genre / global_probs[tag]
                lift_scores[genre][tag] = lift
            else:
                lift_scores[genre][tag] = 0
            
    return lift_scores, global_probs

def infer_tags(
    photographer_genres: Dict[str, Set[str]], 
    existing_tags: Dict[str, List[str]],
    lift_scores: Dict[str, Dict[str, float]],
    top_n: int = 3
) -> List[Dict]:
    """
    Infers tags for photographers without existing tags using Lift scores.
    """
    all_ids = set(photographer_genres.keys())
    existing_ids = set(existing_tags.keys())
    missing_ids = all_ids - existing_ids
    
    print(f"Inferring tags for {len(missing_ids)} photographers without feedback.")
    
    new_data = []
    
    for p_id in missing_ids:
        genres = photographer_genres[p_id]
        if not genres:
            continue
            
        # Calculate score for each tag based on genres
        tag_scores = defaultdict(float)
        valid_genres_count = 0
        
        for genre in genres:
            if genre in lift_scores:
                valid_genres_count += 1
                for tag, lift in lift_scores[genre].items():
                    tag_scores[tag] += lift
        
        if valid_genres_count == 0:
            continue
            
        # Average the scores
        for tag in tag_scores:
            tag_scores[tag] /= valid_genres_count
            
        # Sort by score and take top N
        sorted_tags = sorted(tag_scores.items(), key=lambda x: x[1], reverse=True)
        top_tags = [tag for tag, score in sorted_tags[:top_n]]
        
        if top_tags:
            new_data.append({
                "photographer_id": p_id,
                "tags": top_tags,
                "inferred": True # Mark as inferred for clarity
            })
            
    return new_data

def main():
    genres_path = "data/genres.csv"
    portfolios_path = "data/portfolios_filled_llm_genres.csv"
    tags_path = "data/photographer_personality_tags.json"
    output_path = "data/photographer_personality_tags_with_inferred.json" # Save to new file first
    
    print("Loading data...")
    genre_map = load_genre_map(genres_path)
    photographer_genres = load_photographer_genres(portfolios_path, genre_map)
    existing_tags_map = load_existing_tags(tags_path)
    
    # Convert map back to list for saving later
    existing_data_list = [
        {"photographer_id": pid, "tags": tags} 
        for pid, tags in existing_tags_map.items()
    ]
    
    print("Calculating Lift scores...")
    lift_scores, global_probs = calculate_tag_lift(photographer_genres, existing_tags_map)
    
    # Print some insights
    print("\nTop correlations (Genre -> Tag by Lift):")
    for genre, scores in lift_scores.items():
        if not scores:
            continue
        top_tag = max(scores.items(), key=lambda x: x[1])
        print(f"  {genre}: {top_tag[0]} (Lift: {top_tag[1]:.2f})")
    print("")

    print("Inferring new tags...")
    new_tags_data = infer_tags(photographer_genres, existing_tags_map, lift_scores)
    
    # Combine and save
    combined_data = existing_data_list + new_tags_data
    
    # Remove duplicates if any (though logic should prevent it)
    final_map = {item['photographer_id']: item for item in combined_data}
    final_list = list(final_map.values())
    
    print(f"Saving {len(final_list)} photographers to {output_path}...")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final_list, f, ensure_ascii=False, indent=4)
        
    print("Done!")

if __name__ == "__main__":
    main()
