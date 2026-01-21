import json

# --- Data Loading ---

def load_data():
    """Loads photographer tags and feedback from JSON files."""
    try:
        with open("data/photographer_personality_tags_with_inferred.json", "r") as f:
            photographer_data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        photographer_data = []

    try:
        with open("data/feedback_per_photographer.json", "r") as f:
            photographer_feedback = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        photographer_feedback = {}
        
    return photographer_data, photographer_feedback

# --- Configuration ---

def get_config():
    """Returns the questions and tag mapping configuration."""
    tag_mapping = {
        "q1": {"Agree": ["sociable"], "Disagree": ["energetic", "quiet_observer"]},
        "q2": {"Agree": ["punctual"], "Disagree": ["relaxed"]},
        "q3": {"Agree": ["energetic"], "Disagree": ["calm", "quiet_observer"]},
        "q4": {"Agree": ["flexible", "adaptable"], "Disagree": ["careful", "meticulous"]},
        "q5": {"Agree": ["good_with_kids"], "Disagree": ["quiet_observer"]},
        "q6": {"Agree": ["communicative", "friendly_atmosphere"], "Disagree": ["quiet_observer"]},
        "q7": {"Agree": ["listens_to_requests"], "Disagree": ["takes_lead"]},
        "q8": {"Agree": ["flexible"], "Disagree": ["sticks_to_plan"]},
        "q9": {"Agree": ["multi-talented"], "Disagree": ["focused_expert"]},
    }

    questions = [
        ("q1", "I am comfortable starting a conversation, even with someone I've just met."),
        ("q2", "I often find myself arriving early for appointments."),
        ("q3", "When I'm having fun, I clearly show it through my expressions and words."),
        ("q4", "If unexpected trouble occurs, I'm the type to laugh it off."),
        ("q5", "I want to leave it entirely to the professional to get my children to smile."),
        ("q6", "During the photoshoot, I would like the photographer to talk to me a lot."),
        ("q7", "I want to clearly communicate my specific requests and preferences."),
        ("q8", "I welcome small, unplanned suggestions from the photographer."),
        ("q9", "I enjoy looking for new hobbies in my daily life."),
    ]
    
    return questions, tag_mapping

# --- Core Logic ---

def calculate_scores(desired_tags, photographer_data):
    """
    Scores photographers based on Jaccard similarity between desired tags and their own.
    """
    if not desired_tags or not photographer_data:
        return []

    scores = {
        p["photographer_id"]: len(desired_tags.intersection(p["tags"])) / len(desired_tags.union(p["tags"]))
        if len(desired_tags.union(p["tags"])) > 0 else 0
        for p in photographer_data
    }
    
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


if __name__ == "__main__":
    from itertools import product
    from tqdm import tqdm
    
    photographer_data, _ = load_data()
    questions, tag_mapping = get_config()
    
    all_photographers = {p['photographer_id'] for p in photographer_data}
    
    # Generate all possible answer combinations
    answer_options = [1, 2, 3, 4, 5]
    all_answer_combinations = list(product(answer_options, repeat=len(questions)))
    
    # --- Recall Calculation ---
    covered_photographers = set()
    
    print("Calculating recall...")
    for answers in tqdm(all_answer_combinations):
        desired_tags = set()
        for i, answer in enumerate(answers):
            question_key = questions[i][0]
            
            answer_str = ""
            if answer >= 4: # Agree or Strongly Agree
                answer_str = "Agree"
            elif answer <= 2: # Disagree or Strongly Disagree
                answer_str = "Disagree"

            if answer_str:
                tags = tag_mapping[question_key].get(answer_str, [])
                desired_tags.update(tags)
            
        # Find photographers who have at least one of the desired tags
        for p in photographer_data:
            if desired_tags.intersection(p['tags']):
                covered_photographers.add(p['photographer_id'])

    recall = len(covered_photographers) / len(all_photographers) if all_photographers else 0
    
    print(f"\n--- Test Results ---")
    print(f"Total Photographers: {len(all_photographers)}")
    print(f"Covered Photographers: {len(covered_photographers)}")
    print(f"Recall: {recall:.2%}")
    
    uncovered = all_photographers - covered_photographers
    if uncovered:
        print(f"\nUncovered Photographer IDs ({len(uncovered)}):")
        print(", ".join(map(str, sorted(list(uncovered)))))
    
