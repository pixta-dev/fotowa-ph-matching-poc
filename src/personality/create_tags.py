import json
import os
from typing import Dict, List
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
import time
from tqdm import tqdm
import pandas as pd

# Add src to path to allow imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.utils.llm import VertexAIGemini


PREDEFINED_TAGS = [
    "sociable", "energetic", "quiet_observer", "punctual",
    "relaxed", "calm", "flexible", "adaptable", "careful",
    "meticulous", "good_with_kids", "communicative",
    "friendly_atmosphere", "listens_to_requests",
    "takes_lead", "sticks_to_plan", "multi-talented",
    "focused_expert"
]

PROMPT_TEMPLATE = """You are an expert tagger. Your task is to analyze feedback for a photographer and select the most relevant personality and skill tags from a predefined list.
The output should be a JSON object with a key "tags" containing a list of strings.

**Predefined Tags:**
{tags}

**Photographer Feedbacks:**
\"\"\"
{feedback_text}
\"\"\"

Based on the feedback, select the tags that best describe the photographer. Provide the output in JSON format as specified.
At least 2 tags should be selected.
"""

# Pricing for gemini-2.5-flash per 1 million tokens
PRICE_PER_MILLION_INPUT_TOKENS = 0.30
PRICE_PER_MILLION_OUTPUT_TOKENS = 2.50


def get_tags_for_photographer(llm: VertexAIGemini, photographer_id: str, feedbacks: List[str]) -> Dict:
    """
    Gets personality tags for a photographer by processing each feedback individually
    and aggregating the results.
    """
    try:
        photographer_tags = []
        feedback_results = []
        total_duration = 0
        total_input_tokens = 0
        total_output_tokens = 0

        for feedback in feedbacks:
            result = get_tags_for_a_feedback(llm, feedback)
            photographer_tags.extend(result["tags"])
            total_duration += result["duration"]
            total_input_tokens += result["input_tokens"]
            total_output_tokens += result["output_tokens"]
            feedback_results.append({"feedback": feedback, "tags": result["tags"]})

        # Get unique tags
        unique_tags = sorted(list(set(photographer_tags)))

        return {
            "photographer_id": photographer_id,
            "tags": unique_tags,
            "feedback_results": feedback_results,
            "duration": total_duration,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
        }
    except Exception as e:
        print(f"Error processing photographer {photographer_id}: {e}")
        return {
            "photographer_id": photographer_id,
            "tags": [],
            "feedback_results": [],
            "duration": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }

def get_tags_for_a_feedback(llm: VertexAIGemini, feedback: str) -> Dict:
    """
    Gets personality tags for a feedback.
    """
    prompt = PROMPT_TEMPLATE.format(
        tags=json.dumps(PREDEFINED_TAGS, indent=4),
        feedback_text=feedback
    )

    try:
        start_time = time.time()
        response_content, usage_metadata = llm.invoke(prompt)
        duration = time.time() - start_time
        
        # Assuming the model returns a JSON string like '{"tags": ["tag1", "tag2"]}'
        # It might come in ```json ... ``` format
        if response_content.strip().startswith("```json"):
            response_content = response_content.strip()[7:-3]
        
        tags_data = json.loads(response_content)
        tags = tags_data.get("tags", [])
        
        return {
            "tags": tags,
            "duration": duration,
            "input_tokens": usage_metadata.prompt_token_count,

            "output_tokens": usage_metadata.candidates_token_count,
        }
    except Exception as e:
        print(f"Error processing feedback: {e}")
        return {
            "tags": [],
            "duration": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }

def main():
    """
    Main function to read feedback, get tags, and save the results.
    """
    input_file = "data/feedbacks.csv"
    output_file = "data/feedbacks_with_tags.csv"

    try:
        df = pd.read_csv(input_file)
    except FileNotFoundError:
        print(f"Error: Input file not found at {input_file}")
        return
        
    llm = VertexAIGemini()
    results = []
    
    # We'll use a ThreadPoolExecutor to process feedbacks in parallel
    with ThreadPoolExecutor(max_workers=10) as executor:
        # Create a future for each feedback
        futures = {
            executor.submit(get_tags_for_a_feedback, llm, row['text']): (index, row)
            for index, row in df.iterrows() if isinstance(row['text'], str)
        }

        for future in tqdm(as_completed(futures), total=len(futures)):
            result = future.result()
            index, row = futures[future]
            results.append({
                'id': row['id'],
                'project_id': row['project_id'],
                'text': row['text'],
                'created_at': row['created_at'],
                'updated_at': row['updated_at'],
                'tags': ",".join(result["tags"]),
                'duration': result["duration"],
                'input_tokens': result["input_tokens"],
                'output_tokens': result["output_tokens"]
            })

    # Create a new DataFrame with the results
    results_df = pd.DataFrame(results)
    
    # Save the DataFrame to a new CSV file
    results_df[['id', 'project_id', 'text', 'created_at', 'updated_at', 'tags']].to_csv(output_file, index=False)
    print(f"Feedbacks with tags saved to {output_file}")
    
    # Performance and cost analysis
    total_feedbacks = len(results)
    total_duration = sum(r["duration"] for r in results)
    total_input_tokens = sum(r["input_tokens"] for r in results)
    total_output_tokens = sum(r["output_tokens"] for r in results)

    if total_feedbacks > 0:
        avg_duration_per_feedback = total_duration / total_feedbacks
    else:
        avg_duration_per_feedback = 0

    input_cost = (total_input_tokens / 1_000_000) * PRICE_PER_MILLION_INPUT_TOKENS
    output_cost = (total_output_tokens / 1_000_000) * PRICE_PER_MILLION_OUTPUT_TOKENS
    total_cost = input_cost + output_cost

    print("\n--- Performance and Cost Analysis ---")
    print(f"Total feedbacks processed: {total_feedbacks}")
    print(f"Total time taken: {total_duration:.2f} seconds")
    print(f"Average time per feedback: {avg_duration_per_feedback:.2f} seconds")
    print("---")
    print(f"Total input tokens: {total_input_tokens}")
    print(f"Total output tokens: {total_output_tokens}")
    print("---")
    print(f"Input cost: ${input_cost:.4f}")
    print(f"Output cost: ${output_cost:.4f}")
    print(f"Total cost: ${total_cost:.4f}")
    print("-------------------------------------\n")

    # Save the performance and cost analysis to a file
    performance_file = "data/feedbacks_with_tags_performance.txt"
    with open(performance_file, "w", encoding="utf-8") as f:
        f.write(f"Total feedbacks processed: {total_feedbacks}\n")
        f.write(f"Total time taken: {total_duration:.2f} seconds\n")
        f.write(f"Average time per feedback: {avg_duration_per_feedback:.2f} seconds\n")
        f.write("---\n")
        f.write(f"Total input tokens: {total_input_tokens}\n")
        f.write(f"Total output tokens: {total_output_tokens}\n")
        f.write("---\n")
        f.write(f"Input cost: ${input_cost:.4f}\n")
        f.write(f"Output cost: ${output_cost:.4f}\n")
        f.write(f"Total cost: ${total_cost:.4f}\n")
        f.write("-------------------------------------\n")
    
    print(f"Performance analysis saved to {performance_file}")


if __name__ == "__main__":
    main()
