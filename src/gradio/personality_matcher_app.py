import gradio as gr
# import json
# from collections import defaultdict
import random
import sys
import os

# Add parent directory to path to allow imports from scripts
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.personality.matching_logic import load_data, get_config, calculate_scores

# --- Load Data and Config ---
photographer_data, photographer_feedback = load_data()
questions, tag_mapping = get_config()


def find_photographers(*answers):
    """
    Finds and ranks photographers, then returns a list of Gradio component updates.
    """
    # --- 1. Handle initial states ---
    if not photographer_data:
        error_msg = "⚠️ Photographer data not found. Please make sure `data/photographer_personality_tags.json` exists."
        updates = [gr.update(value=error_msg)]
        for _ in range(10):
            updates.extend([gr.update(visible=False), gr.update(value=""), gr.update(value="")])
        return updates

    # --- 2. Calculate desired tags ---
    desired_tags = set()
    answer_dict = {questions[i][0]: answer for i, answer in enumerate(answers)}
    for q_key, answer in answer_dict.items():
        if answer:
            desired_tags.update(tag_mapping[q_key].get(answer, []))

    if not desired_tags:
        no_selection_msg = "🤔 Please answer at least one question to get a recommendation."
        updates = [gr.update(value=no_selection_msg)]
        for _ in range(10):
            updates.extend([gr.update(visible=False), gr.update(value=""), gr.update(value="")])
        return updates

    # --- 3. Score photographers ---
    sorted_photographers = calculate_scores(desired_tags, photographer_data)

    # --- 4. Prepare Gradio updates ---
    summary_md = f"### ✨ Your Desired Traits\n`{', '.join(sorted(list(desired_tags)))}`\n\n## 🏆 Top Photographer Matches"
    result_updates = []
    photographers_found = 0

    for i in range(10):
        if i < len(sorted_photographers) and sorted_photographers[i][1] > 0:
            photographers_found += 1
            p_id, score = sorted_photographers[i]
            p_info = next((p for p in photographer_data if p["photographer_id"] == p_id), {})
            matching_tags = desired_tags.intersection(set(p_info.get("tags", [])))
            
            info_md = (
                f"### 📷 Photographer ID: **{p_id}**\n"
                f"- **Match Score:** {score:.2f}\n"
                f"- **Matching Traits:** {', '.join(sorted(list(matching_tags)))}\n"
                f"- **All Traits:** {', '.join(p_info.get('tags', []))}\n"
                f"- **Feedback count:** {len(photographer_feedback.get(str(p_id), []))}"
            )
            
            feedbacks = photographer_feedback.get(str(p_id), ["No feedback available."])
            feedback_md = "\n\n---\n\n".join([f"**Feedback {j+1}:**\n_{fb}_" for j, fb in enumerate(feedbacks)])
            
            result_updates.extend([gr.update(visible=True), gr.update(value=info_md), gr.update(value=feedback_md)])
        else:
            result_updates.extend([gr.update(visible=False), gr.update(value=""), gr.update(value="")])

    if photographers_found == 0:
        summary_md += "\n\n😔 No photographers found. Try changing some answers."
    
    return [gr.update(value=summary_md)] + result_updates

def fill_dummy_data():
    return [random.choice(["Yes", "No"]) for _ in questions]

# --- Gradio UI ---
with gr.Blocks(theme=gr.themes.Soft(), title="Photographer Matcher") as interface:
    gr.Markdown(
        """
        # 📸 Photographer Personality Matcher
        Answer these questions to find a photographer who fits your personality and style.
        """
    )
    
    question_components = []
    num_questions_col1 = (len(questions) + 1) // 2
    with gr.Row():
        with gr.Column():
            for key, q_text in questions[:num_questions_col1]:
                question_components.append(gr.Radio(["Yes", "No"], label=q_text, elem_id=key))
        with gr.Column():
            for key, q_text in questions[num_questions_col1:]:
                question_components.append(gr.Radio(["Yes", "No"], label=q_text, elem_id=key))

    with gr.Row():
        submit_btn = gr.Button("Find My Photographer", variant="primary")
        clear_btn = gr.Button("Clear Selections")
        dummy_btn = gr.Button("Fill with Dummy Data")

    output_summary = gr.Markdown(label="Your Recommendations")
    
    output_slots = []
    for _ in range(10):
        with gr.Group(visible=False) as group:
            info = gr.Markdown()
            with gr.Accordion("Show Feedback", open=False):
                feedback = gr.Markdown()
        output_slots.append({'group': group, 'info': info, 'feedback': feedback})
    
    output_components = [output_summary]
    for slot in output_slots:
        output_components.extend([slot['group'], slot['info'], slot['feedback']])

    submit_btn.click(fn=find_photographers, inputs=question_components, outputs=output_components)
    clear_btn.click(fn=lambda: [None for _ in questions], inputs=[], outputs=question_components)
    dummy_btn.click(fn=fill_dummy_data, inputs=[], outputs=question_components)


if __name__ == "__main__":
    interface.launch(server_name="192.168.100.141")
