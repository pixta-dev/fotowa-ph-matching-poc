import os
from google import genai
from google.genai.types import GenerateContentConfig, UsageMetadata
from PIL import Image

class VertexAIGemini:
    """Wrapper for Vertex AI Gemini using the native Google library."""
    
    def __init__(self):
        """Initialize the Vertex AI Gemini chat model."""
        PROJECT_ID = os.getenv("GOOGLE_PROJECT_ID")
        LOCATION = os.getenv("GOOGLE_LOCATION")
        self.client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)  

    def invoke(self, messages: list) -> tuple[str, UsageMetadata]:      
        response = self.client.models.generate_content(
            model="gemini-2.5-flash",
            config=GenerateContentConfig(
                temperature=0.0,
                seed=42,
            ),
            contents=messages
        )
        return response.text, response.usage_metadata

    def invoke_vqa(self, image_path: str, prompt: str) -> tuple[str, UsageMetadata]:
        """Invokes the model for a Visual Question Answering task."""
        image = Image.open(image_path)
        
        response = self.client.models.generate_content(
            model="gemini-2.5-flash",
            config=GenerateContentConfig(
                temperature=0.0,
                seed=42,
            ),
            contents=[image, prompt]
        )
        return response.text, response.usage_metadata

if __name__ == "__main__":
    llm = VertexAIGemini()
    
    # Test text generation
    print("--- Testing Text Generation ---")
    text_prompt = "What is the capital of France?"
    text_response, usage = llm.invoke([text_prompt])
    print(f"Prompt: {text_prompt}")
    print(f"Response: {text_response}")
    print(f"Usage: {usage}")

    # Example for VQA - requires an image file
    # print("\n--- Testing VQA (example) ---")
    # try:
    #     image_path = "path/to/your/image.jpg" # <--- CHANGE THIS
    #     vqa_prompt = "What is in this image?"
    #     vqa_response, vqa_usage = llm.invoke_vqa(image_path, vqa_prompt)
    #     print(f"Prompt: {vqa_prompt}")
    #     print(f"Image: {image_path}")
    #     print(f"Response: {vqa_response}")
    #     print(f"Usage: {vqa_usage}")
    # except FileNotFoundError:
    #     print(f"ERROR: Image file not found at '{image_path}'. Please update the path.")