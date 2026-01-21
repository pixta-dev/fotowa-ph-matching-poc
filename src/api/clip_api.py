from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List
import numpy as np
from PIL import Image
import io
from src.utils.clip import CLIP

app = FastAPI(
    title="CLIP API",
    description="API for encoding text and images using CLIP model",
    version="1.0.0"
)

# Initialize CLIP model (singleton pattern)
_clip_instance = None


def get_clip_instance(device: str = "cuda:2", model_name: str = "hf-hub:apple/DFN5B-CLIP-ViT-H-14"):
    """Get or create CLIP instance (singleton)"""
    global _clip_instance
    if _clip_instance is None:
        _clip_instance = CLIP(device=device, model_name=model_name)
    return _clip_instance


# Request/Response models
class TextEncodeRequest(BaseModel):
    text: str
    


class TextEncodeResponse(BaseModel):
    embedding: List[float]
    shape: List[int]


class ImageEncodeResponse(BaseModel):
    embedding: List[float]
    shape: List[int]


class HealthResponse(BaseModel):
    status: str
    device: str
    model_name: str


@app.get("/", response_model=HealthResponse)
async def root():
    """Health check endpoint"""
    clip = get_clip_instance()
    return {
        "status": "healthy",
        "device": clip.device,
        "model_name": "hf-hub:apple/DFN5B-CLIP-ViT-H-14"
    }


@app.post("/encode/text", response_model=TextEncodeResponse)
async def encode_text(request: TextEncodeRequest):
    """
    Encode text into CLIP embedding vector.
    
    - **text**: The text string to encode
    """
    try:
        if not request.text or not request.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        clip = get_clip_instance()
        embedding = clip.encode_text(request.text)
        
        return {
            "embedding": embedding.tolist(),
            "shape": list(embedding.shape)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error encoding text: {str(e)}")


@app.post("/encode/image", response_model=ImageEncodeResponse)
async def encode_image(file: UploadFile = File(...)):
    """
    Encode image into CLIP embedding vector.
    
    - **file**: Image file (JPEG, PNG, etc.)
    """
    try:
        # Validate file type
        if not file.content_type or not file.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type: {file.content_type}. Expected an image file."
            )
        
        # Read image file
        image_bytes = await file.read()
        
        # Open image with PIL
        try:
            image = Image.open(io.BytesIO(image_bytes))
            # Convert to RGB if necessary
            if image.mode != "RGB":
                image = image.convert("RGB")
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to open image: {str(e)}"
            )
        
        clip = get_clip_instance()
        embedding = clip.encode_image(image)
        
        return {
            "embedding": embedding.tolist(),
            "shape": list(embedding.shape)
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error encoding image: {str(e)}")


@app.post("/encode/batch/text", response_model=dict)
async def encode_text_batch(request: List[TextEncodeRequest]):
    """
    Encode multiple texts into CLIP embedding vectors.
    
    - **request**: List of text strings to encode
    """
    try:
        if not request:
            raise HTTPException(status_code=400, detail="Request list cannot be empty")
        
        clip = get_clip_instance()
        embeddings = []
        
        for item in request:
            if not item.text or not item.text.strip():
                raise HTTPException(status_code=400, detail="Text cannot be empty")
            embedding = clip.encode_text(item.text)
            embeddings.append({
                "text": item.text,
                "embedding": embedding.tolist(),
                "shape": list(embedding.shape)
            })
        
        return {
            "embeddings": embeddings,
            "count": len(embeddings)
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error encoding texts: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=1415)

