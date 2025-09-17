import io
import os
from PIL import Image
from ultralytics import YOLO
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional


class BoundingBox(BaseModel):
    x_min: int = Field(..., description="Left coordinate", ge=0)
    y_min: int = Field(..., description="Top coordinate", ge=0)
    x_max: int = Field(..., description="Right coordinate", ge=0)
    y_max: int = Field(..., description="Bottom coordinate", ge=0)

class Detection(BaseModel):
    bbox: BoundingBox = Field(..., description="Detection result")

class DetectionResponse(BaseModel):
    detections: List[Detection] = Field(..., description="List of detected logos")

class ErrorResponse(BaseModel):
    error: str = Field(..., description="Error description")
    detail: Optional[str] = Field(None, description="Additional information")

# --- FastAPI Initialization ---
app = FastAPI(
    title="T-Bank Logo Detection API",
    description="REST API service to detect the T-Bank logo on images.",
)

# --- Model Loading ---
MODEL_PATH = "checkpoints/best.pt"

try:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# --- API Endpoints ---
@app.post("/detect", response_model=DetectionResponse)
async def detect_logo(file: UploadFile = File(...)):
    """
    Detect the T-Bank logo on an image
    """
    if not model:
        raise HTTPException(status_code=500, detail="Model is not loaded.")
    
    # 1. Read image from uploaded file
    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    # 2. Detection using YOLOv8
    results = model(image)
    
    # 3. Format results into Pydantic objects
    detections = []
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x_min, y_min, x_max, y_max = [int(x) for x in box.xyxy[0]]
            detections.append(Detection(bbox=BoundingBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max)))

    # 4. Return formatted response
    return DetectionResponse(detections=detections)

@app.get("/")
async def root():
    return {"message": "T-Bank Logo Detection API is running"}
