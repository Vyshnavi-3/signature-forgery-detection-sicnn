from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from predictor import Predictor
import traceback

app = FastAPI(title="Signature Verification API", description="API for Siamese CNN Signature Matching")

# Enable CORS for frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins for local dev
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Relative path from backend/main.py back to root dir for model or exact path
MODEL_PATH = "../convnet_best_loss.pt"
predictor = None

@app.on_event("startup")
async def startup_event():
    global predictor
    try:
        print(f"Loading model from {MODEL_PATH}")
        predictor = Predictor(MODEL_PATH)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Failed to load model: {e}")

@app.post("/compare")
async def compare_signatures(
    imageA: UploadFile = File(...), 
    imageB: UploadFile = File(...),
    threshold: float = Form(0.5)
):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    try:
        # Read files into bytes
        img1_bytes = await imageA.read()
        img2_bytes = await imageB.read()

        # Run prediction
        similarity = predictor.predict(img1_bytes, img2_bytes)
        
        # Format response
        is_similar = bool(similarity > threshold)
        
        return {
            "similarity_score": round(similarity, 4),
            "result": "Similar" if is_similar else "Not Similar",
            "threshold_used": threshold,
            "filename_a": imageA.filename,
            "filename_b": imageB.filename
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
