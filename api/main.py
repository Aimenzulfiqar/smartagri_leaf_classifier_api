from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.utils import PredictionRequest
from api.model_loader import predict

app = FastAPI()

# CORS for Flutter
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"message": "SmartAgri Leaf Classifier API is running!"}

@app.post("/predict")
def predict_leaf(request: PredictionRequest):
    label, confidence = predict(request.crop, request.image)

    return {
        "crop": request.crop,
        "disease": label,
        "confidence": round(confidence * 100, 2)
    }
