from pydantic import BaseModel

class PredictionRequest(BaseModel):
    crop: str
    image: str  # base64 string
