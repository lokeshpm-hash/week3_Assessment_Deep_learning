
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

app = FastAPI()

MODEL_PATH = Path(__file__).resolve().parent / "distilbert_sentiment_model"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model folder not found: {MODEL_PATH}. Run Task4.py first."
    )

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_PATH))

model.eval()

class PredictionRequest(BaseModel):
    text: str = Field(min_length=1)

@app.get("/")
def home():
    return {"message": "DistilBERT Sentiment API is running"}

@app.post("/predict")
def predict(request: PredictionRequest):
    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)

    predicted_class = torch.argmax(probabilities, dim=1).item()
    confidence = probabilities[0][predicted_class].item()

    label = model.config.id2label[predicted_class]

    return {
        "text": request.text,
        "label": label,
        "confidence": round(confidence, 4)
    }
