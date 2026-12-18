

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import MarianMTModel, MarianTokenizer
import torch

# Load the fine-tuned model from the local project folder
MODEL_ID = "DohaCk/english-arabic-marianmt"
app = FastAPI(title="English to Arabic Translation API")

device = torch.device("cpu")

tokenizer = MarianTokenizer.from_pretrained(
    str(MODEL_ID),
    local_files_only=True
)

model = MarianMTModel.from_pretrained(
    str(MODEL_ID),
    local_files_only=True
).to(device)

model.eval()


class TranslationRequest(BaseModel):
    text: str


@app.get("/")
def home():
    return {"message": "English to Arabic Translation API is running"}


@app.post("/translate")
def translate(request: TranslationRequest):
    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty"
        )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_length=128
        )

    translation = tokenizer.decode(
        generated[0],
        skip_special_tokens=True
    )

    return {"translation": translation}
