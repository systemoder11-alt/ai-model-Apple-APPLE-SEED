import os
from pathlib import Path
import secrets

import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from config import BEST_CHECKPOINT_PATH, TOKENIZER_PATH
from model import AppleSeedLanguageModel
from tokenizer import CharacterTokenizer

app = FastAPI(title="APPLE SEED 0.4 inference API", docs_url=None, redoc_url=None)
device = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint_path = Path(BEST_CHECKPOINT_PATH)
tokenizer_path = Path(TOKENIZER_PATH)
model = None
tokenizer = None
trained_checkpoint_loaded = False


@app.on_event("startup")
def load_model():
    global model, tokenizer, trained_checkpoint_loaded

    if not checkpoint_path.exists() or not tokenizer_path.exists():
        raise RuntimeError(
            "APPLE SEED 0.4 best checkpoint/tokenizer missing. Train the 0.4 model first."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    tokenizer = CharacterTokenizer.load(tokenizer_path)
    model = AppleSeedLanguageModel(
        vocab_size=checkpoint["vocab_size"],
        **checkpoint["model_config"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    trained_checkpoint_loaded = True


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1200)
    max_new_tokens: int = Field(default=120, ge=1, le=180)


@app.get("/")
def health():
    return {
        "status": "online",
        "name": "APPLE SEED 0.4",
        "trained_checkpoint_loaded": trained_checkpoint_loaded,
    }


@app.post("/generate")
def generate(request: GenerateRequest, authorization: str | None = Header(default=None)):
    expected = os.environ.get("SEED_API_KEY", "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="SEED_API_KEY is not configured")

    supplied = authorization.removeprefix("Bearer ").strip() if authorization else ""
    if not secrets.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Unauthorized")

    prompt_ids = tokenizer.encode(request.prompt, add_bos=True)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=request.max_new_tokens,
            temperature=0.8,
            top_k=40,
            top_p=0.9,
            eos_token_id=tokenizer.eos_id,
        )

    decoded = tokenizer.decode(output_ids[0].tolist())
    generated = decoded[len(request.prompt):] if decoded.startswith(request.prompt) else decoded
    return {
        "text": generated,
        "version": "0.4",
        "trained_checkpoint_loaded": trained_checkpoint_loaded,
    }
