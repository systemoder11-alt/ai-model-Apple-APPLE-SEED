import os
from pathlib import Path
import secrets

import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from config import CHECKPOINT_PATH, TOKENIZER_PATH, DATA_PATH, MODEL_CONFIG
from model import AppleSeedLanguageModel
from tokenizer import CharacterTokenizer

app = FastAPI(title="APPLE SEED 0.3 inference API", docs_url=None, redoc_url=None)
device = "cuda" if torch.cuda.is_available() else "cpu"
checkpoint_path = Path(CHECKPOINT_PATH)
tokenizer_path = Path(TOKENIZER_PATH)
data_path = Path(DATA_PATH)
model = None
tokenizer = None
trained_checkpoint_loaded = False


@app.on_event("startup")
def load_model():
    global model, tokenizer, trained_checkpoint_loaded
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if tokenizer_path.exists():
            tokenizer = CharacterTokenizer.load(tokenizer_path)
        else:
            if not data_path.exists():
                raise RuntimeError("Tokenizer and training data are missing.")
            tokenizer = CharacterTokenizer.from_text(data_path.read_text(encoding="utf-8"))
            tokenizer.save(tokenizer_path)
        model = AppleSeedLanguageModel(vocab_size=checkpoint["vocab_size"], **checkpoint["model_config"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        trained_checkpoint_loaded = True
    else:
        if not data_path.exists():
            raise RuntimeError("Training text is missing; cannot initialize tokenizer.")
        tokenizer = CharacterTokenizer.from_text(data_path.read_text(encoding="utf-8"))
        tokenizer.save(tokenizer_path)
        model = AppleSeedLanguageModel(vocab_size=tokenizer.vocab_size, **MODEL_CONFIG).to(device)
        model.eval()
        trained_checkpoint_loaded = False


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1200)
    max_new_tokens: int = Field(default=120, ge=1, le=180)


@app.get("/")
def health():
    return {"status": "online", "name": "APPLE SEED 0.3", "trained_checkpoint_loaded": trained_checkpoint_loaded}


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
        output_ids = model.generate(input_ids, max_new_tokens=request.max_new_tokens, temperature=0.9, top_k=20, eos_token_id=tokenizer.eos_id)
    decoded = tokenizer.decode(output_ids[0].tolist())
    generated = decoded[len(request.prompt):] if decoded.startswith(request.prompt) else decoded
    return {"text": generated, "trained_checkpoint_loaded": trained_checkpoint_loaded}
