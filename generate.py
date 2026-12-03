import argparse
from pathlib import Path

import torch

from config import BEST_CHECKPOINT_PATH, TOKENIZER_PATH
from model import AppleSeedLanguageModel
from tokenizer import CharacterTokenizer


def main():
    parser = argparse.ArgumentParser(description="Generate text with APPLE SEED 0.4")
    parser.add_argument("--prompt", type=str, default="안녕하세요.")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    args = parser.parse_args()

    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be greater than 0 and at most 1")

    checkpoint_path = Path(BEST_CHECKPOINT_PATH)
    tokenizer_path = Path(TOKENIZER_PATH)
    if not checkpoint_path.exists() or not tokenizer_path.exists():
        raise FileNotFoundError(
            "APPLE SEED 0.4 best checkpoint not found. Run python train.py first."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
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

    prompt_ids = tokenizer.encode(args.prompt, add_bos=True)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            eos_token_id=tokenizer.eos_id,
        )

    print(tokenizer.decode(output_ids[0].tolist()))


if __name__ == "__main__":
    main()
