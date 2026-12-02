import argparse
from pathlib import Path

import torch

from config import CHECKPOINT_PATH, TOKENIZER_PATH
from model import AppleSeedLanguageModel
from tokenizer import CharacterTokenizer


def main():
    parser = argparse.ArgumentParser(description="Generate text with APPLE SEED")
    parser.add_argument("--prompt", type=str, default="안녕하세요.")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    checkpoint_path = Path(CHECKPOINT_PATH)
    tokenizer_path = Path(TOKENIZER_PATH)
    if not checkpoint_path.exists() or not tokenizer_path.exists():
        raise FileNotFoundError(
            "Checkpoint not found. Run python train.py first."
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

    output_ids = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_token_id=tokenizer.eos_id,
    )

    print(tokenizer.decode(output_ids[0].tolist()))


if __name__ == "__main__":
    main()
