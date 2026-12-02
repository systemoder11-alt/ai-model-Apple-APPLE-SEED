from pathlib import Path

import torch

from config import DATA_PATH, MODEL_CONFIG
from model import AppleSeedLanguageModel
from tokenizer import CharacterTokenizer


def main():
    data_path = Path(DATA_PATH)
    if not data_path.exists():
        raise FileNotFoundError(f"Training data not found: {DATA_PATH}")

    text = data_path.read_text(encoding="utf-8")
    tokenizer = CharacterTokenizer.from_text(text)
    sample = text[:64]

    encoded = tokenizer.encode(sample, add_bos=True, add_eos=True)
    decoded = tokenizer.decode(encoded)
    assert decoded == sample, "Tokenizer round-trip check failed."

    model = AppleSeedLanguageModel(
        vocab_size=tokenizer.vocab_size,
        **MODEL_CONFIG,
    )
    x = torch.tensor([encoded[:MODEL_CONFIG["block_size"]]], dtype=torch.long)
    logits, loss = model(x, x)

    assert logits.shape[-1] == tokenizer.vocab_size
    assert loss is not None and torch.isfinite(loss)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print("APPLE SEED smoke test passed.")
    print(f"Vocabulary: {tokenizer.vocab_size:,}")
    print(f"Parameters: {parameter_count:,}")
    print(f"Test loss: {loss.item():.4f}")


if __name__ == "__main__":
    main()
