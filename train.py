import random
from pathlib import Path

import torch
from tqdm import trange

from config import (
    CHECKPOINT_DIR,
    CHECKPOINT_PATH,
    DATA_PATH,
    MODEL_CONFIG,
    TOKENIZER_PATH,
    TRAIN_CONFIG,
)
from model import AppleSeedLanguageModel
from tokenizer import CharacterTokenizer


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_batch(data, batch_size, block_size, device):
    max_start = len(data) - block_size - 1
    if max_start < 1:
        raise ValueError("Not enough tokens for a training batch.")

    starts = torch.randint(0, max_start + 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts.tolist()])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts.tolist()])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, config, device):
    model.eval()
    results = {}

    for name, data in (("train", train_data), ("validation", val_data)):
        losses = []
        for _ in range(config["eval_iters"]):
            x, y = get_batch(data, config["batch_size"], model.block_size, device)
            _, loss = model(x, y)
            losses.append(loss.item())
        results[name] = sum(losses) / len(losses)

    model.train()
    return results


def main():
    set_seed(TRAIN_CONFIG["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"APPLE SEED device: {device}")

    data_path = Path(DATA_PATH)
    if not data_path.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Add an authorized text file at this path."
        )

    text = data_path.read_text(encoding="utf-8").strip()
    if len(text) < 300:
        raise ValueError(
            "Training text is too short. Add more text to data/train.txt (at least 300 characters)."
        )

    tokenizer = CharacterTokenizer.from_text(text)
    token_ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    tokens = torch.tensor(token_ids, dtype=torch.long)

    split_at = int(len(tokens) * TRAIN_CONFIG["train_split"])
    train_data = tokens[:split_at]
    val_data = tokens[split_at:]

    block_size = min(MODEL_CONFIG["block_size"], len(train_data) - 2, len(val_data) - 2)
    if block_size < 16:
        raise ValueError(
            "Training and validation data are too short. Add more text to data/train.txt."
        )

    model_config = dict(MODEL_CONFIG)
    model_config["block_size"] = block_size
    model = AppleSeedLanguageModel(
        vocab_size=tokenizer.vocab_size,
        **model_config,
    ).to(device)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Vocabulary size: {tokenizer.vocab_size:,}")
    print(f"Parameters: {parameter_count:,}")
    print(f"Context length: {block_size}")
    print(f"Training tokens: {len(train_data):,}")
    print(f"Validation tokens: {len(val_data):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAIN_CONFIG["learning_rate"],
        weight_decay=TRAIN_CONFIG["weight_decay"],
    )

    model.train()
    progress = trange(TRAIN_CONFIG["max_iters"], desc="APPLE SEED training")
    for step in progress:
        x, y = get_batch(
            train_data,
            TRAIN_CONFIG["batch_size"],
            block_size,
            device,
        )

        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            TRAIN_CONFIG["grad_clip"],
        )
        optimizer.step()

        progress.set_postfix(loss=f"{loss.item():.4f}")

        if (step + 1) % TRAIN_CONFIG["eval_interval"] == 0:
            metrics = estimate_loss(
                model,
                train_data,
                val_data,
                TRAIN_CONFIG,
                device,
            )
            print(
                f"\nStep {step + 1}: "
                f"train_loss={metrics['train']:.4f}, "
                f"validation_loss={metrics['validation']:.4f}"
            )

    checkpoint_dir = Path(CHECKPOINT_DIR)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(TOKENIZER_PATH)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_config,
            "vocab_size": tokenizer.vocab_size,
            "step": TRAIN_CONFIG["max_iters"],
        },
        CHECKPOINT_PATH,
    )

    print(f"Training complete. Checkpoint saved to {CHECKPOINT_PATH}")
    print(f"Tokenizer saved to {TOKENIZER_PATH}")


if __name__ == "__main__":
    main()
