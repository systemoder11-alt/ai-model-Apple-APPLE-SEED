import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from config import CHECKPOINT_DIR, MODEL_CONFIG, TOKENIZER_PREFIX, TRAIN_CONFIG, TRAIN_TEXT
from model import AppleSeed05
from tokenizer import AppleSeedTokenizer


VAL_TEXT = TRAIN_TEXT.with_name("val.txt")
CACHE_DIR = TRAIN_TEXT.parent / "token_cache"
LAST_CHECKPOINT = CHECKPOINT_DIR / "seed-v0.5-last.pt"
BEST_CHECKPOINT = CHECKPOINT_DIR / "seed-v0.5-best.pt"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cache_signature(text_path, tokenizer_path):
    text_stat = text_path.stat()
    tokenizer_stat = tokenizer_path.stat()
    return {
        "text_path": str(text_path.resolve()),
        "text_size": text_stat.st_size,
        "text_mtime_ns": text_stat.st_mtime_ns,
        "tokenizer_size": tokenizer_stat.st_size,
        "tokenizer_mtime_ns": tokenizer_stat.st_mtime_ns,
    }


def build_token_cache(text_path, tokenizer, tokenizer_path, split_name):
    text_path = Path(text_path)
    tokenizer_path = Path(tokenizer_path)
    if not text_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {text_path}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = CACHE_DIR / f"{split_name}.uint16.bin"
    meta_path = CACHE_DIR / f"{split_name}.json"
    signature = cache_signature(text_path, tokenizer_path)

    if bin_path.exists() and meta_path.exists():
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if metadata.get("signature") == signature and metadata.get("token_count", 0) > 1:
                print(f"[cache] Reusing {split_name}: {metadata['token_count']:,} tokens")
                return bin_path, int(metadata["token_count"])
        except (OSError, ValueError, TypeError):
            pass

    print(f"[tokenize] Building {split_name} token cache...")
    temp_path = bin_path.with_suffix(".tmp")
    token_count = 0
    document_count = 0

    try:
        with text_path.open("r", encoding="utf-8", errors="replace") as source, temp_path.open("wb") as target:
            for line in source:
                text = line.strip()
                if not text:
                    continue
                ids = tokenizer.encode(text, add_eos=True)
                if not ids:
                    continue
                np.asarray(ids, dtype=np.uint16).tofile(target)
                token_count += len(ids)
                document_count += 1
                if document_count % 10000 == 0:
                    print(f"  {split_name}: {document_count:,} documents, {token_count:,} tokens")
        if token_count <= MODEL_CONFIG["block_size"] + 1:
            raise ValueError(f"{split_name} has too few tokens ({token_count}).")
        os.replace(temp_path, bin_path)
        metadata = {
            "signature": signature,
            "token_count": token_count,
            "document_count": document_count,
            "dtype": "uint16",
            "vocab_size": tokenizer.vocab_size,
        }
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        if temp_path.exists():
            temp_path.unlink()

    print(f"[tokenize] {split_name}: {document_count:,} documents, {token_count:,} tokens")
    return bin_path, token_count


def get_batch(token_data, batch_size, block_size, device):
    max_start = len(token_data) - block_size - 1
    if max_start <= 0:
        raise ValueError("Token dataset is shorter than the configured context length.")
    starts = np.random.randint(0, max_start + 1, size=batch_size)
    x = np.empty((batch_size, block_size), dtype=np.int64)
    y = np.empty((batch_size, block_size), dtype=np.int64)
    for row, start in enumerate(starts):
        x[row] = token_data[start : start + block_size]
        y[row] = token_data[start + 1 : start + block_size + 1]
    return (
        torch.from_numpy(x).to(device=device, dtype=torch.long),
        torch.from_numpy(y).to(device=device, dtype=torch.long),
    )


def learning_rate_at(step, max_iters, warmup_iters, max_lr, min_lr):
    if step < warmup_iters:
        return max_lr * (step + 1) / max(1, warmup_iters)
    progress = (step - warmup_iters) / max(1, max_iters - warmup_iters)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, eval_iters, batch_size, block_size, device, use_amp):
    model.eval()
    results = {}
    for name, data in (("train", train_data), ("val", val_data)):
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                _, loss = model(x, y)
            losses.append(float(loss.item()))
        results[name] = sum(losses) / len(losses)
    model.train()
    return results


def atomic_save(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp_path)
    os.replace(temp_path, path)


def load_checkpoint(path, model, optimizer, scaler, device):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])
    if "python_rng" in checkpoint:
        random.setstate(checkpoint["python_rng"])
    if "numpy_rng" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng"])
    if "torch_rng" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng"])
    if torch.cuda.is_available() and checkpoint.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    return int(checkpoint.get("step", 0)), float(checkpoint.get("best_val_loss", float("inf")))


def main():
    global TRAIN_TEXT, VAL_TEXT, CACHE_DIR, LAST_CHECKPOINT, BEST_CHECKPOINT
    parser = argparse.ArgumentParser(description="Train APPLE SEED 0.5.")
    parser.add_argument("--max-iters", type=int, default=TRAIN_CONFIG["max_iters"])
    parser.add_argument("--batch-size", type=int, default=TRAIN_CONFIG["batch_size"])
    parser.add_argument("--grad-accum", type=int, default=TRAIN_CONFIG["gradient_accumulation_steps"])
    parser.add_argument("--eval-interval", type=int, default=TRAIN_CONFIG["eval_interval"])
    parser.add_argument("--eval-iters", type=int, default=TRAIN_CONFIG["eval_iters"])
    parser.add_argument("--data-dir", type=str, default=str(TRAIN_TEXT.parent), help="Directory containing train.txt and val.txt.")
    parser.add_argument("--checkpoint-dir", type=str, default=str(CHECKPOINT_DIR), help="Separate directory for checkpoints and token cache.")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--init-from", type=str, default=None, help="Initialize model weights from a checkpoint without restoring optimizer or step.")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser().resolve()
    checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
    TRAIN_TEXT = data_dir / "train.txt"
    VAL_TEXT = data_dir / "val.txt"
    CACHE_DIR = data_dir / "token_cache"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    LAST_CHECKPOINT = checkpoint_dir / "seed-v0.5-last.pt"
    BEST_CHECKPOINT = checkpoint_dir / "seed-v0.5-best.pt"
    if args.resume is None:
        args.resume = str(LAST_CHECKPOINT)

    if min(args.max_iters, args.batch_size, args.grad_accum, args.eval_interval, args.eval_iters) < 1:
        raise ValueError("All training and evaluation counts must be at least 1.")

    set_seed(TRAIN_CONFIG["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"[device] {torch.cuda.get_device_name(0)} | FP16 autocast enabled")
    else:
        print("[device] CPU | training will be slow")

    tokenizer_path = TOKENIZER_PREFIX.with_suffix(".model")
    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {tokenizer_path}. Run python v0_5/train_tokenizer.py first."
        )
    tokenizer = AppleSeedTokenizer(tokenizer_path)
    train_bin, train_count = build_token_cache(TRAIN_TEXT, tokenizer, tokenizer_path, "train")
    val_bin, val_count = build_token_cache(VAL_TEXT, tokenizer, tokenizer_path, "val")
    train_data = np.memmap(train_bin, dtype=np.uint16, mode="r", shape=(train_count,))
    val_data = np.memmap(val_bin, dtype=np.uint16, mode="r", shape=(val_count,))

    model_config = MODEL_CONFIG.copy()
    model_config["vocab_size"] = tokenizer.vocab_size
    model = AppleSeed05(**model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAIN_CONFIG["learning_rate"],
        weight_decay=TRAIN_CONFIG["weight_decay"],
        betas=(0.9, 0.95),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_step = 0
    best_val_loss = float("inf")
    if args.init_from:
        init_path = Path(args.init_from).expanduser()
        if not init_path.exists():
            raise FileNotFoundError(f"Initialization checkpoint not found: {init_path}")
        try:
            init_checkpoint = torch.load(init_path, map_location="cpu", weights_only=False)
        except TypeError:
            init_checkpoint = torch.load(init_path, map_location="cpu")
        if "model" not in init_checkpoint:
            raise ValueError(f"Checkpoint has no model weights: {init_path}")
        saved_config = init_checkpoint.get("model_config")
        if saved_config is not None and saved_config != model_config:
            raise ValueError("Checkpoint model_config does not match the current model configuration.")
        model.load_state_dict(init_checkpoint["model"])
        print(f"[init-from] Loaded model weights only from {init_path.name}; optimizer and step reset.")
    elif not args.no_resume:
        resume_path = Path(args.resume)
        if resume_path.exists():
            start_step, best_val_loss = load_checkpoint(
                resume_path, model, optimizer, scaler, device
            )
            print(f"[resume] Loaded {resume_path.name} at step {start_step:,}")

    if start_step >= args.max_iters:
        print(
            f"[done] Checkpoint is already at step {start_step:,}. "
            "Use a larger --max-iters value to continue training."
        )
        return

    print(f"[data] directory={data_dir}")
    print(f"[checkpoint-dir] {checkpoint_dir}")
    print(f"[data] train={train_count:,} tokens | validation={val_count:,} tokens")
    print(f"[model] parameters={sum(p.numel() for p in model.parameters()):,}")
    print(
        f"[train] target={args.max_iters:,} steps | batch={args.batch_size} "
        f"| accumulation={args.grad_accum} | effective batch={args.batch_size * args.grad_accum}"
    )

    model.train()
    started = time.time()
    for step in range(start_step, args.max_iters):
        lr = learning_rate_at(
            step,
            args.max_iters,
            TRAIN_CONFIG["warmup_iters"],
            TRAIN_CONFIG["learning_rate"],
            TRAIN_CONFIG["min_learning_rate"],
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.batch_size, model_config["block_size"], device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                _, loss = model(x, y)
                scaled_loss = loss / args.grad_accum
            scaler.scale(scaled_loss).backward()
            accumulated_loss += float(loss.detach().item()) / args.grad_accum

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CONFIG["grad_clip"])
        scaler.step(optimizer)
        scaler.update()

        completed_step = step + 1
        if completed_step == 1 or completed_step % args.eval_interval == 0 or completed_step == args.max_iters:
            losses = estimate_loss(
                model, train_data, val_data, args.eval_iters,
                args.batch_size, model_config["block_size"], device, use_amp
            )
            elapsed = time.time() - started
            print(
                f"step {completed_step:>5,}/{args.max_iters:,} | "
                f"train {losses['train']:.4f} | val {losses['val']:.4f} | "
                f"lr {lr:.2e} | batch_loss {accumulated_loss:.4f} | "
                f"elapsed {elapsed / 60:.1f} min"
            )

            payload = {
                "step": completed_step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "best_val_loss": min(best_val_loss, losses["val"]),
                "model_config": model_config,
                "train_config": vars(args),
                "tokenizer_path": str(tokenizer_path),
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            }
            atomic_save(payload, LAST_CHECKPOINT)
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                payload["best_val_loss"] = best_val_loss
                atomic_save(payload, BEST_CHECKPOINT)
                print(f"[best] Saved new best checkpoint: val_loss={best_val_loss:.4f}")

    print("[complete] Training run finished.")
    print(f"[checkpoint] Latest: {LAST_CHECKPOINT}")
    print(f"[checkpoint] Best:   {BEST_CHECKPOINT}")


if __name__ == "__main__":
    main()
