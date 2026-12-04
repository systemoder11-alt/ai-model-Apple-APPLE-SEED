import argparse
import random
from pathlib import Path

import torch

from config import CHECKPOINT_DIR, MODEL_CONFIG, TOKENIZER_PREFIX
from model import AppleSeed05
from tokenizer import AppleSeedTokenizer


DEFAULT_CHECKPOINT = CHECKPOINT_DIR / "seed-v0.5-best.pt"


def load_checkpoint(path, device):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")

    model_config = checkpoint.get("model_config", MODEL_CONFIG.copy())
    model = AppleSeed05(**model_config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def generate_text(model, tokenizer, prompt, args, device):
    input_ids = tokenizer.encode(prompt)
    if not input_ids:
        raise ValueError("Prompt must contain at least one token.")

    tokens = torch.tensor([input_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        output = model.generate(
            tokens,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            eos_token_id=tokenizer.eos_id,
        )

    full_text = tokenizer.decode(output[0].tolist())
    if full_text.startswith(prompt):
        return full_text[len(prompt):].strip()
    return full_text.strip()


def main():
    parser = argparse.ArgumentParser(description="Generate Korean text with APPLE SEED 0.5.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_CHECKPOINT),
        help="Checkpoint path (default: v0.5 best checkpoint).",
    )
    parser.add_argument("--tokenizer", type=str, default=str(TOKENIZER_PREFIX.with_suffix(".model")), help="Tokenizer model path.")
    parser.add_argument("--prompt", type=str, default=None, help="Generate once from this prompt.")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1.")
    if args.temperature <= 0:
        parser.error("--temperature must be greater than 0.")
    if args.top_k < 0:
        parser.error("--top-k cannot be negative.")

    checkpoint_path = Path(args.checkpoint)
    tokenizer_path = Path(args.tokenizer).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Train the model first or pass --checkpoint with a valid path."
        )
    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {tokenizer_path}\n"
            "Run v0_5/train_tokenizer.py first."
        )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        print(f"[device] {torch.cuda.get_device_name(0)}")
    else:
        print("[device] CPU")

    tokenizer = AppleSeedTokenizer(tokenizer_path)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    print(f"[checkpoint] {checkpoint_path}")
    print(f"[trained steps] {checkpoint.get('step', 'unknown')}")
    print(f"[parameters] {sum(p.numel() for p in model.parameters()):,}")
    print("[ready] Enter a Korean prompt. Type /exit to quit.")

    if args.prompt is not None:
        answer = generate_text(model, tokenizer, args.prompt, args, device)
        print("\n[APPLE SEED]")
        print(answer)
        return

    while True:
        try:
            prompt = input("\n[질문] ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[종료]")
            break

        if prompt.lower() in {"/exit", "/quit"}:
            print("[종료]")
            break
        if not prompt:
            continue

        try:
            answer = generate_text(model, tokenizer, prompt, args, device)
            print("\n[APPLE SEED]")
            print(answer if answer else "(생성된 내용이 없습니다.)")
        except Exception as exc:
            print(f"[오류] {exc}")


if __name__ == "__main__":
    main()
