from pathlib import Path
import argparse
import hashlib
import re
import unicodedata

from config import DATA_DIR, TRAIN_TEXT


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\\r\\n", "\\n").replace("\\r", "\\n")
    text = re.sub(r"[\\t\\u00a0]+", " ", text)
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\\n{3,}", "\\n\\n", text)
    return text.strip()


def split_documents(text: str):
    chunks = re.split(r"\\n\\s*\\n", text)
    return [clean_text(x) for x in chunks if clean_text(x)]


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Prepare a clean, deduplicated APPLE SEED 0.5 corpus.")
    parser.add_argument("--input", type=Path, default=TRAIN_TEXT)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "train.txt")
    parser.add_argument("--min_chars", type=int, default=40)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input text not found: {args.input}")

    raw = args.input.read_text(encoding="utf-8", errors="replace")
    docs = split_documents(raw)
    seen = set()
    kept = []
    duplicate_count = 0
    short_count = 0

    for doc in docs:
        if len(doc) < args.min_chars:
            short_count += 1
            continue
        key = fingerprint(doc)
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        kept.append(doc)

    if not kept:
        raise ValueError("No documents remain. Lower --min_chars or provide a larger corpus.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\\n\\n".join(kept) + "\\n", encoding="utf-8")

    print("APPLE SEED 0.5 corpus preparation complete")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Documents: {len(docs)} -> {len(kept)}")
    print(f"Removed duplicates: {duplicate_count}")
    print(f"Removed short chunks (<{args.min_chars} chars): {short_count}")
    print(f"Characters: {sum(map(len, kept)):,}")
    print(f"Bytes: {args.output.stat().st_size:,}")


if __name__ == "__main__":
    main()
