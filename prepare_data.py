import hashlib
import re
import unicodedata
from pathlib import Path

from datasets import load_dataset

OUTPUT_PATH = Path("data/train-v0.4.txt")

SOURCES = [
    ("tiny-textbooks", 1800),
    ("claude_evol", 900),
    ("ko_wikidata", 900),
]

MAX_CHARS_PER_SAMPLE = 2400
MIN_CHARS_PER_SAMPLE = 100
MIN_KOREAN_RATIO = 0.12


def clean_text(value):
    if not isinstance(value, str):
        return ""

    value = unicodedata.normalize("NFKC", value)
    value = value.replace("\r", "\n")
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", value)
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r" *\n *", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    value = re.sub(r"(.)\1{7,}", r"\1\1\1", value)
    value = value.strip()

    if len(value) > MAX_CHARS_PER_SAMPLE:
        value = value[:MAX_CHARS_PER_SAMPLE].rsplit(" ", 1)[0].strip()

    return value


def korean_ratio(text):
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    korean = sum("\uac00" <= char <= "\ud7a3" for char in letters)
    return korean / len(letters)


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    collected = []

    for subset, limit in SOURCES:
        print(f"Loading {subset}: up to {limit:,} examples")
        dataset = load_dataset(
            "maywell/korean_textbooks",
            subset,
            split="train",
            streaming=True,
        )

        accepted = 0
        scanned = 0
        for row in dataset:
            scanned += 1
            text = clean_text(row.get("text", ""))

            if len(text) < MIN_CHARS_PER_SAMPLE:
                continue
            if korean_ratio(text) < MIN_KOREAN_RATIO:
                continue

            digest = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
            if digest in seen:
                continue

            seen.add(digest)
            collected.append(text)
            accepted += 1

            if accepted >= limit:
                break

        print(f"  scanned: {scanned:,} / collected: {accepted:,}")

    if not collected:
        raise RuntimeError("No usable Korean text was collected.")

    OUTPUT_PATH.write_text("\n\n".join(collected) + "\n", encoding="utf-8")
    total_chars = sum(len(item) for item in collected)
    print(f"Saved {len(collected):,} examples / {total_chars:,} characters to {OUTPUT_PATH}")
    print("Source dataset: maywell/korean_textbooks (Apache-2.0)")
    print("The 0.4 data file is separate from the 0.3 training data.")


if __name__ == "__main__":
    main()
