import hashlib
import re
from pathlib import Path

from datasets import load_dataset

OUTPUT_PATH = Path("data/train.txt")

SOURCES = [
    ("tiny-textbooks", 1200),
    ("claude_evol", 500),
    ("ko_wikidata", 500),
]

MAX_CHARS_PER_SAMPLE = 1800
MIN_CHARS_PER_SAMPLE = 80


def clean_text(value):
    if not isinstance(value, str):
        return ""
    value = value.replace("\\r", "\\n")
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"[ \\t]+", " ", value)
    value = re.sub(r"\\n{3,}", "\\n\\n", value)
    value = value.strip()
    if len(value) > MAX_CHARS_PER_SAMPLE:
        value = value[:MAX_CHARS_PER_SAMPLE]
    return value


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
        for row in dataset:
            text = clean_text(row.get("text", ""))
            if len(text) < MIN_CHARS_PER_SAMPLE:
                continue

            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in seen:
                continue

            seen.add(digest)
            collected.append(text)
            accepted += 1

            if accepted >= limit:
                break

        print(f"  collected: {accepted:,}")

    if not collected:
        raise RuntimeError("No usable text was collected from the selected datasets.")

    OUTPUT_PATH.write_text("\\n\\n".join(collected) + "\\n", encoding="utf-8")
    total_chars = sum(len(item) for item in collected)
    print(f"Saved {len(collected):,} examples / {total_chars:,} characters to {OUTPUT_PATH}")
    print("Dataset license: Apache-2.0. Keep this source information with the project.")


if __name__ == "__main__":
    main()
