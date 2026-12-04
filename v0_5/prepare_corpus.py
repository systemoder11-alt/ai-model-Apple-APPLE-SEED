import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "v0.5"
SUPPORTED = {".txt", ".csv", ".jsonl", ".ndjson"}


def clean_text(value):
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFKC", value)
    value = value.replace("\x00", " ")
    value = re.sub(r"[\u200b-\u200f\ufeff]", "", value)
    value = re.sub(r"[ \t]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def split_document(text, min_chars):
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if len(p.strip()) >= min_chars]


def read_txt(path, field):
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    for doc in re.split(r"\n\s*\n", text):
        yield doc


def read_csv(path, field):
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or field not in reader.fieldnames:
            raise ValueError(f"{path}: CSV text_field '{field}' not found. Columns: {reader.fieldnames}")
        for row in reader:
            yield row.get(field, "")


def read_jsonl(path, field):
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                print(f"Skip invalid JSON: {path}:{line_no}")
                continue
            value = row
            for key in field.split("."):
                value = value.get(key) if isinstance(value, dict) else None
            if isinstance(value, list):
                value = "\n\n".join(str(x) for x in value if isinstance(x, str))
            yield value


def load_records(source):
    path = Path(source["path"]).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Source file not found: {path}")
    ext = path.suffix.lower()
    field = source.get("text_field", "text")
    if ext == ".txt":
        iterator = read_txt(path, field)
    elif ext == ".csv":
        iterator = read_csv(path, field)
    elif ext in {".jsonl", ".ndjson"}:
        iterator = read_jsonl(path, field)
    else:
        raise ValueError(f"Unsupported format: {ext}. Use TXT, CSV, or JSONL.")
    for raw in iterator:
        text = clean_text(raw)
        if text:
            yield text


def main():
    parser = argparse.ArgumentParser(description="Prepare a license-tracked Korean text corpus for APPLE SEED 0.5.")
    parser.add_argument("--manifest", required=True, help="Path to sources.json")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0.0 < args.val_ratio < 0.5:
        raise ValueError("--val-ratio must be between 0 and 0.5")

    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = manifest.get("sources", [])
    if not sources:
        raise ValueError("sources.json must contain a non-empty 'sources' list.")

    documents = []
    source_report = []
    seen = set()
    duplicate_count = 0
    short_count = 0

    for source in sources:
        required = ["name", "path", "license", "source_url", "license_url", "permitted_use"]
        missing = [key for key in required if not source.get(key)]
        if missing:
            raise ValueError(f"Source entry missing required fields: {missing}")
        before = len(documents)
        for raw_doc in load_records(source):
            chunks = split_document(raw_doc, args.min_chars)
            if not chunks and len(raw_doc) < args.min_chars:
                short_count += 1
            for chunk in chunks:
                digest = hashlib.sha256(chunk.casefold().encode("utf-8")).hexdigest()
                if digest in seen:
                    duplicate_count += 1
                    continue
                seen.add(digest)
                documents.append({
                    "text": chunk,
                    "source": source["name"],
                    "license": source["license"],
                    "source_url": source["source_url"],
                    "license_url": source["license_url"],
                    "permitted_use": source["permitted_use"],
                })
        source_report.append({
            "name": source["name"],
            "license": source["license"],
            "source_url": source["source_url"],
            "license_url": source["license_url"],
            "permitted_use": source["permitted_use"],
            "documents_added": len(documents) - before,
        })

    if len(documents) < 2:
        raise ValueError(f"Only {len(documents)} usable documents. Add more licensed data before training.")

    random.Random(args.seed).shuffle(documents)
    val_count = max(1, int(len(documents) * args.val_ratio))
    val_docs = documents[:val_count]
    train_docs = documents[val_count:]

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    def write_text(path, rows):
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(row["text"].replace("\n", " ").strip() + "\n")

    train_path = output_dir / "train.txt"
    val_path = output_dir / "val.txt"
    write_text(train_path, train_docs)
    write_text(val_path, val_docs)

    report = {
        "project": "APPLE SEED 0.5",
        "warning": "Check each source's license and permitted_use before training or publishing any model or dataset.",
        "seed": args.seed,
        "min_chars": args.min_chars,
        "validation_ratio": args.val_ratio,
        "documents_total": len(documents),
        "documents_train": len(train_docs),
        "documents_validation": len(val_docs),
        "duplicates_removed": duplicate_count,
        "short_records_removed": short_count,
        "characters_train": sum(len(x["text"]) for x in train_docs),
        "characters_validation": sum(len(x["text"]) for x in val_docs),
        "sources": source_report,
    }
    (output_dir / "corpus_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("APPLE SEED 0.5 corpus preparation complete")
    print(f"Documents: {len(documents):,} total | {len(train_docs):,} train | {len(val_docs):,} validation")
    print(f"Duplicates removed: {duplicate_count:,}")
    print(f"Short records removed: {short_count:,}")
    print(f"Train characters: {report['characters_train']:,}")
    print(f"Validation characters: {report['characters_validation']:,}")
    print(f"Output: {output_dir.resolve()}")
    print("Created: train.txt, val.txt, corpus_manifest.json")


if __name__ == "__main__":
    main()
