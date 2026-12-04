import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "v0.5-clean"
SUPPORTED = {".txt", ".csv", ".jsonl", ".ndjson"}
DISCUSSION_RE = re.compile(r"(?im)(?:^|\\s)\\*{0,2}(?:Phi|Epsilon)\\*{0,2}\\s*:")
SENTENCE_RE = re.compile(r"(?<=[.!?。！？])\\s+|\\n+")


def clean_text(value):
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFKC", value)
    value = value.replace("\\x00", " ")
    value = re.sub(r"[\\u200b-\\u200f\\ufeff]", "", value)
    value = re.sub(r"[ \\t]+", " ", value)
    value = re.sub(r"\\n{3,}", "\\n\\n", value)
    return value.strip()


def split_document(text, min_chars):
    parts = re.split(r"\\n\\s*\\n", text)
    return [p.strip() for p in parts if len(p.strip()) >= min_chars]


def is_repetitive(text, threshold=0.4, min_sentences=5):
    sentences = [s.strip() for s in SENTENCE_RE.split(text) if len(s.strip()) >= 12]
    if len(sentences) < min_sentences:
        return False
    normalized = [re.sub(r"\\s+", " ", s).casefold() for s in sentences]
    counts = Counter(normalized)
    repeated = sum(count for count in counts.values() if count > 1)
    return repeated / len(normalized) >= threshold


def read_txt(path, field):
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    yield from re.split(r"\\n\\s*\\n", text)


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
                value = "\\n\\n".join(str(x) for x in value if isinstance(x, str))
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
    parser = argparse.ArgumentParser(description="Prepare a filtered, license-tracked Korean corpus for APPLE SEED 0.5.")
    parser.add_argument("--manifest", required=True, help="Path to sources.json")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT), help="New output directory; defaults to data/v0.5-clean.")
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-discussions", action="store_true", help="Do not quarantine Phi/Epsilon discussion documents.")
    parser.add_argument("--repeat-threshold", type=float, default=0.4, help="Repeated-sentence ratio for filtering.")
    parser.add_argument("--repeat-min-sentences", type=int, default=5)
    args = parser.parse_args()

    if not 0.0 < args.val_ratio < 0.5:
        raise ValueError("--val-ratio must be between 0 and 0.5")
    if not 0.0 <= args.repeat_threshold <= 1.0:
        raise ValueError("--repeat-threshold must be between 0 and 1")
    if args.min_chars < 1 or args.repeat_min_sentences < 2:
        raise ValueError("Character and sentence limits are invalid.")

    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir == (ROOT / "data" / "v0.5").resolve():
        raise ValueError("Refusing to overwrite the original data/v0.5 directory.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}. Choose a new --output-dir.")

    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = manifest.get("sources", [])
    if not sources:
        raise ValueError("sources.json must contain a non-empty 'sources' list.")

    documents = []
    quarantined = []
    source_report = []
    seen = set()
    duplicate_count = 0
    short_count = 0
    repetitive_count = 0

    for source in sources:
        required = ["name", "path", "license", "source_url", "license_url", "permitted_use"]
        missing = [key for key in required if not source.get(key)]
        if missing:
            raise ValueError(f"Source entry missing required fields: {missing}")
        before = len(documents)
        source_discussions = 0
        source_repetitive = 0
        source_duplicates = 0
        source_short = 0

        for raw_doc in load_records(source):
            chunks = split_document(raw_doc, args.min_chars)
            if not chunks and len(raw_doc) < args.min_chars:
                short_count += 1
                source_short += 1
            for chunk in chunks:
                record = {
                    "text": chunk,
                    "source": source["name"],
                    "license": source["license"],
                    "source_url": source["source_url"],
                    "license_url": source["license_url"],
                    "permitted_use": source["permitted_use"],
                }
                if not args.keep_discussions and DISCUSSION_RE.search(chunk):
                    quarantined.append(record)
                    source_discussions += 1
                    continue
                if is_repetitive(chunk, args.repeat_threshold, args.repeat_min_sentences):
                    repetitive_count += 1
                    source_repetitive += 1
                    continue
                digest = hashlib.sha256(chunk.casefold().encode("utf-8")).hexdigest()
                if digest in seen:
                    duplicate_count += 1
                    source_duplicates += 1
                    continue
                seen.add(digest)
                documents.append(record)

        source_report.append({
            "name": source["name"],
            "license": source["license"],
            "source_url": source["source_url"],
            "license_url": source["license_url"],
            "permitted_use": source["permitted_use"],
            "documents_added": len(documents) - before,
            "discussion_documents_quarantined": source_discussions,
            "repetitive_documents_removed": source_repetitive,
            "duplicates_removed": source_duplicates,
            "short_records_removed": source_short,
        })

    if len(documents) < 2:
        raise ValueError(f"Only {len(documents)} usable documents. Add more licensed data before training.")

    random.Random(args.seed).shuffle(documents)
    val_count = max(1, int(len(documents) * args.val_ratio))
    val_docs = documents[:val_count]
    train_docs = documents[val_count:]
    output_dir.mkdir(parents=True, exist_ok=True)

    def write_text(path, rows):
        with path.open("w", encoding="utf-8", newline="\\n") as f:
            for row in rows:
                f.write(row["text"].replace("\\n", " ").strip() + "\\n")

    write_text(output_dir / "train.txt", train_docs)
    write_text(output_dir / "val.txt", val_docs)
    quarantine_path = output_dir / "discussion_quarantine.jsonl"
    with quarantine_path.open("w", encoding="utf-8") as f:
        for row in quarantined:
            f.write(json.dumps(row, ensure_ascii=False) + "\\n")

    report = {
        "project": "APPLE SEED 0.5 clean corpus",
        "warning": "Check each source's license and permitted_use before training or publishing any model or dataset.",
        "seed": args.seed,
        "min_chars": args.min_chars,
        "validation_ratio": args.val_ratio,
        "discussion_filter_enabled": not args.keep_discussions,
        "discussion_documents_quarantined": len(quarantined),
        "repetitive_documents_removed": repetitive_count,
        "duplicates_removed": duplicate_count,
        "short_records_removed": short_count,
        "documents_total": len(documents),
        "documents_train": len(train_docs),
        "documents_validation": len(val_docs),
        "characters_train": sum(len(x["text"]) for x in train_docs),
        "characters_validation": sum(len(x["text"]) for x in val_docs),
        "sources": source_report,
    }
    (output_dir / "corpus_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("APPLE SEED 0.5 clean corpus preparation complete")
    print(f"Usable documents: {len(documents):,} | train={len(train_docs):,} | validation={len(val_docs):,}")
    print(f"Discussion documents quarantined: {len(quarantined):,}")
    print(f"Repetitive documents removed: {repetitive_count:,}")
    print(f"Duplicates removed: {duplicate_count:,}")
    print(f"Short records removed: {short_count:,}")
    print(f"Train characters: {report['characters_train']:,}")
    print(f"Validation characters: {report['characters_validation']:,}")
    print(f"Output: {output_dir}")
    print("Created: train.txt, val.txt, discussion_quarantine.jsonl, corpus_manifest.json")


if __name__ == "__main__":
    main()
