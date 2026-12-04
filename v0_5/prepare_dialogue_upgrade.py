import argparse
import json
import random
import re
import unicodedata
from pathlib import Path


def clean(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\\x00", " ")
    text = re.sub(r"[\u200b-\u200f\ufeff]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def read_text_documents(path, min_chars):
    path = Path(path)
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    raw = raw.replace("\\r\\n", "\\n").replace("\\r", "\\n")
    raw = raw.replace("\\n", "\n")
    chunks = re.split(r"\n\s*\n", raw)
    if len(chunks) == 1:
        chunks = raw.splitlines()
    return [clean(x) for x in chunks if len(clean(x)) >= min_chars]


def read_dialogue_documents(path, min_chars):
    records = []
    with Path(path).open("r", encoding="utf-8-sig", errors="replace") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                print(f"[skip] Invalid JSON at {path}:{line_no}")
                continue
            user = clean(item.get("user", ""))
            assistant = clean(item.get("assistant", ""))
            if len(user) < 2 or len(assistant) < 2:
                continue
            if len(user) + len(assistant) < min_chars:
                continue
            records.append(f"사용자: {user}\n어시스턴트: {assistant}")
    return records


def split_items(items, val_ratio, seed):
    items = list(items)
    random.Random(seed).shuffle(items)
    if len(items) < 2:
        raise ValueError("각 신규 데이터셋에는 최소 2개 이상의 문서가 필요합니다.")
    count = max(1, int(len(items) * val_ratio))
    return items[count:], items[:count]


def sample_replay(items, count, seed):
    if not items or count <= 0:
        return []
    rng = random.Random(seed)
    return rng.sample(items, min(count, len(items)))


def write_split(output_dir, train, val):
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.txt", train), ("val.txt", val)):
        with (output_dir / name).open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                normalized = re.sub(r"\s+", " ", row).strip()
                f.write(normalized + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Build isolated APPLE SEED 0.5 story and dialogue fine-tuning datasets."
    )
    parser.add_argument("--base-dir", required=True, help="Existing clean corpus with train.txt and val.txt.")
    parser.add_argument("--stories", required=True, help="Licensed Korean story TXT file; paragraphs separated by blank lines.")
    parser.add_argument("--dialogue", required=True, help="Licensed JSONL with one {\"user\": ..., \"assistant\": ...} record per line.")
    parser.add_argument("--output-dir", default="data/v0.5-dialogue-upgrade")
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--base-replay-ratio", type=float, default=0.25)
    parser.add_argument("--story-replay-ratio", type=float, default=0.25)
    parser.add_argument("--min-chars", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0 < args.val_ratio < 0.5:
        raise ValueError("--val-ratio must be between 0 and 0.5")
    if args.base_replay_ratio < 0 or args.story_replay_ratio < 0:
        raise ValueError("Replay ratios cannot be negative.")

    base_dir = Path(args.base_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")

    base_train_path = base_dir / "train.txt"
    base_val_path = base_dir / "val.txt"
    if not base_train_path.exists() or not base_val_path.exists():
        raise FileNotFoundError("base-dir must contain train.txt and val.txt")

    base_train = read_text_documents(base_train_path, args.min_chars)
    base_val = read_text_documents(base_val_path, args.min_chars)
    stories = read_text_documents(args.stories, args.min_chars)
    dialogues = read_dialogue_documents(args.dialogue, args.min_chars)

    if len(base_train) < 2 or len(base_val) < 1:
        raise ValueError("Base corpus is empty or too small.")
    if len(stories) < 2:
        raise ValueError(f"Not enough story documents: {len(stories)}")
    if len(dialogues) < 2:
        raise ValueError(f"Not enough dialogue records: {len(dialogues)}")

    story_train, story_val = split_items(stories, args.val_ratio, args.seed)
    dialogue_train, dialogue_val = split_items(dialogues, args.val_ratio, args.seed + 1)

    story_replay_train = sample_replay(
        base_train, int(len(story_train) * args.base_replay_ratio), args.seed + 2
    )
    story_replay_val = sample_replay(
        base_val, max(1, int(len(story_val) * args.base_replay_ratio)), args.seed + 3
    )
    story_stage_train = story_train + story_replay_train
    story_stage_val = story_val + story_replay_val
    random.Random(args.seed + 4).shuffle(story_stage_train)
    random.Random(args.seed + 5).shuffle(story_stage_val)

    dialogue_base_train = sample_replay(
        base_train, int(len(dialogue_train) * args.base_replay_ratio), args.seed + 6
    )
    dialogue_story_train = sample_replay(
        story_train, int(len(dialogue_train) * args.story_replay_ratio), args.seed + 7
    )
    dialogue_base_val = sample_replay(
        base_val, max(1, int(len(dialogue_val) * args.base_replay_ratio)), args.seed + 8
    )
    dialogue_story_val = sample_replay(
        story_val, max(1, int(len(dialogue_val) * args.story_replay_ratio)), args.seed + 9
    )
    dialogue_stage_train = dialogue_train + dialogue_base_train + dialogue_story_train
    dialogue_stage_val = dialogue_val + dialogue_base_val + dialogue_story_val
    random.Random(args.seed + 10).shuffle(dialogue_stage_train)
    random.Random(args.seed + 11).shuffle(dialogue_stage_val)

    write_split(output_dir / "story_stage", story_stage_train, story_stage_val)
    write_split(output_dir / "dialogue_stage", dialogue_stage_train, dialogue_stage_val)

    report = {
        "project": "APPLE SEED 0.5 dialogue upgrade",
        "warning": "Use only data whose license and permitted use have been verified. Keep this dataset and its checkpoints separate from the original 0.5 run.",
        "base_dir": str(base_dir),
        "stories_file": str(Path(args.stories).resolve()),
        "dialogue_file": str(Path(args.dialogue).resolve()),
        "base_train_documents": len(base_train),
        "base_validation_documents": len(base_val),
        "story_documents": len(stories),
        "dialogue_records": len(dialogues),
        "story_stage": {
            "train_documents": len(story_stage_train),
            "validation_documents": len(story_stage_val),
            "new_story_train": len(story_train),
            "base_replay_train": len(story_replay_train),
        },
        "dialogue_stage": {
            "train_documents": len(dialogue_stage_train),
            "validation_documents": len(dialogue_stage_val),
            "new_dialogue_train": len(dialogue_train),
            "base_replay_train": len(dialogue_base_train),
            "story_replay_train": len(dialogue_story_train),
        },
        "seed": args.seed,
        "validation_ratio": args.val_ratio,
        "base_replay_ratio": args.base_replay_ratio,
        "story_replay_ratio": args.story_replay_ratio,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("APPLE SEED 0.5 dialogue upgrade datasets created")
    print(f"Base documents: train={len(base_train):,} | val={len(base_val):,}")
    print(f"Story documents: {len(stories):,}")
    print(f"Dialogue records: {len(dialogues):,}")
    print(f"Story stage: train={len(story_stage_train):,} | val={len(story_stage_val):,}")
    print(f"Dialogue stage: train={len(dialogue_stage_train):,} | val={len(dialogue_stage_val):,}")
    print(f"Output: {output_dir}")
    print("Created: story_stage/, dialogue_stage/, dataset_manifest.json")


if __name__ == "__main__":
    main()
