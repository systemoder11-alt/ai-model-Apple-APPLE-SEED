# APPLE SEED 0.5 Dialogue Upgrade

This pipeline creates two isolated fine-tuning datasets. It does not modify the existing clean corpus, tokenizer, model code, or checkpoints.

## Input formats

1. Stories: UTF-8 TXT. Separate stories with a blank line. If the file has no blank lines, each non-empty line is treated as one story.
2. Dialogues: UTF-8 JSONL, one object per line:
   {"user": "안녕!", "assistant": "안녕하세요. 무엇을 도와드릴까요?"}

Use only datasets whose license and permitted use you have checked. The existing Korean textbook dataset's license was not confirmed in the earlier preparation, so do not publish or redistribute its content or a model trained on it until its terms are verified.

## 1. Prepare files in Kaggle

Put the files somewhere under /kaggle/working, for example:

- /kaggle/working/apple_seed_extra/stories.txt
- /kaggle/working/apple_seed_extra/dialogues.jsonl

The files can be larger datasets. Keep one JSON object per dialogue line.

## 2. Build both stages

Run from the repository root:

```python
!python v0_5/prepare_dialogue_upgrade.py \
  --base-dir data/v0.5-clean \
  --stories /kaggle/working/apple_seed_extra/stories.txt \
  --dialogue /kaggle/working/apple_seed_extra/dialogues.jsonl \
  --output-dir data/v0.5-dialogue-upgrade
```

The script creates:

- data/v0.5-dialogue-upgrade/story_stage/train.txt
- data/v0.5-dialogue-upgrade/story_stage/val.txt
- data/v0.5-dialogue-upgrade/dialogue_stage/train.txt
- data/v0.5-dialogue-upgrade/dialogue_stage/val.txt
- data/v0.5-dialogue-upgrade/dataset_manifest.json

The story stage mixes stories with a small sample of the existing clean corpus. The dialogue stage mixes question-answer records with samples of stories and the existing clean corpus to reduce forgetting. Validation data is split separately and never sampled from training records.

## 3. Story fine-tuning

The existing best checkpoint is used as the starting point. The output checkpoint directory is new:

```python
!python v0_5/train.py \
  --data-dir data/v0.5-dialogue-upgrade/story_stage \
  --checkpoint-dir checkpoints/v0.5-story-stage \
  --resume checkpoints/v0.5-clean-test/seed-v0.5-best.pt \
  --max-iters 2400 \
  --batch-size 2 \
  --grad-accum 4 \
  --eval-interval 100 \
  --eval-iters 10
```

## 4. Dialogue fine-tuning

After the story stage completes, start the dialogue stage from its best checkpoint:

```python
!python v0_5/train.py \
  --data-dir data/v0.5-dialogue-upgrade/dialogue_stage \
  --checkpoint-dir checkpoints/v0.5-dialogue-stage \
  --resume checkpoints/v0.5-story-stage/seed-v0.5-best.pt \
  --max-iters 2900 \
  --batch-size 2 \
  --grad-accum 4 \
  --eval-interval 100 \
  --eval-iters 10
```

The existing tokenizer must be kept unchanged for both stages because the starting checkpoint was trained with it. Do not pass `--no-resume`.

## 5. Important checks

- First inspect dataset_manifest.json and a random sample of both stage datasets.
- Run a short smoke fine-tune before committing to the full stage.
- Compare generation on the same fixed prompts before and after each stage.
- Validation loss from different datasets is not directly comparable; use generation tests as well.
- Kaggle sessions are temporary. Download the checkpoint directories before the session ends.
