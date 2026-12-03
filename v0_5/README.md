# APPLE SEED 0.5 Development Plan

## Goal

Build a substantially improved Korean text model while preserving the 0.4 baseline. The 0.5 work is isolated on the `v0.5-development` branch and must not overwrite 0.4 checkpoints, tokenizer files, data, or scripts.

## Why 0.4 needs a different approach

The 0.4 model is a character-level decoder-only Transformer with about 5.34M parameters and a context length of 256 characters. It was trained from scratch on general Korean text. Its low validation loss does not demonstrate reliable question answering or conversational ability. The repeated and incoherent generations indicate that changing sampling settings alone will not solve the core issue.

## 0.5 core upgrades

1. **Subword tokenizer**: replace character-level tokenization with a trained subword tokenizer so common Korean word pieces can be represented efficiently and the model can use its context window more effectively.
2. **Improved Transformer blocks**: evaluate modern, stable components such as RoPE positional embeddings, RMSNorm, and SwiGLU feed-forward layers.
3. **Longer context**: increase context length only after measuring GPU memory and training stability on Kaggle T4.
4. **Better data pipeline**: deduplicate and quality-filter Korean text; keep source metadata; separate training and validation documents before tokenization to reduce leakage.
5. **Conversation/instruction stage**: build a separately validated question-answer / instruction dataset and fine-tuning stage. General textbook prose alone is not enough to teach reliable assistant behavior.
6. **Training reliability**: add resumable checkpoints, optimizer state saving, reproducible seeds, validation tracking, and clear versioned output paths.
7. **Evaluation**: use a fixed Korean test set covering sentence continuation, factual questions, instruction following, coherence, and repetition. Compare 0.4 and 0.5 using the same prompts and settings.

## Initial compute target

Kaggle Tesla T4 is the first target. Start with a conservative model configuration and run a smoke test before full training. Do not assume two T4 GPUs are automatically combined. Scale model size only when a measured memory test succeeds.

## Proposed isolated paths

- Code: `v0_5/`
- Raw/clean text: `data/v0.5/`
- Tokenizer: `checkpoints/v0.5/tokenizer.json`
- Checkpoints: `checkpoints/v0.5/`
- Evaluation: `evaluation/v0.5/`

## Acceptance criteria

- 0.4 files and checkpoints remain unchanged.
- A clean environment can run the 0.5 data/tokenizer/model smoke test.
- Training can resume from a checkpoint without losing optimizer progress.
- Validation loss is reported separately from held-out generation evaluations.
- The model demonstrates measurable improvement on the fixed Korean evaluation set; a lower loss alone is not sufficient.

## Development sequence

1. Establish the isolated 0.5 branch and specification.
2. Implement and test tokenizer + model architecture.
3. Implement clean data preparation and fixed evaluation prompts.
4. Implement resumable training and checkpoint versioning.
5. Run a short Kaggle smoke training.
6. Tune model size and complete training only after the smoke run passes.
7. Add instruction fine-tuning only when suitable licensed, high-quality data is prepared.
