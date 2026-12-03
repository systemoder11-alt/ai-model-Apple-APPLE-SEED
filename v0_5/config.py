from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT.parent / "data" / "v0.5"
CHECKPOINT_DIR = ROOT.parent / "checkpoints" / "v0.5"
TOKENIZER_DIR = CHECKPOINT_DIR / "tokenizer"
TOKENIZER_PREFIX = TOKENIZER_DIR / "apple_seed_ko"
TRAIN_TEXT = DATA_DIR / "train.txt"
MODEL_CONFIG = {
    "vocab_size": 4000,
    "block_size": 512,
    "n_layer": 8,
    "n_head": 8,
    "n_embd": 512,
    "dropout": 0.0,
}
TRAIN_CONFIG = {
    "batch_size": 4,
    "max_iters": 6000,
    "eval_interval": 300,
    "eval_iters": 10,
    "learning_rate": 2e-4,
    "min_learning_rate": 2e-5,
    "warmup_iters": 200,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "train_split": 0.98,
    "seed": 42,
    "gradient_accumulation_steps": 4,
}
