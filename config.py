MODEL_CONFIG = {
    "block_size": 256,
    "n_layer": 6,
    "n_head": 8,
    "n_embd": 256,
    "dropout": 0.1,
}

TRAIN_CONFIG = {
    "batch_size": 16,
    "max_iters": 8000,
    "eval_interval": 400,
    "eval_iters": 20,
    "learning_rate": 1.5e-4,
    "min_learning_rate": 2e-5,
    "warmup_iters": 200,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "train_split": 0.98,
    "seed": 42,
}

DATA_PATH = "data/train-v0.4.txt"
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_PATH = "checkpoints/seed-v0.4.pt"
BEST_CHECKPOINT_PATH = "checkpoints/seed-v0.4-best.pt"
TOKENIZER_PATH = "checkpoints/tokenizer-v0.4.json"
