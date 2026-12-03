MODEL_CONFIG = {
    "block_size": 192,
    "n_layer": 4,
    "n_head": 4,
    "n_embd": 160,
    "dropout": 0.1,
}

TRAIN_CONFIG = {
    "batch_size": 16,
    "max_iters": 4000,
    "eval_interval": 200,
    "eval_iters": 10,
    "learning_rate": 2e-4,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "train_split": 0.95,
    "seed": 42,
}

DATA_PATH = "data/train.txt"
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_PATH = "checkpoints/seed-v0.3.pt"
TOKENIZER_PATH = "checkpoints/tokenizer.json"
