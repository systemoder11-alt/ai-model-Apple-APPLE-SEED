MODEL_CONFIG = {
    "block_size": 128,
    "n_layer": 4,
    "n_head": 4,
    "n_embd": 128,
    "dropout": 0.1,
}

TRAIN_CONFIG = {
    "batch_size": 32,
    "max_iters": 500,
    "eval_interval": 50,
    "eval_iters": 10,
    "learning_rate": 3e-4,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "train_split": 0.9,
    "seed": 42,
}

DATA_PATH = "data/train.txt"
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_PATH = "checkpoints/seed-v0.1.pt"
TOKENIZER_PATH = "checkpoints/tokenizer.json"
