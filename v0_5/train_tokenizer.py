import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from v0_5.config import TRAIN_TEXT, TOKENIZER_PREFIX, MODEL_CONFIG
from v0_5.tokenizer import AppleSeedTokenizer


def main():
    if not TRAIN_TEXT.exists():
        raise FileNotFoundError(
            f"Training text not found: {TRAIN_TEXT}. Prepare the 0.5 data file first."
        )
    tokenizer = AppleSeedTokenizer.train(
        TRAIN_TEXT,
        TOKENIZER_PREFIX,
        MODEL_CONFIG["vocab_size"],
    )
    print(f"Tokenizer vocabulary: {tokenizer.vocab_size}")
    print(f"Tokenizer model: {TOKENIZER_PREFIX}.model")
    print(f"Tokenizer vocab: {TOKENIZER_PREFIX}.vocab")


if __name__ == "__main__":
    main()
