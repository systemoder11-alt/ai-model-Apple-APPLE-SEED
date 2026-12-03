import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from v0_5.config import MODEL_CONFIG
from v0_5.model import AppleSeed05


def main():
    torch.manual_seed(42)
    model = AppleSeed05(**MODEL_CONFIG)
    params = sum(p.numel() for p in model.parameters())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    sample = torch.randint(0, MODEL_CONFIG["vocab_size"], (1, 32), device=device)
    logits, loss = model(sample, sample)
    loss.backward()
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Parameters: {params:,}")
    print(f"Output shape: {tuple(logits.shape)}")
    print(f"Smoke test loss: {loss.item():.4f}")
    print("APPLE SEED 0.5 model smoke test passed.")


if __name__ == "__main__":
    main()
