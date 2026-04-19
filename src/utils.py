import json
import random
from pathlib import Path

import numpy as np
import yaml


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_vocab(data_dir: str) -> list[str]:
    # Returns the vocab as a list; the list index IS the token ID.
    path = Path(data_dir) / "vocab.json"
    return json.loads(path.read_text(encoding="utf-8"))


def set_seed(seed: int) -> None:
    # Seeds Python, NumPy, and PyTorch (CPU + all GPUs) for reproducibility.
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
