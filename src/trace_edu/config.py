from pathlib import Path
import random

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=ROOT / "config" / "params.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
