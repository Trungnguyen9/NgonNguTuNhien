"""Quản lý random seed để đảm bảo khả năng tái lập kết quả thực nghiệm."""

import os
import random

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Thiết lập random seed cho Python, NumPy và PyTorch (nếu đã cài đặt)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

