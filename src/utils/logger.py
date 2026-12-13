"""Cấu hình logging thống nhất cho toàn dự án."""

import logging
import sys
from pathlib import Path
from typing import Optional

from src.utils.paths import LOGS_DIR


def get_logger(
    name: str,
    log_file: Optional[Path] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Tạo hoặc lấy logger với format thống nhất ra console và (tùy chọn) file."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def get_default_log_file(module_name: str) -> Path:
    """Trả về đường dẫn file log mặc định trong thư mục logs/."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = module_name.replace(".", "_")
    return LOGS_DIR / f"{safe_name}.log"

