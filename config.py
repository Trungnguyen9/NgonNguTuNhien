"""Cấu hình tập trung cho toàn bộ dự án VietPara."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import yaml

from src.utils.paths import (
    COMPARISON_RESULTS_DIR,
    CONFIGS_DIR,
    DATA_DIR,
    LOGS_DIR,
    MODELS_DIR,
    NOTEBOOKS_DIR,
    PHOBERT_MODEL_DIR,
    PHOBERT_RESULTS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    REPORTS_DIR,
    RESULTS_DIR,
    TFIDF_COSINE_MODEL_DIR,
    TFIDF_COSINE_RESULTS_DIR,
    TFIDF_SVM_MODEL_DIR,
    TFIDF_SVM_RESULTS_DIR,
    ensure_project_directories,
)

LABEL_MAP: Dict[int, str] = {
    0: "Non-paraphrase",
    1: "Paraphrase",
}

LABEL_MAP_VI: Dict[int, str] = {
    0: "Không tương đương ngữ nghĩa (Non-paraphrase)",
    1: "Tương đương ngữ nghĩa (Paraphrase)",
}


def load_yaml_config(path: Path) -> Dict[str, Any]:
    """Đọc file cấu hình YAML trả về dictionary."""
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


@dataclass
class ProjectConfig:
    """Đối tượng cấu hình tổng hợp từ YAML và đường dẫn chuẩn."""

    project_root: Path = PROJECT_ROOT
    data_config_path: Path = CONFIGS_DIR / "data_config.yaml"
    model_config_path: Path = CONFIGS_DIR / "model_config.yaml"
    data: Dict[str, Any] = field(default_factory=dict)
    model: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ensure_project_directories()
        if not self.data and self.data_config_path.exists():
            self.data = load_yaml_config(self.data_config_path)
        if not self.model and self.model_config_path.exists():
            self.model = load_yaml_config(self.model_config_path)

    @property
    def random_seed(self) -> int:
        return int(self.model.get("random_seed", self.data.get("dataset", {}).get("random_seed", 42)))


def get_config() -> ProjectConfig:
    """Khởi tạo và trả về ProjectConfig mặc định."""
    return ProjectConfig()


__all__ = [
    "PROJECT_ROOT",
    "CONFIGS_DIR",
    "DATA_DIR",
    "RAW_DATA_DIR",
    "PROCESSED_DATA_DIR",
    "MODELS_DIR",
    "TFIDF_COSINE_MODEL_DIR",
    "TFIDF_SVM_MODEL_DIR",
    "PHOBERT_MODEL_DIR",
    "RESULTS_DIR",
    "TFIDF_COSINE_RESULTS_DIR",
    "TFIDF_SVM_RESULTS_DIR",
    "PHOBERT_RESULTS_DIR",
    "COMPARISON_RESULTS_DIR",
    "REPORTS_DIR",
    "NOTEBOOKS_DIR",
    "LOGS_DIR",
    "LABEL_MAP",
    "LABEL_MAP_VI",
    "ProjectConfig",
    "get_config",
    "load_yaml_config",
]

