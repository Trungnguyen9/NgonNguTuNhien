"""Quản lý đường dẫn tập trung cho dự án VietPara bằng pathlib."""

from pathlib import Path

# Thư mục gốc của dự án (nơi chứa config.py)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

MODELS_DIR: Path = PROJECT_ROOT / "models"
TFIDF_COSINE_MODEL_DIR: Path = MODELS_DIR / "tfidf_cosine"
TFIDF_SVM_MODEL_DIR: Path = MODELS_DIR / "tfidf_svm"
PHOBERT_MODEL_DIR: Path = MODELS_DIR / "phobert"

RESULTS_DIR: Path = PROJECT_ROOT / "results"
TFIDF_COSINE_RESULTS_DIR: Path = RESULTS_DIR / "tfidf_cosine"
TFIDF_SVM_RESULTS_DIR: Path = RESULTS_DIR / "tfidf_svm"
PHOBERT_RESULTS_DIR: Path = RESULTS_DIR / "phobert"
COMPARISON_RESULTS_DIR: Path = RESULTS_DIR / "comparison"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
LOGS_DIR: Path = PROJECT_ROOT / "logs"


def ensure_project_directories() -> None:
    """Tạo toàn bộ các thư mục làm việc cần thiết nếu chưa tồn tại."""
    directories = [
        CONFIGS_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        TFIDF_COSINE_MODEL_DIR,
        TFIDF_SVM_MODEL_DIR,
        PHOBERT_MODEL_DIR,
        TFIDF_COSINE_RESULTS_DIR,
        TFIDF_SVM_RESULTS_DIR,
        PHOBERT_RESULTS_DIR,
        COMPARISON_RESULTS_DIR,
        REPORTS_DIR,
        NOTEBOOKS_DIR,
        LOGS_DIR,
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def resolve_project_path(relative_or_abs: str | Path) -> Path:
    """Chuyển đổi đường dẫn tương đối (theo PROJECT_ROOT) hoặc tuyệt đối thành Path."""
    path = Path(relative_or_abs)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()

