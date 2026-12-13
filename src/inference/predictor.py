"""Module suy luận (inference) thống nhất cho 3 mô hình trong VietPara."""

from pathlib import Path
from typing import Any, Dict, Tuple

from config import (
    PHOBERT_MODEL_DIR,
    TFIDF_COSINE_MODEL_DIR,
    TFIDF_SVM_MODEL_DIR,
)
from src.data.preprocessing import validate_sentence_pair
from src.models.phobert import PhobertParaphraseModel
from src.models.tfidf_cosine import TfidfCosineModel
from src.models.tfidf_svm import TfidfSvmModel

SUPPORTED_MODELS: Dict[str, str] = {
    "tfidf_cosine": "TF-IDF + Cosine Similarity",
    "tfidf_svm": "TF-IDF + SVM",
    "phobert": "PhoBERT Fine-tuned",
}

TRAIN_COMMANDS: Dict[str, str] = {
    "tfidf_cosine": ".\\.venv\\Scripts\\python.exe -m src.training.train_tfidf_cosine",
    "tfidf_svm": ".\\.venv\\Scripts\\python.exe -m src.training.train_tfidf_svm",
    "phobert": ".\\.venv\\Scripts\\python.exe -m src.training.train_phobert",
}


class ModelNotTrainedError(FileNotFoundError):
    """Ném ra khi model được yêu cầu chưa được huấn luyện hoặc thiếu artifact."""


def check_model_availability(model_key: str) -> Tuple[bool, str]:
    """Kiểm tra mô hình đã có đầy đủ artifact trên đĩa hay chưa."""
    if model_key == "tfidf_cosine":
        required = [
            TFIDF_COSINE_MODEL_DIR / "vectorizer.joblib",
            TFIDF_COSINE_MODEL_DIR / "threshold.json",
            TFIDF_COSINE_MODEL_DIR / "model_config.json",
        ]
    elif model_key == "tfidf_svm":
        required = [
            TFIDF_SVM_MODEL_DIR / "vectorizer.joblib",
            TFIDF_SVM_MODEL_DIR / "svm_model.joblib",
            TFIDF_SVM_MODEL_DIR / "feature_config.json",
            TFIDF_SVM_MODEL_DIR / "best_params.json",
        ]
    elif model_key == "phobert":
        required = [
            PHOBERT_MODEL_DIR / "phobert_config.json",
            PHOBERT_MODEL_DIR / "config.json",
        ]
    else:
        raise ValueError(f"Không hỗ trợ model_key='{model_key}'. Hợp lệ: {list(SUPPORTED_MODELS.keys())}")

    missing = [str(p.name) for p in required if not p.exists()]
    if missing:
        return (
            False,
            f"Mô hình '{SUPPORTED_MODELS[model_key]}' chưa được huấn luyện (thiếu {', '.join(missing)}). "
            f"Vui lòng chạy lệnh: `{TRAIN_COMMANDS[model_key]}`",
        )
    return True, "Sẵn sàng"


def load_model_by_key(model_key: str, model_dir: Path | None = None) -> Any:
    """Tải instance mô hình tương ứng từ đĩa."""
    if model_key not in SUPPORTED_MODELS:
        raise ValueError(f"Không hỗ trợ model_key='{model_key}'. Hợp lệ: {list(SUPPORTED_MODELS.keys())}")

    if model_dir is None:
        is_ready, reason = check_model_availability(model_key)
        if not is_ready:
            raise ModelNotTrainedError(reason)

    if model_key == "tfidf_cosine":
        return TfidfCosineModel.load(model_dir=model_dir)
    if model_key == "tfidf_svm":
        return TfidfSvmModel.load(model_dir=model_dir)
    return PhobertParaphraseModel.load(model_dir=model_dir)


def predict_paraphrase(
    sentence_a: str,
    sentence_b: str,
    model_key: str = "tfidf_svm",
    loaded_model: Any = None,
) -> Dict[str, Any]:
    """Dự đoán hai câu có tương đương ngữ nghĩa hay không bằng mô hình đã chọn."""
    clean_a, clean_b = validate_sentence_pair(sentence_a, sentence_b)
    model = loaded_model if loaded_model is not None else load_model_by_key(model_key)
    result = model.predict_pair(clean_a, clean_b)
    result["model_key"] = model_key
    result["input_a"] = clean_a
    result["input_b"] = clean_b
    return result

