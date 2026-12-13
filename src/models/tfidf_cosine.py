"""Mô hình 1 (Baseline): TF-IDF + Cosine Similarity."""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from config import LABEL_MAP, TFIDF_COSINE_MODEL_DIR
from src.data.preprocessing import preprocess_for_tfidf, validate_sentence_pair
from src.features.tfidf_features import (
    compute_rowwise_cosine_similarity,
    create_tfidf_vectorizer,
    fit_tfidf_on_pairs,
)


class TfidfCosineModel:
    """Mô hình baseline sử dụng TF-IDF và ngưỡng Cosine Similarity tối ưu trên validation."""

    def __init__(
        self,
        ngram_range: Tuple[int, int] = (1, 2),
        max_features: int = 20000,
        min_df: int = 2,
        max_df: float = 0.95,
        sublinear_tf: bool = True,
        analyzer: str = "word",
        use_word_segmentation: bool = True,
        lowercase: bool = True,
        threshold: float = 0.5,
    ) -> None:
        self.ngram_range = tuple(ngram_range)
        self.max_features = int(max_features)
        self.min_df = int(min_df)
        self.max_df = float(max_df)
        self.sublinear_tf = bool(sublinear_tf)
        self.analyzer = analyzer
        self.use_word_segmentation = bool(use_word_segmentation)
        self.lowercase = bool(lowercase)
        self.threshold = float(threshold)

        self.vectorizer = create_tfidf_vectorizer(
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            min_df=self.min_df,
            max_df=self.max_df,
            sublinear_tf=self.sublinear_tf,
            analyzer=self.analyzer,
        )
        self.is_fitted = False

    def fit(self, sentences_a: Iterable[str], sentences_b: Iterable[str]) -> "TfidfCosineModel":
        """Fit TfidfVectorizer trên tập train."""
        fit_tfidf_on_pairs(self.vectorizer, sentences_a, sentences_b)
        self.is_fitted = True
        return self

    def compute_similarities(self, sentences_a: Iterable[str], sentences_b: Iterable[str]) -> np.ndarray:
        """Tính điểm Cosine Similarity cho danh sách cặp câu đã tiền xử lý."""
        if not self.is_fitted:
            raise RuntimeError("Mô hình TF-IDF + Cosine chưa được fit hoặc tải.")
        mat_a = self.vectorizer.transform(list(sentences_a))
        mat_b = self.vectorizer.transform(list(sentences_b))
        return compute_rowwise_cosine_similarity(mat_a, mat_b)

    def tune_threshold(
        self,
        val_sentences_a: Iterable[str],
        val_sentences_b: Iterable[str],
        val_labels: Iterable[int],
        threshold_min: float = 0.05,
        threshold_max: float = 0.95,
        step: float = 0.01,
    ) -> Tuple[float, List[Dict[str, float]]]:
        """Tìm ngưỡng Cosine Similarity tối ưu trên validation set (tối đa hóa F1-score)."""
        sims = self.compute_similarities(val_sentences_a, val_sentences_b)
        y_true = np.asarray(list(val_labels), dtype=int)

        candidates = np.round(np.arange(threshold_min, threshold_max + step / 2.0, step), 4)
        history: List[Dict[str, float]] = []
        best_threshold = float(self.threshold)
        best_f1 = -1.0
        best_acc = -1.0

        for thr in candidates:
            y_pred = (sims >= thr).astype(int)
            f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
            acc = float(accuracy_score(y_true, y_pred))
            history.append({"threshold": float(thr), "f1": round(f1, 6), "accuracy": round(acc, 6)})

            if (f1 > best_f1) or (np.isclose(f1, best_f1) and acc > best_acc):
                best_f1 = f1
                best_acc = acc
                best_threshold = float(thr)

        self.threshold = best_threshold
        return best_threshold, history

    def predict_from_preprocessed(
        self,
        sentences_a: Iterable[str],
        sentences_b: Iterable[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Dự đoán nhãn (0/1) và điểm Cosine Similarity từ văn bản đã tiền xử lý."""
        sims = self.compute_similarities(sentences_a, sentences_b)
        preds = (sims >= self.threshold).astype(int)
        return preds, sims

    def predict_pair(self, raw_sentence_a: str, raw_sentence_b: str) -> Dict[str, Any]:
        """Dự đoán một cặp câu thô bất kỳ (dùng cho inference/UI)."""
        clean_a, clean_b = validate_sentence_pair(raw_sentence_a, raw_sentence_b)
        proc_a = preprocess_for_tfidf(
            clean_a,
            use_word_segmentation=self.use_word_segmentation,
            lowercase=self.lowercase,
        )
        proc_b = preprocess_for_tfidf(
            clean_b,
            use_word_segmentation=self.use_word_segmentation,
            lowercase=self.lowercase,
        )
        preds, sims = self.predict_from_preprocessed([proc_a], [proc_b])
        label = int(preds[0])
        sim_score = float(sims[0])

        # Khoảng cách tương đối tới ngưỡng (chỉ để tham khảo mức độ tách biệt, KHÔNG phải xác suất hiệu chỉnh)
        if label == 1:
            margin_norm = (sim_score - self.threshold) / max(1.0 - self.threshold, 1e-6)
        else:
            margin_norm = (self.threshold - sim_score) / max(self.threshold, 1e-6)
        margin_norm = float(np.clip(margin_norm, 0.0, 1.0))

        return {
            "model": "TF-IDF + Cosine Similarity",
            "label": label,
            "label_name": LABEL_MAP[label],
            "similarity_score": round(sim_score, 4),
            "threshold": round(self.threshold, 4),
            "margin_confidence": round(margin_norm, 4),
            "score_type": "cosine_similarity",
            "is_calibrated_probability": False,
            "preprocessed_a": proc_a,
            "preprocessed_b": proc_b,
            "explanation": (
                f"Độ tương đồng TF-IDF Cosine đạt {sim_score:.4f} "
                f"({'≥' if label == 1 else '<'} ngưỡng {self.threshold:.4f} tối ưu trên validation). "
                "Lưu ý: Cosine Similarity là độ đo tương đồng từ vựng (không phải xác suất hiệu chỉnh)."
            ),
        }

    def save(self, model_dir: Optional[Path] = None) -> Path:
        """Lưu vectorizer, threshold và cấu hình vào thư mục đích."""
        target_dir = Path(model_dir) if model_dir is not None else TFIDF_COSINE_MODEL_DIR
        target_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.vectorizer, target_dir / "vectorizer.joblib")
        config_payload = {
            "ngram_range": list(self.ngram_range),
            "max_features": self.max_features,
            "min_df": self.min_df,
            "max_df": self.max_df,
            "sublinear_tf": self.sublinear_tf,
            "analyzer": self.analyzer,
            "use_word_segmentation": self.use_word_segmentation,
            "lowercase": self.lowercase,
            "vocab_size": len(self.vectorizer.vocabulary_) if self.is_fitted else 0,
        }
        with (target_dir / "model_config.json").open("w", encoding="utf-8") as f:
            json.dump(config_payload, f, ensure_ascii=False, indent=2)

        with (target_dir / "threshold.json").open("w", encoding="utf-8") as f:
            json.dump({"threshold": self.threshold}, f, ensure_ascii=False, indent=2)

        return target_dir

    @classmethod
    def load(cls, model_dir: Optional[Path] = None) -> "TfidfCosineModel":
        """Tải mô hình TF-IDF + Cosine đã huấn luyện từ đĩa."""
        target_dir = Path(model_dir) if model_dir is not None else TFIDF_COSINE_MODEL_DIR
        vec_path = target_dir / "vectorizer.joblib"
        cfg_path = target_dir / "model_config.json"
        thr_path = target_dir / "threshold.json"

        for p in (vec_path, cfg_path, thr_path):
            if not p.exists():
                raise FileNotFoundError(
                    f"Thiếu artifact mô hình TF-IDF + Cosine: {p}. Hãy chạy bước train trước."
                )

        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
        with thr_path.open("r", encoding="utf-8") as f:
            thr_data = json.load(f)

        instance = cls(
            ngram_range=tuple(cfg["ngram_range"]),
            max_features=cfg["max_features"],
            min_df=cfg["min_df"],
            max_df=cfg["max_df"],
            sublinear_tf=cfg["sublinear_tf"],
            analyzer=cfg["analyzer"],
            use_word_segmentation=cfg.get("use_word_segmentation", True),
            lowercase=cfg.get("lowercase", True),
            threshold=float(thr_data["threshold"]),
        )
        instance.vectorizer = joblib.load(vec_path)
        instance.is_fitted = True
        return instance

