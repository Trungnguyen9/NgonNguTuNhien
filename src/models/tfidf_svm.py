"""Mô hình 2: TF-IDF + LinearSVC với đặc trưng cặp câu đối xứng."""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
from scipy import sparse
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

from config import LABEL_MAP, TFIDF_SVM_MODEL_DIR
from src.data.preprocessing import preprocess_for_tfidf, validate_sentence_pair
from src.features.tfidf_features import (
    build_symmetric_pair_features,
    create_tfidf_vectorizer,
    fit_tfidf_on_pairs,
)


class TfidfSvmModel:
    """Mô hình phân loại Paraphrase sử dụng TF-IDF + LinearSVC trên đặc trưng đối xứng."""

    def __init__(
        self,
        ngram_range: Tuple[int, int] = (1, 2),
        max_features: int = 25000,
        min_df: int = 2,
        max_df: float = 0.95,
        sublinear_tf: bool = True,
        analyzer: str = "word",
        use_word_segmentation: bool = True,
        lowercase: bool = True,
        use_abs_diff: bool = True,
        use_elem_prod: bool = True,
        use_cosine_sim: bool = True,
        c_value: float = 1.0,
        max_iter: int = 5000,
        class_weight: Optional[str] = None,
        random_state: int = 42,
    ) -> None:
        self.ngram_range = tuple(ngram_range)
        self.max_features = int(max_features)
        self.min_df = int(min_df)
        self.max_df = float(max_df)
        self.sublinear_tf = bool(sublinear_tf)
        self.analyzer = analyzer
        self.use_word_segmentation = bool(use_word_segmentation)
        self.lowercase = bool(lowercase)
        self.use_abs_diff = bool(use_abs_diff)
        self.use_elem_prod = bool(use_elem_prod)
        self.use_cosine_sim = bool(use_cosine_sim)
        self.c_value = float(c_value)
        self.max_iter = int(max_iter)
        self.class_weight = class_weight
        self.random_state = int(random_state)

        self.vectorizer = create_tfidf_vectorizer(
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            min_df=self.min_df,
            max_df=self.max_df,
            sublinear_tf=self.sublinear_tf,
            analyzer=self.analyzer,
        )
        self.classifier = LinearSVC(
            C=self.c_value,
            max_iter=self.max_iter,
            class_weight=self.class_weight,
            random_state=self.random_state,
        )
        self.is_fitted = False

    def fit_vectorizer(self, sentences_a: Iterable[str], sentences_b: Iterable[str]) -> None:
        """Fit TF-IDF vectorizer chỉ trên tập train."""
        fit_tfidf_on_pairs(self.vectorizer, sentences_a, sentences_b)

    def transform_pairs(self, sentences_a: Iterable[str], sentences_b: Iterable[str]) -> sparse.csr_matrix:
        """Chuyển cặp câu đã tiền xử lý thành ma trận đặc trưng đối xứng."""
        mat_a = self.vectorizer.transform(list(sentences_a))
        mat_b = self.vectorizer.transform(list(sentences_b))
        return build_symmetric_pair_features(
            mat_a,
            mat_b,
            use_abs_diff=self.use_abs_diff,
            use_elem_prod=self.use_elem_prod,
            use_cosine_sim=self.use_cosine_sim,
        )

    def fit(
        self,
        train_a: Iterable[str],
        train_b: Iterable[str],
        train_labels: Iterable[int],
        val_a: Optional[Iterable[str]] = None,
        val_b: Optional[Iterable[str]] = None,
        val_labels: Optional[Iterable[int]] = None,
        c_candidates: Optional[List[float]] = None,
    ) -> List[Dict[str, float]]:
        """Huấn luyện TF-IDF + SVM và chọn siêu tham số C tốt nhất trên validation set."""
        train_a_list = list(train_a)
        train_b_list = list(train_b)
        y_train = np.asarray(list(train_labels), dtype=int)

        self.fit_vectorizer(train_a_list, train_b_list)
        x_train = self.transform_pairs(train_a_list, train_b_list)

        tuning_history: List[Dict[str, float]] = []
        if val_a is not None and val_b is not None and val_labels is not None and c_candidates:
            x_val = self.transform_pairs(list(val_a), list(val_b))
            y_val = np.asarray(list(val_labels), dtype=int)

            best_c = self.c_value
            best_f1 = -1.0
            best_model = None

            for c_val in c_candidates:
                clf = LinearSVC(
                    C=float(c_val),
                    max_iter=self.max_iter,
                    class_weight=self.class_weight,
                    random_state=self.random_state,
                )
                clf.fit(x_train, y_train)
                val_preds = clf.predict(x_val)
                val_f1 = float(f1_score(y_val, val_preds, pos_label=1, zero_division=0))
                train_f1 = float(f1_score(y_train, clf.predict(x_train), pos_label=1, zero_division=0))
                tuning_history.append(
                    {
                        "C": float(c_val),
                        "train_f1": round(train_f1, 6),
                        "val_f1": round(val_f1, 6),
                    }
                )
                if val_f1 > best_f1:
                    best_f1 = val_f1
                    best_c = float(c_val)
                    best_model = clf

            self.c_value = best_c
            if best_model is not None:
                self.classifier = best_model
        else:
            self.classifier = LinearSVC(
                C=self.c_value,
                max_iter=self.max_iter,
                class_weight=self.class_weight,
                random_state=self.random_state,
            )
            self.classifier.fit(x_train, y_train)

        self.is_fitted = True
        return tuning_history

    def predict_from_preprocessed(
        self,
        sentences_a: Iterable[str],
        sentences_b: Iterable[str],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Dự đoán nhãn (0/1) và điểm decision_function từ văn bản đã tiền xử lý."""
        if not self.is_fitted:
            raise RuntimeError("Mô hình TF-IDF + SVM chưa được huấn luyện hoặc tải.")
        x_feat = self.transform_pairs(sentences_a, sentences_b)
        preds = self.classifier.predict(x_feat).astype(int)
        decision_scores = self.classifier.decision_function(x_feat).astype(float)
        return preds, decision_scores

    def predict_pair(self, raw_sentence_a: str, raw_sentence_b: str) -> Dict[str, Any]:
        """Dự đoán cặp câu thô bất kỳ."""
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
        preds, scores = self.predict_from_preprocessed([proc_a], [proc_b])
        label = int(preds[0])
        decision_score = float(scores[0])

        return {
            "model": "TF-IDF + SVM",
            "label": label,
            "label_name": LABEL_MAP[label],
            "decision_score": round(decision_score, 4),
            "margin_magnitude": round(abs(decision_score), 4),
            "score_type": "svm_decision_function",
            "is_calibrated_probability": False,
            "preprocessed_a": proc_a,
            "preprocessed_b": proc_b,
            "explanation": (
                f"Điểm hàm quyết định SVM (decision_function) = {decision_score:+.4f} "
                f"({'≥ 0 → Paraphrase' if label == 1 else '< 0 → Non-paraphrase'}). "
                "Lưu ý: Đây là khoảng cách có dấu tới siêu phẳng phân tách (không phải xác suất)."
            ),
        }

    def save(self, model_dir: Optional[Path] = None) -> Path:
        """Lưu vectorizer, mô hình SVM và cấu hình vào thư mục đích."""
        target_dir = Path(model_dir) if model_dir is not None else TFIDF_SVM_MODEL_DIR
        target_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.vectorizer, target_dir / "vectorizer.joblib")
        joblib.dump(self.classifier, target_dir / "svm_model.joblib")

        feature_config = {
            "ngram_range": list(self.ngram_range),
            "max_features": self.max_features,
            "min_df": self.min_df,
            "max_df": self.max_df,
            "sublinear_tf": self.sublinear_tf,
            "analyzer": self.analyzer,
            "use_word_segmentation": self.use_word_segmentation,
            "lowercase": self.lowercase,
            "use_abs_diff": self.use_abs_diff,
            "use_elem_prod": self.use_elem_prod,
            "use_cosine_sim": self.use_cosine_sim,
            "vocab_size": len(self.vectorizer.vocabulary_) if self.is_fitted else 0,
        }
        with (target_dir / "feature_config.json").open("w", encoding="utf-8") as f:
            json.dump(feature_config, f, ensure_ascii=False, indent=2)

        best_params = {
            "model_type": "LinearSVC",
            "C": self.c_value,
            "max_iter": self.max_iter,
            "class_weight": self.class_weight,
            "random_state": self.random_state,
        }
        with (target_dir / "best_params.json").open("w", encoding="utf-8") as f:
            json.dump(best_params, f, ensure_ascii=False, indent=2)

        return target_dir

    @classmethod
    def load(cls, model_dir: Optional[Path] = None) -> "TfidfSvmModel":
        """Tải mô hình TF-IDF + SVM đã huấn luyện từ đĩa."""
        target_dir = Path(model_dir) if model_dir is not None else TFIDF_SVM_MODEL_DIR
        vec_path = target_dir / "vectorizer.joblib"
        svm_path = target_dir / "svm_model.joblib"
        feat_path = target_dir / "feature_config.json"
        params_path = target_dir / "best_params.json"

        for p in (vec_path, svm_path, feat_path, params_path):
            if not p.exists():
                raise FileNotFoundError(
                    f"Thiếu artifact mô hình TF-IDF + SVM: {p}. Hãy chạy bước train trước."
                )

        with feat_path.open("r", encoding="utf-8") as f:
            fcfg = json.load(f)
        with params_path.open("r", encoding="utf-8") as f:
            pcfg = json.load(f)

        instance = cls(
            ngram_range=tuple(fcfg["ngram_range"]),
            max_features=fcfg["max_features"],
            min_df=fcfg["min_df"],
            max_df=fcfg["max_df"],
            sublinear_tf=fcfg["sublinear_tf"],
            analyzer=fcfg["analyzer"],
            use_word_segmentation=fcfg.get("use_word_segmentation", True),
            lowercase=fcfg.get("lowercase", True),
            use_abs_diff=fcfg.get("use_abs_diff", True),
            use_elem_prod=fcfg.get("use_elem_prod", True),
            use_cosine_sim=fcfg.get("use_cosine_sim", True),
            c_value=float(pcfg["C"]),
            max_iter=int(pcfg["max_iter"]),
            class_weight=pcfg.get("class_weight"),
            random_state=int(pcfg.get("random_state", 42)),
        )
        instance.vectorizer = joblib.load(vec_path)
        instance.classifier = joblib.load(svm_path)
        instance.is_fitted = True
        return instance

