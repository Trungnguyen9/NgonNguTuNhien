"""Script huấn luyện và đánh giá mô hình 2: TF-IDF + SVM."""

import argparse
import json

import pandas as pd

from config import TFIDF_SVM_MODEL_DIR, TFIDF_SVM_RESULTS_DIR, get_config
from src.data.preprocessing import load_processed_splits, run_preprocessing_pipeline
from src.evaluation.evaluate import compute_classification_metrics, save_evaluation_artifacts
from src.models.tfidf_svm import TfidfSvmModel
from src.utils.logger import get_default_log_file, get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__, log_file=get_default_log_file("train_tfidf_svm"))


def train_and_evaluate_tfidf_svm() -> dict:
    """Chạy huấn luyện, tối ưu C trên validation và đánh giá cuối cùng trên test."""
    cfg = get_config()
    set_seed(cfg.random_seed)
    mcfg = cfg.model.get("tfidf_svm", {})
    pcfg = cfg.data.get("preprocessing", {})

    try:
        splits = load_processed_splits()
    except FileNotFoundError:
        splits = run_preprocessing_pipeline()

    train_df = splits["train"]
    val_df = splits["validation"]
    test_df = splits["test"]

    model = TfidfSvmModel(
        ngram_range=tuple(mcfg.get("ngram_range", [1, 2])),
        max_features=int(mcfg.get("max_features", 25000)),
        min_df=int(mcfg.get("min_df", 2)),
        max_df=float(mcfg.get("max_df", 0.95)),
        sublinear_tf=bool(mcfg.get("sublinear_tf", True)),
        analyzer=mcfg.get("analyzer", "word"),
        use_word_segmentation=bool(pcfg.get("use_word_segmentation_tfidf", True)),
        lowercase=bool(pcfg.get("lowercase_for_tfidf", True)),
        use_abs_diff=bool(mcfg.get("use_abs_diff", True)),
        use_elem_prod=bool(mcfg.get("use_elem_prod", True)),
        use_cosine_sim=bool(mcfg.get("use_cosine_sim", True)),
        max_iter=int(mcfg.get("max_iter", 5000)),
        class_weight=mcfg.get("class_weight"),
        random_state=cfg.random_seed,
    )

    c_candidates = [float(c) for c in mcfg.get("c_candidates", [0.1, 0.5, 1.0, 2.0, 5.0])]
    logger.info("Đang huấn luyện TF-IDF + SVM và tìm C tối ưu trong %s trên validation...", c_candidates)

    tuning_history = model.fit(
        train_df["sentence1_tfidf"],
        train_df["sentence2_tfidf"],
        train_df["label"],
        val_a=val_df["sentence1_tfidf"],
        val_b=val_df["sentence2_tfidf"],
        val_labels=val_df["label"],
        c_candidates=c_candidates,
    )
    logger.info("Đã chọn C tối ưu = %.4f (vocab_size=%d)", model.c_value, len(model.vectorizer.vocabulary_))

    # Đánh giá trên validation
    val_preds, val_scores = model.predict_from_preprocessed(val_df["sentence1_tfidf"], val_df["sentence2_tfidf"])
    val_metrics = compute_classification_metrics(
        val_df["label"], val_preds, model_name="TF-IDF + SVM", split_name="validation"
    )
    val_metrics["best_C"] = model.c_value
    save_evaluation_artifacts(val_metrics, TFIDF_SVM_RESULTS_DIR, prefix="val")

    # Đánh giá cuối cùng trên test set
    test_preds, test_scores = model.predict_from_preprocessed(test_df["sentence1_tfidf"], test_df["sentence2_tfidf"])
    test_metrics = compute_classification_metrics(
        test_df["label"], test_preds, model_name="TF-IDF + SVM", split_name="test"
    )
    test_metrics["best_C"] = model.c_value
    save_evaluation_artifacts(test_metrics, TFIDF_SVM_RESULTS_DIR, prefix="test")

    TFIDF_SVM_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (TFIDF_SVM_RESULTS_DIR / "tuning_history.json").open("w", encoding="utf-8") as f:
        json.dump({"best_C": model.c_value, "history": tuning_history}, f, ensure_ascii=False, indent=2)

    pred_df = test_df[["id", "sentence1", "sentence2", "label"] + (["type"] if "type" in test_df.columns else [])].copy()
    pred_df["pred"] = test_preds
    pred_df["score"] = test_scores
    pred_df.to_parquet(TFIDF_SVM_RESULTS_DIR / "test_predictions.parquet", index=False)

    model.save(TFIDF_SVM_MODEL_DIR)
    logger.info("Đã lưu model vào %s và kết quả vào %s", TFIDF_SVM_MODEL_DIR, TFIDF_SVM_RESULTS_DIR)
    logger.info(
        "Kết quả Test - Acc: %.4f | Prec: %.4f | Rec: %.4f | F1: %.4f | Macro F1: %.4f",
        test_metrics["accuracy"],
        test_metrics["precision"],
        test_metrics["recall"],
        test_metrics["f1_score"],
        test_metrics["macro_f1"],
    )
    return {"validation": val_metrics, "test": test_metrics, "tuning_history": tuning_history}


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình TF-IDF + SVM.")
    parser.parse_args()
    results = train_and_evaluate_tfidf_svm()
    print("Test metrics:", {k: v for k, v in results["test"].items() if k not in ("classification_report_dict", "classification_report_text")})


if __name__ == "__main__":
    main()

