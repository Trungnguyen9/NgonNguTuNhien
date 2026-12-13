"""Script huấn luyện và đánh giá mô hình 1: TF-IDF + Cosine Similarity."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import TFIDF_COSINE_MODEL_DIR, TFIDF_COSINE_RESULTS_DIR, get_config
from src.data.preprocessing import load_processed_splits, run_preprocessing_pipeline
from src.evaluation.evaluate import compute_classification_metrics, save_evaluation_artifacts
from src.models.tfidf_cosine import TfidfCosineModel
from src.utils.logger import get_default_log_file, get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__, log_file=get_default_log_file("train_tfidf_cosine"))


def _plot_threshold_curve(history: list[dict], best_threshold: float, output_path: Path) -> None:
    """Vẽ biểu đồ quá trình tìm ngưỡng Cosine Similarity trên validation set."""
    df_hist = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(df_hist["threshold"], df_hist["f1"], label="Validation F1-score", linewidth=2)
    ax.plot(df_hist["threshold"], df_hist["accuracy"], label="Validation Accuracy", linestyle="--", linewidth=1.8)
    ax.axvline(best_threshold, color="red", linestyle=":", linewidth=1.6, label=f"Best threshold = {best_threshold:.2f}")
    ax.set_xlabel("Cosine Similarity Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Tìm ngưỡng tối ưu trên Validation - TF-IDF + Cosine Similarity")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_and_evaluate_tfidf_cosine() -> dict:
    """Chạy toàn bộ huấn luyện, tìm threshold trên validation và đánh giá trên test."""
    cfg = get_config()
    set_seed(cfg.random_seed)
    mcfg = cfg.model.get("tfidf_cosine", {})
    pcfg = cfg.data.get("preprocessing", {})

    try:
        splits = load_processed_splits()
    except FileNotFoundError:
        splits = run_preprocessing_pipeline()

    train_df = splits["train"]
    val_df = splits["validation"]
    test_df = splits["test"]

    model = TfidfCosineModel(
        ngram_range=tuple(mcfg.get("ngram_range", [1, 2])),
        max_features=int(mcfg.get("max_features", 20000)),
        min_df=int(mcfg.get("min_df", 2)),
        max_df=float(mcfg.get("max_df", 0.95)),
        sublinear_tf=bool(mcfg.get("sublinear_tf", True)),
        analyzer=mcfg.get("analyzer", "word"),
        use_word_segmentation=bool(pcfg.get("use_word_segmentation_tfidf", True)),
        lowercase=bool(pcfg.get("lowercase_for_tfidf", True)),
    )

    logger.info("Đang fit TfidfVectorizer trên tập train (%d cặp)...", len(train_df))
    model.fit(train_df["sentence1_tfidf"], train_df["sentence2_tfidf"])
    logger.info("Kích thước từ vựng TF-IDF: %d", len(model.vectorizer.vocabulary_))

    logger.info("Đang tìm ngưỡng Cosine tối ưu trên validation (%d cặp)...", len(val_df))
    best_thr, thr_history = model.tune_threshold(
        val_df["sentence1_tfidf"],
        val_df["sentence2_tfidf"],
        val_df["label"],
        threshold_min=float(mcfg.get("threshold_min", 0.05)),
        threshold_max=float(mcfg.get("threshold_max", 0.95)),
        step=float(mcfg.get("threshold_grid_step", 0.01)),
    )
    logger.info("Ngưỡng tối ưu tìm được trên validation: %.4f", best_thr)

    # Đánh giá trên validation
    val_preds, val_sims = model.predict_from_preprocessed(val_df["sentence1_tfidf"], val_df["sentence2_tfidf"])
    val_metrics = compute_classification_metrics(
        val_df["label"], val_preds, model_name="TF-IDF + Cosine Similarity", split_name="validation"
    )
    val_metrics["threshold"] = best_thr
    save_evaluation_artifacts(val_metrics, TFIDF_COSINE_RESULTS_DIR, prefix="val")

    # Đánh giá cuối cùng trên test set
    test_preds, test_sims = model.predict_from_preprocessed(test_df["sentence1_tfidf"], test_df["sentence2_tfidf"])
    test_metrics = compute_classification_metrics(
        test_df["label"], test_preds, model_name="TF-IDF + Cosine Similarity", split_name="test"
    )
    test_metrics["threshold"] = best_thr
    save_evaluation_artifacts(test_metrics, TFIDF_COSINE_RESULTS_DIR, prefix="test")

    # Lưu chi tiết threshold search và dự đoán test phục vụ error analysis
    TFIDF_COSINE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (TFIDF_COSINE_RESULTS_DIR / "threshold_search.json").open("w", encoding="utf-8") as f:
        json.dump({"best_threshold": best_thr, "history": thr_history}, f, ensure_ascii=False, indent=2)
    _plot_threshold_curve(thr_history, best_thr, TFIDF_COSINE_RESULTS_DIR / "threshold_tuning.png")

    pred_df = test_df[["id", "sentence1", "sentence2", "label"] + (["type"] if "type" in test_df.columns else [])].copy()
    pred_df["pred"] = test_preds
    pred_df["score"] = test_sims
    pred_df.to_parquet(TFIDF_COSINE_RESULTS_DIR / "test_predictions.parquet", index=False)

    model.save(TFIDF_COSINE_MODEL_DIR)
    logger.info("Đã lưu model vào %s và kết quả vào %s", TFIDF_COSINE_MODEL_DIR, TFIDF_COSINE_RESULTS_DIR)
    logger.info(
        "Kết quả Test - Acc: %.4f | Prec: %.4f | Rec: %.4f | F1: %.4f | Macro F1: %.4f",
        test_metrics["accuracy"],
        test_metrics["precision"],
        test_metrics["recall"],
        test_metrics["f1_score"],
        test_metrics["macro_f1"],
    )
    return {"validation": val_metrics, "test": test_metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình TF-IDF + Cosine Similarity.")
    parser.parse_args()
    results = train_and_evaluate_tfidf_cosine()
    print("Test metrics:", {k: v for k, v in results["test"].items() if k not in ("classification_report_dict", "classification_report_text")})


if __name__ == "__main__":
    main()

