"""Module đánh giá chuẩn hóa cho các mô hình nhận diện Paraphrase."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from config import LABEL_MAP


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    model_name: str = "model",
    split_name: str = "test",
) -> Dict[str, Any]:
    """Tính toàn bộ các chỉ số đánh giá bắt buộc cho bài toán phân loại nhị phân (0/1)."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    f1_bin = float(f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    report_dict = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=[0, 1],
        target_names=[LABEL_MAP[0], LABEL_MAP[1]],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=[0, 1],
        target_names=[LABEL_MAP[0], LABEL_MAP[1]],
        digits=4,
        zero_division=0,
    )

    return {
        "model_name": model_name,
        "split": split_name,
        "num_samples": int(len(y_true_arr)),
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1_score": round(f1_bin, 6),
        "macro_f1": round(macro_f1, 6),
        "confusion_matrix": cm.tolist(),
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
    }


def plot_confusion_matrix(
    cm: List[List[int]] | np.ndarray,
    output_path: Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Vẽ và lưu Confusion Matrix dạng heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm, dtype=int)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[f"0: {LABEL_MAP[0]}", f"1: {LABEL_MAP[1]}"],
        yticklabels=[f"0: {LABEL_MAP[0]}", f"1: {LABEL_MAP[1]}"],
        ax=ax,
    )
    ax.set_xlabel("Nhãn dự đoán (Predicted)")
    ax.set_ylabel("Nhãn thực tế (True)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_evaluation_artifacts(
    metrics: Dict[str, Any],
    output_dir: Path,
    prefix: Optional[str] = None,
) -> Dict[str, Path]:
    """Lưu file metrics JSON, classification report TXT và biểu đồ Confusion Matrix."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{prefix}_" if prefix else ""

    metrics_path = output_dir / f"{tag}metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    report_path = output_dir / f"{tag}classification_report.txt"
    report_content = (
        f"Model: {metrics['model_name']} | Split: {metrics['split']} | "
        f"Samples: {metrics['num_samples']}\n"
        f"Accuracy: {metrics['accuracy']:.4f} | Precision: {metrics['precision']:.4f} | "
        f"Recall: {metrics['recall']:.4f} | F1: {metrics['f1_score']:.4f} | "
        f"Macro F1: {metrics['macro_f1']:.4f}\n\n"
        f"{metrics['classification_report_text']}"
    )
    report_path.write_text(report_content, encoding="utf-8")

    cm_path = output_dir / f"{tag}confusion_matrix.png"
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        cm_path,
        title=f"Confusion Matrix - {metrics['model_name']} ({metrics['split']})",
    )

    return {
        "metrics_json": metrics_path,
        "report_txt": report_path,
        "confusion_matrix_png": cm_path,
    }

