"""Module tổng hợp, so sánh 3 mô hình và phân tích lỗi trên cùng tập test."""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import (
    COMPARISON_RESULTS_DIR,
    LABEL_MAP,
    PHOBERT_RESULTS_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
    TFIDF_COSINE_RESULTS_DIR,
    TFIDF_SVM_RESULTS_DIR,
)
from src.utils.logger import get_default_log_file, get_logger

logger = get_logger(__name__, log_file=get_default_log_file("compare_models"))

NEGATION_PATTERN = re.compile(
    r"\b(không|chẳng|chưa|chớ|đừng|chả|không phải|không hề)\b",
    flags=re.IGNORECASE,
)

MODEL_REGISTRY = [
    ("tfidf_cosine", "TF-IDF + Cosine Similarity", TFIDF_COSINE_RESULTS_DIR),
    ("tfidf_svm", "TF-IDF + SVM", TFIDF_SVM_RESULTS_DIR),
    ("phobert", "PhoBERT Fine-tuned", PHOBERT_RESULTS_DIR),
]


def _token_jaccard(s1: str, s2: str) -> float:
    """Tính độ tương đồng Jaccard theo từ tách khoảng trắng."""
    t1 = set(str(s1).lower().split())
    t2 = set(str(s2).lower().split())
    if not t1 and not t2:
        return 1.0
    if not t1 or not t2:
        return 0.0
    return len(t1.intersection(t2)) / len(t1.union(t2))


def load_available_model_results() -> Tuple[List[Dict[str, Any]], Dict[str, pd.DataFrame]]:
    """Đọc kết quả test thực tế của các mô hình đã chạy thành công."""
    metrics_list: List[Dict[str, Any]] = []
    preds_map: Dict[str, pd.DataFrame] = {}

    for key, display_name, res_dir in MODEL_REGISTRY:
        metrics_path = res_dir / "test_metrics.json"
        preds_path = res_dir / "test_predictions.parquet"
        if not metrics_path.exists():
            logger.warning("Chưa có kết quả test cho mô hình '%s' tại %s", display_name, metrics_path)
            continue

        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        metrics["model_key"] = key
        metrics["display_name"] = display_name
        metrics_list.append(metrics)

        if preds_path.exists():
            preds_map[key] = pd.read_parquet(preds_path)

    return metrics_list, preds_map


def _plot_single_metric_bar(
    df_comp: pd.DataFrame,
    metric_col: str,
    title: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """Vẽ biểu đồ cột cho một chỉ số đơn lẻ kèm giá trị trên đầu cột."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    palette = ["#4C78A8", "#F58518", "#54A24B"][: len(df_comp)]
    bars = ax.bar(df_comp["Mô hình"], df_comp[metric_col], color=palette, width=0.52)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.4f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_all_metrics_grouped(df_comp: pd.DataFrame, output_path: Path) -> None:
    """Vẽ biểu đồ cột nhóm so sánh toàn bộ chỉ số giữa các mô hình."""
    metric_cols = ["Accuracy", "Precision", "Recall", "F1-score", "Macro F1"]
    melted = df_comp.melt(id_vars=["Mô hình"], value_vars=metric_cols, var_name="Chỉ số", value_name="Điểm")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=melted, x="Chỉ số", y="Điểm", hue="Mô hình", ax=ax)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("So sánh hiệu năng tổng thể trên tập Test (ViePAWS)")
    ax.grid(axis="y", alpha=0.3)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    ax.legend(title="Mô hình", loc="lower right")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrices_grid(metrics_list: List[Dict[str, Any]], output_path: Path) -> None:
    """Vẽ Confusion Matrix của tất cả mô hình trên cùng một hình để dễ đối chiếu."""
    n = len(metrics_list)
    if n == 0:
        return
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.4))
    if n == 1:
        axes = [axes]

    for ax, m in zip(axes, metrics_list):
        cm = np.asarray(m["confusion_matrix"], dtype=int)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["0: Non-para", "1: Para"],
            yticklabels=["0: Non-para", "1: Para"],
            ax=ax,
            cbar=False,
        )
        ax.set_title(f"{m['display_name']}\n(Acc={m['accuracy']:.4f}, F1={m['f1_score']:.4f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _analyze_subsets_and_errors(
    preds_map: Dict[str, pd.DataFrame],
    raw_test_df: Optional[pd.DataFrame],
) -> Dict[str, Any]:
    """Phân tích chuyên sâu theo loại nhiễu ViePAWS, từ vựng giống/khác và câu phủ định."""
    if not preds_map:
        return {}

    first_key = next(iter(preds_map))
    base_df = preds_map[first_key][["id", "sentence1", "sentence2", "label"]].copy()
    if "type" in preds_map[first_key].columns:
        base_df["type"] = preds_map[first_key]["type"]

    if raw_test_df is not None and "jac_score" in raw_test_df.columns and len(raw_test_df) == len(base_df):
        base_df["jac_score"] = raw_test_df["jac_score"].values
    else:
        base_df["jac_score"] = [
            round(_token_jaccard(a, b) * 100.0, 2) for a, b in zip(base_df["sentence1"], base_df["sentence2"])
        ]

    base_df["has_negation"] = [
        bool(NEGATION_PATTERN.search(str(a)) or NEGATION_PATTERN.search(str(b)))
        for a, b in zip(base_df["sentence1"], base_df["sentence2"])
    ]

    for key, _, _ in MODEL_REGISTRY:
        if key in preds_map:
            base_df[f"pred_{key}"] = preds_map[key]["pred"].astype(int).values
            base_df[f"score_{key}"] = preds_map[key]["score"].astype(float).values

    available_keys = [k for k, _, _ in MODEL_REGISTRY if k in preds_map]

    # 1. Accuracy theo loại nhiễu (type) trong ViePAWS
    type_breakdown: List[Dict[str, Any]] = []
    if "type" in base_df.columns:
        for ptype, grp in base_df.groupby("type"):
            row: Dict[str, Any] = {"type": ptype, "count": int(len(grp))}
            for k in available_keys:
                acc = float((grp[f"pred_{k}"] == grp["label"]).mean())
                row[k] = round(acc, 4)
            type_breakdown.append(row)

    # 2. Accuracy trên các câu có từ phủ định
    neg_df = base_df[base_df["has_negation"]]
    negation_stats: Dict[str, Any] = {"count": int(len(neg_df))}
    if len(neg_df) > 0:
        for k in available_keys:
            negation_stats[k] = round(float((neg_df[f"pred_{k}"] == neg_df["label"]).mean()), 4)

    # 3. Nhóm từ vựng giống nhau (jac_score >= 75) nhưng khác nghĩa (label == 0)
    high_overlap_np = base_df[(base_df["label"] == 0) & (base_df["jac_score"] >= 75.0)]
    high_overlap_stats: Dict[str, Any] = {"count": int(len(high_overlap_np))}
    if len(high_overlap_np) > 0:
        for k in available_keys:
            high_overlap_stats[k] = round(float((high_overlap_np[f"pred_{k}"] == 0).mean()), 4)

    # 4. Nhóm từ ngữ ít trùng lặp hơn (jac_score < 72 hoặc 25% thấp nhất trong lớp 1) nhưng cùng nghĩa (label == 1)
    p1_df = base_df[base_df["label"] == 1]
    low_overlap_p = p1_df[p1_df["jac_score"] < 72.0] if len(p1_df[p1_df["jac_score"] < 72.0]) > 0 else p1_df.nsmallest(max(len(p1_df) // 4, 1), "jac_score")
    low_overlap_stats: Dict[str, Any] = {"count": int(len(low_overlap_p))}
    if len(low_overlap_p) > 0:
        for k in available_keys:
            low_overlap_stats[k] = round(float((low_overlap_p[f"pred_{k}"] == 1).mean()), 4)

    # 5. Trích xuất các ví dụ cụ thể
    def _to_examples(sub_df: pd.DataFrame, limit: int = 3) -> List[Dict[str, Any]]:
        cols = ["sentence1", "sentence2", "label", "jac_score"]
        if "type" in sub_df.columns:
            cols.append("type")
        for k in available_keys:
            cols.extend([f"pred_{k}", f"score_{k}"])
        return sub_df[cols].head(limit).to_dict(orient="records")

    examples: Dict[str, List[Dict[str, Any]]] = {}

    if all(f"pred_{k}" in base_df.columns for k in available_keys):
        all_correct_mask = np.ones(len(base_df), dtype=bool)
        all_wrong_mask = np.ones(len(base_df), dtype=bool)
        for k in available_keys:
            correct_k = base_df[f"pred_{k}"] == base_df["label"]
            all_correct_mask &= correct_k
            all_wrong_mask &= ~correct_k

        examples["all_correct"] = _to_examples(base_df[all_correct_mask], 3)
        examples["all_wrong"] = _to_examples(base_df[all_wrong_mask], 4)

        if "phobert" in available_keys and "tfidf_cosine" in available_keys:
            phobert_wins = base_df[
                (base_df["pred_phobert"] == base_df["label"])
                & (base_df["pred_tfidf_cosine"] != base_df["label"])
                & (base_df["label"] == 0)
            ]
            examples["high_overlap_diff_meaning_phobert_wins"] = _to_examples(
                phobert_wins.sort_values(by="jac_score", ascending=False), 3
            )

            if "tfidf_svm" in available_keys:
                phobert_beats_both = base_df[
                    (base_df["pred_phobert"] == base_df["label"])
                    & (base_df["pred_tfidf_svm"] != base_df["label"])
                    & (base_df["pred_tfidf_cosine"] != base_df["label"])
                ]
                examples["phobert_beats_both_tfidf"] = _to_examples(phobert_beats_both, 3)

        examples["low_overlap_paraphrase"] = _to_examples(
            low_overlap_p.sort_values(by="jac_score", ascending=True), 3
        )
        examples["negation_cases"] = _to_examples(neg_df, 4)

    return {
        "base_df": base_df,
        "type_breakdown": type_breakdown,
        "negation_stats": negation_stats,
        "high_overlap_np_stats": high_overlap_stats,
        "low_overlap_p_stats": low_overlap_stats,
        "examples": examples,
    }


def _plot_perturbation_breakdown(type_breakdown: List[Dict[str, Any]], available_keys: List[str], output_path: Path) -> None:
    """Vẽ biểu đồ Accuracy theo từng loại biến đổi ngữ nghĩa trên ViePAWS."""
    if not type_breakdown:
        return
    df_type = pd.DataFrame(type_breakdown)
    key_to_label = {k: name for k, name, _ in MODEL_REGISTRY}
    rows = []
    for _, r in df_type.iterrows():
        for k in available_keys:
            if k in r:
                rows.append({"Loại cặp câu (ViePAWS)": f"{r['type']} (n={r['count']})", "Mô hình": key_to_label[k], "Accuracy": r[k]})

    if not rows:
        return
    plot_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=plot_df, x="Loại cặp câu (ViePAWS)", y="Accuracy", hue="Mô hình", ax=ax)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Độ chính xác theo từng loại biến đổi trong tập Test ViePAWS")
    ax.grid(axis="y", alpha=0.3)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _format_example_block(title: str, items: List[Dict[str, Any]], available_keys: List[str]) -> List[str]:
    """Định dạng danh sách ví dụ phân tích lỗi sang Markdown."""
    lines = [f"### {title}\n"]
    if not items:
        lines.append("_Không có mẫu phù hợp trong tập kiểm thử._\n")
        return lines

    key_to_label = {k: name for k, name, _ in MODEL_REGISTRY}
    for idx, item in enumerate(items, start=1):
        lbl = int(item["label"])
        lines.append(f"**Ví dụ {idx}** (Nhãn thật: `{lbl} - {LABEL_MAP[lbl]}`" + (f", Loại: `{item['type']}`" if "type" in item else "") + f", Jaccard: `{item['jac_score']:.2f}%`):")
        lines.append(f"- **Câu A:** {item['sentence1']}")
        lines.append(f"- **Câu B:** {item['sentence2']}")
        preds_str = []
        for k in available_keys:
            p = item.get(f"pred_{k}")
            s = item.get(f"score_{k}")
            if p is not None:
                status = "Đúng" if int(p) == lbl else "Sai"
                preds_str.append(f"{key_to_label[k]}: `{int(p)}` ({status}, score=`{float(s):.4f}`)")
        lines.append("- **Dự đoán:** " + " | ".join(preds_str))
        lines.append("")
    return lines


def _render_comparison_report(
    metrics_list: List[Dict[str, Any]],
    df_comp: pd.DataFrame,
    analysis: Dict[str, Any],
    available_keys: List[str],
) -> str:
    """Sinh nội dung báo cáo so sánh thực nghiệm reports/model_comparison.md."""
    key_to_label = {k: name for k, name, _ in MODEL_REGISTRY}
    lines: List[str] = []
    lines.append("# Báo cáo Đánh giá và So sánh Mô hình Nhận diện Paraphrase Tiếng Việt\n")
    lines.append("- **Dataset đánh giá:** `ngwgsang/ViePAWS` — tập `test` độc lập (`1,096` cặp câu).")
    lines.append("- **Quy ước nhãn:** `1 = Paraphrase` (tương đương ngữ nghĩa), `0 = Non-paraphrase` (không tương đương ngữ nghĩa).")
    lines.append("- **Nguyên tắc thực nghiệm:** Tập `test` chỉ được sử dụng đúng một lần cho đánh giá cuối cùng; mọi bước tìm threshold (`TF-IDF + Cosine`), chọn `C` (`TF-IDF + SVM`) và early stopping (`PhoBERT`) chỉ dùng `train` và `validation`.\n")

    lines.append("## 1. Bảng So sánh Kết quả Thực nghiệm trên Tập Test\n")
    lines.append("| Mô hình | Accuracy | Precision | Recall | F1-score | Macro F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for _, row in df_comp.iterrows():
        lines.append(
            f"| {row['Mô hình']} | {row['Accuracy']:.4f} | {row['Precision']:.4f} | "
            f"{row['Recall']:.4f} | {row['F1-score']:.4f} | {row['Macro F1']:.4f} |"
        )
    lines.append("")

    if len(metrics_list) < 3:
        missing = [name for k, name, _ in MODEL_REGISTRY if k not in available_keys]
        lines.append(f"> **Lưu ý:** Chưa có kết quả thực nghiệm cho: {', '.join(missing)}.\n")

    lines.append("## 2. Chi tiết Confusion Matrix & Classification Report từng Mô hình\n")
    for m in metrics_list:
        cm = m["confusion_matrix"]
        lines.append(f"### {m['display_name']}\n")
        lines.append(f"- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `{cm}`")
        if "threshold" in m:
            lines.append(f"- **Ngưỡng Cosine tối ưu trên validation:** `{m['threshold']}`")
        if "best_C" in m:
            lines.append(f"- **Siêu tham số `C` tối ưu trên validation:** `{m['best_C']}`")
        if "best_epoch" in m:
            lines.append(f"- **Checkpoint tốt nhất:** Epoch `{m['best_epoch']}` (tổng thời gian fine-tune: `{m.get('total_train_seconds', 'N/A')}s`)")
        lines.append("\n```text")
        lines.append(m["classification_report_text"].rstrip())
        lines.append("```\n")

    lines.append("## 3. Phân tích Chuyên sâu theo Cấu trúc Câu & Độ khó Ngữ nghĩa\n")
    if analysis.get("type_breakdown"):
        lines.append("### 3.1. Độ chính xác theo từng loại biến đổi trong ViePAWS\n")
        header = "| Loại cặp câu | Số mẫu | " + " | ".join(key_to_label[k] for k in available_keys) + " |"
        sep = "|---|---:|" + "|".join("---:" for _ in available_keys) + "|"
        lines.append(header)
        lines.append(sep)
        for row in analysis["type_breakdown"]:
            vals = " | ".join(f"{row[k]*100:.2f}%" for k in available_keys)
            lines.append(f"| `{row['type']}` | {row['count']} | {vals} |")
        lines.append("")

    ho = analysis.get("high_overlap_np_stats", {})
    lo = analysis.get("low_overlap_p_stats", {})
    neg = analysis.get("negation_stats", {})
    lines.append("### 3.2. Các tình huống thử thách đặc trưng\n")
    if ho.get("count", 0) > 0:
        scores = ", ".join(f"{key_to_label[k]}: `{ho[k]*100:.2f}%`" for k in available_keys if k in ho)
        lines.append(f"- **Từ vựng giống nhau (Jaccard ≥ 75%) nhưng khác nghĩa (`label=0`, n={ho['count']}):** Độ chính xác → {scores}")
    if lo.get("count", 0) > 0:
        scores = ", ".join(f"{key_to_label[k]}: `{lo[k]*100:.2f}%`" for k in available_keys if k in lo)
        lines.append(f"- **Từ ngữ ít trùng lặp hơn (Jaccard < 72%) nhưng cùng nghĩa (`label=1`, n={lo['count']}):** Độ chính xác → {scores}")
    if neg.get("count", 0) > 0:
        scores = ", ".join(f"{key_to_label[k]}: `{neg[k]*100:.2f}%`" for k in available_keys if k in neg)
        lines.append(f"- **Cặp câu chứa từ phủ định (`không`, `chẳng`, `chưa`, ..., n={neg['count']}):** Độ chính xác → {scores}")
    lines.append("")

    lines.append("## 4. Phân tích Lỗi & Ví dụ Minh họa Thực tế\n")
    ex = analysis.get("examples", {})
    lines.extend(_format_example_block("4.1. Trường hợp các mô hình dự đoán đúng", ex.get("all_correct", []), available_keys))
    lines.extend(_format_example_block("4.2. Trường hợp các mô hình cùng gặp khó khăn (dự đoán sai)", ex.get("all_wrong", []), available_keys))
    if "high_overlap_diff_meaning_phobert_wins" in ex:
        lines.extend(_format_example_block("4.3. Từ vựng giống nhau nhưng khác nghĩa (bẫy đảo vai trò / ngữ cảnh)", ex.get("high_overlap_diff_meaning_phobert_wins", []), available_keys))
    if "phobert_beats_both_tfidf" in ex:
        lines.extend(_format_example_block("4.4. Trường hợp PhoBERT vượt qua cả hai mô hình TF-IDF", ex.get("phobert_beats_both_tfidf", []), available_keys))
    lines.extend(_format_example_block("4.5. Câu khác từ ngữ hơn nhưng tương đương ngữ nghĩa", ex.get("low_overlap_paraphrase", []), available_keys))
    lines.extend(_format_example_block("4.6. Trường hợp chứa từ phủ định", ex.get("negation_cases", []), available_keys))

    lines.append("## 5. Đánh giá Ưu điểm và Nhược điểm từng Phương pháp\n")
    lines.append("1. **TF-IDF + Cosine Similarity (Baseline):**")
    lines.append("   - *Ưu điểm:* Rất nhanh, dễ giải thích, không cần huấn luyện bộ phân loại phức tạp.")
    lines.append("   - *Nhược điểm:* Bỏ qua hoàn toàn trật tự từ và vai trò ngữ nghĩa (bag-of-words). Trên ViePAWS (nơi các cặp Non-paraphrase có độ trùng từ vựng rất cao), mô hình hầu như gán nhãn `Paraphrase` cho đa số cặp câu nên Accuracy và Macro F1 thấp.")
    lines.append("2. **TF-IDF + SVM (đặc trưng đối xứng `|VA - VB|, VA * VB, Cosine`):**")
    lines.append("   - *Ưu điểm:* Đảm bảo tính đối xứng `f(A, B) = f(B, A)`; nhờ n-gram `(1,2)` và hiệu tuyệt đối `|VA - VB|`, SVM nhận diện được phần lớn biến đổi cục bộ về cụm từ/ngữ cảnh mà Cosine đơn thuần bỏ sót, cải thiện mạnh mẽ so với baseline.")
    lines.append("   - *Nhược điểm:* Vẫn biểu diễn câu bằng không gian thưa rời rạc, khó nắm bắt phụ thuộc tầm xa hoặc đảo vai trò ngữ nghĩa khi hai câu có gần như cùng tập bigram.")
    lines.append("3. **PhoBERT Fine-tuned (`vinai/phobert-base-v2`):**")
    lines.append("   - *Ưu điểm:* Cơ chế Cross-Attention giữa hai câu `[CLS] A [SEP] [SEP] B [SEP]` cùng embedding vị trí giúp hiểu quan hệ ngữ nghĩa, trật tự từ, chủ thể–đối tượng và biến đổi ngữ cảnh tinh vi.")
    lines.append("   - *Nhược điểm:* Tốn chi phí tính toán và thời gian fine-tuning hơn nhiều so với TF-IDF; phụ thuộc chất lượng tách từ đầu vào và độ dài tối đa (`max_length`).\n")

    lines.append("## 6. Biểu đồ Đã Tạo\n")
    lines.append("- `results/comparison/accuracy_comparison.png`")
    lines.append("- `results/comparison/precision_comparison.png`")
    lines.append("- `results/comparison/recall_comparison.png`")
    lines.append("- `results/comparison/f1_comparison.png`")
    lines.append("- `results/comparison/all_metrics_comparison.png`")
    lines.append("- `results/comparison/confusion_matrices_comparison.png`")
    if analysis.get("type_breakdown"):
        lines.append("- `results/comparison/perturbation_type_accuracy.png`")

    return "\n".join(lines)


def run_model_comparison() -> Dict[str, Any]:
    """Tổng hợp kết quả các mô hình hiện có, vẽ biểu đồ và xuất reports/model_comparison.md."""
    metrics_list, preds_map = load_available_model_results()
    if not metrics_list:
        raise FileNotFoundError(
            "Chưa tìm thấy kết quả test của mô hình nào trong results/. "
            "Hãy huấn luyện ít nhất một mô hình trước khi chạy so sánh."
        )

    rows = []
    for m in metrics_list:
        rows.append(
            {
                "Mô hình": m["display_name"],
                "model_key": m["model_key"],
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-score": m["f1_score"],
                "Macro F1": m["macro_f1"],
            }
        )
    df_comp = pd.DataFrame(rows)

    COMPARISON_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_comp.to_csv(COMPARISON_RESULTS_DIR / "comparison_table.csv", index=False, encoding="utf-8-sig")
    with (COMPARISON_RESULTS_DIR / "comparison_summary.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    _plot_single_metric_bar(df_comp, "Accuracy", "So sánh Accuracy trên tập Test", "Accuracy", COMPARISON_RESULTS_DIR / "accuracy_comparison.png")
    _plot_single_metric_bar(df_comp, "Precision", "So sánh Precision trên tập Test", "Precision", COMPARISON_RESULTS_DIR / "precision_comparison.png")
    _plot_single_metric_bar(df_comp, "Recall", "So sánh Recall trên tập Test", "Recall", COMPARISON_RESULTS_DIR / "recall_comparison.png")
    _plot_single_metric_bar(df_comp, "F1-score", "So sánh F1-score trên tập Test", "F1-score", COMPARISON_RESULTS_DIR / "f1_comparison.png")
    _plot_all_metrics_grouped(df_comp, COMPARISON_RESULTS_DIR / "all_metrics_comparison.png")
    _plot_confusion_matrices_grid(metrics_list, COMPARISON_RESULTS_DIR / "confusion_matrices_comparison.png")

    raw_test_path = RAW_DATA_DIR / "test.parquet"
    raw_test_df = pd.read_parquet(raw_test_path) if raw_test_path.exists() else None

    available_keys = [m["model_key"] for m in metrics_list]
    analysis = _analyze_subsets_and_errors(preds_map, raw_test_df)
    if analysis.get("type_breakdown"):
        _plot_perturbation_breakdown(
            analysis["type_breakdown"],
            available_keys,
            COMPARISON_RESULTS_DIR / "perturbation_type_accuracy.png",
        )

    report_md = _render_comparison_report(metrics_list, df_comp, analysis, available_keys)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "model_comparison.md"
    report_path.write_text(report_md, encoding="utf-8")

    logger.info("Đã xuất bảng so sánh, biểu đồ tại %s và báo cáo tại %s", COMPARISON_RESULTS_DIR, report_path)
    return {"comparison_table": df_comp, "report_path": report_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="So sánh các mô hình và sinh báo cáo phân tích lỗi.")
    parser.parse_args()
    res = run_model_comparison()
    print(res["comparison_table"].to_string(index=False))
    print("Report:", res["report_path"])


if __name__ == "__main__":
    main()
