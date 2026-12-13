"""Module khảo sát toàn diện dataset ViePAWS và sinh báo cáo reports/dataset_analysis.md."""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import RAW_DATA_DIR, REPORTS_DIR, get_config
from src.data.load_dataset import (
    download_and_save_raw_dataset,
    load_raw_metadata,
)
from src.utils.logger import get_default_log_file, get_logger

logger = get_logger(__name__, log_file=get_default_log_file("inspect_dataset"))

HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def detect_schema_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Tự động nhận diện cột sentence1, sentence2, label dựa trên dữ liệu thực tế."""
    cols = list(df.columns)
    lower_map = {c.lower(): c for c in cols}

    sent1_candidates = ["sentence1", "sent1", "text1", "premise", "question1", "s1", "a"]
    sent2_candidates = ["sentence2", "sent2", "text2", "hypothesis", "question2", "s2", "b"]
    label_candidates = ["label", "labels", "target", "is_paraphrase", "y"]

    sent1_col = next((lower_map[c] for c in sent1_candidates if c in lower_map), None)
    sent2_col = next((lower_map[c] for c in sent2_candidates if c in lower_map), None)
    label_col = next((lower_map[c] for c in label_candidates if c in lower_map), None)

    if sent1_col is None or sent2_col is None:
        text_cols = [c for c in cols if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])]
        if len(text_cols) >= 2:
            sent1_col = sent1_col or text_cols[0]
            sent2_col = sent2_col or text_cols[1]

    if label_col is None:
        num_cols = [c for c in cols if c not in {sent1_col, sent2_col} and pd.api.types.is_integer_dtype(df[c])]
        for c in num_cols:
            if df[c].nunique(dropna=True) <= 5:
                label_col = c
                break

    return sent1_col, sent2_col, label_col


def _length_stats(series: pd.Series) -> Dict[str, Any]:
    """Tính thống kê độ dài theo ký tự và số từ (tách theo khoảng trắng)."""
    s = series.fillna("").astype(str)
    char_lens = s.str.len()
    word_lens = s.str.split().str.len()
    return {
        "char": {
            "min": int(char_lens.min()),
            "p25": float(np.percentile(char_lens, 25)),
            "median": float(np.median(char_lens)),
            "mean": float(char_lens.mean()),
            "p75": float(np.percentile(char_lens, 75)),
            "p95": float(np.percentile(char_lens, 95)),
            "p99": float(np.percentile(char_lens, 99)),
            "max": int(char_lens.max()),
        },
        "word": {
            "min": int(word_lens.min()),
            "p25": float(np.percentile(word_lens, 25)),
            "median": float(np.median(word_lens)),
            "mean": float(word_lens.mean()),
            "p75": float(np.percentile(word_lens, 75)),
            "p95": float(np.percentile(word_lens, 95)),
            "p99": float(np.percentile(word_lens, 99)),
            "max": int(word_lens.max()),
        },
    }


def _check_anomalies(
    df: pd.DataFrame,
    sent1_col: Optional[str],
    sent2_col: Optional[str],
) -> Dict[str, int]:
    """Kiểm tra các mẫu bất thường trong split."""
    anomalies: Dict[str, int] = {}
    if sent1_col and sent2_col:
        s1 = df[sent1_col].fillna("").astype(str)
        s2 = df[sent2_col].fillna("").astype(str)
        anomalies["empty_or_whitespace_sent1"] = int((s1.str.strip() == "").sum())
        anomalies["empty_or_whitespace_sent2"] = int((s2.str.strip() == "").sum())
        anomalies["identical_sentence_pairs_exact"] = int((s1 == s2).sum())
        anomalies["identical_sentence_pairs_norm_lower"] = int(
            (s1.str.strip().str.lower() == s2.str.strip().str.lower()).sum()
        )
        anomalies["very_short_sent1_le_2_words"] = int((s1.str.split().str.len() <= 2).sum())
        anomalies["very_short_sent2_le_2_words"] = int((s2.str.split().str.len() <= 2).sum())
        anomalies["html_tag_count"] = int(
            (s1.str.contains(HTML_TAG_PATTERN, regex=True) | s2.str.contains(HTML_TAG_PATTERN, regex=True)).sum()
        )
        anomalies["control_char_count"] = int(
            (s1.str.contains(CONTROL_CHAR_PATTERN, regex=True) | s2.str.contains(CONTROL_CHAR_PATTERN, regex=True)).sum()
        )
        anomalies["duplicate_pairs_exact"] = int(df.duplicated(subset=[sent1_col, sent2_col]).sum())
    anomalies["duplicate_full_rows"] = int(df.duplicated().sum())
    return anomalies


def inspect_dataset(
    force_download: bool = False,
    output_report_path: Optional[Path] = None,
    num_samples: int = 8,
) -> Dict[str, Any]:
    """Chạy khảo sát đầy đủ trên dataset thực tế và lưu báo cáo Markdown."""
    cfg = get_config()
    hf_name = cfg.data.get("dataset", {}).get("hf_name", "ngwgsang/ViePAWS")
    splits = download_and_save_raw_dataset(hf_name=hf_name, force_download=force_download)
    metadata = load_raw_metadata(RAW_DATA_DIR)

    card_path = RAW_DATA_DIR / "dataset_card.md"
    card_text = card_path.read_text(encoding="utf-8") if card_path.exists() else ""

    first_split_name = next(iter(splits))
    first_df = splits[first_split_name]
    sent1_col, sent2_col, label_col = detect_schema_columns(first_df)

    logger.info("Split hiện có: %s", list(splits.keys()))
    logger.info("Cột phát hiện: sent1=%s, sent2=%s, label=%s", sent1_col, sent2_col, label_col)

    summary: Dict[str, Any] = {
        "hf_name": hf_name,
        "splits": list(splits.keys()),
        "detected_columns": {
            "sentence1": sent1_col,
            "sentence2": sent2_col,
            "label": label_col,
        },
        "split_details": {},
        "cross_split_overlap": {},
        "metadata": metadata,
    }

    for split_name, df in splits.items():
        null_counts = {col: int(df[col].isna().sum()) for col in df.columns}
        label_dist: Dict[str, Any] = {}
        if label_col and label_col in df.columns:
            vc = df[label_col].value_counts(dropna=False)
            total = len(df)
            label_dist = {
                str(k): {"count": int(v), "ratio": round(float(v / total), 4)}
                for k, v in vc.items()
            }

        samples = df.head(num_samples).to_dict(orient="records")
        # Lấy thêm mẫu theo từng nhãn để kiểm tra ý nghĩa nhãn
        samples_by_label: Dict[str, List[dict]] = {}
        if label_col and label_col in df.columns:
            for lbl in sorted(df[label_col].dropna().unique().tolist()):
                samples_by_label[str(lbl)] = df[df[label_col] == lbl].head(5).to_dict(orient="records")

        length_info = {}
        if sent1_col and sent2_col:
            length_info = {
                sent1_col: _length_stats(df[sent1_col]),
                sent2_col: _length_stats(df[sent2_col]),
            }

        anomalies = _check_anomalies(df, sent1_col, sent2_col)
        summary["split_details"][split_name] = {
            "num_rows": int(len(df)),
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "null_counts": null_counts,
            "label_distribution": label_dist,
            "anomalies": anomalies,
            "length_stats": length_info,
            "samples": samples,
            "samples_by_label": samples_by_label,
        }

    # Kiểm tra trùng lặp cặp câu giữa các split (data leakage check)
    if sent1_col and sent2_col and len(splits) > 1:
        split_names = list(splits.keys())
        pair_sets = {}
        for name in split_names:
            df_s = splits[name]
            pair_sets[name] = set(
                zip(
                    df_s[sent1_col].fillna("").astype(str).str.strip(),
                    df_s[sent2_col].fillna("").astype(str).str.strip(),
                )
            )
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                n1, n2 = split_names[i], split_names[j]
                overlap = len(pair_sets[n1].intersection(pair_sets[n2]))
                summary["cross_split_overlap"][f"{n1}__vs__{n2}"] = overlap

    report_path = output_report_path or (REPORTS_DIR / "dataset_analysis.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_md = _render_markdown_report(summary, card_text)
    report_path.write_text(report_md, encoding="utf-8")

    summary_json_path = RAW_DATA_DIR / "inspection_summary.json"
    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    logger.info("Đã xuất báo cáo khảo sát dataset tại: %s", report_path)
    return summary


def _render_markdown_report(summary: Dict[str, Any], card_text: str) -> str:
    """Tạo nội dung báo cáo Markdown từ kết quả khảo sát thực tế."""
    lines: List[str] = []
    lines.append("# Báo cáo Khảo sát Dataset ViePAWS\n")
    lines.append(f"- **Nguồn dữ liệu:** `{summary['hf_name']}`")
    lines.append(f"- **Các split hiện có:** `{', '.join(summary['splits'])}`")
    det = summary["detected_columns"]
    lines.append(
        f"- **Các cột chính được phát hiện:** `sentence1={det['sentence1']}`, "
        f"`sentence2={det['sentence2']}`, `label={det['label']}`"
    )

    has_val = any(k in ("validation", "valid", "dev") for k in summary["splits"])
    if not has_val:
        lines.append(
            "- **Validation split:** Dataset gốc **không có** validation split riêng; "
            "cần tách validation từ `train` bằng stratified split (giữ nguyên `test` độc lập)."
        )
    else:
        lines.append("- **Validation split:** Có sẵn trong dataset gốc.")

    lines.append("\n## 1. Thông tin cấu trúc từng Split\n")
    lines.append("| Split | Số mẫu | Số cột | Các cột | Kiểu dữ liệu |")
    lines.append("|---|---:|---:|---|---|")
    for split_name, info in summary["split_details"].items():
        dtypes_str = ", ".join(f"`{k}: {v}`" for k, v in info["dtypes"].items())
        cols_str = ", ".join(f"`{c}`" for c in info["columns"])
        lines.append(
            f"| `{split_name}` | {info['num_rows']:,} | {len(info['columns'])} | {cols_str} | {dtypes_str} |"
        )

    lines.append("\n## 2. Phân phối Nhãn và Ý nghĩa Nhãn\n")
    for split_name, info in summary["split_details"].items():
        lines.append(f"### Split `{split_name}`\n")
        lines.append("| Nhãn | Số lượng | Tỷ lệ |")
        lines.append("|---|---:|---:|")
        for lbl, stats in info["label_distribution"].items():
            lines.append(f"| `{lbl}` | {stats['count']:,} | {stats['ratio']*100:.2f}% |")
        lines.append("")

    # Hiển thị metadata HuggingFace features để xác minh nhãn
    meta_splits = summary.get("metadata", {}).get("splits", {})
    if meta_splits:
        first_meta = next(iter(meta_splits.values()))
        lines.append("### Metadata Features từ Hugging Face\n")
        lines.append("```json")
        lines.append(json.dumps(first_meta.get("hf_features", {}), ensure_ascii=False, indent=2))
        lines.append("```\n")

    if card_text:
        lines.append("### Trích đoạn Dataset Card (README.md trên Hub)\n")
        excerpt = "\n".join(card_text.splitlines()[:60])
        lines.append("```markdown")
        lines.append(excerpt)
        lines.append("```\n")

    lines.append("## 3. Kiểm tra Null, Trùng lặp và Bất thường\n")
    for split_name, info in summary["split_details"].items():
        lines.append(f"### Split `{split_name}`\n")
        lines.append(f"- **Giá trị Null theo cột:** `{info['null_counts']}`")
        for k, v in info["anomalies"].items():
            lines.append(f"- **{k}:** {v}")
        lines.append("")

    if summary["cross_split_overlap"]:
        lines.append("### Kiểm tra trùng lặp giữa các Split (Cross-split Overlap)\n")
        for pair_key, count in summary["cross_split_overlap"].items():
            lines.append(f"- `{pair_key}`: **{count}** cặp câu trùng khớp chính xác")
        lines.append("")

    lines.append("## 4. Thống kê Độ dài Câu\n")
    for split_name, info in summary["split_details"].items():
        lines.append(f"### Split `{split_name}`\n")
        lines.append("| Cột | Đơn vị | Min | P25 | Median | Mean | P75 | P95 | P99 | Max |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for col_name, st in info["length_stats"].items():
            for unit, vals in st.items():
                lines.append(
                    f"| `{col_name}` | {unit} | {vals['min']} | {vals['p25']:.1f} | "
                    f"{vals['median']:.1f} | {vals['mean']:.2f} | {vals['p75']:.1f} | "
                    f"{vals['p95']:.1f} | {vals['p99']:.1f} | {vals['max']} |"
                )
        lines.append("")

    lines.append("## 5. Mẫu Dữ liệu Thực tế (tối thiểu 5 mẫu và mẫu theo từng nhãn)\n")
    first_split = next(iter(summary["split_details"]))
    first_info = summary["split_details"][first_split]
    lines.append(f"### Các mẫu đầu tiên từ split `{first_split}`\n")
    for idx, row in enumerate(first_info["samples"], start=1):
        lines.append(f"**Mẫu {idx}:**")
        lines.append("```json")
        lines.append(json.dumps(row, ensure_ascii=False, indent=2))
        lines.append("```")

    lines.append("\n### Mẫu theo từng nhãn (để đối chiếu ý nghĩa ngữ nghĩa)\n")
    for lbl, rows in first_info.get("samples_by_label", {}).items():
        lines.append(f"#### Nhãn `{lbl}`\n")
        for idx, row in enumerate(rows[:3], start=1):
            lines.append(f"- **Ví dụ {idx}:** `{row}`")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Khảo sát dataset ViePAWS và xuất báo cáo.")
    parser.add_argument("--force-download", action="store_true", help="Tải lại dataset từ Hub.")
    parser.add_argument("--num-samples", type=int, default=8, help="Số mẫu hiển thị.")
    args = parser.parse_args()

    summary = inspect_dataset(force_download=args.force_download, num_samples=args.num_samples)
    print(f"Splits: {summary['splits']}")
    print(f"Detected columns: {summary['detected_columns']}")
    for split_name, info in summary["split_details"].items():
        print(
            f"[{split_name}] rows={info['num_rows']}, "
            f"labels={info['label_distribution']}, anomalies={info['anomalies']}"
        )


if __name__ == "__main__":
    main()

