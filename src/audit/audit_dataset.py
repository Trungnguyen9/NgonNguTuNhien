"""Kiểm toán dữ liệu ViePAWS chỉ đọc; không chỉnh sửa nhãn hoặc file CSV gốc."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.utils.logger import get_default_log_file, get_logger

logger = get_logger(__name__, log_file=get_default_log_file("data_audit"))

CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff]")
PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
SPACE_RE = re.compile(r"\s+")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_text(text: object) -> str:
    if text is None or pd.isna(text):
        return ""
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = CONTROL_RE.sub(" ", text)
    text = PUNCT_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def jaccard(a: str, b: str) -> float:
    ta, tb = set(normalize_text(a).split()), set(normalize_text(b).split())
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def char_tfidf_cosine(all_text: Iterable[str], pair_count: int) -> List[float]:
    texts = list(all_text)
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), lowercase=True, min_df=1)
    matrix = vectorizer.fit_transform(texts)
    va = matrix[:pair_count]
    vb = matrix[pair_count:pair_count * 2]
    return cosine_similarity(va, vb).diagonal().tolist()


def detect_schema(df: pd.DataFrame) -> Dict[str, str]:
    lower = {c.lower(): c for c in df.columns}
    return {
        "id": lower.get("id", "id" if "id" in df.columns else ""),
        "sentence1": lower.get("sentence1", ""),
        "sentence2": lower.get("sentence2", ""),
        "label": lower.get("label", ""),
        "type": lower.get("type", ""),
        "jac_score": lower.get("jac_score", ""),
        "bleu_score": lower.get("bleu_score", ""),
    }


def load_model_predictions(results_dir: Path) -> Dict[str, pd.DataFrame]:
    found: Dict[str, pd.DataFrame] = {}
    for name in ("tfidf_cosine", "tfidf_svm", "phobert"):
        path = results_dir / name / "test_predictions.parquet"
        if path.exists():
            try:
                found[name] = pd.read_parquet(path)
            except Exception as exc:
                logger.warning("Không đọc được dự đoán mô hình %s: %s", path, exc)
    return found


def duplicate_records(df: pd.DataFrame, split: str, schema: Dict[str, str]) -> List[dict]:
    s1, s2 = schema["sentence1"], schema["sentence2"]
    idc = schema["id"]
    records: List[dict] = []

    def add_group(mask_fn, duplicate_type: str, level: str) -> None:
        keys: Dict[str, List[int]] = {}
        for idx, row in df.iterrows():
            if mask_fn(row):
                key = mask_fn(row)
                if isinstance(key, str):
                    keys.setdefault(key, []).append(idx)
        for key, indexes in keys.items():
            if len(indexes) < 2:
                continue
            ids = [str(df.at[i, idc]) for i in indexes]
            for i in indexes:
                records.append({
                    "sample_id": str(df.at[i, idc]),
                    "source_split": split,
                    "related_ids": ";".join(x for x in ids if x != str(df.at[i, idc])),
                    "related_splits": split,
                    "duplicate_type": duplicate_type,
                    "duplicate_level": level,
                    "key": key,
                })

    exact_groups: Dict[Tuple[str, str], List[int]] = {}
    norm_groups: Dict[Tuple[str, str], List[int]] = {}
    reversed_groups: Dict[Tuple[str, str], List[int]] = {}
    for idx, row in df.iterrows():
        a, b = str(row[s1]), str(row[s2])
        exact_groups.setdefault((a, b), []).append(idx)
        na, nb = normalize_text(a), normalize_text(b)
        norm_groups.setdefault((na, nb), []).append(idx)
        reversed_groups.setdefault(tuple(sorted((na, nb))), []).append(idx)

    for kind, groups in (
        ("same_sentence_pair_exact", exact_groups),
        ("same_sentence_pair_normalized", norm_groups),
        ("sentence_pair_reversed_normalized", reversed_groups),
    ):
        level = "HIGH" if kind != "same_sentence_pair_normalized" else "MEDIUM"
        for key, indexes in groups.items():
            if len(indexes) < 2:
                continue
            ids = [str(df.at[i, idc]) for i in indexes]
            for i in indexes:
                records.append({
                    "sample_id": str(df.at[i, idc]),
                    "source_split": split,
                    "related_ids": ";".join(x for x in ids if x != str(df.at[i, idc])),
                    "related_splits": split,
                    "duplicate_type": kind,
                    "duplicate_level": level,
                    "key": " <=> ".join(key),
                })
    return records


def run_audit(raw_dir: Path, project_root: Path) -> Dict[str, int]:
    audit_dir = project_root / "data" / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    splits = ("train", "validation", "test")
    data: Dict[str, pd.DataFrame] = {}
    schemas: Dict[str, Dict[str, str]] = {}
    original_hashes: Dict[str, str] = {}

    for split in splits:
        path = raw_dir / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Thiếu file dữ liệu bắt buộc: {path}")
        original_hashes[str(path)] = sha256(path)
        df = pd.read_csv(path)
        data[split] = df
        schemas[split] = detect_schema(df)

    suspicious: List[dict] = []
    duplicate_rows: List[dict] = []
    quality_sections: List[str] = ["# Báo cáo chất lượng dữ liệu ViePAWS", "", "## 1. Tổng quan", ""]

    model_preds = load_model_predictions(project_root / "results")

    # Các dự đoán test hiện có, nếu có, chỉ dùng làm dấu hiệu bổ sung.
    test_pred_map: Dict[str, Dict[str, int]] = {}
    for model_name, pred_df in model_preds.items():
        if "id" not in pred_df.columns or "pred" not in pred_df.columns:
            logger.warning("File dự đoán %s thiếu cột id/pred", model_name)
            continue
        test_pred_map[model_name] = dict(
            zip(pred_df["id"].astype(str), pred_df["pred"].astype(int))
        )

    report_label_dist: Dict[str, Dict[int, int]] = {}

    for split in splits:
        df = data[split]
        schema = schemas[split]
        s1, s2, label_col = schema["sentence1"], schema["sentence2"], schema["label"]
        id_col = schema["id"]
        type_col = schema["type"]
        if not s1 or not s2 or not label_col:
            raise ValueError(f"Split {split} thiếu một trong các cột sentence1, sentence2, label")

        if df[label_col].dropna().isin([0, 1]).all():
            invalid_labels = 0
        else:
            invalid_labels = int((~df[label_col].isin([0, 1])).sum())

        dist = df[label_col].value_counts(dropna=False).to_dict()
        report_label_dist[split] = {int(k): int(v) for k, v in dist.items() if k in (0, 1)}

        type_dist = df[type_col].value_counts(dropna=False).to_dict() if type_col and type_col in df.columns else {}

        char_text = list(df[s1].fillna("").astype(str)) + list(df[s2].fillna("").astype(str))
        pair_cosines = char_tfidf_cosine(char_text, len(df))

        # pair_cosines chỉ dùng nếu tạo được; không dùng kết quả mô hình thay nhãn.
        cos_scores = [float(v) for v in pair_cosines[: len(df)]]

        duplicate_rows.extend(duplicate_records(df, split, schema))

        null_counts = {c: int(df[c].isna().sum()) for c in df.columns}
        id_duplicates = int(df[id_col].duplicated().sum()) if id_col and id_col in df.columns else 0
        char_anomaly = int(df[[s1, s2]].map(lambda x: bool(CONTROL_RE.search(str(x))) if pd.notna(x) else False).any(axis=1).sum())

        quality_sections.extend([
            f"## {len([x for x in quality_sections if x.startswith('## ')])}. Split `{split}`",
            f"- Số mẫu: **{len(df):,}**",
            f"- Số cột: **{len(df.columns)}**",
            f"- Cột: `{', '.join(map(str, df.columns))}`",
            f"- Kiểu dữ liệu: `{', '.join(f'{c}:{df[c].dtype}' for c in df.columns)}`",
            f"- Null theo cột: `{null_counts}`",
            f"- ID trùng: **{id_duplicates}**",
            f"- Nhãn ngoài {{0,1}}: **{invalid_labels}**",
            f"- Ký tự điều khiển/bất thường: **{char_anomaly}**",
            f"- Phân phối nhãn: `{dist}`",
            f"- Phân phối type: `{type_dist}`",
            "",
        ])

        for pos, (_, row) in enumerate(df.iterrows()):
            a = "" if pd.isna(row[s1]) else str(row[s1])
            b = "" if pd.isna(row[s2]) else str(row[s2])
            raw_id = str(row[id_col]) if id_col and id_col in df.columns else str(pos)
            raw_label = int(row[label_col]) if pd.notna(row[label_col]) and str(row[label_col]).strip() in ("0", "1") else None
            raw_type = str(row[type_col]) if type_col and type_col in df.columns and pd.notna(row[type_col]) else ""

            issues: List[str] = []
            priority = "LOW"
            suggested = ""
            reason_parts: List[str] = []

            na, nb = normalize_text(a), normalize_text(b)
            equal_exact = a.strip() == b.strip()
            equal_norm = bool(na and na == nb)
            jac = jaccard(a, b)
            cos = float(cos_scores[pos]) if pos < len(cos_scores) else 0.0
            bleu = float(row[schema["bleu_score"]]) if schema["bleu_score"] and pd.notna(row[schema["bleu_score"]]) else None
            jac_field = float(row[schema["jac_score"]]) if schema["jac_score"] and pd.notna(row[schema["jac_score"]]) else None

            if equal_exact or equal_norm:
                if raw_label == 0:
                    issues.append("identical_sentence_normalized" if equal_norm else "identical_sentence_exact")
                    priority = "HIGH"
                    suggested = 1
                    reason_parts.append("Hai câu giống nhau hoặc chuẩn hóa về cùng nội dung nhưng nhãn gốc là 0.")

            if raw_type == "p" and raw_label == 0:
                issues.append("type_p_label_0_inconsistency")
                priority = "HIGH"
                suggested = 1
                reason_parts.append("Cột type='p' thường biểu thị paraphrase nhưng nhãn gốc là 0.")
            if raw_type.startswith("np__") and raw_label == 1:
                issues.append("adversarial_type_label_1_inconsistency")
                priority = "HIGH"
                suggested = 0
                reason_parts.append("Cột type là biến thể non-paraphrase nhưng nhãn gốc là 1.")

            if raw_label == 0 and ((jac_field is not None and jac_field >= 95) or cos >= 0.95 or jac >= 0.95):
                issues.append("high_overlap_label_0")
                if priority == "LOW":
                    priority = "MEDIUM"
                reason_parts.append(f"Mức overlap cao (Jaccard={jac:.3f}, cosine_char={cos:.3f}" + (f", jac_score={jac_field:.2f}" if jac_field is not None else "") + ").")

            if raw_label == 1 and ((jac_field is not None and jac_field < 25) or cos < 0.55 or jac < 0.25):
                issues.append("low_overlap_label_1")
                if priority == "LOW":
                    priority = "MEDIUM"
                reason_parts.append(f"Mức overlap thấp dù nhãn gốc là 1 (Jaccard={jac:.3f}, cosine_char={cos:.3f}" + (f", jac_score={jac_field:.2f}" if jac_field is not None else "") + ").")

            model_predictions: List[int] = []
            if split == "test":
                for model_name, id_map in test_pred_map.items():
                    if raw_id in id_map:
                        model_predictions.append(int(id_map[raw_id]))
                if model_predictions:
                    disagree = [p for p in model_predictions if p != raw_label]
                    if len(disagree) >= 2:
                        issues.append("multiple_model_predictions_disagree")
                        if priority == "LOW":
                            priority = "MEDIUM"
                        consensus = 1 if sum(model_predictions) * 2 >= len(model_predictions) else 0
                        if consensus != raw_label:
                            suggested = consensus
                            reason_parts.append("Ít nhất hai dự đoán mô hình hiện có khác nhãn gốc; đây chỉ là dấu hiệu, không phải bằng chứng chắc chắn.")

            word_count1 = len(a.split())
            word_count2 = len(b.split())
            if word_count1 <= 2 or word_count2 <= 2:
                issues.append("very_short_sentence")
                if priority == "LOW":
                    priority = "LOW"
                reason_parts.append("Cặp câu có một câu ngắn ≤2 từ.")
            if CONTROL_RE.search(a) or CONTROL_RE.search(b):
                issues.append("control_character")
                if priority == "LOW":
                    priority = "LOW"
                reason_parts.append("Câu chứa ký tự điều khiển hoặc ký tự ẩn bất thường.")

            if issues:
                similarity_score = jac_field if jac_field is not None else (jac * 100.0)
                model_prediction = ";".join(map(str, model_predictions)) if model_predictions else ""
                suspicious.append({
                    "source_split": split,
                    "id": raw_id,
                    "sentence1": a,
                    "sentence2": b,
                    "original_label": raw_label,
                    "type": raw_type,
                    "priority": priority,
                    "issue_types": ";".join(dict.fromkeys(issues)),
                    "similarity_score": round(float(similarity_score), 4),
                    "model_prediction": model_prediction,
                    "suggested_label": suggested,
                    "reason": " ".join(reason_parts) or "Mẫu thuộc nhóm biến thể/adversarial hoặc có bất thường về độ dài; cần xem xét thủ công.",
                    "review_status": "PENDING",
                })

    # Trùng lặp trong từng split; exact, normalized và reversed đã có trong duplicate_rows.
    duplicate_df = pd.DataFrame(duplicate_rows)
    if not duplicate_df.empty:
        duplicate_df = duplicate_df.drop_duplicates(subset=["sample_id", "source_split", "related_ids", "duplicate_type"])

    # Trùng lặp chéo split theo exact, normalized và reversed.
    cross_records: List[dict] = []
    for i, split1 in enumerate(splits):
        df1, sc1 = data[split1], schemas[split1]
        for split2 in splits[i + 1:]:
            df2, sc2 = data[split2], schemas[split2]
            for kind, level, key_fn in (
                ("cross_split_exact", "HIGH", lambda a, b: (a, b)),
                ("cross_split_normalized", "MEDIUM", lambda a, b: (normalize_text(a), normalize_text(b))),
                ("cross_split_reversed_normalized", "MEDIUM", lambda a, b: tuple(sorted((normalize_text(a), normalize_text(b))))),
            ):
                g1: Dict[Tuple[str, str], List[object]] = {}
                g2: Dict[Tuple[str, str], List[object]] = {}
                for _, r in df1.iterrows():
                    g1.setdefault(key_fn(str(r[sc1["sentence1"]]), str(r[sc1["sentence2"]])), []).append(r[sc1["id"]])
                for _, r in df2.iterrows():
                    g2.setdefault(key_fn(str(r[sc2["sentence1"]]), str(r[sc2["sentence2"]])), []).append(r[sc2["id"]])
                for key in set(g1) & set(g2):
                    ids1, ids2 = g1[key], g2[key]
                    for iid in ids1:
                        cross_records.append({"sample_id": str(iid), "source_split": split1, "related_ids": ";".join(map(str, ids2)), "related_splits": split2, "duplicate_type": kind, "duplicate_level": level, "key": " <=> ".join(key)})
                    for iid in ids2:
                        cross_records.append({"sample_id": str(iid), "source_split": split2, "related_ids": ";".join(map(str, ids1)), "related_splits": split1, "duplicate_type": kind, "duplicate_level": level, "key": " <=> ".join(key)})

    if cross_records:
        cross_df = pd.DataFrame(cross_records)
        duplicate_df = pd.concat([duplicate_df, cross_df], ignore_index=True) if not duplicate_df.empty else cross_df
        duplicate_df = duplicate_df.drop_duplicates(subset=["sample_id", "source_split", "related_ids", "duplicate_type"])

    suspicious_df = pd.DataFrame(suspicious)
    if suspicious_df.empty:
        suspicious_df = pd.DataFrame(columns=["source_split", "id", "sentence1", "sentence2", "original_label", "type", "priority", "issue_types", "similarity_score", "model_prediction", "suggested_label", "reason", "review_status"])

    suspicious_df.to_csv(audit_dir / "suspicious_samples.csv", index=False, encoding="utf-8-sig")
    if duplicate_df.empty:
        duplicate_df = pd.DataFrame(columns=["sample_id", "source_split", "related_ids", "related_splits", "duplicate_type", "duplicate_level", "key"])
    duplicate_df.to_csv(audit_dir / "duplicate_samples.csv", index=False, encoding="utf-8-sig")

    human_cols = ["source_split", "id", "sentence1", "sentence2", "original_label", "suggested_label", "reviewer_label", "review_status", "review_reason"]
    human = suspicious_df[["source_split", "id", "sentence1", "sentence2", "original_label", "suggested_label"]].copy() if not suspicious_df.empty else pd.DataFrame(columns=human_cols)
    if not human.empty:
        human["reviewer_label"] = ""
        human["review_status"] = "PENDING"
        human["review_reason"] = ""
        human = human[human_cols]
    human.to_csv(audit_dir / "human_review_template.csv", index=False, encoding="utf-8-sig")

    priority_counts = suspicious_df["priority"].value_counts().to_dict() if not suspicious_df.empty else {}
    issue_counts: Dict[str, int] = {}
    if not suspicious_df.empty:
        for issues in suspicious_df["issue_types"].fillna(""):
            for issue in str(issues).split(";"):
                if issue:
                    issue_counts[issue] = issue_counts.get(issue, 0) + 1

    quality_sections.extend([
        "## Tổng kết nghi ngờ",
        f"- Tổng mẫu đáng nghi: **{len(suspicious_df):,}**",
        f"- Theo mức ưu tiên: `{priority_counts}`",
        f"- Các nhóm vấn đề phổ biến: `{dict(sorted(issue_counts.items(), key=lambda x: x[1], reverse=True)[:15])}`",
        f"- Mẫu trùng lặp/ghi trùng: **{len(duplicate_df):,} dòng**",
        "",
        "## Giới hạn",
        "- TF-IDF/Jaccard chỉ đo tương đồng từ vựng và không chứng minh tương đương ngữ nghĩa.",
        "- Dự đoán mô hình, nếu có, chỉ là dấu hiệu hỗ trợ và không thay thế nhãn gốc.",
        "- Các đề xuất nhãn cần người dùng xem xét thủ công trước mọi thay đổi.",
        "- Test set chỉ được đọc để audit; không dùng để huấn luyện hoặc chọn tham số.",
        "",
        "## Các file checksum ba CSV gốc",
    ])
    for path, digest in original_hashes.items():
        quality_sections.append(f"- `{Path(path).name}`: `{digest}`")

    (audit_dir / "data_quality_report.md").write_text("\n".join(quality_sections), encoding="utf-8")

    run_metadata = {
        "audited_splits": splits,
        "original_sha256": original_hashes,
        "row_counts": {split: len(data[split]) for split in splits},
        "suspicious_counts": priority_counts,
        "suspicious_total": int(len(suspicious_df)),
        "duplicate_rows": int(len(duplicate_df)),
        "model_prediction_sources": list(test_pred_map.keys()),
    }
    (audit_dir / "audit_run_metadata.json").write_text(json.dumps(run_metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    # Ghi checksum cuối cùng để xác nhận không có thay đổi trong quá trình chạy.
    after_hashes = {str(raw_dir / f"{split}.csv"): sha256(raw_dir / f"{split}.csv") for split in splits}
    run_metadata["after_sha256"] = after_hashes
    run_metadata["source_files_unchanged"] = original_hashes == after_hashes
    (audit_dir / "audit_run_metadata.json").write_text(json.dumps(run_metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("Hoàn tất audit: train=%d, validation=%d, test=%d", len(data["train"]), len(data["validation"]), len(data["test"]))
    logger.info("Mẫu nghi ngờ=%d, dòng trùng lặp=%d, thư mục=%s", len(suspicious_df), len(duplicate_df), audit_dir)
    return {"train": len(data["train"]), "validation": len(data["validation"]), "test": len(data["test"]), "suspicious": len(suspicious_df), "duplicates": len(duplicate_df)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm toán dữ liệu ViePAWS mà không sửa CSV gốc.")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    raw_dir = args.raw_dir or (args.project_root / "data" / "raw")
    counts = run_audit(raw_dir=raw_dir, project_root=args.project_root)
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
