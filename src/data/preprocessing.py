"""Module tiền xử lý dữ liệu tiếng Việt tách biệt cho TF-IDF và PhoBERT."""

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from underthesea import word_tokenize

from config import PROCESSED_DATA_DIR, RAW_DATA_DIR, get_config
from src.data.inspect_dataset import detect_schema_columns
from src.data.load_dataset import download_and_save_raw_dataset, load_raw_splits_from_disk
from src.utils.logger import get_default_log_file, get_logger
from src.utils.paths import ensure_project_directories
from src.utils.seed import set_seed

logger = get_logger(__name__, log_file=get_default_log_file("preprocessing"))

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff]")
WHITESPACE_RE = re.compile(r"\s+")


def normalize_vietnamese_text(
    text: Any,
    unicode_form: str = "NFC",
    lowercase: bool = False,
) -> str:
    """Chuẩn hóa Unicode tiếng Việt, loại bỏ ký tự điều khiển và chuẩn hóa khoảng trắng.

    Lưu ý khoa học:
    - Giữ nguyên dấu tiếng Việt.
    - Không loại bỏ từ phủ định (không, chẳng, chưa, ...) hay stopwords làm biến đổi ngữ nghĩa.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        if pd.isna(text):
            return ""
        text = str(text)

    normalized = unicodedata.normalize(unicode_form, text)
    normalized = CONTROL_CHARS_RE.sub(" ", normalized)
    normalized = WHITESPACE_RE.sub(" ", normalized).strip()
    if lowercase:
        normalized = normalized.lower()
    return normalized


def segment_vietnamese_words(text: str) -> str:
    """Tách từ tiếng Việt bằng underthesea, trả về chuỗi có dấu gạch dưới '_' cho từ ghép."""
    if not text or not text.strip():
        return ""
    segmented = word_tokenize(text, format="text")
    return WHITESPACE_RE.sub(" ", segmented).strip()


def preprocess_for_tfidf(
    text: Any,
    use_word_segmentation: bool = True,
    lowercase: bool = True,
    unicode_form: str = "NFC",
) -> str:
    """Tiền xử lý dành riêng cho TF-IDF (chuẩn hóa NFC, tùy chọn tách từ, lowercase)."""
    cleaned = normalize_vietnamese_text(text, unicode_form=unicode_form, lowercase=False)
    if not cleaned:
        return ""
    if use_word_segmentation:
        cleaned = segment_vietnamese_words(cleaned)
    if lowercase:
        cleaned = cleaned.lower()
    return cleaned


def preprocess_for_phobert(
    text: Any,
    use_word_segmentation: bool = True,
    lowercase: bool = False,
    unicode_form: str = "NFC",
) -> str:
    """Tiền xử lý dành riêng cho PhoBERT (giữ hoa/thường theo model cased, tách từ kiểu RDR/underthesea)."""
    cleaned = normalize_vietnamese_text(text, unicode_form=unicode_form, lowercase=lowercase)
    if not cleaned:
        return ""
    if use_word_segmentation:
        cleaned = segment_vietnamese_words(cleaned)
    return cleaned


def validate_sentence_pair(sentence_a: Any, sentence_b: Any) -> Tuple[str, str]:
    """Kiểm tra hợp lệ hai câu đầu vào khi inference/dự đoán; ném ValueError nếu rỗng hoặc sai kiểu."""
    if not isinstance(sentence_a, str) or not isinstance(sentence_b, str):
        raise ValueError("Hai câu đầu vào phải là chuỗi ký tự (str).")

    clean_a = normalize_vietnamese_text(sentence_a)
    clean_b = normalize_vietnamese_text(sentence_b)

    if not clean_a or not clean_b:
        raise ValueError("Cả hai câu A và B đều không được để trống.")

    return clean_a, clean_b


def create_validation_split_if_missing(
    splits: Dict[str, pd.DataFrame],
    label_col: str,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """Tạo validation split từ train bằng stratified split nếu dataset chưa có validation."""
    if any(name in splits for name in ("validation", "valid", "dev")):
        return splits

    if "train" not in splits:
        raise ValueError("Dataset không có split 'train' để tách validation.")

    train_df = splits["train"]
    stratify_col = train_df[label_col] if label_col in train_df.columns and train_df[label_col].nunique() > 1 else None

    new_train, new_val = train_test_split(
        train_df,
        test_size=val_ratio,
        random_state=seed,
        stratify=stratify_col,
    )
    updated = dict(splits)
    updated["train"] = new_train.reset_index(drop=True)
    updated["validation"] = new_val.reset_index(drop=True)
    logger.info(
        "Đã tách validation từ train (ratio=%.2f, stratified=%s): train=%d, validation=%d",
        val_ratio,
        stratify_col is not None,
        len(updated["train"]),
        len(updated["validation"]),
    )
    return updated


def _batch_transform(texts: Iterable[str], fn, desc: str) -> List[str]:
    """Áp dụng hàm tiền xử lý lên danh sách văn bản kèm thanh tiến trình."""
    results: List[str] = []
    for t in tqdm(texts, desc=desc, leave=False):
        results.append(fn(t))
    return results


def preprocess_dataframe(
    df: pd.DataFrame,
    sent1_col: str,
    sent2_col: str,
    label_col: str,
    id_col: Optional[str] = None,
    type_col: Optional[str] = None,
    unicode_form: str = "NFC",
    lowercase_tfidf: bool = True,
    lowercase_phobert: bool = False,
    segment_tfidf: bool = True,
    segment_phobert: bool = True,
    remove_empty_or_null: bool = True,
    split_name: str = "split",
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Tiền xử lý một split DataFrame và giữ cả dạng clean, tfidf, phobert."""
    initial_rows = len(df)
    work_df = df.copy()

    # Loại bỏ null ở cột cốt lõi
    if remove_empty_or_null:
        work_df = work_df.dropna(subset=[sent1_col, sent2_col, label_col]).copy()

    work_df["sentence1_clean"] = [
        normalize_vietnamese_text(x, unicode_form=unicode_form, lowercase=False)
        for x in work_df[sent1_col]
    ]
    work_df["sentence2_clean"] = [
        normalize_vietnamese_text(x, unicode_form=unicode_form, lowercase=False)
        for x in work_df[sent2_col]
    ]

    if remove_empty_or_null:
        non_empty_mask = (work_df["sentence1_clean"] != "") & (work_df["sentence2_clean"] != "")
        work_df = work_df[non_empty_mask].copy()

    after_filter_rows = len(work_df)

    # Tách từ tiếng Việt một lần cho câu clean nếu cả TF-IDF và PhoBERT đều dùng word segmentation
    if segment_tfidf and segment_phobert:
        seg1 = _batch_transform(work_df["sentence1_clean"], segment_vietnamese_words, f"[{split_name}] word_seg S1")
        seg2 = _batch_transform(work_df["sentence2_clean"], segment_vietnamese_words, f"[{split_name}] word_seg S2")
        work_df["sentence1_tfidf"] = [s.lower() if lowercase_tfidf else s for s in seg1]
        work_df["sentence2_tfidf"] = [s.lower() if lowercase_tfidf else s for s in seg2]
        work_df["sentence1_phobert"] = [s.lower() if lowercase_phobert else s for s in seg1]
        work_df["sentence2_phobert"] = [s.lower() if lowercase_phobert else s for s in seg2]
    else:
        work_df["sentence1_tfidf"] = _batch_transform(
            work_df["sentence1_clean"],
            lambda x: preprocess_for_tfidf(x, use_word_segmentation=segment_tfidf, lowercase=lowercase_tfidf, unicode_form=unicode_form),
            f"[{split_name}] tfidf S1",
        )
        work_df["sentence2_tfidf"] = _batch_transform(
            work_df["sentence2_clean"],
            lambda x: preprocess_for_tfidf(x, use_word_segmentation=segment_tfidf, lowercase=lowercase_tfidf, unicode_form=unicode_form),
            f"[{split_name}] tfidf S2",
        )
        work_df["sentence1_phobert"] = _batch_transform(
            work_df["sentence1_clean"],
            lambda x: preprocess_for_phobert(x, use_word_segmentation=segment_phobert, lowercase=lowercase_phobert, unicode_form=unicode_form),
            f"[{split_name}] phobert S1",
        )
        work_df["sentence2_phobert"] = _batch_transform(
            work_df["sentence2_clean"],
            lambda x: preprocess_for_phobert(x, use_word_segmentation=segment_phobert, lowercase=lowercase_phobert, unicode_form=unicode_form),
            f"[{split_name}] phobert S2",
        )

    out_df = pd.DataFrame()
    if id_col and id_col in work_df.columns:
        out_df["id"] = work_df[id_col].astype(str)
    else:
        out_df["id"] = [f"{split_name}_{i}" for i in range(len(work_df))]

    out_df["sentence1"] = work_df["sentence1_clean"]
    out_df["sentence2"] = work_df["sentence2_clean"]
    out_df["sentence1_tfidf"] = work_df["sentence1_tfidf"]
    out_df["sentence2_tfidf"] = work_df["sentence2_tfidf"]
    out_df["sentence1_phobert"] = work_df["sentence1_phobert"]
    out_df["sentence2_phobert"] = work_df["sentence2_phobert"]
    out_df["label"] = work_df[label_col].astype(int)

    if type_col and type_col in work_df.columns:
        out_df["type"] = work_df[type_col].astype(str)

    out_df = out_df.reset_index(drop=True)
    stats = {
        "initial_rows": int(initial_rows),
        "after_filter_rows": int(after_filter_rows),
        "removed_rows": int(initial_rows - after_filter_rows),
        "label_0_count": int((out_df["label"] == 0).sum()),
        "label_1_count": int((out_df["label"] == 1).sum()),
    }
    return out_df, stats


def run_preprocessing_pipeline(force_reprocess: bool = False, source_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """Chạy toàn bộ pipeline tiền xử lý và lưu kết quả vào data/processed/."""
    ensure_project_directories()
    cfg = get_config()
    set_seed(cfg.random_seed)

    meta_out_path = PROCESSED_DATA_DIR / "preprocessing_metadata.json"
    if not force_reprocess and meta_out_path.exists():
        expected_files = [PROCESSED_DATA_DIR / f"{s}.parquet" for s in ("train", "validation", "test")]
        if all(p.exists() and p.stat().st_size > 0 for p in expected_files):
            logger.info("Đã có dữ liệu tiền xử lý hợp lệ tại %s, bỏ qua xử lý lại.", PROCESSED_DATA_DIR)
            return {s: pd.read_parquet(PROCESSED_DATA_DIR / f"{s}.parquet") for s in ("train", "validation", "test")}

    if source_dir is not None:
        logger.info("Đọc dữ liệu đã duyệt từ thư mục: %s", source_dir)
        raw_splits = {}
        for split_name in ("train", "validation", "test"):
            csv_path = Path(source_dir) / f"{split_name}.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"Thiếu CSV đã duyệt: {csv_path}")
            raw_splits[split_name] = pd.read_csv(csv_path)
    else:
        logger.info("Tải dữ liệu thô từ các nguồn gốc...")
        try:
            raw_splits = load_raw_splits_from_disk(RAW_DATA_DIR)
        except FileNotFoundError:
            raw_splits = download_and_save_raw_dataset()

    ds_cfg = cfg.data.get("dataset", {})
    prep_cfg = cfg.data.get("preprocessing", {})

    sample_df = next(iter(raw_splits.values()))
    det_s1, det_s2, det_lbl = detect_schema_columns(sample_df)
    sent1_col = ds_cfg.get("sentence1_col") or det_s1
    sent2_col = ds_cfg.get("sentence2_col") or det_s2
    label_col = ds_cfg.get("label_col") or det_lbl
    id_col = ds_cfg.get("id_col")
    type_col = ds_cfg.get("type_col")

    if not sent1_col or not sent2_col or not label_col:
        raise ValueError(f"Không xác định được cột bắt buộc: sent1={sent1_col}, sent2={sent2_col}, label={label_col}")

    raw_splits = create_validation_split_if_missing(
        raw_splits,
        label_col=label_col,
        val_ratio=float(ds_cfg.get("validation_split_ratio", 0.1)),
        seed=cfg.random_seed,
    )

    processed_splits: Dict[str, pd.DataFrame] = {}
    split_stats: Dict[str, Dict[str, int]] = {}

    for split_name, df in raw_splits.items():
        norm_split_name = "validation" if split_name in ("valid", "dev") else split_name
        proc_df, stats = preprocess_dataframe(
            df=df,
            sent1_col=sent1_col,
            sent2_col=sent2_col,
            label_col=label_col,
            id_col=id_col,
            type_col=type_col,
            unicode_form=prep_cfg.get("unicode_normalization", "NFC"),
            lowercase_tfidf=bool(prep_cfg.get("lowercase_for_tfidf", True)),
            lowercase_phobert=bool(prep_cfg.get("lowercase_for_phobert", False)),
            segment_tfidf=bool(prep_cfg.get("use_word_segmentation_tfidf", True)),
            segment_phobert=bool(prep_cfg.get("use_word_segmentation_phobert", True)),
            remove_empty_or_null=bool(prep_cfg.get("remove_empty_or_null", True)),
            split_name=norm_split_name,
        )
        out_parquet = PROCESSED_DATA_DIR / f"{norm_split_name}.parquet"
        proc_df.to_parquet(out_parquet, index=False)
        processed_splits[norm_split_name] = proc_df
        split_stats[norm_split_name] = stats
        logger.info("Đã lưu split '%s' đã tiền xử lý (%d mẫu) -> %s", norm_split_name, len(proc_df), out_parquet)

    metadata = {
        "source_dir": str(source_dir) if source_dir is not None else str(RAW_DATA_DIR),
        "reviewed_labels_applied": source_dir is not None,
        "hf_name": ds_cfg.get("hf_name", "ngwgsang/ViePAWS"),
        "columns_used": {
            "sentence1": sent1_col,
            "sentence2": sent2_col,
            "label": label_col,
            "id": id_col,
            "type": type_col,
        },
        "preprocessing_config": prep_cfg,
        "split_stats": split_stats,
    }
    with meta_out_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    logger.info("Hoàn tất pipeline tiền xử lý. Metadata lưu tại %s", meta_out_path)
    return processed_splits


def load_processed_splits(processed_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """Đọc các split đã tiền xử lý từ data/processed/."""
    target_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
    splits: Dict[str, pd.DataFrame] = {}
    for split_name in ("train", "validation", "test"):
        path = target_dir / f"{split_name}.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy dữ liệu đã tiền xử lý tại {path}. Hãy chạy 'python -m src.data.preprocessing' trước."
            )
        splits[split_name] = pd.read_parquet(path)
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy pipeline tiền xử lý dữ liệu ViePAWS.")
    parser.add_argument("--force", action="store_true", help="Chạy lại tiền xử lý dù đã có file.")
    args = parser.parse_args()

    splits = run_preprocessing_pipeline(force_reprocess=args.force)
    for name, df in splits.items():
        print(f"[{name}] shape={df.shape}, cols={list(df.columns)}")
        print("  sample S1 tfidf :", df["sentence1_tfidf"].iloc[0])
        print("  sample S1 phobert:", df["sentence1_phobert"].iloc[0])


if __name__ == "__main__":
    main()

