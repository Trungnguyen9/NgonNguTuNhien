"""Áp dụng nhãn từ human review vào bản dữ liệu riêng để huấn luyện lại.

File CSV gốc trong data/raw không bao giờ được ghi đè. Script tạo bản dữ liệu
đã duyệt tại data/reviewed và chỉ huấn luyện sau khi người dùng đã điền reviewer_label.
"""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable

import pandas as pd

from src.data.preprocessing import run_preprocessing_pipeline


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def apply_review(raw_dir: Path, review_csv: Path, reviewed_dir: Path) -> Dict[str, object]:
    review = pd.read_csv(review_csv)
    required = {"source_split", "id", "original_label", "reviewer_label", "review_status"}
    missing = sorted(required.difference(review.columns))
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc trong review: {missing}")

    reviewed_dir.mkdir(parents=True, exist_ok=True)
    original_hashes: Dict[str, str] = {}
    result: Dict[str, object] = {"splits": {}, "review_rows": int(len(review))}

    for split in ("train", "validation", "test"):
        source_path = raw_dir / f"{split}.csv"
        target_path = reviewed_dir / f"{split}.csv"
        if not source_path.exists():
            raise FileNotFoundError(f"Thiếu CSV gốc: {source_path}")

        original_hashes[str(source_path)] = sha256(source_path)
        df = pd.read_csv(source_path)

        split_reviews = review[review["source_split"] == split].copy()
        valid_mask = split_reviews["reviewer_label"].notna()
        split_reviews = split_reviews[valid_mask].copy()

        if split == "test":
            split_reviews = split_reviews.iloc[0:0]

        invalid = split_reviews[~split_reviews["reviewer_label"].isin([0, 1])]
        if not invalid.empty:
            raise ValueError(
                f"{len(invalid)} nhãn reviewer không hợp lệ trong split '{split}'. Chỉ chấp nhận 0 hoặc 1."
            )

        if split_reviews["id"].duplicated().any():
            raise ValueError(f"Tồn tại ID duyệt trùng trong split '{split}'.")

        label_map = dict(zip(split_reviews["id"].astype(str), split_reviews["reviewer_label"].astype(int)))
        original_map = dict(zip(split_reviews["id"].astype(str), split_reviews["original_label"]))

        before = df["label"].value_counts(dropna=False).to_dict()
        df["id"] = df["id"].astype(str)
        changed_mask = df["id"].isin(label_map.keys())

        for idx in df.index[changed_mask]:
            sample_id = str(df.at[idx, "id"])
            df.at[idx, "label"] = int(label_map[sample_id])

        after = df["label"].value_counts(dropna=False).to_dict()
        changed = int(changed_mask.sum())
        actual_changed = sum(
            int(df.at[idx, "label"] != int(original_map[str(df.at[idx, "id"])]))
            for idx in df.index[changed_mask]
        )
        df.to_csv(target_path, index=False, encoding="utf-8-sig")

        result["splits"][split] = {
            "source_rows": int(len(df)),
            "review_rows": int(len(split_reviews)),
            "rows_applied": changed,
            "labels_actually_changed": actual_changed,
            "label_distribution_before": before,
            "label_distribution_after": after,
            "output": str(target_path),
            "output_sha256": sha256(target_path),
        }

    result["original_raw_sha256"] = original_hashes
    result["source_raw_files_unchanged"] = all(
        sha256(Path(path)) == digest for path, digest in original_hashes.items()
    )

    (reviewed_dir / "review_application.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Áp dụng nhãn đã duyệt vào bản dữ liệu riêng và tiền xử lý lại.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()

    project_root = args.project_root
    raw_dir = project_root / "data" / "raw"
    review_csv = project_root / "data" / "audit" / "human_review_template.csv"
    reviewed_dir = project_root / "data" / "reviewed"

    result = apply_review(raw_dir, review_csv, reviewed_dir)
    processed = run_preprocessing_pipeline(force_reprocess=True, source_dir=reviewed_dir)

    print(json.dumps({"review_application": result, "processed_splits": {k: len(v) for k, v in processed.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
