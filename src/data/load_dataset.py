"""Module tải và lưu trữ cục bộ dataset từ Hugging Face."""

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from config import RAW_DATA_DIR, get_config
from src.utils.logger import get_default_log_file, get_logger
from src.utils.paths import ensure_project_directories

logger = get_logger(__name__, log_file=get_default_log_file("load_dataset"))


def _is_raw_cache_valid(raw_dir: Path, expected_hf_name: str) -> bool:
    """Kiểm tra dữ liệu đã lưu trong data/raw/ có tồn tại và hợp lệ hay không."""
    meta_path = raw_dir / "raw_metadata.json"
    if not meta_path.exists():
        return False

    try:
        with meta_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
    except (json.JSONDecodeError, OSError):
        return False

    if metadata.get("hf_name") != expected_hf_name:
        return False

    splits_info = metadata.get("splits", {})
    if not splits_info:
        return False

    for split_name, info in splits_info.items():
        parquet_path = raw_dir / f"{split_name}.parquet"
        if not parquet_path.exists() or parquet_path.stat().st_size == 0:
            return False
        expected_rows = info.get("num_rows", -1)
        if expected_rows <= 0:
            return False

    return True


def fetch_dataset_card_text(hf_name: str) -> str:
    """Cố gắng tải nội dung Dataset Card (README.md) từ Hugging Face Hub để xác minh ý nghĩa nhãn."""
    try:
        from huggingface_hub import hf_hub_download

        readme_path = hf_hub_download(
            repo_id=hf_name,
            filename="README.md",
            repo_type="dataset",
        )
        return Path(readme_path).read_text(encoding="utf-8")
    except Exception as exc:
        logger.warning("Không thể tải README/Dataset Card từ Hub (%s): %s", hf_name, exc)
        return ""


def download_and_save_raw_dataset(
    hf_name: Optional[str] = None,
    raw_dir: Optional[Path] = None,
    force_download: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Tải dataset từ Hugging Face (hoặc đọc từ cache data/raw/) và trả về dict các DataFrame theo split."""
    ensure_project_directories()
    cfg = get_config()
    target_hf_name = hf_name or cfg.data.get("dataset", {}).get("hf_name", "ngwgsang/ViePAWS")
    target_raw_dir = Path(raw_dir) if raw_dir is not None else RAW_DATA_DIR
    target_raw_dir.mkdir(parents=True, exist_ok=True)

    if not force_download and _is_raw_cache_valid(target_raw_dir, target_hf_name):
        logger.info("Sử dụng dataset đã lưu hợp lệ tại %s", target_raw_dir)
        return load_raw_splits_from_disk(target_raw_dir)

    logger.info("Đang tải dataset '%s' từ Hugging Face...", target_hf_name)
    from datasets import load_dataset

    dataset_dict = load_dataset(target_hf_name)
    splits: Dict[str, pd.DataFrame] = {}
    splits_meta: Dict[str, dict] = {}
    dataset_info_payload: Dict[str, dict] = {}

    for split_name, hf_split in dataset_dict.items():
        df = hf_split.to_pandas()
        splits[split_name] = df

        parquet_path = target_raw_dir / f"{split_name}.parquet"
        csv_path = target_raw_dir / f"{split_name}.csv"
        df.to_parquet(parquet_path, index=False)
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        features_repr = {col: str(feat) for col, feat in hf_split.features.items()}
        splits_meta[split_name] = {
            "num_rows": int(len(df)),
            "num_columns": int(len(df.columns)),
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "hf_features": features_repr,
            "parquet_file": parquet_path.name,
            "csv_file": csv_path.name,
        }

        if not dataset_info_payload and getattr(hf_split, "info", None) is not None:
            info = hf_split.info
            dataset_info_payload = {
                "description": getattr(info, "description", "") or "",
                "citation": getattr(info, "citation", "") or "",
                "homepage": getattr(info, "homepage", "") or "",
                "license": getattr(info, "license", "") or "",
            }

        logger.info(
            "Đã lưu split '%s': %d mẫu, %d cột -> %s",
            split_name,
            len(df),
            len(df.columns),
            parquet_path,
        )

    card_text = fetch_dataset_card_text(target_hf_name)
    if card_text:
        (target_raw_dir / "dataset_card.md").write_text(card_text, encoding="utf-8")

    metadata = {
        "hf_name": target_hf_name,
        "splits": splits_meta,
        "dataset_info": dataset_info_payload,
        "has_dataset_card": bool(card_text),
    }
    with (target_raw_dir / "raw_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    logger.info("Hoàn tất lưu dữ liệu thô và metadata tại %s", target_raw_dir)
    return splits


def load_raw_splits_from_disk(raw_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """Đọc các split đã lưu từ data/raw/."""
    target_raw_dir = Path(raw_dir) if raw_dir is not None else RAW_DATA_DIR
    meta_path = target_raw_dir / "raw_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy metadata tại {meta_path}. Hãy chạy bước tải dataset trước."
        )

    with meta_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    splits: Dict[str, pd.DataFrame] = {}
    for split_name in metadata.get("splits", {}):
        parquet_path = target_raw_dir / f"{split_name}.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(f"Thiếu file dữ liệu split: {parquet_path}")
        splits[split_name] = pd.read_parquet(parquet_path)

    if not splits:
        raise ValueError(f"Không có split nào trong {meta_path}")

    return splits


def load_raw_metadata(raw_dir: Optional[Path] = None) -> dict:
    """Đọc file raw_metadata.json từ data/raw/."""
    target_raw_dir = Path(raw_dir) if raw_dir is not None else RAW_DATA_DIR
    meta_path = target_raw_dir / "raw_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {meta_path}")
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải dataset ViePAWS từ Hugging Face.")
    parser.add_argument("--hf-name", type=str, default=None, help="Tên dataset trên Hugging Face.")
    parser.add_argument("--force", action="store_true", help="Buộc tải lại dù đã có cache.")
    args = parser.parse_args()

    splits = download_and_save_raw_dataset(hf_name=args.hf_name, force_download=args.force)
    for name, df in splits.items():
        print(f"Split '{name}': shape={df.shape}, columns={list(df.columns)}")


if __name__ == "__main__":
    main()

