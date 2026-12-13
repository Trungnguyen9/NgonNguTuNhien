"""Unit test cho dataset loader và phát hiện schema."""

import pandas as pd
import pytest

from config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.data.inspect_dataset import detect_schema_columns
from src.data.load_dataset import load_raw_splits_from_disk
from src.data.preprocessing import create_validation_split_if_missing, load_processed_splits


def test_load_raw_splits_from_disk():
    if not (RAW_DATA_DIR / "raw_metadata.json").exists():
        pytest.skip("Chưa tải dữ liệu raw.")
    splits = load_raw_splits_from_disk(RAW_DATA_DIR)
    assert "train" in splits
    assert "validation" in splits
    assert "test" in splits
    assert len(splits["train"]) > 0
    assert len(splits["validation"]) > 0
    assert len(splits["test"]) > 0


def test_load_processed_splits():
    if not (PROCESSED_DATA_DIR / "train.parquet").exists():
        pytest.skip("Chưa chạy tiền xử lý.")
    splits = load_processed_splits(PROCESSED_DATA_DIR)
    for name in ("train", "validation", "test"):
        df = splits[name]
        for col in ("sentence1", "sentence2", "sentence1_tfidf", "sentence2_tfidf", "sentence1_phobert", "sentence2_phobert", "label"):
            assert col in df.columns
        assert df["label"].isin([0, 1]).all()


def test_detect_schema_columns():
    df = pd.DataFrame({
        "sentence1": ["Câu một", "Câu hai"],
        "sentence2": ["Câu 1", "Câu 2"],
        "label": [1, 0],
    })
    s1, s2, lbl = detect_schema_columns(df)
    assert s1 == "sentence1"
    assert s2 == "sentence2"
    assert lbl == "label"


def test_create_validation_split_when_missing():
    df_train = pd.DataFrame({
        "sentence1": [f"Câu A {i}" for i in range(20)],
        "sentence2": [f"Câu B {i}" for i in range(20)],
        "label": [0, 1] * 10,
    })
    splits = create_validation_split_if_missing({"train": df_train}, label_col="label", val_ratio=0.2, seed=42)
    assert "validation" in splits
    assert len(splits["train"]) == 16
    assert len(splits["validation"]) == 4

