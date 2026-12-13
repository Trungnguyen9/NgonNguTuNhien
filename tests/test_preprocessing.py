"""Unit test cho module tiền xử lý tiếng Việt."""

import unicodedata

import pytest

from src.data.preprocessing import (
    normalize_vietnamese_text,
    preprocess_for_phobert,
    preprocess_for_tfidf,
    validate_sentence_pair,
)


def test_unicode_nfc_and_whitespace():
    # NFD form of 'tiếng Việt'
    nfd_text = unicodedata.normalize("NFD", "  tiếng\tViệt   rất\nđẹp  ")
    cleaned = normalize_vietnamese_text(nfd_text)
    assert cleaned == unicodedata.normalize("NFC", "tiếng Việt rất đẹp")


def test_preserve_diacritics_and_negations():
    text = "Tôi không hề thích việc này, chẳng ai chưa từng mắc lỗi."
    tfidf_out = preprocess_for_tfidf(text, use_word_segmentation=True, lowercase=True)
    phobert_out = preprocess_for_phobert(text, use_word_segmentation=True, lowercase=False)

    for neg in ("không", "chẳng", "chưa"):
        assert neg in tfidf_out
        assert neg in phobert_out

    assert "Tôi" in phobert_out
    assert tfidf_out == tfidf_out.lower()


def test_validate_sentence_pair_empty_and_invalid():
    with pytest.raises(ValueError):
        validate_sentence_pair("", "Câu hợp lệ")
    with pytest.raises(ValueError):
        validate_sentence_pair("Câu hợp lệ", "   \t\n  ")
    with pytest.raises(ValueError):
        validate_sentence_pair(None, "Câu hợp lệ")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        validate_sentence_pair(123, "Câu hợp lệ")  # type: ignore[arg-type]


def test_normalize_handles_null_gracefully():
    assert normalize_vietnamese_text(None) == ""
    assert normalize_vietnamese_text(float("nan")) == ""

