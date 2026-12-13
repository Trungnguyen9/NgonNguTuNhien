"""Unit test cho load model, suy luận dự đoán, xử lý câu rỗng và dữ liệu không hợp lệ."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from config import TFIDF_COSINE_MODEL_DIR, TFIDF_SVM_MODEL_DIR
from src.inference.predictor import ModelNotTrainedError, load_model_by_key, predict_paraphrase
from src.models.tfidf_cosine import TfidfCosineModel
from src.models.tfidf_svm import TfidfSvmModel


def test_synthetic_train_save_load_and_symmetric_svm_prediction():
    train_a = ["hôm_nay trời nắng đẹp", "mèo đang ngủ trên ghế", "xe_buýt đến trễ", "tôi thích đọc sách"]
    train_b = ["trời hôm_nay nắng rất đẹp", "chú mèo ngủ trên ghế", "tôi ghét ăn táo", "xe_máy chạy nhanh"]
    labels = [1, 1, 0, 0]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        cos_dir = tmp_path / "cos"
        svm_dir = tmp_path / "svm"

        cos_model = TfidfCosineModel(min_df=1)
        cos_model.fit(train_a, train_b)
        cos_model.tune_threshold(train_a, train_b, labels)
        cos_model.save(cos_dir)

        loaded_cos = TfidfCosineModel.load(cos_dir)
        res_cos = loaded_cos.predict_pair("Hôm nay trời nắng đẹp", "Trời hôm nay nắng đẹp")
        assert res_cos["label"] in (0, 1)
        assert 0.0 <= res_cos["similarity_score"] <= 1.0
        assert res_cos["is_calibrated_probability"] is False

        svm_model = TfidfSvmModel(min_df=1)
        svm_model.fit(train_a, train_b, labels)
        svm_model.save(svm_dir)

        loaded_svm = TfidfSvmModel.load(svm_dir)
        res_ab = loaded_svm.predict_pair("Hôm nay trời nắng", "Xe buýt chạy nhanh")
        res_ba = loaded_svm.predict_pair("Xe buýt chạy nhanh", "Hôm nay trời nắng")
        assert res_ab["label"] == res_ba["label"]
        assert np.isclose(res_ab["decision_score"], res_ba["decision_score"], atol=1e-9)


def test_load_trained_workspace_models_and_predict():
    if not (TFIDF_COSINE_MODEL_DIR / "vectorizer.joblib").exists():
        pytest.skip("Chưa huấn luyện mô hình TF-IDF + Cosine.")
    if not (TFIDF_SVM_MODEL_DIR / "svm_model.joblib").exists():
        pytest.skip("Chưa huấn luyện mô hình TF-IDF + SVM.")

    res_cos = predict_paraphrase(
        "Nhưng cá nước ngọt ở đây không có được môi trường thuận lợi.",
        "Nhưng môi trường thuận lợi ở đây không có được cá nước ngọt.",
        model_key="tfidf_cosine",
    )
    assert res_cos["label"] in (0, 1)

    res_svm_ab = predict_paraphrase(
        "Vào năm 18 tuổi, ông đã giành được quyền lực.",
        "Ông đã giành được quyền lực vào năm 18 tuổi.",
        model_key="tfidf_svm",
    )
    res_svm_ba = predict_paraphrase(
        "Ông đã giành được quyền lực vào năm 18 tuổi.",
        "Vào năm 18 tuổi, ông đã giành được quyền lực.",
        model_key="tfidf_svm",
    )
    assert res_svm_ab["label"] == res_svm_ba["label"]
    assert np.isclose(res_svm_ab["decision_score"], res_svm_ba["decision_score"], atol=1e-9)


def test_missing_model_and_invalid_inputs(monkeypatch):
    with pytest.raises(ValueError):
        load_model_by_key("unknown_model")

    with pytest.raises(ValueError):
        predict_paraphrase("", "Câu hợp lệ", model_key="tfidf_svm")

    with pytest.raises(ValueError):
        predict_paraphrase("Câu hợp lệ", None, model_key="tfidf_svm")  # type: ignore[arg-type]

    with tempfile.TemporaryDirectory() as empty_dir:
        empty_path = Path(empty_dir)
        with pytest.raises(FileNotFoundError):
            TfidfCosineModel.load(empty_path)

        monkeypatch.setattr("src.inference.predictor.TFIDF_COSINE_MODEL_DIR", empty_path)
        with pytest.raises(ModelNotTrainedError):
            load_model_by_key("tfidf_cosine")
