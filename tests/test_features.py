"""Unit test cho trích xuất đặc trưng TF-IDF và tính đối xứng của đặc trưng SVM."""

import numpy as np

from src.features.tfidf_features import (
    build_symmetric_pair_features,
    compute_rowwise_cosine_similarity,
    create_tfidf_vectorizer,
    fit_tfidf_on_pairs,
)


def test_tfidf_cosine_and_zero_vector_guard():
    vec = create_tfidf_vectorizer(ngram_range=(1, 2), min_df=1)
    fit_tfidf_on_pairs(vec, ["học_sinh đi học", "trời hôm_nay đẹp"], ["sinh_viên đi học", "trời mưa to"])

    mat_a = vec.transform(["học_sinh đi học", "từ_khóa_lạ_không_tồn_tại"])
    mat_b = vec.transform(["học_sinh đi học", "trời hôm_nay đẹp"])
    sims = compute_rowwise_cosine_similarity(mat_a, mat_b)

    assert np.isclose(sims[0], 1.0, atol=1e-6)
    assert np.isclose(sims[1], 0.0, atol=1e-6)


def test_svm_pair_features_are_symmetric():
    vec = create_tfidf_vectorizer(ngram_range=(1, 2), min_df=1)
    s_a = ["cá nước_ngọt ở đây không có môi_trường tốt", "hà_nội là thủ_đô việt_nam"]
    s_b = ["môi_trường tốt ở đây không có cá nước_ngọt", "thủ_đô của việt_nam là hà_nội"]
    fit_tfidf_on_pairs(vec, s_a, s_b)

    va = vec.transform(s_a)
    vb = vec.transform(s_b)

    feat_ab = build_symmetric_pair_features(va, vb, use_abs_diff=True, use_elem_prod=True, use_cosine_sim=True)
    feat_ba = build_symmetric_pair_features(vb, va, use_abs_diff=True, use_elem_prod=True, use_cosine_sim=True)

    assert feat_ab.shape == feat_ba.shape
    assert np.allclose(feat_ab.toarray(), feat_ba.toarray(), atol=1e-12)

