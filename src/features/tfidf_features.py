"""Module trích xuất đặc trưng TF-IDF và đặc trưng đối xứng cho cặp câu."""

from typing import Iterable, Tuple

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


def create_tfidf_vectorizer(
    ngram_range: Tuple[int, int] = (1, 2),
    max_features: int = 20000,
    min_df: int = 2,
    max_df: float = 0.95,
    sublinear_tf: bool = True,
    analyzer: str = "word",
    token_pattern: str = r"(?u)\b\w+\b",
) -> TfidfVectorizer:
    """Khởi tạo TfidfVectorizer với cấu hình chuẩn cho tiếng Việt (giữ cả từ đơn 1 ký tự như 'ở', 'ý')."""
    return TfidfVectorizer(
        ngram_range=tuple(ngram_range),
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
        analyzer=analyzer,
        token_pattern=token_pattern,
        lowercase=False,  # Đã xử lý nhất quán ở bước preprocessing
    )


def fit_tfidf_on_pairs(
    vectorizer: TfidfVectorizer,
    sentences_a: Iterable[str],
    sentences_b: Iterable[str],
) -> TfidfVectorizer:
    """Fit TfidfVectorizer chỉ trên tập câu A và B của train set."""
    corpus = list(sentences_a) + list(sentences_b)
    if not corpus:
        raise ValueError("Corpus huấn luyện TF-IDF không được rỗng.")
    vectorizer.fit(corpus)
    return vectorizer


def compute_rowwise_cosine_similarity(
    mat_a: sparse.spmatrix,
    mat_b: sparse.spmatrix,
) -> np.ndarray:
    """Tính Cosine Similarity theo từng cặp hàng (VA[i], VB[i]) với xử lý an toàn vector 0."""
    if mat_a.shape != mat_b.shape:
        raise ValueError(f"Kích thước hai ma trận không khớp: {mat_a.shape} vs {mat_b.shape}")

    dot_products = np.asarray(mat_a.multiply(mat_b).sum(axis=1)).ravel()
    norms_a = np.sqrt(np.asarray(mat_a.multiply(mat_a).sum(axis=1)).ravel())
    norms_b = np.sqrt(np.asarray(mat_b.multiply(mat_b).sum(axis=1)).ravel())

    denom = norms_a * norms_b
    similarities = np.zeros_like(dot_products, dtype=np.float64)
    valid_mask = denom > 1e-12
    similarities[valid_mask] = dot_products[valid_mask] / denom[valid_mask]
    return np.clip(similarities, 0.0, 1.0)


def build_symmetric_pair_features(
    mat_a: sparse.spmatrix,
    mat_b: sparse.spmatrix,
    use_abs_diff: bool = True,
    use_elem_prod: bool = True,
    use_cosine_sim: bool = True,
) -> sparse.csr_matrix:
    """Xây dựng đặc trưng đối xứng cho cặp câu (A, B) sao cho f(A, B) == f(B, A).

    Các thành phần đối xứng:
    - |VA - VB| (Absolute Difference)
    - VA * VB (Element-wise Product)
    - Cosine Similarity(VA, VB)
    """
    if mat_a.shape != mat_b.shape:
        raise ValueError(f"Kích thước hai ma trận không khớp: {mat_a.shape} vs {mat_b.shape}")

    blocks = []
    if use_abs_diff:
        blocks.append(abs(mat_a - mat_b))
    if use_elem_prod:
        blocks.append(mat_a.multiply(mat_b))
    if use_cosine_sim:
        cos_col = compute_rowwise_cosine_similarity(mat_a, mat_b).reshape(-1, 1)
        blocks.append(sparse.csr_matrix(cos_col))

    if not blocks:
        raise ValueError("Phải bật ít nhất một nhóm đặc trưng đối xứng cho SVM.")

    return sparse.hstack(blocks, format="csr")

