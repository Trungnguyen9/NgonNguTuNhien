"""Ứng dụng demo VietPara - Nhận diện câu diễn đạt tương đương ngữ nghĩa tiếng Việt."""

import streamlit as st

from src.inference.predictor import (
    SUPPORTED_MODELS,
    ModelNotTrainedError,
    check_model_availability,
    load_model_by_key,
    predict_paraphrase,
)

QUICK_EXAMPLES = [
    (
        "Ví dụ 1: Tương đương ngữ nghĩa (Đảo trạng ngữ)",
        "Vào năm 18 tuổi, ông đã giành được quyền lực trên tất cả 12 vương quốc.",
        "Ông đã giành được quyền lực trên tất cả 12 vương quốc vào năm 18 tuổi.",
    ),
    (
        "Ví dụ 2: Đảo vai trò (Khác nghĩa)",
        "Nhưng cá nước ngọt ở đây không có được môi trường thuận lợi.",
        "Nhưng môi trường thuận lợi ở đây không có được cá nước ngọt.",
    ),
    (
        "Ví dụ 3: Phủ định (Khác nghĩa)",
        "Sinh viên đã hoàn thành bài tập đúng hạn.",
        "Sinh viên chưa hoàn thành bài tập đúng hạn.",
    ),
    (
        "Ví dụ 4: Diễn đạt đồng nghĩa (Paraphrase)",
        "Anh ấy quyết định từ bỏ công việc hiện tại để khởi nghiệp.",
        "Anh ta chọn nghỉ việc bây giờ nhằm bắt đầu sự nghiệp riêng.",
    ),
    (
        "Ví dụ 5: Chủ động ↔ Bị động (Paraphrase)",
        "Đội ngũ kỹ sư đã khắc phục hoàn toàn sự cố hệ thống trong đêm.",
        "Sự cố hệ thống đã được đội ngũ kỹ sư xử lý dứt điểm vào ban đêm.",
    ),
    (
        "Ví dụ 6: Thay đổi hành động (Khác nghĩa)",
        "Giám đốc đã phê duyệt kế hoạch mở rộng chi nhánh mới.",
        "Giám đốc đã bác bỏ kế hoạch mở rộng chi nhánh mới.",
    ),
    (
        "Ví dụ 7: Sai lệch thời gian/bối cảnh (Khác nghĩa)",
        "Hội nghị khoa học quốc gia diễn ra vào ngày 15 tháng 5 tại Hà Nội.",
        "Hội nghị khoa học quốc gia diễn ra vào ngày 25 tháng 5 tại Hà Nội.",
    ),
    (
        "Ví dụ 8: Đảo chủ thể & đối tượng (Khác nghĩa)",
        "Mẹ dẫn bé đi nhà sách vào sáng Chủ nhật.",
        "Bé dẫn mẹ đi nhà sách vào sáng Chủ nhật.",
    ),
    (
        "Ví dụ 9: Phủ định tương đương (Paraphrase)",
        "Đội bóng không giành được vé vào vòng chung kết.",
        "Đội bóng đã lỡ cơ hội góp mặt tại vòng chung kết.",
    ),
    (
        "Ví dụ 10: Trùng từ vựng cao nhưng khác nghĩa",
        "Cô ấy thích đọc tiểu thuyết lịch sử vào buổi tối.",
        "Buổi tối cô ấy thường viết báo cáo lịch sử thay vì đọc tiểu thuyết.",
    ),
]


st.set_page_config(
    page_title="VietPara - Nhận diện Paraphrase tiếng Việt",
    page_icon="🔍",
    layout="centered",
)


@st.cache_resource(show_spinner="Đang tải mô hình...")
def get_cached_model(model_key: str):
    """Tải và cache mô hình một lần trong bộ nhớ Streamlit."""
    return load_model_by_key(model_key)


def _render_result(result: dict) -> None:
    """Hiển thị kết quả dự đoán và giải thích ngắn gọn."""
    label = result["label"]
    if label == 1:
        st.success(f"**Kết quả: Paraphrase (Nhãn 1)** — Hai câu **tương đương về ngữ nghĩa**.")
    else:
        st.warning(f"**Kết quả: Non-paraphrase (Nhãn 0)** — Hai câu **không tương đương về ngữ nghĩa**.")

    model_key = result.get("model_key")
    if model_key == "tfidf_cosine":
        col1, col2 = st.columns(2)
        col1.metric("Cosine Similarity", f"{result['similarity_score']:.4f}")
        col2.metric("Ngưỡng phân loại (Validation)", f"{result['threshold']:.4f}")
        st.progress(min(max(float(result["similarity_score"]), 0.0), 1.0))
        st.caption("Lưu ý: Cosine Similarity đo độ trùng từ vựng TF-IDF, không phải xác suất đã hiệu chỉnh.")
    elif model_key == "tfidf_svm":
        col1, col2 = st.columns(2)
        col1.metric("SVM Decision Score", f"{result['decision_score']:+.4f}")
        col2.metric("Biên độ |score|", f"{result['margin_magnitude']:.4f}")
        st.caption("Lưu ý: Điểm `decision_function` là khoảng cách có dấu tới siêu phẳng LinearSVC (≥ 0 → Paraphrase), không phải xác suất.")
    elif model_key == "phobert":
        col1, col2, col3 = st.columns(3)
        col1.metric("Confidence (lớp dự đoán)", f"{result['confidence']:.4f}")
        col2.metric("P(Paraphrase)", f"{result['prob_paraphrase']:.4f}")
        col3.metric("P(Non-paraphrase)", f"{result['prob_non_paraphrase']:.4f}")
        st.progress(min(max(float(result["prob_paraphrase"]), 0.0), 1.0))

    st.info(f"**Giải thích:** {result['explanation']}")

    with st.expander("Xem văn bản sau tiền xử lý của mô hình"):
        st.write(f"- **Câu A:** `{result.get('preprocessed_a', '')}`")
        st.write(f"- **Câu B:** `{result.get('preprocessed_b', '')}`")


def main() -> None:
    st.title("VietPara")
    st.subheader("Nhận diện các câu diễn đạt tương đương về ngữ nghĩa trong tiếng Việt")
    st.markdown(
        "Nhập hai câu tiếng Việt bên dưới và chọn một trong ba mô hình nghiên cứu "
        "(**TF-IDF + Cosine Similarity**, **TF-IDF + SVM**, hoặc **PhoBERT**) để kiểm tra "
        "xem hai câu có diễn đạt cùng một ý nghĩa hay không."
    )

    with st.sidebar:
        st.header("Trạng thái mô hình")
        for key, display_name in SUPPORTED_MODELS.items():
            ready, msg = check_model_availability(key)
            if ready:
                st.success(f"✔ {display_name}: Sẵn sàng")
            else:
                st.error(f"✖ {display_name}: Chưa huấn luyện")

        st.markdown("---")
        st.markdown("**Ví dụ thử nhanh (10 mẫu)**")
        for idx, (label_btn, ex_a, ex_b) in enumerate(QUICK_EXAMPLES):
            if st.button(label_btn, key=f"quick_ex_{idx}", use_container_width=True):
                st.session_state["sentence_a"] = ex_a
                st.session_state["sentence_b"] = ex_b

    selected_key = st.selectbox(
        "Chọn mô hình dự đoán",
        options=list(SUPPORTED_MODELS.keys()),
        format_func=lambda k: SUPPORTED_MODELS[k],
        index=1,
    )

    is_ready, readiness_msg = check_model_availability(selected_key)
    if not is_ready:
        st.warning(readiness_msg)

    sentence_a = st.text_area(
        "Câu A",
        key="sentence_a",
        height=100,
        placeholder="Nhập câu tiếng Việt thứ nhất...",
    )
    sentence_b = st.text_area(
        "Câu B",
        key="sentence_b",
        height=100,
        placeholder="Nhập câu tiếng Việt thứ hai...",
    )

    if st.button("Kiểm tra tương đương ngữ nghĩa", type="primary", use_container_width=True):
        if not sentence_a.strip() or not sentence_b.strip():
            st.error("Vui lòng nhập đầy đủ cả **Câu A** và **Câu B** (không được để trống).")
            return

        if not is_ready:
            st.error(f"Không thể dự đoán vì mô hình chưa sẵn sàng. {readiness_msg}")
            return

        try:
            model = get_cached_model(selected_key)
            result = predict_paraphrase(
                sentence_a=sentence_a,
                sentence_b=sentence_b,
                model_key=selected_key,
                loaded_model=model,
            )
            _render_result(result)
        except ModelNotTrainedError as exc:
            st.error(str(exc))
        except ValueError as exc:
            st.error(f"Dữ liệu đầu vào không hợp lệ: {exc}")
        except Exception as exc:
            st.error(f"Đã xảy ra lỗi khi dự đoán: {exc}")


if __name__ == "__main__":
    main()

