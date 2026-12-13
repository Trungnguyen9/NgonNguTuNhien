# VietPara — Báo cáo phân tích và kiểm kê repository

## 1. Phạm vi khảo sát
Tài liệu này được xây dựng bằng cách đọc mã nguồn thực tế, cấu hình, module kiểm thử, notebook, dữ liệu kết quả và các báo cáo hiện có. Không thực hiện huấn luyện mới trong quá trình xây dựng tài liệu.

## 2. Entry point và luồng chính
- Giao diện: `app.py` chạy bằng Streamlit.
- CLI: `run_pipeline.py` điều phối download, inspect, preprocess, train-cosine, train-svm, train-phobert, compare và predict.
- Inference chung: `src/inference/predictor.py`.

## 3. Cấu trúc repository
| Thư mục/File | Chức năng |
|---|---|
| `app.py` | Giao diện Streamlit và tương tác dự đoán |
| `config.py` | Tải cấu hình, định nghĩa nhãn và export đường dẫn |
| `run_pipeline.py` | CLI điều phối pipeline |
| `configs/*.yaml` | Cấu hình dữ liệu và hyperparameter |
| `src/data/` | Tải, khảo sát, tiền xử lý và chuẩn hóa dữ liệu |
| `src/features/` | TF-IDF và đặc trưng cặp câu đối xứng |
| `src/models/` | Wrapper ba mô hình |
| `src/training/` | Huấn luyện và đánh giá ba mô hình |
| `src/evaluation/` | Metrics, confusion matrix và so sánh mô hình |
| `src/inference/` | Availability, loading và inference thống nhất |
| `src/audit/` | Audit dữ liệu, áp dụng nhãn đã duyệt |
| `src/utils/` | Đường dẫn, logger, seed |
| `data/raw/` | Dữ liệu gốc ViePAWS |
| `data/processed/` | Parquet đã tiền xử lý |
| `data/reviewed/` | Bản CSV train/validation sau duyệt và test gốc |
| `models/` | Vectorizer, SVM, threshold và checkpoint PhoBERT |
| `results/` | Metrics, predictions, lịch sử huấn luyện và biểu đồ |
| `reports/` | Báo cáo Markdown tổng hợp |
| `notebooks/` | Bốn notebook hỗ trợ khám phá và phân tích |
| `tests/` | Unit test dataset, preprocessing, features và prediction |

## 4. Dữ liệu
ViePAWS có 7 cột: `id`, `sentence1`, `sentence2`, `label`, `type`, `jac_score`, `bleu_score`. Các split thực tế có 8,860 train, 1,106 validation và 1,096 test. Báo cáo dataset ghi nhãn ban đầu train 50.20% label 1 / 49.80% label 0, validation 48.92% / 51.08%, test 49.82% / 50.18%. Sau quy trình người dùng duyệt, train có 5,111 label 1 và 3,749 label 0; validation có 636 và 470; test được giữ nguyên 546 và 550.

## 5. Tiền xử lý
- `normalize_vietnamese_text()`: NFC, loại ký tự điều khiển, chuẩn hóa whitespace.
- TF-IDF: lowercase True, word segmentation underthesea True, cột `sentence1_tfidf`, `sentence2_tfidf`.
- PhoBERT: lowercase False, word segmentation True, cột `sentence1_phobert`, `sentence2_phobert`.
- Từ phủ định không bị loại bỏ trong preprocessing.

## 6. Ba phương pháp
### TF-IDF + Cosine
Vectorizer `(1,2)`, tối đa 20,000 features, fit chỉ trên train. Ngưỡng được chọn trên validation bằng F1. Thực nghiệm cuối có threshold 0.08.

### TF-IDF + SVM
Vectorizer tối đa 25,000 features, đặc trưng đối xứng `|VA-VB|`, `VA*VB`, và Cosine. LinearSVC chọn `C=0.5` trên validation.

### PhoBERT
Checkpoint `vinai/phobert-base-v2`, max_length 192, batch 8, effective batch 16, AdamW learning rate 2e-5, weight decay 0.01, warmup 10%, 5 epochs, patience 2, fp16 trên CUDA. Checkpoint tốt nhất tại epoch 5 trong lần huấn luyện hiện tại.

## 7. Kết quả test thực tế
| Mô hình | Accuracy | Precision | Recall | F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Cosine | 0.5 | 0.499086 | 1.0 | 0.665854 | 0.33655 |
| TF-IDF + SVM | 0.708942 | 0.646452 | 0.917582 | 0.758516 | 0.696135 |
| PhoBERT | 0.866788 | 0.810559 | 0.956044 | 0.877311 | 0.865801 |

## 8. Inference
Người dùng nhập hai câu → kiểm tra rỗng và kiểu chuỗi → tiền xử lý theo mô hình → tải model cache trong Streamlit → model trả label và điểm tương ứng → giao diện hiển thị label, similarity/decision/softmax và giải thích.

## 9. Kiểm thử
Bộ test bao phủ feature, preprocessing, dataset, prediction và audit. Bản kiểm thử mới nhất ghi nhận 15 test passed. Không có test nào có thể chứng minh toàn bộ hệ thống được kiểm thử đầy đủ.

## 10. Phần chưa xác định
- Không xác định đầy đủ notebook đã lưu output vì các notebook này ghi nhận chưa chạy trong workspace.
- Không xác định lịch sử huấn luyện trước lần huấn luyện hiện tại ngoài artifacts hiện tại.
- Không xác định dữ liệu Augmentation/Hard Negative Mining vì không tìm thấy implementation tương ứng.
