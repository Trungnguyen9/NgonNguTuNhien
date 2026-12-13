# Báo cáo huấn luyện lại sau duyệt nhãn

## Phạm vi dữ liệu

- Train: áp dụng 1,822 nhãn reviewer; thực tế thay đổi 663 nhãn.
- Validation: áp dụng 222 nhãn reviewer; thực tế thay đổi 95 nhãn.
- Test: không áp dụng nhãn reviewer; giữ 550 nhãn 0 và 546 nhãn 1.
- Ba CSV gốc trong `data/raw/` không thay đổi.

## Phân phối sau duyệt

| Split | Label 0 | Label 1 |
|---|---:|---:|
| Train | 3,749 | 5,111 |
| Validation | 470 | 636 |
| Test gốc | 550 | 546 |

## Kết quả test gốc

| Mô hình | Accuracy | Macro F1 | F1 label 1 |
|---|---:|---:|---:|
| TF-IDF + Cosine | 0.5000 | 0.3366 | 0.6659 |
| TF-IDF + SVM | 0.7089 | 0.6961 | 0.7585 |
| PhoBERT | 0.8668 | 0.8658 | 0.8773 |

## Kiểm thử

- Unit test: 15/15 passed.
- Đã tạo checkpoint và kết quả mới cho cả ba mô hình.
- Báo cáo so sánh được cập nhật tại `reports/model_comparison.md`.
