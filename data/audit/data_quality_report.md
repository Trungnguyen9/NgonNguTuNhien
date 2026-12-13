# Báo cáo chất lượng dữ liệu ViePAWS

## 1. Tổng quan

## 1. Split `train`
- Số mẫu: **8,860**
- Số cột: **7**
- Cột: `id, sentence1, sentence2, label, type, jac_score, bleu_score`
- Kiểu dữ liệu: `id:str, sentence1:str, sentence2:str, label:int64, type:str, jac_score:float64, bleu_score:float64`
- Null theo cột: `{'id': 0, 'sentence1': 0, 'sentence2': 0, 'label': 0, 'type': 0, 'jac_score': 0, 'bleu_score': 0}`
- ID trùng: **0**
- Nhãn ngoài {0,1}: **0**
- Ký tự điều khiển/bất thường: **0**
- Phân phối nhãn: `{1: 4448, 0: 4412}`
- Phân phối type: `{'p': 4448, 'np__action_permutation': 1603, 'np__context_permutation': 1419, 'np__role_permutation': 1390}`

## 2. Split `validation`
- Số mẫu: **1,106**
- Số cột: **7**
- Cột: `id, sentence1, sentence2, label, type, jac_score, bleu_score`
- Kiểu dữ liệu: `id:str, sentence1:str, sentence2:str, label:int64, type:str, jac_score:float64, bleu_score:float64`
- Null theo cột: `{'id': 0, 'sentence1': 0, 'sentence2': 0, 'label': 0, 'type': 0, 'jac_score': 0, 'bleu_score': 0}`
- ID trùng: **0**
- Nhãn ngoài {0,1}: **0**
- Ký tự điều khiển/bất thường: **0**
- Phân phối nhãn: `{0: 565, 1: 541}`
- Phân phối type: `{'p': 541, 'np__action_permutation': 201, 'np__role_permutation': 183, 'np__context_permutation': 181}`

## 3. Split `test`
- Số mẫu: **1,096**
- Số cột: **7**
- Cột: `id, sentence1, sentence2, label, type, jac_score, bleu_score`
- Kiểu dữ liệu: `id:str, sentence1:str, sentence2:str, label:int64, type:str, jac_score:float64, bleu_score:float64`
- Null theo cột: `{'id': 0, 'sentence1': 0, 'sentence2': 0, 'label': 0, 'type': 0, 'jac_score': 0, 'bleu_score': 0}`
- ID trùng: **0**
- Nhãn ngoài {0,1}: **0**
- Ký tự điều khiển/bất thường: **0**
- Phân phối nhãn: `{0: 550, 1: 546}`
- Phân phối type: `{'p': 546, 'np__role_permutation': 192, 'np__context_permutation': 179, 'np__action_permutation': 179}`

## Tổng kết nghi ngờ
- Tổng mẫu đáng nghi: **2,369**
- Theo mức ưu tiên: `{'MEDIUM': 2369}`
- Các nhóm vấn đề phổ biến: `{'high_overlap_label_0': 2281, 'multiple_model_predictions_disagree': 203}`
- Mẫu trùng lặp/ghi trùng: **0 dòng**

## Giới hạn
- TF-IDF/Jaccard chỉ đo tương đồng từ vựng và không chứng minh tương đương ngữ nghĩa.
- Dự đoán mô hình, nếu có, chỉ là dấu hiệu hỗ trợ và không thay thế nhãn gốc.
- Các đề xuất nhãn cần người dùng xem xét thủ công trước mọi thay đổi.
- Test set chỉ được đọc để audit; không dùng để huấn luyện hoặc chọn tham số.

## Các file checksum ba CSV gốc
- `train.csv`: `aa399206c5e804a8ce7f6daac34a26c49b9441e540de771d175dfaf3a21a771c`
- `validation.csv`: `c3b5450cc61fe557079ebbed081c5dc88f884111974e559da138ef9994853d72`
- `test.csv`: `7d35c77efb271ca2c7b8a108dd38716acb4b3f5c3cb14c7a8efdf8888f2479b9`