# Báo cáo Đánh giá và So sánh Mô hình Nhận diện Paraphrase Tiếng Việt

- **Dataset đánh giá:** `ngwgsang/ViePAWS` — tập `test` độc lập (`1,096` cặp câu).
- **Quy ước nhãn:** `1 = Paraphrase` (tương đương ngữ nghĩa), `0 = Non-paraphrase` (không tương đương ngữ nghĩa).
- **Nguyên tắc thực nghiệm:** Tập `test` chỉ được sử dụng đúng một lần cho đánh giá cuối cùng; mọi bước tìm threshold (`TF-IDF + Cosine`), chọn `C` (`TF-IDF + SVM`) và early stopping (`PhoBERT`) chỉ dùng `train` và `validation`.

## 1. Bảng So sánh Kết quả Thực nghiệm trên Tập Test

| Mô hình | Accuracy | Precision | Recall | F1-score | Macro F1 |
|---|---:|---:|---:|---:|---:|
| TF-IDF + Cosine Similarity | 0.5000 | 0.4991 | 1.0000 | 0.6659 | 0.3366 |
| TF-IDF + SVM | 0.7089 | 0.6465 | 0.9176 | 0.7585 | 0.6961 |
| PhoBERT Fine-tuned | 0.8668 | 0.8106 | 0.9560 | 0.8773 | 0.8658 |

## 2. Chi tiết Confusion Matrix & Classification Report từng Mô hình

### TF-IDF + Cosine Similarity

- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[2, 548], [0, 546]]`
- **Ngưỡng Cosine tối ưu trên validation:** `0.08`

```text
                precision    recall  f1-score   support

Non-paraphrase     1.0000    0.0036    0.0072       550
    Paraphrase     0.4991    1.0000    0.6659       546

      accuracy                         0.5000      1096
     macro avg     0.7495    0.5018    0.3366      1096
  weighted avg     0.7505    0.5000    0.3353      1096
```

### TF-IDF + SVM

- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[276, 274], [45, 501]]`
- **Siêu tham số `C` tối ưu trên validation:** `0.5`

```text
                precision    recall  f1-score   support

Non-paraphrase     0.8598    0.5018    0.6338       550
    Paraphrase     0.6465    0.9176    0.7585       546

      accuracy                         0.7089      1096
     macro avg     0.7531    0.7097    0.6961      1096
  weighted avg     0.7535    0.7089    0.6959      1096
```

### PhoBERT Fine-tuned

- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[428, 122], [24, 522]]`
- **Checkpoint tốt nhất:** Epoch `5` (tổng thời gian fine-tune: `929.94s`)

```text
                precision    recall  f1-score   support

Non-paraphrase     0.9469    0.7782    0.8543       550
    Paraphrase     0.8106    0.9560    0.8773       546

      accuracy                         0.8668      1096
     macro avg     0.8787    0.8671    0.8658      1096
  weighted avg     0.8790    0.8668    0.8658      1096
```

## 3. Phân tích Chuyên sâu theo Cấu trúc Câu & Độ khó Ngữ nghĩa

### 3.1. Độ chính xác theo từng loại biến đổi trong ViePAWS

| Loại cặp câu | Số mẫu | TF-IDF + Cosine Similarity | TF-IDF + SVM | PhoBERT Fine-tuned |
|---|---:|---:|---:|---:|
| `np__action_permutation` | 179 | 0.00% | 63.13% | 92.18% |
| `np__context_permutation` | 179 | 1.12% | 74.86% | 93.30% |
| `np__role_permutation` | 192 | 0.00% | 15.10% | 50.00% |
| `p` | 546 | 100.00% | 91.76% | 95.60% |

### 3.2. Các tình huống thử thách đặc trưng

- **Từ vựng giống nhau (Jaccard ≥ 75%) nhưng khác nghĩa (`label=0`, n=490):** Độ chính xác → TF-IDF + Cosine Similarity: `0.20%`, TF-IDF + SVM: `48.78%`, PhoBERT Fine-tuned: `77.76%`
- **Từ ngữ ít trùng lặp hơn (Jaccard < 72%) nhưng cùng nghĩa (`label=1`, n=20):** Độ chính xác → TF-IDF + Cosine Similarity: `100.00%`, TF-IDF + SVM: `90.00%`, PhoBERT Fine-tuned: `90.00%`
- **Cặp câu chứa từ phủ định (`không`, `chẳng`, `chưa`, ..., n=129):** Độ chính xác → TF-IDF + Cosine Similarity: `53.49%`, TF-IDF + SVM: `65.12%`, PhoBERT Fine-tuned: `80.62%`

## 4. Phân tích Lỗi & Ví dụ Minh họa Thực tế

### 4.1. Trường hợp các mô hình dự đoán đúng

**Ví dụ 1** (Nhãn thật: `1 - Paraphrase`, Loại: `p`, Jaccard: `91.30%`):
- **Câu A:** Liên kết bên ngoài được cung cấp theo tiêu chuẩn ISO, Ethnologue, và cơ sở dữ liệu ngôn ngữ trực tuyến khác.
- **Câu B:** Liên kết bên ngoài được cung cấp theo tiêu chuẩn ISO, Ethnologue và cơ sở dữ liệu ngôn ngữ trực tuyến khác.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Đúng, score=`1.0000`) | TF-IDF + SVM: `1` (Đúng, score=`0.2810`) | PhoBERT Fine-tuned: `1` (Đúng, score=`0.9971`)

**Ví dụ 2** (Nhãn thật: `1 - Paraphrase`, Loại: `p`, Jaccard: `90.70%`):
- **Câu A:** Vào tháng 10 năm 2020, ban biên tập của tạp chí Marie Claire và những người trong giới thời trang đã đưa ra danh sách NOW50 bao gồm 50 nghệ sĩ và người mẫu có biểu hiện thời trang nổi bật nhất năm 2020.
- **Câu B:** Vào tháng 10 năm 2020, ban biên tập của tạp chí Marie Claire cùng những người trong giới thời trang đã đưa ra danh sách NOW50, danh sách này bao gồm 50 nghệ sĩ và người mẫu có biểu hiện thời trang nổi bật nhất năm 2020.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Đúng, score=`0.9514`) | TF-IDF + SVM: `1` (Đúng, score=`0.6155`) | PhoBERT Fine-tuned: `1` (Đúng, score=`0.9969`)

**Ví dụ 3** (Nhãn thật: `1 - Paraphrase`, Loại: `p`, Jaccard: `77.78%`):
- **Câu A:** Theo bảng xếp hạng của hệ thống sinh viên các trường Đại học tại Mỹ, Trang đứng hạng 107 đơn nữ và 50 đôi nữ.
- **Câu B:** Trang đứng hạng 107 đơn nữ và 50 đôi nữ, theo bảng xếp hạng của hệ thống sinh viên các trường Đại học tại Mỹ.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Đúng, score=`1.0000`) | TF-IDF + SVM: `1` (Đúng, score=`0.3345`) | PhoBERT Fine-tuned: `1` (Đúng, score=`0.9972`)

### 4.2. Trường hợp các mô hình cùng gặp khó khăn (dự đoán sai)

**Ví dụ 1** (Nhãn thật: `0 - Non-paraphrase`, Loại: `np__role_permutation`, Jaccard: `79.17%`):
- **Câu A:** Hàng ngàn ngôi nhà có nguy cơ sụp đổ trong bùn vào mùa hè, trong khi các ngôi làng phía bắc bị ngập lụt.
- **Câu B:** Hàng ngàn ngôi nhà bị ngập lụt trong mùa hè, trong khi các ngôi làng phía bắc có nguy cơ sụp đổ trong bùn.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Sai, score=`0.9221`) | TF-IDF + SVM: `1` (Sai, score=`0.0876`) | PhoBERT Fine-tuned: `1` (Sai, score=`0.9514`)

**Ví dụ 2** (Nhãn thật: `0 - Non-paraphrase`, Loại: `np__context_permutation`, Jaccard: `91.67%`):
- **Câu A:** Ocybadistes walkeri là một type of butterfly known as a Skipper found in eastern and southern Australia, with one subspecies found in the Northern Territory.
- **Câu B:** Ocybadistes walkeri là một type of butterfly known as a Skipper found in western and southern Australia, with one subspecies found in the Northern Territory.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Sai, score=`1.0000`) | TF-IDF + SVM: `1` (Sai, score=`0.4734`) | PhoBERT Fine-tuned: `1` (Sai, score=`0.9896`)

**Ví dụ 3** (Nhãn thật: `0 - Non-paraphrase`, Loại: `np__role_permutation`, Jaccard: `83.33%`):
- **Câu A:** Peterson tự trả cho mình mức lương 100 đô la một tuần và 50 đô la một tuần cho Gloria, người điều khiển công việc kinh doanh.
- **Câu B:** Peterson tự trả cho Gloria mức lương 100 đô la một tuần và 50 đô la một tuần cho mình, người điều khiển công việc kinh doanh.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Sai, score=`1.0000`) | TF-IDF + SVM: `1` (Sai, score=`0.2541`) | PhoBERT Fine-tuned: `1` (Sai, score=`0.9959`)

**Ví dụ 4** (Nhãn thật: `0 - Non-paraphrase`, Loại: `np__role_permutation`, Jaccard: `90.62%`):
- **Câu A:** Khi bào chữa cho mình, Bolsonaro phủ nhận, đã nói phụ nữ nên nhận được ít lương hơn đàn ông, ông tuyên bố đó là dữ liệu thống kê của IBGE.
- **Câu B:** Khi bào chữa cho mình, Bolsonaro phủ nhận, đã nói đàn ông nên nhận được ít lương hơn phụ nữ, ông tuyên bố đó là dữ liệu thống kê của IBGE.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Sai, score=`1.0000`) | TF-IDF + SVM: `1` (Sai, score=`0.3282`) | PhoBERT Fine-tuned: `1` (Sai, score=`0.5737`)

### 4.3. Từ vựng giống nhau nhưng khác nghĩa (bẫy đảo vai trò / ngữ cảnh)

**Ví dụ 1** (Nhãn thật: `0 - Non-paraphrase`, Loại: `np__role_permutation`, Jaccard: `100.00%`):
- **Câu A:** Năm 904, Đường Ai Đế bổ nhiệm Lưu Ẩn làm Thanh Hải tiết độ sứ.
- **Câu B:** Năm 904, Lưu Ẩn bổ nhiệm Đường Ai Đế làm Thanh Hải tiết độ sứ.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Sai, score=`1.0000`) | TF-IDF + SVM: `1` (Sai, score=`0.4709`) | PhoBERT Fine-tuned: `0` (Đúng, score=`0.0049`)

**Ví dụ 2** (Nhãn thật: `0 - Non-paraphrase`, Loại: `np__role_permutation`, Jaccard: `100.00%`):
- **Câu A:** Lưu Bang lấy Cận Hấp làm tướng, ngự giá thân chinh.
- **Câu B:** Cận Hấp lấy Lưu Bang làm tướng, ngự giá thân chinh.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Sai, score=`1.0000`) | TF-IDF + SVM: `1` (Sai, score=`0.2919`) | PhoBERT Fine-tuned: `0` (Đúng, score=`0.0033`)

**Ví dụ 3** (Nhãn thật: `0 - Non-paraphrase`, Loại: `np__role_permutation`, Jaccard: `100.00%`):
- **Câu A:** Xóa ván cờ trước đi, Trẫm lại đánh với khanh một ván khác vậy.
- **Câu B:** Xóa ván cờ trước đi, khanh lại đánh với Trẫm một ván khác vậy.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Sai, score=`1.0000`) | TF-IDF + SVM: `1` (Sai, score=`0.2907`) | PhoBERT Fine-tuned: `0` (Đúng, score=`0.0067`)

### 4.4. Trường hợp PhoBERT vượt qua cả hai mô hình TF-IDF

**Ví dụ 1** (Nhãn thật: `0 - Non-paraphrase`, Loại: `np__role_permutation`, Jaccard: `72.73%`):
- **Câu A:** Trong tiếng Bactria (ngôn ngữ chủ yếu viết bằng chữ Hy Lạp), tên ngôn ngữ này được gọi là ("Arya").
- **Câu B:** Arya được gọi là tên ngôn ngữ này trong tiếng Bactria (ngôn ngữ chủ yếu viết bằng chữ Hy Lạp).
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Sai, score=`0.9255`) | TF-IDF + SVM: `1` (Sai, score=`0.0812`) | PhoBERT Fine-tuned: `0` (Đúng, score=`0.0044`)

**Ví dụ 2** (Nhãn thật: `0 - Non-paraphrase`, Loại: `np__role_permutation`, Jaccard: `86.96%`):
- **Câu A:** Ông vô cùng tức giận và tuyên xử tử Vương hậu nhưng quá tức giận với Mị Hòe khiến ông đột ngột qua đời.
- **Câu B:** Vương hậu vô cùng tức giận và tuyên xử tử ông, nhưng quá tức giận với Mị Hòe khiến Vương hậu đột ngột qua đời.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Sai, score=`0.9171`) | TF-IDF + SVM: `1` (Sai, score=`0.3284`) | PhoBERT Fine-tuned: `0` (Đúng, score=`0.0048`)

**Ví dụ 3** (Nhãn thật: `0 - Non-paraphrase`, Loại: `np__context_permutation`, Jaccard: `88.89%`):
- **Câu A:** Sân bay quốc tế Hoàng Hoa Trường Sa là một trung tâm khu vực của China Southern Airlines.
- **Câu B:** Sân bay quốc tế Hoàng Hoa Trường Sa là một trung tâm quốc tế của China Southern Airlines.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Sai, score=`0.8914`) | TF-IDF + SVM: `1` (Sai, score=`0.2463`) | PhoBERT Fine-tuned: `0` (Đúng, score=`0.0037`)

### 4.5. Câu khác từ ngữ hơn nhưng tương đương ngữ nghĩa

**Ví dụ 1** (Nhãn thật: `1 - Paraphrase`, Loại: `p`, Jaccard: `70.00%`):
- **Câu A:** Trong cờ vua, Tốt chồng hay Tốt trùng là hình thế mà có hai Tốt trở lên ở cùng bên (cùng bên Trắng hoặc Đen) nằm trên cùng một cột.
- **Câu B:** Trong cờ vua, hình thái Tốt chồng hay Tốt trùng là khi có hai hoặc nhiều hơn Tốt cùng bên (cùng bên Trắng hoặc Đen) nằm trên cùng một cột.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Đúng, score=`0.6803`) | TF-IDF + SVM: `1` (Đúng, score=`0.0816`) | PhoBERT Fine-tuned: `1` (Đúng, score=`0.9963`)

**Ví dụ 2** (Nhãn thật: `1 - Paraphrase`, Loại: `p`, Jaccard: `70.00%`):
- **Câu A:** Trong các thủ tục này không có mong muốn bảo vệ thợ nề; mà đúng hơn là mục tiêu duy trì quyền của chính quyền dân sự".
- **Câu B:** Trong các thủ tục này không nhằm mục đích bảo vệ thợ nề; mà đúng hơn là để duy trì quyền của chính quyền dân sự.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Đúng, score=`0.7324`) | TF-IDF + SVM: `1` (Đúng, score=`0.1294`) | PhoBERT Fine-tuned: `0` (Sai, score=`0.0413`)

**Ví dụ 3** (Nhãn thật: `1 - Paraphrase`, Loại: `p`, Jaccard: `70.00%`):
- **Câu A:** Hoàng đế trở về Roma và đã cho cử hành một lễ khải hoàn vào năm 233.
- **Câu B:** Vào năm 233, Hoàng đế trở về Roma và đã cho cử hành một lễ khải hoàn.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Đúng, score=`1.0000`) | TF-IDF + SVM: `1` (Đúng, score=`0.2133`) | PhoBERT Fine-tuned: `1` (Đúng, score=`0.9970`)

### 4.6. Trường hợp chứa từ phủ định

**Ví dụ 1** (Nhãn thật: `1 - Paraphrase`, Loại: `p`, Jaccard: `93.75%`):
- **Câu A:** Đội tuyển Triều Tiên đứng thứ 3 trong bảng và không được vào vòng chung kết.
- **Câu B:** Đội tuyển Triều Tiên đứng thứ 3 trong bảng và không vào vòng chung kết.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Đúng, score=`0.9333`) | TF-IDF + SVM: `1` (Đúng, score=`0.1167`) | PhoBERT Fine-tuned: `1` (Đúng, score=`0.9963`)

**Ví dụ 2** (Nhãn thật: `0 - Non-paraphrase`, Loại: `np__action_permutation`, Jaccard: `83.72%`):
- **Câu A:** Trong chiến dịch của Joseph Stalin chống lại cái gọi là "những người quốc tế không có gốc rễ" (Người Do Thái), vào năm 1950, Ioffe đã bị sa thải khỏi vị trí Giám đốc LPTI và ban giám đốc.
- **Câu B:** Trong chiến dịch của Joseph Stalin chống lại cái gọi là "những người quốc tế không có gốc rễ" (Người Do Thái), vào năm 1950, Ioffe đã được bổ nhiệm vào vị trí Giám đốc LPTI và ban giám đốc.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Sai, score=`0.8584`) | TF-IDF + SVM: `0` (Đúng, score=`-0.3558`) | PhoBERT Fine-tuned: `0` (Đúng, score=`0.0031`)

**Ví dụ 3** (Nhãn thật: `0 - Non-paraphrase`, Loại: `np__role_permutation`, Jaccard: `76.00%`):
- **Câu A:** Thường thì vì sợ tốn kém luật pháp, và ngại lời qua tiếng lại, khổ chủ không dám đâm đơn kiện cáo.
- **Câu B:** Thường thì vì sợ tốn kém luật pháp và ngại lời qua tiếng lại, đơn kiện cáo không dám khổ chủ đâm.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Sai, score=`0.8641`) | TF-IDF + SVM: `1` (Sai, score=`0.2249`) | PhoBERT Fine-tuned: `0` (Đúng, score=`0.0146`)

**Ví dụ 4** (Nhãn thật: `0 - Non-paraphrase`, Loại: `np__context_permutation`, Jaccard: `76.47%`):
- **Câu A:** Đến khi sân vận động mới hoàn thành thì sân Giuseppe Meazza sẽ bị phá bỏ.
- **Câu B:** Khi sân vận động mới chưa hoàn thành thì sân Giuseppe Meazza sẽ bị phá bỏ.
- **Dự đoán:** TF-IDF + Cosine Similarity: `1` (Sai, score=`0.8670`) | TF-IDF + SVM: `0` (Đúng, score=`-0.2927`) | PhoBERT Fine-tuned: `0` (Đúng, score=`0.0042`)

## 5. Đánh giá Ưu điểm và Nhược điểm từng Phương pháp

1. **TF-IDF + Cosine Similarity (Baseline):**
   - *Ưu điểm:* Rất nhanh, dễ giải thích, không cần huấn luyện bộ phân loại phức tạp.
   - *Nhược điểm:* Bỏ qua hoàn toàn trật tự từ và vai trò ngữ nghĩa (bag-of-words). Trên ViePAWS (nơi các cặp Non-paraphrase có độ trùng từ vựng rất cao), mô hình hầu như gán nhãn `Paraphrase` cho đa số cặp câu nên Accuracy và Macro F1 thấp.
2. **TF-IDF + SVM (đặc trưng đối xứng `|VA - VB|, VA * VB, Cosine`):**
   - *Ưu điểm:* Đảm bảo tính đối xứng `f(A, B) = f(B, A)`; nhờ n-gram `(1,2)` và hiệu tuyệt đối `|VA - VB|`, SVM nhận diện được phần lớn biến đổi cục bộ về cụm từ/ngữ cảnh mà Cosine đơn thuần bỏ sót, cải thiện mạnh mẽ so với baseline.
   - *Nhược điểm:* Vẫn biểu diễn câu bằng không gian thưa rời rạc, khó nắm bắt phụ thuộc tầm xa hoặc đảo vai trò ngữ nghĩa khi hai câu có gần như cùng tập bigram.
3. **PhoBERT Fine-tuned (`vinai/phobert-base-v2`):**
   - *Ưu điểm:* Cơ chế Cross-Attention giữa hai câu `[CLS] A [SEP] [SEP] B [SEP]` cùng embedding vị trí giúp hiểu quan hệ ngữ nghĩa, trật tự từ, chủ thể–đối tượng và biến đổi ngữ cảnh tinh vi.
   - *Nhược điểm:* Tốn chi phí tính toán và thời gian fine-tuning hơn nhiều so với TF-IDF; phụ thuộc chất lượng tách từ đầu vào và độ dài tối đa (`max_length`).

## 6. Biểu đồ Đã Tạo

- `results/comparison/accuracy_comparison.png`
- `results/comparison/precision_comparison.png`
- `results/comparison/recall_comparison.png`
- `results/comparison/f1_comparison.png`
- `results/comparison/all_metrics_comparison.png`
- `results/comparison/confusion_matrices_comparison.png`
- `results/comparison/perturbation_type_accuracy.png`