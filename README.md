# VietPara — Nghiên cứu và Xây dựng Mô hình Nhận diện Các Câu Diễn đạt Tương đương Ngữ nghĩa trong Tiếng Việt

**VietPara** là dự án nghiên cứu và ứng dụng minh họa cho bài toán **Vietnamese Paraphrase Detection** (Nhận diện cặp câu đồng nghĩa / tương đương ngữ nghĩa tiếng Việt) trên bộ dữ liệu đối kháng **ViePAWS** (`ngwgsang/ViePAWS`).

---

## 1. Giới thiệu Đề tài & Mục tiêu

- **Tên đề tài:** Nghiên cứu và xây dựng mô hình nhận diện các câu diễn đạt tương đương về ngữ nghĩa trong tiếng Việt.
- **Tên ứng dụng demo:** **VietPara** (xây dựng bằng Streamlit).
- **Bài toán:** Cho đầu vào gồm **Câu A** và **Câu B** tiếng Việt, mô hình dự đoán:
  - `1` (**Paraphrase**): Hai câu tương đương về ngữ nghĩa.
  - `0` (**Non-paraphrase**): Hai câu không tương đương về ngữ nghĩa.
  - Kèm theo điểm đo phù hợp với bản chất từng mô hình (Cosine Similarity, SVM Decision Score, hoặc PhoBERT Softmax Probability).
- **Mục tiêu nghiên cứu:** Xây dựng, đánh giá và so sánh thực nghiệm 3 phương pháp trên cùng một tập test độc lập:
  1. **TF-IDF + Cosine Similarity** (Baseline dựa trên tương đồng từ vựng).
  2. **TF-IDF + SVM** (Học có giám sát với đặc trưng cặp câu đối xứng).
  3. **PhoBERT Fine-tuning** (`vinai/phobert-base-v2`, Transformer tiền huấn luyện cho tiếng Việt).

---

## 2. Dataset (`ngwgsang/ViePAWS`)

ViePAWS là tập dữ liệu chuẩn tiếng Việt cho bài toán Paraphrase Identification có độ trùng lặp từ vựng cao (adversarial lexical overlap), gồm **11,062 cặp câu** chia sẵn thành 3 split không chồng lấn:
- `train`: **8,860** mẫu (`50.20%` nhãn `1`, `49.80%` nhãn `0`)
- `validation`: **1,106** mẫu (`48.92%` nhãn `1`, `51.08%` nhãn `0`)
- `test`: **1,096** mẫu (`49.82%` nhãn `1`, `50.18%` nhãn `0`)

Các cột dữ liệu gồm `id`, `sentence1`, `sentence2`, `label`, `type` (`p`, `np__role_permutation`, `np__action_permutation`, `np__context_permutation`), `jac_score`, `bleu_score`. Chi tiết khảo sát xem tại `reports/dataset_analysis.md`.

---

## 3. Giải thích Ba Phương pháp

1. **TF-IDF + Cosine Similarity (Baseline):**
   - Tách từ tiếng Việt bằng `underthesea`, lowercase, chuẩn hóa NFC, giữ nguyên dấu và từ phủ định.
   - Vector hóa bằng `TfidfVectorizer` (chỉ fit trên `train`), tính độ tương đồng Cosine giữa `VA` và `VB`.
   - Tìm ngưỡng phân loại tối ưu trên tập `validation` (tối đa hóa F1-score) rồi đánh giá một lần trên `test`.
   - *Lưu ý khoa học:* Cosine Similarity là độ đo tương đồng từ vựng trong `[0, 1]`, không phải xác suất đã được hiệu chỉnh.

2. **TF-IDF + SVM (`LinearSVC` với đặc trưng đối xứng):**
   - Xây dựng vector đặc trưng cặp câu **đối xứng** khi hoán đổi `(A, B) ↔ (B, A)`:
     - Hiệu tuyệt đối: `|VA - VB|`
     - Tích từng phần tử: `VA * VB`
     - Độ tương đồng Cosine: `cosine_similarity(VA, VB)`
   - Nhờ tính đối xứng, mô hình cho kết quả giống hệt nhau bất kể thứ tự nhập Câu A và Câu B.
   - Tối ưu siêu tham số `C` trên tập `validation` (không chạm tập `test`).
   - *Lưu ý khoa học:* Đầu ra `decision_function` là khoảng cách có dấu tới siêu phẳng phân tách, không phải xác suất hiệu chỉnh.

3. **PhoBERT Fine-tuning (`vinai/phobert-base-v2`):**
   - Áp dụng pipeline tiền xử lý riêng: giữ nguyên chữ hoa/thường (cased), chuẩn hóa NFC, tách từ tiếng Việt với dấu `_` nối từ ghép phù hợp với tokenizer của PhoBERT.
   - Đưa cặp câu qua kiến trúc Cross-Encoder (`AutoModelForSequenceClassification`, 2 nhãn), fine-tune với AdamW, linear warmup, mixed precision (`fp16` trên GPU nếu có), early stopping theo `val_f1` và lưu checkpoint tốt nhất.

---

## 4. Kiến trúc Hệ thống & Cấu trúc Thư mục

```text
code/
├── app.py                        # Giao diện Streamlit VietPara
├── config.py                     # Nạp cấu hình tập trung từ configs/ và paths
├── run_pipeline.py               # CLI thống nhất điều phối toàn bộ pipeline
├── requirements.txt              # Danh sách thư viện tương thích
├── README.md
├── configs/
│   ├── data_config.yaml          # Cấu hình dataset và preprocessing
│   └── model_config.yaml         # Siêu tham số 3 mô hình & random seed
├── data/
│   ├── raw/                      # Dữ liệu gốc tải từ Hugging Face (.parquet, .csv, metadata)
│   └── processed/                # Dữ liệu đã tiền xử lý tách biệt cho TF-IDF và PhoBERT
├── models/
│   ├── tfidf_cosine/             # Vectorizer, threshold và config đã lưu
│   ├── tfidf_svm/                # Vectorizer, LinearSVC và config đã lưu
│   └── phobert/                  # Checkpoint PhoBERT tốt nhất
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_comparison.ipynb
│   └── 04_error_analysis.ipynb
├── reports/
│   ├── dataset_analysis.md       # Báo cáo khảo sát dataset ViePAWS
│   └── model_comparison.md       # Báo cáo kết quả thực nghiệm & phân tích lỗi
├── results/
│   ├── tfidf_cosine/
│   ├── tfidf_svm/
│   ├── phobert/
│   └── comparison/               # Bảng so sánh CSV/JSON và các biểu đồ PNG
├── src/
│   ├── data/                     # load_dataset.py, inspect_dataset.py, preprocessing.py
│   ├── features/                 # tfidf_features.py (đặc trưng đối xứng)
│   ├── models/                   # tfidf_cosine.py, tfidf_svm.py, phobert.py
│   ├── training/                 # train_tfidf_cosine.py, train_tfidf_svm.py, train_phobert.py
│   ├── evaluation/               # evaluate.py, compare_models.py
│   ├── inference/                # predictor.py (tải model & dự đoán thống nhất)
│   └── utils/                    # paths.py, seed.py, logger.py
└── tests/                        # Unit test bằng pytest
```

---

## 5. Công nghệ Sử dụng

- **Ngôn ngữ:** Python 3.11 (Windows 11)
- **NLP & Deep Learning:** `torch`, `transformers`, `accelerate`, `datasets`, `underthesea`
- **Machine Learning & Data:** `scikit-learn`, `pandas`, `numpy`, `scipy`, `pyarrow`, `joblib`
- **Trực quan hóa & Giao diện:** `matplotlib`, `seaborn`, `streamlit`
- **Kiểm thử:** `pytest`

---

## 6. Hướng dẫn Cài đặt trên Windows (PowerShell)

### Bước 1: Tạo và kích hoạt Virtual Environment (`.venv`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

*(Nếu PowerShell báo lỗi ExecutionPolicy khi chạy `Activate.ps1`, có thể chạy trực tiếp python trong `.venv` như `.\.venv\Scripts\python.exe` hoặc chạy `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.)*

### Bước 2: Cài đặt PyTorch và các thư viện phụ thuộc

Nếu máy có **GPU NVIDIA hỗ trợ CUDA 12.4**:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Nếu chỉ chạy trên **CPU**:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## 7. Hướng dẫn Chạy Pipeline (PowerShell)

Tất cả các giai đoạn có thể chạy độc lập bằng module Python hoặc qua `run_pipeline.py`:

### 1. Tải và khảo sát dataset ViePAWS

```powershell
.\.venv\Scripts\python.exe -m src.data.inspect_dataset
# Hoặc: .\.venv\Scripts\python.exe run_pipeline.py inspect
```

Kết quả lưu tại `data/raw/` và `reports/dataset_analysis.md`.

### 2. Tiền xử lý dữ liệu

```powershell
.\.venv\Scripts\python.exe -m src.data.preprocessing
# Hoặc: .\.venv\Scripts\python.exe run_pipeline.py preprocess
```

Kết quả lưu tại `data/processed/`.

### 3. Huấn luyện & Đánh giá TF-IDF + Cosine Similarity (Baseline)

```powershell
.\.venv\Scripts\python.exe -m src.training.train_tfidf_cosine
# Hoặc: .\.venv\Scripts\python.exe run_pipeline.py train-cosine
```

### 4. Huấn luyện & Đánh giá TF-IDF + SVM

```powershell
.\.venv\Scripts\python.exe -m src.training.train_tfidf_svm
# Hoặc: .\.venv\Scripts\python.exe run_pipeline.py train-svm
```

### 5. Fine-tune & Đánh giá PhoBERT (`vinai/phobert-base-v2`)

**Lưu ý quan trọng về xác thực Hugging Face:** Repo `vinai/phobert-base-v2` trên Hugging Face yêu cầu chấp nhận điều khoản (gated repo) và đăng nhập token trước khi tải:
1. Đăng nhập tài khoản Hugging Face trên trình duyệt và truy cập `https://huggingface.co/vinai/phobert-base-v2` để nhấn đồng ý điều khoản truy cập.
2. Tạo Access Token (Read) tại Hugging Face Settings -> Access Tokens.
3. Đăng nhập trong PowerShell hoặc đặt biến môi trường `HF_TOKEN`:

```powershell
.\.venv\Scripts\hf.exe auth login
# Hoặc đặt biến môi trường tạm thời trong phiên PowerShell:
# $env:HF_TOKEN = "hf_xxxxxxxxxxxxxxxxxxxxx"
```

Sau khi xác thực, chạy lệnh huấn luyện PhoBERT:

```powershell
.\.venv\Scripts\python.exe -m src.training.train_phobert
# Hoặc: .\.venv\Scripts\python.exe run_pipeline.py train-phobert
```

*(Nếu máy không có GPU hoặc thiếu VRAM, có thể đưa mã nguồn lên Google Colab bật GPU T4, cài `requirements.txt`, đăng nhập `HF_TOKEN`, chạy `python -m src.training.train_phobert` và tải thư mục `models/phobert/` + `results/phobert/` về máy.)*

### 6. So sánh mô hình & Tạo báo cáo phân tích lỗi

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.compare_models
# Hoặc: .\.venv\Scripts\python.exe run_pipeline.py compare
```

### 7. Chạy Unit Test

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 8. Hướng dẫn Chạy & Sử dụng Ứng dụng VietPara

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Sau khi mở trình duyệt (mặc định `http://localhost:8501`):
1. Kiểm tra trạng thái sẵn sàng của 3 mô hình ở thanh bên trái (Sidebar).
2. Chọn mô hình muốn thử nghiệm (**TF-IDF + Cosine Similarity**, **TF-IDF + SVM**, hoặc **PhoBERT**).
3. Nhập **Câu A** và **Câu B** (hoặc nhấn các nút ví dụ nhanh ở Sidebar).
4. Nhấn **Kiểm tra tương đương ngữ nghĩa** để xem nhãn dự đoán (`Paraphrase` / `Non-paraphrase`), điểm số tương ứng và giải thích ngắn gọn.

---

## 9. Các Lỗi Thường Gặp & Cách Khắc Phục

- **`401 Unauthorized / GatedRepoError` khi tải `vinai/phobert-base-v2`:** Bạn chưa chấp nhận điều khoản repo trên Hugging Face hoặc chưa chạy `hf auth login` / chưa thiết lập `HF_TOKEN`.
- **`CUDA OutOfMemoryError` khi fine-tune PhoBERT:** Giảm `batch_size` (ví dụ xuống `4`) và tăng `gradient_accumulation_steps` (lên `4`), hoặc giảm `max_length` (xuống `128`) trong `configs/model_config.yaml`.
- **Giao diện VietPara báo mô hình chưa được huấn luyện:** Ứng dụng không sinh kết quả giả; hãy chạy lệnh huấn luyện tương ứng ở mục 7 trước khi dự đoán bằng mô hình đó.

---

## 10. Hạn chế của Dự án

- Hai mô hình TF-IDF biểu diễn văn bản dạng túi từ / n-gram rời rạc nên gặp khó khăn với các cặp câu đảo vai trò chủ–vị hoặc thay thế từ đồng nghĩa hoàn toàn khác mặt chữ.
- Điểm `Cosine Similarity` và `LinearSVC decision_function` chưa phải xác suất hậu nghiệm được hiệu chỉnh (calibrated probability).
- PhoBERT phụ thuộc vào chất lượng bộ tách từ tiếng Việt (`underthesea`) và độ dài ngữ cảnh tối đa (`max_length`).

