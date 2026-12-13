# Báo cáo Khảo sát Dataset ViePAWS

- **Nguồn dữ liệu:** `ngwgsang/ViePAWS`
- **Các split hiện có:** `train, validation, test`
- **Các cột chính được phát hiện:** `sentence1=sentence1`, `sentence2=sentence2`, `label=label`
- **Validation split:** Có sẵn trong dataset gốc.

## 1. Thông tin cấu trúc từng Split

| Split | Số mẫu | Số cột | Các cột | Kiểu dữ liệu |
|---|---:|---:|---|---|
| `train` | 8,860 | 7 | `id`, `sentence1`, `sentence2`, `label`, `type`, `jac_score`, `bleu_score` | `id: str`, `sentence1: str`, `sentence2: str`, `label: int64`, `type: str`, `jac_score: float64`, `bleu_score: float64` |
| `validation` | 1,106 | 7 | `id`, `sentence1`, `sentence2`, `label`, `type`, `jac_score`, `bleu_score` | `id: str`, `sentence1: str`, `sentence2: str`, `label: int64`, `type: str`, `jac_score: float64`, `bleu_score: float64` |
| `test` | 1,096 | 7 | `id`, `sentence1`, `sentence2`, `label`, `type`, `jac_score`, `bleu_score` | `id: str`, `sentence1: str`, `sentence2: str`, `label: int64`, `type: str`, `jac_score: float64`, `bleu_score: float64` |

## 2. Phân phối Nhãn và Ý nghĩa Nhãn

### Split `train`

| Nhãn | Số lượng | Tỷ lệ |
|---|---:|---:|
| `1` | 4,448 | 50.20% |
| `0` | 4,412 | 49.80% |

### Split `validation`

| Nhãn | Số lượng | Tỷ lệ |
|---|---:|---:|
| `0` | 565 | 51.08% |
| `1` | 541 | 48.92% |

### Split `test`

| Nhãn | Số lượng | Tỷ lệ |
|---|---:|---:|
| `0` | 550 | 50.18% |
| `1` | 546 | 49.82% |

### Metadata Features từ Hugging Face

```json
{
  "id": "Value('string')",
  "sentence1": "Value('string')",
  "sentence2": "Value('string')",
  "label": "Value('int64')",
  "type": "Value('string')",
  "jac_score": "Value('float64')",
  "bleu_score": "Value('float64')"
}
```

### Trích đoạn Dataset Card (README.md trên Hub)

```markdown
---
language:
  - vi
task_categories:
  - text-classification
  - sentence-similarity
pretty_name: ViePAWS
tags:
  - vietnamese
  - paraphrase-identification
  - adversarial
  - vietnamese-nlp
size_categories:
  - 10K<n<100K
---

# ViePAWS

**ViePAWS** is a Vietnamese adversarial benchmark for **paraphrase identification** under high lexical overlap.

The dataset contains **11,062 Vietnamese sentence pairs** designed to test whether models can distinguish semantic differences beyond surface-level similarity.

## Task

Given two Vietnamese sentences, predict whether they are paraphrases:

- `1`: Paraphrase
- `0`: Non-paraphrase

ViePAWS includes three fine-grained semantic perturbation types:

- **Semantic Role**
- **Event Structure**
- **Contextual**

## Dataset Construction

The dataset was constructed from Vietnamese Wikipedia through:

1. Candidate sentence pair collection
2. LLM-based silver annotation
3. Adversarial similarity filtering
4. Human verification

The final dataset is balanced between paraphrase and non-paraphrase examples.

## Citation

If you use ViePAWS, please cite:

```bibtex
@INPROCEEDINGS{11685740,
  author={Nguyen, Sang Quang and Van Nguyen, Kiet and Nguyen, Ngan Luu-Thuy and Le, Duy-Dinh},
  booktitle={2026 International Conference on Multimedia Analysis and Pattern Recognition (MAPR)}, 
  title={ViePAWS: A Vietnamese Adversarial Dataset for Paraphrase Identification under LLM-based Word Scrambling}, 
  year={2026},
  volume={},
  number={},
  pages={43-48},
  keywords={Modeling;Labeling;Conferences;Printing;Accuracy;Tuning;Generative Pre-trained transformer;Poles and zeros;Surfaces;Large language models;Vietnamese NLP;paraphrase identification;adversarial word scrambling},
```

## 3. Kiểm tra Null, Trùng lặp và Bất thường

### Split `train`

- **Giá trị Null theo cột:** `{'id': 0, 'sentence1': 0, 'sentence2': 0, 'label': 0, 'type': 0, 'jac_score': 0, 'bleu_score': 0}`
- **empty_or_whitespace_sent1:** 0
- **empty_or_whitespace_sent2:** 0
- **identical_sentence_pairs_exact:** 6
- **identical_sentence_pairs_norm_lower:** 11
- **very_short_sent1_le_2_words:** 0
- **very_short_sent2_le_2_words:** 0
- **html_tag_count:** 0
- **control_char_count:** 0
- **duplicate_pairs_exact:** 0
- **duplicate_full_rows:** 0

### Split `validation`

- **Giá trị Null theo cột:** `{'id': 0, 'sentence1': 0, 'sentence2': 0, 'label': 0, 'type': 0, 'jac_score': 0, 'bleu_score': 0}`
- **empty_or_whitespace_sent1:** 0
- **empty_or_whitespace_sent2:** 0
- **identical_sentence_pairs_exact:** 2
- **identical_sentence_pairs_norm_lower:** 3
- **very_short_sent1_le_2_words:** 0
- **very_short_sent2_le_2_words:** 0
- **html_tag_count:** 0
- **control_char_count:** 0
- **duplicate_pairs_exact:** 0
- **duplicate_full_rows:** 0

### Split `test`

- **Giá trị Null theo cột:** `{'id': 0, 'sentence1': 0, 'sentence2': 0, 'label': 0, 'type': 0, 'jac_score': 0, 'bleu_score': 0}`
- **empty_or_whitespace_sent1:** 0
- **empty_or_whitespace_sent2:** 0
- **identical_sentence_pairs_exact:** 3
- **identical_sentence_pairs_norm_lower:** 5
- **very_short_sent1_le_2_words:** 0
- **very_short_sent2_le_2_words:** 0
- **html_tag_count:** 0
- **control_char_count:** 0
- **duplicate_pairs_exact:** 0
- **duplicate_full_rows:** 0

### Kiểm tra trùng lặp giữa các Split (Cross-split Overlap)

- `train__vs__validation`: **0** cặp câu trùng khớp chính xác
- `train__vs__test`: **0** cặp câu trùng khớp chính xác
- `validation__vs__test`: **0** cặp câu trùng khớp chính xác

## 4. Thống kê Độ dài Câu

### Split `train`

| Cột | Đơn vị | Min | P25 | Median | Mean | P75 | P95 | P99 | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sentence1` | char | 35 | 78.0 | 113.0 | 127.41 | 160.0 | 250.0 | 338.4 | 626 |
| `sentence1` | word | 10 | 17.0 | 25.0 | 27.51 | 35.0 | 55.0 | 74.0 | 127 |
| `sentence2` | char | 35 | 79.0 | 114.0 | 128.11 | 160.0 | 250.0 | 337.4 | 645 |
| `sentence2` | word | 10 | 17.0 | 25.0 | 27.62 | 35.0 | 55.0 | 74.0 | 120 |

### Split `validation`

| Cột | Đơn vị | Min | P25 | Median | Mean | P75 | P95 | P99 | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sentence1` | char | 42 | 78.2 | 115.0 | 130.51 | 164.0 | 269.8 | 344.0 | 462 |
| `sentence1` | word | 10 | 16.0 | 25.0 | 28.11 | 36.0 | 57.0 | 74.0 | 100 |
| `sentence2` | char | 41 | 80.0 | 115.5 | 130.93 | 165.0 | 268.2 | 338.9 | 469 |
| `sentence2` | word | 10 | 17.0 | 25.0 | 28.15 | 36.0 | 57.0 | 73.0 | 100 |

### Split `test`

| Cột | Đơn vị | Min | P25 | Median | Mean | P75 | P95 | P99 | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sentence1` | char | 43 | 78.0 | 113.5 | 127.97 | 160.0 | 244.8 | 335.4 | 474 |
| `sentence1` | word | 10 | 17.0 | 25.0 | 27.71 | 35.0 | 53.0 | 75.0 | 104 |
| `sentence2` | char | 45 | 79.0 | 114.0 | 128.51 | 158.0 | 246.0 | 349.1 | 497 |
| `sentence2` | word | 11 | 17.0 | 25.0 | 27.77 | 35.0 | 53.0 | 77.0 | 109 |

## 5. Mẫu Dữ liệu Thực tế (tối thiểu 5 mẫu và mẫu theo từng nhãn)

### Các mẫu đầu tiên từ split `train`

**Mẫu 1:**
```json
{
  "id": "bb2f19a62d874dc1b9f1c761a23487df",
  "sentence1": "Nhưng cá nước ngọt ở đây không có được môi trường thuận lợi.",
  "sentence2": "Nhưng môi trường thuận lợi ở đây không có được cá nước ngọt.",
  "label": 0,
  "type": "np__role_permutation",
  "jac_score": 73.33,
  "bleu_score": 43.53
}
```
**Mẫu 2:**
```json
{
  "id": "f6eef68961c741eaaf9f296035657dbb",
  "sentence1": "Vào năm 18 tuổi, ông đã giành được quyền lực trên tất cả 12 vương quốc trong một liên minh được gọi là Manden Kurufaba.",
  "sentence2": "Ông đã giành được quyền lực trên tất cả 12 vương quốc trong một liên minh được gọi là Manden Kurufaba vào năm 18 tuổi.",
  "label": 1,
  "type": "p",
  "jac_score": 71.43,
  "bleu_score": 77.32
}
```
**Mẫu 3:**
```json
{
  "id": "09efceb24d9e45dea2bf473292376782",
  "sentence1": "Kobasica - xúc xích cay xông khói hoặc sấy khô (tiếng Hungaria: \"kolbász\")",
  "sentence2": "Kobasica - xúc xích cay nướng hoặc sấy khô (tiếng Hungaria: \"kolbász\")",
  "label": 0,
  "type": "np__action_permutation",
  "jac_score": 78.57,
  "bleu_score": 70.48
}
```
**Mẫu 4:**
```json
{
  "id": "cc4dc30704694497a89bcf2b65a5e415",
  "sentence1": "Với nguy cơ lực lượng Anh bị thua trận và các vị trí chiến lược bị mất, Bộ chỉ huy Tối cao Anh buộc phải liều tổ chức một đoàn tàu vận tải tăng cường vượt Địa Trung Hải đến Alexandria.",
  "sentence2": "Bộ chỉ huy Tối cao Anh buộc phải điều phối một đoàn tàu vận tải tăng cường vượt Địa Trung Hải đến Alexandria, với nguy cơ lực lượng Anh bị thua trận và các vị trí chiến lược bị mất.",
  "label": 0,
  "type": "np__action_permutation",
  "jac_score": 75.0,
  "bleu_score": 76.83
}
```
**Mẫu 5:**
```json
{
  "id": "c3affb4692de449bb9e60c092f81288e",
  "sentence1": "Nhiều loại dầu có thể được thu hồi từ mặt nước mở các thiết bị gạn dầu.",
  "sentence2": "Nhiều loại dầu có thể thu hồi các thiết bị gạn dầu từ mặt nước mở.",
  "label": 0,
  "type": "np__role_permutation",
  "jac_score": 77.78,
  "bleu_score": 46.04
}
```
**Mẫu 6:**
```json
{
  "id": "29006a9e9fac4f1791f4c911303955d5",
  "sentence1": "Ngày 12 tháng 1 năm 1984, Hội đồng Bộ trưởng ban hành Quyết định 8-HĐBT, theo đó:",
  "sentence2": "Hội đồng Bộ trưởng ban hành Quyết định 8-HĐBT vào ngày 12 tháng 1 năm 1984, theo đó:",
  "label": 1,
  "type": "p",
  "jac_score": 75.0,
  "bleu_score": 62.69
}
```
**Mẫu 7:**
```json
{
  "id": "5accd8d4dd994afb956d1f39a19726d5",
  "sentence1": "Họ cho rằng cách hiệu quả nhất cho các nhà đầu tư để nâng cao hoàn vốn họ thu được từ các quỹ tương hỗ là đầu tư vào các quỹ với tỷ lệ chi phí thấp.",
  "sentence2": "Các nhà đầu tư cho rằng cách hiệu quả nhất cho họ để nâng cao hoàn vốn thu được từ các quỹ tương hỗ là đầu tư vào các quỹ với tỷ lệ chi phí thấp.",
  "label": 0,
  "type": "np__role_permutation",
  "jac_score": 93.75,
  "bleu_score": 78.52
}
```
**Mẫu 8:**
```json
{
  "id": "65a07824443948f19a96f8762137742f",
  "sentence1": "Vào ngày 19 tháng 5 năm 2015, trang Wikipedia tiếng Trung bị khóa lần nữa trong phạm vi đất nước (không bao gồm Hồng Kông, Đài Loan và Ma Cao).",
  "sentence2": "Vào ngày 20 tháng 5 năm 2015, trang Wikipedia tiếng Trung bị khóa lần nữa trong phạm vi đất nước (không bao gồm Hồng Kông, Đài Loan và Ma Cao).",
  "label": 0,
  "type": "np__context_permutation",
  "jac_score": 93.55,
  "bleu_score": 91.93
}
```

### Mẫu theo từng nhãn (để đối chiếu ý nghĩa ngữ nghĩa)

#### Nhãn `0`

- **Ví dụ 1:** `{'id': 'bb2f19a62d874dc1b9f1c761a23487df', 'sentence1': 'Nhưng cá nước ngọt ở đây không có được môi trường thuận lợi.', 'sentence2': 'Nhưng môi trường thuận lợi ở đây không có được cá nước ngọt.', 'label': 0, 'type': 'np__role_permutation', 'jac_score': 73.33, 'bleu_score': 43.53}`
- **Ví dụ 2:** `{'id': '09efceb24d9e45dea2bf473292376782', 'sentence1': 'Kobasica - xúc xích cay xông khói hoặc sấy khô (tiếng Hungaria: "kolbász")', 'sentence2': 'Kobasica - xúc xích cay nướng hoặc sấy khô (tiếng Hungaria: "kolbász")', 'label': 0, 'type': 'np__action_permutation', 'jac_score': 78.57, 'bleu_score': 70.48}`
- **Ví dụ 3:** `{'id': 'cc4dc30704694497a89bcf2b65a5e415', 'sentence1': 'Với nguy cơ lực lượng Anh bị thua trận và các vị trí chiến lược bị mất, Bộ chỉ huy Tối cao Anh buộc phải liều tổ chức một đoàn tàu vận tải tăng cường vượt Địa Trung Hải đến Alexandria.', 'sentence2': 'Bộ chỉ huy Tối cao Anh buộc phải điều phối một đoàn tàu vận tải tăng cường vượt Địa Trung Hải đến Alexandria, với nguy cơ lực lượng Anh bị thua trận và các vị trí chiến lược bị mất.', 'label': 0, 'type': 'np__action_permutation', 'jac_score': 75.0, 'bleu_score': 76.83}`

#### Nhãn `1`

- **Ví dụ 1:** `{'id': 'f6eef68961c741eaaf9f296035657dbb', 'sentence1': 'Vào năm 18 tuổi, ông đã giành được quyền lực trên tất cả 12 vương quốc trong một liên minh được gọi là Manden Kurufaba.', 'sentence2': 'Ông đã giành được quyền lực trên tất cả 12 vương quốc trong một liên minh được gọi là Manden Kurufaba vào năm 18 tuổi.', 'label': 1, 'type': 'p', 'jac_score': 71.43, 'bleu_score': 77.32}`
- **Ví dụ 2:** `{'id': '29006a9e9fac4f1791f4c911303955d5', 'sentence1': 'Ngày 12 tháng 1 năm 1984, Hội đồng Bộ trưởng ban hành Quyết định 8-HĐBT, theo đó:', 'sentence2': 'Hội đồng Bộ trưởng ban hành Quyết định 8-HĐBT vào ngày 12 tháng 1 năm 1984, theo đó:', 'label': 1, 'type': 'p', 'jac_score': 75.0, 'bleu_score': 62.69}`
- **Ví dụ 3:** `{'id': 'aa51dc277d3f4a3aabb93722a15c3be0', 'sentence1': 'Tất cả bốn đĩa đơn đều đã góp mặt trong bảng xếp hạng Oricon, và "Life" xếp thứ 6 trong bảng xếp hạng các album.', 'sentence2': 'Tất cả bốn đĩa đơn đều đã góp mặt trong bảng xếp hạng Oricon, và album "Life" đứng thứ 6 trong bảng xếp hạng album.', 'label': 1, 'type': 'p', 'jac_score': 86.36, 'bleu_score': 77.84}`
