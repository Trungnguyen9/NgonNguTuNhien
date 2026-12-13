from pathlib import Path
import json
import math

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
DIAG = DOCS / "architecture_diagrams"


def add_page_number(paragraph):
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar"); fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText"); instr_text.set(qn("xml:space"), "preserve"); instr_text.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar"); fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1); run._r.append(instr_text); run._r.append(fld_char2)


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_repeat_table_header(row):
    trPr = row._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader"); tblHeader.set(qn("w:val"), "true")
    trPr.append(tblHeader)


def add_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    hdr = table.rows[0]
    set_repeat_table_header(hdr)
    for i, h in enumerate(headers):
        cell = hdr.cells[i]; cell.text = str(h); set_cell_shading(cell, "D9EAF7")
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs: r.bold = True
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    if widths:
        for row in table.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Cm(width)
    doc.add_paragraph()
    return table


def draw_diagram(name, title, nodes, arrows, figsize=(12, 7)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 12); ax.set_ylim(0, 8); ax.axis("off")
    ax.text(6, 7.55, title, ha="center", va="center", fontsize=16, fontweight="bold")
    for nid, (x, y, w, h, text, color) in nodes.items():
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                             facecolor=color, edgecolor="#365b77", linewidth=1.5)
        ax.add_patch(box)
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=9, wrap=True)
    for x1, y1, x2, y2, label in arrows:
        arr = FancyArrowPatch((x1,y1),(x2,y2), arrowstyle="-|>", mutation_scale=14,
                              linewidth=1.3, color="#4a6f8a")
        ax.add_patch(arr)
        if label:
            ax.text((x1+x2)/2, (y1+y2)/2+0.12, label, ha="center", fontsize=8,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
    fig.tight_layout()
    fig.savefig(DIAG / name, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_diagrams():
    draw_diagram("01_architecture.png", "Kiến trúc tổng thể VietPara", {
        "ui":(0.2,3.0,1.7,1.2,"Streamlit app.py", "#f5d6a3"),
        "pred":(2.5,3.0,1.8,1.2,"predictor.py\nUnified inference", "#d8e8f5"),
        "cos":(5.2,5.4,1.8,1.1,"TF-IDF + Cosine", "#d7ecd9"),
        "svm":(5.2,3.35,1.8,1.1,"TF-IDF + SVM", "#d7ecd9"),
        "phobert":(5.2,1.3,1.8,1.1,"PhoBERT", "#d7ecd9"),
        "data":(8.0,5.4,2.0,1.1,"data/raw\ndata/processed", "#eadcf5"),
        "models":(8.0,3.35,2.0,1.1,"models/*\nArtifacts", "#eadcf5"),
        "results":(8.0,1.3,2.0,1.1,"results/*\nreports/*", "#eadcf5")
    }, [(1.9,3.6,2.5,3.6,""),(4.3,3.7,5.2,5.95,""),(4.3,3.7,5.2,3.9,""),(4.3,3.7,5.2,1.85,""),(7.0,5.95,8.0,5.95,""),(7.0,3.9,8.0,3.9,""),(7.0,1.85,8.0,1.85,"")])

    draw_diagram("02_module_structure.png", "Cấu trúc module VietPara", {
        "entry":(0.2,3.3,1.5,1.2,"app.py / run_pipeline.py", "#f5d6a3"),
        "data":(2.2,5.6,1.7,1.1,"src/data", "#eadcf5"),
        "features":(2.2,3.3,1.7,1.1,"src/features", "#eadcf5"),
        "models":(4.5,5.6,1.7,1.1,"src/models", "#d7ecd9"),
        "train":(4.5,3.3,1.7,1.1,"src/training", "#d7ecd9"),
        "eval":(6.8,5.6,1.7,1.1,"src/evaluation", "#d8e8f5"),
        "infer":(6.8,3.3,1.7,1.1,"src/inference", "#d8e8f5"),
        "audit":(9.1,5.6,1.7,1.1,"src/audit", "#f4e4ae"),
        "utils":(9.1,3.3,1.7,1.1,"src/utils", "#eeeeee")
    }, [(1.7,3.9,2.2,6.1,""),(1.7,3.9,2.2,3.85,""),(3.9,6.1,4.5,6.1,""),(3.9,3.85,4.5,3.85,""),(6.2,6.1,6.8,6.1,""),(6.2,3.85,6.8,3.85,""),(8.5,3.85,9.1,3.85,""),(8.5,6.1,9.1,6.1,"")])

    draw_diagram("03_data_flow.png", "Luồng dữ liệu tổng thể", {
        "download":(0.2,3.4,1.6,1.1,"Hugging Face\nViePAWS", "#eadcf5"),
        "raw":(2.3,3.4,1.5,1.1,"data/raw/*.csv", "#f5d6a3"),
        "audit":(4.3,3.4,1.5,1.1,"Data Audit", "#f4e4ae"),
        "review":(6.3,3.4,1.5,1.1,"Duyệt thủ công", "#f4e4ae"),
        "reviewed":(8.3,3.4,1.5,1.1,"data/reviewed", "#eadcf5"),
        "prep":(10.2,3.4,1.5,1.1,"Tiền xử lý", "#d7ecd9")
    }, [(1.8,3.95,2.3,3.95,""),(3.8,3.95,4.3,3.95,""),(5.8,3.95,6.3,3.95,""),(7.8,3.95,8.3,3.95,""),(9.8,3.95,10.2,3.95,"")])

    draw_diagram("04_preprocessing.png", "Luồng tiền xử lý văn bản", {
        "raw":(0.2,3.5,1.7,1.0,"sentence1/sentence2", "#eadcf5"),
        "nfc":(2.4,3.5,1.7,1.0,"NFC + whitespace", "#f5d6a3"),
        "seg":(4.6,3.5,1.7,1.0,"underthesea", "#d8e8f5"),
        "tfidf":(7.0,5.0,2.1,1.0,"TF-IDF: lowercase=True", "#d7ecd9"),
        "pho":(7.0,2.0,2.1,1.0,"PhoBERT: lowercase=False", "#d7ecd9"),
        "out":(9.7,3.5,1.8,1.0,"Processed Parquet", "#eadcf5")
    }, [(1.9,4.0,2.4,4.0,""),(4.1,4.0,4.6,4.0,""),(6.3,4.0,7.0,5.5,"word segmentation"),(6.3,4.0,7.0,2.5,"word segmentation"),(9.1,5.5,9.7,4.0,""),(9.1,2.5,9.7,4.0,"")])

    draw_diagram("05_tfidf_cosine.png", "TF-IDF + Cosine Similarity", {
        "train":(0.2,4.8,1.8,1.0,"Train pairs", "#eadcf5"),
        "fit":(2.5,4.8,1.8,1.0,"Fit TF-IDF trên train", "#d7ecd9"),
        "vec":(4.8,4.8,1.8,1.0,"Vector VA, VB", "#d8e8f5"),
        "cos":(7.1,4.8,1.8,1.0,"Cosine Similarity", "#f5d6a3"),
        "thr":(9.4,4.8,1.8,1.0,"Threshold tối ưu", "#eadcf5"),
        "val":(4.8,2.2,1.8,1.0,"Validation chọn F1", "#f4e4ae"),
        "test":(7.1,2.2,1.8,1.0,"Test đánh giá", "#f4e4ae")
    }, [(2.0,5.3,2.5,5.3,""),(4.3,5.3,4.8,5.3,""),(6.6,5.3,7.1,5.3,""),(8.9,5.3,9.4,5.3,""),(6.6,5.3,5.8,3.2,""),(5.8,2.7,7.1,2.7,"validation only")])

    draw_diagram("06_tfidf_svm.png", "TF-IDF + LinearSVC", {
        "vec":(0.2,3.5,1.8,1.1,"TF-IDF VA, VB", "#d8e8f5"),
        "diff":(2.5,5.4,1.8,1.0,"|VA - VB|", "#d7ecd9"),
        "prod":(2.5,3.5,1.8,1.0,"VA * VB", "#d7ecd9"),
        "cos":(2.5,1.6,1.8,1.0,"Cosine(VA, VB)", "#d7ecd9"),
        "sym":(5.0,3.5,2.0,1.1,"Ma trận đặc trưng đối xứng", "#f5d6a3"),
        "c":(7.7,3.5,1.6,1.1,"Chọn C trên validation", "#eadcf5"),
        "svc":(10.0,3.5,1.6,1.1,"LinearSVC", "#f4e4ae")
    }, [(2.0,4.05,2.5,5.9,""),(2.0,4.05,2.5,4.0,""),(2.0,4.05,2.5,2.1,""),(4.3,5.9,5.0,4.05,""),(4.3,4.0,5.0,4.05,""),(4.3,2.1,5.0,4.05,""),(7.0,4.05,7.7,4.05,""),(9.3,4.05,10.0,4.05,"")])

    draw_diagram("07_phobert_finetuning.png", "PhoBERT fine-tuning", {
        "a":(0.2,5.3,1.7,1.0,"sentence1_phobert", "#eadcf5"),
        "b":(0.2,2.3,1.7,1.0,"sentence2_phobert", "#eadcf5"),
        "tok":(2.5,3.8,1.8,1.2,"Tokenizer pair\n[CLS] A [SEP] B [SEP]", "#d8e8f5"),
        "body":(5.0,3.8,2.0,1.2,"PhoBERT encoder", "#d7ecd9"),
        "head":(7.8,3.8,1.8,1.2,"2-class head", "#f5d6a3"),
        "loss":(10.2,5.3,1.6,1.0,"Cross Entropy", "#eadcf5"),
        "val":(10.2,2.3,1.6,1.0,"Val F1 / early stop", "#f4e4ae")
    }, [(1.9,5.8,2.5,4.4,""),(1.9,2.8,2.5,4.4,""),(4.3,4.4,5.0,4.4,""),(7.0,4.4,7.8,4.4,""),(9.6,4.4,10.2,5.8,"AdamW + scheduler"),(9.6,4.4,10.2,2.8,"")])

    draw_diagram("08_inference.png", "Luồng inference ứng dụng", {
        "input":(0.2,3.5,1.7,1.0,"Câu A, Câu B", "#f5d6a3"),
        "valid":(2.4,3.5,1.7,1.0,"validate_sentence_pair", "#eadcf5"),
        "select":(4.6,3.5,1.7,1.0,"Chọn model", "#d8e8f5"),
        "pre":(6.8,3.5,1.7,1.0,"Tiền xử lý", "#d7ecd9"),
        "model":(9.0,3.5,1.6,1.0,"Model.predict_pair", "#f4e4ae"),
        "ui":(10.9,3.5,0.9,1.0,"Hiển thị", "#eadcf5")
    }, [(1.9,4.0,2.4,4.0,""),(4.1,4.0,4.6,4.0,""),(6.3,4.0,6.8,4.0,""),(8.5,4.0,9.0,4.0,""),(10.6,4.0,10.9,4.0,"")])

    draw_diagram("09_streamlit_interaction.png", "Tương tác Streamlit và model", {
        "page":(0.2,3.5,1.8,1.0,"Streamlit sidebar/page", "#f5d6a3"),
        "cache":(2.6,3.5,1.8,1.0,"check_model_availability", "#eadcf5"),
        "load":(5.0,3.5,1.8,1.0,"@cache_resource load", "#d8e8f5"),
        "predict":(7.5,3.5,1.8,1.0,"predict_paraphrase", "#d7ecd9"),
        "render":(10.0,3.5,1.7,1.0,"Label + score + metric", "#f4e4ae")
    }, [(2.0,4.0,2.6,4.0,""),(4.4,4.0,5.0,4.0,""),(6.8,4.0,7.5,4.0,""),(9.3,4.0,10.0,4.0,"")])


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def build_markdown():
    cos = read_json(ROOT/"results/tfidf_cosine/test_metrics.json", {})
    svm = read_json(ROOT/"results/tfidf_svm/test_metrics.json", {})
    pho = read_json(ROOT/"results/phobert/test_metrics.json", {})
    text = f"""# VietPara — Báo cáo phân tích và kiểm kê repository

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
| TF-IDF + Cosine | {cos.get('accuracy','Chưa xác định')} | {cos.get('precision','Chưa xác định')} | {cos.get('recall','Chưa xác định')} | {cos.get('f1_score','Chưa xác định')} | {cos.get('macro_f1','Chưa xác định')} |
| TF-IDF + SVM | {svm.get('accuracy','Chưa xác định')} | {svm.get('precision','Chưa xác định')} | {svm.get('recall','Chưa xác định')} | {svm.get('f1_score','Chưa xác định')} | {svm.get('macro_f1','Chưa xác định')} |
| PhoBERT | {pho.get('accuracy','Chưa xác định')} | {pho.get('precision','Chưa xác định')} | {pho.get('recall','Chưa xác định')} | {pho.get('f1_score','Chưa xác định')} | {pho.get('macro_f1','Chưa xác định')} |

## 8. Inference
Người dùng nhập hai câu → kiểm tra rỗng và kiểu chuỗi → tiền xử lý theo mô hình → tải model cache trong Streamlit → model trả label và điểm tương ứng → giao diện hiển thị label, similarity/decision/softmax và giải thích.

## 9. Kiểm thử
Bộ test bao phủ feature, preprocessing, dataset, prediction và audit. Bản kiểm thử mới nhất ghi nhận 15 test passed. Không có test nào có thể chứng minh toàn bộ hệ thống được kiểm thử đầy đủ.

## 10. Phần chưa xác định
- Không xác định đầy đủ notebook đã lưu output vì các notebook này ghi nhận chưa chạy trong workspace.
- Không xác định lịch sử huấn luyện trước lần huấn luyện hiện tại ngoài artifacts hiện tại.
- Không xác định dữ liệu Augmentation/Hard Negative Mining vì không tìm thấy implementation tương ứng.
"""
    (DOCS/"project_analysis_report.md").write_text(text, encoding="utf-8")


def build_word():
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Cm(2.2); sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(2.5); sec.right_margin = Cm(2.5)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"; normal.font.size = Pt(12)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    for sname, size in [("Title",24),("Heading 1",16),("Heading 2",14),("Heading 3",13)]:
        st = styles[sname]; st.font.name="Times New Roman"; st._element.rPr.rFonts.set(qn("w:eastAsia"),"Times New Roman"); st.font.size=Pt(size)

    for section in doc.sections:
        header = section.header.paragraphs[0]
        header.text = "VietPara — Tài liệu kỹ thuật hệ thống"
        header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        footer.add_run("Trang "); add_page_number(footer)

    p = doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=p.add_run("VIETPARA\n"); r.bold=True; r.font.size=Pt(26); r.font.name="Times New Roman"
    r=p.add_run("TÀI LIỆU KỸ THUẬT HỆ THỐNG"); r.bold=True; r.font.size=Pt(20)
    p=doc.add_paragraph("Hệ thống nhận diện câu tiếng Việt tương đương ngữ nghĩa"); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Bộ dữ liệu ViePAWS — ba phương pháp TF-IDF/Cosine, TF-IDF/SVM và PhoBERT").alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Phiên bản tài liệu: 13/12/2026").alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    doc.add_heading("MỤC LỤC", level=1)
    p=doc.add_paragraph()
    run=p.add_run()
    fldChar=OxmlElement('w:fldChar'); fldChar.set(qn('w:fldCharType'),'begin')
    instr=OxmlElement('w:instrText'); instr.set(qn('xml:space'),'preserve'); instr.text='TOC \\o "1-3" \\h \\z \\u'
    sep=OxmlElement('w:fldChar'); sep.set(qn('w:fldCharType'),'separate')
    txt=OxmlElement('w:t'); txt.text='Nhấp chuột phải để cập nhật mục lục.'
    sep.append(txt)
    end=OxmlElement('w:fldChar'); end.set(qn('w:fldCharType'),'end')
    run._r.extend([fldChar,instr,sep,end])
    doc.add_page_break()

    doc.add_heading("DANH MỤC TỪ VIẾT TẮT", level=1)
    add_table(doc,["Viết tắt","Đầy đủ / ý nghĩa"],[
        ("ViePAWS","Vietnamese adversarial paraphrase benchmark"),("TF-IDF","Term Frequency – Inverse Document Frequency"),
        ("SVM","Support Vector Machine"),("LinearSVC","Linear Support Vector Classification"),
        ("PhoBERT","Vietnamese RoBERTa pretrained language model"),("F1","Harmonic mean of Precision and Recall"),
        ("Cross-Encoder","Mô hình nhận hai câu đầu vào cùng lúc qua encoder chung"),("NFC","Unicode Normalization Form C"),
    ],[4,12])

    doc.add_heading("1. Tổng quan hệ thống", level=1)
    doc.add_heading("1.1. Mục tiêu", level=2)
    doc.add_paragraph("VietPara là ứng dụng nghiên cứu và minh họa bài toán Paraphrase Detection cho tiếng Việt. Với hai câu đầu vào, hệ thống dự đoán nhãn 1 nếu hai câu tương đương về ngữ nghĩa và nhãn 0 nếu không tương đương. Dự án triển khai ba phương pháp: TF-IDF + Cosine Similarity, TF-IDF + LinearSVM và PhoBERT Fine-tuned.")
    doc.add_heading("1.2. Đầu vào và đầu ra", level=2)
    add_table(doc,["Thành phần","Định dạng / ý nghĩa"],[
        ("Câu A","Chuỗi không rỗng tiếng Việt"),("Câu B","Chuỗi không rỗng tiếng Việt"),
        ("Mô hình","tfidf_cosine, tfidf_svm hoặc phobert"),("Nhãn","0 = Non-paraphrase; 1 = Paraphrase"),
        ("Điểm phụ","Cosine, decision_function hoặc Softmax"),
    ],[4,12])

    doc.add_heading("1.3. Công nghệ sử dụng", level=2)
    doc.add_paragraph("Python 3.11, PyTorch, Transformers, scikit-learn, pandas, NumPy, SciPy, underthesea, Joblib, Streamlit, matplotlib, seaborn và pytest. Các phiên bản khai báo cụ thể nằm trong requirements.txt.")

    doc.add_heading("1.4. Kiến trúc tổng thể", level=2)
    doc.add_picture(str(DIAG/"01_architecture.png"), width=Cm(16)); doc.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Hình 1. Kiến trúc tổng thể VietPara").alignment=WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("2. Cấu trúc repository", level=1)
    doc.add_heading("2.1. Entry point", level=2)
    doc.add_paragraph("Ứng dụng người dùng chạy qua `app.py`. Phương thức `main()` của app khởi tạo Streamlit, sidebar trạng thái mô hình, 10 ví dụ thử nhanh, chọn mô hình, nhập hai câu và nút dự đoán. Pipeline tự động chạy bằng `run_pipeline.py` với các subcommand: download, inspect, preprocess, train-cosine, train-svm, train-phobert và compare.")

    doc.add_heading("2.2. Bản đồ module", level=2)
    doc.add_picture(str(DIAG/"02_module_structure.png"), width=Cm(16)); doc.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Hình 2. Quan hệ module trong repository").alignment=WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("2.3. Danh mục thư mục và file quan trọng", level=2)
    add_table(doc,["Thư mục/File","Chức năng thực tế","Quan hệ/đầu ra"],[
        ("config.py","ProjectConfig, LABEL_MAP, export đường dẫn","Được imports bởi training, model và inference"),
        ("src/data/load_dataset.py","Tải ViePAWS từ Hugging Face hoặc đọc cache; lưu CSV/Parquet/metadata","Cung cấp DataFrame cho inspect/preprocess"),
        ("src/data/inspect_dataset.py","Schema, null, label, độ dài, anomaly, overlap và báo cáo dataset","Ghi reports/dataset_analysis.md, raw/inspection_summary.json"),
        ("src/data/preprocessing.py","Chuẩn hóa NFC, word segmentation và tạo dữ liệu TF-IDF/PhoBERT","Ghi data/processed/*.parquet"),
        ("src/features/tfidf_features.py","TF-IDF corpus, cosine row-wise và symmetric pair features","Được ba module? Dùng bởi hai mô hình TF-IDF"),
        ("src/models/tfidf_cosine.py","Baseline class, fit, threshold, inference và save/load","Mô hình vectorizer/threshold"),
        ("src/models/tfidf_svm.py","LinearSVC class, đối xứng cặp câu và save/load","vectorizer/svm_model"),
        ("src/models/phobert.py","Pair Dataset, tokenizer, encoder, head, inference và save/load","Checkpoint PhoBERT"),
        ("src/training/train_*.py","Huấn luyện/evaluation từng mô hình","Ghi models và results"),
        ("src/evaluation/evaluate.py","Compute metrics và lưu classification/confusion matrix","metrics JSON và report TXT"),
        ("src/evaluation/compare_models.py","So sánh test và phân tích theo type, phủ định và overlap","results/comparison, reports/model_comparison.md"),
        ("src/inference/predictor.py","Availability, load model, validate và predict thống nhất","Được app.py và CLI predict sử dụng"),
        ("src/audit/audit_dataset.py","Kiểm tra chất lượng, duplicate, suspicious samples","data/audit/*"),
        ("src/audit/apply_reviewed_labels.py","Tạo CSV riêng từ reviewer_label; không ghi đè raw","data/reviewed/*"),
    ],[4.2,7.0,4.8])

    doc.add_heading("2.4. Artifact lưu trữ", level=2)
    add_table(doc,["Vị trí","Artifact thực tế"],[
        ("models/tfidf_cosine","vectorizer.joblib, threshold.json, model_config.json"),
        ("models/tfidf_svm","vectorizer.joblib, svm_model.joblib, feature_config.json, best_params.json"),
        ("models/phobert","config.json, model.safetensors, tokenizer_config.json, vocab.txt, bpe.codes, phobert_config.json"),
        ("results/*","Metrics JSON, classification report TXT, confusion matrix PNG, predictions Parquet"),
        ("reports/*","dataset_analysis.md, model_comparison.md"),
        ("data/audit","Bốn file audit được mô tả trong giai đoạn 1"),
        ("data/reviewed","train.csv, validation.csv, test.csv, review_application.json, training_retrain_summary.md"),
    ],[5,11])

    doc.add_heading("3. Phân tích dữ liệu", level=1)
    doc.add_heading("3.1. Nguồn và schema", level=2)
    doc.add_paragraph("Dữ liệu nguồn là `ngwgsang/ViePAWS`. Mỗi record gồm hai câu, nhãn nhị phân, loại biến đổi và hai điểm overlap Jaccard/BLEU. README và dataset card mô tả tập là benchmark đối kháng, có mức trùng lặp từ vựng cao và được chia thành train/validation/test không chồng lấn theo tài liệu dự án.")
    add_table(doc,["Cột","Kiểu dữ liệu thực tế","Ý nghĩa"],[
        ("id","str","Định danh duy nhất của cặp câu"),("sentence1","str","Câu thứ nhất"),("sentence2","str","Câu thứ hai"),
        ("label","int64","0: không tương đương; 1: tương đương"),("type","str","p hoặc np__role/action/context_permutation"),
        ("jac_score","float64","Điểm Jaccard/overlap"),("bleu_score","float64","Điểm BLEU được cung cấp trong dữ liệu"),
    ],[3.5,3,9.5])

    doc.add_heading("3.2. Phân bố và split", level=2)
    add_table(doc,["Split","Số mẫu","Label 1","Label 0"],[
        ("Train gốc","8,860","4,448 (50.20%)","4,412 (49.80%)"),("Validation gốc","1,106","541 (48.92%)","565 (51.08%)"),
        ("Test gốc","1,096","546 (49.82%)","550 (50.18%)"),("Train đã duyệt","8,860","5,111","3,749"),
        ("Validation đã duyệt","1,106","636","470"),("Test sau bảo vệ","1,096","546","550"),
    ],[4,3,4.5,4.5])

    doc.add_heading("3.3. Quy trình tải và kiểm tra", level=2)
    doc.add_paragraph("`download_and_save_raw_dataset()` đọc cache nếu metadata hợp lệ, nếu không tải từ Hugging Face bằng `load_dataset`, lưu `.parquet`, `.csv` và `raw_metadata.json`. `inspect_dataset()` phát hiện schema, đếm null, duplicate, label distribution, độ dài và overlap. `preprocessing.py` lọc null/rỗng nếu cấu hình cho phép, chuẩn hóa và tạo ba cặp cột đầu vào cho từng mô hình.")
    doc.add_heading("3.4. Data Audit và reviewed labels", level=2)
    doc.add_paragraph("`src/audit/audit_dataset.py` tạo `data/audit/data_quality_report.md`, `suspicious_samples.csv`, `duplicate_samples.csv`, `human_review_template.csv` và metadata audit. `apply_reviewed_labels.py` sau đó tạo bản CSV riêng trong `data/reviewed/`, áp dụng `reviewer_label` cho train và validation, đồng thời giữ test bằng nhãn gốc. Đây là phần triển khai dữ liệu đã duyệt; không tìm thấy implementation tự động Data Augmentation hoặc Hard Negative Mining trong repository.")
    doc.add_picture(str(DIAG/"03_data_flow.png"), width=Cm(16)); doc.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Hình 3. Luồng dữ liệu từ tải về đến tập đã duyệt").alignment=WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("4. Tiền xử lý văn bản", level=1)
    doc.add_picture(str(DIAG/"04_preprocessing.png"), width=Cm(16)); doc.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Hình 4. Luồng tiền xử lý cho hai loại mô hình").alignment=WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("4.1. Chuẩn hóa chung", level=2)
    doc.add_paragraph("`normalize_vietnamese_text()` dùng Unicode NFC, thay ký tự điều khiển bằng khoảng trắng, chuẩn hóa chuỗi whitespace và strip hai đầu. Hàm có thể lowercase theo tùy chọn. Với TF-IDF và PhoBERT, dự án giữ dấu tiếng Việt và không loại stopword, từ phủ định.")
    doc.add_heading("4.2. TF-IDF", level=2)
    doc.add_paragraph("Hàm `preprocess_for_tfidf()` gọi chuẩn hóa rồi `segment_vietnamese_words()` bằng `underthesea.word_tokenize(..., format='text')`, sau đó lowercase. Kết quả được lưu thành `sentence1_tfidf` và `sentence2_tfidf`.")
    doc.add_heading("4.3. PhoBERT", level=2)
    doc.add_paragraph("`preprocess_for_phobert()` giữ nguyên lowercase theo cấu hình (False), vẫn tách từ với underthesea. Sau đó tokenizer PhoBERT được gọi với hai chuỗi để tạo token pair, attention mask và dynamic padding.")

    doc.add_heading("5. Phương pháp TF-IDF + Cosine", level=1)
    doc.add_heading("5.1. Nguyên lý", level=2)
    doc.add_paragraph("Mỗi câu được biểu diễn bằng vector TF-IDF n-gram. Sau khi fit trên union sentence1 và sentence2 của train, Cosine similarity của hai vector được tính:")
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=p.add_run("cos(VA, VB) = (VA · VB) / (||VA|| ||VB||)"); r.italic=True
    doc.add_paragraph("Vectorizer thực tế có ngram_range (1,2), max_features 20,000, min_df 2, max_df 0.95, sublinear_tf True và analyzer word. Vocabulary được fit duy nhất từ tập train.")
    doc.add_picture(str(DIAG/"05_tfidf_cosine.png"), width=Cm(16)); doc.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Hình 5. Quy trình TF-IDF + Cosine").alignment=WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("5.2. Tuning và inference", level=2)
    doc.add_paragraph("Tập validation được quét ngưỡng từ 0.05 đến 0.95 với bước 0.01. Cách chọn ưu tiên F1 lớp 1, sau đó tie-break bằng accuracy. Nhãn dự đoán là 1 khi score >= threshold. Thực nghiệm sau huấn luyện hiện tại tìm được threshold 0.08.")
    doc.add_paragraph("Cosine chỉ là điểm tương đồng từ vựng, không phải xác suất hiệu chỉnh. Giao diện hiển thị rõ `is_calibrated_probability=False`.")

    doc.add_heading("6. Phương pháp TF-IDF + SVM", level=1)
    doc.add_picture(str(DIAG/"06_tfidf_svm.png"), width=Cm(16)); doc.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Hình 6. Xây dựng đặc trưng đối xứng cho LinearSVC").alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_heading("6.1. Ma trận đặc trưng", level=2)
    doc.add_paragraph("Sau vector hóa, mỗi cặp câu được ghép sparse feature:")
    for formula in ["Fdiff = |VA - VB|", "Fprod = VA ⊙ VB", "Fcos = cosine(VA, VB)", "X = hstack(Fdiff, Fprod, Fcos)"]:
        doc.add_paragraph(formula, style="List Bullet")
    doc.add_paragraph("Ba thành phần đều đối xứng theo hoán đổi A và B: |VA-VB| không đổi, VA⊙VB không đổi, và Cosine không đổi. Vì vậy dự đoán LinearSVC lý thuyết giống nhau khi hoán đổi câu A và câu B; test unit đã kiểm tra tính tương ứng này.")
    doc.add_heading("6.2. LinearSVC và tham số C", level=2)
    doc.add_paragraph("LinearSVC tìm siêu phẳng phân tách trong không gian đặc trưng. `C=0.5` là giá trị được chọn trên validation trong lần huấn luyện hiện tại. Kết quả label lấy từ `classifier.predict()`; điểm score lấy từ `decision_function()`. Điểm này có dấu nhưng không phải xác suất.")

    doc.add_heading("7. PhoBERT Fine-tuned", level=1)
    doc.add_picture(str(DIAG/"07_phobert_finetuning.png"), width=Cm(16)); doc.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Hình 7. Luồng fine-tuning PhoBERT").alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_heading("7.1. Kiến trúc và đầu vào", level=2)
    doc.add_paragraph("Checkpoint nền là `vinai/phobert-base-v2`, được nạp bằng `AutoModelForSequenceClassification` với `num_labels=2`. `ParaphrasePairDataset` dùng tokenizer để mã hóa cặp câu và `DataCollatorWithPadding` thực hiện dynamic padding. Mỗi cặp được giới hạn max_length 192 và dùng tokenizer pair encoding với hai câu theo thứ tự sentence1, sentence2.")
    doc.add_heading("7.2. Huấn luyện", level=2)
    add_table(doc,["Tham số","Giá trị thực tế"],[
        ("pretrained_model_name","vinai/phobert-base-v2"),("max_length","192"),("batch_size","8"),("eval_batch_size","16"),
        ("gradient_accumulation_steps","2"),("effective batch size","16"),("learning_rate","2e-5"),("weight_decay","0.01"),
        ("warmup_ratio","0.1"),("num_epochs","5"),("early stopping patience","2"),("mixed precision","fp16 trên CUDA trong lần chạy hiện tại"),
        ("seed","42"),("optimizer","AdamW"),("scheduler","linear schedule with warmup"),
        ("gradient clipping","1.0"),("loss","Cross Entropy từ outputs.loss"),("classification head","2 nhãn"),
    ],[6,10])
    doc.add_heading("7.3. Early stopping và lưu checkpoint", level=2)
    doc.add_paragraph("Sau mỗi epoch, mã tính validation loss, accuracy và F1, lưu model/tokenizer khi validation F1 lớp 1 cao nhất. Early stopping kích hoạt sau 2 epoch không cải thiện. Trong lần huấn luyện hiện tại, model chọn epoch 5, tổng thời gian 929.94 giây. Dữ liệu test không tham gia chọn epoch.")
    doc.add_heading("7.4. Inference", level=2)
    doc.add_paragraph("PhoBERT nhận pair encoding, chạy classification head, softmax trên logits và lấy `argmax`. UI hiển thị confidence của lớp dự đoán, P(Paraphrase) và P(Non-paraphrase). Softmax trong implementation là xác suất mô hình đầu ra, nhưng tài liệu và mã không tuyên bố đây là xác suất hiệu chỉnh/calibrated probability.")

    doc.add_heading("8. Quy trình huấn luyện", level=1)
    add_table(doc,["Bước","TF-IDF Cosine","TF-IDF SVM","PhoBERT"],[
        ("1. Tải dữ liệu","load raw/processed","load raw/processed","load raw/processed"),
        ("2. Fit vectorizer","train sentence1+sentence2","train sentence1+sentence2","Không áp dụng TF-IDF"),
        ("3. Fit model","Không có classifier riêng","LinearSVC train; chọn C","Fine-tune 5 epoch"),
        ("4. Chọn tham số","Threshold validation","C validation","Checkpoint theo validation F1"),
        ("5. Evaluation","Validation rồi test","Validation rồi test","Validation rồi test"),
        ("6. Lưu artifact","vectorizer/threshold/config","vectorizer/SVM/config","checkpoint/tokenizer/config"),
    ],[3.0,4.3,4.3,4.3])

    doc.add_heading("9. Đánh giá mô hình", level=1)
    cos=json.loads((ROOT/'results/tfidf_cosine/test_metrics.json').read_text(encoding='utf-8'))
    svm=json.loads((ROOT/'results/tfidf_svm/test_metrics.json').read_text(encoding='utf-8'))
    pho=json.loads((ROOT/'results/phobert/test_metrics.json').read_text(encoding='utf-8'))
    add_table(doc,["Mô hình","Accuracy","Precision","Recall","F1","Macro F1"],[
        ("TF-IDF + Cosine",cos['accuracy'],cos['precision'],cos['recall'],cos['f1_score'],cos['macro_f1']),
        ("TF-IDF + SVM",svm['accuracy'],svm['precision'],svm['recall'],svm['f1_score'],svm['macro_f1']),
        ("PhoBERT",pho['accuracy'],pho['precision'],pho['recall'],pho['f1_score'],pho['macro_f1']),
    ],[4.2,2.4,2.4,2.4,2.4,2.4])
    doc.add_heading("9.1. Công thức", level=2)
    for formula in ["Accuracy = (TP + TN) / (TP + TN + FP + FN)", "Precision = TP / (TP + FP)", "Recall = TP / (TP + FN)", "F1 = 2 × Precision × Recall / (Precision + Recall)"]:
        doc.add_paragraph(formula)
    doc.add_picture(str(DIAG/"08_inference.png"), width=Cm(16)); doc.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Hình 8. Luồng inference").alignment=WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("10. Giao diện Streamlit", level=1)
    doc.add_heading("10.1. Thành phần", level=2)
    doc.add_paragraph("Giao diện gồm title/subheader, sidebar trạng thái mô hình, danh sách 10 ví dụ, selectbox ba mô hình, hai text_area, nút dự đoán và phần expander hiển thị văn bản tiền xử lý.")
    doc.add_heading("10.2. Validation", level=2)
    doc.add_paragraph("Nếu một trong hai câu trống, app báo lỗi trước khi gọi mô hình. Nếu mô hình chưa sẵn sàng, app kiểm tra artifact bắt buộc và không dự đoán. `validate_sentence_pair()` kiểm tra kiểu str, NFC và câu rỗng sau chuẩn hóa.")
    doc.add_picture(str(DIAG/"09_streamlit_interaction.png"), width=Cm(16)); doc.paragraphs[-1].alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Hình 9. Tương tác Streamlit và model").alignment=WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("11. Kiểm thử và xử lý lỗi", level=1)
    add_table(doc,["File test","Phạm vi kiểm thử"],[
        ("test_features.py","TF-IDF cosine, zero vector, symmetric SVM features"),("test_preprocessing.py","NFC, whitespace, giữ dấu, negation, đầu vào rỗng"),
        ("test_dataset.py","Schema, load raw/processed, validation split"),("test_prediction.py","Save/load, infer, input rỗng, missing model, tính đối xứng SVM"),
        ("test_audit.py","Normalization/Jaccard, output audit, bảo toàn dữ liệu, reviewer_label trống"),
    ],[5,11])
    doc.add_paragraph("Tài liệu không tuyên bố toàn hệ thống được kiểm thử đầy đủ. Các test hiện tại chủ yếu phủ hợp quy tắc helper, artifact TF-IDF/SVM và Data Audit; chưa tìm thấy test tập trung kiểm tra đầy đủ lifecycle/Streamlit/PhoBERT end-to-end.")

    doc.add_heading("12. Cài đặt và vận hành", level=1)
    doc.add_paragraph("Dự án README yêu cầu Python 3.11 trên Windows. Cài môi trường `.venv`, pip cài `requirements.txt`; GPU NVIDIA có thể dùng PyTorch CUDA theo hướng dẫn. Các lệnh thực tế được điều phối từ `run_pipeline.py`:")
    for cmd in ["python run_pipeline.py download", "python run_pipeline.py inspect", "python run_pipeline.py preprocess", "python run_pipeline.py train-cosine", "python run_pipeline.py train-svm", "python run_pipeline.py train-phobert", "python run_pipeline.py compare", "streamlit run app.py"]:
        p=doc.add_paragraph(); p.style="Normal"; r=p.add_run(cmd); r.font.name="Courier New"; r.font.size=Pt(10)

    doc.add_heading("13. Sơ đồ và biểu đồ tài liệu", level=1)
    for png in ["01_architecture.png","02_module_structure.png","03_data_flow.png","04_preprocessing.png","05_tfidf_cosine.png","06_tfidf_svm.png","07_phobert_finetuning.png","09_streamlit_interaction.png"]:
        doc.add_paragraph(png)

    doc.add_heading("14. Tổng kết và hướng phát triển", level=1)
    doc.add_heading("14.1. Đã triển khai", level=2)
    doc.add_paragraph("Hệ thống đã triển khai tải/kiểm tra dữ liệu, tiền xử lý hai pipeline, ba mô hình, huấn luyện và đánh giá, lưu checkpoint/artifact, Data Audit, giao diện Streamlit, notebook hỗ trợ, unit test và báo cáo so sánh.")
    doc.add_heading("14.2. Hạn chế", level=2)
    doc.add_paragraph("TF-IDF Cosine bỏ qua trật tự ngữ nghĩa. TF-IDF SVM vẫn phụ thuộc biểu diễn thưa. PhoBERT tốn tài nguyên và phụ thuộc pretrained checkpoint/tokenization. Test và review hiện có cần được quản lý chặt để không trở thành nguồn tối ưu tham số mới. Các notebook được ghi nhận chưa có execution result trong workspace.")
    doc.add_heading("14.3. Hướng phát triển hợp lý", level=2)
    doc.add_paragraph("Có thể bổ sung cross-validation, đánh giá theo perturbation type, calibration, error review có ngữ cảnh, test end-to-end, CI/CD và kiểm tra rò rỉ dữ liệu chuyên sâu. Những nội dung này là đề xuất, không được mô tả như đã triển khai.")

    doc.add_heading("Tài liệu tham khảo", level=1)
    for ref in ["README.md của VietPara","config.py và configs/*.yaml","Mã nguồn trong src/","Báo cáo data và model hiện có trong reports/","Dataset card ngwgsang/ViePAWS","Agnostic artifacts trong models/ và results/"]:
        doc.add_paragraph(ref, style="List Bullet")

    doc.save(DOCS/"VietPara_System_Technical_Documentation.docx")


if __name__ == "__main__":
    DIAG.mkdir(parents=True, exist_ok=True)
    make_diagrams()
    build_markdown()
    build_word()
    print(str(DOCS/"VietPara_System_Technical_Documentation.docx"))
