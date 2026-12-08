# Đánh giá các mô hình OCR và VLM gọn nhẹ trên ảnh tài liệu bị che khuất (OPRB)

**Tác giả:** Nguyễn Thắng Hữu — `24122003`  
**Môn học:** Xử lý Ngôn ngữ Tự nhiên (Lab 2 — LabOCR)  
**Báo cáo PDF (3 trang A4):** [`report/bao_cao.pdf`](report/bao_cao.pdf)  
**Đề bài & notebook mẫu:** [`docs/LabOCR.pdf`](docs/LabOCR.pdf), [`docs/OPRB_Qwen2_5_VL_3B_Test_Evaluation.ipynb`](docs/OPRB_Qwen2_5_VL_3B_Test_Evaluation.ipynb)

Đánh giá **zero-shot** (trọng số tiền huấn luyện, không fine-tune) **6 mô hình nhẹ** — 4 hệ OCR (`Tesseract 5`, `EasyOCR`, `docTR`, `PP-OCRv5 mobile`) và 2 VLM (`Florence-2-base`, `Qwen2.5-VL-3B NF4`) — trên **cùng 2.500 trang cố định** rút phân tầng từ tập test **OPRB** (*Occluded Pages Restoration Benchmark*, 9.000 trang arXiv từ DocBank, `seed=42`).

---

## Tóm tắt kết quả (2.500 trang)

| Mô hình | Họ | CER ↓ | CER<sub>tv</sub> ↓ | WER ↓ | Precision ↑ | Recall ↑ | F1 ↑ | F1<sub>nl</sub> ↑ | s/trang (chính) | s/trang (T4, bs=1)\* | Cắt % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tesseract 5 (LSTM) | OCR | 0,478 | 0,454 | 0,651 | 0,645 | 0,472 | 0,533 | 0,597 | 2,42 (CPU) | 1,29 (CPU) | — |
| EasyOCR | OCR | 0,523 | 0,499 | 0,796 | 0,432 | 0,315 | 0,360 | 0,446 | 31,44 (CPU) | 2,43 | — |
| docTR (`rev 2`) | OCR | 0,327 | 0,253 | 0,464 | 0,789 | 0,690 | 0,727 | 0,792 | 89,83 (CPU†) | 1,56 | — |
| **PP-OCRv5 mobile (`rev 2`)** | OCR | **0,299** | **0,218** | **0,404** | **0,850** | **0,735** | **0,780** | **0,836** | 14,48 (CPU) | **0,36** | — |
| Florence-2-base | VLM | 0,634 | 0,571 | 0,801 | 0,509 | 0,323 | 0,385 | 0,478 | **1,31** (T4, bs=8) | 4,01 | 21,2% |
| Qwen2.5-VL-3B (NF4) | VLM | 0,646 | 0,409 | 0,517 | 0,797 | 0,644 | 0,699 | 0,787 | 30,83 (T4, bs=4) | 53,86 | 2,6% |

- **\*** Đo lại trên cùng phần cứng (`notebooks/oprb_96_timing.ipynb`): 100 trang đầu, 1 GPU T4, `batch=1`, từng mô hình chạy lần lượt (riêng Tesseract: 1 nhân CPU). F1 gần như trùng lần chạy chính (lệch tối đa `0,0009` với OCR và `0,0071` với VLM).
- **†** `docTR rev 2` chạy `1.810` trang trên CPU (`89,83 s/trang`) và `690` trang trên T4 (`2,30 s/trang`, `batch=2`); F1 hai phần như nhau (`0,727` / `0,728`).
- **F1 / F1<sub>nl</sub>:** bag-of-words tách theo khoảng trắng (`F1`) và bỏ dấu câu/ký hiệu trước khi tách (`F1_nl`).
- **Cắt %:** tỉ lệ trang chạm trần token đầu ra (`1.024` cho Florence-2; `2.048` cho Qwen).

---

## Cấu trúc thư mục

```text
.
├── README.md                  # Tài liệu hướng dẫn này
├── requirements.txt           # Gói Python cơ bản để chạy src/ trên máy local
├── .gitignore                 # Loại môi trường ảo, file tạm LaTeX, bản nháp/nén
├── src/                       # Mã nguồn lõi (tải dữ liệu, chạy mô hình, chấm điểm, phân tích)
│   ├── oprb_eval.py           # CLI cài đặt, tải OPRB test, chạy inference đa luồng/GPU, checkpoint
│   ├── oprb_report.py         # Gộp kết quả JSONL, tính bảng/biểu đồ và báo cáo tiếng Anh tự động
│   └── report_extras.py       # Chấm lại bỏ placeholder DocBank, cắt ảnh định tính, phân tích annots & LoopStop hậu kỳ
├── scripts/                   # Script sinh tự động các notebook Kaggle tự chứa (%%writefile)
│   ├── build_notebook.py      # Sinh oprb_01..08, oprb_99 và tự gọi 3 builder còn lại
│   ├── build_analysis_notebook.py
│   ├── build_extras_notebook.py
│   └── build_timing_notebook.py
├── notebooks/                 # 12 notebook Kaggle tự chứa (upload & chạy trực tiếp)
│   ├── oprb_01_tesseract.ipynb
│   ├── oprb_02_easyocr.ipynb
│   ├── oprb_03_doctr.ipynb
│   ├── oprb_04_paddleocr.ipynb
│   ├── oprb_05_florence2.ipynb
│   ├── oprb_06_got_ocr2.ipynb # (tùy chọn, không đưa vào 6 mô hình báo cáo chính)
│   ├── oprb_07_qwen2_5_vl_3b.ipynb
│   ├── oprb_08_qwen2_5_vl_3b_fp16.ipynb # (tùy chọn kiểm tra lượng tử NF4 vs FP16)
│   ├── oprb_96_timing.ipynb   # Đo thời gian 100 trang trên cùng 1 GPU T4 (batch=1)
│   ├── oprb_97_report_extras.ipynb # Phân tích từ bị che, nhãn DocBank, độ nghiêng, cắt ảnh định tính
│   ├── oprb_98_analysis.ipynb # Phân tích & trực quan hóa chi tiết từng mô hình
│   └── oprb_99_report.ipynb   # Tổng hợp kết quả toàn bộ các notebook
├── report/                    # Mã nguồn báo cáo tiếng Việt & dữ liệu kết quả đã tái lập sẵn
│   ├── bao_cao.tex            # File LaTeX chính
│   ├── bao_cao.pdf            # Báo cáo PDF đã biên dịch (3 trang A4)
│   ├── stats_vi.py            # Tính stats.json từ extras/rescored/ & timing/ (stdlib)
│   ├── make_tables.py         # Sinh tab_*.tex, plot_*.dat, macros.tex (stdlib)
│   ├── make_text.py           # Sinh các macro số liệu, nhận xét tự động, nhãn biểu đồ
│   ├── stats.json             # Toàn bộ thống kê đã tính sẵn
│   ├── macros.tex             # Macro LaTeX cho số liệu và câu nhận xét
│   ├── tab_*.tex              # Các bảng Bảng 1, 3, 4, 5, 6
│   ├── plot_*.dat             # Dữ liệu biểu đồ pgfplots
│   ├── plot_labels.tex        # Nhãn điểm cho Hình 3a
│   ├── extras/                # Kết quả rev 2 rescored (2.500 trang/mô hình), ảnh crop, CSV/JSON phân tích
│   └── timing/                # Kết quả đo thời gian 100 trang cùng phần cứng (T4 batch=1)
└── docs/
    ├── LabOCR.pdf             # Đề bài Lab 2
    └── OPRB_Qwen2_5_VL_3B_Test_Evaluation.ipynb # Notebook mẫu đính kèm đề
```

---

## Hướng dẫn chạy

### Yêu cầu môi trường
- **Tái lập số liệu & sinh lại notebook (offline):** Python **3.10+** (chỉ dùng thư viện chuẩn, **không cần cài `pip`**).
- **Biên dịch báo cáo PDF:** TeX Live có hỗ trợ tiếng Việt (`pdflatex`, `vntex` / `texlive-lang-vietnamese`, `pgfplots`, `tcolorbox`, `booktabs`, `titlesec`, `fancyhdr`).
  ```bash
  # Ubuntu / Debian
  sudo apt-get install texlive-latex-extra texlive-lang-vietnamese texlive-pictures texlive-fonts-recommended
  ```
- **Chạy suy luận mô hình:** Khuyến nghị chạy trên **Kaggle** bằng các notebook trong `notebooks/` (4 hệ OCR chạy CPU, các VLM dùng GPU T4). Nếu chạy local, xem [Cách 3](#3-chạy-trực-tiếp-bằng-cli-local--server).

---

### 1. Tái lập bảng số liệu & biên dịch lại báo cáo PDF (offline, ~5 giây)

Repo đã kèm sẵn toàn bộ kết quả `report/extras/` (`rev 2`, 2.500 trang) và `report/timing/` (100 trang).

**Chỉ biên dịch lại PDF từ `bao_cao.tex` và `macros.tex` hiện có:**
```bash
cd report
pdflatex -interaction=nonstopmode bao_cao.tex
pdflatex -interaction=nonstopmode bao_cao.tex
```

**Hoặc tính lại toàn bộ `stats.json`, bảng `tab_*.tex`, biểu đồ `plot_*.dat` và `macros.tex` từ CSV gốc rồi biên dịch:**
```bash
cd report
python3 stats_vi.py
python3 make_tables.py
pdflatex -interaction=nonstopmode bao_cao.tex
pdflatex -interaction=nonstopmode bao_cao.tex
```

*(Lưu ý: `make_tables.py` sẽ ghi đè `macros.tex`, `tab_*.tex` và `plot_*.dat` từ dữ liệu trong `report/extras/` và `report/timing/`.)*

---

### 2. Chạy đánh giá đầy đủ trên Kaggle (khuyến nghị)

Mỗi notebook trong `notebooks/` đã nhúng sẵn mã nguồn (`%%writefile /kaggle/working/oprb_eval.py`) nên upload và chạy độc lập được ngay.

#### Danh sách notebook & tài nguyên

| Notebook | Mô hình | Accelerator | `TIME_BUDGET_HOURS` | Ghi chú / Ước lượng (2.500 trang) |
|---|---|---|---:|---|
| `oprb_01_tesseract` | Tesseract 5 (LSTM) | CPU | 11.4 | ~35–70 phút (4 vCPU) |
| `oprb_02_easyocr` | EasyOCR (CRAFT+CRNN) | CPU | 11.4 | ~3,5–7 giờ (4 vCPU) |
| `oprb_03_doctr` | docTR (`rev 2`, khung nghiêng) | CPU (hoặc T4) | 11.4 | Chậm trên CPU (~90 s/trang); có thể chạy tiếp từ checkpoint hoặc đặt `DEVICE = "gpu"` |
| `oprb_04_paddleocr` | PP-OCRv5 mobile (`rev 2`, `en`) | CPU (hoặc T4) | 11.4 | ~2,5–3,5 giờ (4 vCPU) |
| `oprb_05_florence2` | Florence-2-base | **GPU T4 ×2** | 2.0 | ~25–45 phút |
| `oprb_06_got_ocr2` | GOT-OCR 2.0 *(tùy chọn)* | **GPU T4 ×2** | 11.4 | Không đưa vào bảng 6 mô hình chính |
| `oprb_07_qwen2_5_vl_3b` | Qwen2.5-VL-3B (NF4 4-bit) | **GPU T4 ×2** | 11.4 | ~8,5–14 giờ (1–2 session) |
| `oprb_08_qwen2_5_vl_3b_fp16` | Qwen2.5-VL-3B (FP16) *(tùy chọn)* | **GPU T4 ×2** | 11.4 | Chỉ dùng kiểm chứng lượng tử NF4 |
| `oprb_96_timing` | Đo thời gian 6 mô hình | **GPU T4** | — | 100 trang, `batch=1`, xuất `oprb_timing.zip` |
| `oprb_97_report_extras` | Phân tích bổ sung + cắt ảnh | CPU | — | ~10–20 phút, xuất `oprb_report_extras.zip` |
| `oprb_98_analysis` | Phân tích chi tiết từng mô hình | CPU | — | Không chạy mô hình |
| `oprb_99_report` | Tổng hợp toàn bộ kết quả | CPU | — | ~10–20 phút, xuất `oprb_report.zip` |

#### Các bước thực hiện
1. **Import notebook:** Trên Kaggle chọn *Create → New Notebook → File → Import Notebook* cho từng file trong `notebooks/`.
2. **Cấu hình Settings:** Đặt đúng **Accelerator** theo bảng trên, bật **Internet = On**.
3. **Bật đồng bộ checkpoint (khuyến nghị):** Lấy API token tại *kaggle.com → Settings → API → Create New Token*, thêm hai secret `KAGGLE_USERNAME` và `KAGGLE_KEY` ở *Add-ons → Secrets*. Kết quả mỗi trang được ghi JSONL (có `fsync`) và tự đẩy lên dataset riêng tư `<username>/oprb-ckpt-<model>` mỗi `30` phút (`CKPT_MINUTES`). Nếu hết giờ/crash, chỉ cần **Commit lại chính notebook đó** để chạy tiếp từ trang còn thiếu.
4. **Smoke test (tùy chọn):** Đặt `SMOKE_TEST = True` rồi *Run All* (~15–30 phút; không đẩy checkpoint).
5. **Chạy chính:** Đặt `SMOKE_TEST = False`, chọn **Save Version → Save & Run All (Commit)**. Các notebook OCR chạy CPU song song, không tốn quota GPU.
6. **Đo thời gian cùng phần cứng:** Chạy `oprb_96_timing.ipynb` (GPU T4), tải `oprb_timing.zip` và giải nén vào `report/timing/`.
7. **Phân tích bổ sung & chấm lại rev 2:** Chạy `oprb_97_report_extras.ipynb` (CPU, `PULL_CHECKPOINTS = True` hoặc *Add Input* output các notebook `oprb_01..07`), tải `oprb_report_extras.zip` và giải nén vào `report/extras/`.
8. **Cập nhật báo cáo tiếng Việt:** Làm theo [Cách 1](#1-tái-lập-bảng-số-liệu--biên-dịch-lại-báo-cáo-pdf-offline-5-giây).

---

### 3. Chạy trực tiếp bằng CLI (local / server)

```bash
# Tạo môi trường ảo & cài gói cơ bản
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Xem danh sách mô hình & cấu hình mặc định
python3 src/oprb_eval.py list

# Cài đặt phụ thuộc cho mô hình cần chạy (thêm --paddle-gpu nếu chạy PaddleOCR trên CUDA)
python3 src/oprb_eval.py install --models tesseract,paddleocr

# Tải và giải nén tập test OPRB (chỉ img/ và gt/)
python3 src/oprb_eval.py prepare --data-root ./oprb_data

# Chạy thử nhanh 10 trang đầu (smoke test)
python3 src/oprb_eval.py run \
  --models tesseract \
  --data-root ./oprb_data \
  --out ./oprb_results \
  --limit 10

# Chạy đủ 2.500 trang cố định (seed=42; đặt --subset 0 để chạy cả 9.000 trang)
python3 src/oprb_eval.py run \
  --models tesseract,easyocr,doctr,paddleocr \
  --data-root ./oprb_data \
  --out ./oprb_results \
  --subset 2500 --seed 42

# Phân tích bổ sung (chấm lại, đo độ nghiêng, recall từ bị che, cắt ảnh định tính)
python3 src/report_extras.py \
  --results ./oprb_results \
  --data-root ./oprb_data \
  --out ./report/extras \
  --subset 2500

# (Tùy chọn) Tổng hợp báo cáo tiếng Anh & biểu đồ phụ
python3 src/oprb_report.py \
  --results ./oprb_results \
  --data-root ./oprb_data \
  --out ./oprb_report \
  --subset 2500
```

---

### 4. Sinh lại các Kaggle notebook sau khi sửa `src/`

Các file `.ipynb` trong `notebooks/` được sinh tự động từ `src/oprb_eval.py`, `src/oprb_report.py` và `src/report_extras.py`. Sau khi chỉnh sửa mã trong `src/`, chạy:

```bash
python3 scripts/build_notebook.py
```

Lệnh này đồng bộ lại toàn bộ 12 notebook (`oprb_01..08`, `oprb_96`, `oprb_97`, `oprb_98`, `oprb_99`).

---

## Ghi chú kỹ thuật

- **Tập đánh giá cố định (2.500 trang):** Lấy mẫu ngẫu nhiên phân tầng theo *vùng × loại che khuất* (`seed=42`) từ 9.000 trang test OPRB: `1.666` trang `text` và `834` trang `nontext`, thuộc `2.035` bài arXiv (2014–2018). Danh sách trang kèm mã SHA-1 được lưu ở `subset.csv` / `subset.json` để đảm bảo mọi mô hình chạy trên đúng cùng một tập.
- **Cải tiến pipeline `rev 2` (`MODEL_REV` trong `src/oprb_eval.py`):**
  - `docTR`: bật `assume_straight_pages=False` do ảnh OPRB nghiêng (trung vị `2,6°`, tối đa `5,2°`).
  - `PP-OCRv5`: chuyển sang bộ nhận dạng tiếng Anh `en_PP-OCRv5_mobile_rec` (PaddleOCR `3.8.0`) thay vì bản đa ngôn ngữ thiên tiếng Trung hay bỏ dấu cách.
  - Cả hai xoay bù độ nghiêng trước khi xếp thứ tự đọc hộp chữ và lưu `boxes` + `skew_deg`.
- **Chấm điểm & làm sạch GT:** Văn bản chuẩn hóa NFKC, chữ thường; loại bỏ token giữ chỗ `##LTLine##` / `##LTFigure##` của DocBank trước khi chấm (chiếm ~42% token ở nhóm `nontext`).
- **Bộ dừng khi lặp (`LoopStop`):** Ngắt chuỗi VLM khi đoạn đuôi dài `max(128, 3×p)` token lặp tuần hoàn chính xác (`p ∈ [1..100]`, kiểm tra mỗi 16 token). Được bật trực tiếp khi đo thời gian và áp hậu kỳ lên kết quả 2.500 trang trong `src/report_extras.py` (cắt `85` trang Qwen, `0` trang Florence-2).
- **Nhãn `annots`:** Danh sách token và toạ độ tứ giác *sau khi* che của OPRB — **chỉ dùng cho phân tích hậu kỳ** (đo độ nghiêng, tách từ bị che vs nhìn thấy, vẽ khung ví dụ định tính), không bao giờ đưa vào mô hình hay làm đổi chỉ số chính.
