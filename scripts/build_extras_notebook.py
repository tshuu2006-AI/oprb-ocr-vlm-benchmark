#!/usr/bin/env python3
"""Build kaggle_notebooks/oprb_97_report_extras.ipynb (CPU, no model is run).

It embeds oprb_eval.py and report_extras.py via %%writefile and runs report_extras.py on the stored predictions:
crops of the qualitative examples + the occlusion analyses used by bao_cao/ (hidden-word recall, per-label recall).
Output: /kaggle/working/oprb_report_extras.zip -> unzip into bao_cao/extras/, then run bao_cao/stats_vi.py and bao_cao/make_tables.py."""
import json
from pathlib import Path

from build_notebook import HELPERS, REPORT_PULL, ZIP, code, md, notebook

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "src"
OUT_PATH = ROOT / "notebooks" / "oprb_97_report_extras.ipynb"

INTRO = """
# OPRB 97: Phân tích bổ sung cho báo cáo (ảnh ví dụ định tính + từ bị che)

Notebook này **không chạy mô hình nào** (CPU, khoảng 10–20 phút). Nó dùng dự đoán đã lưu của 6 mô hình trong báo cáo và
**chú thích của trang bị che** (`test/*/annots`, danh sách token *sau khi* che, kèm toạ độ trên ảnh) để:

1. **Cắt ảnh ví dụ định tính** đúng vị trí đoạn trích (`qual_crop_<i>.png`) và ảnh thu nhỏ cả trang (`qual_page_<i>.png`).
   Trên ảnh thu nhỏ, khung xanh là vùng cắt, ô đỏ là các từ GT bị vật che che mất.
2. **Đo tỉ lệ từ bị che** theo vùng, loại và mật độ vật che (`occluded_share.csv`).
3. **So sánh recall trên từ bị che với từ nhìn thấy** cho từng mô hình (`occlusion_recall.csv`). Nếu mô hình trả về
   một từ chỉ nằm dưới vật che, nó đã đọc xuyên qua vật che hoặc đoán từ ngữ cảnh.
4. **Recall trên từ nhìn thấy theo nhãn ngữ nghĩa** DocBank (văn bản, chú thích, công thức, bảng, hình) (`label_recall.csv`).

5. **Chấm lại mọi dự đoán** (`rescored/per_page_<model>.csv`, có cả P/R/CER/WER dạng chặt và nới lỏng) với GT đã bỏ các token giữ chỗ của DocBank (`##LTLine##` = đường kẻ, `##LTFigure##` = hình). Đây không phải chữ, nhưng chiếm khoảng 42% token GT của trang không chữ.
6. **Chỉ dùng revision mới nhất của mỗi mô hình** (`rev`, xem `MODEL_REV` trong `oprb_eval.py`): docTR và PP-OCRv5 đã được chạy lại (rev 2). Với Florence-2, áp **bộ dừng lặp** giống Qwen lên output đã lưu (hậu kỳ, kết quả giống hệt chạy trực tiếp vì giải mã tham lam).
7. **Chất lượng dữ liệu** (`data_quality.json`): độ nghiêng của ảnh (từ toạ độ `annots`), tỉ lệ token `(cid:N)`, số trang có GT bị viết ngược.
8. **Ví dụ định tính có từ bị che**: tự chọn một đoạn một cột có từ bị che kín mà Qwen khôi phục còn docTR/PP-OCRv5 thì không, và trích đoạn dự đoán tương ứng của mọi mô hình (lưu trong `extras.json`).

`annots` chỉ dùng để phân tích, không bao giờ đưa vào mô hình.

**Settings:** Accelerator = **None (CPU)**, Internet = **On**.
**Nguồn kết quả:** giống `oprb_98_analysis`: `PULL_CHECKPOINTS = True` cùng secrets `KAGGLE_USERNAME`/`KAGGLE_KEY`,
hoặc *Add Input → Notebook Output Files* của `oprb_01` … `oprb_07`.

**Sau khi chạy:** tải `oprb_report_extras.zip`, giải nén vào `bao_cao/extras/`, rồi trong `bao_cao/` chạy `python3 stats_vi.py && python3 make_tables.py`
và biên dịch lại báo cáo.
"""

CONFIG = r'''
# ================================ CONFIG ======================================
PULL_CHECKPOINTS = True    # download <user>/oprb-ckpt-<model> datasets (needs Kaggle secrets)
SUBSET           = 2500    # fixed evaluation subset of the model notebooks
MAKE_IMAGES      = True    # crops of the qualitative examples (downloads the image archives once, ~1.7 GB)

MODELS    = ""
ALL_MODELS = ["tesseract", "easyocr", "doctr", "paddleocr", "florence2", "qwen2_5_vl_3b"]  # as in the report
WORK      = "/kaggle/working"
DATA_ROOT = "/kaggle/temp/oprb_data"
CKPT_DIR  = "/kaggle/temp/oprb_ckpts"
OUT       = f"{WORK}/oprb_report_extras"
ZIP_DIRS  = [OUT]
RESULT_ROOTS = ["/kaggle/input", CKPT_DIR]
'''

INSTALL = r'''
sh("pip install -q 'rapidfuzz>=3' 'huggingface_hub>=0.30' pillow transformers")
'''

RUN = r'''
args = f"--results {','.join(RESULT_ROOTS)} --data-root {DATA_ROOT} --out {OUT} --subset {SUBSET}"
sh(f"python report_extras.py {args}" + ("" if MAKE_IMAGES else " --no-images"))
'''

SHOW = r'''
import csv, glob
from IPython.display import Image, display
print(open(f"{OUT}/data_quality.json").read()[:1500])
for f in ("occluded_share.csv", "occlusion_recall.csv", "label_recall.csv"):
    print(f"\n=== {f}")
    for row in list(csv.reader(open(f"{OUT}/{f}")))[:40]:
        print("  ".join(f"{x[:8]:>8}" if x.replace('.', '', 1).replace('-', '', 1).isdigit() else x for x in row))
for p in sorted(glob.glob(f"{OUT}/qual_*.png")):
    print(p); display(Image(p, width=700 if "crop" in p else 260))
'''


def extras_notebook(eval_src, extras_src):
    cells = [
        md(INTRO),
        md("## 1. Cấu hình"), code(CONFIG),
        md("## 2. Ghi `oprb_eval.py` và `report_extras.py` ra đĩa"),
        code("%%writefile /kaggle/working/oprb_eval.py\n" + eval_src),
        code("%%writefile /kaggle/working/report_extras.py\n" + extras_src),
        md("## 3. Môi trường, secrets và kết quả"), code(HELPERS), code(INSTALL), code(REPORT_PULL),
        md("## 4. Chạy phân tích (tự tải GT + annots; ảnh chỉ để cắt 3 ví dụ)"), code(RUN),
        md("## 5. Xem nhanh kết quả"), code(SHOW),
        md("## 6. Nén output → tải `oprb_report_extras.zip`"), code(ZIP),
    ]
    return notebook(cells, "cpu")


def main():
    OUT_PATH.parent.mkdir(exist_ok=True)
    nb = extras_notebook((SRC / "oprb_eval.py").read_text(), (SRC / "report_extras.py").read_text())
    OUT_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print("wrote", OUT_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()
