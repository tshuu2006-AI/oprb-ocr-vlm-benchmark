#!/usr/bin/env python3
"""Build the Kaggle notebooks in kaggle_notebooks/:
  oprb_<NN>_<model>.ipynb  one evaluation notebook per model (run them concurrently)
  oprb_99_report.ipynb     merges the results of all models -> tables, figures, report.tex
Each notebook is self-contained: oprb_eval.py / oprb_report.py are embedded via %%writefile.
Re-run this script after editing either .py file."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "src"
OUT_DIR = ROOT / "notebooks"

SUBSET_SIZE = 2500  # fixed evaluation subset (must match oprb_eval.SUBSET_SIZE and REPORT_CONFIG below)

# (number, model key, accelerator, default time budget in h, rough estimate for the 2,500-page subset)
# Only the autoregressive VLMs need a GPU; the OCR pipelines run on the 4 CPU cores (no GPU quota).
PLAN = [
    ("01", "tesseract", "cpu", 11.4, "khoảng 35–70 phút trên 4 vCPU (khoảng 3–6 s/trang/nhân)"),
    ("02", "easyocr", "cpu", 11.4, "khoảng 3,5–7h trên 4 vCPU (khoảng 20–35 s/trang/nhân)"),
    ("03", "doctr", "cpu", 11.4, "lần chạy đầu đo được 46,8 s/trang/nhân, tức khoảng 8h trên 4 vCPU; bản rev 2 (khung nghiêng + bộ phân loại hướng) có thể chậm hơn khoảng 10–40%, nên **có thể cần 2 session**: nếu chưa xong, commit lại notebook để chạy tiếp từ checkpoint"),
    ("04", "paddleocr", "cpu", 11.4, "lần chạy đầu đo được 18,1 s/trang/nhân, tức khoảng 3–3,5h trên 4 vCPU"),
    ("05", "florence2", "gpu", 2.0, "khoảng 25–45 phút trên 2×T4 (khoảng 1–2 s/trang/GPU)"),
    ("06", "got_ocr2", "gpu", 11.4, "lần chạy đầu (chưa chặn vòng lặp) đo được khoảng 67 s/trang/GPU, chỉ xong 648 trang trong 6h, vì greedy decoding hay rơi vào vòng lặp đến 4.096 token và cả batch 8 trang phải chờ trang đó. Có bộ dừng vòng lặp (`--loop-stop on`, mặc định), ước lượng còn khoảng 6–10h, nhưng chưa đo lại: hãy xem ETA trong log. Nếu chưa xong trong một session, commit lại notebook để chạy tiếp từ checkpoint"),
    ("07", "qwen2_5_vl_3b", "gpu", 11.4, "khoảng 8,5–14h trên 2×T4 (khoảng 25–40 s/trang/GPU), nên một session 11,4h kịp khoảng 80–100%. Nếu chưa đủ, commit lại notebook để chạy tiếp phần còn thiếu từ checkpoint"),
    ("08", "qwen2_5_vl_3b_fp16", "gpu", 11.4, "khoảng 5–10h trên 2×T4 (khoảng 15–30 s/trang/GPU, chưa đo, thường nhanh hơn bản NF4 vì không phải giải nén trọng số 4-bit). Đây là **bản 16-bit không lượng tử** của cùng checkpoint Qwen2.5-VL-3B (trọng số gốc BF16 được ép sang FP16 vì T4 không hỗ trợ BF16, chuyển đổi gần như không mất thông tin), dùng khoảng 7,5 GB VRAM cho trọng số trên mỗi GPU. Kết quả được dùng để so sánh với bản NF4 của notebook `oprb_07`"),
]
# Notebooks whose pipeline changed after the first runs (oprb_eval.MODEL_REV): shown at the top of the notebook.
REV_NOTE = {
    "doctr": "docTR nhận khung chữ **nghiêng** (`assume_straight_pages=False`, ảnh OPRB nghiêng trung vị khoảng 2,6°) "
             "và thứ tự đọc được tính sau khi **xoay bù độ nghiêng** của trang",
    "paddleocr": "PP-OCRv5 dùng bộ nhận dạng **tiếng Anh** `en_PP-OCRv5_mobile_rec` (đúng model PaddleOCR chọn khi "
                 "`lang='en'`) thay cho `PP-OCRv5_mobile_rec` thiên tiếng Trung, vốn hay bỏ dấu cách giữa các từ tiếng "
                 "Anh; thứ tự đọc được tính sau khi **xoay bù độ nghiêng** của trang",
}
DISPLAY = {
    "tesseract": "Tesseract (LSTM)", "easyocr": "EasyOCR (CRAFT + CRNN)",
    "doctr": "docTR (DBNet-R50 + CRNN-VGG16)", "paddleocr": "PaddleOCR PP-OCRv5 mobile",
    "florence2": "Florence-2-base (0,23B)", "got_ocr2": "GOT-OCR 2.0 (0,58B)",
    "qwen2_5_vl_3b": "Qwen2.5-VL-3B-Instruct (NF4 4-bit)",
    "qwen2_5_vl_3b_fp16": "Qwen2.5-VL-3B-Instruct (FP16, không lượng tử)",
}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def notebook(cells, accelerator):
    gpu = accelerator == "gpu"
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4" if gpu else "none", "isInternetEnabled": True,
                   "isGpuEnabled": gpu}},
        "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:02d}"
    return nb


CKPT_HELP = """
**Checkpoint (nên bật):** Mỗi trang được ghi ngay vào file JSONL (có `fsync` sau mỗi batch). File `<model>__checkpoint.json` lưu tiến độ và *fingerprint* cấu hình, để không bao giờ trộn kết quả của hai cấu hình khác nhau.
Khi bật `CKPT_SYNC`, kết quả được đẩy lên **Kaggle Dataset riêng tư** `<username>/oprb-ckpt-<model>` mỗi `CKPT_MINUTES` phút. Lý do: `/kaggle/working` mất hết nếu session bị crash hoặc bị kill, còn dataset thì không. Khi **chạy lại chính notebook này**, nó tự tải checkpoint về và chỉ chạy những trang còn thiếu.

Thiết lập một lần: lấy API token ở *kaggle.com → Settings → API → Create New Token* (file `kaggle.json`), rồi thêm hai secret trong notebook tại *Add-ons → Secrets*: `KAGGLE_USERNAME` và `KAGGLE_KEY`. Bật cả hai secret cho notebook này. Nếu không có secret, checkpoint vẫn được lưu trong `/kaggle/working`, nhưng chỉ khi session kết thúc bình thường.
"""

# ------------------------------------------------------------------ shared cells
HELPERS = r'''
import os, subprocess, sys, time
os.chdir("/kaggle/working")
T0 = time.time()

def sh(cmd, check=True):
    """Run a shell command and stream its output into the notebook (works in commit mode)."""
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc and check:
        raise RuntimeError(f"command failed ({rc}): {cmd}")
    return rc

# Kaggle Secrets (Add-ons → Secrets): HF_TOKEN (optional, avoids HF rate limits) and
# KAGGLE_USERNAME + KAGGLE_KEY (needed for the checkpoint dataset). Values are never printed.
try:
    from kaggle_secrets import UserSecretsClient
    _secrets = UserSecretsClient()
except Exception:
    _secrets = None
for _name in ("HF_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
    try:
        os.environ[_name] = _secrets.get_secret(_name)
        print(f"secret {_name}: loaded")
    except Exception:
        print(f"secret {_name}: not set")
HAS_KAGGLE_API = bool(os.environ.get("KAGGLE_USERNAME") and
                      (os.environ.get("KAGGLE_KEY") or os.environ.get("KAGGLE_API_TOKEN")))
sh("nvidia-smi -L || echo 'no GPU (CPU session)'", check=False)
sh("nproc; free -g | head -2; df -h /kaggle/working /kaggle/temp 2>/dev/null || df -h /", check=False)
'''

ZIP = r'''
import shutil
for d in ZIP_DIRS:
    if os.path.exists(d):
        print(shutil.make_archive(d, "zip", root_dir=d))
print(f"total notebook time: {(time.time() - T0) / 3600:.2f} h")
'''


# ------------------------------------------------------------------ model notebook
def rev_note(model):
    if model not in REV_NOTE:
        return ""
    return f"""
> **Phiên bản pipeline rev 2 (chạy lại).** {REV_NOTE[model]}. Kết quả cũ (rev 1) trong checkpoint dataset được
> **tự động chuyển** sang thư mục `_rev1/` và notebook chạy lại từ đầu, không trộn hai phiên bản. Các notebook
> báo cáo (`oprb_97`, `oprb_98`, `oprb_99`) chỉ đọc revision mới nhất của mỗi mô hình. Không cần đặt `FORCE_RESUME`.
"""


def model_intro(num, model, acc, hours, est):
    acc_txt = ("**Accelerator = None (CPU)**. Model OCR này chạy tốt trên CPU: mỗi nhân CPU có một worker đơn luồng, "
               "nên notebook **không tốn quota GPU**." if acc == "cpu" else
               "**Accelerator = GPU T4 x2**. Đây là VLM sinh văn bản tự hồi quy nên thật sự cần GPU; "
               "model chạy song song trên 2 GPU, mỗi GPU xử lý một nửa số trang.")
    return f"""
# OPRB {num}: {DISPLAY[model]}

Notebook này đánh giá **một model**, `{model}`, ở chế độ zero-shot trên **2.500 trang cố định** lấy từ tập *test* OPRB (9.000 trang: 6.000 bị che vùng chữ `text`, 3.000 bị che vùng không phải chữ `nontext`). Tập 2.500 trang được rút một lần bằng lấy mẫu ngẫu nhiên có phân tầng theo vùng × loại che khuất (seed 42), gồm khoảng 1.667 trang `text` và 833 trang `nontext`. Mọi notebook dùng **đúng cùng các trang này**: danh sách nằm ở `oprb_results/subset.csv`, và mã SHA-1 in trong log cho phép đối chiếu giữa các notebook.
Các notebook của những model khác có thể chạy **cùng lúc** với notebook này. Báo cáo được tổng hợp ở notebook `oprb_99_report`.

**Settings:** {acc_txt} **Internet = On**.
{rev_note(model)}
**Thời gian ước lượng** cho 2.500 trang: {est}. Mặc định `TIME_BUDGET_HOURS = {hours}`: khi hết giờ, script dừng gọn và giữ lại mọi trang đã chạy xong. Thứ tự trang là ngẫu nhiên có phân tầng, nên phần đã chạy vẫn là một mẫu đại diện.
{CKPT_HELP}
**Cách chạy**
1. *(Nên làm)* Đặt `SMOKE_TEST = True` rồi *Run All* để thử nhanh trên 3 trang/loại, mất khoảng 15–30 phút. Ở chế độ này checkpoint không được đẩy lên Kaggle Dataset.
2. Đặt `SMOKE_TEST = False` rồi chọn *Save Version → **Save & Run All (Commit)***.
3. Nếu chưa xong hết số trang, bị crash, hoặc hết 12 giờ: **commit lại chính notebook này**. Nó tự tiếp tục từ checkpoint.
"""


def model_config(model, hours):
    return f'''
# ================================ CONFIG ======================================
MODEL             = "{model}"
SMOKE_TEST        = False      # True = 3 pages per region, to check the environment quickly
TIME_BUDGET_HOURS = {hours}    # hard stop for the evaluation (Kaggle kills sessions at 12h)
SUBSET            = {SUBSET_SIZE}       # fixed stratified subset (seed 42), identical in every notebook; 0 = all 9,000
MAX_PER_CATEGORY  = None       # None = every page of the subset
DEVICE            = "registry" # "registry" = GPU only for VLMs; or force "cpu" / "gpu"
BATCH_SIZE        = None       # None = model default (see `python oprb_eval.py list`)
EXTRA_ARGS        = ""         # e.g. "--paddle-variant server" or "--vlm-quant none"

# --- checkpointing ---
CKPT_SYNC         = True       # mirror results to private Kaggle Dataset <user>/oprb-ckpt-<model> (needs secrets)
CKPT_MINUTES      = 30         # push interval
FORCE_RESUME      = False      # True = resume even if the checkpoint used different settings (mixes results!)

WORK      = "/kaggle/working"
DATA_ROOT = "/kaggle/temp/oprb_data"            # large, not saved as output
OUT       = f"{{WORK}}/oprb_smoke" if SMOKE_TEST else f"{{WORK}}/oprb_results"
if SMOKE_TEST:
    MAX_PER_CATEGORY, TIME_BUDGET_HOURS, CKPT_SYNC = 3, min(TIME_BUDGET_HOURS, 1.0), False
ZIP_DIRS = [OUT]
print(MODEL, "smoke" if SMOKE_TEST else "full", TIME_BUDGET_HOURS, MAX_PER_CATEGORY, DEVICE)
'''


MODEL_INSTALL = r'''
paddle_gpu = " --paddle-gpu" if (MODEL == "paddleocr" and DEVICE == "gpu") else ""
sh(f"python oprb_eval.py install --models {MODEL}{paddle_gpu}")
sh("python oprb_eval.py list")
'''

MODEL_PREPARE = r'''
# Downloads only test/{text,nontext}/img.tar.gz (~1.7 GB) and gt.tar.gz (~57 MB); never img_gt/ or annots/.
sh(f"python oprb_eval.py prepare --data-root {DATA_ROOT}")
'''

MODEL_RUN = r'''
remaining = 11.4 - (time.time() - T0) / 3600          # keep a margin before Kaggle's 12h kill
budget = max(0.2, min(TIME_BUDGET_HOURS, remaining))
ckpt = "kaggle" if (CKPT_SYNC and HAS_KAGGLE_API) else "none"
if CKPT_SYNC and not HAS_KAGGLE_API:
    print("!! CKPT_SYNC requested but KAGGLE_USERNAME/KAGGLE_KEY secrets are missing -> local checkpoints only")
args = [f"--models {MODEL}", f"--data-root {DATA_ROOT}", f"--out {OUT}",
        f"--time-budget-hours {budget:.2f}", "--import-dirs /kaggle/input",
        f"--poll-sec {30 if SMOKE_TEST else 120}", f"--device {DEVICE}",
        f"--ckpt-sync {ckpt}", f"--ckpt-minutes {CKPT_MINUTES}", f"--subset {SUBSET}"]
if MAX_PER_CATEGORY is not None:
    args.append(f"--max-per-category {MAX_PER_CATEGORY}")
if BATCH_SIZE is not None:
    args.append(f"--batch-size {BATCH_SIZE}")
if FORCE_RESUME:
    args.append("--force-resume")
sh("python oprb_eval.py run " + " ".join(args) + " " + EXTRA_ARGS, check=False)
'''

MODEL_CKPT = r'''
# Checkpoint status: settings fingerprint, progress and session history
import glob, json
for f in glob.glob(f"{OUT}/{MODEL}/{MODEL}__checkpoint.json"):
    st = json.load(open(f))
    print(f"fingerprint {st['fingerprint']} | {st['n_done']:,}/{st['n_selected']:,} pages | "
          f"complete={st['complete']} | updated {st['updated']}")
    print("settings:", json.dumps(st["settings"]))
    for s in st["sessions"]:
        print("  session", s)
if HAS_KAGGLE_API and not SMOKE_TEST:
    user = os.environ["KAGGLE_USERNAME"]
    print(f"\ncheckpoint dataset: https://www.kaggle.com/datasets/{user}/oprb-ckpt-{MODEL.replace('_', '-')}")
'''

MODEL_PEEK = r'''
# Quick check of this model's results (all sessions merged) + worker errors, if any
import pandas as pd
rows = []
for f in glob.glob(f"{OUT}/{MODEL}/*.jsonl"):
    with open(f) as fh:
        for l in fh:
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:
                pass
if rows:
    df = pd.DataFrame(rows).drop_duplicates(["uid"], keep="last")
    ok = df[df.status == "ok"]
    print(df.status.value_counts().to_string(), "\n")
    display(ok.groupby("category")[["cer", "wer", "precision", "recall", "f1", "latency_sec"]].mean().round(3))
    if "gen_tokens" in ok:  # VLMs: output length, token-limit hits and stopped repetition loops
        for col in ("truncated", "loop_stopped"):
            if col in ok:
                print(f"{col}: {100 * ok[col].fillna(False).astype(bool).mean():.1f}% of pages")
        print("generated tokens: median", ok.gen_tokens.median(), "| p90", ok.gen_tokens.quantile(0.9))
    print("\n=== example prediction:", ok.iloc[0].uid, "\n", str(ok.iloc[0].prediction)[:800])
    if (df.status != "ok").any():
        print("\n=== example error:\n", df[df.status != "ok"].iloc[0].get("error"))
else:
    print("no results yet")
for f in sorted(glob.glob(f"{OUT}/logs/*.log")):
    txt = open(f, errors="replace").read()
    if "Traceback" in txt or "exited with code" in txt:
        print(f"\n!!!!! {f}\n" + txt[-3000:])
for f in glob.glob(f"{OUT}/{MODEL}/*.model_info.json"):
    print(open(f).read())
'''


def model_notebook(num, model, acc, hours, est, eval_src):
    cells = [
        md(model_intro(num, model, acc, hours, est)),
        md("## 1. Cấu hình"), code(model_config(model, hours)),
        md("## 2. Ghi script đánh giá ra đĩa"),
        code("%%writefile /kaggle/working/oprb_eval.py\n" + eval_src),
        md("## 3. Môi trường và secrets"), code(HELPERS),
        md(f"## 4. Cài thư viện cho `{model}`"), code(MODEL_INSTALL),
        md("## 5. Tải tập test OPRB (chỉ ảnh bị che khuất, cùng GT dùng để chấm điểm)"), code(MODEL_PREPARE),
        md("## 6. Chạy đánh giá (tự tiếp tục từ checkpoint)\n"
           "Tiến độ và ETA được in định kỳ. Log của từng worker nằm ở `oprb_results/logs/`."),
        code(MODEL_RUN),
        md("## 7. Trạng thái checkpoint"), code(MODEL_CKPT),
        md("## 8. Kiểm tra nhanh kết quả"), code(MODEL_PEEK),
        md("## 9. Nén output"), code(ZIP),
    ]
    return notebook(cells, acc)


# ------------------------------------------------------------------ report notebook
REPORT_INTRO = """
# OPRB 99: Tổng hợp kết quả và sinh báo cáo

Notebook này **không chạy model nào**. Nó gộp kết quả của 8 notebook model (7 model, trong đó Qwen2.5-VL-3B có hai bản NF4 và FP16) rồi sinh:
- bảng CSV và LaTeX,
- biểu đồ về độ bền với che khuất và về hiệu năng,
- ví dụ định tính,
- `report.tex` gồm 5 mục đề yêu cầu, kèm `report.pdf` nếu biên dịch được.

**Settings:** Accelerator = **None (CPU)**, Internet = **On** (để tải GT và thumbnail).

**Nguồn kết quả** (dùng một trong hai cách, hoặc cả hai; trang trùng nhau được tự loại):
- **Cách A, khuyên dùng:** `PULL_CHECKPOINTS = True` cùng hai secret `KAGGLE_USERNAME` và `KAGGLE_KEY`. Notebook tự tải các dataset checkpoint `<username>/oprb-ckpt-<model>`, nên không cần *Add Input*.
- **Cách B:** *Add Input → Notebook Output Files* là output của các notebook `oprb_01` … `oprb_08`.

Chỉ những kết quả nằm trong **2.500 trang cố định** (`SUBSET`) mới được tính. Các model được so sánh trên **tập con chung**, tức những trang trong 2.500 trang đó mà mọi model đều đã chạy xong. Model có ít hơn `MIN_PAGES` trang sẽ bị loại khỏi phần so sánh, nhưng vẫn được ghi trong `coverage.csv` và `overall_all_scored_pages.csv`.
"""

REPORT_CONFIG = r'''
# ================================ CONFIG ======================================
AUTHOR           = "Ho Ten -- MSSV"   # shown on the report title
MODELS           = ""                 # "" = every model found; or e.g. "tesseract,doctr,florence2"
PULL_CHECKPOINTS = True               # download <user>/oprb-ckpt-<model> datasets (needs Kaggle secrets)
MIN_PAGES        = 30                 # models with fewer scored pages are excluded from the common subset
SUBSET           = 2500               # must equal SUBSET of the model notebooks (fixed evaluation pages)
DOWNLOAD_IMAGES  = True               # page thumbnails for the qualitative figure (~1.7 GB download)
COMPILE_PDF      = True               # apt-get texlive + pdflatex (non-fatal if it fails)

ALL_MODELS = ["tesseract", "easyocr", "doctr", "paddleocr", "florence2", "got_ocr2", "qwen2_5_vl_3b",
              "qwen2_5_vl_3b_fp16"]
WORK      = "/kaggle/working"
DATA_ROOT = "/kaggle/temp/oprb_data"
CKPT_DIR  = "/kaggle/temp/oprb_ckpts"
REPORT    = f"{WORK}/oprb_report"
ZIP_DIRS  = [REPORT]
'''

REPORT_INSTALL = r'''
sh("pip install -q 'rapidfuzz>=3' 'huggingface_hub>=0.30' pandas matplotlib pillow")
'''

REPORT_PULL = r'''
# Cách A: pull the private checkpoint datasets written by the model notebooks
if PULL_CHECKPOINTS:
    if not HAS_KAGGLE_API:
        print("KAGGLE_USERNAME/KAGGLE_KEY secrets missing -> skipping (use Add Input instead)")
    else:
        user = os.environ["KAGGLE_USERNAME"]
        for m in (MODELS.split(",") if MODELS else ALL_MODELS):
            ref = f"{user}/oprb-ckpt-{m.replace('_', '-')}"
            sh(f"kaggle datasets download {ref} -p {CKPT_DIR}/{m} --unzip -o -q || echo 'not found: {ref}'",
               check=False)
'''

REPORT_FOUND = r'''
# Which model results are available? (smoke-test outputs are ignored)
import glob, json, collections
import pandas as pd
from oprb_eval import model_of_file
per_model = collections.defaultdict(set)
for root in ("/kaggle/input", CKPT_DIR):
    for f in glob.glob(f"{root}/**/*.jsonl", recursive=True):
        m = model_of_file(f)
        if m is None or "oprb_smoke" in f:
            continue
        with open(f) as fh:
            for l in fh:
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    continue
                if r.get("status") == "ok":
                    per_model[m].add(r["uid"])
print(pd.Series({m: len(u) for m, u in sorted(per_model.items())}, name="scored pages").to_string())
if per_model:
    print("\npages scored by every model:", len(set.intersection(*per_model.values())))
else:
    print("No results found — enable PULL_CHECKPOINTS or add the oprb_0X outputs as inputs.")
'''

REPORT_RUN = r'''
flags = "--download-images" if DOWNLOAD_IMAGES else ""
if MODELS:
    flags += f" --models {MODELS}"
sh(f'python oprb_report.py --results /kaggle/input,{CKPT_DIR} --data-root {DATA_ROOT} --out {REPORT} '
   f'--min-pages {MIN_PAGES} --subset {SUBSET} {flags} --author "{AUTHOR}"')
'''

REPORT_SHOW = r'''
from IPython.display import Image as IImage, Markdown
display(pd.read_csv(f"{REPORT}/coverage.csv"))
display(pd.read_csv(f"{REPORT}/overall_common.csv")[
    ["display", "family", "n", "cer", "wer", "precision", "recall", "f1", "corpus_cer", "f1_len",
     "latency", "truncated_pct", "size_mb", "peak_gpu_gb"]].round(3))
display(pd.read_csv(f"{REPORT}/by_region.csv")[["model", "category", "n", "cer", "wer", "f1"]].round(3))
for fig in ("fig_robustness", "fig_efficiency", "fig_region"):
    display(IImage(f"{REPORT}/{fig}.png"))
display(Markdown(open(f"{REPORT}/qualitative.md").read()[:6000]))
'''

REPORT_PDF = r'''
# Optional: compile report.pdf on Kaggle (otherwise upload the oprb_report folder to Overleaf).
if COMPILE_PDF:
    rc = sh("apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y --no-install-recommends "
            "texlive-latex-base texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended lmodern "
            "> /dev/null", check=False)
    if rc == 0:
        sh(f"cd {REPORT} && pdflatex -interaction=nonstopmode report.tex > /dev/null; "
           f"pdflatex -interaction=nonstopmode report.tex | tail -5", check=False)
        sh(f"ls -la {REPORT}/report.pdf && (pdfinfo {REPORT}/report.pdf | grep Pages || true)", check=False)
'''


def report_notebook(eval_src, report_src):
    cells = [
        md(REPORT_INTRO),
        md("## 1. Cấu hình"), code(REPORT_CONFIG),
        md("## 2. Ghi các script ra đĩa"),
        code("%%writefile /kaggle/working/oprb_eval.py\n" + eval_src),
        code("%%writefile /kaggle/working/oprb_report.py\n" + report_src),
        md("## 3. Môi trường và secrets"), code(HELPERS), code(REPORT_INSTALL),
        md("## 4. Lấy kết quả từ các checkpoint dataset"), code(REPORT_PULL),
        md("## 5. Kiểm tra kết quả đang có"), code(REPORT_FOUND),
        md("## 6. Tổng hợp và sinh báo cáo"), code(REPORT_RUN), code(REPORT_SHOW),
        md("## 7. Biên dịch PDF (tùy chọn)"), code(REPORT_PDF),
        md("## 8. Nén output"), code(ZIP),
    ]
    return notebook(cells, "cpu")


def main():
    eval_src = (SRC / "oprb_eval.py").read_text()
    report_src = (SRC / "oprb_report.py").read_text()
    OUT_DIR.mkdir(exist_ok=True)
    written = []
    for num, model, acc, hours, est in PLAN:
        path = OUT_DIR / f"oprb_{num}_{model}.ipynb"
        path.write_text(json.dumps(model_notebook(num, model, acc, hours, est, eval_src),
                                   ensure_ascii=False, indent=1))
        written.append(path)
    path = OUT_DIR / "oprb_99_report.ipynb"
    path.write_text(json.dumps(report_notebook(eval_src, report_src), ensure_ascii=False, indent=1))
    written.append(path)
    for p in written:
        print("wrote", p.relative_to(ROOT))
    import build_analysis_notebook  # oprb_98_analysis.ipynb embeds oprb_eval.py too -> keep it in sync
    build_analysis_notebook.main()
    import build_extras_notebook  # oprb_97_report_extras.ipynb (crops + occlusion analysis for bao_cao/)
    build_extras_notebook.main()
    import build_timing_notebook  # oprb_96_timing.ipynb (same-hardware inference time, 100 pages)
    build_timing_notebook.main()


if __name__ == "__main__":
    main()
