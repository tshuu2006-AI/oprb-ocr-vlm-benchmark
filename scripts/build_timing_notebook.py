#!/usr/bin/env python3
"""Build kaggle_notebooks/oprb_96_timing.ipynb: inference time of every model on the SAME hardware.

One Kaggle session (GPU T4), the same 100 pages for every model (stratified prefix of the fixed 2,500-page subset),
batch size 1, one worker, models run one after another (never concurrently), warm-up page not timed.
Accuracy is not re-evaluated here (it does not depend on the hardware); F1 on these pages is printed only as a
sanity check against the full runs. Output: /kaggle/working/oprb_timing.zip (per-page jsonl, model_info,
timing_summary.csv/json, hardware.txt)."""
import json
from pathlib import Path

from build_notebook import HELPERS, ZIP, code, md, notebook

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "src"
OUT_PATH = ROOT / "notebooks" / "oprb_96_timing.ipynb"

INTRO = """
# OPRB 96: Đo thời gian suy luận của mọi mô hình trên cùng một phần cứng (T4)

Notebook này **chỉ để đo thời gian**, không thay thế kết quả độ chính xác trên 2.500 trang.
Trong các lần chạy chính, 4 mô hình OCR chạy trên 1 nhân CPU, 2 VLM chạy trên T4, batch khác nhau (1 / 2 / 4 / 8), và docTR
còn chạy một phần trên CPU, một phần trên T4. Ở đây mọi mô hình được đo trong **cùng điều kiện**:

| | |
|---|---|
| Trang | **100 trang giống nhau cho mọi mô hình** = 100 trang đầu (thứ tự phân tầng, seed 42) của tập 2.500 trang cố định, khoảng 2/3 `text` và 1/3 `nontext`, giống tỉ lệ của tập 2.500 |
| Phần cứng | **1 GPU T4** (chỉ dùng GPU 0) cho EasyOCR, docTR, PP-OCRv5 (`paddlepaddle-gpu`), Florence-2, Qwen2.5-VL-3B NF4. Tesseract không có bản GPU nên đo trên **1 nhân CPU** (1 luồng) của cùng máy |
| Batch | **1** cho mọi mô hình, 1 worker, các mô hình chạy **lần lượt** (không chạy song song nên không tranh CPU/GPU) |
| Cách đo | Trang đầu tiên dùng để warm-up (khởi tạo CUDA, tải trọng số), không tính. Thời gian mỗi trang = đọc ảnh + suy luận + hậu xử lý, có `cuda.synchronize()` |
| Cấu hình mô hình | Giống hệt các lần chạy chính (cùng `oprb_eval.py`, rev 2 cho docTR/PP-OCRv5, Qwen NF4 có bộ dừng lặp) |

**Settings:** Accelerator = **GPU T4 x2** (chỉ dùng 1 GPU), Internet = **On**. Secret `HF_TOKEN` (tuỳ chọn) để tải Florence-2/Qwen nhanh hơn.
Không cần *Add Input*: notebook **không đọc và không ghi** checkpoint dataset `oprb-ckpt-*` của các lần chạy chính.

**Không mất kết quả khi session bị timeout / crash:** nếu bật hai secret `KAGGLE_USERNAME` và `KAGGLE_KEY` cho notebook này
(*Add-ons → Secrets*), kết quả được đẩy lên **Kaggle Dataset riêng tư** `<username>/oprb-timing` mỗi `SYNC_MINUTES` phút
và ngay sau khi xong mỗi mô hình. Tải về bất cứ lúc nào, kể cả khi notebook đang chạy hoặc đã chết, tại
`kaggle.com/datasets/<username>/oprb-timing` → *Download*, hoặc `kaggle datasets download <username>/oprb-timing --unzip`.
Tên file trong dataset dùng `~` thay cho `/` (ví dụ `gpu~doctr~doctr__timing-gpu__shard0.jsonl`); `timing_summary.csv` nằm ở gốc.
Nếu session chết giữa chừng, **chạy lại notebook**: nó tải dataset này về và chỉ chạy tiếp các trang còn thiếu (`RESUME = True`).

**Thời gian ước lượng:** khoảng 1,5–2,5 giờ, phần lớn là Qwen (100 trang × khoảng 20–45 s) và cài thư viện.

**Cách chạy:** *Save Version → Save & Run All (Commit)*. Nếu `paddlepaddle-gpu` không cài được, PP-OCRv5 tự chạy trên CPU và
bảng tổng hợp ghi rõ thiết bị thực tế (cột `device`).

**Sau khi chạy:** tải `oprb_timing.zip` (hoặc chỉ `timing_summary.csv` + `hardware.txt`) và gửi lại để cập nhật Bảng 3 và Hình 3a.
"""

CONFIG = r'''
# ================================ CONFIG ======================================
N_PAGES     = 100            # same stratified prefix of the fixed 2,500-page subset for every model
SUBSET      = 2500           # fixed subset of the main runs (seed 42) -> pages are a subset of the reported ones
BATCH_SIZE  = 1
GPU_MODELS  = ["easyocr", "doctr", "paddleocr", "florence2", "qwen2_5_vl_3b"]   # timed on 1 T4
CPU_MODELS  = ["tesseract"]  # timed on 1 CPU core (1 thread). Optional: add "easyocr", "doctr", "paddleocr" to
                             # re-measure them on 1 core in this session too (+ about 2-3 h, mostly docTR).
                             # Note: PP-OCRv5 on CPU here uses the GPU paddle wheel, so it is not identical to the main run.
MODEL_HOURS = {"qwen2_5_vl_3b": 3.0}   # per-model cap (h); default below
DEFAULT_HOURS = 1.5

WORK      = "/kaggle/working"
DATA_ROOT = "/kaggle/temp/oprb_data"
OUT       = f"{WORK}/oprb_timing"          # separate folder: never mixed with the 2,500-page results
ZIP_DIRS  = [OUT]
SYNC_MINUTES = 10            # push to the private dataset <user>/oprb-timing every N min (0 = off); needs Kaggle secrets
SYNC_DATASET = "oprb-timing" # separate from the oprb-ckpt-<model> datasets of the main runs
RESUME       = True          # pull <user>/oprb-timing first and continue where a dead session stopped
ALL = list(dict.fromkeys(CPU_MODELS + GPU_MODELS))
print("models:", ALL, "| pages:", N_PAGES, "| batch:", BATCH_SIZE)
'''

INSTALL = r'''
need_paddle_gpu = "paddleocr" in GPU_MODELS
sh(f"python oprb_eval.py install --models {','.join(ALL)}{' --paddle-gpu' if need_paddle_gpu else ''}")
sh("python oprb_eval.py list")
'''

PREPARE = r'''
# Downloads only test/{text,nontext}/img.tar.gz (~1.7 GB) and gt.tar.gz (~57 MB)
sh(f"python oprb_eval.py prepare --data-root {DATA_ROOT}")
'''

HARDWARE = r'''
os.makedirs(OUT, exist_ok=True)
hw = subprocess.run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; "
                    "lscpu | grep -E 'Model name|^CPU\\(s\\)|Thread'; free -g | head -2",
                    shell=True, capture_output=True, text=True).stdout
open(f"{OUT}/hardware.txt", "w").write(hw)
print(hw)
if "T4" not in hw:
    print("!! WARNING: this session has no T4 GPU -> set Accelerator = GPU T4 x2, otherwise the times are not comparable")
'''

RUN = r'''
def run_model(model, device):
    hours = MODEL_HOURS.get(model, DEFAULT_HOURS)
    # one folder per device: the checkpoint fingerprint does not include the device, so a shared folder would
    # make the GPU run skip the pages the same model already finished on the CPU
    args = [f"--models {model}", f"--data-root {DATA_ROOT}", f"--out {OUT}/{device}", f"--subset {SUBSET}",
            f"--limit {N_PAGES}", f"--batch-size {BATCH_SIZE}", f"--device {device}",
            f"--time-budget-hours {hours}", "--import-dirs ''", "--ckpt-sync none",
            f"--session timing-{device}", "--poll-sec 60"]
    if device == "cpu":
        args += ["--cpu-workers 1", "--cpu-threads 1"]
    else:
        args += ["--max-gpus 1"]
    t = time.time()
    sh("python oprb_eval.py run " + " ".join(args), check=False)
    print(f"--- {model} on {device}: {(time.time() - t) / 60:.1f} min wall clock (incl. model load)\n", flush=True)
    push(f"{model} on {device} finished", force=True)

# CPU first (no GPU activity in parallel), then the GPU models, Qwen last (longest)
for m in CPU_MODELS:
    run_model(m, "cpu")
for m in GPU_MODELS:
    run_model(m, "gpu")
'''

SYNC = r'''
# Private Kaggle Dataset <user>/oprb-timing: periodic push (background thread) + resume after a dead session.
# Flat layout: "gpu/doctr/x.jsonl" is stored as "gpu~doctr~x.jsonl" (Kaggle datasets are flat and auto-unzip archives).
import shutil, threading
from pathlib import Path
USER = os.environ.get("KAGGLE_USERNAME", "").strip()
REF = f"{USER}/{SYNC_DATASET}"
STAGE, PULL = "/kaggle/temp/oprb_timing_stage", "/kaggle/temp/oprb_timing_pull"
SYNC_ON = bool(SYNC_MINUTES and HAS_KAGGLE_API and shutil.which("kaggle"))
_lock, _stop, _state = threading.Lock(), threading.Event(), {"exists": False, "sig": None}

def _kaggle(*args):
    try:
        r = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=900)
        return r.returncode, (r.stdout + r.stderr).strip()
    except Exception as e:
        return 1, repr(e)

def _files():
    return [f for f in Path(OUT).rglob("*") if f.is_file() and f.name != "manifest.csv" and not f.name.endswith(".tmp")]

def push(msg, force=False):
    if not SYNC_ON:
        return
    with _lock:
        files = _files()
        sig = tuple(sorted((str(f), f.stat().st_size) for f in files))
        if not files or (sig == _state["sig"] and not force):
            return
        shutil.rmtree(STAGE, ignore_errors=True)
        os.makedirs(STAGE)
        for f in files:
            shutil.copy2(f, Path(STAGE) / "~".join(f.relative_to(OUT).parts))
        json.dump({"title": SYNC_DATASET, "id": REF, "licenses": [{"name": "CC0-1.0"}]},
                  open(f"{STAGE}/dataset-metadata.json", "w"))
        t = time.time()
        if _state["exists"]:
            rc, out = _kaggle("datasets", "version", "-p", STAGE, "-m", msg, "-q")
        else:
            rc, out = _kaggle("datasets", "create", "-p", STAGE, "-q")  # private by default
            if rc != 0 and ("exist" in out.lower() or "already" in out.lower()):
                rc, out = _kaggle("datasets", "version", "-p", STAGE, "-m", msg, "-q")
        if rc == 0:
            _state.update(exists=True, sig=sig)
            print(f"[sync] pushed {len(files)} files to {REF} in {time.time() - t:.0f}s: {msg}", flush=True)
        else:
            print(f"[sync] push failed (retry later): {out[-300:]}", flush=True)

if not SYNC_ON:
    print("!! sync OFF: results only in /kaggle/working (lost if the session dies). "
          "Enable the secrets KAGGLE_USERNAME + KAGGLE_KEY for this notebook to turn it on.")
else:
    if RESUME:
        shutil.rmtree(PULL, ignore_errors=True)
        rc, out = _kaggle("datasets", "download", REF, "-p", PULL, "--unzip", "-o", "-q")
        got = [f for f in Path(PULL).rglob("*") if f.is_file()] if rc == 0 else []
        n = 0
        for f in got:
            if f.name == "dataset-metadata.json":
                continue
            dest = Path(OUT, *f.name.split("~"))
            if not dest.exists() or dest.stat().st_size < f.stat().st_size:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest)
                n += 1
        _state["exists"] = bool(got)
        print(f"[sync] resume: {n} file(s) restored from {REF}" if got else f"[sync] no dataset {REF} yet -> will create it")

    def _loop():
        while not _stop.wait(SYNC_MINUTES * 60):
            try:
                push(f"auto {time.strftime('%H:%M')}")
            except Exception as e:
                print("[sync] error:", repr(e), flush=True)
    threading.Thread(target=_loop, daemon=True).start()
    print(f"[sync] ON -> https://www.kaggle.com/datasets/{REF} (every {SYNC_MINUTES} min + after each model)")
'''

FINAL_PUSH = r'''
_stop.set()
push("final: timing_summary.csv", force=True)
'''

SUMMARY = r'''
# Per-model timing summary on the same pages (only pages that every model finished are used for the means)
import glob, json
from pathlib import Path
import pandas as pd

rows = []
for f in glob.glob(f"{OUT}/*/*/*.jsonl"):
    with open(f) as fh:
        for l in fh:
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            r["run_device"] = Path(f).parts[-3]  # OUT/<cpu|gpu>/<model>/*.jsonl
            rows.append(r)
df = pd.DataFrame(rows)
df = df[df.status == "ok"].drop_duplicates(["model", "run_device", "uid"], keep="last")
key = df.model + "@" + df.run_device
common = set.intersection(*[set(g.uid) for _, g in df.groupby(key)]) if len(df) else set()
print(f"pages finished by every model/device: {len(common)} of {N_PAGES}")

info = {}
for f in glob.glob(f"{OUT}/*/*/*.model_info.json"):
    d = json.load(open(f))
    info[(d["model"], Path(f).parts[-3])] = d

summ = []
for (m, dev), g in df.groupby(["model", "run_device"]):
    gc_ = g[g.uid.isin(common)]
    lat = gc_.latency_sec.dropna()
    d = info.get((m, dev), {})
    row = {"model": m, "run_device": dev, "device": d.get("device", ""), "n_pages": len(gc_),
           "lat_mean": lat.mean(), "lat_median": lat.median(), "lat_p10": lat.quantile(0.1),
           "lat_p90": lat.quantile(0.9), "lat_max": lat.max(),
           "lat_mean_text": gc_[gc_.category == "text"].latency_sec.mean(),
           "lat_mean_nontext": gc_[gc_.category == "nontext"].latency_sec.mean(),
           "f1_mean": gc_.f1.mean(), "cer_median": gc_.cer.median(),
           "peak_gpu_gb": d.get("peak_gpu_mem_gb"), "load_sec": d.get("load_sec"),
           "batch_size": int(g.batch_size.max()), "n_all": len(g)}
    for col in ("loop_stopped", "truncated"):
        if col in gc_:
            row[f"{col}_pages"] = int(gc_[col].fillna(False).astype(bool).sum())
    if "gen_tokens" in gc_:
        row["gen_tokens_median"] = gc_.gen_tokens.median()
    summ.append(row)
summ = pd.DataFrame(summ).sort_values(["run_device", "lat_mean"])
summ.to_csv(f"{OUT}/timing_summary.csv", index=False)
summ.to_csv(f"{WORK}/timing_summary.csv", index=False)
json.dump({"n_pages": N_PAGES, "n_common": len(common), "batch_size": BATCH_SIZE,
           "uids": sorted(common), "hardware": open(f"{OUT}/hardware.txt").read(),
           "models": summ.to_dict("records")}, open(f"{OUT}/timing_summary.json", "w"), indent=1, default=str)
pd.set_option("display.width", 250)
display(summ.round(3))
'''

LOGS = r'''
# Worker errors, if any (e.g. paddlepaddle-gpu could not be installed / CUDA mismatch)
for f in sorted(glob.glob(f"{OUT}/*/logs/*.log")):
    txt = open(f, errors="replace").read()
    if "Traceback" in txt or "exited with code" in txt or "failed" in txt:
        print(f"\n!!!!! {f}\n" + txt[-2500:])
for f in sorted(glob.glob(f"{OUT}/*/*/*.model_info.json")):
    print(f, "\n", open(f).read())
'''


def timing_notebook(eval_src):
    cells = [
        md(INTRO),
        md("## 1. Cấu hình"), code(CONFIG),
        md("## 2. Ghi script đánh giá ra đĩa (giống hệt các notebook chạy chính)"),
        code("%%writefile /kaggle/working/oprb_eval.py\n" + eval_src),
        md("## 3. Môi trường và secrets"), code(HELPERS),
        md("## 4. Cài thư viện cho mọi mô hình (PP-OCRv5 bản GPU)"), code(INSTALL),
        md("## 5. Tải tập test OPRB"), code(PREPARE),
        md("## 6. Ghi lại phần cứng"), code(HARDWARE),
        md("## 7. Đẩy kết quả lên dataset riêng tư `oprb-timing` (chống mất khi timeout) và tiếp tục nếu đã chạy dở"),
        code(SYNC),
        md("## 8. Đo thời gian: từng mô hình lần lượt, batch 1, cùng 100 trang"), code(RUN),
        md("## 9. Bảng tổng hợp (`timing_summary.csv`)\n"
           "`lat_*` = giây/trang. `f1_mean` chỉ để đối chiếu với lần chạy chính trên cùng các trang (phải gần như nhau)."),
        code(SUMMARY),
        md("## 10. Kiểm tra lỗi và thông tin mô hình"), code(LOGS),
        md("## 11. Đẩy bản cuối lên dataset `oprb-timing`"), code(FINAL_PUSH),
        md("## 12. Nén output → tải `oprb_timing.zip`"), code(ZIP),
    ]
    return notebook(cells, "gpu")


def main():
    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(timing_notebook((SRC / "oprb_eval.py").read_text()), ensure_ascii=False, indent=1))
    print("wrote", OUT_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()
