#!/usr/bin/env python3
"""Build kaggle_notebooks/oprb_98_analysis.ipynb: a per-model analysis notebook (statistics + plots).

The notebook runs no model. It loads the per-page results of the oprb_0X notebooks, re-scores them against
the GT and provides documented functions to summarise and visualise each model. oprb_eval.py is embedded
via %%writefile so the metrics are exactly the ones used by the report.
Re-run this script (or build_notebook.py) after editing oprb_eval.py."""
import json
from pathlib import Path

from build_notebook import HELPERS, REPORT_PULL, ZIP, code, md, notebook

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "src"
OUT_PATH = ROOT / "notebooks" / "oprb_98_analysis.ipynb"

INTRO = """
# OPRB 98: Phân tích và trực quan hoá kết quả từng mô hình

Notebook này **không chạy mô hình nào**. Nó đọc kết quả từng trang của các notebook `oprb_01` … `oprb_08`, **chấm lại điểm** từ dự đoán đã lưu và file GT, rồi cung cấp một bộ hàm để:

| Nhóm hàm | Dùng để |
|---|---|
| **1. Nạp dữ liệu** | `find_result_files`, `load_results`, `rescore`, `load_model_info` |
| **2. Kiểm tra dữ liệu** | `coverage`, `sanity_checks`, `gt_overview` |
| **3. Thống kê** | `summarize`, `breakdown`, `bootstrap_ci`, `paired_compare`, `word_error_types`, `common_pages` |
| **4. Biểu đồ** | `plot_metric_box`, `plot_metric_hist`, `plot_ecdf`, `plot_heatmap`, `plot_region`, `plot_ci`, `plot_length_ratio`, `plot_f1_vs_gt_length`, `plot_tokens_latency`, `plot_tradeoff`, `plot_error_types`, `plot_paired` |
| **5. Xem từng trang** | `pick_pages`, `disagreements`, `word_diff_html`, `show_page` |
| **6. Kiểm tra dự đoán bất thường** | `find_empty_pred`, `find_under_gen`, `find_over_gen`, `find_dup_pred`, `find_truncated`, `find_loop_stopped`, `find_cases`, `case_counts`, `visualize_cases` |
| **7. Từ dính liền hay bị bỏ?** | `word_fate`, `word_fate_table`, `plot_word_fate`, `glued_examples`, `show_word_fate`, `verify_glue_hypothesis` |
| **8. Hồ sơ một mô hình** | `model_dossier`: gom tất cả những thứ trên cho một mô hình |

Mỗi hàm có docstring giải thích **đầu vào, đầu ra và cách đọc kết quả**. Gọi `help(tên_hàm)` để xem lại.

**Settings:** Accelerator = **None (CPU)**, Internet = **On** (để tải GT và ảnh).

**Nguồn kết quả** (một trong hai cách, hoặc cả hai; trang trùng nhau được tự loại):
- `PULL_CHECKPOINTS = True` cùng hai secret `KAGGLE_USERNAME` và `KAGGLE_KEY`, để tự tải các dataset `<username>/oprb-ckpt-<model>`.
- Hoặc *Add Input → Notebook Output Files* là output của các notebook `oprb_01` … `oprb_08`.

Mọi bảng và hình được lưu vào `/kaggle/working/oprb_analysis/` rồi nén thành `oprb_analysis.zip`.
"""

CONFIG = r'''
# ================================ CONFIG ======================================
MODELS           = ""      # "" = every model found; or e.g. "tesseract,florence2"
PULL_CHECKPOINTS = True    # download <user>/oprb-ckpt-<model> datasets (needs Kaggle secrets)
SUBSET           = 2500    # fixed evaluation subset of the model notebooks (0 = keep every page)
DOWNLOAD_IMAGES  = True    # page images for show_page() (~1.7 GB download); False = text only
ERROR_SAMPLE     = 300     # pages per model for the substitution/deletion/insertion analysis
N_EXAMPLES       = 2       # best/worst pages shown per model in model_dossier()
UNDER_GEN_RATIO  = 0.25    # prediction shorter than 25% of the GT words  -> "under_gen"
OVER_GEN_RATIO   = 2.0     # prediction longer than 200% of the GT words  -> "over_gen"

ALL_MODELS = ["tesseract", "easyocr", "doctr", "paddleocr", "florence2", "got_ocr2", "qwen2_5_vl_3b",
              "qwen2_5_vl_3b_fp16"]
WORK      = "/kaggle/working"
DATA_ROOT = "/kaggle/temp/oprb_data"
CKPT_DIR  = "/kaggle/temp/oprb_ckpts"
OUT       = f"{WORK}/oprb_analysis"
ZIP_DIRS  = [OUT]
RESULT_ROOTS = ["/kaggle/input", CKPT_DIR]
'''

INSTALL = r'''
sh("pip install -q 'rapidfuzz>=3' 'huggingface_hub>=0.30' pandas matplotlib pillow scipy")
'''

DATA = r'''
# GT (always) and the page images (only for show_page) of the OPRB test split.
import oprb_eval as E
E.prepare_data(DATA_ROOT, kinds=("gt", "img") if DOWNLOAD_IMAGES else ("gt",))
'''

SETUP_MD = """
## 5. Thư viện, bảng màu và hàm tiện ích chung

- Mỗi mô hình có **một màu cố định** (theo thứ tự `ALL_MODELS`), dùng ở mọi biểu đồ, để cùng một mô hình luôn cùng một màu. Tên mô hình luôn được ghi trên trục hoặc trong chú giải, nên không cần nhận diện bằng màu.
- `savefig()` lưu hình vào `OUT/figures/<tên>.png` khi tham số `save` của hàm vẽ được đặt.
"""

SETUP = r'''
import difflib, glob, html, json, math, re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, Markdown, display
from matplotlib.colors import LinearSegmentedColormap

import oprb_eval as E

pd.set_option("display.max_columns", 50, "display.width", 200, "display.precision", 3)
OUT_DIR = Path(OUT)
(OUT_DIR / "figures").mkdir(parents=True, exist_ok=True)

# Validated categorical palette (fixed order, one slot per model -> a model keeps its colour everywhere).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
_MODEL_COLOR = dict(zip(ALL_MODELS, PALETTE))
FAMILY_COLOR = {"OCR": "#257de0", "VLM": "#f47230"}
REGION_COLOR = {"text": "#257de0", "nontext": "#f47230"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def color(model):
    """Màu cố định của một mô hình (mô hình lạ, không có trong ALL_MODELS, được tô xám)."""
    return _MODEL_COLOR.get(model, "#9c9c9c")


def name(model):
    """Tên hiển thị của mô hình, lấy từ bảng MODELS của oprb_eval.py (vd. 'Qwen2.5-VL-3B (NF4)')."""
    return E.MODELS.get(model, {}).get("display", model)


def family(model):
    """Họ mô hình: 'OCR' (pipeline phát hiện + nhận dạng) hoặc 'VLM' (mô hình sinh văn bản từ ảnh)."""
    return E.MODELS.get(model, {}).get("family", "?")


def models_in(df, models=None):
    """Danh sách mô hình có trong df, theo thứ tự ALL_MODELS (để bảng/hình luôn cùng thứ tự).

    models: giới hạn trong danh sách này (None = mọi mô hình có trong df)."""
    present = set(df.model.unique())
    order = [m for m in ALL_MODELS if m in present] + sorted(present - set(ALL_MODELS))
    return [m for m in order if models is None or m in models]


def density_label(v):
    """'0p5pct' -> '0.5%'; trang không có mức mật độ ('n/a', loại Sim và Through_Stamp) -> 'none'."""
    m = re.fullmatch(r"(\d+)p(\d+)pct", str(v))
    return f"{int(m.group(1))}.{m.group(2)}%" if m else "none"


def pretty(col, v):
    """Nhãn dễ đọc cho giá trị của một cột phân nhóm (dùng trên trục biểu đồ)."""
    if col == "occlusion_density":
        return density_label(v)
    return str(v).replace("_", " ")


def savefig(fig, save):
    """Lưu hình vào OUT/figures/<save>.png nếu save khác None, rồi hiển thị hình."""
    if save:
        fig.savefig(OUT_DIR / "figures" / f"{save}.png")
    plt.show()
    return fig


def pred_text(v):
    """Dự đoán dạng chuỗi (NaN hoặc None, tức trang không có chữ, thành '')."""
    return v if isinstance(v, str) else ""
'''

LOAD_MD = """
## 6. Nạp và chấm lại kết quả

Mỗi notebook mô hình ghi **một dòng JSON cho mỗi trang** (`<model>/*.jsonl`, hoặc `<model>__*.jsonl` trong dataset checkpoint). Mỗi dòng gồm dự đoán, thời gian, số token sinh ra, cờ `truncated`/`loop_stopped` và điểm số.

**Vì sao phải chấm lại?** Bản code cũ đọc file GT sai: file GT có 10 cột nhưng code đòi 11 cột, nên GT bị đọc thành rỗng. Điểm ghi trong JSONL của các lần chạy cũ vì thế vô nghĩa. Dự đoán thì vẫn đúng, nên `rescore()` tính lại mọi chỉ số từ dự đoán và GT, bằng **đúng hàm `page_metrics` của báo cáo**.
"""

LOAD = r'''
def find_result_files(roots=RESULT_ROOTS):
    """Tìm mọi file kết quả JSONL dưới các thư mục `roots` (tìm đệ quy).

    Nhận cả hai cách sắp xếp: `<model>/<file>.jsonl` (output notebook) và `<model>__....jsonl`
    (dataset checkpoint). Bỏ qua kết quả smoke test (`oprb_smoke`) và file không thuộc mô hình nào.
    Trả về: dict {model: [Path, ...]}."""
    found = {}
    for root in roots:
        for f in glob.glob(f"{root}/**/*.jsonl", recursive=True):
            m = E.model_of_file(f)
            if m is not None and "oprb_smoke" not in f:
                found.setdefault(m, []).append(Path(f))
    return found


def read_jsonl(path):
    """Đọc một file JSONL, bỏ qua dòng hỏng (vd. dòng cuối bị cắt dở khi session bị kill)."""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                pass


def load_results(roots=RESULT_ROOTS, subset=SUBSET, models=None):
    """Gộp kết quả của mọi mô hình thành một DataFrame, **mỗi dòng là một (mô hình, trang)**.

    Các bước:
      1. đọc mọi file từ `find_result_files`;
      2. chỉ giữ revision mới nhất của pipeline mỗi mô hình (`rev`, xem `E.MODEL_REV`), rồi khử trùng lặp: cùng một trang có thể xuất hiện nhiều lần (vd. gắn cả output cũ lẫn checkpoint).
         Ưu tiên bản ghi `status == "ok"`, sau đó là bản ghi mới hơn (có trường `loop_stopped`);
      3. chỉ giữ các trang thuộc tập đánh giá cố định (`order < subset`, giống notebook báo cáo);
      4. tách lại loại và mức mật độ che khuất từ tên file (bản manifest cũ tách sai một số mật độ);
      5. thêm các cột mặc định nếu thiếu (`truncated`, `loop_stopped`, `gen_tokens`, `latency_sec`).

    Cột quan trọng: model, uid, category ('text'/'nontext': vùng bị che), occlusion_type,
    occlusion_density, prediction, latency_sec (giây/trang, đã chia theo batch), gen_tokens (chỉ VLM),
    truncated (chạm giới hạn token), loop_stopped (bị dừng vì lặp), ok (trang chạy thành công)."""
    files = find_result_files(roots)
    recs = []
    for m, fs in files.items():
        if models and m not in models:
            continue
        for f in fs:
            for r in read_jsonl(f):
                r["model"] = m
                recs.append(r)
    if not recs:
        raise SystemExit("No result files found -- enable PULL_CHECKPOINTS or add the oprb_0X outputs as inputs.")
    df = pd.DataFrame(recs)
    df["ok"] = df["status"].eq("ok")
    # pipeline revision (E.MODEL_REV): keep only the newest revision of each model, never a mix
    df["rev"] = pd.to_numeric(df["rev"], errors="coerce").fillna(1).astype(int) if "rev" in df else 1
    df = df[df["rev"] == df.groupby("model")["rev"].transform("max")]
    df["loop_stop_on"] = df["loop_stopped"].notna() if "loop_stopped" in df else False
    df = (df.sort_values(["model", "uid", "ok", "loop_stop_on"])
            .drop_duplicates(["model", "uid"], keep="last"))
    if subset and "order" in df:
        df = df[pd.to_numeric(df["order"], errors="coerce") < subset]
    for col, default in (("truncated", False), ("loop_stopped", False), ("gen_tokens", np.nan),
                         ("latency_sec", np.nan), ("prediction", ""), ("error", "")):
        if col not in df:
            df[col] = default
    df["truncated"] = df["truncated"].fillna(False).astype(bool)
    df["loop_stopped"] = df["loop_stopped"].fillna(False).astype(bool)
    df["latency_sec"] = pd.to_numeric(df["latency_sec"], errors="coerce")
    df["gen_tokens"] = pd.to_numeric(df["gen_tokens"], errors="coerce")
    meta = df["sample_id"].map(E.parse_meta)
    df["occlusion_type"] = meta.map(lambda d: d["occlusion_type"])
    df["occlusion_density"] = meta.map(lambda d: d["occlusion_density"])
    df["family"] = df["model"].map(family)
    return df.reset_index(drop=True)


@lru_cache(maxsize=None)
def gt_text(category, sample_id):
    """Văn bản GT của một trang: các token của file GT nối bằng dấu cách, theo thứ tự trong file.

    Chỉ dùng để chấm điểm, không bao giờ đưa cho mô hình. Có cache vì mỗi trang được dùng cho nhiều mô hình."""
    return " ".join(E.read_gt_tokens(E.gt_path(DATA_ROOT, category, sample_id)))


def rescore(df):
    """Tính lại mọi chỉ số của từng trang từ `prediction` và GT, bằng `oprb_eval.page_metrics`.

    Chỉ số theo từng trang (đều đã chuẩn hoá NFKC, chữ thường, gộp khoảng trắng):
      cer / wer        khoảng cách Levenshtein theo ký tự / từ, chia cho độ dài GT (thấp hơn là tốt hơn;
                       có thể > 1 khi mô hình sinh thừa nhiều chữ);
      precision/recall/f1  so khớp *túi từ* (không phụ thuộc thứ tự từ): precision = phần từ dự đoán có
                       trong GT, recall = phần từ GT được đọc ra;
      *_len            như trên nhưng bỏ dấu câu và ký hiệu (bỏ qua nhiễu LaTeX/markdown);
      char_edits, ref_chars, word_edits, ref_words, hyp_words, matched_words: các số đếm thô, dùng
                       để tính chỉ số gộp trên toàn kho (corpus).
    Trả về df đã cập nhật (các trang lỗi được giữ nguyên)."""
    ok = df.index[df.ok]
    rows = [E.page_metrics(gt_text(r.category, r.sample_id), pred_text(r.prediction))
            for r in df.loc[ok].itertuples()]
    if rows:
        m = pd.DataFrame(rows, index=ok)
        for c in m.columns:
            df.loc[ok, c] = m[c]
    empty = df.loc[ok].drop_duplicates("uid").ref_words.eq(0).sum() if len(ok) else 0
    print(f"re-scored {len(ok):,} page results; pages with an empty GT: {empty}")
    if len(ok) and empty == df.loc[ok, "uid"].nunique():
        raise SystemExit("Every GT is empty -- check DATA_ROOT and the GT file format.")
    return df


def load_model_info(roots=RESULT_ROOTS):
    """Thông tin mô hình do notebook mô hình ghi lúc nạp (`*.model_info.json`): thiết bị, số tham số,
    dung lượng trọng số, bộ nhớ GPU đỉnh, phiên bản thư viện, ...

    Một mô hình có thể có nhiều file (nhiều session hoặc nhiều GPU). Các file được gộp theo thứ tự
    tên, file sau ghi đè file trước. Trả về dict {model: dict}."""
    infos = {}
    for root in roots:
        for f in sorted(glob.glob(f"{root}/**/*.model_info.json", recursive=True)):
            m = E.model_of_file(f)
            if m is None or "oprb_smoke" in f:
                continue
            try:
                infos.setdefault(m, {}).update(json.load(open(f)))
            except (OSError, json.JSONDecodeError):
                pass
    return infos
'''

LOAD_RUN = r'''
df = load_results(models=MODELS.split(",") if MODELS else None)
df = rescore(df)
INFO = load_model_info()
print(df.groupby("model").ok.agg(["sum", "size"]).rename(columns={"sum": "ok pages", "size": "records"}))
'''

CHECK_MD = """
## 7. Kiểm tra dữ liệu trước khi phân tích

Trước khi tin vào bất kỳ con số nào, cần biết **mỗi mô hình đã chạy bao nhiêu trang** và **có gì bất thường không**. Ví dụ: dự đoán rỗng, sinh thừa gấp nhiều lần GT, hoặc cùng một đoạn văn bị lặp ở nhiều trang (dấu hiệu mô hình "bịa").
"""

CHECK = r'''
def coverage(df, subset=SUBSET):
    """Độ phủ của từng mô hình trên tập đánh giá.

    Cột: ok (trang chạy thành công), errors (trang lỗi), coverage_% (ok / subset), sessions (số lần chạy
    đã đóng góp kết quả). Mô hình chưa đủ 100% vẫn được phân tích, nhưng khi so sánh nhiều mô hình nên
    dùng `common_pages()` để mọi mô hình được chấm trên cùng các trang."""
    rows = []
    for m in models_in(df):
        d = df[df.model == m]
        rows.append({"model": m, "display": name(m), "family": family(m), "ok": int(d.ok.sum()),
                     "errors": int((~d.ok).sum()),
                     "coverage_%": 100 * d.ok.sum() / subset if subset else np.nan,
                     "sessions": d["session"].nunique() if "session" in d else np.nan})
    return pd.DataFrame(rows)


def sanity_checks(df):
    """Các dấu hiệu bất thường của từng mô hình (tính trên trang ok, đơn vị %):

      empty_pred_%     dự đoán rỗng (mô hình không đọc được gì, hoặc lỗi hậu xử lý);
      under_gen_%      dự đoán < UNDER_GEN_RATIO × số từ GT (bỏ sót nhiều, bị cắt, hoặc chỉ đọc một phần);
      over_gen_%       dự đoán > OVER_GEN_RATIO × số từ GT (lặp lại hoặc bịa thêm);
      dup_pred_%       dự đoán (khác rỗng) giống hệt dự đoán của một trang khác. Cao nghĩa là mô hình
                       trả về một câu "khuôn mẫu" thay vì đọc trang;
      truncated_%      chạm giới hạn token đầu ra (chỉ VLM);
      loop_stopped_%   bị bộ dừng vòng lặp cắt (chỉ VLM chạy với --loop-stop);
      no_latency_%     trang không có thời gian đo (trang cũ được chuyển đổi sau khi thêm loop-stop)."""
    rows = []
    for m in models_in(df):
        d = df[(df.model == m) & df.ok]
        if d.empty:
            continue
        p = d.prediction.map(pred_text).str.strip()
        ratio = d.hyp_words / d.ref_words.clip(lower=1)
        dup = p[p != ""].duplicated(keep=False)
        rows.append({"model": m, "pages": len(d), "empty_pred_%": 100 * (p == "").mean(),
                     "under_gen_%": 100 * (ratio < UNDER_GEN_RATIO).mean(),
                     "over_gen_%": 100 * (ratio > OVER_GEN_RATIO).mean(),
                     "dup_pred_%": 100 * dup.sum() / len(d), "truncated_%": 100 * d.truncated.mean(),
                     "loop_stopped_%": 100 * d.loop_stopped.mean(),
                     "no_latency_%": 100 * d.latency_sec.isna().mean()})
    return pd.DataFrame(rows).round(2)


def gt_overview(df, save="gt_length"):
    """Thống kê độ dài GT (số từ/trang) của các trang đã chấm, tách theo vùng bị che.

    Giúp hiểu dữ liệu: trang arXiv thường rất dày chữ, nên các mô hình có giới hạn token thấp
    (vd. Florence-2, tối đa 1.024 token) sẽ bị cắt ở các trang dài. Trả về bảng mô tả và vẽ histogram."""
    pages = df[df.ok].drop_duplicates("uid")
    desc = pages.groupby("category").ref_words.describe(percentiles=[.1, .5, .9]).round(0)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    bins = np.linspace(0, pages.ref_words.quantile(0.99), 40)
    for cat in ("text", "nontext"):
        v = pages[pages.category == cat].ref_words
        ax.hist(v, bins=bins, color=REGION_COLOR[cat], alpha=0.55, label=f"{cat}-region occlusion (n={len(v)})",
                edgecolor="white", linewidth=0.8)
    ax.set_xlabel("GT words per page")
    ax.set_ylabel("pages")
    ax.set_title("Length of the ground-truth transcript", loc="left")
    ax.legend(frameon=False)
    savefig(fig, save)
    return desc
'''

CHECK_RUN = r'''
display(coverage(df))
display(sanity_checks(df))
display(gt_overview(df))
'''

STATS_MD = """
## 8. Hàm thống kê

**Trung bình theo trang (macro) hay gộp toàn kho (corpus)?**
- *Macro* (`CER`, `F1`, …) lấy trung bình điểm của từng trang, nên mỗi trang có trọng số như nhau.
- *Corpus* (`corpus_CER`, `micro_F1`) cộng mọi lỗi rồi chia cho tổng độ dài GT, nên trang dài có trọng số lớn hơn.

Hai cách cho kết quả khác nhau khi mô hình làm tốt trang ngắn nhưng kém trang dài, hoặc ngược lại. Một vài trang có CER rất lớn (sinh thừa) cũng kéo trung bình macro lên mạnh. Vì vậy bảng có thêm **trung vị** (`CER_median`, `F1_median`).

**Khoảng tin cậy bootstrap.** Đánh giá trên 2.500 trang chứ không phải 9.000, nên điểm trung bình có sai số lấy mẫu. `bootstrap_ci` lấy mẫu lại các trang (có hoàn lại) nhiều lần để ước lượng khoảng tin cậy 95%. Nếu khoảng tin cậy của hai mô hình chồng lên nhau nhiều, chưa thể kết luận mô hình nào hơn. Khi đó dùng `paired_compare`: phép so sánh **ghép cặp trên cùng trang** nhạy hơn nhiều.
"""

STATS = r'''
def common_pages(df, models=None):
    """Tập uid mà **mọi** mô hình trong `models` đều chạy thành công.

    So sánh nhiều mô hình phải dùng cùng một tập trang, nếu không mô hình chạy ít trang (nhưng dễ hơn)
    sẽ được lợi. Dùng: df_c = df[df.uid.isin(common_pages(df))]."""
    sets = [set(df[(df.model == m) & df.ok].uid) for m in models_in(df, models)]
    return set.intersection(*sets) if sets else set()


def _agg(d):
    """Các chỉ số gộp của một nhóm trang (hàm nội bộ của summarize)."""
    mp = d.matched_words.sum() / max(d.hyp_words.sum(), 1)
    mr = d.matched_words.sum() / max(d.ref_words.sum(), 1)
    return {
        "pages": len(d),
        "CER": d.cer.mean(), "CER_median": d.cer.median(), "WER": d.wer.mean(),
        "P": d.precision.mean(), "R": d.recall.mean(), "F1": d.f1.mean(), "F1_median": d.f1.median(),
        "F1_len": d.f1_len.mean(),
        "corpus_CER": d.char_edits.sum() / max(d.ref_chars.sum(), 1),
        "corpus_WER": d.word_edits.sum() / max(d.ref_words.sum(), 1),
        "micro_F1": 2 * mp * mr / (mp + mr) if mp + mr else 0.0,
        "len_ratio_median": (d.hyp_words / d.ref_words.clip(lower=1)).median(),
        "s_per_page": d.latency_sec.mean(), "s_per_page_median": d.latency_sec.median(),
        "s_per_page_p90": d.latency_sec.quantile(0.9),
        "gen_tokens_median": d.gen_tokens.median(),
        "truncated_%": 100 * d.truncated.mean(), "loop_stopped_%": 100 * d.loop_stopped.mean(),
    }


def summarize(df, by=("model",), pages=None):
    """Bảng tổng hợp chỉ số, nhóm theo `by` (mặc định theo mô hình), chỉ trên trang ok.

    pages: tập uid để giới hạn (vd. common_pages(df)); None = mọi trang ok của từng mô hình.
    Cột:
      CER, WER, P, R, F1, F1_len   trung bình theo trang (macro); CER_median, F1_median là trung vị;
      corpus_CER, corpus_WER       tổng lỗi / tổng độ dài GT (trang dài nặng ký hơn);
      micro_F1                     F1 tính từ tổng số từ khớp của mọi trang;
      len_ratio_median             trung vị (số từ dự đoán / số từ GT): < 1 là đọc thiếu, > 1 là sinh thừa;
      s_per_page(_median, _p90)    giây/trang (CPU: một nhân; GPU: một T4), bỏ qua trang không đo được;
      gen_tokens_median            số token sinh ra (chỉ VLM);
      truncated_%, loop_stopped_%  tỉ lệ trang chạm giới hạn token / bị dừng vì lặp."""
    d0 = df[df.ok & (df.uid.isin(pages) if pages is not None else True)]
    by = list(by)
    rows = [{**dict(zip(by, k if isinstance(k, tuple) else (k,))), **_agg(g)}
            for k, g in d0.groupby(by, sort=False)]
    out = pd.DataFrame(rows)
    if "model" in by and len(out):
        rank = {m: i for i, m in enumerate(models_in(df))}
        out = out.sort_values(by, key=lambda s: s.map(rank) if s.name == "model" else s)
        out.insert(by.index("model") + 1, "display", out.model.map(name))
    return out.reset_index(drop=True)


def breakdown(df, by="occlusion_type", metric="f1", pages=None):
    """Bảng chéo mô hình × nhóm (`by` = 'category' | 'occlusion_type' | 'occlusion_density'), giá trị là
    trung bình `metric` trên các trang của nhóm. Dòng cuối 'pages' là số trang của mỗi nhóm.

    Đọc bảng: so sánh theo **hàng** để thấy một mô hình nhạy với loại che khuất nào; so sánh theo **cột**
    để thấy mô hình nào tốt nhất ở một điều kiện. Nên truyền pages=common_pages(df) để các cột có
    cùng số trang cho mọi mô hình."""
    d = df[df.ok & (df.uid.isin(pages) if pages is not None else True)]
    piv = d.pivot_table(index="model", columns=by, values=metric, aggfunc="mean")
    piv = piv.reindex(models_in(d))
    cols = sorted(piv.columns, key=lambda c: (density_label(c) == "none", str(c))) \
        if by == "occlusion_density" else list(piv.columns)
    piv = piv[cols]
    n = d.drop_duplicates("uid").groupby(by).size().reindex(cols)
    piv.index = [name(m) for m in piv.index]
    piv.columns = [pretty(by, c) for c in cols]
    piv.loc["pages"] = n.values
    return piv


def bootstrap_ci(df, metric="f1", pages=None, n_boot=2000, alpha=0.05, seed=0):
    """Khoảng tin cậy (1 - alpha) của trung bình `metric` cho từng mô hình, bằng bootstrap theo trang.

    Cách làm: lấy mẫu lại n trang có hoàn lại từ n trang đã chấm, tính trung bình, lặp n_boot lần.
    Khoảng [lo, hi] là phân vị alpha/2 và 1 - alpha/2 của các trung bình đó.
    Trả về DataFrame: model, display, mean, lo, hi, pages."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in models_in(df):
        d = df[(df.model == m) & df.ok & (df.uid.isin(pages) if pages is not None else True)]
        v = d[metric].dropna().to_numpy(float)
        if not len(v):
            continue
        means = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)])
        rows.append({"model": m, "display": name(m), "mean": v.mean(),
                     "lo": np.quantile(means, alpha / 2), "hi": np.quantile(means, 1 - alpha / 2),
                     "pages": len(v)})
    return pd.DataFrame(rows)


def paired_compare(df, a, b, metric="f1", higher_is_better=True, n_boot=2000, seed=0):
    """So sánh ghép cặp mô hình `a` với `b` trên **cùng các trang** mà cả hai đều chạy được.

    Trả về dict:
      pages             số trang chung;
      mean_a, mean_b    trung bình metric của từng mô hình trên các trang đó;
      diff, diff_lo, diff_hi   chênh lệch trung bình a - b và khoảng tin cậy 95% (bootstrap theo trang);
      a_better_%, tie_%, b_better_%   tỉ lệ trang mà a tốt hơn / ngang / kém b;
      wilcoxon_p        p-value của kiểm định Wilcoxon ghép cặp (nhỏ hơn 0,05: khác biệt có ý nghĩa).
    Nếu khoảng [diff_lo, diff_hi] không chứa 0, chênh lệch là đáng tin."""
    pa = df[(df.model == a) & df.ok].set_index("uid")[metric]
    pb = df[(df.model == b) & df.ok].set_index("uid")[metric]
    uids = pa.index.intersection(pb.index)
    d = (pa[uids] - pb[uids]).to_numpy(float)
    if not len(d):
        return {"pages": 0}
    s = d if higher_is_better else -d
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except Exception:
        p = float("nan")
    return {"a": name(a), "b": name(b), "metric": metric, "pages": len(d),
            "mean_a": pa[uids].mean(), "mean_b": pb[uids].mean(), "diff": d.mean(),
            "diff_lo": np.quantile(boots, 0.025), "diff_hi": np.quantile(boots, 0.975),
            "a_better_%": 100 * (s > 1e-9).mean(), "tie_%": 100 * (np.abs(s) <= 1e-9).mean(),
            "b_better_%": 100 * (s < -1e-9).mean(), "wilcoxon_p": p}


def word_error_types(df, models=None, sample=ERROR_SAMPLE, seed=0):
    """Tách lỗi cấp từ (WER) thành ba loại, chuẩn hoá theo số từ GT:

      substitution  từ GT bị đọc thành từ khác (lỗi nhận dạng ký tự, ví dụ 'growth' thành 'growl');
      deletion      từ GT không xuất hiện trong dự đoán (bị che, bị bỏ sót, hoặc output bị cắt);
      insertion     từ thừa trong dự đoán (lặp lại, bịa thêm, rác OCR từ hình hoặc vết bẩn).
    Tổng ba loại xấp xỉ corpus WER. Tính bằng Levenshtein.editops trên một mẫu `sample` trang *chung*
    cho mọi mô hình (cùng các trang cho mọi mô hình, để so sánh công bằng), seed cố định."""
    from rapidfuzz.distance import Levenshtein
    models = models_in(df, models)
    uids = sorted(common_pages(df, models))
    if sample and len(uids) > sample:
        uids = list(np.random.default_rng(seed).choice(uids, sample, replace=False))
    uids = set(uids)
    rows = []
    for m in models:
        c, ref = Counter(), 0
        for r in df[(df.model == m) & df.ok & df.uid.isin(uids)].itertuples():
            g = E.normalize(gt_text(r.category, r.sample_id)).split()
            h = E.normalize(pred_text(r.prediction)).split()
            c.update(op.tag for op in Levenshtein.editops(g, h))
            ref += len(g)
        rows.append({"model": m, "display": name(m), "pages": len(uids),
                     "substitution": c["replace"] / max(ref, 1), "deletion": c["delete"] / max(ref, 1),
                     "insertion": c["insert"] / max(ref, 1)})
    out = pd.DataFrame(rows)
    out["total"] = out[["substitution", "deletion", "insertion"]].sum(axis=1)
    return out
'''

PLOT_MD = """
## 9. Hàm vẽ biểu đồ

Mọi hàm vẽ nhận `df` (từ `load_results`), cho phép chọn `models=[...]`, và lưu hình khi có `save="tên"`. Nên vẽ trên các trang chung (`pages=common_pages(df)`, hoặc lọc `df` trước) khi so sánh nhiều mô hình.

| Hàm | Trả lời câu hỏi |
|---|---|
| `plot_metric_box` | Phân bố điểm theo trang của từng mô hình: ổn định hay dao động mạnh? |
| `plot_metric_hist` | Hình dạng phân bố của một mô hình (vd. F1 có hai đỉnh: trang đọc tốt và trang hỏng hẳn) |
| `plot_ecdf` | So sánh toàn bộ phân bố của nhiều mô hình trên một hình |
| `plot_heatmap` | Mô hình nào nhạy với loại hoặc mức che khuất nào? |
| `plot_region` | Che vùng chữ so với che vùng không phải chữ |
| `plot_ci` | Khác biệt giữa các mô hình có vượt qua sai số lấy mẫu không? |
| `plot_length_ratio` | Mô hình đọc thiếu (< 1) hay sinh thừa (> 1)? |
| `plot_f1_vs_gt_length` | Trang càng dày chữ thì mô hình càng kém? (dấu hiệu của giới hạn token) |
| `plot_tokens_latency` | (VLM) Thời gian tăng theo số token; các trang bị cắt hoặc lặp nằm ở đâu? |
| `plot_tradeoff` | Đánh đổi độ chính xác và tốc độ |
| `plot_error_types` | Lỗi chủ yếu là đọc sai, bỏ sót hay sinh thừa? |
| `plot_paired` | So sánh hai mô hình trên từng trang (vd. NF4 và FP16) |
"""

PLOTS = r'''
def _filter(df, models=None, pages=None):
    """Trang ok của các mô hình chọn (và trong tập `pages` nếu có)."""
    d = df[df.ok & df.model.isin(models_in(df, models))]
    return d[d.uid.isin(pages)] if pages is not None else d


def plot_metric_box(df, metric="f1", models=None, pages=None, log=False, clip=None, save=None):
    """Boxplot ngang của `metric` theo trang, mỗi mô hình một hộp.

    Hộp = khoảng tứ phân vị (25%-75%), vạch đen = trung vị, ◆ = trung bình, râu = 1,5 IQR (điểm ngoại lai
    được ẩn cho gọn). Trung bình nằm xa trung vị nghĩa là có một nhóm nhỏ trang cực tốt hoặc cực tệ.
    log: trục x thang log (dùng cho latency_sec); clip: cắt giá trị trên (vd. clip=2 cho CER)."""
    d = _filter(df, models, pages)
    ms = models_in(d)
    data = [d[d.model == m][metric].dropna().clip(upper=clip).to_numpy() for m in ms]
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(ms) + 1.1))
    bp = ax.boxplot(data, vert=False, widths=0.6, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, linewidth=1.4), whiskerprops=dict(color=INK2),
                    capprops=dict(color=INK2))
    for patch, m in zip(bp["boxes"], ms):
        patch.set(facecolor=color(m), alpha=0.55, edgecolor=color(m))
    ax.scatter([v.mean() if len(v) else np.nan for v in data], np.arange(1, len(ms) + 1), marker="D", s=22,
               color=INK, zorder=3, label="mean")
    ax.set_yticks(np.arange(1, len(ms) + 1), [name(m) for m in ms])
    ax.invert_yaxis()
    if log:
        ax.set_xscale("log")
    ax.set_xlabel(metric + (f" (clipped at {clip})" if clip is not None else ""))
    ax.set_title(f"Per-page {metric}: box = IQR, line = median", loc="left")
    ax.legend(frameon=False, loc="lower right")
    return savefig(fig, save)


def plot_metric_hist(df, metric="f1", models=None, pages=None, bins=30, clip=None, save=None):
    """Histogram của `metric` theo trang, **mỗi mô hình một ô nhỏ** (cùng trục x để so sánh được).

    Đường đứt = trung bình, đường liền = trung vị. clip: gộp mọi giá trị lớn hơn clip vào cột cuối
    (nên dùng clip=2 cho CER/WER vì vài trang sinh thừa làm CER rất lớn)."""
    d = _filter(df, models, pages)
    ms = models_in(d)
    ncol = min(4, len(ms))
    nrow = math.ceil(len(ms) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol + 0.6, 1.9 * nrow + 0.4), sharex=True,
                             squeeze=False)
    vals = d[metric].clip(upper=clip)
    edges = np.linspace(vals.min(), vals.max(), bins + 1)
    for ax, m in zip(axes.flat, ms):
        v = vals[d.model == m].dropna()
        ax.hist(v, bins=edges, color=color(m), edgecolor="white", linewidth=0.6)
        ax.axvline(v.mean(), color=INK, linestyle="--", linewidth=1)
        ax.axvline(v.median(), color=INK, linewidth=1)
        ax.set_title(f"{name(m)}\nmean {v.mean():.3f} · median {v.median():.3f}", loc="left", fontsize=8.5)
    for ax in list(axes.flat)[len(ms):]:
        ax.set_visible(False)
    fig.supxlabel(metric + (f" (values > {clip} shown at {clip})" if clip is not None else ""), fontsize=9)
    fig.supylabel("pages", fontsize=9)
    fig.tight_layout()
    return savefig(fig, save)


def plot_ecdf(df, metric="f1", models=None, pages=None, clip=None, save=None):
    """Hàm phân phối tích luỹ thực nghiệm (ECDF): điểm (x, y) nghĩa là y% số trang có metric ≤ x.

    Với F1 (cao là tốt), đường **càng nằm bên phải, càng thấp** thì mô hình càng tốt. Với CER (thấp là
    tốt) thì ngược lại: đường càng nằm bên trái, càng cao càng tốt. ECDF cho thấy toàn bộ phân bố,
    không chỉ trung bình."""
    d = _filter(df, models, pages)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for m in models_in(d):
        v = np.sort(d[d.model == m][metric].dropna().clip(upper=clip).to_numpy())
        ax.step(v, np.arange(1, len(v) + 1) / len(v) * 100, where="post", color=color(m), linewidth=1.6,
                label=name(m))
    ax.set_xlabel(metric + (f" (clipped at {clip})" if clip is not None else ""))
    ax.set_ylabel("% of pages ≤ x")
    ax.set_title(f"Cumulative distribution of per-page {metric}", loc="left")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    return savefig(fig, save)


def plot_heatmap(df, by="occlusion_type", metric="f1", models=None, pages=None, fmt="{:.3f}", save=None):
    """Bản đồ nhiệt mô hình × nhóm (`by` = 'occlusion_type' | 'occlusion_density' | 'category'), ô là
    trung bình `metric`. Màu đậm = giá trị lớn (thang một màu xanh). Số trang của mỗi cột ghi dưới nhãn.

    Với metric 'cer', màu đậm là *tệ hơn*. Hãy đọc số trong ô thay vì chỉ nhìn màu."""
    tab = breakdown(_filter(df, models, pages), by, metric)
    n = tab.loc["pages"]
    tab = tab.drop(index="pages")
    fig, ax = plt.subplots(figsize=(1.05 * tab.shape[1] + 2.6, 0.42 * tab.shape[0] + 1.2))
    vals = tab.to_numpy(float)
    im = ax.imshow(vals, cmap=SEQ_BLUE, aspect="auto")
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if not np.isnan(vals[i, j]):
                dark = (vals[i, j] - lo) / max(hi - lo, 1e-12) > 0.55
                ax.text(j, i, fmt.format(vals[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if dark else INK)
    ax.set_xticks(range(tab.shape[1]), [f"{c}\n(n={int(k)})" for c, k in zip(tab.columns, n)])
    ax.set_yticks(range(tab.shape[0]), tab.index)
    ax.grid(False)
    ax.set_title(f"Mean {metric} by {by.replace('_', ' ')}", loc="left")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    return savefig(fig, save)


def plot_region(df, metric="f1", models=None, pages=None, save=None):
    """Cột ngang ghép đôi: trung bình `metric` khi vật che nằm trên **vùng chữ** (text) và trên **vùng không
    phải chữ** (nontext: hình, bảng, công thức).

    Thường thì che vùng chữ khó hơn, vì chữ bị che không thể đọc. Mô hình có hai cột gần bằng nhau là
    mô hình ít nhạy với vị trí che (hoặc bị giới hạn bởi một yếu tố khác, như giới hạn token)."""
    d = _filter(df, models, pages)
    ms = models_in(d)
    piv = d.pivot_table(index="model", columns="category", values=metric, aggfunc="mean").reindex(ms)
    y, h = np.arange(len(ms)), 0.38
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(ms) + 1))
    for k, cat in enumerate(("text", "nontext")):
        if cat in piv:
            ax.barh(y + (k - 0.5) * h, piv[cat], height=h, color=REGION_COLOR[cat], edgecolor="white",
                    linewidth=2, label=f"{cat}-region occlusion")
    ax.set_yticks(y, [name(m) for m in ms])
    ax.invert_yaxis()
    ax.set_xlabel(f"mean {metric}")
    ax.set_title(f"{metric} by occluded region", loc="left")
    ax.legend(frameon=False, loc="lower right")
    return savefig(fig, save)


def plot_ci(ci, metric="f1", save=None):
    """Vẽ kết quả `bootstrap_ci`: chấm = trung bình, thanh ngang = khoảng tin cậy 95%.

    Hai thanh không chồng nhau thì khác biệt gần như chắc chắn là thật. Nếu chồng nhau, hãy dùng
    `paired_compare` trước khi kết luận."""
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(ci) + 1))
    y = np.arange(len(ci))
    for i, r in enumerate(ci.itertuples()):
        ax.plot([r.lo, r.hi], [i, i], color=color(r.model), linewidth=2.5, solid_capstyle="round")
        ax.scatter(r.mean, i, s=40, color=color(r.model), edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"{r.mean:.3f} [{r.lo:.3f}, {r.hi:.3f}]", (r.hi, i), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, ci.display)
    ax.invert_yaxis()
    ax.set_xlabel(f"mean {metric} (95% bootstrap CI)")
    ax.set_title(f"Mean {metric} with 95% confidence interval", loc="left")
    ax.margins(x=0.25)
    return savefig(fig, save)


def plot_length_ratio(df, models=None, pages=None, save=None):
    """Histogram của log2(số từ dự đoán / số từ GT) theo trang, mỗi mô hình một ô.

    0 = độ dài đúng; -1 = chỉ đọc ra một nửa; +1 = dài gấp đôi GT. Đuôi trái dày là đọc thiếu (bị che,
    bỏ sót vùng chữ, output bị cắt). Đuôi phải dày là sinh thừa (lặp, bịa, rác từ hình vẽ). Giá trị
    được cắt trong [-6, 4] để hình gọn."""
    d = _filter(df, models, pages)
    ms = models_in(d)
    ncol = min(4, len(ms))
    nrow = math.ceil(len(ms) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol + 0.6, 1.9 * nrow + 0.4), sharex=True,
                             squeeze=False)
    edges = np.linspace(-6, 4, 41)
    for ax, m in zip(axes.flat, ms):
        x = d[d.model == m]
        r = np.log2((x.hyp_words + 0.5) / (x.ref_words + 0.5)).clip(-6, 4)
        ax.hist(r, bins=edges, color=color(m), edgecolor="white", linewidth=0.6)
        ax.axvline(0, color=INK, linewidth=1)
        ax.set_title(f"{name(m)}\nmedian ratio {2 ** r.median():.2f}×", loc="left", fontsize=8.5)
    for ax in list(axes.flat)[len(ms):]:
        ax.set_visible(False)
    fig.supxlabel("log2(predicted words / GT words)   (<0 under-reads, >0 over-generates)", fontsize=9)
    fig.supylabel("pages", fontsize=9)
    fig.tight_layout()
    return savefig(fig, save)


def plot_f1_vs_gt_length(df, metric="f1", models=None, pages=None, n_bins=6, save=None):
    """Trung bình `metric` theo độ dài GT: các trang được chia thành `n_bins` nhóm theo phân vị số từ GT
    (mỗi nhóm có số trang gần bằng nhau). Trục x là trung vị số từ của mỗi nhóm.

    Đường đi xuống ở các trang dài là dấu hiệu mô hình bị giới hạn token đầu ra (vd. Florence-2) hoặc
    bỏ sót khi trang quá dày chữ."""
    d = _filter(df, models, pages).copy()
    pg = d.drop_duplicates("uid").set_index("uid").ref_words
    bins = pd.qcut(pg, n_bins, duplicates="drop")
    d["len_bin"] = d.uid.map(bins)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for m in models_in(d):
        g = d[d.model == m].groupby("len_bin", observed=True)
        ax.plot(g.ref_words.median(), g[metric].mean(), marker="o", markersize=5, linewidth=1.6,
                color=color(m), label=name(m))
    ax.set_xlabel("GT words per page (median of each length bin)")
    ax.set_ylabel(f"mean {metric}")
    ax.set_title(f"{metric} vs. amount of text on the page", loc="left")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    return savefig(fig, save)


def plot_tokens_latency(df, model, save=None):
    """(Chỉ VLM) Mỗi chấm là một trang: số token sinh ra (x) và giây/trang (y), tách ba trạng thái:
      bình thường: mô hình tự kết thúc;
      truncated: chạm giới hạn max_new_tokens, nên transcript bị cắt;
      loop-stopped: bị bộ dừng vòng lặp cắt sớm.
    Thời gian của VLM gần như tỉ lệ với số token. Các trang bị cắt dồn ở mép phải và là trang chậm nhất.
    Lưu ý: latency là thời gian của cả batch chia đều cho các trang, nên các trang chung batch với một
    trang lặp dài cũng có latency cao."""
    d = df[(df.model == model) & df.ok & df.gen_tokens.notna() & df.latency_sec.notna()]
    if d.empty:
        print(f"{name(model)}: no gen_tokens/latency (not a VLM, or no timed pages)")
        return None
    fig, ax = plt.subplots(figsize=(7, 3.2))
    groups = (("normal", ~d.truncated & ~d.loop_stopped, "#257de0"),
              ("truncated (hit max_new_tokens)", d.truncated, "#f47230"),
              ("loop-stopped", d.loop_stopped, "#6a4ce2"))
    for label, mask, c in groups:
        if mask.any():
            ax.scatter(d[mask].gen_tokens, d[mask].latency_sec, s=12, color=c, alpha=0.6, linewidth=0,
                       label=f"{label} ({mask.sum()})")
    ax.set_xlabel("generated tokens")
    ax.set_ylabel("seconds / page")
    ax.set_title(f"{name(model)}: decoding length vs. time", loc="left")
    ax.legend(frameon=False)
    return savefig(fig, save)


def plot_tradeoff(summary, x="s_per_page", y="F1", save=None):
    """Đánh đổi chính xác và chi phí: mỗi chấm là một mô hình (từ bảng `summarize`), x thang log.

    Góc trên trái là tốt nhất (nhanh và chính xác). Chú ý phần cứng: mô hình OCR chạy trên một nhân CPU,
    còn VLM chạy trên một GPU T4. Hai nhóm thời gian này không hoàn toàn tương đương."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    s = summary.dropna(subset=[x, y])
    for fam, c in FAMILY_COLOR.items():
        part = s[s.model.map(family) == fam]
        ax.scatter(part[x], part[y], s=50, color=c, edgecolor="white", linewidth=1.5, zorder=3,
                   label=f"{fam} ({'1 CPU core' if fam == 'OCR' else '1 T4 GPU'})")
    for r in s.itertuples():
        ax.annotate(name(r.model), (getattr(r, x), getattr(r, y)), xytext=(5, 4), textcoords="offset points",
                    fontsize=8, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel(f"{x} (log scale)")
    ax.set_ylabel(y)
    ax.set_title("Accuracy vs. inference time", loc="left")
    ax.legend(frameon=False, loc="best")
    ax.margins(x=0.2, y=0.15)
    return savefig(fig, save)


def plot_error_types(et, save=None):
    """Cột chồng ngang từ kết quả `word_error_types`: số lỗi mỗi từ GT, chia thành thay thế, bỏ sót và
    chèn thừa. Tổng chiều dài cột xấp xỉ corpus WER.

    Bỏ sót chiếm ưu thế: mô hình đọc thiếu (che khuất, cắt token, bỏ vùng chữ). Chèn thừa chiếm ưu thế:
    mô hình bịa hoặc lặp. Thay thế chiếm ưu thế: mô hình thấy chữ nhưng nhận dạng sai."""
    parts = (("substitution", "#257de0"), ("deletion", "#f47230"), ("insertion", "#00b894"))
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(et) + 1.1))
    left = np.zeros(len(et))
    y = np.arange(len(et))
    for col, c in parts:
        ax.barh(y, et[col], left=left, color=c, edgecolor="white", linewidth=2, height=0.62, label=col)
        left += et[col].to_numpy()
    ax.set_yticks(y, et.display)
    ax.invert_yaxis()
    ax.set_xlabel("errors per GT word")
    ax.set_title(f"Word-level error types ({int(et.pages.iloc[0])} common pages)", loc="left")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.08))
    return savefig(fig, save)


def plot_paired(df, a, b, metric="f1", save=None):
    """Mỗi chấm là một trang: `metric` của mô hình a (x) và mô hình b (y). Điểm nằm **trên đường chéo**
    là trang b tốt hơn (với metric cao là tốt), dưới đường chéo là trang a tốt hơn.

    Hữu ích để so sánh hai biến thể của cùng một mô hình (NF4 và FP16): nếu các chấm bám sát đường
    chéo, lượng tử hoá gần như không đổi kết quả."""
    pa = df[(df.model == a) & df.ok].set_index("uid")[metric]
    pb = df[(df.model == b) & df.ok].set_index("uid")[metric]
    u = pa.index.intersection(pb.index)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.scatter(pa[u], pb[u], s=10, alpha=0.5, color="#257de0", linewidth=0)
    lim = [min(pa[u].min(), pb[u].min()), max(pa[u].max(), pb[u].max())]
    ax.plot(lim, lim, color=INK2, linewidth=1, linestyle="--")
    r = paired_compare(df, a, b, metric)
    ax.set_xlabel(f"{name(a)}  {metric}")
    ax.set_ylabel(f"{name(b)}  {metric}")
    ax.set_title(f"{len(u)} common pages · {name(a)} better on {r['a_better_%']:.0f}%, "
                 f"{name(b)} on {r['b_better_%']:.0f}%", loc="left", fontsize=8.5)
    return savefig(fig, save)
'''

PAGE_MD = """
## 10. Xem từng trang

Con số trung bình không cho biết mô hình sai *như thế nào*. Các hàm dưới đây chọn ra trang tốt nhất, trang tệ nhất, hoặc trang mà hai mô hình bất đồng nhiều nhất, rồi hiển thị ảnh, GT và dự đoán kèm **so khớp từng từ**:
- từ đúng: chữ đen;
- từ đọc sai hoặc chèn thừa: <span style='color:#d03b3b;font-weight:600'>đỏ đậm</span>;
- từ GT bị bỏ sót: <del style='color:#8a8a8a'>xám gạch ngang</del>.
"""

PAGES = r'''
def pick_pages(df, model, metric="f1", k=5, worst=True, **filters):
    """k trang tệ nhất (worst=True) hoặc tốt nhất của `model` theo `metric`.

    filters: lọc thêm theo cột, vd. category="text", occlusion_type="Black_Ink".
    Với metric mà thấp là tốt (cer, wer), worst=True trả về các trang có giá trị *cao* nhất.
    Trả về DataFrame: uid, metric, vùng, loại và mật độ che, số từ GT và dự đoán, truncated, loop_stopped."""
    d = df[(df.model == model) & df.ok]
    for col, v in filters.items():
        d = d[d[col] == v]
    low_is_bad = metric not in ("cer", "wer", "cer_len", "wer_len", "latency_sec")
    d = d.sort_values(metric, ascending=low_is_bad == worst)
    cols = ["uid", metric, "category", "occlusion_type", "occlusion_density", "ref_words", "hyp_words",
            "truncated", "loop_stopped"]
    return d[cols].head(k).reset_index(drop=True)


def disagreements(df, a, b, metric="f1", k=5):
    """k trang mà hai mô hình chênh nhau nhiều nhất về `metric` (|a - b| lớn nhất).

    Đây thường là những ví dụ định tính thú vị nhất cho báo cáo, vd. trang OCR đọc tốt nhưng VLM bịa,
    hoặc ngược lại. Cột diff = a - b."""
    pa = df[(df.model == a) & df.ok].set_index("uid")[metric]
    pb = df[(df.model == b) & df.ok].set_index("uid")[metric]
    u = pa.index.intersection(pb.index)
    out = pd.DataFrame({name(a): pa[u], name(b): pb[u]})
    out["diff"] = out.iloc[:, 0] - out.iloc[:, 1]
    return out.reindex(out["diff"].abs().sort_values(ascending=False).index).head(k).reset_index()


def word_diff_html(gt, hyp, max_words=120):
    """HTML so khớp từng từ giữa GT và dự đoán (đã chuẩn hoá như khi chấm điểm), theo thứ tự dự đoán.

    Dùng difflib.SequenceMatcher trên danh sách từ: đoạn khớp in đen, đoạn GT bị thiếu in xám gạch ngang,
    đoạn dự đoán sai hoặc thừa in đỏ. Chỉ hiện khoảng `max_words` từ đầu cho gọn."""
    g, h = E.normalize(gt).split(), E.normalize(hyp).split()
    sm = difflib.SequenceMatcher(a=g, b=h, autojunk=False)
    out, shown = [], 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if shown >= max_words:
            out.append("<span style='color:#8a8a8a'> …</span>")
            break
        if tag == "equal":
            out.append(html.escape(" ".join(h[j1:j2])))
            shown += j2 - j1
            continue
        if i2 > i1:
            out.append(f"<del style='color:#8a8a8a'>{html.escape(' '.join(g[i1:i2]))}</del>")
            shown += i2 - i1
        if j2 > j1:
            out.append(f"<span style='color:#d03b3b;font-weight:600'>{html.escape(' '.join(h[j1:j2]))}</span>")
            shown += j2 - j1
    return " ".join(out)


def show_page(uid, df, models=None, max_words=120, image=True):
    """Hiển thị đầy đủ một trang: thông tin che khuất, ảnh (nếu DOWNLOAD_IMAGES), phần đầu GT, rồi với
    từng mô hình là các chỉ số của trang và đoạn so khớp từng từ (`word_diff_html`).

    uid: dạng 'text/<sample_id>' (lấy từ pick_pages hoặc disagreements); models: None = mọi mô hình."""
    rows = df[(df.uid == uid) & df.ok]
    if rows.empty:
        print("no scored result for", uid)
        return
    r0 = rows.iloc[0]
    gt = gt_text(r0.category, r0.sample_id)
    display(Markdown(f"#### `{uid}`\nregion **{r0.category}** · occlusion **{pretty('occlusion_type', r0.occlusion_type)}**"
                     f" · density **{density_label(r0.occlusion_density)}** · GT {len(gt.split())} words"))
    p = E.image_path(DATA_ROOT, r0.category, r0.sample_id)
    if image and Path(p).exists():
        from PIL import Image
        fig, ax = plt.subplots(figsize=(4.5, 5.8))
        ax.imshow(Image.open(p))
        ax.axis("off")
        plt.show()
    parts = [f"<p><b>GT</b> (first {max_words} words): {html.escape(' '.join(E.normalize(gt).split()[:max_words]))}</p>"]
    for m in models_in(rows, models):
        r = rows[rows.model == m].iloc[0]
        flags = " · <b>truncated</b>" if r.truncated else ""
        flags += " · <b>loop-stopped</b>" if r.loop_stopped else ""
        parts.append(f"<p><b>{html.escape(name(m))}</b> — F1 {r.f1:.3f} · CER {r.cer:.3f} · "
                     f"words {int(r.hyp_words)}/{int(r.ref_words)}{flags}<br>"
                     f"{word_diff_html(gt, pred_text(r.prediction), max_words)}</p>")
    display(HTML("<div style='font-size:12px;line-height:1.45'>" + "".join(parts) + "</div>"))
'''


DOSSIER_MD = """
## 13. Hồ sơ từng mô hình

`model_dossier(df, model)` gom các hàm trên cho **một** mô hình:
1. thông tin mô hình (thiết bị, bộ nhớ GPU, kích thước trọng số);
2. bảng chỉ số tổng hợp;
3. bảng chéo theo vùng, loại và mức mật độ che khuất;
4. histogram CER và F1, tỉ lệ độ dài, và (với VLM) token so với thời gian;
5. `N_EXAMPLES` trang tệ nhất và tốt nhất, kèm so khớp từng từ.

Hàm cũng lưu điểm từng trang của mô hình ra `OUT/per_page_<model>.csv`.
"""

DOSSIER = r'''
PER_PAGE_COLS = ["uid", "category", "occlusion_type", "occlusion_density", "ref_words", "hyp_words", "cer",
                 "wer", "precision", "recall", "f1", "f1_len", "latency_sec", "gen_tokens", "truncated",
                 "loop_stopped"]


def model_dossier(df, model, n_examples=N_EXAMPLES, image=False):
    """Phân tích đầy đủ một mô hình (xem mô tả ở ô markdown phía trên). image=True để hiện cả ảnh trang
    trong các ví dụ (chậm hơn và dài hơn). Trả về bảng tổng hợp một dòng của mô hình."""
    d = df[df.model == model]
    info = INFO.get(model, {})
    keep = ("device", "params_m", "weights_mb", "peak_gpu_mem_gb", "batch_size", "max_new_tokens", "quant",
            "resolution", "engine_version", "hf_id")
    display(Markdown(f"---\n### {name(model)} ({family(model)})\n" + E.MODELS.get(model, {}).get("note", "")
                     + "\n\n" + " · ".join(f"**{k}**: {info[k]}" for k in keep if k in info)))
    summ = summarize(d)
    display(summ.drop(columns=["model"]).T.rename(columns={0: name(model)}))
    for by in ("category", "occlusion_type", "occlusion_density"):
        t = breakdown(d, by, "f1").T.rename(columns={name(model): "F1"})
        t["CER"] = breakdown(d, by, "cer").T.iloc[:, 0]
        display(t.T.round(3))
    plot_metric_hist(d, "cer", clip=2, save=f"{model}_cer_hist")
    plot_metric_hist(d, "f1", save=f"{model}_f1_hist")
    plot_length_ratio(d, save=f"{model}_length_ratio")
    if family(model) == "VLM":
        plot_tokens_latency(d, model, save=f"{model}_tokens_latency")
    for worst in (True, False):
        pages = pick_pages(d, model, "f1", k=n_examples, worst=worst)
        display(Markdown(f"**{'Worst' if worst else 'Best'} {n_examples} pages by F1**"))
        for uid in pages.uid:
            show_page(uid, d, image=image)
    d.loc[d.ok, PER_PAGE_COLS].to_csv(OUT_DIR / f"per_page_{model}.csv", index=False)
    return summ
'''

DOSSIER_RUN = r'''
dossiers = [model_dossier(df, m) for m in models_in(df)]
'''

COMPARE_MD = """
## 14. So sánh các mô hình (trên các trang chung)

Mọi phép so sánh dưới đây dùng `PAGES = common_pages(df)`, tức những trang mà **mọi** mô hình đều chạy xong, để không mô hình nào được lợi vì chạy trên trang dễ hơn. Nếu một mô hình mới chạy được ít trang (vd. GOT-OCR2 đang chạy dở), tập chung sẽ nhỏ đi. Khi đó có thể bỏ mô hình đó bằng `models=[...]`.
"""

COMPARE = r'''
PAGES = common_pages(df)
print(f"common pages: {len(PAGES):,}")
SUMMARY = summarize(df, pages=PAGES)
display(SUMMARY.set_index("display").drop(columns="model").round(3))
SUMMARY.to_csv(OUT_DIR / "summary_common_pages.csv", index=False)
summarize(df).to_csv(OUT_DIR / "summary_all_scored_pages.csv", index=False)
'''

COMPARE_PLOTS = r'''
CI = bootstrap_ci(df, "f1", pages=PAGES)
plot_ci(CI, "f1", save="ci_f1")
plot_metric_box(df, "f1", pages=PAGES, save="box_f1")
plot_metric_box(df, "cer", pages=PAGES, clip=2, save="box_cer")
plot_ecdf(df, "f1", pages=PAGES, save="ecdf_f1")
plot_region(df, "f1", pages=PAGES, save="region_f1")
plot_heatmap(df, "occlusion_type", "f1", pages=PAGES, save="heat_type_f1")
plot_heatmap(df, "occlusion_density", "f1", pages=PAGES, save="heat_density_f1")
plot_f1_vs_gt_length(df, pages=PAGES, save="f1_vs_length")
plot_length_ratio(df, pages=PAGES, save="length_ratio")
plot_metric_box(df, "latency_sec", pages=PAGES, log=True, save="box_latency")
plot_tradeoff(SUMMARY, save="tradeoff")
ET = word_error_types(df)
display(ET.round(3))
ET.to_csv(OUT_DIR / "word_error_types.csv", index=False)
plot_error_types(ET, save="error_types")
for by in ("category", "occlusion_type", "occlusion_density"):
    breakdown(df, by, "f1", pages=PAGES).to_csv(OUT_DIR / f"breakdown_{by}_f1.csv")
'''

PAIR_MD = """
## 15. So sánh từng cặp

- **NF4 và FP16** (cùng mô hình Qwen2.5-VL-3B): lượng tử hoá 4-bit làm thay đổi kết quả bao nhiêu? Lưu ý: nếu bản NF4 chạy trước khi có bộ dừng vòng lặp, một phần chênh lệch đến từ đó (xem cột `loop_stopped_%`/`truncated_%` trong bảng tổng hợp).
- **OCR tốt nhất và VLM tốt nhất**: hai họ mô hình sai theo những cách khác nhau thế nào? Các trang hai bên bất đồng nhiều nhất là nguồn ví dụ định tính tốt cho báo cáo.
"""

PAIR = r'''
q4, q16 = "qwen2_5_vl_3b", "qwen2_5_vl_3b_fp16"
if {q4, q16} <= set(df.model):
    display(pd.Series(paired_compare(df, q4, q16, "f1")).to_frame("NF4 vs FP16 (F1)"))
    display(pd.Series(paired_compare(df, q4, q16, "cer", higher_is_better=False)).to_frame("NF4 vs FP16 (CER)"))
    plot_paired(df, q4, q16, "f1", save="paired_nf4_fp16")

best = SUMMARY.set_index("model").F1
ocr = [m for m in best.index if family(m) == "OCR"]
vlm = [m for m in best.index if family(m) == "VLM"]
if ocr and vlm:
    a, b = best[ocr].idxmax(), best[vlm].idxmax()
    display(pd.Series(paired_compare(df, a, b, "f1")).to_frame(f"{name(a)} vs {name(b)} (F1)"))
    plot_paired(df, a, b, "f1", save="paired_best_ocr_vlm")
    dis = disagreements(df, a, b, "f1", k=3)
    display(dis)
    for uid in dis.uid:
        show_page(uid, df, models=[a, b], image=DOWNLOAD_IMAGES)
'''

EXPLORE_MD = """
## 16. Tự khám phá

Một vài ví dụ gọi hàm để tự đào sâu (sửa tham số rồi chạy lại ô):
```python
pick_pages(df, "florence2", "f1", k=5, worst=True, category="text")        # trang text-region tệ nhất của Florence-2
show_page("text/<sample_id>", df, models=["tesseract", "qwen2_5_vl_3b_fp16"], image=True)
plot_heatmap(df, "occlusion_type", "cer", pages=PAGES)                     # CER thay vì F1
paired_compare(df, "tesseract", "paddleocr", "f1")
help(summarize)                                                             # xem lại giải thích của một hàm
```
"""

EXPLORE = r'''
# Example: the 5 worst text-region pages of the first model, then the worst one in detail.
m0 = models_in(df)[0]
worst = pick_pages(df, m0, "f1", k=5, worst=True, category="text")
display(worst)
show_page(worst.uid.iloc[0], df, image=DOWNLOAD_IMAGES)
'''


CASES_MD = """
## 11. Kiểm tra dự đoán bất thường của từng mô hình

Mỗi hàm `find_*` nhận **tên mô hình** và trả về **danh sách `uid` của các trang thuộc trường hợp đó**, đã sắp xếp sao cho trang nghiêm trọng nhất đứng đầu. Ngưỡng giống hệt `sanity_checks()`, nên `len(find_x(model))` khớp với cột `x_%` của bảng đó.

| Hàm | Trường hợp | Sắp xếp |
|---|---|---|
| `find_empty_pred(model)` | dự đoán rỗng | GT dài nhất trước (bỏ sót nhiều chữ nhất) |
| `find_under_gen(model)` | số từ dự đoán < `UNDER_GEN_RATIO` × số từ GT (gồm cả dự đoán rỗng) | tỉ lệ nhỏ nhất trước |
| `find_over_gen(model)` | số từ dự đoán > `OVER_GEN_RATIO` × số từ GT | tỉ lệ lớn nhất trước |
| `find_dup_pred(model)` | dự đoán (khác rỗng) giống hệt dự đoán của trang khác | nhóm đông nhất trước; các trang cùng nhóm đứng liền nhau |
| `find_truncated(model)` | chạm giới hạn `max_new_tokens` (chỉ VLM) | F1 thấp nhất trước |
| `find_loop_stopped(model)` | bị bộ dừng vòng lặp cắt (chỉ VLM chạy với `--loop-stop`) | F1 thấp nhất trước |

`find_cases(model)` gọi cả sáu hàm và trả về `dict {trường hợp: [uid, ...]}`. `case_counts(model)` trả về bảng số trang và tỉ lệ %.

`visualize_cases(model)` hiển thị cho từng trường hợp `k` trang đầu danh sách, mỗi trang một thẻ gồm **ảnh trang** bên trái, còn bên phải là thông tin che khuất, chỉ số và phần chữ phù hợp với trường hợp:

| Trường hợp | Phần chữ hiển thị |
|---|---|
| `empty_pred` | đoạn đầu GT, tức những gì mô hình lẽ ra phải đọc được |
| `under_gen`, `over_gen` | so khớp từng từ với GT: <span style='color:#d03b3b;font-weight:600'>đỏ</span> = sai hoặc thừa, <del style='color:#8a8a8a'>xám gạch</del> = bỏ sót. `over_gen` có thêm các cụm từ lặp nhiều nhất |
| `dup_pred` | mỗi nhóm hiện văn bản dùng chung **một lần**, kèm ảnh thu nhỏ các trang trong nhóm. Nếu các trang khác hẳn nhau mà dự đoán giống nhau, mô hình đang trả về câu khuôn mẫu |
| `truncated`, `loop_stopped` | **phần cuối** dự đoán (nơi vòng lặp xảy ra), cụm 4 từ lặp nhiều nhất được <mark style='background:#fde3c8'>tô nền</mark>, kèm số token đã sinh |

Muốn xem một trang ở độ phân giải đầy đủ thì dùng `show_page(uid, df, models=[model], image=True)`.
"""

CASES_CODE = r'''
import base64
import io

CASE_INFO = {
    "empty_pred": "Dự đoán rỗng: mô hình không trả về chữ nào. Xem ảnh để biết trang có thật sự đọc được không.",
    "under_gen": "Đọc thiếu: dự đoán ngắn hơn nhiều so với GT. Nguyên nhân có thể là chữ bị che, mô hình bỏ "
                 "qua cả vùng hoặc cột chữ, hoặc output bị cắt.",
    "over_gen": "Sinh thừa: dự đoán dài hơn GT nhiều lần. Nguyên nhân có thể là lặp lại, bịa thêm, hoặc đọc "
                "rác từ hình vẽ hay vết bẩn.",
    "dup_pred": "Dự đoán trùng: nhiều trang khác nhau nhận cùng một dự đoán. Đây là dấu hiệu mô hình trả về "
                "câu khuôn mẫu thay vì đọc trang.",
    "truncated": "Bị cắt: chạm giới hạn max_new_tokens, nên phần sau của trang không bao giờ được sinh ra.",
    "loop_stopped": "Bị dừng vì lặp: một đoạn token lặp đi lặp lại nên bộ dừng vòng lặp cắt sớm.",
}


def _case_pages(model, data=None):
    """Các trang chạy thành công (ok) của `model` trong `data` (mặc định là df toàn cục)."""
    d = df if data is None else data
    d = d[(d.model == model) & d.ok]
    if d.empty:
        raise ValueError(f"no scored pages for model {model!r}; available: {models_in(df)}")
    return d


def _word_ratio(d):
    """Số từ dự đoán / số từ GT của từng trang (GT rỗng được tính như 1 từ, để tránh chia cho 0)."""
    return d.hyp_words / d.ref_words.clip(lower=1)


def find_empty_pred(model, data=None):
    """Trang có dự đoán rỗng (sau khi bỏ khoảng trắng).

    Trả về list uid, sắp xếp theo số từ GT giảm dần: trang dày chữ nhất mà mô hình không đọc ra gì
    là trường hợp đáng xem nhất."""
    d = _case_pages(model, data)
    empty = d.prediction.map(pred_text).str.strip() == ""
    return d[empty].sort_values("ref_words", ascending=False).uid.tolist()


def find_under_gen(model, ratio=None, data=None):
    """Trang có số từ dự đoán < ratio × số từ GT (mặc định ratio = UNDER_GEN_RATIO = 0,25).

    Gồm cả trang có dự đoán rỗng. Trả về list uid, tỉ lệ nhỏ nhất (đọc thiếu nặng nhất) trước."""
    d = _case_pages(model, data)
    r = _word_ratio(d)
    hit = d.assign(_r=r)[r < (UNDER_GEN_RATIO if ratio is None else ratio)]
    return hit.sort_values("_r").uid.tolist()


def find_over_gen(model, ratio=None, data=None):
    """Trang có số từ dự đoán > ratio × số từ GT (mặc định ratio = OVER_GEN_RATIO = 2).

    Trả về list uid, tỉ lệ lớn nhất (sinh thừa nặng nhất) trước."""
    d = _case_pages(model, data)
    r = _word_ratio(d)
    hit = d.assign(_r=r)[r > (OVER_GEN_RATIO if ratio is None else ratio)]
    return hit.sort_values("_r", ascending=False).uid.tolist()


def find_dup_pred(model, data=None):
    """Trang có dự đoán (khác rỗng, đã bỏ khoảng trắng hai đầu) giống hệt dự đoán của ít nhất một trang khác.

    Trả về list uid. Các trang cùng một dự đoán đứng liền nhau, và nhóm đông trang nhất đứng đầu.
    Dùng `dup_groups(model)` nếu cần danh sách theo từng nhóm."""
    d = _case_pages(model, data)
    p = d.prediction.map(pred_text).str.strip()
    d = d.assign(_p=p)[p != ""]
    size = d.groupby("_p")["_p"].transform("size")
    d = d.assign(_n=size)[size > 1]
    return d.sort_values(["_n", "_p", "uid"], ascending=[False, True, True]).uid.tolist()


def dup_groups(model, data=None):
    """Các nhóm dự đoán trùng: list các (văn bản dự đoán, [uid, ...]), nhóm đông nhất trước."""
    d = _case_pages(model, data).set_index("uid")
    groups = {}
    for uid in find_dup_pred(model, data):
        groups.setdefault(pred_text(d.loc[uid, "prediction"]).strip(), []).append(uid)
    return list(groups.items())


def find_truncated(model, data=None):
    """Trang chạm giới hạn token đầu ra (cờ `truncated`). Chỉ VLM mới có trường hợp này; mô hình OCR
    luôn trả về list rỗng. Trả về list uid, F1 thấp nhất trước."""
    d = _case_pages(model, data)
    return d[d.truncated].sort_values("f1").uid.tolist()


def find_loop_stopped(model, data=None):
    """Trang bị bộ dừng vòng lặp cắt (cờ `loop_stopped`). Chỉ có ở VLM chạy với `--loop-stop on`.
    Trả về list uid, F1 thấp nhất trước."""
    d = _case_pages(model, data)
    return d[d.loop_stopped].sort_values("f1").uid.tolist()


CASE_FINDERS = {"empty_pred": find_empty_pred, "under_gen": find_under_gen, "over_gen": find_over_gen,
                "dup_pred": find_dup_pred, "truncated": find_truncated, "loop_stopped": find_loop_stopped}


def find_cases(model, data=None):
    """Chạy cả sáu hàm find_* cho `model`. Trả về dict {trường hợp: [uid, ...]}.

    Một trang có thể thuộc nhiều trường hợp, vd. vừa truncated vừa over_gen."""
    return {case: f(model, data=data) for case, f in CASE_FINDERS.items()}


def case_counts(model, data=None, found=None):
    """Bảng số trang của từng trường hợp: cột case, pages, % (trên số trang ok của mô hình), meaning.

    found: kết quả find_cases có sẵn (để khỏi tính lại)."""
    n = len(_case_pages(model, data))
    found = found or find_cases(model, data)
    return pd.DataFrame({"case": list(found), "pages": [len(v) for v in found.values()],
                         "%": [round(100 * len(v) / n, 2) for v in found.values()],
                         "meaning": [CASE_INFO[c] for c in found]})


def top_repeats(text, n=4, k=3):
    """Các cụm n từ (n-gram) lặp nhiều nhất trong `text` (đã chuẩn hoá). Trả về list (cụm từ, số lần),
    chỉ gồm cụm xuất hiện từ 2 lần trở lên. Cụm lặp hàng chục lần là dấu hiệu vòng lặp khi sinh."""
    w = E.normalize(text).split()
    c = Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    return [(" ".join(g), cnt) for g, cnt in c.most_common(k) if cnt > 1]


def tail_html(text, max_words=100, n=4):
    """HTML của `max_words` từ cuối của `text`. Mọi lần xuất hiện của cụm n từ lặp nhiều nhất được tô nền
    cam nhạt, để thấy ngay vòng lặp bắt đầu từ đâu và lặp cái gì."""
    w = E.normalize(text).split()
    mark = np.zeros(len(w), bool)
    reps = top_repeats(text, n, 1)
    if reps:
        g = reps[0][0].split()
        for i in range(len(w) - n + 1):
            if w[i:i + n] == g:
                mark[i:i + n] = True
    start = max(0, len(w) - max_words)
    words = [f"<mark style='background:#fde3c8'>{html.escape(w[i])}</mark>" if mark[i] else html.escape(w[i])
             for i in range(start, len(w))]
    return ("… " if start else "") + " ".join(words)


def thumb_html(category, sample_id, width=280):
    """Ảnh thu nhỏ của trang, nhúng thẳng vào HTML (base64 JPEG) để đặt cạnh phần chữ.
    Nếu chưa tải ảnh (DOWNLOAD_IMAGES = False), trả về một dòng ghi chú."""
    p = Path(E.image_path(DATA_ROOT, category, sample_id))
    if not p.exists():
        return (f"<div style='width:{width}px;color:#8a8a8a;font-size:11px'>(no image: set "
                "DOWNLOAD_IMAGES = True)</div>")
    from PIL import Image
    im = Image.open(p).convert("RGB")
    im.thumbnail((2 * width, 3 * width))  # 2x pixels so the thumbnail stays sharp
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"<img src='data:image/jpeg;base64,{b64}' style='width:{width}px;border:1px solid {GRID}'>"


def _meta_html(uid, r):
    """Dòng thông tin của một trang: vùng/loại/mật độ che, chỉ số, độ dài, token, cờ."""
    toks = f" · {int(r.gen_tokens)} generated tokens" if pd.notna(r.gen_tokens) else ""
    flags = (" · <b>truncated</b>" if r.truncated else "") + (" · <b>loop-stopped</b>" if r.loop_stopped else "")
    return (f"<code>{html.escape(uid)}</code><br>region <b>{r.category}</b> · "
            f"{html.escape(pretty('occlusion_type', r.occlusion_type))} · density "
            f"{density_label(r.occlusion_density)}<br>F1 <b>{r.f1:.3f}</b> · CER {r.cer:.3f} · words "
            f"{int(r.hyp_words)} predicted / {int(r.ref_words)} GT "
            f"(×{r.hyp_words / max(r.ref_words, 1):.2f}){toks}{flags}")


def _case_body(case, r, max_words):
    """Phần chữ của thẻ, chọn theo trường hợp (xem bảng trong ô markdown phía trên)."""
    gt, pred = gt_text(r.category, r.sample_id), pred_text(r.prediction)
    if case == "empty_pred":
        head = " ".join(E.normalize(gt).split()[:max_words])
        return f"<i>empty prediction</i>. <b>GT</b> (first {max_words} words): {html.escape(head)} …"
    reps = top_repeats(pred)
    rep_txt = ("<br><b>most repeated 4-grams:</b> " + "; ".join(
        f"“{html.escape(g)}” ×{c}" for g, c in reps)) if reps else ""
    if case in ("truncated", "loop_stopped"):
        return (f"<b>last {max_words} predicted words</b> (most repeated 4-gram highlighted):<br>"
                f"{tail_html(pred, max_words)}{rep_txt}")
    body = f"<b>word diff vs GT</b>:<br>{word_diff_html(gt, pred, max_words)}"
    return body + (rep_txt if case == "over_gen" else "")


def _card(uid, r, body, image, width):
    """Một thẻ HTML: ảnh bên trái, thông tin và phần chữ bên phải."""
    left = thumb_html(r.category, r.sample_id, width) if image else ""
    return (f"<div style='display:flex;gap:14px;align-items:flex-start;margin:8px 0;padding-top:8px;"
            f"border-top:1px solid {GRID}'>{left}<div style='flex:1;font-size:12px;line-height:1.5'>"
            f"{_meta_html(uid, r)}<div style='margin-top:6px'>{body}</div></div></div>")


def _dup_html(model, data, k, image, width, max_words):
    """Các nhóm dự đoán trùng: văn bản chung hiện một lần, kèm ảnh thu nhỏ (tối đa 6) của các trang trong nhóm."""
    d = _case_pages(model, data).set_index("uid")
    parts = []
    for text, uids in dup_groups(model, data)[:k]:
        thumbs = "".join(
            f"<div style='font-size:10.5px;width:{width // 2}px'>"
            f"{thumb_html(d.loc[u, 'category'], d.loc[u, 'sample_id'], width // 2) if image else ''}"
            f"<br>{html.escape(pretty('occlusion_type', d.loc[u, 'occlusion_type']))} · F1 {d.loc[u, 'f1']:.2f}"
            f"<br><code>{html.escape(u[:38])}…</code></div>" for u in uids[:6])
        words = text.split()
        shown = html.escape(" ".join(words[:max_words])) + (" …" if len(words) > max_words else "")
        parts.append(f"<div style='margin:8px 0;padding-top:8px;border-top:1px solid {GRID};font-size:12px'>"
                     f"<b>{len(uids)} pages</b> share this prediction ({len(words)} words):"
                     f"<blockquote style='margin:4px 0 8px 12px;color:{INK2}'>{shown}</blockquote>"
                     f"<div style='display:flex;gap:10px;flex-wrap:wrap'>{thumbs}</div></div>")
    return "".join(parts)


def plot_case_counts(counts, model, save=None):
    """Cột ngang: % trang của `model` thuộc từng trường hợp bất thường (một chuỗi số liệu, màu của mô hình)."""
    fig, ax = plt.subplots(figsize=(6.5, 2.4))
    y = np.arange(len(counts))
    ax.barh(y, counts["%"], color=color(model), height=0.6)
    for i, (pct, n) in enumerate(zip(counts["%"], counts["pages"])):
        ax.annotate(f"{pct:.1f}% ({n})", (pct, i), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK2)
    ax.set_yticks(y, counts["case"])
    ax.invert_yaxis()
    ax.set_xlabel("% of scored pages")
    ax.set_title(f"{name(model)}: suspicious predictions", loc="left")
    ax.margins(x=0.2)
    return savefig(fig, save)


def visualize_cases(model, cases=None, k=3, image=True, width=260, max_words=100, data=None, plot=True):
    """Kiểm tra trực quan các dự đoán bất thường của `model`.

    Tham số:
      cases      một tên hoặc list tên trường hợp (mặc định: cả sáu, theo thứ tự CASE_FINDERS);
      k          số trang (hoặc số nhóm với dup_pred) hiển thị cho mỗi trường hợp, lấy từ đầu danh sách
                 của hàm find_* tương ứng, tức những trang nghiêm trọng nhất;
      image      hiện ảnh thu nhỏ của trang (cần DOWNLOAD_IMAGES = True); width: bề rộng ảnh (px);
      max_words  số từ tối đa của phần chữ trong mỗi thẻ;
      data       DataFrame kết quả (mặc định df toàn cục); plot: vẽ biểu đồ tỉ lệ các trường hợp.
    Hiển thị: bảng case_counts, biểu đồ tỉ lệ, rồi các thẻ trang cho từng trường hợp.
    Trả về dict {trường hợp: [uid, ...]} (giống find_cases), để xem tiếp bằng show_page()."""
    cases = [cases] if isinstance(cases, str) else list(cases or CASE_FINDERS)
    unknown = set(cases) - set(CASE_FINDERS)
    if unknown:
        raise ValueError(f"unknown case(s) {sorted(unknown)}; choose from {list(CASE_FINDERS)}")
    d = _case_pages(model, data)
    found = find_cases(model, data)
    counts = case_counts(model, data, found)
    display(Markdown(f"### {name(model)}: prediction checks ({len(d):,} scored pages)"))
    display(counts)
    if plot:
        plot_case_counts(counts, model, save=f"{model}_cases")
    rows = d.set_index("uid")
    for case in cases:
        uids = found[case]
        pct = 100 * len(uids) / len(d)
        display(Markdown(f"#### `{case}`: {len(uids)} pages ({pct:.1f}%)\n{CASE_INFO[case]}"))
        if not uids:
            continue
        if case == "dup_pred":
            display(HTML(_dup_html(model, data, k, image, width, max_words)))
            continue
        cards = [_card(u, rows.loc[u], _case_body(case, rows.loc[u], max_words), image, width) for u in uids[:k]]
        display(HTML("".join(cards)))
    return found
'''

CASES_RUN = r'''
# Every model, 2 examples per case. For a single model / case, e.g.:
#   visualize_cases("florence2", "truncated", k=5)
#   uids = find_over_gen("qwen2_5_vl_3b"); show_page(uids[0], df, image=True)
CASES = {m: visualize_cases(m, k=2, image=DOWNLOAD_IMAGES) for m in models_in(df)}
pd.DataFrame({m: {c: len(u) for c, u in f.items()} for m, f in CASES.items()}).T.rename(index=name)
'''


GLUE_MD = """
## 12. Kiểm chứng: từ bị dính liền hay bị bỏ?

Báo cáo nêu giả thuyết: PP-OCRv5 có CER thấp nhất nhưng trả về ít hơn khoảng 39% số từ so với GT, có thể vì **nhiều từ bị dính liền** (thiếu dấu cách) **hoặc bị bỏ**. Hai trường hợp này đều làm giảm recall cấp từ, nhưng nguyên nhân khác hẳn nhau. Phần này tách chúng ra.

`word_fate(gt, pred)` gán **mỗi từ GT** vào đúng một nhóm (văn bản được chuẩn hoá *lenient*, tức bỏ dấu câu, để `word,` và `word` không bị coi là khác nhau):

| Nhóm | Nghĩa | Cách xác định |
|---|---|---|
| `matched` | đọc đúng, đứng riêng | khớp túi từ với dự đoán |
| `glued` | đúng chữ nhưng **dính** với từ bên cạnh | một token dự đoán (≥ 4 ký tự, không khớp) **tách được** thành ≥ 2 từ GT còn lại. Bài toán *word break* giải bằng quy hoạch động, ví dụ `thecosmic` → `the` + `cosmic` |
| `split` | một từ GT bị **tách** thành nhiều token | ngược lại: từ GT ghép lại được từ ≥ 2 token dự đoán còn lại |
| `misread` | đọc sai | phần còn lại, ghép cặp 1–1 giữa từ GT thừa và token dự đoán thừa: `min(GT còn lại, dự đoán còn lại)` |
| `dropped` | **bị bỏ** hẳn | từ GT còn lại không có token dự đoán nào tương ứng: `max(0, GT còn lại − dự đoán còn lại)` |

Năm nhóm cộng lại đúng bằng số từ GT. `misread` và `dropped` là **ước lượng cấp túi từ**, vì không xét vị trí. Còn `glued` và `split` là bằng chứng trực tiếp: các ví dụ được in ra để bạn tự kiểm tra bằng mắt.

**Cách đọc kết luận:** nếu `glued_%` của PP-OCRv5 cao hơn hẳn các mô hình khác, thì giả thuyết "dính liền" đúng. Nếu không, phần recall bị mất đến từ `dropped_%` hoặc `misread_%`.
"""

GLUE_CODE = r'''
WORD_FATE = ["matched", "glued", "split", "misread", "dropped"]
GLUE_MIN_LEN = 4      # tokens shorter than this are never treated as glued words
GLUE_MAX_TOKEN = 60   # longer tokens (URLs, garbage) are skipped to keep the DP cheap


def _segment(token, vocab, max_piece):
    """Tách `token` thành ÍT mảnh nhất sao cho mỗi mảnh thuộc `vocab` (bài toán *word break*, giải bằng quy
    hoạch động O(len(token) × max_piece)). Trả về list mảnh, hoặc None nếu không tách được."""
    n = len(token)
    best = [None] * (n + 1)
    best[0] = []
    for i in range(1, n + 1):
        for j in range(max(0, i - max_piece), i):
            if best[j] is not None and token[j:i] in vocab and (best[i] is None or len(best[j]) + 1 < len(best[i])):
                best[i] = best[j] + [token[j:i]]
    return best[n]


def _take(pieces, pool):
    """Nếu `pool` (Counter) còn đủ các mảnh thì trừ đi và trả True, ngược lại giữ nguyên và trả False."""
    need = Counter(pieces)
    if need - pool:          # some piece is not (or not often enough) available
        return False
    pool.subtract(need)
    return True


def word_fate(gt, pred):
    """Phân loại mọi từ GT của MỘT trang vào matched / glued / split / misread / dropped (xem bảng phía trên).

    Đầu vào: văn bản GT và văn bản dự đoán (chưa chuẩn hoá). Trả về dict gồm:
      ref_words, hyp_words      số từ GT / số token dự đoán (chuẩn hoá lenient);
      matched, glued, split, misread, dropped   số TỪ GT thuộc mỗi nhóm (cộng lại = ref_words);
      glued_tokens              số token dự đoán là "nhiều từ dính nhau";
      extra                     số token dự đoán thừa, không ứng với từ GT nào (chèn thêm);
      ref_chars, hyp_chars      tổng số ký tự (không tính dấu cách) để so độ dài trung bình của một từ;
      glued_examples, split_examples   list (token, [các mảnh]) để kiểm tra bằng mắt."""
    ref = E.normalize(gt, "lenient").split()
    hyp = E.normalize(pred, "lenient").split()
    R, H = Counter(ref), Counter(hyp)
    m = R & H
    R.subtract(m)
    H.subtract(m)
    out = {"ref_words": len(ref), "hyp_words": len(hyp), "matched": sum(m.values()), "glued": 0,
           "glued_tokens": 0, "split": 0, "ref_chars": sum(map(len, ref)), "hyp_chars": sum(map(len, hyp)),
           "glued_examples": [], "split_examples": []}
    # 1) glued: one predicted token = several remaining GT words (longest tokens first)
    max_r = min(max((len(w) for w, c in R.items() if c > 0), default=0), GLUE_MAX_TOKEN)
    for tok in sorted((t for t, c in H.items() if c > 0), key=len, reverse=True):
        while H[tok] > 0 and GLUE_MIN_LEN <= len(tok) <= GLUE_MAX_TOKEN:
            pieces = _segment(tok, {w for w, c in R.items() if c > 0}, max_r)
            if not pieces or len(pieces) < 2 or not _take(pieces, R):
                break
            H[tok] -= 1
            out["glued"] += len(pieces)
            out["glued_tokens"] += 1
            out["glued_examples"].append((tok, pieces))
    # 2) split: one GT word = several remaining predicted tokens
    max_h = min(max((len(t) for t, c in H.items() if c > 0), default=0), GLUE_MAX_TOKEN)
    for w in sorted((w for w, c in R.items() if c > 0), key=len, reverse=True):
        while R[w] > 0 and GLUE_MIN_LEN <= len(w) <= GLUE_MAX_TOKEN:
            pieces = _segment(w, {t for t, c in H.items() if c > 0}, max_h)
            if not pieces or len(pieces) < 2 or not _take(pieces, H):
                break
            R[w] -= 1
            out["split"] += 1
            out["split_examples"].append((w, pieces))
    # 3) what is left: misread (1-1 pairs) vs dropped (GT words with no counterpart) vs extra tokens
    r_left = sum(c for c in R.values() if c > 0)
    h_left = sum(c for c in H.values() if c > 0)
    out.update(misread=min(r_left, h_left), dropped=max(0, r_left - h_left), extra=max(0, h_left - r_left))
    return out


def word_fate_table(models=None, sample=ERROR_SAMPLE, seed=0, data=None):
    """Chạy `word_fate` trên cùng `sample` trang chung (chọn ngẫu nhiên, seed cố định) cho từng mô hình, rồi
    cộng dồn. Trả về DataFrame, mỗi mô hình một dòng:
      matched_% … dropped_%     tỉ lệ TỪ GT thuộc mỗi nhóm (cộng lại = 100%);
      glued_tok_per_100         trong 100 token dự đoán có bao nhiêu token là "nhiều từ dính nhau";
      extra_%                   token thừa (so với số từ GT);
      gt_chars_per_word, pred_chars_per_token   độ dài trung bình. Dính chữ làm token dự đoán dài hơn từ GT.
    sample=None: dùng mọi trang chung (chậm hơn)."""
    d = df if data is None else data
    models = models_in(d, models)
    uids = sorted(common_pages(d, models))
    if sample and len(uids) > sample:
        uids = list(np.random.default_rng(seed).choice(uids, sample, replace=False))
    uids = set(uids)
    rows = []
    for m in models:
        tot = Counter()
        for r in d[(d.model == m) & d.ok & d.uid.isin(uids)].itertuples():
            f = word_fate(gt_text(r.category, r.sample_id), pred_text(r.prediction))
            tot.update({k: v for k, v in f.items() if not k.endswith("_examples")})
        ref = max(tot["ref_words"], 1)
        rows.append({"model": m, "display": name(m), "pages": len(uids),
                     **{f"{k}_%": 100 * tot[k] / ref for k in WORD_FATE},
                     "glued_tok_per_100": 100 * tot["glued_tokens"] / max(tot["hyp_words"], 1),
                     "extra_%": 100 * tot["extra"] / ref,
                     "gt_chars_per_word": tot["ref_chars"] / ref,
                     "pred_chars_per_token": tot["hyp_chars"] / max(tot["hyp_words"], 1)})
    return pd.DataFrame(rows)


def plot_word_fate(table, save=None):
    """Cột chồng ngang: mỗi từ GT đi về đâu, gồm đúng, dính liền, bị tách, đọc sai và bị bỏ (% số từ GT)."""
    colors = dict(zip(WORD_FATE, PALETTE[:5]))
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(table) + 1.3))
    y = np.arange(len(table))
    left = np.zeros(len(table))
    for k in WORD_FATE:
        v = table[f"{k}_%"].to_numpy()
        ax.barh(y, v, left=left, color=colors[k], edgecolor="white", linewidth=2, height=0.62, label=k)
        left += v
    ax.set_yticks(y, table.display)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of GT words")
    ax.set_title(f"What happens to each GT word ({int(table.pages.iloc[0])} common pages)", loc="left")
    ax.legend(frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.07))
    return savefig(fig, save)


def glued_examples(model, k=15, sample=ERROR_SAMPLE, seed=0, data=None):
    """Các token "dính chữ" thường gặp nhất của `model`, để kiểm tra bằng mắt rằng đó thật sự là nhiều từ
    dính nhau chứ không phải trùng hợp. Cột: token, pieces (các từ GT ghép thành), count (số lần gặp),
    example_uid (một trang có token đó, xem tiếp bằng show_word_fate)."""
    d = df if data is None else data
    pages = d[(d.model == model) & d.ok]
    if sample and len(pages) > sample:
        pages = pages.sample(sample, random_state=seed)
    cnt, where = Counter(), {}
    for r in pages.itertuples():
        for tok, pieces in word_fate(gt_text(r.category, r.sample_id), pred_text(r.prediction))["glued_examples"]:
            key = (tok, " + ".join(pieces))
            cnt[key] += 1
            where.setdefault(key, r.uid)
    return pd.DataFrame([{"token": t, "pieces": p, "count": c, "example_uid": where[(t, p)]}
                         for (t, p), c in cnt.most_common(k)])


def show_word_fate(uid, model, max_words=150, data=None):
    """Hiển thị dự đoán của `model` trên trang `uid`. Token dính chữ được
    <mark style='background:#fde3c8'>tô cam</mark>, token tách một từ GT được
    <mark style='background:#cce3fd'>tô xanh</mark>. Bên dưới là danh sách từ GT bị bỏ hoặc đọc sai, kèm bảng
    số lượng các nhóm của trang."""
    d = df if data is None else data
    r = d[(d.model == model) & (d.uid == uid) & d.ok].iloc[0]
    gt, pred = gt_text(r.category, r.sample_id), pred_text(r.prediction)
    f = word_fate(gt, pred)
    glued = {t for t, _ in f["glued_examples"]}
    split = {p for _, ps in f["split_examples"] for p in ps}
    words = E.normalize(pred, "lenient").split()
    html_words = []
    for w in words[:max_words]:
        if w in glued:
            html_words.append(f"<mark style='background:#fde3c8' title='glued'>{html.escape(w)}</mark>")
        elif w in split:
            html_words.append(f"<mark style='background:#cce3fd' title='split piece'>{html.escape(w)}</mark>")
        else:
            html_words.append(html.escape(w))
    left = Counter(E.normalize(gt, "lenient").split()) - Counter(words)
    for _, ps in f["glued_examples"]:
        left -= Counter(ps)
    counts = {k: f[k] for k in ("ref_words", "hyp_words", *WORD_FATE, "glued_tokens", "extra")}
    display(Markdown(f"#### {name(model)} · `{uid}`"))
    display(pd.DataFrame([counts]))
    display(HTML(
        f"<div style='font-size:12px;line-height:1.5'><b>prediction</b> (first {max_words} tokens): "
        f"{' '.join(html_words)}{' …' if len(words) > max_words else ''}<br><br>"
        f"<b>GT words not found</b> (dropped or misread, up to 60): "
        f"{html.escape(', '.join(list(left.elements())[:60]))}</div>"))


def verify_glue_hypothesis(model="paddleocr", table=None):
    """Kết luận ngắn cho câu hỏi: `model` đánh mất từ chủ yếu vì DÍNH LIỀN hay vì BỊ BỎ?

    So sánh glued_% và dropped_% của `model` với trung vị của các mô hình còn lại (từ word_fate_table).
    In ra các con số và nhận định, đồng thời trả về dict. Nhận định chỉ là gợi ý: hãy xác nhận bằng
    glued_examples() và show_word_fate()."""
    t = (table if table is not None else word_fate_table()).set_index("model")
    me, others = t.loc[model], t.drop(index=model)
    res = {"model": name(model)}
    for k in ("glued", "dropped", "misread", "split"):
        res[f"{k}_%"] = round(float(me[f"{k}_%"]), 2)
        res[f"{k}_%_others_median"] = round(float(others[f"{k}_%"].median()), 2)
    lost = 100 - me["matched_%"]
    res["lost_%"] = round(float(lost), 2)
    res["share_of_lost_glued"] = round(float(me["glued_%"] / max(lost, 1e-9)), 3)
    res["share_of_lost_dropped"] = round(float(me["dropped_%"] / max(lost, 1e-9)), 3)
    glue_high = me["glued_%"] >= max(2 * others["glued_%"].median(), 2.0)
    drop_high = me["dropped_%"] >= 1.5 * others["dropped_%"].median()
    res["verdict"] = (
        ("Many glued words: " if glue_high else "Glued words are NOT unusually frequent: ")
        + f"{me['glued_%']:.1f}% of GT words vs {others['glued_%'].median():.1f}% (median of the other models). "
        + ("Many dropped words: " if drop_high else "Dropped words are in the usual range: ")
        + f"{me['dropped_%']:.1f}% vs {others['dropped_%'].median():.1f}%. "
        + f"Of the {lost:.1f}% GT words not read as separate words, {100 * res['share_of_lost_glued']:.0f}% are glued, "
        + f"{100 * res['share_of_lost_dropped']:.0f}% dropped, the rest misread or split.")
    print(res["verdict"])
    return res
'''

GLUE_RUN = r'''
# Sanity check of the word-fate logic on a toy example (runs in milliseconds).
_t = word_fate("the cosmic shear power spectrum of the model", "thecosmic shear powerspectrum the mdoel")
assert (_t["matched"], _t["glued"], _t["glued_tokens"], _t["misread"], _t["dropped"]) == (2, 4, 2, 1, 1), _t
assert sum(_t[k] for k in WORD_FATE) == _t["ref_words"], _t
print("toy example OK:", {k: _t[k] for k in WORD_FATE}, _t["glued_examples"])

WF = word_fate_table()          # same ERROR_SAMPLE common pages for every model
display(WF.set_index("display").drop(columns="model").round(2))
WF.to_csv(OUT_DIR / "word_fate.csv", index=False)
plot_word_fate(WF, save="word_fate")
if "paddleocr" in set(df.model):
    GLUE = verify_glue_hypothesis("paddleocr", WF)
    ex = glued_examples("paddleocr", k=15)
    display(ex)
    if len(ex):
        show_word_fate(ex.example_uid.iloc[0], "paddleocr")
'''


def analysis_notebook(eval_src):
    cells = [
        md(INTRO),
        md("## 1. Cấu hình"), code(CONFIG),
        md("## 2. Ghi `oprb_eval.py` ra đĩa\nDùng lại đúng các hàm đọc GT, chuẩn hoá văn bản và tính điểm "
           "của pipeline, để số liệu khớp với báo cáo."),
        code("%%writefile /kaggle/working/oprb_eval.py\n" + eval_src),
        md("## 3. Môi trường, secrets và kết quả"), code(HELPERS), code(INSTALL), code(REPORT_PULL),
        md("## 4. Tải GT (và ảnh) của tập test"), code(DATA),
        md(SETUP_MD), code(SETUP),
        md(LOAD_MD), code(LOAD), code(LOAD_RUN),
        md(CHECK_MD), code(CHECK), code(CHECK_RUN),
        md(STATS_MD), code(STATS),
        md(PLOT_MD), code(PLOTS),
        md(PAGE_MD), code(PAGES),
        md(CASES_MD), code(CASES_CODE), code(CASES_RUN),
        md(GLUE_MD), code(GLUE_CODE), code(GLUE_RUN),
        md(DOSSIER_MD), code(DOSSIER), code(DOSSIER_RUN),
        md(COMPARE_MD), code(COMPARE), code(COMPARE_PLOTS),
        md(PAIR_MD), code(PAIR),
        md(EXPLORE_MD), code(EXPLORE),
        md("## 17. Nén output"), code(ZIP),
    ]
    return notebook(cells, "cpu")


def main():
    eval_src = (SRC / "oprb_eval.py").read_text()
    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(analysis_notebook(eval_src), ensure_ascii=False, indent=1))
    print("wrote", OUT_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()
