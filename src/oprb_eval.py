#!/usr/bin/env python3
"""
OPRB occluded-document OCR benchmark — lightweight OCR engines vs. VLMs (Kaggle-ready).

Sub-commands
------------
  install   install the dependencies of the selected models (pip / apt / separate Paddle venv)
  prepare   download + safely extract ONLY the OPRB *test* images (img/) and GT annotations (gt/)
  run       evaluate one or more models: multi-GPU sharding, resumable, hard time budget
  worker    (internal) evaluate one shard of one model in its own process
  list      print the model registry

Design notes
------------
* Zero-shot only: every model uses its public pretrained weights; nothing is trained on OPRB.
* The model only ever receives the occluded page image (+ a fixed prompt for VLMs).
  GT files are read *after* prediction, only to score it.
* Evaluation order is a seeded, stratified-proportional shuffle of the 9,000 test pages
  (stratified by region x occlusion type). Any prefix of the order is therefore a
  representative random subset.
* Fixed evaluation subset: every model is evaluated on the SAME first --subset pages of that
  order (default 2,500, i.e. ~1,667 text + ~833 nontext, seed 42). The list is written to
  <out>/subset.csv together with a SHA-1 of its uids, so all notebooks can be checked to use
  identical pages. A run cut short by the time budget is still an unbiased prefix, and the
  report compares all models on the pages that *every* model finished.
* Checkpointing: results are appended to JSONL files (one line per page, flushed + fsync'ed
  after every batch); <model>__checkpoint.json stores a settings fingerprint + progress, so a
  resumed run can never silently mix results produced with different settings. With
  --ckpt-sync kaggle the results are mirrored every N minutes to a private Kaggle Dataset
  '<user>/oprb-ckpt-<model>', so even a crashed/killed session loses at most N minutes of work;
  the next run pulls it back and only evaluates the missing pages.
* Devices: only the generative VLMs (Florence-2, GOT-OCR2, Qwen-VL) need a GPU. The OCR
  pipelines (Tesseract, EasyOCR, docTR, PaddleOCR) run on CPU workers (one process per core),
  so they consume no Kaggle GPU quota.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

# --------------------------------------------------------------------------------------
# Constants & registry
# --------------------------------------------------------------------------------------
REPO_ID = "kpurkayastha/OPRB"
CATEGORIES = ("text", "nontext")
EXPECTED_COUNTS = {"text": 6000, "nontext": 3000}
SUBSET_SIZE = 2500  # fixed, stratified evaluation subset shared by all models (0 = all 9,000 pages)
IMG_SUFFIXES = (".jpg", ".jpeg", ".png")
SCRIPT = Path(__file__).resolve()
ON_KAGGLE = Path("/kaggle/working").exists()
DEFAULT_DATA_ROOT = Path("/kaggle/temp/oprb_data") if ON_KAGGLE else Path("oprb_data")
DEFAULT_OUT = Path("/kaggle/working/oprb_results") if ON_KAGGLE else Path("oprb_results")
PADDLE_VENV = Path("/kaggle/temp/venv_paddle") if ON_KAGGLE else Path(".venv_paddle")

OCR_PROMPT = (
    "Transcribe all text visible on this document page in natural reading order. "
    "Return only the transcription, without introductory text or explanations. "
    "Do not describe the page, and do not invent text that you cannot read."
)

# family: OCR = detector+recognizer pipeline, VLM = generative vision-language model
# device: default device. "gpu" models get one worker per visible GPU; "cpu" models get one
#         single-threaded worker per CPU core. Only the autoregressive VLMs require a GPU.
MODELS = {
    "tesseract": dict(
        family="OCR", display="Tesseract (LSTM)", device="cpu", batch_size=1,
        params_m=None, resolution="native page",
        note="Classical engine with its own page-layout analysis; LSTM line recognizer (eng).",
    ),
    "easyocr": dict(
        family="OCR", display="EasyOCR (CRAFT+CRNN)", device="cpu", batch_size=1,
        params_m=None, resolution="canvas 2560 px",
        note="CRAFT text detector + CRNN (ResNet+BiLSTM+CTC) recognizer.",
    ),
    "doctr": dict(
        family="OCR", display="docTR (DBNet-R50+CRNN)", device="cpu", batch_size=2,
        params_m=None, resolution="1024x1024 det",
        note="Mindee docTR: db_resnet50 detector + crnn_vgg16_bn recognizer; rotated boxes "
             "(assume_straight_pages=False) since rev 2.",
    ),
    "paddleocr": dict(
        family="OCR", display="PP-OCRv5 mobile", device="cpu", batch_size=1,
        params_m=None, resolution="native page",
        note="PaddleOCR 3.x PP-OCRv5 mobile detector + English recognizer en_PP-OCRv5_mobile_rec "
             "(the model PaddleOCR picks for lang='en'; rev 1 used the Chinese-centric PP-OCRv5_mobile_rec).",
        python="paddle",
    ),
    "florence2": dict(
        family="VLM", display="Florence-2-base", device="gpu", requires_gpu=True, batch_size=8,
        hf_id="florence-community/Florence-2-base", fallback_hf_id="microsoft/Florence-2-base",
        params_m=230, resolution="768x768", max_new_tokens=1024,
        note="DaViT encoder + BART-style decoder, '<OCR>' task prompt; 1024-token decoder limit.",
    ),
    "got_ocr2": dict(
        family="VLM", display="GOT-OCR 2.0", device="gpu", requires_gpu=True, batch_size=8,
        hf_id="stepfun-ai/GOT-OCR-2.0-hf",
        params_m=580, resolution="1024x1024", max_new_tokens=4096,
        note="End-to-end OCR-2.0 model: SAM-style ViT encoder + Qwen-0.5B decoder.",
    ),
    "qwen2_5_vl_3b": dict(
        family="VLM", display="Qwen2.5-VL-3B (NF4)", device="gpu", requires_gpu=True, batch_size=4,
        hf_id="Qwen/Qwen2.5-VL-3B-Instruct", quant="4bit",
        params_m=3750, resolution="<=1280x28x28 px", max_new_tokens=2048,
        pixel_unit=28,
        note="General instruction-tuned VLM (dynamic-resolution ViT + Qwen2.5 LLM), 4-bit NF4.",
    ),
    # Same checkpoint without quantisation: the released BF16 weights are cast to FP16 (the T4 has no
    # native BF16). The cast is exact for every weight within FP16 range. This variant measures the cost of NF4.
    "qwen2_5_vl_3b_fp16": dict(
        family="VLM", display="Qwen2.5-VL-3B (FP16)", device="gpu", requires_gpu=True, batch_size=4,
        hf_id="Qwen/Qwen2.5-VL-3B-Instruct", quant="none",
        params_m=3750, resolution="<=1280x28x28 px", max_new_tokens=2048,
        pixel_unit=28,
        note="Same Qwen2.5-VL-3B checkpoint, unquantised 16-bit weights (released BF16 cast to FP16 for the T4).",
    ),
    # Optional extra (not in the default list): newer, smaller Qwen VLM.
    "qwen3_vl_2b": dict(
        family="VLM", display="Qwen3-VL-2B (NF4)", device="gpu", requires_gpu=True, batch_size=4,
        hf_id="Qwen/Qwen3-VL-2B-Instruct", quant="4bit",
        params_m=2130, resolution="<=1280x32x32 px", max_new_tokens=2048,
        pixel_unit=32,
        note="Qwen3-VL 2B instruct, 4-bit NF4.",
    ),
}
# Revision of a model's pipeline settings. A higher revision means the predictions themselves changed, so
# results of an older revision are archived (not mixed) when a run resumes, and every loader keeps only the
# newest revision of each model. rev 2 (after a review of the first runs):
#   doctr     : assume_straight_pages=False (OPRB pages are skewed by ~2.6 deg) + skew-aware reading order
#   paddleocr : English recognizer en_PP-OCRv5_mobile_rec instead of the Chinese-centric PP-OCRv5_mobile_rec
#               (which drops spaces between English words) + skew-aware reading order
# Models not listed are at rev 1 and their settings fingerprint is unchanged.
MODEL_REV = {"doctr": 2, "paddleocr": 2}

DEFAULT_MODELS = ["tesseract", "easyocr", "doctr", "paddleocr", "florence2", "got_ocr2", "qwen2_5_vl_3b",
                  "qwen2_5_vl_3b_fp16"]


def log(*args):
    print(time.strftime("[%H:%M:%S]"), *args, flush=True)


# --------------------------------------------------------------------------------------
# Installation
# --------------------------------------------------------------------------------------
def _sh(cmd, check=True):
    log("$", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)))
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=check)


def pip_install(*pkgs, python=None, extra=(), check=True):
    python = python or sys.executable
    return _sh([str(python), "-m", "pip", "install", "-q", *extra, *pkgs], check=check)


def setup_paddle_venv(gpu=False):
    """PaddlePaddle gets its own venv so its CUDA/cuDNN wheels never clash with PyTorch."""
    py = PADDLE_VENV / "bin" / "python"
    if not py.exists():
        r = _sh([sys.executable, "-m", "venv", str(PADDLE_VENV)], check=False)
        if r.returncode != 0 or not py.exists():
            pip_install("virtualenv")
            _sh([sys.executable, "-m", "virtualenv", str(PADDLE_VENV)])
    pip_install("--upgrade", "pip", python=py)
    installed = False
    if gpu:
        for ver in ("3.2.0", "3.1.1", "3.1.0", "3.0.0"):
            r = pip_install(f"paddlepaddle-gpu=={ver}", python=py,
                            extra=("-i", "https://www.paddlepaddle.org.cn/packages/stable/cu126/"), check=False)
            if r.returncode == 0:
                installed = True
                break
        if not installed:
            log("WARNING: GPU PaddlePaddle wheel not installed -> falling back to CPU paddlepaddle")
    if not installed:  # CPU wheel from PyPI (default: PP-OCRv5 mobile is built for CPU inference)
        for ver in ("3.2.0", "3.1.1", "3.0.0"):
            if pip_install(f"paddlepaddle=={ver}", python=py, check=False).returncode == 0:
                installed = True
                break
        if not installed:
            pip_install("paddlepaddle>=3.0", python=py)
    pip_install("paddleocr>=3.0,<4", "rapidfuzz>=3", "tqdm", "pillow", "numpy", python=py)
    _sh([str(py), "-c", "import paddle, paddleocr; print('paddle', paddle.__version__, "
         "'cuda:', paddle.device.is_compiled_with_cuda()); print('paddleocr', paddleocr.__version__)"],
        check=False)


def cmd_install(a):
    models = parse_models(a.models)
    pip_install("rapidfuzz>=3", "huggingface_hub>=0.30", "pandas", "tqdm", "pillow", "matplotlib")
    hf_needed = False
    for m in models:
        if m == "tesseract":
            prefix = "" if os.geteuid() == 0 else "sudo "
            _sh(f"{prefix}apt-get update -qq && {prefix}apt-get install -y -qq tesseract-ocr tesseract-ocr-eng",
                check=False)
            pip_install("pytesseract")
        elif m == "easyocr":
            pip_install("easyocr")
        elif m == "doctr":
            pip_install("python-doctr[torch]")
        elif m == "paddleocr":
            setup_paddle_venv(gpu=a.paddle_gpu)
        elif MODELS[m]["family"] == "VLM":
            hf_needed = True
    if hf_needed:
        pkgs = ["transformers>=4.57,<5", "accelerate>=1.0"]
        if any(MODELS[m].get("quant") == "4bit" for m in models):
            pkgs.append("bitsandbytes>=0.45")
        pip_install(*pkgs)
    log("install done:", ", ".join(models))


# --------------------------------------------------------------------------------------
# Data: download / extract / manifest
# --------------------------------------------------------------------------------------
def _extract_flat(archive_path, destination: Path, suffixes) -> int:
    """Copy only regular files with an allowed suffix, flattening paths (no traversal)."""
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    with tarfile.open(archive_path, mode="r:gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.lower().endswith(suffixes):
                continue
            name = Path(member.name).name
            if name.startswith("._"):  # macOS resource forks
                continue
            target = destination / name
            if not target.exists():
                stream = archive.extractfile(member)
                if stream is None:
                    continue
                with stream, open(target, "wb") as out:
                    shutil.copyfileobj(stream, out)
            count += 1
    return count


def prepare_data(data_root: Path, kinds=("img", "gt"), categories=CATEGORIES):
    from huggingface_hub import hf_hub_download

    data_root = Path(data_root)
    for cat in categories:
        for kind in kinds:
            suffixes = IMG_SUFFIXES if kind == "img" else (".txt",)
            target = data_root / cat / kind
            have = sum(1 for p in target.iterdir() if p.suffix.lower() in suffixes) if target.exists() else 0
            if have >= EXPECTED_COUNTS[cat]:
                log(f"reuse {cat}/{kind}: {have:,} files")
                continue
            log(f"downloading test/{cat}/{kind}.tar.gz ...")
            cache = data_root / "_download"
            path = hf_hub_download(repo_id=REPO_ID, repo_type="dataset",
                                   filename=f"test/{cat}/{kind}.tar.gz", cache_dir=str(cache))
            n = _extract_flat(path, target, suffixes)
            log(f"  {cat}/{kind}: {n:,} files -> {target}")
            shutil.rmtree(cache, ignore_errors=True)  # free disk: keep only extracted files


def cmd_prepare(a):
    kinds = tuple(k.strip() for k in a.kinds.split(",") if k.strip())
    prepare_data(Path(a.data_root), kinds=kinds)


_DENSITY = re.compile(r"\d+p\d+pct")


def parse_meta(stem: str):
    # OPRB file names: {OcclusionType}__{density}__{batchId}.tar_{arXivId}.gz_{paper}_{page}_ori
    # Sim and Through_Stamp have no density level ({OcclusionType}__{batchId}...), and some paper names
    # contain "__" themselves, so only a token like 0p5pct counts as a density.
    parts = stem.split("__", 2)
    dens = parts[1] if len(parts) > 2 and _DENSITY.fullmatch(parts[1]) else "n/a"
    return {"occlusion_type": parts[0] if len(parts) > 1 else "unknown", "occlusion_density": dens}


def image_path(data_root, category, sample_id):
    base = Path(data_root) / category / "img"
    for suf in IMG_SUFFIXES:
        p = base / f"{sample_id}{suf}"
        if p.exists():
            return p
    return base / f"{sample_id}.jpg"


def gt_path(data_root, category, sample_id):
    return Path(data_root) / category / "gt" / f"{sample_id}.txt"


MANIFEST_FIELDS = ["order", "uid", "category", "sample_id", "occlusion_type", "occlusion_density"]


def build_manifest(data_root: Path, seed: int):
    rows = []
    for cat in CATEGORIES:
        img_dir, gt_dir = Path(data_root) / cat / "img", Path(data_root) / cat / "gt"
        if not img_dir.exists() or not gt_dir.exists():
            log(f"WARNING: missing {img_dir} or {gt_dir}; category '{cat}' skipped")
            continue
        imgs = {p.stem for p in img_dir.iterdir() if p.suffix.lower() in IMG_SUFFIXES}
        gts = {p.stem for p in gt_dir.iterdir() if p.suffix == ".txt"}
        common = sorted(imgs & gts)
        log(f"{cat}: images={len(imgs):,} gt={len(gts):,} paired={len(common):,}")
        for stem in common:
            rows.append({"uid": f"{cat}/{stem}", "category": cat, "sample_id": stem, **parse_meta(stem)})
    if not rows:
        raise RuntimeError("No (image, gt) pairs found — run `prepare` first.")
    # Stratified-proportional interleaving: every prefix keeps the stratum proportions.
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["category"], r["occlusion_type"])].append(r)
    keyed = []
    for key in sorted(groups):
        g = groups[key]
        rng.shuffle(g)
        for i, r in enumerate(g):
            keyed.append(((i + rng.random()) / len(g), r["uid"], r))
    keyed.sort(key=lambda t: (t[0], t[1]))
    out = []
    for i, (_, _, r) in enumerate(keyed):
        out.append({"order": i, **r})
    return out


def write_manifest(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)


def read_manifest(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["order"] = int(r["order"])
    rows.sort(key=lambda r: r["order"])
    return rows


def ensure_manifest(data_root: Path, out: Path, seed: int):
    path = out / "manifest.csv"
    if path.exists():
        rows = read_manifest(path)
        missing = [r for r in rows[:50] if not image_path(data_root, r["category"], r["sample_id"]).exists()]
        if not missing:
            log(f"using existing manifest ({len(rows):,} pages): {path}")
            return rows
        log("existing manifest does not match local data -> rebuilding")
    rows = build_manifest(data_root, seed)
    write_manifest(rows, path)
    log(f"manifest written: {path} ({len(rows):,} pages)")
    return rows


def fixed_subset(manifest, subset=SUBSET_SIZE):
    """The fixed evaluation subset: the first `subset` pages of the seeded stratified order."""
    rows = sorted(manifest, key=lambda r: r["order"])
    return rows[:subset] if subset and subset > 0 else rows


def subset_signature(rows):
    return hashlib.sha1("\n".join(sorted(r["uid"] for r in rows)).encode()).hexdigest()[:12]


def write_subset(rows, out: Path):
    """<out>/subset.csv (same columns as manifest.csv) + subset.json (size, composition, SHA-1)."""
    write_manifest(rows, out / "subset.csv")
    info = {"n_pages": len(rows), "sha1": subset_signature(rows),
            "by_region": dict(Counter(r["category"] for r in rows)),
            "by_occlusion_type": dict(Counter(r["occlusion_type"] for r in rows))}
    (out / "subset.json").write_text(json.dumps(info, indent=2))
    return info


def select_samples(manifest, max_per_category=None, limit=None, subset=SUBSET_SIZE):
    manifest = fixed_subset(manifest, subset)
    if max_per_category is None and limit is None:
        return list(manifest)
    taken, out = Counter(), []
    for r in manifest:
        if max_per_category is not None and taken[r["category"]] >= max_per_category:
            continue
        taken[r["category"]] += 1
        out.append(r)
        if limit is not None and len(out) >= limit:
            break
    return out


def save_image_stats(data_root: Path, manifest, out: Path, n=300):
    path = out / "image_stats.json"
    if path.exists():
        return
    try:
        from PIL import Image
        stats = []
        for r in manifest[:n]:
            p = image_path(data_root, r["category"], r["sample_id"])
            with Image.open(p) as im:
                stats.append({"category": r["category"], "w": im.size[0], "h": im.size[1],
                              "kb": p.stat().st_size / 1024})
        path.write_text(json.dumps(stats))
    except Exception as e:  # stats are a nice-to-have
        log("image stats skipped:", repr(e))


# --------------------------------------------------------------------------------------
# Ground truth & metrics (shared with oprb_report.py)
# --------------------------------------------------------------------------------------
GT_FIELDS = 10  # token, x0, y0, x1, y1, R, G, B, font, label (DocBank format; checked on the OPRB test GT)


# DocBank layout placeholders (##LTLine## = a drawn line, ##LTFigure## = a figure). They are NOT text: no OCR/VLM
# can output them, yet they make up ~42% of the GT tokens of the nontext pages (1.5% of the text pages).
_PLACEHOLDER = re.compile(r"^##LT\w*##$")


def is_placeholder(token):
    return bool(_PLACEHOLDER.match(token))


def read_gt_rows(path):
    """(token, semantic label) per GT row. Rows with fewer than GT_FIELDS tab-separated fields and DocBank layout
    placeholders (##LTLine##, ##LTFigure##) are skipped."""
    rows = []
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            fields = line.rstrip("\r\n").split("\t")
            tok = fields[0].strip()
            if len(fields) >= GT_FIELDS and tok and not is_placeholder(tok):
                rows.append((tok, fields[GT_FIELDS - 1].strip()))
    return rows


def read_gt_tokens(path):
    return [t for t, _ in read_gt_rows(path)]


_WS = re.compile(r"\s+")
_NON_WORD = re.compile(r"[^\w\s]|_")


def normalize(text, mode="strict"):
    """strict  = NFKC + casefold + whitespace collapse (same as the reference notebook)
       lenient = strict + punctuation/symbols removed (forgives LaTeX/markdown/punctuation noise)"""
    t = unicodedata.normalize("NFKC", text if isinstance(text, str) else "").casefold()
    if mode == "lenient":
        t = _NON_WORD.sub(" ", t)
    return _WS.sub(" ", t).strip()


def page_metrics(gt_text, pred_text):
    from rapidfuzz.distance import Levenshtein

    out = {}
    for mode, suf in (("strict", ""), ("lenient", "_len")):
        ref, hyp = normalize(gt_text, mode), normalize(pred_text, mode)
        rw, hw = ref.split(), hyp.split()
        ce = Levenshtein.distance(ref, hyp)
        we = Levenshtein.distance(rw, hw)
        matched = sum((Counter(rw) & Counter(hw)).values())
        p = matched / len(hw) if hw else (1.0 if not rw else 0.0)
        r = matched / len(rw) if rw else (1.0 if not hw else 0.0)
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        out.update({
            f"cer{suf}": ce / max(len(ref), 1), f"wer{suf}": we / max(len(rw), 1),
            f"precision{suf}": p, f"recall{suf}": r, f"f1{suf}": f1,
            f"char_edits{suf}": ce, f"ref_chars{suf}": len(ref),
            f"word_edits{suf}": we, f"ref_words{suf}": len(rw), f"hyp_words{suf}": len(hw),
            f"matched_words{suf}": matched,
        })
    return out


# --------------------------------------------------------------------------------------
# Reading order for detector+recognizer outputs (shared by EasyOCR / docTR / PaddleOCR)
# --------------------------------------------------------------------------------------
def _as_poly(item):
    """(x0, y0, x1, y1, text) or (points, text) -> ([(x, y), ...], text)."""
    if len(item) == 5:
        x0, y0, x1, y1, t = item
        x0, y0, x1, y1 = float(x0), float(y0), float(x1), float(y1)
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], str(t).strip()
    pts, t = item
    pts = [(float(p[0]), float(p[1])) for p in pts]
    if len(pts) == 2:
        (x0, y0), (x1, y1) = pts
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return pts, str(t).strip()


def page_skew(polys, max_deg=15.0):
    """Dominant text-line angle (degrees, +ve = clockwise in image coordinates) from the long edge of every
    elongated box. Axis-aligned boxes give 0, so engines that only return straight boxes are left unchanged."""
    import math
    angs = []
    for pts in polys:
        if len(pts) < 4:
            continue
        edges = [(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
        a, b = max(edges, key=lambda e: math.dist(*e))
        long_, short = math.dist(a, b), min(math.dist(*e) for e in edges)
        if long_ < 2.5 * max(short, 1.0):
            continue  # too square: the direction of the text line is ambiguous
        ang = (math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) + 90.0) % 180.0 - 90.0
        if abs(ang) <= max_deg:
            angs.append(ang)
    if len(angs) < 5:
        return 0.0
    angs.sort()
    return angs[len(angs) // 2]


def reading_order(items, page_w, return_skew=False):
    """items: list of (x0, y0, x1, y1, text) boxes or (points, text) polygons in pixels -> page text.

    0) deskew: polygons are rotated by minus the page's dominant text angle (page_skew) around the page's
       vertical centre line, so a skewed line no longer has an inflated axis-aligned box (which used to merge
       the two columns into one line); straight boxes give angle 0 and the old behaviour;
    1) merge boxes on the same visual line when the horizontal gap is small (< 1.5 x height),
       so a 1-column line split into several segments becomes one full-width fragment;
    2) fragments crossing the page centre are 'full width' and act as band separators;
    3) inside a band, left-column fragments are emitted top-down before right-column ones.
    This approximates DocBank's column-major token order for 1- and 2-column papers."""
    import math
    polys = [_as_poly(it) for it in items]
    polys = [(p, t) for p, t in polys if t]
    if not polys:
        return ("", 0.0) if return_skew else ""
    skew = page_skew([p for p, _ in polys])
    if abs(skew) >= 0.1:
        c, s_ = math.cos(math.radians(-skew)), math.sin(math.radians(-skew))
        cx = page_w / 2.0
        cy = sum(y for p, _ in polys for _, y in p) / sum(len(p) for p, _ in polys)
        polys = [([(cx + (x - cx) * c - (y - cy) * s_, cy + (x - cx) * s_ + (y - cy) * c) for x, y in p], t)
                 for p, t in polys]
    items = [(min(x for x, _ in p), min(y for _, y in p), max(x for x, _ in p), max(y for _, y in p), t)
             for p, t in polys]
    items.sort(key=lambda b: (b[0], b[1]))
    frags = []  # each: [x0, y0, x1, y1, [texts]]
    for x0, y0, x1, y1, t in items:
        h = max(y1 - y0, 1.0)
        best = None
        for f in frags:
            fh = max(f[3] - f[1], 1.0)
            overlap = min(y1, f[3]) - max(y0, f[1])
            gap = x0 - f[2]
            if overlap > 0.5 * min(h, fh) and -0.5 * h <= gap <= 1.5 * max(h, fh):
                if best is None or gap < best[0]:
                    best = (gap, f)
        if best is None:
            frags.append([x0, y0, x1, y1, [t]])
        else:
            f = best[1]
            f[0], f[1], f[2], f[3] = min(f[0], x0), min(f[1], y0), max(f[2], x1), max(f[3], y1)
            f[4].append(t)
    mid, margin = page_w / 2.0, 0.03 * page_w
    frags.sort(key=lambda f: ((f[1] + f[3]) / 2, f[0]))
    lines, band = [], []

    def flush():
        left = [f for f in band if (f[0] + f[2]) / 2 < mid]
        right = [f for f in band if (f[0] + f[2]) / 2 >= mid]
        for col in (left, right):
            col.sort(key=lambda f: ((f[1] + f[3]) / 2, f[0]))
            lines.extend(" ".join(f[4]) for f in col)
        band.clear()

    for f in frags:
        if f[0] < mid - margin and f[2] > mid + margin:
            flush()
            lines.append(" ".join(f[4]))
        else:
            band.append(f)
    flush()
    text = "\n".join(lines)
    return (text, round(skew, 2)) if return_skew else text


def boxes_record(items):
    """Compact copy of the recognised boxes for the result file ([[x, y, ...] ints, text]), so the reading
    order can be recomputed later without re-running the model."""
    out = []
    for it in items:
        pts, t = _as_poly(it)
        out.append([[int(round(v)) for xy in pts for v in xy], t])
    return out


# --------------------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------------------
def _dir_size_mb(paths):
    total = 0
    for p in paths:
        p = Path(p).expanduser()
        if p.is_file():
            total += p.stat().st_size
        elif p.is_dir():
            total += sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())
    return round(total / 2**20, 1)


def _hf_weights_mb(repo_id):
    try:
        from huggingface_hub import scan_cache_dir
        for repo in scan_cache_dir().repos:
            if repo.repo_id == repo_id and repo.repo_type == "model":
                return round(sum(f.size_on_disk for rev in repo.revisions for f in rev.files
                                 if f.file_name.endswith((".safetensors", ".bin", ".pt", ".pth")))
                             / 2**20, 1)
    except Exception:
        pass
    return None


def _is_oom(exc):
    s = repr(exc).lower()
    return "out of memory" in s or "outofmemory" in s or "cuda error: out of memory" in s


class Backend:
    batch_size = 1

    def predict(self, paths):  # -> list[dict(text=..., **extra)]
        raise NotImplementedError

    def info(self):
        return {}

    def sync(self):
        pass

    def free(self):
        pass


class TorchMixin:
    def sync(self):
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def free(self):
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def gpu_info(self):
        import torch
        if not torch.cuda.is_available():
            return {"device": f"cpu ({torch.get_num_threads()} thread/worker)", "torch": torch.__version__}
        return {"device": torch.cuda.get_device_name(0),
                "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "torch": torch.__version__}


# ---------------- OCR engines ----------------
class TesseractBackend(Backend):
    def __init__(self, a):
        import pytesseract
        self.pt = pytesseract
        self.config = f"--oem 1 --psm {a.tess_psm}"

    def predict(self, paths):
        from PIL import Image
        out = []
        for p in paths:
            with Image.open(p) as im:
                img = im.convert("RGB")
            out.append({"text": self.pt.image_to_string(img, lang="eng", config=self.config)})
        return out

    def info(self):
        tessdata = list(Path("/usr/share/tesseract-ocr").rglob("eng.traineddata"))
        return {"engine_version": str(self.pt.get_tesseract_version()), "weights_mb": _dir_size_mb(tessdata),
                "device": "cpu (1 thread / worker)", "config": self.config}


class EasyOCRBackend(TorchMixin, Backend):
    def __init__(self, a):
        import easyocr
        import torch
        self.reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)

    def predict(self, paths):
        import numpy as np
        from PIL import Image
        out = []
        for p in paths:
            with Image.open(p) as im:
                img = np.array(im.convert("RGB"))
            res = self.reader.readtext(img, detail=1, paragraph=False)
            items = []
            for bbox, text, _conf in res:
                xs, ys = [pt[0] for pt in bbox], [pt[1] for pt in bbox]
                items.append((min(xs), min(ys), max(xs), max(ys), text))
            out.append({"text": reading_order(items, img.shape[1]), "n_boxes": len(items)})
        return out

    def info(self):
        import easyocr
        n = sum(p.numel() for m in (self.reader.detector, self.reader.recognizer) for p in m.parameters())
        return {**self.gpu_info(), "engine_version": easyocr.__version__, "params_m": round(n / 1e6, 1),
                "weights_mb": _dir_size_mb(["~/.EasyOCR/model"])}


class DocTRBackend(TorchMixin, Backend):
    def __init__(self, a):
        os.environ.setdefault("USE_TORCH", "1")
        import torch
        from doctr.models import ocr_predictor
        # OPRB pages are skewed (median ~2.6 deg): predict rotated boxes and crop each word along its own angle.
        # straighten_pages stays False, so every polygon is in the coordinates of the original image.
        self.model = ocr_predictor(det_arch=a.doctr_det, reco_arch=a.doctr_reco, pretrained=True,
                                   assume_straight_pages=False)
        if torch.cuda.is_available():
            self.model = self.model.cuda()
        self.model.eval()
        self.batch_size = a.batch_size or MODELS["doctr"]["batch_size"]
        self.archs = f"{a.doctr_det}+{a.doctr_reco}"

    def predict(self, paths):
        import numpy as np
        import torch
        from PIL import Image
        imgs = []
        for p in paths:
            with Image.open(p) as im:
                imgs.append(np.array(im.convert("RGB")))
        with torch.inference_mode():
            result = self.model(imgs)
        out = []
        for page in result.pages:
            h, w = page.dimensions
            items = []
            for block in page.blocks:
                for line in block.lines:
                    pts = np.asarray(line.geometry, dtype=float).reshape(-1, 2)  # (2, 2) straight or (4, 2) rotated
                    items.append(([(x * w, y * h) for x, y in pts], " ".join(wd.value for wd in line.words)))
            text, skew = reading_order(items, w, return_skew=True)
            out.append({"text": text, "n_boxes": len(items), "skew_deg": skew, "boxes": boxes_record(items)})
        return out

    def info(self):
        import doctr
        n = sum(p.numel() for p in self.model.parameters())
        return {**self.gpu_info(), "engine_version": doctr.__version__, "archs": self.archs,
                "params_m": round(n / 1e6, 1), "weights_mb": _dir_size_mb(["~/.cache/doctr/models"])}


class PaddleBackend(Backend):
    def __init__(self, a):
        import paddle
        from paddleocr import PaddleOCR
        self.paddle, self.PaddleOCR = paddle, PaddleOCR
        use_gpu = (a.device == "gpu" and paddle.device.is_compiled_with_cuda()
                   and paddle.device.cuda.device_count() > 0)
        self.dev = "gpu:0" if use_gpu else "cpu"
        v = a.paddle_variant
        # English recognizer (what PaddleOCR itself selects for lang="en"); it only exists as a mobile model
        self.names = (f"PP-OCRv5_{v}_det", "en_PP-OCRv5_mobile_rec")
        self.cpu_threads = a.cpu_threads or 1
        self.mkldnn = a.paddle_mkldnn != "off"
        self._build()

    def _build(self):
        kw = dict(text_detection_model_name=self.names[0], text_recognition_model_name=self.names[1],
                  use_doc_orientation_classify=False, use_doc_unwarping=False,
                  use_textline_orientation=False, device=self.dev)
        if self.dev == "cpu":
            kw.update(enable_mkldnn=self.mkldnn, cpu_threads=self.cpu_threads)
        try:
            self.ocr = self.PaddleOCR(**kw)
        except TypeError:  # older/newer PaddleOCR without these keyword arguments
            for k in ("enable_mkldnn", "cpu_threads"):
                kw.pop(k, None)
            self.ocr = self.PaddleOCR(**kw)

    @staticmethod
    def _fields(r):
        try:
            texts = r["rec_texts"]
            boxes = r["rec_boxes"] if "rec_boxes" in r else None
            polys = r["rec_polys"] if "rec_polys" in r else None
        except Exception:
            d = r.json if hasattr(r, "json") else dict(r)
            d = d.get("res", d)
            texts, boxes, polys = d.get("rec_texts", []), d.get("rec_boxes"), d.get("rec_polys")
        out = []
        for i, t in enumerate(texts):
            if polys is not None and len(polys) > i:  # rotated quadrilateral of the text line
                out.append(([(float(p[0]), float(p[1])) for p in polys[i]], t))
            else:
                x0, y0, x1, y1 = [float(v) for v in boxes[i][:4]]
                out.append((x0, y0, x1, y1, t))
        return out

    def predict(self, paths):
        from PIL import Image
        out = []
        for p in paths:
            with Image.open(p) as im:
                w = im.size[0]
            try:
                res = list(self.ocr.predict(str(p)))
            except Exception as e:
                # some Paddle 3.x CPU builds fail inside oneDNN (MKLDNN) kernels -> rebuild without it once
                if self.dev != "cpu" or not self.mkldnn:
                    raise
                log(f"PaddleOCR failed with oneDNN enabled ({type(e).__name__}); retrying with enable_mkldnn=False")
                self.mkldnn = False
                self._build()
                res = list(self.ocr.predict(str(p)))
            items = self._fields(res[0]) if res else []
            text, skew = reading_order(items, w, return_skew=True)
            out.append({"text": text, "n_boxes": len(items), "skew_deg": skew, "boxes": boxes_record(items)})
        return out

    def sync(self):
        if self.dev.startswith("gpu"):
            try:
                self.paddle.device.synchronize()
            except Exception:
                pass

    def info(self):
        import paddleocr
        d = {"engine_version": f"paddle {self.paddle.__version__}, paddleocr {paddleocr.__version__}",
             "device": self.dev, "models": "+".join(self.names), "mkldnn": self.mkldnn,
             "cpu_threads": self.cpu_threads if self.dev == "cpu" else None}
        dirs = [Path("~/.paddlex/official_models").expanduser() / n for n in self.names]
        hf = Path("~/.cache/huggingface/hub").expanduser()
        dirs += [hf / f"models--PaddlePaddle--{n}" for n in self.names]
        d["weights_mb"] = _dir_size_mb(dirs)
        if self.dev.startswith("gpu"):
            try:
                d["peak_gpu_mem_gb"] = round(self.paddle.device.cuda.max_memory_allocated() / 2**30, 2)
                d["device"] = self.paddle.device.cuda.get_device_name()
            except Exception:
                pass
        return d


# ---------------- VLMs ----------------
def _load_images(paths):
    from PIL import Image
    imgs = []
    for p in paths:
        with Image.open(p) as im:
            imgs.append(im.convert("RGB"))
    return imgs


def _count_new_tokens(new_ids, pad_id, eos_ids):
    import torch
    mask = torch.ones_like(new_ids, dtype=torch.bool)
    for t in {pad_id, *eos_ids} - {None}:
        mask &= new_ids != t
    return mask.sum(-1).tolist()


# Greedy decoding sometimes falls into a loop (the same table row / formula emitted until the token
# limit). In a batch every page then waits for that page, so one looping page costs max_new_tokens
# decoding steps for the whole batch. LOOP_STOP stops ONLY the looping sequence, as soon as its last
# max(span, repeats*p) generated tokens are periodic with a period p <= period. Pages that do not loop
# are decoded exactly as before. The parameters are part of the checkpoint fingerprint.
LOOP_STOP = dict(period=100, span=128, repeats=3, every=16)


def _loop_stopper(prompt_len, finished_ids):
    """-> (StoppingCriteriaList, criterion); criterion.fired[i] is True if sequence i was stopped as a loop."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList
    cfg = LOOP_STOP
    finished_ids = [t for t in finished_ids if t is not None]

    class LoopStop(StoppingCriteria):
        fired = None

        def __call__(self, input_ids, scores, **kwargs):
            gen = input_ids[:, prompt_len:]
            n = gen.shape[1]
            done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
            if self.fired is None:
                self.fired = torch.zeros_like(done)
            if n < cfg["span"] or n % cfg["every"]:
                return done
            for p in range(1, cfg["period"] + 1):
                span = max(cfg["span"], cfg["repeats"] * p)
                if span > n:
                    break
                tail = gen[:, -span:]
                done |= (tail[:, p:] == tail[:, :-p]).all(dim=1)
            already = torch.zeros_like(done)  # sequences that ended normally are only padded afterwards
            for t in finished_ids:
                already |= gen[:, -1] == t
            self.fired |= done & ~already
            return done

    crit = LoopStop()
    return StoppingCriteriaList([crit]), crit


def _fired(crit, n):
    return [False] * n if crit is None or crit.fired is None else crit.fired.tolist()


class Florence2Backend(TorchMixin, Backend):
    def __init__(self, a):
        import torch
        from transformers import AutoProcessor
        spec = MODELS["florence2"]
        self.dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.dev != "cpu" else torch.float32
        self.max_new = min(a.max_new_tokens or spec["max_new_tokens"], 1024)
        self.batch_size = a.batch_size or spec["batch_size"]
        try:
            from transformers import Florence2ForConditionalGeneration
            self.model_id = spec["hf_id"]
            self.model = Florence2ForConditionalGeneration.from_pretrained(
                self.model_id, torch_dtype=self.dtype).to(self.dev).eval()
            self.processor = AutoProcessor.from_pretrained(self.model_id)
        except Exception as e:  # class or checkpoint unavailable -> original remote-code checkpoint
            log(f"native Florence-2 unavailable ({type(e).__name__}: {str(e)[:200]}); using remote code")
            from unittest.mock import patch
            from transformers import AutoModelForCausalLM
            from transformers.dynamic_module_utils import get_imports

            def _no_flash(filename):
                imps = get_imports(filename)
                return [i for i in imps if i != "flash_attn"]

            self.model_id = spec["fallback_hf_id"]
            with patch("transformers.dynamic_module_utils.get_imports", _no_flash):
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_id, torch_dtype=self.dtype, trust_remote_code=True,
                    attn_implementation="eager").to(self.dev).eval()
            self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        tok = self.processor.tokenizer
        self.pad_id, self.eos = tok.pad_token_id, [tok.eos_token_id, tok.bos_token_id]

    def predict(self, paths):
        import torch
        imgs = _load_images(paths)
        inputs = self.processor(text=["<OCR>"] * len(imgs), images=imgs, return_tensors="pt")
        inputs = {k: (v.to(self.dev, self.dtype) if torch.is_floating_point(v) else v.to(self.dev))
                  for k, v in inputs.items()}
        with torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=self.max_new, num_beams=1, do_sample=False)
        texts = self.processor.batch_decode(ids, skip_special_tokens=True)
        ntok = _count_new_tokens(ids, self.pad_id, self.eos)
        return [{"text": t.replace("<pad>", " "), "gen_tokens": n, "truncated": n >= self.max_new - 2}
                for t, n in zip(texts, ntok)]

    def info(self):
        return {**self.gpu_info(), "hf_id": self.model_id, "params_m": round(self.model.num_parameters() / 1e6, 1),
                "weights_mb": _hf_weights_mb(self.model_id), "max_new_tokens": self.max_new,
                "batch_size": self.batch_size, "dtype": str(self.dtype)}


class GOTBackend(TorchMixin, Backend):
    def __init__(self, a):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        spec = MODELS["got_ocr2"]
        self.model_id = spec["hf_id"]
        self.dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.dev != "cpu" else torch.float32
        self.max_new = a.max_new_tokens or spec["max_new_tokens"]
        self.batch_size = a.batch_size or spec["batch_size"]
        self.loop_stop = a.loop_stop == "on"
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, torch_dtype=self.dtype, device_map=self.dev).eval()
        tok = self.processor.tokenizer
        self.pad_id, self.eos = tok.pad_token_id, [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]

    def predict(self, paths):
        import torch
        imgs = _load_images(paths)
        inputs = self.processor(imgs, return_tensors="pt")
        inputs = {k: (v.to(self.dev, self.dtype) if torch.is_floating_point(v) else v.to(self.dev))
                  for k, v in inputs.items()}
        plen = inputs["input_ids"].shape[1]
        stop, crit = _loop_stopper(plen, [self.pad_id, *self.eos]) if self.loop_stop else (None, None)
        with torch.inference_mode():
            ids = self.model.generate(**inputs, do_sample=False, tokenizer=self.processor.tokenizer,
                                      stop_strings="<|im_end|>", max_new_tokens=self.max_new,
                                      stopping_criteria=stop)
        new = ids[:, plen:]
        texts = self.processor.batch_decode(new, skip_special_tokens=True)
        ntok = _count_new_tokens(new, self.pad_id, self.eos)
        return [{"text": t, "gen_tokens": n, "truncated": n >= self.max_new, "loop_stopped": bool(f)}
                for t, n, f in zip(texts, ntok, _fired(crit, len(texts)))]

    def info(self):
        return {**self.gpu_info(), "hf_id": self.model_id, "params_m": round(self.model.num_parameters() / 1e6, 1),
                "weights_mb": _hf_weights_mb(self.model_id), "max_new_tokens": self.max_new,
                "batch_size": self.batch_size, "dtype": str(self.dtype)}


class ChatVLMBackend(TorchMixin, Backend):
    """Qwen2.5-VL / Qwen3-VL (any chat VLM registered in AutoModelForImageTextToText)."""

    def __init__(self, a, key):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        spec = MODELS[key]
        self.model_id = spec["hf_id"]
        self.dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.max_new = a.max_new_tokens or spec["max_new_tokens"]
        self.batch_size = a.batch_size or spec["batch_size"]
        self.quant = a.vlm_quant or spec.get("quant", "none")
        self.loop_stop = a.loop_stop == "on"
        if self.dev == "cpu":
            self.quant = "none"
        unit = spec.get("pixel_unit", 28)
        self.min_px, self.max_px = 256 * unit * unit, a.max_visual_tokens * unit * unit
        kw = dict(torch_dtype=torch.float16 if self.dev != "cpu" else torch.float32,
                  device_map={"": 0} if self.dev != "cpu" else "cpu", attn_implementation="sdpa")
        if self.quant == "4bit":
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16)
        elif self.quant == "8bit":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        self.model = AutoModelForImageTextToText.from_pretrained(self.model_id, **kw).eval()
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        ip = self.processor.image_processor
        for attr, val in (("min_pixels", self.min_px), ("max_pixels", self.max_px)):
            if hasattr(ip, attr):
                setattr(ip, attr, val)
        if isinstance(getattr(ip, "size", None), dict) and "longest_edge" in ip.size:
            ip.size = {"shortest_edge": self.min_px, "longest_edge": self.max_px}
        tok = self.processor.tokenizer
        tok.padding_side = "left"
        self.pad_id, self.eos = tok.pad_token_id, [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": OCR_PROMPT}]}]
        self.prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def predict(self, paths):
        import torch
        imgs = _load_images(paths)
        inputs = self.processor(text=[self.prompt] * len(imgs), images=imgs, padding=True,
                                return_tensors="pt").to(self.dev)
        plen = inputs["input_ids"].shape[1]
        stop, crit = _loop_stopper(plen, [self.pad_id, *self.eos]) if self.loop_stop else (None, None)
        with torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=self.max_new, do_sample=False,
                                      temperature=None, top_p=None, top_k=None, stopping_criteria=stop)
        new = ids[:, plen:]
        texts = self.processor.batch_decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        ntok = _count_new_tokens(new, self.pad_id, self.eos)
        return [{"text": t.strip(), "gen_tokens": n, "truncated": n >= self.max_new, "loop_stopped": bool(f)}
                for t, n, f in zip(texts, ntok, _fired(crit, len(texts)))]

    def info(self):
        return {**self.gpu_info(), "hf_id": self.model_id, "quant": self.quant,
                "params_m": round(self.model.num_parameters() / 1e6, 1),
                "weights_mb": _hf_weights_mb(self.model_id), "max_new_tokens": self.max_new,
                "batch_size": self.batch_size, "max_pixels": self.max_px}


def make_backend(model, a):
    if model == "tesseract":
        return TesseractBackend(a)
    if model == "easyocr":
        return EasyOCRBackend(a)
    if model == "doctr":
        return DocTRBackend(a)
    if model == "paddleocr":
        return PaddleBackend(a)
    if model == "florence2":
        return Florence2Backend(a)
    if model == "got_ocr2":
        return GOTBackend(a)
    if model in ("qwen2_5_vl_3b", "qwen2_5_vl_3b_fp16", "qwen3_vl_2b"):
        return ChatVLMBackend(a, model)
    raise ValueError(f"unknown model {model}")


# --------------------------------------------------------------------------------------
# Worker
# --------------------------------------------------------------------------------------
def load_done(model_dir: Path, retry_errors=False):
    done = set()
    if not model_dir.exists():
        return done
    for f in model_dir.glob("*.jsonl"):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # partially written last line
                if r.get("status") == "ok" or not retry_errors:
                    done.add(r["uid"])
    return done


def cmd_worker(a):
    model, spec = a.model, MODELS[a.model]
    out = Path(a.out)
    model_dir = out / model
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest = select_samples(read_manifest(out / "manifest.csv"), a.max_per_category, a.limit, a.subset)
    mine = [r for i, r in enumerate(manifest) if i % a.num_shards == a.shard_id]
    done = load_done(model_dir, a.retry_errors)
    todo = [r for r in mine if r["uid"] not in done]
    log(f"[{model} shard {a.shard_id}/{a.num_shards}] assigned={len(mine)} done={len(mine) - len(todo)} "
        f"todo={len(todo)}")
    if not todo:
        return
    if time.time() > a.deadline - 120:
        log("deadline already reached, exit")
        return

    if a.device == "cpu" and a.cpu_threads:
        try:  # torch reads OMP_NUM_THREADS too; this makes the limit explicit (no-op in the Paddle venv)
            import torch
            torch.set_num_threads(a.cpu_threads)
        except ImportError:
            pass
    t_load = time.perf_counter()
    backend = make_backend(model, a)
    load_sec = time.perf_counter() - t_load
    bs = max(1, a.batch_size or getattr(backend, "batch_size", spec["batch_size"]))
    log(f"model loaded in {load_sec:.1f}s, batch_size={bs}")

    # warm-up (CUDA context, cuDNN autotune, lazy downloads) — not timed / not recorded
    try:
        backend.predict([str(image_path(a.data_root, todo[0]["category"], todo[0]["sample_id"]))])
        backend.sync()
    except Exception as e:
        log("warm-up failed:", repr(e))

    out_file = model_dir / f"{model}__{a.session}__shard{a.shard_id}.jsonl"
    info_file = model_dir / f"{model}__{a.session}__shard{a.shard_id}.model_info.json"
    batch_times = []
    n_ok = n_err = 0
    with open(out_file, "a", encoding="utf-8") as fh:
        for start in range(0, len(todo), bs):
            batch = todo[start:start + bs]
            est = (sum(batch_times[-20:]) / len(batch_times[-20:]) * 1.5) if batch_times else 60.0
            if time.time() + est > a.deadline:
                log(f"time budget reached after {n_ok + n_err} pages -> stopping cleanly")
                break
            paths = [str(image_path(a.data_root, r["category"], r["sample_id"])) for r in batch]
            results = run_batch(backend, paths)
            batch_times.append(sum(r[2] for r in results))
            for r, (pred, err, sec) in zip(batch, results):
                rec = {"model": model, "uid": r["uid"], "category": r["category"], "sample_id": r["sample_id"],
                       "occlusion_type": r["occlusion_type"], "occlusion_density": r["occlusion_density"],
                       "order": r["order"], "session": a.session, "batch_size": len(results),
                       "latency_sec": sec, "rev": MODEL_REV.get(model, 1)}
                if err is None:
                    # GT is read only now, after the prediction exists — it never reaches the model.
                    gt = " ".join(read_gt_tokens(gt_path(a.data_root, r["category"], r["sample_id"])))
                    text = pred.pop("text") or ""
                    rec.update({"status": "ok", "prediction": text, **pred, **page_metrics(gt, text)})
                    n_ok += 1
                else:
                    rec.update({"status": "error", "error": err})
                    n_err += 1
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())  # checkpoint: a finished batch survives a crash of the process
            if (start // bs) % 10 == 0:
                info = {"model": model, **spec_public(spec), "load_sec": round(load_sec, 1), **safe_info(backend)}
                info_file.write_text(json.dumps(info, indent=2))
    info = {"model": model, **spec_public(spec), "load_sec": round(load_sec, 1), **safe_info(backend)}
    info_file.write_text(json.dumps(info, indent=2))
    log(f"[{model} shard {a.shard_id}] finished: ok={n_ok} errors={n_err}")


def spec_public(spec):
    return {k: v for k, v in spec.items() if k in ("family", "display", "resolution", "note")}


def safe_info(backend):
    try:
        return backend.info()
    except Exception as e:
        return {"info_error": repr(e)}


def run_batch(backend, paths):
    """-> list of (prediction_dict | None, error_str | None, seconds_per_page)."""
    t0 = time.perf_counter()
    try:
        preds = backend.predict(paths)
        backend.sync()
        sec = (time.perf_counter() - t0) / len(paths)
        return [(p, None, sec) for p in preds]
    except Exception as e:
        backend.free()
        if len(paths) > 1:  # e.g. OOM on a batch of long pages -> retry one by one
            log(f"batch failed ({type(e).__name__}); retrying {len(paths)} pages individually")
            out = []
            for p in paths:
                out.extend(run_batch(backend, [p]))
            return out
        log("page failed:", Path(paths[0]).name, repr(e)[:300])
        return [(None, repr(e)[:1000], time.perf_counter() - t0)]


# --------------------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------------------
def parse_models(s):
    if not s or s == "default":
        return list(DEFAULT_MODELS)
    models = [m.strip() for m in s.split(",") if m.strip()]
    bad = [m for m in models if m not in MODELS]
    if bad:
        raise SystemExit(f"unknown model(s) {bad}; choose from {list(MODELS)}")
    return models


def gpu_count():
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
        return sum(1 for line in r.stdout.splitlines() if line.startswith("GPU "))
    except Exception:
        return 0


def model_of_file(f):
    """Model key of a result file: '<model>/<file>' layout or a flat '<model>__...' file name."""
    f = Path(f)
    if f.parent.name in MODELS:
        return f.parent.name
    prefix = f.name.split("__", 1)[0]
    return prefix if prefix in MODELS else None


def _is_result_file(f):
    return f.suffix == ".jsonl" or f.name.endswith((".model_info.json", "__checkpoint.json"))


def import_previous(dirs, out: Path, models=None):
    """Copy results of earlier sessions (notebook outputs / checkpoint datasets) into the output dir.
    Both layouts are accepted: oprb_results/<model>/<file> and flat '<model>__<session>__shardN.jsonl'."""
    n = 0
    out_res = out.resolve()
    for d in dirs:
        d = Path(d)
        if not d.exists():
            continue
        for f in d.rglob("*"):
            if not f.is_file() or "oprb_smoke" in str(f) or out_res in f.resolve().parents:
                continue
            if any(part.startswith(("_rev", "_pre_loop_stop")) for part in f.relative_to(d).parts[:-1]):
                continue  # archived older revision / backup made before a conversion: never results to resume on
            if f.name in ("manifest.csv", "image_stats.json"):
                dest = out / f.name
            elif _is_result_file(f):
                m = model_of_file(f)
                if m is None or (models and m not in models):
                    continue
                dest = out / m / f.name
            else:
                continue
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest)
                n += 1
    log(f"imported {n} result file(s) from {', '.join(map(str, dirs))}")


def count_lines(files):
    n = 0
    for f in files:
        try:
            with open(f, "rb") as fh:
                n += sum(1 for _ in fh)
        except FileNotFoundError:
            pass
    return n


# --------------------------------------------------------------------------------------
# Checkpointing
# --------------------------------------------------------------------------------------
METRIC_VERSION = 1


def model_settings(model, a):
    """Every setting that changes a model's predictions or scores. Resuming with different
    settings would silently mix incomparable results, so the checkpoint stores a fingerprint."""
    spec = MODELS[model]
    cfg = {"model": model, "metric_version": METRIC_VERSION}
    if model == "tesseract":
        cfg["psm"] = a.tess_psm
    elif model == "paddleocr":
        cfg["variant"] = a.paddle_variant
    elif model == "doctr":
        cfg["archs"] = [a.doctr_det, a.doctr_reco]
    elif spec["family"] == "VLM":
        mx = a.max_new_tokens or spec["max_new_tokens"]
        cfg.update(hf_id=spec["hf_id"], max_new_tokens=min(mx, 1024) if model == "florence2" else mx)
        if "quant" in spec:
            cfg.update(quant=a.vlm_quant or spec["quant"], max_visual_tokens=a.max_visual_tokens,
                       prompt=OCR_PROMPT)
        if model != "florence2" and a.loop_stop == "on":  # Florence-2 is capped at 1,024 tokens anyway
            cfg["loop_stop"] = LOOP_STOP
    if MODEL_REV.get(model, 1) > 1:  # only then, so the fingerprints of rev-1 models are unchanged
        cfg["rev"] = MODEL_REV[model]
    return cfg


def loop_cut(ids):
    """Offline twin of LoopStop: the generated length at which LoopStop would have stopped this
    token sequence (first multiple of `every` where the tail is periodic), or None."""
    import numpy as np
    c = LOOP_STOP
    a = np.asarray(ids, dtype=np.int64)
    n_tok = len(a)
    idx = np.arange(n_tok)
    best = None
    for p in range(1, c["period"] + 1):
        span = max(c["span"], c["repeats"] * p)
        if span > n_tok:
            break
        eq = np.zeros(n_tok, dtype=bool)
        eq[p:] = a[p:] == a[:-p]
        run = idx - np.maximum.accumulate(np.where(eq, -1, idx))  # consecutive matches ending at i
        ns = np.arange(span, n_tok + 1)
        ns = ns[ns % c["every"] == 0]
        hit = ns[run[ns - 1] >= span - p]
        if len(hit) and (best is None or hit[0] < best):
            best = int(hit[0])
    return best


def file_revision(f: Path):
    """Pipeline revision of a result file: 'rev' of its first record (no field = rev 1); for a checkpoint json the
    'rev' of its settings; None for an empty file. A file is written by a single session, so one record is enough."""
    try:
        if f.name.endswith("__checkpoint.json"):
            return int((json.loads(f.read_text()).get("settings") or {}).get("rev", 1))
        if f.suffix == ".jsonl":
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        return int(json.loads(line).get("rev", 1))
                    except json.JSONDecodeError:
                        continue
            return None
        if f.name.endswith(".model_info.json"):  # written next to its jsonl by the same session
            jl = f.with_name(f.name.replace(".model_info.json", ".jsonl"))
            return file_revision(jl) if jl.exists() else None
    except Exception:
        return None
    return None


def older_revision_files(out: Path, model):
    """Top-level result files of `model` that hold an older pipeline revision than MODEL_REV (e.g. imported from an
    attached notebook output of the first run)."""
    cur = MODEL_REV.get(model, 1)
    src = out / model
    if not src.exists():
        return []
    return [f for f in src.glob("*") if f.is_file() and _is_result_file(f)
            and (file_revision(f) or cur) < cur]


def archive_old_revision(out: Path, model, old_rev):
    """The pipeline of `model` changed (MODEL_REV): move the files of the OLDER revision (pulled from the checkpoint
    dataset or attached inputs) to <out>/<model>/_rev<old>/. Files of the current revision (progress of an earlier
    session of the new revision) stay, so a resumed rev-2 run continues instead of starting over. Only top-level files
    are pushed to the checkpoint dataset, so its next version holds the new revision only."""
    src = out / model
    dest = src / f"_rev{old_rev}"
    old = older_revision_files(out, model)
    if not old:
        return 0
    dest.mkdir(parents=True, exist_ok=True)
    for f in old:
        shutil.move(str(f), dest / f.name)
    log(f"{model}: pipeline revision changed (rev {old_rev} -> {MODEL_REV.get(model, 1)}); {len(old)} file(s) of the "
        f"old revision archived in {dest}; results of the current revision are kept")
    return len(old)


def migrate_loop_stop(out: Path, model, a):
    """Make results produced WITHOUT --loop-stop equivalent to a run WITH it, so a run can resume on them.
    Greedy decoding is deterministic, so the loop-stopped output is the old output cut where LoopStop
    would have fired: re-tokenise each old prediction, cut it there, decode and re-score it. Old
    files are backed up to <out>/<model>/_pre_loop_stop/. Records get loop_stop_posthoc=True; their
    latency is moved to latency_sec_orig (it includes the wasted loop decoding, so it is not a fair
    timing). Pages that did not loop keep their text and scores. Idempotent."""
    files = sorted((out / model).glob("*.jsonl"))
    todo = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            if any('"status": "ok"' in line and '"loop_stopped"' not in line for line in fh):
                todo.append(f)
    if not todo:
        return 0
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[model]["hf_id"])
    backup = out / model / "_pre_loop_stop"
    backup.mkdir(exist_ok=True)
    n_conv = n_cut = 0
    for f in todo:
        if not (backup / f"{f.name}.bak").exists():
            shutil.copy2(f, backup / f"{f.name}.bak")
        lines = []
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("status") == "ok" and "loop_stopped" not in rec:
                    ids = tok(rec.get("prediction") or "", add_special_tokens=False)["input_ids"]
                    cut = loop_cut(ids)
                    rec.update(loop_stopped=cut is not None, loop_stop_posthoc=True,
                               latency_sec_orig=rec.get("latency_sec"), latency_sec=None)
                    if cut is not None:
                        text = tok.decode(ids[:cut], skip_special_tokens=True)
                        gt = " ".join(read_gt_tokens(gt_path(a.data_root, rec["category"], rec["sample_id"])))
                        rec.update(prediction=text, gen_tokens=cut, truncated=False, **page_metrics(gt, text))
                        n_cut += 1
                    n_conv += 1
                lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp = f.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(lines), encoding="utf-8")
        os.replace(tmp, f)
    log(f"{model}: converted {n_conv} page(s) from before --loop-stop ({n_cut} were cut at a detected loop); "
        f"originals backed up in {backup}")
    return n_conv


def fingerprint(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Checkpoint:
    """<out>/<model>/<model>__checkpoint.json — settings fingerprint + progress + session history.
    The per-page results themselves live in the append-only, fsync'ed JSONL files next to it."""

    def __init__(self, out: Path, model, cfg):
        self.path = out / model / f"{model}__checkpoint.json"
        self.cfg, self.fp = cfg, fingerprint(cfg)
        self.state = None
        if self.path.exists():
            try:
                self.state = json.loads(self.path.read_text())
            except Exception:
                self.state = None

    def compatible(self):
        return self.state is None or self.state.get("fingerprint") == self.fp

    def start(self, session, n_selected, n_done, device, n_workers):
        st = self.state or {"model": self.cfg["model"], "sessions": []}
        st.update(fingerprint=self.fp, settings=self.cfg)
        st["sessions"].append({"session": session, "started": _now(), "device": device,
                               "workers": n_workers, "pages_at_start": n_done})
        self.state = st
        self.update(n_selected, n_done)

    def update(self, n_selected, n_done, final=False):
        st = self.state
        st.update(n_selected=n_selected, n_done=n_done, complete=n_done >= n_selected, updated=_now())
        st["sessions"][-1]["pages_now"] = n_done
        if final:
            st["sessions"][-1]["ended"] = _now()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(st, indent=2))
        os.replace(tmp, self.path)  # atomic: a crash never leaves a half-written checkpoint


class KaggleDatasetSync:
    """Mirror <out>/<model> to a PRIVATE Kaggle Dataset '<user>/oprb-ckpt-<model>' every N minutes.
    /kaggle/working is lost when a session crashes or is killed; the dataset is not. The next run of
    the same notebook pulls the dataset back and continues where it stopped.
    Needs the Kaggle Secrets KAGGLE_USERNAME + KAGGLE_KEY (exported as env vars by the notebook)."""

    def __init__(self, out: Path, model):
        self.out, self.model = out, model
        self.user = os.environ.get("KAGGLE_USERNAME", "").strip()
        self.slug = f"oprb-ckpt-{model.replace('_', '-')}"
        self.ref = f"{self.user}/{self.slug}"
        self.stage = Path(tempfile.gettempdir()) / "oprb_ckpt_stage" / model
        has_key = bool(os.environ.get("KAGGLE_KEY") or os.environ.get("KAGGLE_API_TOKEN"))
        self.enabled = bool(self.user and has_key and shutil.which("kaggle"))
        self.exists = None
        self.last_sig = None
        self.last_push = 0.0
        if not self.enabled:
            log("checkpoint sync to Kaggle Dataset DISABLED (need secrets KAGGLE_USERNAME + KAGGLE_KEY and the "
                "kaggle CLI); progress is still saved in /kaggle/working at the end of the session")

    def _kaggle(self, *args, timeout=1200):
        try:
            r = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout)
            return r.returncode, (r.stdout + r.stderr).strip()
        except Exception as e:
            return 1, repr(e)

    def pull(self, dest: Path):
        if not self.enabled:
            return False
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True, exist_ok=True)
        rc, msg = self._kaggle("datasets", "download", self.ref, "-p", str(dest), "--unzip", "-o", "-q")
        n = sum(1 for f in dest.rglob("*") if f.is_file())
        if rc == 0 and n:
            self.exists = True
            log(f"checkpoint pulled from dataset {self.ref}: {n} file(s)")
            return True
        log(f"no checkpoint dataset {self.ref} yet ({msg[-160:] or 'empty'}) -> will create it")
        return False

    def _signature(self):
        files = sorted((self.out / self.model).glob("*"))
        return tuple((f.name, f.stat().st_size) for f in files if f.is_file() and _is_result_file(f))

    def push(self, message, force=False):
        if not self.enabled:
            return
        sig = self._signature()
        if not sig or (sig == self.last_sig and not force):
            return
        shutil.rmtree(self.stage, ignore_errors=True)
        self.stage.mkdir(parents=True, exist_ok=True)
        for f in (self.out / self.model).glob("*"):
            if f.is_file() and _is_result_file(f) and not f.name.endswith(".tmp"):
                shutil.copy2(f, self.stage / f.name)  # flat layout: '<model>__...' names keep the model key
        for name in ("manifest.csv", "subset.csv", "subset.json", "image_stats.json"):
            if (self.out / name).exists():
                shutil.copy2(self.out / name, self.stage / name)
        (self.stage / "dataset-metadata.json").write_text(json.dumps(
            {"title": self.slug, "id": self.ref, "licenses": [{"name": "CC0-1.0"}]}))
        t0 = time.time()
        if not self.exists:
            rc, msg = self._kaggle("datasets", "create", "-p", str(self.stage), "-q")  # private by default
            if rc == 0:
                self.exists = True
            elif "exist" in msg.lower() or "already" in msg.lower():
                self.exists = True
                rc, msg = self._kaggle("datasets", "version", "-p", str(self.stage), "-m", message, "-q")
        else:
            rc, msg = self._kaggle("datasets", "version", "-p", str(self.stage), "-m", message, "-q")
        if rc == 0:
            self.last_sig, self.last_push = sig, time.time()
            log(f"checkpoint pushed to {self.ref} ({len(sig)} files, {time.time() - t0:.0f}s): {message}")
        else:
            log(f"WARNING: checkpoint push failed (will retry next interval): {msg[-300:]}")


# --------------------------------------------------------------------------------------
# Orchestrator: run
# --------------------------------------------------------------------------------------
def cmd_run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    t_start = time.time()
    global_deadline = t_start + a.time_budget_hours * 3600
    models = parse_models(a.models)

    # 1) restore checkpoints: Kaggle Dataset mirror (if enabled) + attached inputs (/kaggle/input)
    syncs = {m: KaggleDatasetSync(out, m) for m in models} if a.ckpt_sync == "kaggle" else {}
    import_dirs = [Path(p) for p in (a.import_dirs or "").split(",") if p]
    for m, s in syncs.items():
        dest = Path(tempfile.gettempdir()) / "oprb_ckpt_pull" / m
        if s.pull(dest):
            import_dirs.append(dest)
    if import_dirs:
        import_previous(import_dirs, out, models)

    manifest = ensure_manifest(Path(a.data_root), out, a.seed)
    save_image_stats(Path(a.data_root), manifest, out)
    subset_rows = fixed_subset(manifest, a.subset)
    sub = write_subset(subset_rows, out)
    log(f"fixed evaluation subset: {sub['n_pages']:,} of {len(manifest):,} pages "
        f"(seed {a.seed}, sha1 {sub['sha1']}) by region {sub['by_region']} -> {out / 'subset.csv'}")
    selected = select_samples(manifest, a.max_per_category, a.limit, a.subset)
    selected_uids = {r["uid"] for r in selected}
    session = a.session or time.strftime("%Y%m%d-%H%M%S")
    per_model_hours = {}
    for kv in (a.model_hours or "").split(","):
        if "=" in kv:
            k, v = kv.split("=")
            per_model_hours[k.strip()] = float(v)
    n_gpu = gpu_count()
    n_cpu = os.cpu_count() or 1
    log(f"session={session} GPUs={n_gpu} CPUs={n_cpu} pages selected={len(selected):,} "
        f"budget={a.time_budget_hours:.2f}h models={','.join(models)}")

    summary = {}
    for model in models:
        spec = MODELS[model]
        sync = syncs.get(model)
        ckpt = Checkpoint(out, model, model_settings(model, a))
        old = (ckpt.state or {}).get("settings")
        only_loop_stop_added = (old is not None and "loop_stop" in ckpt.cfg and "loop_stop" not in old
                                and {**old, "loop_stop": ckpt.cfg["loop_stop"]} == ckpt.cfg)
        if "loop_stop" in ckpt.cfg and (ckpt.compatible() or only_loop_stop_added):
            try:  # no-op when every result already has 'loop_stopped'
                migrate_loop_stop(out, model, a)
            except Exception as e:  # files are replaced atomically and backed up, so nothing is half-written
                log(f"WARNING: converting earlier {model} results failed: {e!r}")
                only_loop_stop_added = False
        cur_rev = MODEL_REV.get(model, 1)
        if cur_rev > 1 and older_revision_files(out, model):
            archive_old_revision(out, model, (old or {}).get("rev", 1) if (old or {}).get("rev", 1) < cur_rev else 1)
            ckpt = Checkpoint(out, model, model_settings(model, a))  # re-read: the old checkpoint json may be gone
            old = (ckpt.state or {}).get("settings")
        if not ckpt.compatible() and only_loop_stop_added:
            log(f"{model}: earlier results were produced without --loop-stop and have been converted "
                "-> resuming with the new settings")
        elif not ckpt.compatible():
            if not a.force_resume:
                log(f"ERROR: existing results of {model} were produced with different settings\n"
                    f"  checkpoint: {old}\n  this run  : {ckpt.cfg}\n"
                    "  -> use the same settings, a new --out directory, or --force-resume to mix them anyway")
                continue
            log(f"WARNING: --force-resume: mixing results of different settings for {model}")
        remaining = global_deadline - time.time()
        if remaining < 600:
            log(f"skip {model}: less than 10 min of budget left")
            continue
        deadline = global_deadline
        if model in per_model_hours:
            deadline = min(deadline, time.time() + per_model_hours[model] * 3600)
        done = load_done(out / model, a.retry_errors) & selected_uids
        todo = len(selected) - len(done)
        if todo == 0:
            log(f"{model}: all {len(selected):,} selected pages already done")
            ckpt.start(session, len(selected), len(done), "-", 0)
            ckpt.update(len(selected), len(done), final=True)
            if sync:
                sync.push(f"{session}: complete")
            summary[model] = len(done)
            continue

        # 2) device: only models that really need a GPU get one
        dev = spec["device"] if a.device in (None, "registry") else a.device
        if dev == "gpu" and n_gpu == 0:
            if spec.get("requires_gpu"):
                log(f"ERROR: {model} needs a GPU but none is visible -> set Accelerator = GPU T4 x2 "
                    "(or pass --device cpu to force a very slow CPU run)")
                continue
            log(f"WARNING: no GPU visible -> running {model} on CPU")
            dev = "cpu"
        if dev == "cpu":
            threads = max(1, a.cpu_threads)
            n_workers = a.cpu_workers or max(1, n_cpu // threads)
            gpu_ids = [None] * n_workers
        else:
            threads = None
            n_workers = min(a.max_gpus or n_gpu, n_gpu)
            gpu_ids = list(range(n_workers))
        python = str(PADDLE_VENV / "bin" / "python") if spec.get("python") == "paddle" else sys.executable
        if spec.get("python") == "paddle" and not Path(python).exists():
            log("paddle venv missing -> run `install --models paddleocr` first; skipping paddleocr")
            continue
        ckpt.start(session, len(selected), len(done), dev, n_workers)
        log(f"=== {model}: {todo:,} pages to do on {dev.upper()} with {n_workers} worker(s)"
            f"{f' x {threads} thread(s)' if threads else ''}, deadline in {(deadline - time.time()) / 3600:.2f}h, "
            f"settings {ckpt.fp} ===")

        procs, logs = [], []
        for i in range(n_workers):
            cmd = [python, str(SCRIPT), "worker", "--model", model, "--shard-id", str(i),
                   "--num-shards", str(n_workers), "--data-root", str(a.data_root), "--out", str(out),
                   "--deadline", str(deadline), "--session", session, "--seed", str(a.seed),
                   "--tess-psm", str(a.tess_psm), "--paddle-variant", a.paddle_variant,
                   "--doctr-det", a.doctr_det, "--doctr-reco", a.doctr_reco,
                   "--max-visual-tokens", str(a.max_visual_tokens), "--device", dev,
                   "--cpu-threads", str(threads or 0), "--paddle-mkldnn", a.paddle_mkldnn,
                   "--loop-stop", a.loop_stop,
                   "--subset", str(a.subset)]
            for flag, val in (("--max-per-category", a.max_per_category), ("--limit", a.limit),
                              ("--batch-size", a.batch_size), ("--max-new-tokens", a.max_new_tokens),
                              ("--vlm-quant", a.vlm_quant)):
                if val is not None:
                    cmd += [flag, str(val)]
            if a.retry_errors:
                cmd.append("--retry-errors")
            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            env["TOKENIZERS_PARALLELISM"] = "false"
            if gpu_ids[i] is None:
                env["CUDA_VISIBLE_DEVICES"] = ""  # CPU worker: never touches the GPU
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_THREAD_LIMIT"):
                    env[k] = str(threads)
            else:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[i])
            log_path = out / "logs" / f"{model}__{session}__shard{i}.log"
            logs.append(log_path)
            procs.append(subprocess.Popen(cmd, env=env, stdout=open(log_path, "w"), stderr=subprocess.STDOUT))
            if i == 0 and n_workers > 1:
                # let shard 0 download + load the weights first: avoids concurrent writes to the same cache
                t_wait = time.time()
                while procs[0].poll() is None and time.time() - t_wait < 1800:
                    try:
                        if "model loaded" in log_path.read_text(errors="replace"):
                            break
                    except FileNotFoundError:
                        pass
                    time.sleep(5)
                log(f"{model}: shard 0 ready after {time.time() - t_wait:.0f}s -> starting other workers")

        # 3) monitor: progress, checkpoint file, periodic push of the checkpoint dataset
        shard_files = [out / model / f"{model}__{session}__shard{i}.jsonl" for i in range(n_workers)]
        t0, last = time.time(), -1
        if sync:
            sync.last_push = time.time()
        while any(p.poll() is None for p in procs):
            t_wait = time.time()
            while time.time() - t_wait < a.poll_sec and any(p.poll() is None for p in procs):
                time.sleep(5)
            n = count_lines(shard_files)
            ckpt.update(len(selected), len(done) + n)
            if n != last:
                el = time.time() - t0
                rate = n / el if el > 0 else 0
                eta = (todo - n) / rate / 3600 if rate > 0 else float("nan")
                log(f"{model}: {n:,}/{todo:,} pages this session ({rate * 60:.1f} pages/min, "
                    f"ETA {eta:.2f}h, budget left {(deadline - time.time()) / 3600:.2f}h) "
                    f"| total {len(done) + n:,}/{len(selected):,}")
                last = n
            if sync and time.time() - sync.last_push >= a.ckpt_minutes * 60:
                sync.push(f"{session}: {len(done) + n}/{len(selected)} pages")
            if time.time() > deadline + 900:  # safety net: workers should stop themselves
                log(f"{model}: workers exceeded the deadline -> terminating")
                for p in procs:
                    p.terminate()
        for i, p in enumerate(procs):
            if p.returncode != 0:
                log(f"!!! {model} worker {i} exited with code {p.returncode}; last log lines:")
                try:
                    print("".join(open(logs[i], encoding="utf-8", errors="replace").readlines()[-40:]), flush=True)
                except Exception:
                    pass
        n_total = len(load_done(out / model) & selected_uids)
        ckpt.update(len(selected), n_total, final=True)
        if sync:
            sync.push(f"{session}: end of session, {n_total}/{len(selected)} pages", force=True)
        summary[model] = n_total
        log(f"=== {model}: {n_total:,}/{len(selected):,} selected pages scored in total (all sessions) ===")
    log("run summary (pages with a result, all sessions):", json.dumps(summary))


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def add_common(p):
    p.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--subset", type=int, default=SUBSET_SIZE,
                   help=f"evaluate only this fixed, stratified subset of pages (first N of the seeded order; "
                        f"default {SUBSET_SIZE}, 0 = all 9,000)")
    p.add_argument("--max-per-category", type=int, default=None,
                   help="evaluate only the first N pages (stratified order) of each region; default = all")
    p.add_argument("--limit", type=int, default=None, help="global cap on pages (stratified prefix)")
    p.add_argument("--batch-size", type=int, default=None, help="override the per-model default batch size")
    p.add_argument("--max-new-tokens", type=int, default=None, help="override VLM output-token limit")
    p.add_argument("--max-visual-tokens", type=int, default=1280, help="Qwen-VL max visual tokens per page")
    p.add_argument("--vlm-quant", choices=["4bit", "8bit", "none"], default=None,
                   help="override quantisation of the Qwen chat VLMs (default 4bit NF4)")
    p.add_argument("--device", choices=["registry", "cpu", "gpu"], default=None,
                   help="override the registry device (default: GPU only for the VLMs)")
    p.add_argument("--cpu-threads", type=int, default=1, help="threads per CPU worker (workers = cores / threads)")
    p.add_argument("--paddle-mkldnn", choices=["auto", "off"], default="auto")
    p.add_argument("--tess-psm", type=int, default=3)
    p.add_argument("--paddle-variant", choices=["mobile", "server"], default="mobile")
    p.add_argument("--doctr-det", default="db_resnet50")
    p.add_argument("--doctr-reco", default="crnn_vgg16_bn")
    p.add_argument("--loop-stop", choices=["on", "off"], default="on",
                   help="stop a generated sequence as soon as it is stuck repeating itself (GOT-OCR2 / Qwen)")
    p.add_argument("--retry-errors", action="store_true")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("install")
    p.add_argument("--models", default="default")
    p.add_argument("--paddle-gpu", action="store_true", help="install the CUDA PaddlePaddle wheel (default: CPU)")

    p = sub.add_parser("prepare")
    p.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--kinds", default="img,gt")

    p = sub.add_parser("run")
    add_common(p)
    p.add_argument("--models", default="default")
    p.add_argument("--time-budget-hours", type=float, default=11.0)
    p.add_argument("--model-hours", default="", help="per-model caps, e.g. 'got_ocr2=4,qwen2_5_vl_3b=6'")
    p.add_argument("--import-dirs", default="/kaggle/input" if ON_KAGGLE else "")
    p.add_argument("--session", default=None)
    p.add_argument("--cpu-workers", type=int, default=None)
    p.add_argument("--max-gpus", type=int, default=None)
    p.add_argument("--poll-sec", type=int, default=120)
    p.add_argument("--ckpt-sync", choices=["none", "kaggle"], default="none",
                   help="mirror results to a private Kaggle Dataset '<user>/oprb-ckpt-<model>' and resume from it")
    p.add_argument("--ckpt-minutes", type=float, default=30, help="push interval of the checkpoint dataset")
    p.add_argument("--force-resume", action="store_true",
                   help="resume even if the checkpoint was produced with different settings (mixes results!)")

    p = sub.add_parser("worker")
    add_common(p)
    p.add_argument("--model", required=True)
    p.add_argument("--shard-id", type=int, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--deadline", type=float, required=True)
    p.add_argument("--session", required=True)

    sub.add_parser("list")

    a = ap.parse_args(argv)
    if a.cmd == "install":
        cmd_install(a)
    elif a.cmd == "prepare":
        cmd_prepare(a)
    elif a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "worker":
        try:
            cmd_worker(a)
        except Exception:
            traceback.print_exc()
            sys.exit(1)
    elif a.cmd == "list":
        for k, v in MODELS.items():
            print(f"{k:15s} {v['family']:4s} {v['device']:4s} bs={v['batch_size']:<2d} {v['display']:24s} {v['note']}")


if __name__ == "__main__":
    main()
