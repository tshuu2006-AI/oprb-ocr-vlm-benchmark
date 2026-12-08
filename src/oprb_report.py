#!/usr/bin/env python3
"""
Aggregate OPRB benchmark results (written by oprb_eval.py) into:
  * CSV / LaTeX tables   (overall, text vs non-text region, occlusion type, density)
  * figures              (robustness heatmaps, accuracy-vs-cost scatter, region bars)
  * qualitative examples (aligned GT / prediction excerpts with errors highlighted)
  * report.tex           (<= 4-page report skeleton with the 5 required sections, auto-filled)

All models are compared on the COMMON SUBSET = pages that every compared model scored
successfully, so partially finished (time-budgeted) runs remain comparable.
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from oprb_eval import (CATEGORIES, DEFAULT_DATA_ROOT, DEFAULT_OUT, MODELS, ON_KAGGLE, OCR_PROMPT,  # noqa: E402
                       SUBSET_SIZE,
                       build_manifest, gt_path, image_path, model_of_file, normalize, page_metrics,
                       parse_meta, prepare_data, read_gt_rows, read_gt_tokens, read_manifest)

# ---- palette (validated reference palette, light mode / print) ----
C_BLUE, C_ORANGE = "#2a78d6", "#eb6834"
FAMILY_COLOR = {"OCR": C_BLUE, "VLM": C_ORANGE}
REGION_COLOR = {"text": C_BLUE, "nontext": C_ORANGE}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_results(dirs):
    recs = []
    for d in dirs:
        d = Path(d)
        if not d.exists():
            continue
        for f in d.rglob("*.jsonl"):  # notebook outputs (<model>/x.jsonl) or checkpoint datasets (flat)
            if model_of_file(f) is None or "oprb_smoke" in str(f):
                continue
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        recs.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    if not recs:
        raise SystemExit(f"No result files found under {dirs}")
    df = pd.DataFrame(recs)
    df["ok"] = df["status"].eq("ok")
    # pipeline revision (oprb_eval.MODEL_REV): keep only the newest revision of each model, never a mix
    df["rev"] = pd.to_numeric(df["rev"], errors="coerce").fillna(1).astype(int) if "rev" in df else 1
    df = df[df["rev"] == df.groupby("model")["rev"].transform("max")]
    # the same page can appear twice when several outputs are attached (e.g. before/after --loop-stop
    # conversion): prefer ok results, then the newer record format (has 'loop_stopped')
    df["_newer"] = df["loop_stopped"].notna() if "loop_stopped" in df else False
    df = (df.sort_values(["model", "uid", "ok", "_newer"]).drop_duplicates(["model", "uid"], keep="last")
          .drop(columns="_newer"))
    for col, default in (("truncated", False), ("loop_stopped", False), ("gen_tokens", np.nan), ("batch_size", 1)):
        if col not in df:
            df[col] = default
    df["loop_stop_on"] = df["loop_stopped"].notna()
    df["truncated"] = df["truncated"].fillna(False).astype(bool)
    df["loop_stopped"] = df["loop_stopped"].fillna(False).astype(bool)
    return df.reset_index(drop=True)


def refresh_meta(frame):
    """Re-derive occlusion type/density from the file name (older manifests mis-parsed some densities)."""
    meta = frame.sample_id.map(parse_meta)
    frame["occlusion_type"] = meta.map(lambda d: d["occlusion_type"])
    frame["occlusion_density"] = meta.map(lambda d: d["occlusion_density"])
    return frame


def rescore(df, data_root):
    """Recompute every page's metrics from its stored prediction and the GT file.

    The metrics written by the runs are not trusted: runs made before the GT-format fix read 0 GT tokens
    (the OPRB GT has 10 tab-separated fields, the reader expected 11), so their CER/F1 are meaningless.
    The predictions themselves are unaffected, so re-scoring here gives correct numbers without re-running."""
    gts, idx, rows = {}, [], []
    for i, r in df[df.ok].iterrows():
        key = (r.category, r.sample_id)
        if key not in gts:
            gts[key] = " ".join(read_gt_tokens(gt_path(data_root, *key)))
        idx.append(i)
        rows.append(page_metrics(gts[key], r.prediction if isinstance(r.prediction, str) else ""))
    if not rows:
        return df
    m = pd.DataFrame(rows, index=idx)
    for c in m.columns:
        df.loc[m.index, c] = m[c]
    empty = sum(1 for v in gts.values() if not v.strip())
    print(f"re-scored {len(rows):,} page results against the GT of {len(gts):,} pages "
          f"({empty:,} pages with empty GT)")
    if empty == len(gts):
        raise SystemExit("Every GT transcript is empty -- check the GT files / read_gt_rows() format")
    if empty:
        print(f"WARNING: {empty:,} pages have an empty GT transcript; their CER/WER are not meaningful")
    return df


def density_label(v):
    m = re.fullmatch(r"(\d+)p(\d+)pct", str(v))
    return f"{int(m.group(1))}.{m.group(2)}\\%" if m else "none"


def load_infos(dirs):
    infos = {}
    files = []
    for d in dirs:
        d = Path(d)
        if d.exists():
            files += [f for f in d.rglob("*.model_info.json")
                      if model_of_file(f) and "oprb_smoke" not in str(f)]
    for f in sorted(files, key=lambda p: p.stat().st_mtime):
        try:
            info = json.loads(f.read_text())
        except Exception:
            continue
        m = model_of_file(f)
        merged = infos.setdefault(m, {})
        for k, v in info.items():
            if v is None:
                continue
            if k == "peak_gpu_mem_gb":
                merged[k] = max(merged.get(k, 0), v)
            else:
                merged[k] = v
    for merged in infos.values():  # a model whose latest session ran on CPU: GPU memory of older sessions is moot
        if str(merged.get("device", "")).startswith("cpu"):
            merged.pop("peak_gpu_mem_gb", None)
    return infos


def find_manifest(dirs, data_root):
    for d in dirs:
        d = Path(d)
        if d.exists():
            for f in d.rglob("manifest.csv"):
                if "oprb_smoke" not in str(f):
                    return pd.DataFrame(read_manifest(f))
    return pd.DataFrame(build_manifest(Path(data_root), 42))


def find_image_stats(dirs):
    for d in dirs:
        d = Path(d)
        if d.exists():
            for f in d.rglob("image_stats.json"):
                try:
                    return pd.DataFrame(json.loads(f.read_text()))
                except Exception:
                    pass
    return None


# --------------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------------
def model_order(models):
    order = list(MODELS)
    return sorted(models, key=lambda m: order.index(m) if m in order else 99)


def display(m):
    return MODELS.get(m, {}).get("display", m)


def family(m):
    return MODELS.get(m, {}).get("family", "?")


def summarize(df, by):
    def agg(d):
        s = {
            "n": len(d),
            "cer": d["cer"].mean(), "wer": d["wer"].mean(),
            "precision": d["precision"].mean(), "recall": d["recall"].mean(), "f1": d["f1"].mean(),
            "cer_len": d["cer_len"].mean(), "wer_len": d["wer_len"].mean(), "f1_len": d["f1_len"].mean(),
            "corpus_cer": d["char_edits"].sum() / max(d["ref_chars"].sum(), 1),
            "corpus_wer": d["word_edits"].sum() / max(d["ref_words"].sum(), 1),
            "latency": d["latency_sec"].mean(), "latency_median": d["latency_sec"].median(),
            "truncated_pct": 100 * d["truncated"].mean(),
            "loop_stopped_pct": 100 * d["loop_stopped"].mean(),
        }
        mp = d["matched_words"].sum() / max(d["hyp_words"].sum(), 1)
        mr = d["matched_words"].sum() / max(d["ref_words"].sum(), 1)
        s.update({"micro_precision": mp, "micro_recall": mr,
                  "micro_f1": 2 * mp * mr / (mp + mr) if mp + mr else 0.0})
        return pd.Series(s)

    return df.groupby(by, sort=False).apply(agg).reset_index()


def coverage_table(df, models, n_manifest):
    rows = []
    for m in models:
        d = df[df.model == m]
        rows.append({"model": m, "display": display(m), "family": family(m), "scored": int(d.ok.sum()),
                     "errors": int((~d.ok).sum()), "coverage_pct": 100 * d.ok.sum() / max(n_manifest, 1)})
    return pd.DataFrame(rows)


def common_subset(df, models):
    ok = df[df.ok & df.model.isin(models)]
    counts = ok.groupby("uid").model.nunique()
    uids = set(counts[counts == len(models)].index)
    return ok[ok.uid.isin(uids)].copy(), uids


def pareto(points):
    """points: list of (name, latency, f1) -> names not dominated (faster AND more accurate)."""
    keep = []
    for n, lat, f1 in points:
        if not any((l2 <= lat and f2 >= f1) and (l2 < lat or f2 > f1) for _, l2, f2 in points):
            keep.append(n)
    return keep


def density_key(v):
    m = re.search(r"[-+]?\d*\.?\d+", str(v))
    return (0, float(m.group())) if m else (1, str(v))


# --------------------------------------------------------------------------------------
# Dataset statistics
# --------------------------------------------------------------------------------------
def dataset_stats(manifest, data_root, img_stats):
    per_page = []
    for r in manifest.itertuples():
        p = gt_path(data_root, r.category, r.sample_id)
        if not p.exists():
            continue
        rows = read_gt_rows(p)
        per_page.append({"category": r.category, "tokens": len(rows),
                         "chars": len(" ".join(t for t, _ in rows)),
                         **{f"sem_{k}": v for k, v in Counter(c for _, c in rows).items()}})
    pp = pd.DataFrame(per_page).fillna(0)
    stats = {}
    for cat in list(CATEGORIES) + ["all"]:
        mf = manifest if cat == "all" else manifest[manifest.category == cat]
        d = pp if cat == "all" else pp[pp.category == cat]
        sem_cols = [c for c in pp.columns if c.startswith("sem_")]
        tot = d[sem_cols].sum()
        shares = (tot / max(tot.sum(), 1) * 100).sort_values(ascending=False)
        s = {"pages": len(mf), "types": int(mf.occlusion_type.nunique()),
             "densities": int(mf.occlusion_density[mf.occlusion_density != "n/a"].nunique()),
             "tokens_mean": d.tokens.mean() if len(d) else float("nan"),
             "tokens_std": d.tokens.std() if len(d) else float("nan"),
             "chars_mean": d.chars.mean() if len(d) else float("nan"),
             "sem_share": {k[4:]: v for k, v in shares.items()}}
        if img_stats is not None and len(img_stats):
            im = img_stats if cat == "all" else img_stats[img_stats.category == cat]
            if len(im):
                s["img_w"], s["img_h"], s["img_kb"] = im.w.median(), im.h.median(), im.kb.mean()
        stats[cat] = s
    type_counts = manifest.groupby(["occlusion_type", "category"]).size().unstack(fill_value=0)
    dens_counts = manifest.groupby(["occlusion_density", "category"]).size().unstack(fill_value=0)
    return stats, type_counts, dens_counts


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def heatmap(ax, mat, row_labels, col_labels, title, fmt="{:.2f}", vmin=None, vmax=None):
    im = ax.imshow(mat, cmap=SEQ_BLUE, aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=35, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    lo, hi = np.nanmin(mat), np.nanmax(mat)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isnan(v):
                continue
            dark = (v - lo) / (hi - lo + 1e-9) > 0.55
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.5,
                    color="white" if dark else INK)
    ax.set_title(title, loc="left")
    return im


def fig_robustness(common, models, out_dir):
    labels = [display(m) for m in models]
    by_type = common.pivot_table(index="model", columns="occlusion_type", values="f1", aggfunc="mean")
    by_type = by_type.reindex(models)
    by_type = by_type[by_type.mean().sort_values(ascending=False).index]
    by_den = common.pivot_table(index="model", columns="occlusion_density", values="f1", aggfunc="mean")
    by_den = by_den.reindex(models)[sorted(by_den.columns, key=density_key)]
    vmin = float(np.nanmin([np.nanmin(by_type.values), np.nanmin(by_den.values)]))
    vmax = float(np.nanmax([np.nanmax(by_type.values), np.nanmax(by_den.values)]))
    w_ratio = [max(by_type.shape[1], 2), max(by_den.shape[1], 2)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.32 * len(models) + 1.6),
                             gridspec_kw={"width_ratios": w_ratio, "wspace": 0.08})
    heatmap(axes[0], by_type.values, labels, [c.replace("_", " ") for c in by_type.columns],
            "(a) Token F1 by occlusion type", vmin=vmin, vmax=vmax)
    heatmap(axes[1], by_den.values, labels, [density_label(c).replace("\\%", "%") for c in by_den.columns],
            "(b) Token F1 by occlusion density", vmin=vmin, vmax=vmax)
    axes[1].set_yticklabels([])
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_robustness.{ext}")
    plt.close(fig)
    return by_type, by_den


def fig_region(by_region, models, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.3 * len(models) + 1.2), sharey=True)
    y = np.arange(len(models))
    h = 0.38
    for ax, metric, title in ((axes[0], "cer", "(a) CER (lower is better)"),
                              (axes[1], "f1", "(b) Token F1 (higher is better)")):
        piv = by_region.pivot(index="model", columns="category", values=metric).reindex(models)
        for k, cat in enumerate(CATEGORIES):
            vals = piv[cat].values if cat in piv.columns else np.full(len(models), np.nan)
            ax.barh(y + (k - 0.5) * h, vals, height=h - 0.04, color=REGION_COLOR[cat],
                    label=f"{cat}-region occlusion", edgecolor="white", linewidth=1)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([display(m) for m in models])
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_region.{ext}")
    plt.close(fig)


def fig_efficiency(overall, infos, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, xcol, xlabel, title in (
            (axes[0], "latency", "seconds / page (log scale)", "(a) Accuracy vs inference time"),
            (axes[1], "size_mb", "weights on disk, MB (log scale)", "(b) Accuracy vs model size")):
        for fam in ("OCR", "VLM"):
            d = overall[(overall.family == fam) & overall[xcol].notna() & (overall[xcol] > 0)]
            ax.scatter(d[xcol], d["f1"], s=36, color=FAMILY_COLOR[fam], label=fam, edgecolor="white",
                       linewidth=1.5, zorder=3)
            for r in d.itertuples():
                ax.annotate(r.display, (getattr(r, xcol), r.f1), xytext=(4, 3), textcoords="offset points",
                            fontsize=6.5, color=INK2)
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("token F1 (common subset)")
    axes[0].legend(frameon=False, loc="best")
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_efficiency.{ext}")
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Qualitative examples
# --------------------------------------------------------------------------------------
def opcodes(gt_words, hyp_words):
    return difflib.SequenceMatcher(None, gt_words, hyp_words, autojunk=False).get_opcodes()


def aligned_hyp(ops, hyp_words, start, end):
    """Hypothesis words aligned to GT words [start, end) as (word, is_error)."""
    out = []
    for tag, i1, i2, j1, j2 in ops:
        if tag == "insert":
            if start <= i1 < end:
                out += [(w, True) for w in hyp_words[j1:j2]]
            continue
        if i2 <= start or i1 >= end:
            continue
        if tag == "equal":
            a, b = max(i1, start), min(i2, end)
            out += [(w, False) for w in hyp_words[j1 + a - i1:j1 + b - i1]]
        elif tag == "replace":
            out += [(w, True) for w in hyp_words[j1:j2]]
        elif tag == "delete":
            out.append(("_", True))
    return out


def error_count(ops, start, end):
    n = 0
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        if tag == "insert":
            n += (j2 - j1) if start <= i1 < end else 0
        else:
            n += max(0, min(i2, end) - max(i1, start))
    return n


def explain(rows):
    """Rule-based one-line explanation from per-model metrics of one page."""
    notes = []
    recalls = [r["recall"] for r in rows.values()]
    if max(recalls) < 0.6:
        notes.append("the occluder hides a large part of the text from every model (low recall for all)")
    for m, r in rows.items():
        if r.get("truncated"):
            notes.append(f"{display(m)} hit its output-token limit (truncated transcript)")
        elif r["precision"] < r["recall"] - 0.25:
            notes.append(f"{display(m)} emits many words absent from the page (repetition/hallucination)")
        elif r["recall"] < 0.4 and r["precision"] > 0.7:
            notes.append(f"{display(m)} reads only part of the page (precise but incomplete)")
    best = max(rows, key=lambda m: rows[m]["f1"])
    if not notes:
        notes.append(f"all models read most visible text; {display(best)} is closest to the GT; "
                     "residual errors come from occluded words and reading-order differences")
    return "; ".join(dict.fromkeys(notes)) + "."


def pick_examples(common, overall, data_root, k_words=16):
    models = list(overall.model)
    best_ocr = overall[overall.family == "OCR"].sort_values("f1").model.tolist()[-1:]
    best_vlm = overall[overall.family == "VLM"].sort_values("f1").model.tolist()[-1:]
    worst = overall.sort_values("f1").model.tolist()[:1]
    shown = list(dict.fromkeys(best_ocr + best_vlm + worst))[:3] or models[:3]
    piv = common.pivot_table(index="uid", columns="model", values="f1")
    meta = common.drop_duplicates("uid").set_index("uid")
    gtw = common.drop_duplicates("uid").set_index("uid")["ref_words"]
    big = piv[gtw.reindex(piv.index) >= 80]
    if len(big) < 3:
        big = piv
    sel = []
    text_pages = big[meta.reindex(big.index).category == "text"]
    pool = text_pages if len(text_pages) >= 2 else big
    med = pool[shown].median(axis=1)
    sel.append(("Success", med.idxmax()))
    rest = med.drop(index=[u for _, u in sel], errors="ignore")
    if len(rest):
        sel.append(("Failure", rest.idxmin()))
    if best_ocr and best_vlm and best_ocr != best_vlm:
        gap = (big[best_vlm[0]] - big[best_ocr[0]]).abs().drop(index=[u for _, u in sel], errors="ignore")
        if len(gap):
            sel.append(("OCR vs VLM", gap.idxmax()))
    examples = []
    for label, uid in sel:
        m0 = meta.loc[uid]
        gt_words = normalize(" ".join(t for t, _ in read_gt_rows(gt_path(data_root, m0.category, m0.sample_id)))
                             ).split()
        rows, aligned_ops, hyps = {}, {}, {}
        for m in shown:
            r = common[(common.uid == uid) & (common.model == m)].iloc[0]
            rows[m] = r.to_dict()
            hyps[m] = normalize(r.prediction).split()
            aligned_ops[m] = opcodes(gt_words, hyps[m])
        best_start, best_err = 0, -1
        for s in range(0, max(1, len(gt_words) - k_words), 4):
            e = sum(error_count(aligned_ops[m], s, s + k_words) for m in shown)
            if e > best_err and e < 3 * k_words * len(shown):
                best_start, best_err = s, e
        s, e = best_start, best_start + k_words
        examples.append({
            "label": label, "uid": uid, "category": m0.category, "occlusion_type": m0.occlusion_type,
            "occlusion_density": m0.occlusion_density, "sample_id": m0.sample_id,
            "gt": gt_words[s:e],
            "hyp": {m: aligned_hyp(aligned_ops[m], hyps[m], s, e) for m in shown},
            "metrics": {m: {k: rows[m][k] for k in ("cer", "wer", "precision", "recall", "f1", "truncated")}
                        for m in shown},
            "explanation": explain(rows),
            "gt_head": " ".join(gt_words[:120]),
            "pred_head": {m: " ".join(hyps[m][:120]) for m in shown},
        })
    return examples, shown


def save_thumbnails(examples, data_root, out_dir):
    try:
        from PIL import Image
    except ImportError:
        return []
    paths = []
    for i, ex in enumerate(examples):
        p = image_path(data_root, ex["category"], ex["sample_id"])
        if not p.exists():
            return []
        with Image.open(p) as im:
            im = im.convert("RGB")
            im.thumbnail((700, 1000))
            dest = out_dir / f"qual_{i + 1}.jpg"
            im.save(dest, quality=88)
            paths.append(dest.name)
    return paths


# --------------------------------------------------------------------------------------
# LaTeX helpers
# --------------------------------------------------------------------------------------
_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
        "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}"}


def tex(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return "".join(_TEX.get(c, c) for c in s)


def fnum(v, nd=3):
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def bold_best(values, higher_better, nd=3):
    arr = np.array([np.nan if v is None else v for v in values], dtype=float)
    if np.all(np.isnan(arr)):
        return ["--"] * len(values)
    best = np.nanmax(arr) if higher_better else np.nanmin(arr)
    return [("\\textbf{" + fnum(v, nd) + "}") if (not np.isnan(v) and abs(v - best) < 1e-12) else fnum(v, nd)
            for v in arr]


def latex_table(header, rows, align, caption, label, size="\\footnotesize", star=False):
    env = "table*" if star else "table"
    lines = [f"\\begin{{{env}}}[t]", "\\centering", size, f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=f"{DEFAULT_OUT}" + (",/kaggle/input" if ON_KAGGLE else ""),
                    help="comma-separated dirs searched recursively for <model>/*.jsonl")
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--out", default="/kaggle/working/oprb_report" if ON_KAGGLE else "oprb_report")
    ap.add_argument("--models", default="", help="models to compare (default: all with results)")
    ap.add_argument("--min-pages", type=int, default=30,
                    help="models with fewer scored pages are left out of the common-subset comparison")
    ap.add_argument("--download-images", action="store_true", help="fetch test images for thumbnails")
    ap.add_argument("--author", default="Student name -- Student ID")
    ap.add_argument("--subset", type=int, default=SUBSET_SIZE,
                    help=f"fixed evaluation subset used by the runs (first N pages of the seeded stratified "
                         f"order; default {SUBSET_SIZE}, 0 = all 9,000); results outside it are ignored")
    a = ap.parse_args()

    style()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dirs = [Path(p) for p in a.results.split(",") if p]
    data_root = Path(a.data_root)
    prepare_data(data_root, kinds=("gt", "img") if a.download_images else ("gt",))

    df = load_results(dirs)
    infos = load_infos(dirs)
    manifest = find_manifest(dirs, data_root).sort_values("order").reset_index(drop=True)
    n_test = len(manifest)
    if a.subset and a.subset > 0:
        manifest = manifest.head(a.subset).reset_index(drop=True)
    n_before = len(df)
    df = df[df.uid.isin(set(manifest.uid))].reset_index(drop=True)
    print(f"fixed evaluation subset: {len(manifest):,} of {n_test:,} test pages "
          f"({manifest.category.value_counts().to_dict()}); ignored {n_before - len(df):,} results outside it")
    if df.empty:
        raise SystemExit("No results inside the evaluation subset — was --subset the same as in the runs?")
    manifest, df = refresh_meta(manifest), refresh_meta(df)
    df = rescore(df, data_root)
    img_stats = find_image_stats(dirs)
    present = model_order(df.model.unique())
    if a.models:
        present = [m for m in model_order(a.models.split(",")) if m in present]
    cov = coverage_table(df, present, len(manifest))
    cov.to_csv(out / "coverage.csv", index=False)
    compared = [m for m in present if (df[(df.model == m)].ok.sum() >= a.min_pages)]
    dropped = sorted(set(present) - set(compared))
    common, uids = common_subset(df, compared)
    print(cov.to_string(index=False))
    print(f"common subset: {len(uids):,} pages across {len(compared)} models; dropped (too few pages): {dropped}")
    if not len(uids):
        raise SystemExit("Empty common subset — check coverage.csv / --min-pages / --models")

    # ---------- tables ----------
    overall = summarize(common, ["model"])
    overall["display"] = overall.model.map(display)
    overall["family"] = overall.model.map(family)
    num = lambda s: pd.to_numeric(s, errors="coerce")  # noqa: E731
    overall["size_mb"] = num(overall.model.map(lambda m: infos.get(m, {}).get("weights_mb")))
    overall["params_m"] = num(overall.model.map(
        lambda m: infos.get(m, {}).get("params_m", MODELS[m].get("params_m"))))
    overall["peak_gpu_gb"] = num(overall.model.map(lambda m: infos.get(m, {}).get("peak_gpu_mem_gb")))
    overall = overall.set_index("model").loc[compared].reset_index()
    by_region = summarize(common, ["model", "category"])
    by_type = summarize(common, ["model", "occlusion_type"])
    by_density = summarize(common, ["model", "occlusion_density"])
    all_pages = summarize(df[df.ok & df.model.isin(present)], ["model"])
    for name, t in (("overall_common", overall), ("by_region", by_region), ("by_occlusion_type", by_type),
                    ("by_density", by_density), ("overall_all_scored_pages", all_pages)):
        t.to_csv(out / f"{name}.csv", index=False)
    json.dump(infos, open(out / "model_info.json", "w"), indent=2)

    stats, type_counts, dens_counts = dataset_stats(manifest, data_root, img_stats)
    type_counts.to_csv(out / "dataset_occlusion_types.csv")
    dens_counts.to_csv(out / "dataset_densities.csv")
    json.dump(stats, open(out / "dataset_stats.json", "w"), indent=2, default=float)

    # ---------- figures ----------
    piv_type, piv_den = fig_robustness(common, compared, out)
    fig_region(by_region, compared, out)
    fig_efficiency(overall, infos, out)

    # ---------- qualitative ----------
    examples, shown = pick_examples(common, overall, data_root)
    thumbs = save_thumbnails(examples, data_root, out)
    with open(out / "qualitative.md", "w", encoding="utf-8") as f:
        for i, ex in enumerate(examples, 1):
            f.write(f"## Example {i} — {ex['label']}: `{ex['uid']}`\n\n")
            f.write(f"*Region:* {ex['category']} · *occlusion:* {ex['occlusion_type']} · "
                    f"*density:* {ex['occlusion_density']}\n\n**Why:** {ex['explanation']}\n\n")
            f.write(f"**GT (first 120 words):** {ex['gt_head']}\n\n")
            for m in shown:
                mt = ex["metrics"][m]
                f.write(f"**{display(m)}** (CER {mt['cer']:.3f}, F1 {mt['f1']:.3f}): {ex['pred_head'][m]}\n\n")
    json.dump(examples, open(out / "qualitative.json", "w"), indent=2, default=str)

    # ---------- derived findings for the text ----------
    o = overall.set_index("model")
    best_f1 = o.f1.idxmax()
    best_cer = o.cer.idxmin()
    fastest = o.latency.idxmin()
    slowest = o.latency.idxmax()
    fam = overall.groupby("family")[["cer", "wer", "f1", "latency"]].mean()
    reg = by_region.pivot(index="model", columns="category", values="f1").reindex(compared)
    has_both = all(c in reg.columns for c in CATEGORIES)
    if has_both:
        reg["delta"] = reg["nontext"] - reg["text"]
    type_mean = piv_type.mean().sort_values()
    hardest, easiest = type_mean.index[0], type_mean.index[-1]
    den_cols = [c for c in piv_den.columns if density_key(c)[0] == 0 and c != "n/a"]
    den_trend = (piv_den[den_cols[-1]] - piv_den[den_cols[0]]).mean() if len(den_cols) > 1 else float("nan")
    front = pareto([(m, o.loc[m, "latency"], o.loc[m, "f1"]) for m in compared])
    faster = [m for m in front if m != best_f1 and o.loc[m, "latency"] * 5 <= o.loc[best_f1, "latency"]]
    tradeoff = max(faster, key=lambda m: o.loc[m, "f1"]) if faster else best_f1
    trunc = {m: o.loc[m, "truncated_pct"] for m in compared if family(m) == "VLM"}
    loops = {m: o.loc[m, "loop_stopped_pct"] for m in compared
             if family(m) == "VLM" and o.loc[m, "loop_stopped_pct"] > 0}
    gpu_names = sorted({str(v.get("device")) for m, v in infos.items()
                        if m in compared and v.get("device") and not str(v.get("device")).startswith("cpu")})
    findings = {
        "best_f1": best_f1, "best_cer": best_cer, "fastest": fastest, "slowest": slowest,
        "hardest_type": hardest, "easiest_type": easiest, "density_trend_f1": den_trend,
        "pareto": front, "tradeoff": tradeoff, "common_pages": len(uids), "dropped_models": dropped,
        "eval_pages": len(manifest), "test_pages": n_test,
        "eval_by_region": manifest.category.value_counts().to_dict(),
        "family_means": fam.to_dict(), "truncated_pct": trunc, "loop_stopped_pct": loops,
    }
    json.dump(findings, open(out / "findings.json", "w"), indent=2, default=float)

    # ---------- LaTeX ----------
    write_report(out, a.author, stats, type_counts, overall, by_region, reg if has_both else None, compared,
                 cov, common, examples, shown, thumbs, findings, fam, infos, gpu_names, type_mean, piv_den)
    print(f"\nreport written to {out / 'report.tex'} (+ figures, CSVs, qualitative.md)")


def write_report(out, author, stats, type_counts, overall, by_region, reg, compared, cov, common, examples,
                 shown, thumbs, F, fam, infos, gpu_names, type_mean, piv_den):
    o = overall.set_index("model")
    D = display
    n_common = F["common_pages"]
    n_text = int((common.drop_duplicates("uid").category == "text").sum())
    n_nontext = n_common - n_text

    # Table: dataset statistics
    def sv(cat, key, nd=0):
        v = stats[cat].get(key)
        return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:,.{nd}f}"

    top_sem = list(stats["all"]["sem_share"].items())[:4]
    ds_rows = [
        ["Pages"] + [sv(c, "pages") for c in ("text", "nontext", "all")],
        ["Occlusion types"] + [sv(c, "types") for c in ("text", "nontext", "all")],
        ["Density levels"] + [sv(c, "densities") for c in ("text", "nontext", "all")],
        ["GT tokens / page (mean $\\pm$ sd)"] +
        [f"{sv(c, 'tokens_mean')} $\\pm$ {sv(c, 'tokens_std')}" for c in ("text", "nontext", "all")],
        ["GT characters / page (mean)"] + [sv(c, "chars_mean") for c in ("text", "nontext", "all")],
    ]
    if "img_w" in stats["all"]:
        ds_rows.append(["Image size, median (px)"] +
                       [f"{sv(c, 'img_w')}$\\times${sv(c, 'img_h')}" if "img_w" in stats[c] else "--"
                        for c in ("text", "nontext", "all")])
    for k, _ in top_sem:
        ds_rows.append([f"Share of \\textit{{{tex(k)}}} tokens (\\%)"] +
                       [f"{stats[c]['sem_share'].get(k, 0):.1f}" for c in ("text", "nontext", "all")])
    t_dataset = latex_table(["", "Text-region", "Non-text-region", "Total"], ds_rows, "lrrr",
                            f"Statistics of the fixed evaluation subset ({F['eval_pages']:,} of the "
                            f"{F['test_pages']:,} OPRB test pages; computed from the clean-page GT annotations).",
                            "tab:data")
    types_str = ", ".join(f"{tex(t.replace('_', ' '))} ({int(type_counts.loc[t].sum()):,})"
                          for t in type_counts.sum(axis=1).sort_values(ascending=False).index)

    # Table: models
    m_rows = []
    for m in compared:
        inf = infos.get(m, {})
        params = inf.get("params_m", MODELS[m].get("params_m"))
        m_rows.append([tex(D(m)), MODELS[m]["family"], fnum(params, 0) if params else "--",
                       fnum(inf.get("weights_mb"), 0) if inf.get("weights_mb") else "--",
                       tex(MODELS[m]["resolution"]),
                       fnum(inf.get("peak_gpu_mem_gb"), 1) if inf.get("peak_gpu_mem_gb") else "CPU",
                       str(int(common[common.model == m].batch_size.median()))])
    t_models = latex_table(["Model", "Type", "Params (M)", "Weights (MB)", "Input resolution",
                            "Peak GPU (GB)", "Batch"], m_rows, "llrrlrr",
                           "Evaluated models (pretrained weights, zero-shot). Params measured at load time; Weights = size of "
                           "the downloaded checkpoint (NF4 is quantised from it at load time, see Peak GPU).",
                           "tab:models")

    # Table: main results
    cols = [("cer", False), ("wer", False), ("precision", True), ("recall", True), ("f1", True),
            ("corpus_cer", False), ("f1_len", True), ("latency", False)]
    colvals = {c: bold_best([o.loc[m, c] for m in compared], hb, 2 if c == "latency" else 3) for c, hb in cols}
    r_rows = []
    for i, m in enumerate(compared):
        r_rows.append([tex(D(m))] + [colvals[c][i] for c, _ in cols] +
                      [fnum(o.loc[m, "truncated_pct"], 1) if family(m) == "VLM" else "--"])
    t_main = latex_table(
        ["Model", "CER$\\downarrow$", "WER$\\downarrow$", "P$\\uparrow$", "R$\\uparrow$", "F1$\\uparrow$",
         "cCER$\\downarrow$", "F1$_{len}\\uparrow$", "s/page$\\downarrow$", "Trunc.\\%"],
        r_rows, "lrrrrrrrrr",
        f"Results on the common subset ({n_common:,} pages: {n_text:,} text-region, {n_nontext:,} "
        "non-text-region). CER/WER/P/R/F1 are page-level macro means; cCER is corpus-level CER; "
        "F1$_{len}$ ignores punctuation/symbols; s/page is amortised wall-clock time per image.",
        "tab:main")

    # Table: region comparison
    t_region = ""
    if reg is not None:
        rg = by_region.set_index(["model", "category"])
        rows = []
        for m in compared:
            g = lambda c, k: rg.loc[(m, c), k] if (m, c) in rg.index else float("nan")  # noqa: E731
            rows.append([tex(D(m)), fnum(g("text", "cer")), fnum(g("nontext", "cer")), fnum(g("text", "wer")),
                         fnum(g("nontext", "wer")), fnum(g("text", "f1")), fnum(g("nontext", "f1")),
                         f"{reg.loc[m, 'delta']:+.3f}"])
        t_region = latex_table(
            ["Model", "CER$_{T}$", "CER$_{N}$", "WER$_{T}$", "WER$_{N}$", "F1$_{T}$", "F1$_{N}$",
             "$\\Delta$F1$_{N-T}$"], rows, "lrrrrrrr",
            "Text-region (T) vs.\\ non-text-region (N) occlusions on the common subset.", "tab:region")

    # Qualitative table
    q_rows = []
    for i, ex in enumerate(examples, 1):
        head = (f"\\textbf{{Ex.{i} {tex(ex['label'])}}} -- {tex(ex['category'])} region, "
                f"{tex(ex['occlusion_type'].replace('_', ' '))}, density {tex(ex['occlusion_density'])}")
        q_rows.append(f"\\multicolumn{{2}}{{p{{0.97\\linewidth}}}}{{{head}}} \\\\")
        q_rows.append(f"GT & {tex(' '.join(ex['gt']))} \\\\")
        for m in shown:
            words = " ".join(("\\textcolor{errred}{" + tex(w) + "}") if err else tex(w)
                             for w, err in ex["hyp"][m][:40])
            mt = ex["metrics"][m]
            q_rows.append(f"{tex(D(m))} {{\\scriptsize(F1 {mt['f1']:.2f})}} & {words} \\\\")
        q_rows.append(f"\\multicolumn{{2}}{{p{{0.97\\linewidth}}}}{{\\textit{{Why:}} {tex(ex['explanation'])}}} "
                      "\\\\ \\midrule")
    if q_rows:
        q_rows[-1] = q_rows[-1].replace("\\\\ \\midrule", "\\\\")
    t_qual = "\n".join([
        "\\begin{table}[t]", "\\centering", "\\scriptsize",
        "\\caption{Qualitative examples (normalised text; aligned excerpt of the GT and predictions; "
        "\\textcolor{errred}{red} = substituted/inserted words, \\_ = deleted GT word).}",
        "\\label{tab:qual}", "\\begin{tabular}{p{0.2\\linewidth}p{0.74\\linewidth}}", "\\toprule",
        *q_rows, "\\bottomrule", "\\end{tabular}", "\\end{table}"])
    fig_thumbs = ""
    if thumbs:
        w = 0.95 / len(thumbs)
        subs = "\\hfill".join(f"\\begin{{minipage}}{{{w:.2f}\\linewidth}}\\centering"
                              f"\\includegraphics[width=\\linewidth,height=4.2cm,keepaspectratio]{{{t}}}"
                              f"\\\\{{\\scriptsize Ex.{i + 1}}}\\end{{minipage}}" for i, t in enumerate(thumbs))
        fig_thumbs = ("\\begin{figure}[t]\\centering" + subs +
                      "\\caption{Occluded input pages of the qualitative examples.}\\label{fig:thumbs}\\end{figure}")

    # ---------- narrative (auto-generated from the numbers) ----------
    def mv(m, k, nd=3):
        return fnum(o.loc[m, k], nd)

    fam_txt = ""
    if {"OCR", "VLM"} <= set(fam.index):
        fam_txt = (f"Averaged per family, the OCR pipelines reach CER {fnum(fam.loc['OCR', 'cer'])} / "
                   f"F1 {fnum(fam.loc['OCR', 'f1'])} and the VLMs CER {fnum(fam.loc['VLM', 'cer'])} / "
                   f"F1 {fnum(fam.loc['VLM', 'f1'])}, at {fnum(fam.loc['OCR', 'latency'], 2)} vs "
                   f"{fnum(fam.loc['VLM', 'latency'], 2)} s/page. ")
    region_txt = ""
    if reg is not None:
        d = reg["delta"]
        region_txt = (
            f"Every score in Table~\\ref{{tab:region}} is computed against the clean-page GT, so text that is "
            f"physically hidden cannot be recovered by a faithful reader. On average F1 is "
            f"{abs(d.mean()):.3f} {'higher' if d.mean() > 0 else 'lower'} on non-text-region occlusions than on "
            f"text-region occlusions. The largest gap is for {tex(D(d.idxmax()))} ($\\Delta$F1 = {d.max():+.3f}) "
            f"and the smallest for {tex(D(d.idxmin()))} ({d.min():+.3f}). "
            "Non-text occluders mostly cover figures, tables and equations, so the running text stays legible; "
            "the remaining errors there come from equation/table tokens and reading order.")
    trend = F["density_trend_f1"]
    den_txt = ""
    if not math.isnan(trend):
        dc = [c for c in piv_den.columns if c != "n/a"]
        no_den = sorted(common[common.occlusion_density == "n/a"].occlusion_type.unique())
        no_den_txt = (f"; {' and '.join(tex(t.replace('_', ' ')) for t in no_den)} pages have no density level"
                      if no_den else "")
        den_txt = (f"Going from the lowest to the highest density level ({density_label(dc[0])} $\\to$ "
                   f"{density_label(dc[-1])}{no_den_txt}), "
                   f"mean F1 changes by {trend:+.3f} on average across models. ")
    trunc_txt = ""
    if F["truncated_pct"]:
        trunc_txt = ("Output-length limits matter for VLMs: " + ", ".join(
            f"{tex(D(m))} {v:.1f}\\%" for m, v in F["truncated_pct"].items()) +
            " of pages hit the token limit (Florence-2 cannot exceed 1,024 decoder tokens, which is shorter "
            "than many dense arXiv pages), and greedy decoding can also enter repetition loops that "
            "end the same way. Both cut recall.")
    if F.get("loop_stopped_pct"):
        trunc_txt += (" A sequence stuck repeating the same span (period $\\le$100 tokens, $\\ge$128 tokens) "
                      "was stopped early instead of running to the limit; this affected " + ", ".join(
                          f"{tex(D(m))} {v:.1f}\\%" for m, v in F["loop_stopped_pct"].items()) +
                      " of pages. Its transcript keeps everything up to the loop plus the detected repeats, "
                      "instead of repeating the span until the token limit.")
    front_txt = ", ".join(tex(D(m)) for m in F["pareto"])
    region_concl = ""
    if reg is not None:
        k = int((reg["delta"] > 0).sum())
        region_concl = (f"For {k} of {len(reg)} models, F1 is lower on text-region occlusions than on "
                        "non-text-region occlusions. ")
    gpu_txt = tex(", ".join(gpu_names)) if gpu_names else "a Kaggle T4 GPU"
    cpu_models = [m for m in compared if str(infos.get(m, {}).get("device", MODELS[m].get("device", ""))
                                             ).startswith("cpu")]
    gpu_models = [m for m in compared if m not in cpu_models]
    dev_txt = ""
    if gpu_models:
        dev_txt += (f"{', '.join(tex(D(m)) for m in gpu_models)} ran on {gpu_txt} (one worker per GPU). ")
    if cpu_models:
        dev_txt += (f"{', '.join(tex(D(m)) for m in cpu_models)} do not need a GPU and ran on the Kaggle CPU "
                    "(4 vCPUs, one single-threaded worker per core). Their s/page is therefore the time for one "
                    "page on \\emph{one CPU core}, while VLM s/page is per T4 GPU. ")
    ratio = (o.loc[F["slowest"], "latency"] / o.loc[F["fastest"], "latency"]
             if o.loc[F["fastest"], "latency"] > 0 else float("nan"))
    span_txt = ("more than an order of magnitude" if ratio >= 10 else f"a factor of {ratio:.1f}")
    hw_txt = (f"Note the hardware difference: {', '.join(tex(D(m)) for m in cpu_models)} need no GPU at all, "
              "which matters for deployment as much as raw speed. " if cpu_models else "")

    intro = (
        "Optical character recognition on real documents must cope with \\emph{occlusions}: ink blots, "
        "scribbles, stamps, dust and correction fluid that partially hide the text. This report evaluates "
        f"{len(compared)} lightweight pretrained recognisers, comprising "
        f"{sum(family(m) == 'OCR' for m in compared)} classical detector--recogniser OCR pipelines and "
        f"{sum(family(m) == 'VLM' for m in compared)} vision--language models (VLMs), on the test split of the "
        "Occluded Pages Restoration Benchmark (OPRB). No model is trained or fine-tuned on OPRB. We measure "
        "recognition accuracy (CER, WER, token precision/recall/F1), robustness to the type, density and "
        "location (text vs.\\ non-text region) of the occlusion, and computational cost (time per page, "
        "model size, GPU memory), and identify the most suitable models for occluded document text.")
    data_txt = (
        "OPRB is built from DocBank arXiv pages with synthetic occlusions. The test split has 9,000 "
        "pages: 6,000 with occluders on text regions and 3,000 with occluders on non-text regions "
        "(figures, tables, equations). "
        + (f"Because of the compute budget, all models are evaluated on the same fixed subset of "
           f"{F['eval_pages']:,} pages ({F['eval_by_region'].get('text', 0):,} text-region, "
           f"{F['eval_by_region'].get('nontext', 0):,} non-text-region), drawn once by a seeded random "
           "sample stratified by region and occlusion type, so it keeps the proportions of the full split. "
           if F["eval_pages"] < F["test_pages"] else "")
        + "Only the occluded images (\\texttt{test/*/img}) are given to the "
        "models. The clean-page token annotations (\\texttt{test/*/gt}) are used only for scoring: "
        "tokens are joined in annotation order to form the reference transcript. "
        f"Occlusion types (pages): {types_str}. Table~\\ref{{tab:data}} summarises the evaluated pages.")
    ocr_m = [m for m in compared if family(m) == "OCR"]
    vlm_m = [m for m in compared if family(m) == "VLM"]
    models_txt = ""
    if ocr_m:
        models_txt += ("\\textbf{OCR pipelines} detect text lines or words and then recognise each crop. "
                       + " ".join(f"\\emph{{{tex(D(m))}}}: {tex(MODELS[m]['note'])}" for m in ocr_m)
                       + " Detector outputs (EasyOCR, docTR, PaddleOCR) are put into reading order by one "
                         "shared column-aware heuristic; Tesseract uses its own layout analysis. ")
    if vlm_m:
        models_txt += ("\\textbf{VLMs} generate the transcript directly from the page image. "
                       + " ".join(f"\\emph{{{tex(D(m))}}}: {tex(MODELS[m]['note'])}" for m in vlm_m)
                       + " All VLMs use greedy decoding. Chat VLMs receive the fixed prompt: "
                         f"\\textit{{``{tex(OCR_PROMPT)}''}}")
    setup_txt = (
        f"All models ran zero-shot on Kaggle. {dev_txt}Every page goes through end-to-end inference: "
        "image loading, detection or vision encoding, and decoding. Time per page is amortised over the "
        "batch and excludes model loading and one warm-up page. "
        "Text is normalised with NFKC, case folding and whitespace collapsing before scoring. "
        "CER and WER are Levenshtein distances divided by the reference length. P/R/F1 compare the bags of "
        "words of the prediction and the reference, so they do not depend on word order. "
        + (f"Every model processed all {n_common:,} pages of the evaluation subset, so all comparisons use the "
           "same pages. " if n_common == F["eval_pages"] else
           f"Models are compared on the {n_common:,} pages of the {F['eval_pages']:,}-page evaluation subset "
           "that every model processed successfully. ") + fam_txt)
    results_txt = (
        f"\\textbf{{Overall.}} {tex(D(F['best_f1']))} has the highest token F1 ({mv(F['best_f1'], 'f1')}) "
        f"and {tex(D(F['best_cer']))} the lowest CER ({mv(F['best_cer'], 'cer')}) "
        "(Table~\\ref{tab:main}). CER/WER above 1 can occur when a model inserts many words that are not in "
        "the reference. The gap between CER and the lenient F1$_{len}$ shows how much of the error comes from "
        "punctuation, mathematical symbols and formatting (e.g.\\ markdown or LaTeX emitted by VLMs) rather "
        "than wrong words. " + trunc_txt)
    robust_txt = (
        f"\\textbf{{Robustness.}} {region_txt} Figure~\\ref{{fig:robust}}a shows that "
        f"\\textit{{{tex(F['hardest_type'].replace('_', ' '))}}} is the hardest occlusion type (mean F1 "
        f"{type_mean.iloc[0]:.3f} across models) and \\textit{{{tex(F['easiest_type'].replace('_', ' '))}}} "
        f"the easiest ({type_mean.iloc[-1]:.3f}). {opacity_txt}" + den_txt +
        "Detector-based pipelines tend to drop occluded words or split lines, which lowers recall. "
        "Generative VLMs can complete partly hidden words from context, but they can also hallucinate or "
        "repeat text, which lowers precision.")
    opaque = [t for t in ("White_Whitener", "Black_Ink", "White_Burnt") if t in type_mean.index]
    translucent = [t for t in ("Through_Dust", "Through_Stamp") if t in type_mean.index]
    opacity_txt = ""
    if opaque and translucent:
        f_op, f_tr = type_mean[opaque].mean(), type_mean[translucent].mean()
        opacity_txt = (
            f"Opaque occluders (ink, whitener, burn marks) give a mean F1 of {f_op:.3f} and translucent ones "
            f"(dust, stamps) {f_tr:.3f}, "
            + ("consistent with opaque occluders hiding characters completely while translucent ones leave "
               "strokes that can still be read. " if f_op < f_tr else
               "so in this benchmark the occluder's opacity is not what makes a page hard. "))
    quant_txt = ""
    q4, q16 = "qwen2_5_vl_3b", "qwen2_5_vl_3b_fp16"
    if q4 in compared and q16 in compared:
        def mem(m):
            v = o.loc[m, "peak_gpu_gb"] if "peak_gpu_gb" in o.columns else float("nan")
            return f", {fnum(v, 1)} GB peak GPU memory" if pd.notna(v) else ""
        df1 = o.loc[q4, "f1"] - o.loc[q16, "f1"]
        quant_txt = (
            " \\textbf{Quantisation.} The same Qwen2.5-VL-3B checkpoint was run with NF4 4-bit weights "
            f"(F1 {mv(q4, 'f1')}, CER {mv(q4, 'cer')}, {mv(q4, 'latency', 2)} s/page{mem(q4)}) and with the "
            f"original FP16 weights (F1 {mv(q16, 'f1')}, CER {mv(q16, 'cer')}, {mv(q16, 'latency', 2)} "
            f"s/page{mem(q16)}): NF4 changes F1 by {df1:+.3f} and runs "
            f"{o.loc[q4, 'latency'] / max(o.loc[q16, 'latency'], 1e-9):.2f}$\\times$ the FP16 time per page.")
        ls = common.groupby("model").loop_stop_on.mean()
        if abs(ls.get(q4, 0) - ls.get(q16, 0)) > 0.5:
            on, off = (q16, q4) if ls.get(q16, 0) > ls.get(q4, 0) else (q4, q16)
            quant_txt += (
                f" Caveat: only the {'FP16' if on == q16 else 'NF4'} run used the repetition-loop stop, so the "
                f"{'NF4' if off == q4 else 'FP16'} run let looping pages run to the token limit "
                f"({fnum(o.loc[off, 'truncated_pct'], 1)}\\% vs.\\ {fnum(o.loc[on, 'truncated_pct'], 1)}\\% truncated); "
                "part of the time and accuracy gap comes from this rather than from quantisation.")
    eff_txt = (
        f"\\textbf{{Efficiency.}} {tex(D(F['fastest']))} is the fastest model ({mv(F['fastest'], 'latency', 2)} "
        f"s/page) and {tex(D(F['slowest']))} the slowest ({mv(F['slowest'], 'latency', 2)} s/page), so time per "
        f"page spans {span_txt} (Figure~\\ref{{fig:eff}}). {hw_txt}VLM time grows with the "
        "number of generated tokens, i.e.\\ with the amount of text on the page; detector--recogniser "
        f"pipelines scale with the number of text lines. The accuracy/time Pareto front contains: {front_txt}."
        + quant_txt)
    concl = (
        f"Across {n_common:,} common occluded test pages, {tex(D(F['best_f1']))} gives the best "
        f"recognition accuracy (F1 {mv(F['best_f1'], 'f1')}, CER {mv(F['best_f1'], 'cer')}). "
        + (f"{tex(D(F['tradeoff']))} offers the best accuracy/speed trade-off (F1 {mv(F['tradeoff'], 'f1')} at "
           f"{mv(F['tradeoff'], 'latency', 2)} s/page) and is preferable for high-throughput processing. "
           if F["tradeoff"] != F["best_f1"] else "It is also on the accuracy/time Pareto front. ")
        + region_concl
        + f"The hardest occlusion type is \\textit{{{tex(F['hardest_type'].replace('_', ' '))}}}. "
        + "Because hidden text is scored against the clean "
          "page, the reported recall is a measure of full-page text \\emph{recovery}. "
        + (f"Recommendation: use {tex(D(F['best_f1']))} when accuracy matters most and "
           f"{tex(D(F['tradeoff']))} under latency or memory constraints. "
           if F["tradeoff"] != F["best_f1"] else
           f"Recommendation: {tex(D(F['best_f1']))} is both the most accurate and an efficient choice. ")
        + "A natural next step would be to combine OCR (for precise visible text) with a "
          "VLM that fills in occluded words.")

    doc = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=1.7cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,microtype,booktabs,graphicx,xcolor,amsmath,caption}
\usepackage[hidelinks]{hyperref}
\definecolor{errred}{HTML}{C2281F}
\captionsetup{font=small,labelfont=bf,skip=3pt}
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}
\setlength{\floatsep}{6pt plus 2pt minus 2pt}
\setlength{\parskip}{2pt}
\title{\vspace{-1.2cm}Lightweight OCR and Vision--Language Models\\on Occluded Document Images (OPRB)}
\author{<<AUTHOR>>}
\date{}
\begin{document}
\maketitle
\vspace{-1cm}
\section{Introduction}
<<INTRO>>

\section{Dataset Statistics}
<<DATA>>

<<T_DATA>>

\section{Model Descriptions}
<<MODELS>>

<<T_MODELS>>

\section{Experimental Results}
\textbf{Setup.} <<SETUP>>

<<T_MAIN>>

<<RESULTS>>

<<T_REGION>>

<<ROBUST>>

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{fig_robustness.pdf}
\caption{Robustness: token F1 per occlusion type (a) and density level (b) on the common subset.}
\label{fig:robust}
\end{figure}

<<EFF>>

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{fig_efficiency.pdf}
\caption{Accuracy--efficiency trade-off: F1 vs.\ time per page (a) and vs.\ weight size (b).}
\label{fig:eff}
\end{figure}

\textbf{Qualitative examples.} Table~\ref{tab:qual} shows aligned excerpts for a success, a failure and a
case where OCR and VLM disagree, each with a short explanation<<THUMBREF>>.

<<T_QUAL>>

<<F_THUMBS>>

\section{Conclusion}
<<CONCL>>

\end{document}
"""
    rep = {
        "<<AUTHOR>>": tex(author), "<<INTRO>>": intro, "<<DATA>>": data_txt, "<<T_DATA>>": t_dataset,
        "<<MODELS>>": models_txt, "<<T_MODELS>>": t_models, "<<SETUP>>": setup_txt, "<<T_MAIN>>": t_main,
        "<<RESULTS>>": results_txt, "<<T_REGION>>": t_region, "<<ROBUST>>": robust_txt, "<<EFF>>": eff_txt,
        "<<T_QUAL>>": t_qual, "<<F_THUMBS>>": fig_thumbs, "<<CONCL>>": concl,
        "<<THUMBREF>>": " (input pages in Figure~\\ref{fig:thumbs})" if thumbs else "",
    }
    for k, v in rep.items():
        doc = doc.replace(k, v)
    (out / "report.tex").write_text(doc, encoding="utf-8")


if __name__ == "__main__":
    main()
