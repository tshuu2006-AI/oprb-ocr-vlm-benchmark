#!/usr/bin/env python3
"""Compute every number used by the Vietnamese report from ../oprb_report/per_page_<model>.csv
(pure Python: no pandas/numpy needed). Writes stats.json next to this file."""
import csv, json, math, random, statistics as st
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
# per-page scores: the placeholder-free re-scoring of oprb_97 (extras/rescored/) if present, else the old oprb_report/
SRC = HERE / "extras" / "rescored" if (HERE / "extras" / "rescored").exists() else HERE.parent / "oprb_report"
MODELS = ["tesseract", "easyocr", "doctr", "paddleocr", "florence2", "qwen2_5_vl_3b"]  # FP16 Qwen excluded
NUM = ["ref_words", "hyp_words", "cer", "wer", "precision", "recall", "f1", "f1_len", "latency_sec", "gen_tokens",
       "precision_len", "recall_len", "cer_len", "wer_len", "batch_size", "skew_deg"]  # the last ones are optional


def load(m):
    rows = []
    for r in csv.DictReader(open(SRC / f"per_page_{m}.csv")):
        for k in NUM:
            r[k] = float(r[k]) if r.get(k) not in (None, "", "nan", "NaN", "None") else None
        for k in ("truncated", "loop_stopped"):
            r[k] = r[k] == "True"
        rows.append(r)
    return rows


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def agg(rows):
    lat = [r["latency_sec"] for r in rows if r["latency_sec"] is not None]
    ratio = [r["hyp_words"] / max(r["ref_words"], 1) for r in rows]
    return {"n": len(rows), "cer": mean(r["cer"] for r in rows), "wer": mean(r["wer"] for r in rows),
            "p": mean(r["precision"] for r in rows), "r": mean(r["recall"] for r in rows),
            "f1": mean(r["f1"] for r in rows), "f1_len": mean(r["f1_len"] for r in rows),
            "p_len": mean(r["precision_len"] for r in rows), "r_len": mean(r["recall_len"] for r in rows),
            "f1_median": st.median(r["f1"] for r in rows), "cer_median": st.median(r["cer"] for r in rows),
            "lat": mean(lat), "lat_median": st.median(lat) if lat else None,
            "lat_p90": st.quantiles(lat, n=10)[-1] if len(lat) > 10 else None,
            "trunc_pct": 100 * mean(r["truncated"] for r in rows),
            "empty_pct": 100 * mean(r["hyp_words"] == 0 for r in rows),
            "under_pct": 100 * mean(x < 0.25 for x in ratio), "over_pct": 100 * mean(x > 2 for x in ratio),
            "ratio_median": st.median(ratio),
            "gen_tokens_median": st.median([r["gen_tokens"] for r in rows if r["gen_tokens"] is not None])
            if any(r["gen_tokens"] is not None for r in rows) else None}


def split_hardware(rows, min_ratio=3.0, min_share=0.05):
    """A model run in several Kaggle sessions on different hardware (docTR rev 2: CPU workers with 1 thread each and
    one T4) has a bimodal per-page latency with an empty gap. Split at the largest gap between consecutive sorted
    latencies if it is >= min_ratio x wide and both sides hold >= min_share of the pages -> (slow rows, fast rows);
    None for a run on a single kind of hardware."""
    lat = sorted(r["latency_sec"] for r in rows if r["latency_sec"] is not None)
    if len(lat) < 20:
        return None
    lo, hi = int(min_share * len(lat)), int((1 - min_share) * len(lat))
    gap, i = max(((lat[i + 1] / max(lat[i], 1e-9), i) for i in range(lo, hi)), default=(0, 0))
    if gap < min_ratio:
        return None
    cut = (lat[i] * lat[i + 1]) ** 0.5
    return ([r for r in rows if r["latency_sec"] is not None and r["latency_sec"] >= cut],
            [r for r in rows if r["latency_sec"] is not None and r["latency_sec"] < cut])


def boot_ci(v, n_boot=1000, seed=0):
    rng = random.Random(seed)
    n = len(v)
    means = sorted(sum(v[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


data = {m: load(m) for m in MODELS}
uids = set.intersection(*(set(r["uid"] for r in rows) for rows in data.values()))
out = {"common_pages": len(uids), "models": {}}
for m, rows in data.items():
    rows = [r for r in rows if r["uid"] in uids]
    s = agg(rows)
    s["f1_ci"] = boot_ci([r["f1"] for r in rows])
    s["f1_len_ci"] = boot_ci([r["f1_len"] for r in rows])
    s["f1_zero_pages"] = sum(r["f1"] == 0 for r in rows)
    s["empty_pages"] = sum(r["hyp_words"] == 0 for r in rows)
    s["empty_max_ref"] = max([r["ref_words"] for r in rows if r["hyp_words"] == 0], default=None)
    s["by_region"] = {c: agg([r for r in rows if r["category"] == c]) for c in ("text", "nontext")}
    s["by_type"] = {t: agg([r for r in rows if r["occlusion_type"] == t])["f1"]
                    for t in sorted({r["occlusion_type"] for r in rows})}
    s["by_type_cer"] = {t: agg([r for r in rows if r["occlusion_type"] == t])["cer"]
                        for t in sorted({r["occlusion_type"] for r in rows})}
    s["by_type_cer_median"] = {t: agg([r for r in rows if r["occlusion_type"] == t])["cer_median"]
                               for t in sorted({r["occlusion_type"] for r in rows})}
    s["by_density"] = {d: agg([r for r in rows if r["occlusion_density"] == d])["f1"]
                       for d in sorted({r["occlusion_density"] for r in rows})}
    s["by_type_len"] = {t: agg([r for r in rows if r["occlusion_type"] == t])["f1_len"]
                        for t in sorted({r["occlusion_type"] for r in rows})}
    # mixed hardware (see split_hardware): the CPU time of an OCR engine is the one comparable with the other OCR
    # engines -> "lat" = slow (CPU) part, the fast (GPU) part is reported separately; accuracy uses every page
    hwsplit = split_hardware(rows)
    if hwsplit:
        slow, fast = hwsplit
        ls_, lf_ = [r["latency_sec"] for r in slow], [r["latency_sec"] for r in fast]
        s.update(lat_mixed=s["lat"], lat=mean(ls_), lat_median=st.median(ls_), lat_gpu=mean(lf_),
                 lat_gpu_median=st.median(lf_), n_cpu=len(slow), n_gpu=len(fast),
                 f1_cpu=mean(r["f1"] for r in slow), f1_gpu=mean(r["f1"] for r in fast))
        print(f"{m}: mixed hardware -> {len(slow)} slow pages ({s['lat']:.2f} s) / {len(fast)} fast pages "
              f"({s['lat_gpu']:.2f} s)")
    # GT length bins (terciles of GT words): does accuracy drop on dense pages?
    out["models"][m] = s
    data[m] = rows

# dataset statistics (GT length per page is model independent -> take it from one model)
pages = {r["uid"]: r for r in data["tesseract"]}
ds = {"by_region": {}, "type_region": defaultdict(dict), "density_region": defaultdict(dict)}
for c in ("text", "nontext"):
    w = [r["ref_words"] for r in pages.values() if r["category"] == c]
    ds["by_region"][c] = {"pages": len(w), "words_mean": mean(w), "words_sd": st.pstdev(w),
                          "words_median": st.median(w), "words_min": min(w), "words_max": max(w)}
w = [r["ref_words"] for r in pages.values()]
ds["all"] = {"pages": len(w), "words_mean": mean(w), "words_sd": st.pstdev(w), "words_median": st.median(w),
             "words_total": sum(w)}
for r in pages.values():
    ds["type_region"][r["occlusion_type"]][r["category"]] = ds["type_region"][r["occlusion_type"]].get(r["category"], 0) + 1
    ds["density_region"][r["occlusion_density"]][r["category"]] = ds["density_region"][r["occlusion_density"]].get(r["category"], 0) + 1
out["dataset"] = ds

# terciles of GT length
ws = sorted(r["ref_words"] for r in pages.values())
t1, t2 = ws[len(ws) // 3], ws[2 * len(ws) // 3]
out["len_bins"] = {"t1": t1, "t2": t2}
for m, rows in data.items():
    out["models"][m]["by_len"] = {
        "short": mean(r["f1"] for r in rows if r["ref_words"] < t1),
        "mid": mean(r["f1"] for r in rows if t1 <= r["ref_words"] < t2),
        "long": mean(r["f1"] for r in rows if r["ref_words"] >= t2)}
    out["models"][m]["trunc_f1"] = mean(r["f1"] for r in rows if r["truncated"])
    out["models"][m]["notrunc_f1"] = mean(r["f1"] for r in rows if not r["truncated"])
    out["models"][m]["loop_pct"] = 100 * mean(r["loop_stopped"] for r in rows)
    # degenerate outputs: one or two "words" although >= 100 tokens were generated (e.g. a run of '!' = token 0)
    garbage = [r for r in rows if r["hyp_words"] <= 2 and (r["gen_tokens"] or 0) >= 100]
    out["models"][m]["garbage_pages"] = len(garbage)
    out["models"][m]["garbage_types"] = dict(Counter(r["occlusion_type"] for r in garbage))
    out["models"][m]["cer_wo_garbage"] = mean(r["cer"] for r in rows if r not in garbage)
    big = [r for r in rows if r["ref_words"] >= 900]
    out["models"][m]["trunc_pct_900"] = 100 * mean(r["truncated"] for r in big) if big else None

# paired comparison: best OCR (docTR) vs best VLM (Qwen NF4), strict and lenient F1
def paired(a, b, key="f1", pages=None):
    pa = {r["uid"]: r[key] for r in data[a]}
    pb = {r["uid"]: r[key] for r in data[b]}
    d = [pa[u] - pb[u] for u in (pages if pages is not None else uids)]
    lo, hi = boot_ci(d)
    return {"diff": mean(d), "lo": lo, "hi": hi, "a_better_pct": 100 * mean(x > 1e-9 for x in d),
            "b_better_pct": 100 * mean(x < -1e-9 for x in d), "n": len(d)}
q_ok = [r["uid"] for r in data["qwen2_5_vl_3b"] if not r["truncated"]]
out["paired"] = {"doctr_vs_qwen": paired("doctr", "qwen2_5_vl_3b"),
                 "doctr_vs_qwen_len": paired("doctr", "qwen2_5_vl_3b", "f1_len"),
                 "doctr_vs_qwen_len_notrunc": paired("doctr", "qwen2_5_vl_3b", "f1_len", q_ok),
                 "doctr_vs_paddle": paired("doctr", "paddleocr"),
                 "paddle_vs_qwen": paired("paddleocr", "qwen2_5_vl_3b"),
                 "paddle_vs_qwen_len": paired("paddleocr", "qwen2_5_vl_3b", "f1_len"),
                 "doctr_vs_paddle_len": paired("doctr", "paddleocr", "f1_len"),
                 "qwen_vs_tesseract": paired("qwen2_5_vl_3b", "tesseract")}
# how often is each model the best on a page
best = defaultdict(int)
for u in uids:
    f = {m: next_r for m in MODELS for next_r in [None]}
by_uid = {m: {r["uid"]: r for r in rows} for m, rows in data.items()}
for u in uids:
    best[max(MODELS, key=lambda m: by_uid[m][u]["f1"])] += 1
out["best_on_page_pct"] = {m: 100 * best[m] / len(uids) for m in MODELS}
best_len = defaultdict(int)
for u in uids:
    best_len[max(MODELS, key=lambda m: by_uid[m][u]["f1_len"])] += 1
out["best_on_page_len_pct"] = {m: 100 * best_len[m] / len(uids) for m in MODELS}


def pearson(x, y):
    mx, my = mean(x), mean(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else None


# time per page vs amount of text (OCR recognise box by box; VLM time is a batch average)
out["lat_corr"] = {}
for m, rows in data.items():
    rr = [r for r in rows if r["latency_sec"] is not None]
    hwsplit = split_hardware(rr)
    if hwsplit:  # one hardware at a time (the CPU part, as "lat"); the fast part separately
        c_gpu = pearson([r["ref_words"] for r in hwsplit[1]], [r["latency_sec"] for r in hwsplit[1]])
        rr = hwsplit[0]
    c = {"ref_words": pearson([r["ref_words"] for r in rr], [r["latency_sec"] for r in rr])}
    if hwsplit:
        c["ref_words_gpu"] = c_gpu
    g = [r for r in rr if r["gen_tokens"] is not None]
    if len(g) > 10:
        c["gen_tokens"] = pearson([r["gen_tokens"] for r in g], [r["latency_sec"] for r in g])
    bs = [r["batch_size"] for r in rr if r["batch_size"] is not None]
    c["batch_size_max"] = max(bs) if bs else None
    out["lat_corr"][m] = c
# the page with the largest CER (it dominates the mean CER of a model)
worst = max(((m, r) for m, rows in data.items() for r in rows), key=lambda x: x[1]["cer"])
out["cer_outlier"] = {"model": worst[0], "uid": worst[1]["uid"], "cer": worst[1]["cer"],
                      "ref_words": worst[1]["ref_words"], "hyp_words": worst[1]["hyp_words"],
                      "contrib": worst[1]["cer"] / len(uids),
                      "per_model_contrib": {m: by_uid[m][worst[1]["uid"]]["cer"] / len(uids) for m in MODELS}}
# arXiv papers behind the pages (a paper can give several pages)
out["papers"] = len({u.split(".tar_", 1)[-1].rsplit("_", 2)[0] for u in uids})
# ---- robustness: what explains the F1 of a page? -------------------------------------------------------
# Every page is scored by all 6 models (balanced design), so the total sum of squares of F1 splits exactly into
# model + page + residual (model x page). Occlusion type / density / region are page attributes, so their share is
# a part of the page share.
def _gammaincc(a, x):
    """Regularized upper incomplete gamma Q(a, x) (for the chi-square p-value of Kruskal-Wallis)."""
    if x <= 0:
        return 1.0
    if x < a + 1:
        s_, t_, n_ = 1.0 / a, 1.0 / a, a
        for _ in range(1000):
            n_ += 1
            t_ *= x / n_
            s_ += t_
            if abs(t_) < abs(s_) * 1e-15:
                break
        return 1 - s_ * math.exp(-x + a * math.log(x) - math.lgamma(a))
    b, c = x + 1 - a, 1e300
    d = 1 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1 / d if d else 1e300
        c = b + an / c
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def _ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r, i = [0.0] * len(v), 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def kruskal(groups):
    """Kruskal-Wallis H test -> (H, p, eta^2_H = (H - k + 1) / (n - k), clipped at 0)."""
    vals = [v for g in groups for v in g]
    lab = [i for i, g in enumerate(groups) for _ in g]
    r = _ranks(vals)
    n, k = len(vals), len(groups)
    rs = defaultdict(float)
    for g, x in zip(lab, r):
        rs[g] += x
    ties = Counter(vals)
    corr = 1 - sum(t ** 3 - t for t in ties.values()) / (n ** 3 - n)
    H = (12 / (n * (n + 1)) * sum(rs[i] ** 2 / len(g) for i, g in enumerate(groups)) - 3 * (n + 1)) / corr
    return H, _gammaincc((k - 1) / 2, H / 2), max(0.0, (H - k + 1) / (n - k))


def spearman(a, b):
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return num / math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))


meta = {u: by_uid["tesseract"][u] for u in uids}
cells = [(m, u, by_uid[m][u]["f1"]) for m in MODELS for u in uids]
mu = mean(v for _, _, v in cells)
sst = sum((v - mu) ** 2 for _, _, v in cells)


def ss_share(key):
    g = defaultdict(list)
    for m, u, v in cells:
        g[key(m, u)].append(v)
    return 100 * sum(len(x) * (mean(x) - mu) ** 2 for x in g.values()) / sst


var = {"model": ss_share(lambda m, u: m), "page": ss_share(lambda m, u: u),
       "type": ss_share(lambda m, u: meta[u]["occlusion_type"]),
       "region": ss_share(lambda m, u: meta[u]["category"])}
var["residual"] = 100 - var["model"] - var["page"]
# density exists only for 4 of the 6 occlusion types: its share is computed on those pages only (as Kruskal-Wallis)
_cd = [c for c in cells if meta[c[1]]["occlusion_density"] != "n/a"]
_mu = mean(v for _, _, v in _cd)
_g = defaultdict(list)
for m_, u_, v_ in _cd:
    _g[meta[u_]["occlusion_density"]].append(v_)
var["density"] = 100 * sum(len(x) * (mean(x) - _mu) ** 2 for x in _g.values()) / sum((v - _mu) ** 2 for _, _, v in _cd)
ul = sorted(uids)
rk = [spearman([by_uid[a][u]["f1"] for u in ul], [by_uid[b][u]["f1"] for u in ul])
      for i, a in enumerate(MODELS) for b in MODELS[i + 1:]]
kw = {}
for m in MODELS:
    rows = data[m]
    bt, bd = defaultdict(list), defaultdict(list)
    for r in rows:
        bt[r["occlusion_type"]].append(r["f1"])
        if r["occlusion_density"] != "n/a":
            bd[r["occlusion_density"]].append(r["f1"])
    kw[m] = {"type": dict(zip(("H", "p", "eta2"), kruskal(list(bt.values())))),
             "density": dict(zip(("H", "p", "eta2"), kruskal(list(bd.values()))))}
out["robust"] = {"variance_pct": var, "spearman_mean": mean(rk), "spearman_min": min(rk), "spearman_max": max(rk),
                 "kruskal": kw}
print("robust:", {k: round(v, 2) for k, v in var.items()}, round(mean(rk), 3),
      {m: (round(v["type"]["p"], 4), round(v["density"]["p"], 4)) for m, v in kw.items()})

# ---- same-hardware timing (Kaggle notebook oprb_96_timing -> timing/): 100 pages, 1 T4, batch 1, models one by one
TIM = HERE / "timing"
if any(TIM.glob("*/*/*.jsonl")):
    t_rows = defaultdict(dict)  # (model, device) -> uid -> record
    for fp in sorted(TIM.glob("*/*/*.jsonl")):
        for line in open(fp, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") == "ok":
                t_rows[(r["model"], fp.parts[-3])][r["uid"]] = r
    t_info = {}
    for fp in TIM.glob("*/*/*.model_info.json"):
        d = json.load(open(fp))
        t_info[(d["model"], fp.parts[-3])] = d
    common = set.intersection(*[set(v) for v in t_rows.values()])
    tim = {"n_pages": len(common), "models": {}}
    for (m, dev), recs in t_rows.items():
        if m not in MODELS:
            continue
        rs = [recs[u] for u in sorted(common)]
        lat = [r["latency_sec"] for r in rs]
        main = {r["uid"]: r for r in data[m]}
        mr = [main[u] for u in sorted(common) if u in main]
        tim["models"][m] = {
            "device": dev, "device_name": t_info.get((m, dev), {}).get("device"),
            "lat": mean(lat), "lat_median": st.median(lat),
            "peak_gpu_gb": t_info.get((m, dev), {}).get("peak_gpu_mem_gb"),
            "f1": mean(r["f1"] for r in rs), "f1_main": mean(r["f1"] for r in mr),
            "lat_main": mean(r["latency_sec"] for r in mr), "n_main": len(mr),
            "batch_main": mean(r["batch_size"] for r in mr)}
    hw = (TIM / "hardware.txt").read_text() if (TIM / "hardware.txt").exists() else ""
    tim["gpu_name"] = "T4" if "T4" in hw else hw.splitlines()[1].split(",")[0] if hw else "?"
    out["timing"] = tim
    print("timing (same hardware):", {m: (v["device"], round(v["lat"], 2), round(v["lat_main"], 2),
                                          round(v["f1"] - v["f1_main"], 4)) for m, v in tim["models"].items()})

out["source"] = str(SRC.relative_to(HERE.parent))
json.dump(out, open(HERE / "stats.json", "w"), indent=1, default=float)
print(json.dumps({m: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()
                      if k not in ("by_region", "by_type", "by_type_cer", "by_type_cer_median", "by_type_len",
                                   "by_density", "by_len")}
                  for m, s in out["models"].items()}, indent=0))
