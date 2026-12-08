#!/usr/bin/env python3
"""Extra analyses for the Vietnamese report (run on Kaggle, CPU; see kaggle_notebooks/oprb_97_report_extras.ipynb).

Uses the OPRB *occluded-page annotations* (test/*/annots): the token list of the page AFTER occlusion, with each
token's rotated box in the coordinates of the occluded image. Tokens that the occluder hides are missing from it.
annots are used ONLY for analysis/visualisation. The models never see them, and the main metrics are unchanged.

Outputs (in --out):
  qual_page_<i>.png / qual_crop_<i>.png   page thumbnail with the crop box + crop of the excerpt of each
                                          qualitative example; GT words hidden by the occluder are outlined in red
  occluded_share.csv                      % of GT words hidden, by region / occlusion type / density
  occlusion_recall.csv                    per model: recall on visible vs. hidden GT words (+95% bootstrap CI)
  label_recall.csv                        per model x region x semantic group: recall on VISIBLE GT words
  label_share.csv                         share of GT words per semantic group, by region
  data_quality.json                       page skew (from annots quads), (cid:N) share, pages with reversed GT text
  extras.json                             everything above in one file (read by bao_cao/make_tables.py), including
                                          the excerpt of every model's prediction for each qualitative example
  rescored/per_page_<model>.csv           every page re-scored with the current oprb_eval (DocBank placeholders
                                          ##LTLine##/##LTFigure## removed from the GT), same columns as oprb_report/
                                          + the lenient P/R/CER/WER

DocBank layout placeholders (##LTLine##, ##LTFigure##) are removed from both gt and annots: they are not text.
Only the newest pipeline revision of each model is used (oprb_eval.MODEL_REV). Florence-2 and Qwen2.5-VL-3B (NF4)
were run without the loop stopper: the LoopStop rule (oprb_eval.LOOP_STOP) is applied to their stored output post hoc
(re-tokenise, cut where LoopStop would have fired, decode). Greedy decoding is deterministic, so this equals a live run
with the stopper, except for latency_sec, which was measured while the model was still looping.

Recall on hidden words (occlusion_recall.csv) is a MICRO average over pages, on LENIENT words of >= 3 characters
that occur on the page ONLY under the occluder ("hidden-only"); "full" = the token is absent from annots
(fully covered), as opposed to a token whose text is altered in annots (partly covered).
"""
from __future__ import annotations

import argparse
import csv
import difflib
import glob
import json
import random
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import oprb_eval as E

MODELS = ["tesseract", "easyocr", "doctr", "paddleocr", "florence2", "qwen2_5_vl_3b"]  # as in the report
GROUP_OF = {"paragraph": "body", "abstract": "body", "list": "body", "caption": "caption", "equation": "equation",
            "table": "table", "figure": "figure"}  # every other DocBank label -> "other"
GROUPS = ["body", "caption", "equation", "table", "figure", "other"]
EXAMPLES = [  # the three qualitative examples of the report: excerpt = GT words from `start` to `end`
    {"uid": "text/Black_Ink__0p5pct__1.tar_1401.0011.gz_dispersion_MNRAS_V2_6_ori",
     "start": "7 pute the cosmic", "end": "redshift modulation"},
    {"auto": "occlusion"},  # picked from the data: a single-column excerpt with fully hidden words (pick_occlusion)
    {"uid": "nontext/Black_Ink__1p0pct__10.tar_1501.05194.gz_manuscript_16_ori",
     "start": "figure 2", "end": "40 right"},
]
OCR_MODELS = ["tesseract", "easyocr", "doctr", "paddleocr"]


# ----------------------------------------------------------------------------------------- reading
def _fields(line):
    f = line.rstrip("\r\n").split("\t")
    return f if len(f) >= 10 else line.split()


def read_gt_full(path):
    """Clean-page GT (DocBank format): token, x0, y0, x1, y1, R, G, B, font, label (10 fields)."""
    out = []
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            f = _fields(line)
            if len(f) >= 10 and f[0].strip() and not E.is_placeholder(f[0].strip()):
                out.append({"token": f[0].strip(), "box": tuple(int(float(v)) for v in f[1:5]), "label": f[-1].strip()})
    return out


def read_annots(path):
    """Occluded-page annotation: token, 8 coordinates (TL, TR, BR, BL corners in image pixels), font, label."""
    out = []
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            f = _fields(line)
            if len(f) >= 11 and f[0].strip() and not E.is_placeholder(f[0].strip()):
                out.append({"token": f[0].strip(), "quad": tuple(int(float(v)) for v in f[1:9]), "label": f[-1].strip()})
    return out


def annots_path(data_root, category, sample_id):
    return Path(data_root) / category / "annots" / f"{sample_id}.txt"


# ----------------------------------------------------------------------------------------- alignment
def align(gt, ann, kinds=False):
    """Map GT tokens to annots tokens. annots = GT minus the hidden tokens (same order), so a diff of the two
    token sequences gives: gmap[i] = index in annots (or None) and hidden[i] = True if GT token i is missing
    (deleted) or altered (replaced) in the occluded annotation. With kinds=True also returns kind[i]:
    None (visible), "full" (absent from annots: fully covered) or "partial" (text altered in annots)."""
    sm = difflib.SequenceMatcher(a=[t["token"] for t in gt], b=[t["token"] for t in ann], autojunk=False)
    gmap, hidden, kind = [None] * len(gt), [True] * len(gt), ["full"] * len(gt)
    for tag, i1, i2, j1, _ in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                gmap[i1 + k], hidden[i1 + k], kind[i1 + k] = j1 + k, False, None
        elif tag == "replace":
            for k in range(i1, i2):
                kind[k] = "partial"
    return (gmap, hidden, kind) if kinds else (gmap, hidden)


def _solve3(A, b):
    """Solve a 3x3 linear system (Gauss-Jordan with partial pivoting)."""
    M = [row[:] + [v] for row, v in zip(A, b)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        if abs(M[c][c]) < 1e-12:
            raise ValueError("singular")
        for r in range(3):
            if r != c:
                k = M[r][c] / M[c][c]
                M[r] = [x - k * y for x, y in zip(M[r], M[c])]
    return [M[r][3] / M[r][r] for r in range(3)]


def fit_affine(gt, ann, gmap, max_points=600):
    """Least-squares affine map from GT (clean-page) coordinates to occluded-image pixels, fitted on matched
    tokens (GT top-left -> quad TL, GT bottom-right -> quad BR). Used to place HIDDEN tokens on the image."""
    pts = []
    for i, j in enumerate(gmap):
        if j is not None:
            x0, y0, x1, y1 = gt[i]["box"]
            q = ann[j]["quad"]
            pts += [((x0, y0), (q[0], q[1])), ((x1, y1), (q[4], q[5]))]
    if len(pts) < 6:
        return None
    step = max(1, len(pts) // max_points)
    pts = pts[::step]
    ata = [[0.0] * 3 for _ in range(3)]
    atu, atv = [0.0] * 3, [0.0] * 3
    for (x, y), (u, v) in pts:
        r = (x, y, 1.0)
        for a in range(3):
            atu[a] += r[a] * u
            atv[a] += r[a] * v
            for b in range(3):
                ata[a][b] += r[a] * r[b]
    return _solve3(ata, atu), _solve3(ata, atv)


def project(aff, box):
    """GT box (x0, y0, x1, y1) -> quad (8 numbers) in occluded-image pixels."""
    (a, b, c), (d, e, f) = aff
    x0, y0, x1, y1 = box
    q = []
    for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
        q += [a * x + b * y + c, d * x + e * y + f]
    return tuple(q)


def find_span(gt, start, end):
    """Token span [i, j] of the excerpt: first GT position whose lenient-normalised words begin with `start`,
    and the first occurrence of `end` after it (the end phrase's last token is included)."""
    words = [(i, w) for i, t in enumerate(gt) for w in E.normalize(t["token"], "lenient").split()]
    seq = [w for _, w in words]
    s, e = E.normalize(start, "lenient").split(), E.normalize(end, "lenient").split()
    for a in range(len(seq) - len(s) + 1):
        if seq[a:a + len(s)] == s:
            for b in range(a, len(seq) - len(e) + 1):
                if seq[b:b + len(e)] == e:
                    return words[a][0], words[b + len(e) - 1][0]
            return words[a][0], min(words[a][0] + 40, len(gt) - 1)
    return None


def excerpt_boxes(gt, ann, span):
    """Quads (image pixels) of the excerpt tokens + flags telling which ones are hidden (projected)."""
    gmap, hidden = align(gt, ann)
    aff = fit_affine(gt, ann, gmap)
    quads, hid = [], []
    for i in range(span[0], span[1] + 1):
        if gmap[i] is not None:
            quads.append(ann[gmap[i]]["quad"])
            hid.append(False)
        elif aff is not None:
            quads.append(project(aff, gt[i]["box"]))
            hid.append(True)
    return quads, hid


def crop_box(quads, size, margin=22, extend_up=0.0):
    W, H = size
    xs = [q[k] for q in quads for k in (0, 2, 4, 6)]
    ys = [q[k] for q in quads for k in (1, 3, 5, 7)]
    x0, y0, x1, y1 = min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin
    y0 -= extend_up * H
    return max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))


# ----------------------------------------------------------------------------------------- results
def load_predictions(roots, subset):
    """{model: {uid: record}} of the ok results inside the evaluation subset (newest record wins)."""
    best = {}
    for root in roots:
        for f in glob.glob(f"{root}/**/*.jsonl", recursive=True):
            if E.model_of_file(f) is None or "oprb_smoke" in f or "/_rev" in f or "/_pre_loop_stop" in f:
                continue
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    m = r.get("model") or E.model_of_file(f)
                    if m not in MODELS or r.get("status") != "ok" or (subset and int(r.get("order", 1 << 30)) >= subset):
                        continue
                    r["rev"] = int(r.get("rev", 1))
                    key = (m, r["uid"])
                    old = best.get(key)
                    if (old is None or r["rev"] > old["rev"]
                            or (r["rev"] == old["rev"] and "loop_stopped" in r and "loop_stopped" not in old)):
                        best[key] = r
    newest = defaultdict(int)  # keep only the newest pipeline revision of each model (never a mix)
    for (m, _), r in best.items():
        newest[m] = max(newest[m], r["rev"])
    out = defaultdict(dict)
    for (m, uid), r in best.items():
        if r["rev"] == newest[m]:
            out[m][uid] = r
    print("pipeline revision per model:", dict(newest))
    return out


def lenient_words(text):
    return E.normalize(text if isinstance(text, str) else "", "lenient").split()


def page_tables(gt, hidden):
    """Per page: list of (word, hidden, group) for every lenient word of every GT token."""
    rows = []
    for t, h in zip(gt, hidden):
        g = GROUP_OF.get(t["label"], "other")
        rows += [(w, h, g) for w in lenient_words(t["token"])]
    return rows


def ratio_ci(pairs, n_boot=1000, seed=0):
    """95% bootstrap CI of sum(found)/sum(total) over pages (pairs = [(found, total), ...])."""
    pairs = [p for p in pairs if p[1] > 0]
    if not pairs:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        vals.append(sum(f for f, _ in s) / max(sum(t for _, t in s), 1))
    vals.sort()
    return vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot) - 1]


POSTHOC_LOOP_STOP = ["florence2", "qwen2_5_vl_3b"]  # the two VLMs of the report were run without the stopper


def posthoc_loop_stop(preds, models=POSTHOC_LOOP_STOP):
    """Apply the LoopStop rule (oprb_eval.LOOP_STOP) to the stored output of `models` whose records were produced
    without it: re-tokenise with the model's tokenizer, cut where LoopStop would have fired, decode. Greedy decoding
    is deterministic, so this equals a live run with the stopper (latency_sec excepted: measured while looping).
    Returns {model: {"pages": converted, "cut": cut}} (models whose tokenizer is unavailable are left unchanged)."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        print("transformers not installed -> no post-hoc LoopStop")
        return {}
    res = {}
    for m in models:
        recs = preds.get(m)
        if not recs:
            continue
        # Every record is checked: the NF4 Qwen run wrote loop_stopped=False on every page although the stopper was
        # off, so the field cannot tell. Re-applying the rule to an output already cut by a live stopper finds the same
        # cut point (or none), so this is idempotent.
        todo = [r for r in recs.values() if not r.get("loop_stop_posthoc")]
        if not todo:
            continue
        spec = E.MODELS[m]
        tok = None
        for hf_id in (spec["hf_id"], spec.get("fallback_hf_id")):
            if not hf_id:
                continue
            try:
                tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
                break
            except Exception as e:
                print(f"tokenizer {hf_id} unavailable: {e!r}")
        if tok is None:
            continue
        n = n_cut = 0
        for r in todo:
            ids = tok(r.get("prediction") or "", add_special_tokens=False)["input_ids"]
            cut = E.loop_cut(ids)
            r.update(loop_stopped=cut is not None, loop_stop_posthoc=True)
            if cut is not None:
                r.update(prediction=tok.decode(ids[:cut], skip_special_tokens=True), gen_tokens=cut, truncated=False)
                n_cut += 1
            n += 1
        res[m] = {"pages": n, "cut": n_cut}
        print(f"{m}: LoopStop applied post hoc to {n:,} page(s), {n_cut:,} cut at a detected loop", flush=True)
    return res


def load_model_info(roots):
    """{model: info} from the newest <model>__<session>__shardN.model_info.json (params, weights size, versions)."""
    best = {}
    for root in roots:
        for f in glob.glob(f"{root}/**/*.model_info.json", recursive=True):
            if "oprb_smoke" in f or "/_rev" in f or "/_pre_loop_stop" in f:
                continue
            m = E.model_of_file(f)
            if m not in MODELS:
                continue
            session = Path(f).name.split("__")[1] if Path(f).name.count("__") >= 2 else ""
            if m not in best or session > best[m][0]:
                try:
                    best[m] = (session, json.loads(Path(f).read_text()))
                except Exception:
                    pass
    return {m: v[1] for m, v in best.items()}


_CID = re.compile(r"^\(cid:\d+\)$")


def gt_vocab(data_root, uids):
    """Word frequencies over the GT of all pages (lower case, letters only, >= 4 characters)."""
    voc = Counter()
    for uid in uids:
        cat, sid = uid.split("/", 1)
        gp = E.gt_path(data_root, cat, sid)
        if gp.exists():
            voc.update(w for t in read_gt_full(gp) for w in [t["token"].lower()] if w.isalpha() and len(w) >= 4)
    return voc


def quad_skew(ann):
    """Median angle (degrees) of the top edge of the elongated annots quads = skew of the occluded page image."""
    import math
    angs = []
    for t in ann:
        q = t["quad"]
        dx, dy = q[2] - q[0], q[3] - q[1]
        if math.hypot(dx, dy) >= 25 and math.hypot(dx, dy) >= 2.5 * math.hypot(q[6] - q[0], q[7] - q[1]):
            angs.append(math.degrees(math.atan2(dy, dx)))
    angs.sort()
    return angs[len(angs) // 2] if len(angs) >= 5 else None


def analyse(preds, data_root):
    """occluded share, recall on visible vs hidden GT words, visible recall per semantic group, data quality."""
    uids = sorted(set.intersection(*(set(v) for v in preds.values()))) if preds else []
    voc = gt_vocab(data_root, uids)
    dq = {"skew": [], "cid": [0, 0], "reversed_pages": [], "partial_tokens": 0, "full_tokens": 0}
    share = defaultdict(lambda: [0, 0, 0, 0])            # key -> [hidden words, words, pages with hidden, pages]
    occ = defaultdict(lambda: defaultdict(list))         # model -> key -> [(found, total)] for hidden / visible
    lab = defaultdict(lambda: [0, 0])                    # (model, region, group) -> [found, total]
    lab_share = defaultdict(int)                         # (region, group) -> words
    n_bad = 0
    for k, uid in enumerate(uids):
        cat, sid = uid.split("/", 1)
        gp, ap = E.gt_path(data_root, cat, sid), annots_path(data_root, cat, sid)
        if not gp.exists() or not ap.exists():
            n_bad += 1
            continue
        gt, ann = read_gt_full(gp), read_annots(ap)
        _, hidden, kind = align(gt, ann, kinds=True)
        rows = page_tables(gt, hidden)
        # data quality
        sk = quad_skew(ann)
        if sk is not None:
            dq["skew"].append(sk)
        dq["cid"][0] += sum(bool(_CID.match(t["token"])) for t in gt)
        dq["cid"][1] += len(gt)
        dq["full_tokens"] += sum(k == "full" for k in kind)
        dq["partial_tokens"] += sum(k == "partial" for k in kind)
        rev = [w for w in (t["token"].lower() for t in gt)
               if w.isalpha() and len(w) >= 4 and voc[w] < 3 and voc[w[::-1]] >= 20]
        if len(rev) >= 10:
            dq["reversed_pages"].append({"uid": uid, "reversed_tokens": len(rev), "tokens": len(gt),
                                         "examples": rev[:5]})
        full_words = Counter(w for t, k in zip(gt, kind) if k == "full" for w in lenient_words(t["token"]))
        meta = E.parse_meta(sid)
        nh = sum(h for _, h, _ in rows)
        for key in (("all",), ("region", cat), ("type", meta["occlusion_type"]), ("density", meta["occlusion_density"])):
            s = share[key]
            s[0] += nh; s[1] += len(rows); s[2] += nh > 0; s[3] += 1
        for _, _, g in rows:
            lab_share[(cat, g)] += 1
        # Words whose EVERY occurrence on the page is hidden (resp. visible), >= 3 characters. A hidden-only word
        # found in the prediction can only come from the occluded area (read through it, or guessed from context).
        ch = Counter(w for w, h, _ in rows if h and len(w) >= 3)
        cv = Counter(w for w, h, _ in rows if not h and len(w) >= 3)
        hid_only = {w: c for w, c in ch.items() if w not in cv}
        vis_only = {w: c for w, c in cv.items() if w not in ch}
        full_only = {w: min(c, full_words[w]) for w, c in hid_only.items() if full_words[w]}  # fully covered
        # visible words that occur in ONE semantic group only (>= 2 chars), so a predicted word is credited to one group
        vis_bag, groups_of = defaultdict(Counter), defaultdict(set)
        for w, h, g in rows:
            groups_of[w].add(g)
        for w, h, g in rows:
            if not h and len(w) >= 2 and len(groups_of[w]) == 1 and w not in ch:
                vis_bag[g][w] += 1
        for m, recs in preds.items():
            pbag = Counter(lenient_words(recs[uid].get("prediction")))
            hid_f, hid_t = sum(min(pbag[w], c) for w, c in hid_only.items()), sum(hid_only.values())
            vis_f, vis_t = sum(min(pbag[w], c) for w, c in vis_only.items()), sum(vis_only.values())
            ful_f, ful_t = sum(min(pbag[w], c) for w, c in full_only.items()), sum(full_only.values())
            for key in ("all", f"type:{meta['occlusion_type']}", f"region:{cat}", f"density:{meta['occlusion_density']}"):
                occ[m][key + "|hidden"].append((hid_f, hid_t))
                occ[m][key + "|visible"].append((vis_f, vis_t))
                occ[m][key + "|full"].append((ful_f, ful_t))
            for g, bag in vis_bag.items():
                x = lab[(m, cat, g)]
                x[0] += sum((bag & pbag).values())
                x[1] += sum(bag.values())
        if k % 250 == 0:
            print(f"  {k:,}/{len(uids):,} pages", flush=True)
    return uids, n_bad, share, occ, lab, lab_share, dq


# ----------------------------------------------------------------------------------------- re-scoring
PER_PAGE_COLS = ["uid", "category", "occlusion_type", "occlusion_density", "ref_words", "hyp_words", "cer", "wer",
                 "precision", "recall", "f1", "f1_len", "precision_len", "recall_len", "cer_len", "wer_len",
                 "latency_sec", "batch_size", "gen_tokens", "truncated", "loop_stopped", "rev", "skew_deg"]


def rescore(preds, data_root, out_dir):
    """Re-score every stored prediction against the placeholder-free GT. Writes per_page_<model>.csv (the columns
    of oprb_report/ + lenient P/R/CER/WER). The word-level substitution/deletion/insertion split of the first
    version is gone: it depends on the token order of the GT (columns interleaved), not only on the errors."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_cache = {}

    def gt_text(uid):
        if uid not in gt_cache:
            cat, sid = uid.split("/", 1)
            gt_cache[uid] = " ".join(E.read_gt_tokens(E.gt_path(data_root, cat, sid)))
        return gt_cache[uid]

    for m in MODELS:
        if m not in preds:
            continue
        with open(out_dir / f"per_page_{m}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=PER_PAGE_COLS)
            w.writeheader()
            for uid, r in sorted(preds[m].items()):
                cat, sid = uid.split("/", 1)
                meta = E.parse_meta(sid)
                pm = E.page_metrics(gt_text(uid), r.get("prediction") or "")
                w.writerow({"uid": uid, "category": cat, **meta, "ref_words": pm["ref_words"],
                            "hyp_words": pm["hyp_words"], "cer": pm["cer"], "wer": pm["wer"],
                            "precision": pm["precision"], "recall": pm["recall"], "f1": pm["f1"],
                            "f1_len": pm["f1_len"], "precision_len": pm["precision_len"],
                            "recall_len": pm["recall_len"], "cer_len": pm["cer_len"], "wer_len": pm["wer_len"],
                            "latency_sec": r.get("latency_sec"), "batch_size": r.get("batch_size"),
                            "gen_tokens": r.get("gen_tokens"), "truncated": bool(r.get("truncated") or False),
                            "loop_stopped": bool(r.get("loop_stopped") or False), "rev": r.get("rev", 1),
                            "skew_deg": r.get("skew_deg")})
        print(f"  re-scored {m}: {len(preds[m]):,} pages", flush=True)


# ----------------------------------------------------------------------------------------- qualitative examples
def gt_words(gt):
    """[(token index, lenient word)] of the whole page, in GT order."""
    return [(i, w) for i, t in enumerate(gt) for w in lenient_words(t["token"])]


def pick_occlusion(preds, data_root, uids, max_tokens=40):
    """A text page whose excerpt (one column, <= max_tokens GT tokens) contains fully hidden words that Qwen
    recovers while docTR and PP-OCRv5 do not: illustrates the hidden-word result of Table tab:occ."""
    best = None
    q = preds.get("qwen2_5_vl_3b", {})
    for uid in uids:
        cat, sid = uid.split("/", 1)
        meta = E.parse_meta(sid)
        if cat != "text" or meta["occlusion_type"] in ("Through_Stamp", "Through_Dust") or uid not in q:
            continue
        if q[uid].get("truncated"):
            continue
        gp, ap = E.gt_path(data_root, cat, sid), annots_path(data_root, cat, sid)
        if not gp.exists() or not ap.exists():
            continue
        gt, ann = read_gt_full(gp), read_annots(ap)
        _, _, kind = align(gt, ann, kinds=True)
        full = [i for i, k in enumerate(kind) if k == "full"]
        if not full:
            continue
        visible = Counter(w for t, k in zip(gt, kind) if k is None for w in lenient_words(t["token"]))
        bags = {m: Counter(lenient_words(preds[m][uid].get("prediction"))) for m in preds if uid in preds[m]}
        page_w = max(t["box"][2] for t in gt) or 1
        page_h = max(t["box"][3] for t in gt) or 1
        # clusters of hidden tokens (gap <= 8 tokens)
        clusters, cur = [], [full[0]]
        for i in full[1:]:
            if i - cur[-1] <= 8:
                cur.append(i)
            else:
                clusters.append(cur)
                cur = [i]
        clusters.append(cur)
        for cl in clusters:
            pad = max(0, (max_tokens - (cl[-1] - cl[0] + 1)) // 2)
            a, b = max(0, cl[0] - pad), min(len(gt) - 1, cl[-1] + pad)
            if b - a + 1 > max_tokens + 5:
                continue
            boxes = [t["box"] for t in gt[a:b + 1]]
            ys = [v for x0, y0, x1, y1 in boxes for v in (y0, y1)]
            mid = page_w / 2
            left = any(x1 < mid for x0, _, x1, _ in boxes)
            right = any(x0 > mid for x0, _, x1, _ in boxes)
            crossing = any(x0 < mid < x1 for x0, _, x1, _ in boxes)
            if (left and right and not crossing) or max(ys) - min(ys) > 0.2 * page_h:
                continue  # spans the two columns of a 2-column page / too tall for the figure
            hw = sorted({w for i in cl for w in lenient_words(gt[i]["token"]) if len(w) >= 3 and not visible[w]})
            if len(hw) < 2:
                continue
            found = {m: [w for w in hw if bags[m][w]] for m in bags}
            if found.get("doctr") or found.get("paddleocr"):
                continue
            score = (len(found.get("qwen2_5_vl_3b", [])), -len(hw), -(b - a))
            if score[0] >= 2 and (best is None or score > best[0]):
                best = (score, {"uid": uid, "span": [a, b], "hidden_words": hw})
    return best[1] if best else None


def pred_excerpt(gt, span, text, max_words=70):
    """The part of a prediction that corresponds to the GT excerpt gt[span]: the predicted words aligned (difflib,
    lenient words) to the excerpt's words, from the first to the last aligned word (original spelling kept)."""
    gw = gt_words(gt)
    toks = (text or "").split()
    pw = [(j, w) for j, t in enumerate(toks) for w in lenient_words(t)]
    sm = difflib.SequenceMatcher(a=[w for _, w in gw], b=[w for _, w in pw], autojunk=False)
    hits = []
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            i, j = blk.a + k, blk.b + k
            if span[0] <= gw[i][0] <= span[1]:
                hits.append(pw[j][0])
    if not hits:
        return ""
    lo, hi = min(hits), max(hits)
    hi = min(hi, lo + max_words - 1)
    return " ".join(toks[lo:hi + 1])


def example_texts(ex, gt, span, kind, preds, data_root):
    """GT excerpt (with hidden flags) + every model's aligned excerpt, its page F1 and hidden words found."""
    uid = ex["uid"]
    cat, sid = uid.split("/", 1)
    gt_text = " ".join(E.read_gt_tokens(E.gt_path(data_root, cat, sid)))
    visible = {w for t, k in zip(gt, kind) if k is None for w in lenient_words(t["token"])}
    hidden_words = {w for i in range(span[0], span[1] + 1) if kind[i] == "full"
                    for w in lenient_words(gt[i]["token"]) if len(w) >= 3 and w not in visible}
    out = {"gt": [[gt[i]["token"], kind[i] or ""] for i in range(span[0], span[1] + 1)], "models": {}}
    for m in MODELS:
        r = preds.get(m, {}).get(uid)
        if r is None:
            continue
        pm = E.page_metrics(gt_text, r.get("prediction") or "")
        exc = pred_excerpt(gt, span, r.get("prediction"))
        out["models"][m] = {"excerpt": exc, "f1": pm["f1"], "f1_len": pm["f1_len"], "precision": pm["precision"],
                            "recall": pm["recall"], "cer": pm["cer"], "hyp_words": pm["hyp_words"],
                            "truncated": bool(r.get("truncated")),
                            "hidden_found": sorted(hidden_words & set(lenient_words(r.get("prediction"))))}
    out["ref_words"] = len(E.normalize(gt_text).split())
    out["hidden_words"] = sorted(hidden_words)  # hidden-only words of the excerpt (never visible on the page)
    return out


# ----------------------------------------------------------------------------------------- figures
def fetch_images(data_root, uids):
    """Extract only the page images of `uids` from test/<category>/img.tar.gz (download is cached)."""
    from huggingface_hub import hf_hub_download

    want = defaultdict(set)
    for uid in uids:
        cat, sid = uid.split("/", 1)
        if not E.image_path(data_root, cat, sid).exists():
            want[cat].add(sid)
    for cat, stems in want.items():
        print(f"downloading test/{cat}/img.tar.gz to extract {len(stems)} page(s) ...", flush=True)
        cache = Path(data_root) / "_download"
        path = hf_hub_download(repo_id=E.REPO_ID, repo_type="dataset", filename=f"test/{cat}/img.tar.gz",
                               cache_dir=str(cache))
        target = Path(data_root) / cat / "img"
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(path, "r:gz") as tf:
            for m in tf:
                name = Path(m.name).name
                if m.isfile() and Path(name).stem in stems:
                    with tf.extractfile(m) as src, open(target / name, "wb") as dst:
                        dst.write(src.read())
                    stems.discard(Path(name).stem)
                    if not stems:
                        break
        import shutil
        shutil.rmtree(cache, ignore_errors=True)  # keep only the extracted pages


def draw_examples(data_root, out, examples, preds):
    """qual_page_<i>.png (thumbnail + crop rectangle) and qual_crop_<i>.png (excerpt; hidden words in red)."""
    from PIL import Image, ImageDraw

    info = []
    for i, ex in enumerate(examples, 1):
        if not ex.get("uid"):
            print(f"example {i}: no page found -> skipped")
            continue
        cat, sid = ex["uid"].split("/", 1)
        img_p = E.image_path(data_root, cat, sid)
        gt, ann = read_gt_full(E.gt_path(data_root, cat, sid)), read_annots(annots_path(data_root, cat, sid))
        span = tuple(ex["span"]) if ex.get("span") else find_span(gt, ex["start"], ex["end"])
        if span is None or not img_p.exists():
            print(f"example {i}: excerpt or image not found -> skipped")
            continue
        quads, hid = excerpt_boxes(gt, ann, span)
        im = Image.open(img_p).convert("RGB")
        box = crop_box(quads, im.size, extend_up=ex.get("extend_up", 0.0))
        crop = im.crop(box)
        scale = 2
        crop = crop.resize((crop.width * scale, crop.height * scale), Image.LANCZOS)
        d = ImageDraw.Draw(crop, "RGBA")
        for q, h in zip(quads, hid):
            if h:
                pts = [((q[k] - box[0]) * scale, (q[k + 1] - box[1]) * scale) for k in (0, 2, 4, 6)]
                d.polygon(pts, outline=(214, 40, 40, 255), fill=(214, 40, 40, 40), width=3)
        crop.save(Path(out) / f"qual_crop_{i}.png")
        th = im.copy()
        dt = ImageDraw.Draw(th, "RGBA")
        gmap, hidden = align(gt, ann)
        aff = fit_affine(gt, ann, gmap)
        if aff is not None:  # every hidden GT word of the page, so the reader sees where the occluder is
            for t, h in zip(gt, hidden):
                if h:
                    dt.polygon(project(aff, t["box"]), outline=(214, 40, 40, 255), fill=(214, 40, 40, 90), width=3)
        dt.rectangle(box, outline=(37, 125, 224), width=8)
        th.thumbnail((360, 480), Image.LANCZOS)
        th.save(Path(out) / f"qual_page_{i}.png")
        kind = align(gt, ann, kinds=True)[2]
        info.append({"example": i, "uid": ex["uid"], "auto": ex.get("auto"), "crop_box": box,
                     "excerpt_tokens": len(quads), "hidden_in_excerpt": sum(hid),
                     "hidden_on_page": sum(align(gt, ann)[1]),
                     "hidden_words": [gt[span[0] + k]["token"] for k, h in enumerate(hid) if h][:30],
                     "occlusion_type": E.parse_meta(sid)["occlusion_type"],
                     "occlusion_density": E.parse_meta(sid)["occlusion_density"],
                     "texts": example_texts(ex, gt, span, kind, preds, data_root)})
        print(f"example {i}: crop {box}, {sum(hid)} hidden token(s) in the excerpt")
    return info


# ----------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="/kaggle/input")
    ap.add_argument("--data-root", default="/kaggle/temp/oprb_data")
    ap.add_argument("--out", default="/kaggle/working/oprb_report_extras")
    ap.add_argument("--subset", type=int, default=E.SUBSET_SIZE)
    ap.add_argument("--no-images", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    E.prepare_data(Path(a.data_root), kinds=("gt", "annots"))

    preds = load_predictions([p for p in a.results.split(",") if p], a.subset)
    print({m: len(v) for m, v in preds.items()})
    fl = posthoc_loop_stop(preds)
    rescore(preds, a.data_root, out / "rescored")
    uids, n_bad, share, occ, lab, lab_share, dq = analyse(preds, a.data_root)
    print(f"analysed {len(uids) - n_bad:,} common pages ({n_bad} without gt/annots)")

    res = {"pages": len(uids) - n_bad, "models": sorted(preds), "occluded_share": {}, "occlusion_recall": {},
           "label_recall": {}, "label_share": {},
           "revisions": {m: max(r.get("rev", 1) for r in v.values()) for m, v in preds.items()},
           "posthoc_loop_stop": fl,
           "model_info": load_model_info([p for p in a.results.split(",") if p])}
    sk = sorted(abs(x) for x in dq["skew"])
    res["data_quality"] = {
        "skew_pages": len(sk), "skew_abs_median": sk[len(sk) // 2] if sk else None,
        "skew_over_0p5_pct": 100 * sum(x > 0.5 for x in sk) / max(len(sk), 1),
        "skew_over_2_pct": 100 * sum(x > 2 for x in sk) / max(len(sk), 1), "skew_abs_max": max(sk) if sk else None,
        "cid_pct": 100 * dq["cid"][0] / max(dq["cid"][1], 1),
        "hidden_full_tokens": dq["full_tokens"], "hidden_partial_tokens": dq["partial_tokens"],
        "reversed_pages": len(dq["reversed_pages"]), "reversed_examples": dq["reversed_pages"][:20],
        "papers": len({re.sub(r"_\d+_ori$", "", u.split(".tar_", 1)[-1]) for u in uids})}
    (out / "data_quality.json").write_text(json.dumps(res["data_quality"], indent=1))
    print("data quality:", {k: v for k, v in res["data_quality"].items() if k != "reversed_examples"})
    with open(out / "occluded_share.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "value", "hidden_words_pct", "pages_with_hidden_pct", "pages"])
        for key, (h, n, ph, p) in sorted(share.items()):
            row = {"hidden_words_pct": 100 * h / max(n, 1), "pages_with_hidden_pct": 100 * ph / max(p, 1), "pages": p}
            res["occluded_share"][":".join(key)] = row
            w.writerow([key[0], key[-1], *row.values()])
    with open(out / "occlusion_recall.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "key", "visible_recall", "hidden_recall", "hidden_lo", "hidden_hi", "hidden_words",
                    "full_recall", "full_words"])
        for m in MODELS:
            if m not in occ:
                continue
            for key in sorted({k.rsplit("|", 1)[0] for k in occ[m]}):
                vis, hid, ful = occ[m][key + "|visible"], occ[m][key + "|hidden"], occ[m][key + "|full"]
                vr = sum(f for f, _ in vis) / max(sum(t for _, t in vis), 1)
                hr = sum(f for f, _ in hid) / max(sum(t for _, t in hid), 1)
                fr = sum(f for f, _ in ful) / max(sum(t for _, t in ful), 1)
                lo, hi = ratio_ci(hid) if key == "all" else (float("nan"), float("nan"))
                row = {"visible_recall": vr, "hidden_recall": hr, "hidden_lo": lo, "hidden_hi": hi,
                       "hidden_words": sum(t for _, t in hid), "full_recall": fr,
                       "full_words": sum(t for _, t in ful)}
                res["occlusion_recall"][f"{m}|{key}"] = row
                w.writerow([m, key, *row.values()])
    with open(out / "label_recall.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "region", "group", "visible_recall", "words"])
        for (m, cat, g), (f, t) in sorted(lab.items()):
            res["label_recall"][f"{m}|{cat}|{g}"] = {"recall": f / max(t, 1), "words": t}
            w.writerow([m, cat, g, f / max(t, 1), t])
    with open(out / "label_share.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["region", "group", "share_pct", "words"])
        for cat in E.CATEGORIES:
            tot = sum(v for (c, _), v in lab_share.items() if c == cat)
            for g in GROUPS:
                v = lab_share.get((cat, g), 0)
                res["label_share"][f"{cat}|{g}"] = {"share_pct": 100 * v / max(tot, 1), "words": v}
                w.writerow([cat, g, 100 * v / max(tot, 1), v])

    examples = []
    for ex in EXAMPLES:
        if ex.get("auto") == "occlusion":
            pick = pick_occlusion(preds, a.data_root, uids)
            print("auto-picked occlusion example:", pick)
            examples.append({**ex, **(pick or {})})
        else:
            examples.append(ex)
    if not a.no_images:
        fetch_images(a.data_root, [ex["uid"] for ex in examples if ex.get("uid")])
        res["examples"] = draw_examples(a.data_root, out, examples, preds)
    (out / "extras.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote", out)


if __name__ == "__main__":
    main()
