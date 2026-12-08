# Executed by make_tables.py (shares its namespace: S, M, ORDER, NAME, SHORT, KEY, f, n, sgn, macros, out, fam, ...).
# Every number quoted in the text of bao_cao.tex comes from here (\v... macros), and the sentences whose content
# depends on the data (ranking, region, robustness, qualitative examples) are generated, so that re-running
# stats_vi.py + make_tables.py after new results gives a consistent report.
import math as _math
import re as _re


def fceil(x, nd=3):
    """Round up to `nd` decimal places so upper bounds with '\\le' are strictly valid."""
    s = 10 ** nd
    return f(_math.ceil(x * s - 1e-12) / s, nd)

X = json.load(open(EX)) if EX.exists() else {}
_DQ = HERE / "extras" / "data_quality.json"
DQ = X.get("data_quality") or (json.load(open(_DQ)) if _DQ.exists() else {})


def pc(x, nd=1):
    """percentage 0..100 -> '12,3\\%'."""
    return "?" if x is None else f(x, nd) + "\\%"


def rng(vals, nd=3):
    vals = [v for v in vals if v is not None]
    return f"{f(min(vals), nd)}--{f(max(vals), nd)}"


def names(ms):
    ms = [SHORT[m] for m in ms]
    return ms[0] if len(ms) == 1 else ", ".join(ms[:-1]) + " và " + ms[-1]


# ------------------------------------------------------------------ per-model numbers
for m in ORDER:
    k, s_ = KEY[m], M[m]
    macros.update({
        f"vF{k}": f(s_["f1"]), f"vFL{k}": f(s_["f1_len"]), f"vP{k}": f(s_["p"]), f"vR{k}": f(s_["r"]),
        f"vCER{k}": f(s_["cer"]), f"vCERtv{k}": f(s_["cer_median"]), f"vWER{k}": f(s_["wer"]),
        f"vLat{k}": f(s_["lat"], 2), f"vTrunc{k}": pc(s_["trunc_pct"]), f"vGain{k}": sgn(s_["f1_len"] - s_["f1"]),
        f"vBest{k}": pc(S["best_on_page_pct"][m]), f"vBestL{k}": pc(S["best_on_page_len_pct"][m]),
        f"vRatio{k}": f(s_["ratio_median"], 2), f"vZero{k}": n(s_["f1_zero_pages"]),
        f"vCI{k}": f"[{f(s_['f1_ci'][0])}; {f(s_['f1_ci'][1])}]",
    })
for m in ORDER:
    if M[m].get("lat_gpu") is not None:
        k = KEY[m]
        macros.update({f"vLatGpu{k}": f(M[m]["lat_gpu"], 2), f"vNCpu{k}": n(M[m]["n_cpu"]), f"vNGpu{k}": n(M[m]["n_gpu"]),
                       f"vFCpu{k}": f(M[m]["f1_cpu"]), f"vFGpu{k}": f(M[m]["f1_gpu"])})
macros["vTruncFFlor"] = f(M["florence2"]["trunc_f1"]) if M["florence2"]["trunc_f1"] is not None else "--"
macros["vNoTruncFFlor"] = f(M["florence2"]["notrunc_f1"])
macros["vTruncNineFlor"] = pc(M["florence2"]["trunc_pct_900"])
macros["vLoopFlor"] = pc(M["florence2"]["loop_pct"])
macros["vTruncFQwen"] = f(M["qwen2_5_vl_3b"]["trunc_f1"]) if M["qwen2_5_vl_3b"]["trunc_f1"] is not None else "--"
macros["vNoTruncFQwen"] = f(M["qwen2_5_vl_3b"]["notrunc_f1"])
macros["vEmptyTess"] = n(M["tesseract"]["empty_pages"])
macros["vEmptyMaxTess"] = n(M["tesseract"]["empty_max_ref"] or 0)
gains = {m: M[m]["f1_len"] - M[m]["f1"] for m in ORDER}
macros["vGainRange"] = rng(gains.values())
macros["vGainMaxName"] = SHORT[max(gains, key=gains.get)]
macros["vGainMax"] = sgn(max(gains.values()))

# ------------------------------------------------------------------ paired docTR vs Qwen, strict and lenient
P = S["paired"]
for key, pre in (("doctr_vs_qwen", "vDQ"), ("doctr_vs_qwen_len", "vDQL"), ("doctr_vs_qwen_len_notrunc", "vDQLN"),
                 ("paddle_vs_qwen", "vPQ"), ("paddle_vs_qwen_len", "vPQL")):
    d = P.get(key)
    if d is None:
        continue
    macros.update({f"{pre}diff": sgn(d["diff"]), f"{pre}lo": f(d["lo"]), f"{pre}hi": f(d["hi"]),
                   f"{pre}win": pc(d["a_better_pct"]), f"{pre}qwin": pc(d["b_better_pct"]), f"{pre}n": n(d["n"])})

# ------------------------------------------------------------------ robustness numbers / sentences
VARP = S["robust"]["variance_pct"]
macros.update({"vVarModel": pc(VARP["model"], 0), "vVarPage": pc(VARP["page"], 0), "vVarResid": pc(VARP["residual"], 0),
               "vVarType": pc(VARP["type"], 2), "vVarDens": pc(VARP["density"], 2), "vVarRegion": pc(VARP["region"], 1),
               "vSpearman": f(S["robust"]["spearman_mean"], 2), "vSpearmanRange": rng(
                   [S["robust"]["spearman_min"], S["robust"]["spearman_max"]], 2)})
spread = [max(M[m]["by_type"].values()) - min(M[m]["by_type"].values()) for m in ORDER]
macros["vTypeSpread"] = rng(spread, 2)
macros["vModelRange"] = rng([M[m]["f1"] for m in ORDER], 2)
sig = [(m, "loại", KW[m]["type"]) for m in ORDER if KW[m]["type"]["p"] < 0.05] + \
      [(m, "mật độ", KW[m]["density"]) for m in ORDER if KW[m]["density"]["p"] < 0.05]
if sig:
    _sm = [m for m in ORDER if any(x[0] == m for x in sig)]
    macros["KWText"] = ("Kruskal--Wallis chỉ có ý nghĩa ($p<0{,}05$) ở " +
                        ", ".join(f"{SHORT[m]} (theo " + " và ".join(w for mm, w, _ in sig if mm == m) + ")" for m in _sm) +
                        f", với $\\eta^2\\le${fceil(max(x['eta2'] for _, _, x in sig), 3)} (hiệu ứng rất nhỏ).")
else:
    macros["KWText"] = "Kruskal--Wallis không có ý nghĩa ($p\\ge0{,}05$) ở mô hình nào."
hard = min(avg_t, key=avg_t.get)
easy = max(avg_t, key=avg_t.get)
n_hard = sum(min(M[m]["by_type"], key=M[m]["by_type"].get) == hard for m in ORDER)
n_dec = sum(M[m]["by_density"]["2p0pct"] < M[m]["by_density"]["0p5pct"] for m in ORDER)
hard_cer = sum(max(M[m]["by_type_cer_median"], key=M[m]["by_type_cer_median"].get) == hard for m in ORDER)
trend = (f"\\emph{{{TYPE_VI[hard]}}} khó nhất (F1 trung bình {f(avg_t[hard])}, kém nhất ở {n_hard}/6 mô hình, CER "
         f"trung vị cao nhất ở {hard_cer}/6)")
if X and hard in ("Through_Stamp", "Through_Dust"):
    trend += " dù gần như không che kín từ nào: có lẽ nó làm nhiễu nét chữ"
trend += (f"; \\emph{{{TYPE_VI[easy]}}} dễ nhất ({f(avg_t[easy])}). Mật độ 0,5\\%$\\to$2\\% làm F1 giảm ở {n_dec}/6 mô hình "
          f"(trung bình {sgn(avg_d['2p0pct'] - avg_d['0p5pct'])}).")
macros["TrendText"] = trend

# ------------------------------------------------------------------ precision vs recall, lenient gain
n_pr = sum(M[m]["p"] > M[m]["r"] for m in ORDER)
macros["PRText"] = ("Precision $>$ Recall ở mọi mô hình" if n_pr == 6 else f"Precision $>$ Recall ở {n_pr}/6 mô hình")

# ------------------------------------------------------------------ text vs non-text region
dS = {m: M[m]["by_region"]["nontext"]["f1"] - M[m]["by_region"]["text"]["f1"] for m in ORDER}
dL = {m: M[m]["by_region"]["nontext"]["f1_len"] - M[m]["by_region"]["text"]["f1_len"] for m in ORDER}
upS, dnL = [m for m in ORDER if dS[m] >= -0.005], [m for m in ORDER if dL[m] < -0.005]
if len(upS) >= 4 and len(dnL) >= 3:
    reg = (f"Theo F1 gốc, vùng không chữ ngang hoặc \\emph{{cao}} hơn ở {len(upS)}/6 mô hình ($\\Delta$F1 "
           f"{sgn(min(dS.values()))} đến {sgn(max(dS.values()))}), nhưng theo F1 nới lỏng {len(dnL)}/6 mô hình lại "
           f"\\emph{{thấp}} hơn ({names(dnL)}; $\\Delta$F1\\textsubscript{{nl}} {sgn(min(dL.values()))} đến "
           f"{sgn(max(dL.values()))}). Vậy không có khác biệt nhất quán giữa hai vùng: dấu của $\\Delta$ "
           f"phụ thuộc cách tách từ.")
else:
    lo_, hi_ = min(dS.values()), max(dS.values())
    reg = (f"$\\Delta$F1 nằm trong khoảng {sgn(lo_)} đến {sgn(hi_)} (F1 nới lỏng: {sgn(min(dL.values()))} đến "
           f"{sgn(max(dL.values()))}).")
macros["RegionText"] = reg

# ------------------------------------------------------------------ data quality, timing, outlier
macros.update({
    "vSkew": f(DQ.get("skew_abs_median"), 1) if DQ.get("skew_abs_median") is not None else "?",
    "vSkewHalf": pc(DQ.get("skew_over_0p5_pct"), 0), "vSkewMax": f(DQ.get("skew_abs_max"), 1)
    if DQ.get("skew_abs_max") is not None else "?",
    "vCid": pc(DQ.get("cid_pct")), "vRevPages": n(DQ.get("reversed_pages", 0)), "vPapers": n(S["papers"])})
LC = S["lat_corr"]
macros["vCorrOCR"] = rng([LC[m]["ref_words"] for m in ORDER if fam[m] == "OCR"], 2)
macros["vCorrFlor"] = f(LC["florence2"]["ref_words"], 2)
macros["vCorrQwen"] = f(LC["qwen2_5_vl_3b"]["ref_words"], 2)
macros["vCorrQwenTok"] = f(LC["qwen2_5_vl_3b"].get("gen_tokens"), 2)
CO = S["cer_outlier"]
macros["vOutContrib"] = f(CO["contrib"], 2)
macros["vOutModel"] = SHORT[CO["model"]]
macros["vOutContribOthers"] = rng([v for m, v in CO["per_model_contrib"].items() if m != CO["model"]], 2)
macros["vOutCER"] = n(round(CO["cer"])) if CO["cer"] >= 10 else f(CO["cer"], 1)
macros["vOutRef"] = n(CO["ref_words"])
macros["vCERnoOutQwen"] = f(S["models"]["qwen2_5_vl_3b"].get("cer_wo_garbage") or S["models"]["qwen2_5_vl_3b"]["cer"])
_ng = S["models"]["qwen2_5_vl_3b"].get("garbage_pages", 0)
macros["BangText"] = (f" Ở {n(_ng)} trang Qwen chỉ sinh chuỗi vô nghĩa (chủ yếu ``!'' = token 0), có lẽ do tràn số khi tính FP16 "
                      f"trên T4; bỏ các trang này, CER trung bình của Qwen là {macros['vCERnoOutQwen']}." if _ng else "")

# ------------------------------------------------------------------ key results (box on page 1)
best_s = max(ORDER, key=lambda m: M[m]["f1"])
best_v = max([m for m in ORDER if fam[m] == "VLM"], key=lambda m: M[m]["f1"])
dq_, dql = P["doctr_vs_qwen"], P["doctr_vs_qwen_len"]
key1 = (f"\\textbf{{{SHORT[best_s]}}} có F1 cao nhất ({f(M[best_s]['f1'])}, chỉ cần CPU); "
        f"\\textbf{{{SHORT[best_v]}}} là VLM tốt nhất ({f(M[best_v]['f1'])}, cần GPU).")
best_l = max(ORDER, key=lambda m: M[m]["f1_len"])
if abs(dql["diff"]) < abs(dq_["diff"]) / 2 or (dq_["diff"] > 0) != (dql["diff"] > 0):
    lead = (f"{SHORT[best_l]} vẫn dẫn đầu ({f(M[best_l]['f1_len'])}) nhưng "
            if best_l == best_s and best_s not in ("doctr", "qwen2_5_vl_3b") else "")
    key1 += (f" Khi bỏ dấu câu/ký hiệu trước khi so từ (F1 nới lỏng), {lead}docTR và Qwen gần ngang nhau "
             f"({f(M['doctr']['f1_len'])} so với {f(M['qwen2_5_vl_3b']['f1_len'])}; Qwen tốt hơn trên "
             f"{pc(dql['b_better_pct'], 0)} số trang): \\textbf{{xếp hạng phụ thuộc cách tách từ}}.")
macros["KeyRank"] = key1


# ------------------------------------------------------------------ qualitative examples (Fig. fig:qual)
_ASCII_TEX = {"\\": "\\textbackslash{}", "{": "\\{", "}": "\\}", "$": "\\$", "&": "\\&", "#": "\\#",
              "^": "\\^{}", "_": "\\_", "%": "\\%", "~": "\\~{}", "<": "\\textless{}", ">": "\\textgreater{}",
              "|": "\\textbar{}", "\"": "''"}
_UNI_TEX = {"−": "-", "–": "--", "—": "---", "‘": "`", "’": "'", "“": "``", "”": "''", "…": "\\ldots{}", "•": "\\textbullet{}",
            "†": "\\dag{}", "‡": "\\ddag{}", "∗": "*", "·": "$\\cdot$", "×": "$\\times$", "÷": "$\\div$", "±": "$\\pm$",
            "≤": "$\\le$", "≥": "$\\ge$", "≠": "$\\ne$", "≈": "$\\approx$", "∼": "$\\sim$", "∞": "$\\infty$",
            "∑": "$\\sum$", "∏": "$\\prod$", "∫": "$\\int$", "√": "$\\surd$", "∂": "$\\partial$", "∇": "$\\nabla$",
            "∈": "$\\in$", "∉": "$\\notin$", "⊂": "$\\subset$", "∪": "$\\cup$", "∩": "$\\cap$", "→": "$\\to$",
            "←": "$\\leftarrow$", "⇒": "$\\Rightarrow$", "↔": "$\\leftrightarrow$", "°": "$^\\circ$", "′": "$'$",
            "∝": "$\\propto$", "≡": "$\\equiv$", "⊗": "$\\otimes$", "⊕": "$\\oplus$", "ℏ": "$\\hbar$", "ℓ": "$\\ell$",
            "\u00a0": " ", "\u200b": ""}
_GREEK = {"alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu", "nu",
          "xi", "pi", "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega"}


def _greek(c):
    """Greek letter -> math command ($\\omega$, $\\Omega$); None if not a Greek letter LaTeX knows."""
    try:
        name = unicodedata.name(c)
    except ValueError:
        return None
    m = _re.fullmatch(r"GREEK (SMALL|CAPITAL) LETTER ([A-Z]+)", name)
    if not m:
        return None
    w = m.group(2).lower().replace("lamda", "lambda")
    if w not in _GREEK:
        return None
    if m.group(1) == "CAPITAL":
        cap = w.capitalize()
        return f"$\\{cap}$" if cap in ("Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi",
                                       "Omega") else None
    return "$\\varepsilon$" if w == "epsilon" else ("$o$" if w == "omicron" else f"$\\{w}$")


_VI_LETTERS = set("àáâãèéêìíòóôõùúýăđĩũơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ"
                  "ÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝĂĐĨŨƠƯẠẢẤẦẨẪẬẮẰẲẴẶẸẺẼẾỀỂỄỆỈỊỌỎỐỒỔỖỘỚỜỞỠỢỤỦỨỪỬỮỰỲỴỶỸ")


def _plain(c):
    """compatibility decomposition of a non-ASCII char if it is plain ASCII letters/digits (ligatures fi/ffi, full-width
    or sub/superscript digits) -> 'ffi', '2', ...; else None."""
    d = unicodedata.normalize("NFKC", c)
    return d if d and d.isascii() and d.isalnum() else None


def tex_esc(t):
    """Text from a model/GT -> LaTeX that compiles with T5 + utf8: ASCII specials escaped, common math/Greek symbols
    mapped to commands, accented Latin letters kept (Vietnamese T5 covers them) or reduced to their base letter,
    anything else (CJK, rare symbols) shown as '?'."""
    out = []
    for c in t:
        if c in _ASCII_TEX:
            out.append(_ASCII_TEX[c])
        elif ord(c) < 128:
            out.append(c)
        elif c in _UNI_TEX:
            out.append(_UNI_TEX[c])
        elif _greek(c):
            out.append(_greek(c))
        elif c in _VI_LETTERS:
            out.append(c)
        elif _plain(c):
            out.append(_plain(c))
        else:
            base = unicodedata.normalize("NFKD", c)[0]
            out.append(base if ord(base) < 128 and base.isalnum() else "?")
    return "".join(out)


def lwords(t):
    t = unicodedata.normalize("NFKC", t).casefold()
    return _re.sub(r"[^\w]+", " ", t).split()


def clip_words(tokens, n_max, center=None):
    if len(tokens) <= n_max:
        return tokens, False, False
    a = 0 if center is None else max(0, min(center - n_max // 3, len(tokens) - n_max))
    return tokens[a:a + n_max], a > 0, a + n_max < len(tokens)


def align_index(gt_tok, toks, gi):
    """index in the prediction tokens aligned with GT token gi (difflib on normalised tokens), None if no match."""
    import difflib
    a = [" ".join(lwords(t)) for t, _ in gt_tok]
    b = [" ".join(lwords(t)) for t in toks]
    pos = None
    for blk in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        if blk.size and blk.a <= gi:
            pos = blk.b + min(gi - blk.a, blk.size)
    return pos


def fmt_pred(text, gt_words, hidden, n_max=16, gt_tok=None, gi=None):
    toks = text.split()
    center = next((i for i, t in enumerate(toks) if set(lwords(t)) & hidden), None)
    if center is None and gi is not None:  # same place as the GT line (around the hidden words)
        center = align_index(gt_tok, toks, gi)
    toks, pre, post = clip_words(toks, n_max, center)
    outw = []
    for t in toks:
        w = set(lwords(t))
        e = tex_esc(t)
        if w & hidden:
            outw.append("\\recw{%s}" % e)
        elif w and not w <= gt_words:
            outw.append("\\err{%s}" % e)
        else:
            outw.append(e)
    return ("\\ldots{} " if pre else "") + " ".join(outw) + (" \\ldots" if post else "")


REG_VI = {"text": "vùng chữ", "nontext": "vùng không chữ"}
SHOW = {1: ["qwen2_5_vl_3b", "tesseract"], 2: ["qwen2_5_vl_3b", "paddleocr"],
        3: ["qwen2_5_vl_3b", "easyocr", "tesseract"]}
GT_WORDS = {1: 26, 2: 20, 3: 0}  # GT words shown (0 = no GT line: the first model reproduces it)
OTHER_COL = {1: "verse in the box: multiscale simulations of cosmic structure\u201d. We"}  # GT tokens of the other column
HEAD = {3: "vùng không chữ, trang gần như toàn hình; GT chỉ có {ref} từ chú thích"}
FALLBACK = {  # used until oprb_97 (new version) has produced the example texts
    1: ("vùng chữ, mực đen 0,5\\%, 1.119 từ GT",
        "\\textbf{GT:} \\ldots{} 7 pute the cosmic shear power spectrum, and then changed the model \\emph{verse in the box: "
        "multiscale simulations of cosmic structure''. we} parameters (that in\\ldots\\par "
        "\\textbf{Qwen 0,839 (bị cắt):} \\ldots{} and then changed the model parameters (that in their case also include a "
        "redshift modulation\\ldots\\par \\textbf{Tesseract 0,228:} \\ldots{} supernova \\err{fax}: probe of nonlinear "
        "structure \\err{growl} 7 \\err{pect owt eran mt ie}\\ldots\\par docTR 0,788 \\textbullet{} EasyOCR 0,137 "
        "\\textbullet{} Florence-2 0,258 (bị cắt)."),
    2: ("vùng chữ, nhiều công thức, 880 từ GT",
        "\\textbf{GT:} a classical laser field with a frequency $\\omega_L$ and coupling \\emph{where L} strength $\\Omega$. "
        "the classical laser field\\ldots\\par \\textbf{Qwen 0,762:} a classical laser field with a frequency \\err{l} and "
        "coupling strength. \\ldots{} by = (e0 - e2) / h - \\err{l}\\par \\textbf{EasyOCR 0,226:} and coupling \\err{wlie} "
        "classical \\err{lauser fick]} with \\err{se9 uenc yu\\}} \\ldots\\par \\emph{Qwen bỏ mất $\\omega$ và $\\Omega$, chỉ "
        "giữ chỉ số dưới L.}"),
    3: ("vùng không chữ, trang gần như toàn hình; GT chỉ có 28 từ chú thích",
        "\\textbf{Qwen 0,982:} figure 2: simulation study. computational time (top), adjusted rand index (middle) and "
        "proportion of correct classifications (bottom) for d = 20 (left) and d = 40 (right).\\par \\textbf{EasyOCR 0,525:} "
        "\\err{8 8 (@iboi) 4om \\#w purd ijaioz} figure simulation study\\ldots\\par \\textbf{Tesseract 0,000:} rỗng. "
        "\\emph{docTR: recall 1,000, precision 0,304 vì đọc cả chữ trong hình (GT không có).}"),
}
DENS_TXT = {"0p5pct": "0,5\\%", "1p0pct": "1\\%", "2p0pct": "2\\%", "n/a": ""}
exs = {e["example"]: e for e in X.get("examples", []) if e.get("texts")}
for i, letter in ((1, "A"), (2, "B"), (3, "C")):
    e = exs.get(i)
    if e is None:
        head, body = FALLBACK[i]
        macros[f"QualHead{letter}"], macros[f"QualBody{letter}"] = head, body
        continue
    T = e["texts"]
    region = REG_VI["nontext" if e["uid"].startswith("nontext/") else "text"]
    _ty = TYPE_VI.get(e["occlusion_type"], e["occlusion_type"])
    head = (f"{region}, {_ty if _ty == e['occlusion_type'] else _ty.lower()} "
            f"{DENS_TXT.get(e['occlusion_density'], '')}, {n(T['ref_words'])} từ GT").replace(" ,", ",")
    if i in HEAD:
        head = HEAD[i].format(ref=n(T["ref_words"]))
    gt_tok = T["gt"]
    gt_words = {w for t, _ in gt_tok for w in lwords(t)}
    hidden = set(T.get("hidden_words", []))  # fully hidden AND never visible elsewhere on the page
    hid_idx = next((j for j, (_, k) in enumerate(gt_tok) if k), None)
    other = set()  # indices of the GT tokens of the other column (shown in italics)
    if i in OTHER_COL:
        oc_ = OTHER_COL[i].split()
        for j in range(len(gt_tok) - len(oc_) + 1):
            if [t for t, _ in gt_tok[j:j + len(oc_)]] == oc_:
                other = set(range(j, j + len(oc_)))
                break
    lines = []
    if GT_WORDS.get(i, 20):
        a0 = max(0, min(hid_idx - GT_WORDS[i] // 3, len(gt_tok) - GT_WORDS[i])) if hid_idx is not None else 0
        toks = list(enumerate(gt_tok))[a0:a0 + GT_WORDS[i]]
        pre, post = a0 > 0, a0 + GT_WORDS[i] < len(gt_tok)
        gt_s = " ".join(("\\hidw{%s}" % tex_esc(t)) if k else ("\\emph{%s}" % tex_esc(t)) if j in other else tex_esc(t)
                        for j, (t, k) in toks).replace("} \\emph{", " ")
        lines.append("\\textbf{GT:} " + ("\\ldots{} " if pre else "") + gt_s + (" \\ldots" if post else ""))
    shown = [m for m in SHOW[i] if m in T["models"]]
    for m in shown:
        r = T["models"][m]
        lab = f"{SHORT[m]} {f(r['f1'])}" + (" (bị cắt)" if r["truncated"] else "")
        if not r.get("hyp_words"):
            body_ = "rỗng."
        elif r["excerpt"]:
            body_ = fmt_pred(r["excerpt"], gt_words, hidden, gt_tok=gt_tok, gi=hid_idx)
        else:
            body_ = "\\emph{không có đoạn tương ứng}"
        lines.append(f"\\textbf{{{lab}:}} " + body_)
    rest = [m for m in ORDER if m in T["models"] and m not in shown]
    if not hidden:  # with hidden words, the note below already lists every model
        lines.append(" \\textbullet{} ".join(f"{SHORT[m]} {f(T['models'][m]['f1'])}" + (" (bị cắt)" if T["models"][m]["truncated"] else "")
                                             for m in rest) + ".")
    notes = []
    if hidden:
        hw = sorted(hidden)
        cnt = {m: len(set(T["models"][m]["hidden_found"]) & hidden) for m in T["models"]}
        found_ = [m for m in ORDER if cnt.get(m)]
        if len(found_) == 1:
            notes.append(f"Chỉ {SHORT[found_[0]]} tìm lại được {cnt[found_[0]]}/{len(hw)} từ bị che kín; "
                         f"các mô hình khác: 0.")
        else:
            notes.append(f"Tìm lại {len(hw)} từ bị che kín: "
                         + ", ".join(f"{SHORT[m]} {cnt[m]}" for m in ORDER if m in cnt) + ".")
    fig_ = [m for m in ORDER if T["models"].get(m) and T["models"][m]["recall"] >= 0.85
            and T["models"][m]["precision"] < 0.6]
    if fig_:
        notes.append(f"{names(fig_)}: recall {'/'.join(f(T['models'][m]['recall']) for m in fig_)} nhưng precision "
                     f"{'/'.join(f(T['models'][m]['precision']) for m in fig_)} vì đọc cả chữ trong hình (GT không có).")
    if notes and not hidden and lines and lines[-1].endswith("."):
        lines[-1] += " \\emph{" + " ".join(notes) + "}"
    elif notes:
        lines.append("\\emph{" + " ".join(notes) + "}")
    macros[f"QualHead{letter}"], macros[f"QualBody{letter}"] = head, "\\par ".join(lines)

# ------------------------------------------------------------------ Fig. 3a labels
ANCH = {"tesseract": "west", "easyocr": "west", "doctr": "north east", "paddleocr": "west", "florence2": "west",
        "qwen2_5_vl_3b": "north east"}
LBL = {"tesseract": "Tesseract", "easyocr": "EasyOCR", "doctr": "docTR", "paddleocr": "PP-OCRv5 mobile",
       "florence2": "Florence-2-base", "qwen2_5_vl_3b": "Qwen2.5-VL-3B (NF4)"}
# x of Fig. 3a: same-hardware time (oprb_96, see make_tables.TM) if available, else the time of the main runs
_x = {m: (TM[m]["lat"] if HAS_T else M[m]["lat"]) for m in ORDER}
if HAS_T:
    ANCH.update(doctr="west", easyocr="east", qwen2_5_vl_3b="north east", tesseract="north", paddleocr="west",
                florence2="west")
    LBL = {**LBL, "paddleocr": "PP-OCRv5"}  # short label: docTR's point is just to the right
out["plot_labels"] = "\n".join(f"\\node[anchor={ANCH[m]}, text=c{fam[m]}] at (axis cs:{_x[m]:.3f},{M[m]['f1']:.4f}) "
                               f"{{{LBL[m]}}};" for m in ORDER)
_gpu = [m for m in ORDER if M[m].get("lat_gpu") is not None and not HAS_T]  # all on T4 already when HAS_T
macros["GpuPoints"] = "".join(
    f"\\addplot[only marks, mark=o, mark size=2.6pt, thick, color=cOCR, forget plot] coordinates {{({M[m]['lat_gpu']:.3f},{M[m]['f1']:.4f})}};"
    for m in _gpu)
out["plot_labels"] += "".join(f"\n\\node[anchor=west, text=cOCR] at (axis cs:{M[m]['lat_gpu']:.3f},{M[m]['f1']:.4f}) {{{LBL[m]} (T4)}};"
                              for m in _gpu)
if "vLatGpuDoctr" in macros:
    macros["vQwenDoctrGpuRatio"] = f(M["qwen2_5_vl_3b"]["lat"] / M["doctr"]["lat_gpu"], 0)
macros["vFmax"] = f"{min(1.0, max(M[m]['f1_len'] for m in ORDER) + 0.06):.2f}"
macros["vQwenFlorRatio"] = f(M["qwen2_5_vl_3b"]["lat"] / M["florence2"]["lat"], 0)
if HAS_T:  # same-hardware timing (oprb_96)
    for m in ORDER:
        macros[f"vTLat{KEY[m]}"] = f(TM[m]["lat"], 2)
    macros["vTN"] = n(S["timing"]["n_pages"])
    macros["vTQwenPaddle"] = f(TM["qwen2_5_vl_3b"]["lat"] / TM["paddleocr"]["lat"], 0)
    macros["vTQwenFlor"] = f(TM["qwen2_5_vl_3b"]["lat"] / TM["florence2"]["lat"], 0)
    _gain = [TM[m]["lat_main"] / TM[m]["lat"] for m in ORDER if fam[m] == "OCR" and TM[m]["device"] == "gpu"]
    macros["vTGpuGain"] = f"{f(min(_gain), 0)}--{f(max(_gain), 0)}"
    macros["vTFdiffOCR"] = fceil(max(abs(TM[m]["f1"] - TM[m]["f1_main"]) for m in ORDER if fam[m] == "OCR"))
    macros["vTFdiffVLM"] = fceil(max(abs(TM[m]["f1"] - TM[m]["f1_main"]) for m in ORDER if fam[m] == "VLM"))

# ------------------------------------------------------------------ hidden words, pipeline revisions
OCR_ = X.get("occlusion_recall", {})
if "qwen2_5_vl_3b|all" in OCR_:
    hq = OCR_["qwen2_5_vl_3b|all"]["hidden_recall"]
    others = [OCR_[f"{m}|all"]["hidden_recall"] for m in ORDER if m != "qwen2_5_vl_3b" and f"{m}|all" in OCR_]
    macros["vHidQwen"] = pc(100 * hq, 0)
    macros["vHidOthers"] = fceil(100 * max(others), 1) + "\\%"
else:
    macros["vHidQwen"], macros["vHidOthers"] = "?", "?"
REV = X.get("revisions", {})
rev2 = {m: REV.get(m, 1) >= 2 for m in ("doctr", "paddleocr")}
macros["vDoctrBox"] = "khung nghiêng" if rev2["doctr"] else "khung thẳng"
macros["vPaddleRec"] = ("rec tiếng Anh" if rev2["paddleocr"] else "rec đa ngôn ngữ (thiên tiếng Trung)")
_dk = [SHORT[m] for m in ("doctr", "paddleocr") if rev2[m]]
macros["vDeskew"] = ((" và ".join(_dk) + " xếp hộp sau khi xoay bù độ nghiêng của trang")
                     if _dk else "trên hộp bao thẳng trục")
FL = X.get("posthoc_loop_stop") or {}
_fl = [m for m in ("florence2", "qwen2_5_vl_3b") if m in FL]
macros["vFlorLoopNote"] = (
    "Bộ dừng lặp (đoạn lặp $\\ge$3 lần) được áp hậu kỳ lên output đã lưu của VLM ("
    + ", ".join(f"{SHORT[m]} cắt {n(FL[m]['cut'])} trang" for m in _fl)
    + "); do re-tokenize BPE có thể gộp ký tự lặp (vd.\\ chuỗi ``!'' thành 8 ký tự/token), "
      "điểm cắt hậu kỳ có thể dài hơn chạy trực tiếp và không giảm thời gian đã đo. ") if _fl else ""
macros["vLoopQwen"] = ", dừng khi lặp (hậu kỳ)" if FL.get("qwen2_5_vl_3b", {}).get("cut") else ""
macros["vLoopFlor"] = ", dừng khi lặp (hậu kỳ)" if FL.get("florence2", {}).get("cut") else ""
MI = X.get("model_info", {})


def _mi(m, key, fallback, fmt):
    v = (MI.get(m) or {}).get(key)
    return fmt(v) if isinstance(v, (int, float)) and v else fallback


_mb = lambda v: f"{v:,.0f}".replace(",", ".") + "\\,MB"
macros["vParDoctr"] = _mi("doctr", "params_m", "41\\,M", lambda v: f"{v:.0f}\\,M")
macros["vMBDoctr"] = _mi("doctr", "weights_mb", "158\\,MB", _mb)
macros["vMBPaddle"] = _mi("paddleocr", "weights_mb", "21\\,MB", _mb)
macros["vSkewScope"] = (" (tạm tính trên trang vùng không chữ)" if DQ.get("provisional") else "")
# qualitative caption: depends on whether the generated examples (with hidden words) are in extras.json
macros["QualCaption"] = (
    "Ví dụ định tính. Trái: cả trang, \\textcolor[HTML]{257DE0}{khung xanh} = vùng cắt, \\textcolor[HTML]{D62828}{ô đỏ} = "
    "từ GT bị che mất. Giữa: ảnh cắt đúng đoạn trích. Phải: " +
    ("dự đoán kèm F1 cả trang; \\hidw{gạch đỏ} = từ bị che kín, \\recw{xanh} = từ bị che được khôi phục, "
     "\\err{đỏ} = không có trong GT" + ("; \\emph{nghiêng} trong GT = token của cột bên kia chen vào giữa câu."
                                       if any(j in exs for j in OTHER_COL) else ".") if exs else
     "dự đoán (đã chuẩn hoá) kèm F1 cả trang. \\err{Đỏ} = đọc sai; \\emph{nghiêng} trong GT = token của cột bên kia chen "
     "vào giữa câu."))
