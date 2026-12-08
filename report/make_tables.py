#!/usr/bin/env python3
"""Generate the LaTeX tables / plot data of the Vietnamese report from stats.json (see stats_vi.py).
Numbers use the Vietnamese convention: decimal comma (0,712) and thousands dot (2.500)."""
import json
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = json.load(open(HERE / "stats.json"))
M = S["models"]
ORDER = ["tesseract", "easyocr", "doctr", "paddleocr", "florence2", "qwen2_5_vl_3b"]
NAME = {"tesseract": "Tesseract 5 (LSTM)", "easyocr": "EasyOCR", "doctr": "docTR",
        "paddleocr": "PP-OCRv5 mobile", "florence2": "Florence-2-base", "qwen2_5_vl_3b": "Qwen2.5-VL-3B (NF4)"}
KEY = {"tesseract": "Tess", "easyocr": "Easy", "doctr": "Doctr", "paddleocr": "Paddle", "florence2": "Flor",
       "qwen2_5_vl_3b": "Qwen"}  # suffix of the LaTeX number macros (\\vF<key>, \\vFL<key>, ...)
SHORT = {"tesseract": "Tesseract", "easyocr": "EasyOCR", "doctr": "docTR", "paddleocr": "PP-OCRv5",
         "florence2": "Florence-2", "qwen2_5_vl_3b": "Qwen"}
TYPES = ["Black_Ink", "Sim", "Through_Dust", "Through_Stamp", "White_Burnt", "White_Whitener"]
TYPE_VI = {"Black_Ink": "Mực đen", "Sim": "Sim", "Through_Dust": "Bụi", "Through_Stamp": "Con dấu",
           "White_Burnt": "Cháy trắng", "White_Whitener": "Bút xoá"}
DENS = ["0p5pct", "1p0pct", "2p0pct", "n/a"]
DENS3 = DENS[:3]  # "n/a" = Sim + Through_Stamp: not a density level (shown in grey, outside the heat map)
DENS_VI = {"0p5pct": "0,5\\%", "1p0pct": "1\\%", "2p0pct": "2\\%", "n/a": "không"}


def f(x, nd=3):
    return "--" if x is None else f"{x:.{nd}f}".replace(".", ",")


def n(x):
    return f"{int(x):,}".replace(",", ".")


def sgn(x, nd=3):
    """signed number with a typographic minus."""
    return ("$+$" if x > 0 else "$-$" if x < 0 else "") + f(abs(x), nd)


def best(vals, high=True):
    """index of the best value (ignoring None)."""
    ok = [(v, i) for i, v in enumerate(vals) if v is not None]
    return (max if high else min)(ok)[1]


def col(key, high, nd=3, src=None):
    vals = [(src or M)[m][key] for m in ORDER]
    b = best(vals, high)
    return [("\\textbf{%s}" % f(v, nd)) if i == b else f(v, nd) for i, v in enumerate(vals)]


out = {}

# ---- Table: dataset (two blocks side by side) ----
ds = S["dataset"]
tr = ds["type_region"]
dr = ds["density_region"]
br = ds["by_region"]


def tlabel(t):
    tt = "\\texttt{%s}" % t.replace("_", "\\_")
    return tt if TYPE_VI[t] == t else f"{TYPE_VI[t]} ({tt})"


# one compact table: rows = region, columns = occlusion type | density | pages | GT words per page
def drow(label, c, bold=False):
    if c is None:
        tt = [tr[t]["text"] + tr[t]["nontext"] for t in TYPES]
        dd = [dr[d]["text"] + dr[d]["nontext"] for d in DENS]
        pg, med, mu = ds["all"]["pages"], ds["all"]["words_median"], ds["all"]["words_mean"]
    else:
        tt, dd = [tr[t][c] for t in TYPES], [dr[d][c] for d in DENS]
        pg, med, mu = br[c]["pages"], br[c]["words_median"], br[c]["words_mean"]
    cells = [n(x) for x in tt] + [n(x) for x in dd] + [n(pg), f(med, 0), f(mu, 0)]
    if bold:
        cells = ["\\textbf{%s}" % x for x in cells]
    return f"{label} & " + " & ".join(cells) + " \\\\"


out["tab_data"] = "\n".join([
    "\\begin{tabular}{@{}l" + "r" * 6 + "|" + "r" * 4 + "|rrr@{}}", "\\toprule",
    "& \\multicolumn{6}{c|}{Loại vật che} & \\multicolumn{4}{c|}{Mật độ che} & & \\multicolumn{2}{c}{Từ GT/trang} \\\\",
    "Vùng bị che & " + " & ".join(TYPE_VI[t] for t in TYPES) + " & " + " & ".join(DENS_VI[d] for d in DENS)
    + " & Trang & trung vị & TB \\\\", "\\midrule",
    drow("Vùng chữ", "text"), drow("Vùng không chữ", "nontext"), drow("\\textbf{Tổng}", None, bold=True),
    "\\bottomrule", "\\end{tabular}"])

# ---- Table: main results ----
cols = [col("cer", False), col("cer_median", False), col("wer", False), col("p", True), col("r", True), col("f1", True),
        col("f1_len", True)]
ci = [f"[{f(M[m]['f1_ci'][0])}; {f(M[m]['f1_ci'][1])}]" for m in ORDER]
fam = {m: ("OCR" if m in ("tesseract", "easyocr", "doctr", "paddleocr") else "VLM") for m in ORDER}
_lat_best = {g: min((m for m in ORDER if fam[m] == g), key=lambda m: M[m]["lat"]) for g in ("OCR", "VLM")}
lat = [("\\textbf{%s}" % f(M[m]["lat"], 2)) if m in _lat_best.values() else f(M[m]["lat"], 2) for m in ORDER]
hw = {m: ("CPU" if fam[m] == "OCR" else "T4") for m in ORDER}
# same-hardware timing (oprb_96: 100 pages, 1 T4, batch 1; Tesseract on 1 CPU core) -> extra column
TM = S.get("timing", {}).get("models", {})
HAS_T = all(m in TM for m in ORDER)
if HAS_T:
    _t_best = min(ORDER, key=lambda m: TM[m]["lat"])
    tlat = [("\\textbf{%s}" % f(TM[m]["lat"], 2) if m == _t_best else f(TM[m]["lat"], 2))
            + (" (CPU)" if TM[m]["device"] == "cpu" else "") for m in ORDER]
body = []
for i, m in enumerate(ORDER):
    tr_ = f(M[m]["trunc_pct"], 1) if fam[m] == "VLM" else "--"
    if i and fam[m] != fam[ORDER[i - 1]]:
        body.append("\\midrule")
    mixed = "$^\\ddagger$" if M[m].get("lat_gpu") is not None else ""
    tcell = f" & {tlat[i]}" if HAS_T else ""
    body.append(f"{NAME[m]} & " + " & ".join(c[i] for c in cols) + f" & {ci[i]} & {lat[i]} ({hw[m]}){mixed}{tcell} & {tr_} \\\\")
out["tab_main"] = "\n".join([
    "\\begin{tabular}{@{}lrrrrrrrcr%sr@{}}" % ("r" if HAS_T else ""), "\\toprule",
    "Mô hình & CER$\\downarrow$ & CER\\textsubscript{tv}$\\downarrow$ & WER$\\downarrow$ & P$\\uparrow$ & R$\\uparrow$ & F1$\\uparrow$ & "
    "F1\\textsubscript{nl}$\\uparrow$ & KTC 95\\% của F1 & s/trang$\\downarrow$ & "
    + ("s/trang\\textsubscript{T4}$\\downarrow$ & " if HAS_T else "") + "Cắt \\% \\\\", "\\midrule", *body,
    "\\bottomrule", "\\end{tabular}"])

# ---- Table: text vs non-text region ----
reg = {m: M[m]["by_region"] for m in ORDER}
body = []
for m in ORDER:
    t, nt = reg[m]["text"], reg[m]["nontext"]
    body.append(f"{NAME[m]} & {f(t['cer_median'])} & {f(nt['cer_median'])} & {f(t['wer'])} & {f(nt['wer'])} & "
                f"{f(t['f1'])} & {f(nt['f1'])} & {f(t['f1_len'])} & {f(nt['f1_len'])} & "
                f"{sgn(nt['f1'] - t['f1'])} & {sgn(nt['f1_len'] - t['f1_len'])} \\\\")
out["tab_region"] = "\n".join([
    "\\begin{tabular}{@{}lrrrrrrrrrr@{}}", "\\toprule",
    "& \\multicolumn{2}{c}{CER\\textsubscript{tv}$\\downarrow$} & \\multicolumn{2}{c}{WER$\\downarrow$} & "
    "\\multicolumn{2}{c}{F1$\\uparrow$} & \\multicolumn{2}{c}{F1\\textsubscript{nl}$\\uparrow$} & "
    "\\multicolumn{2}{c}{$\\Delta$ (không chữ $-$ chữ)} \\\\",
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(l){10-11}",
    "Mô hình & Chữ & K.chữ & Chữ & K.chữ & Chữ & K.chữ & Chữ & K.chữ & F1 & F1\\textsubscript{nl} \\\\", "\\midrule",
    *body, "\\bottomrule", "\\end{tabular}"])

# ---- Table: robustness (F1 by occlusion type and density, heat-map cells + Kruskal-Wallis p) ----
def mix(hexcol, pct):
    """pct% of hexcol mixed with white (pure-LaTeX free: computed here)."""
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (0, 2, 4))
    k = pct / 100
    return "%02X%02X%02X" % tuple(round(255 - (255 - c) * k) for c in (r, g, b))


def heat(vals, scale=0.03):
    """cells coloured by the deviation from the row mean: blue = above, orange = below (|dev| >= scale -> 55%)."""
    mu = sum(vals) / len(vals)
    hi, lo = max(vals), min(vals)
    out = []
    for v in vals:
        d = v - mu
        pct = min(abs(d) / scale, 1) * 55
        c = mix("257DE0" if d > 0 else "F47230", pct)
        txt = ("\\textbf{%s}" % f(v)) if v == hi else ("\\underline{%s}" % f(v)) if v == lo else f(v)
        out.append("\\cellcolor[HTML]{%s}%s" % (c, txt))
    return out


def pval(p):
    if p < 0.001:
        return "\\textbf{$<$0,001}"
    txt = f(p, 3 if p < 0.1 else 2)
    return "\\textbf{%s}" % txt if p < 0.05 else txt


KW = S["robust"]["kruskal"]
body = []
avg_t = {t: sum(M[m]["by_type"][t] for m in ORDER) / len(ORDER) for t in TYPES}
avg_d = {d: sum(M[m]["by_density"][d] for m in ORDER) / len(ORDER) for d in DENS}
avg_tc = {t: sum(M[m]["by_type_cer_median"][t] for m in ORDER) / len(ORDER) for t in TYPES}
for m in ORDER:
    tv = heat([M[m]["by_type"][t] for t in TYPES])
    dv = heat([M[m]["by_density"][d] for d in DENS3]) + ["\\textcolor{ink2}{%s}" % f(M[m]["by_density"]["n/a"])]
    body.append(f"{NAME[m]} & " + " & ".join(tv) + " & " + pval(KW[m]["type"]["p"]) + " & " + " & ".join(dv)
                + " & " + pval(KW[m]["density"]["p"]) + " \\\\")
body.append("\\midrule")
body.append("Trung bình F1 & " + " & ".join(heat([avg_t[t] for t in TYPES], 0.015)) + " & & "
            + " & ".join(heat([avg_d[d] for d in DENS3], 0.015) + ["\\textcolor{ink2}{%s}" % f(avg_d["n/a"])])
            + " & \\\\")
body.append("CER trung vị$\\downarrow$ & " + " & ".join(f(avg_tc[t]) for t in TYPES) + " & & & & & & \\\\")
pages_t = [n(S['dataset']['type_region'][t]['text'] + S['dataset']['type_region'][t]['nontext']) for t in TYPES]
pages_d = [n(S['dataset']['density_region'][d]['text'] + S['dataset']['density_region'][d]['nontext']) for d in DENS]
body.append("Số trang & " + " & ".join(pages_t) + " & & " + " & ".join(pages_d) + " & \\\\")
out["tab_robust"] = "\n".join([
    "\\begin{tabular}{@{}l" + "c" * 6 + "r|" + "c" * 4 + "r@{}}", "\\toprule",
    "& \\multicolumn{7}{c|}{Loại vật che} & \\multicolumn{5}{c}{Mật độ che} \\\\",
    "Mô hình & " + " & ".join(TYPE_VI[t] for t in TYPES) + " & $p$ & " + " & ".join(DENS_VI[d] for d in DENS)
    + " & $p$ \\\\", "\\midrule", *body, "\\bottomrule", "\\end{tabular}"])

# ---- variance decomposition of the page F1 (horizontal bars) ----
VAR = S["robust"]["variance_pct"]
VAR_VI = [("page", "Trang (nội dung, bố cục)"), ("model", "Mô hình"), ("residual", "Tương tác mô hình $\\times$ trang"),
          ("region", "Vùng che (chữ / không chữ)"), ("type", "Loại vật che"), ("density", "Mật độ che$^\\dagger$")]

# ---- occlusion analysis from the Kaggle notebook oprb_97 (extras/extras.json), optional ----
EX = HERE / "extras" / "extras.json"
macros = {"OccText": "\\textit{[Chạy notebook \\texttt{oprb\\_97\\_report\\_extras} để có số liệu về từ bị che]}",
          "LabelText": "", "vOccFullNote": "", "vHidWords": "?", "vHidSim": "?", "vHidNontext": "?", "vHidText": "?"}
if EX.exists():
    X = json.load(open(EX))
    sh = X["occluded_share"]
    oc = X["occlusion_recall"]

    def pct(x):
        return f(x, 1) + "\\%"

    rows = []
    HAS_FULL = all("full_recall" in oc.get(f"{m}|all", {}) for m in ORDER) and any(
        abs(oc[f"{m}|all"]["full_recall"] - oc[f"{m}|all"]["hidden_recall"]) > 5e-4 for m in ORDER)
    hid = {m: oc[f"{m}|all"]["hidden_recall"] for m in ORDER if f"{m}|all" in oc}
    vis = {m: oc[f"{m}|all"]["visible_recall"] for m in ORDER if f"{m}|all" in oc}
    for m in ORDER:
        if m not in hid:
            continue
        r = oc[f"{m}|all"]
        full = f" & {f(r['full_recall'])}" if HAS_FULL else ""
        rows.append(f"{NAME[m]} & {f(vis[m])} & {f(hid[m])} & [{f(r['hidden_lo'], 2)}; {f(r['hidden_hi'], 2)}]{full} \\\\")
    out["tab_occ"] = "\n".join([
        "\\begin{tabular}{@{}lrrc" + ("r" if HAS_FULL else "") + "@{}}", "\\toprule",
        "Mô hình & \\multicolumn{1}{c}{Thấy} & \\multicolumn{1}{c}{Bị che} & KTC 95\\%" + (" & Che kín" if HAS_FULL else "")
        + " \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"])
    _dq = X.get("data_quality", {})
    macros["vOccFullNote"] = ("; ``Che kín'' = chỉ token vắng hẳn trong \\texttt{annots}" if HAS_FULL else
                              f"; chỉ {n(_dq['hidden_partial_tokens'])}/{n(_dq['hidden_partial_tokens'] + _dq['hidden_full_tokens'])}"
                              f" token bị che một phần"
                              if _dq.get("hidden_full_tokens") else "")
    macros["vHidWords"] = n(oc["qwen2_5_vl_3b|all"]["hidden_words"]) if "qwen2_5_vl_3b|all" in oc else "?"
    macros["vHidSim"] = pct(100 * oc["qwen2_5_vl_3b|type:Sim"]["hidden_recall"]) if "qwen2_5_vl_3b|type:Sim" in oc else "?"
    macros["vHidNontext"] = pct(sh["region:nontext"]["hidden_words_pct"])
    macros["vHidText"] = pct(sh["region:text"]["hidden_words_pct"])
    lrv = X["label_recall"]
    for m in ORDER:
        for reg in ("text", "nontext"):
            k = f"{m}|{reg}|body"
            if k in lrv:
                macros[f"vBody{KEY[m]}{'T' if reg == 'text' else 'N'}"] = f(lrv[k]["recall"])
    # data-driven sentences (the conclusion follows the numbers, whatever they are)
    a = sh["all"]["hidden_words_pct"]
    dens = "/".join(f(sh[f"density:{d}"]["hidden_words_pct"], 1) for d in ("0p5pct", "1p0pct", "2p0pct")
                    if f"density:{d}" in sh)
    see = [t for t in ("Through_Stamp", "Through_Dust") if f"type:{t}" in sh]
    txt = (f"Chỉ {pct(a)} số từ GT thực sự bị che ({dens}\\% ở mật độ 0,5/1/2\\%)")
    if see and max(sh[f"type:{t}"]["hidden_words_pct"] for t in see) < 0.3:
        txt += ("; con dấu và bụi gần như không che từ nào (chữ vẫn nhìn xuyên qua)")
    txt += f", nên recall giảm tối đa khoảng {f(a / 100, 2)}. "
    best = max(hid, key=hid.get)
    rest = {m: v for m, v in hid.items() if m != best}
    r_all = oc[f"{best}|all"]
    if hid[best] > 3 * max(rest.values()) and hid[best] - max(rest.values()) > 0.05:
        txt += (f"Trên những từ \\emph{{chỉ}} nằm dưới vật che (Bảng~\\ref{{tab:occ}}), {SHORT[best]} tìm lại được "
                f"{pct(100 * hid[best])} (KTC [{f(r_all['hidden_lo'], 2)}; {f(r_all['hidden_hi'], 2)}]), còn các mô hình "
                f"khác chỉ {f(100 * min(rest.values()), 1)}--{pct(100 * max(rest.values()))}"
                + (f" ({SHORT[best]} trên Sim: {pct(100 * oc[best + '|type:Sim']['hidden_recall'])}), dù prompt yêu cầu không bịa chữ: "
                   f"mô hình ngôn ngữ của {SHORT[best]} có lẽ đoán lại từ bị che theo ngữ cảnh"
                   if fam[best] == "VLM" and f"{best}|type:Sim" in oc else ""))
    else:
        txt += (f"Trên những từ \\emph{{chỉ}} nằm dưới vật che (Bảng~\\ref{{tab:occ}}), mọi mô hình chỉ tìm lại "
                f"{f(100 * min(hid.values()), 1)}--{pct(100 * max(hid.values()))}, nên giả thuyết VLM đoán lại từ bị che "
                f"\\emph{{không}} được ủng hộ")
    macros["OccText"] = txt
    lr = X["label_recall"]
    ls = X["label_share"]

    def lrec(m, g):
        v = [lr[k] for k in (f"{m}|text|{g}", f"{m}|nontext|{g}") if k in lr]
        w = sum(x["words"] for x in v)
        return sum(x["recall"] * x["words"] for x in v) / w if w >= 200 else None

    eq = {m: lrec(m, "equation") for m in ORDER}
    bd = {m: lrec(m, "body") for m in ORDER}
    if all(v is not None for v in list(eq.values()) + list(bd.values())):
        e_t, e_n = ls["text|equation"]["share_pct"], ls["nontext|equation"]["share_pct"]
        c_n = ls["nontext|caption"]["share_pct"]
        macros["LabelText"] = (
            f"trang có vật che ở vùng chữ có nhiều công thức hơn ({pct(e_t)} nhóm text so với {pct(e_n)} số từ GT của nhóm nontext), mà công thức gần như "
            f"không đọc được (recall {f(min(eq.values()), 2)}--{f(max(eq.values()), 2)}, so với "
            f"{f(min(bd.values()), 2)}--{f(max(bd.values()), 2)} ở văn bản thường), còn trang có vật che ở vùng không chữ có nhiều chú thích "
            f"hình ({pct(c_n)}), vốn dễ đọc. ")
else:
    out["tab_occ"] = ("\\fbox{\\parbox{7.6cm}{\\centering\\footnotesize Chạy notebook \\texttt{oprb\\_97\\_report\\_extras}"
                      " trên Kaggle, giải nén vào \\texttt{bao\\_cao/extras/} rồi chạy lại \\texttt{make\\_tables.py}.}}")
exec(open(HERE / "make_text.py", encoding="utf-8").read())  # number macros, sentences, examples, Fig. 3
out["macros"] = "\n".join("\\newcommand{\\%s}{%s}" % (k, v) for k, v in macros.items())

# ---- plot data (pgfplots .dat files with a header row): F1 vs s/page, error types ----
dat = {}
for fm in ("OCR", "VLM"):
    # x = same-hardware time (oprb_96) when available, else the time of the main runs
    dat[f"plot_{fm.lower()}"] = "lat f1 fam name\n" + "\n".join(
        f"{(TM[m]['lat'] if HAS_T else M[m]['lat']):.3f} {M[m]['f1']:.4f} {fam[m]} {{{NAME[m]}}}"
        for m in ORDER if fam[m] == fm)
dat["plot_var"] = "name pct\n" + "\n".join(f"{{{lab}}} {VAR[k]:.3f}" for k, lab in VAR_VI)
dat["plot_f1len"] = "name f1 f1len\n" + "\n".join(f"{{{NAME[m]}}} {M[m]['f1']:.4f} {M[m]['f1_len']:.4f}" for m in ORDER)

for k, v in out.items():
    (HERE / f"{k}.tex").write_text(v + "\n")
    print("wrote", k)
for k, v in dat.items():
    (HERE / f"{k}.dat").write_text(v + "\n")
    print("wrote", k + ".dat")
print({t: round(v, 4) for t, v in avg_t.items()}, {d: round(v, 4) for d, v in avg_d.items()},
      {t: round(v, 4) for t, v in avg_tc.items()})
