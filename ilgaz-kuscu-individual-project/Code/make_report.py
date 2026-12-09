"""Builds ilgaz-kuscu-final-project.pdf: the report text, the result charts (matplotlib) and the equations (pdflatex).
Usage: python make_report.py ilgaz-kuscu-final-project.pdf
Needs matplotlib, playwright (chromium) and a LaTeX install with pdflatex and pdftocairo."""
import base64, html, io, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.mathtext import MathTextParser
from matplotlib.backends.backend_svg import FigureCanvasSVG
from playwright.sync_api import sync_playwright

OUT = sys.argv[1]
PHI = (1 + 5 ** 0.5) / 2
def grt_font_px(w): return w ** 0.5 / PHI
def grt_line_height(f, w): return round(PHI - (1 / (2 * PHI)) * (1 - w / (f * PHI) ** 2), 2)
W = 720
F_PROSE = max(16, min(grt_font_px(W), 16.67)); LH_PROSE = grt_line_height(F_PROSE, W)
F_CELL = max(13.33, grt_font_px(300)); LH_CELL = grt_line_height(F_CELL, 300)
PROSE_PT = F_PROSE * 0.75

matplotlib.rcParams["mathtext.fontset"] = "cm"
matplotlib.rcParams["svg.fonttype"] = "path"
_parser = MathTextParser("path")

def tex(expr, size_pt=PROSE_PT, display=False):
    w, h, d, _, _ = _parser.parse("$" + expr + "$", dpi=72, prop=matplotlib.font_manager.FontProperties(size=size_pt))
    w += 1.5
    fig = Figure(figsize=(w / 72, h / 72))
    fig.text(0, d / h, "$" + expr + "$", fontsize=size_pt, color="#212427")
    buf = io.StringIO(); FigureCanvasSVG(fig).print_svg(buf)
    uri = "data:image/svg+xml;base64," + base64.b64encode(buf.getvalue().encode()).decode()
    img = f'<img class="tex" src="{uri}" style="height:{h:.2f}pt;width:{w:.2f}pt;vertical-align:-{d:.2f}pt">'
    return f'<div class="eq-math">{img}</div>' if display else img

def rich(text, size_pt=PROSE_PT):
    parts = text.split("$")
    out = []
    for i, p in enumerate(parts):
        if i % 2: out.append(tex(p, size_pt))
        else:
            s = html.escape(p)
            s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
            s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
            out.append(s)
    return "".join(out)

def P(t): return f"<p>{rich(t)}</p>"
def H2(t, lead): return f'<div class="hgroup"><h2>{html.escape(t)}</h2><p class="lead">{rich(lead)}</p></div>'
def H3(t, lead): return f'<div class="hgroup"><h3>{html.escape(t)}</h3><p class="lead">{rich(lead)}</p></div>'
def KEEP(x): return f"<div class=\"keep\">{x}</div>"
import subprocess, tempfile, os
def EQ(e, scale=1.3):
    d = tempfile.mkdtemp()
    src = r"\documentclass[border=3pt,11pt]{standalone}\usepackage{amsmath}\begin{document}$\displaystyle " + e + r"$\end{document}"
    open(f"{d}/e.tex", "w").write(src)
    subprocess.run(["pdflatex", "-interaction=batchmode", "e.tex"], cwd=d, check=True, capture_output=True)
    subprocess.run(["pdftocairo", "-svg", "e.pdf", "e.svg"], cwd=d, check=True)
    svg = open(f"{d}/e.svg").read()
    w = float(re.search(r'width="([\d.]+)', svg).group(1)); h = float(re.search(r'height="([\d.]+)', svg).group(1))
    uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    return f'<div class="eq-math"><img src="{uri}" style="width:{w*scale:.1f}pt;height:{h*scale:.1f}pt"></div>'

def UL(items): return "<ul>" + "".join(f"<li>{rich(i)}</li>" for i in items) + "</ul>"
def TABLE(head, rows):
    h = "".join(f"<th>{html.escape(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{rich(c, 10)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"

# ---- chart: Markov order vs dev MCC, with the two 6-mer references
def chart():
    fig, ax = plt.subplots(figsize=(7.5, 2.3), dpi=200)
    orders = [0, 1, 3, 6, 8]; mcc = [0.337, 0.55, 0.65, 0.740, 0.611]
    ax.plot(orders, mcc, color="#8c1515", marker="o", lw=1.6)
    for x, y in zip(orders, mcc):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, -14 if x == 0 else 7), ha="center", fontsize=9, color="#212427")
    for y, lab in ((0.769, "6-mer model, real order 0.77"), (0.357, "6-mer model, letters shuffled 0.36")):
        ax.axhline(y, color="#ff5b4d", lw=1, ls="--")
        ax.text(8.2, y, lab, va="center", fontsize=8.5, color="#696969")
    ax.set_xlabel("Markov chain order k", fontsize=9.5, color="#212427")
    ax.set_ylabel("Dev MCC", fontsize=9.5, color="#212427")
    ax.set_xticks(range(0, 9)); ax.set_ylim(0.25, 0.85); ax.set_xlim(-0.3, 8.1)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#d4d4d4")
    ax.tick_params(colors="#696969", labelsize=8.5)
    ax.yaxis.grid(True, color="#ececec", lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white"); plt.close(fig)
    return '<img class="chart" src="data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode() + '">'


def _style(ax):
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#d4d4d4")
    ax.tick_params(colors="#696969", labelsize=8.5, length=0)
    ax.xaxis.grid(True, color="#ececec", lw=0.6); ax.set_axisbelow(True)
def _img(fig):
    fig.tight_layout(); buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white"); plt.close(fig)
    return '<img class="chart" src="data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode() + '">'

def chart_logreg():
    fig, ax = plt.subplots(figsize=(7.5, 1.9), dpi=200)
    ks = [3, 4, 5, 6]; cnt = [0.730, 0.748, 0.770, 0.779]; tf = [0.757, 0.770, 0.780, 0.785]
    for y, (lab, vals, col) in enumerate((("Counts", cnt, "#696969"), ("TF-IDF", tf, "#8c1515"))):
        ax.plot(vals, [y]*4, color="#d4d4d4", lw=1, zorder=1)
        for k, v in zip(ks, vals):
            ax.scatter(v, y, s=46, color=col, zorder=2)
            ax.annotate(f"k={k}", (v, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, color="#696969")
        ax.annotate(f"{vals[-1]:.2f}", (vals[-1], y), textcoords="offset points", xytext=(9, -3), fontsize=8.5, color=col)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Counts", "TF-IDF"], fontsize=9.5, color="#212427")
    ax.set_ylim(-0.6, 1.7); ax.set_xlim(0.72, 0.80); ax.set_xlabel("Dev MCC", fontsize=9, color="#212427")
    _style(ax); return _img(fig)

def chart_strand():
    fig, ax = plt.subplots(figsize=(7.5, 1.9), dpi=200)
    runs = [("Attention + RC training", 0.8366, 0.8405), ("Attention pooling", 0.8521, 0.7223), ("Mean pooling", 0.8445, 0.7257)]
    for y, (lab, f, r) in enumerate(runs):
        ax.plot([r, f], [y, y], color="#d4d4d4", lw=2, zorder=1)
        ax.scatter(f, y, s=50, color="#8c1515", zorder=2); ax.scatter(r, y, s=50, color="#1b559b", zorder=2)
        ax.annotate(f"{f:.2f}", (f, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#8c1515")
        ax.annotate(f"{r:.2f}", (r, y), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8.5, color="#1b559b")
    ax.set_yticks(range(3)); ax.set_yticklabels([r[0] for r in runs], fontsize=9.5, color="#212427")
    ax.set_ylim(-0.7, 2.6); ax.set_xlim(0.70, 0.87); ax.set_xlabel("Dev MCC", fontsize=9, color="#212427")
    ax.text(0.70, 2.45, "Forward strand", color="#8c1515", fontsize=8.5); ax.text(0.745, 2.45, "Reverse complement", color="#1b559b", fontsize=8.5)
    _style(ax); return _img(fig)

def chart_groups():
    fig, ax = plt.subplots(figsize=(7.5, 1.6), dpi=200)
    g = [("Other-DNA non-promoters (310)", 28.7, "#8c1515"), ("Promoters (2,963)", 88.0, "#696969"), ("Hybrid non-promoters (2,625)", 94.8, "#696969")]
    for y, (lab, v, col) in enumerate(g):
        ax.barh(y, v, height=0.5, color=col)
        ax.text(v + 1, y, f"{v:.1f}%", va="center", fontsize=8.5, color=col)
    ax.set_yticks(range(3)); ax.set_yticklabels([x[0] for x in g], fontsize=9.5, color="#212427")
    ax.set_xlim(0, 105); ax.set_xlabel("Test rows the 6-mer model gets right (%)", fontsize=9, color="#212427")
    _style(ax); return _img(fig)

body = []
A = body.append

A('<h1>Human Promoter Detection: Individual Report</h1>')

A(H2("Introduction", "A promoter is the DNA region just before a gene where the cell starts reading it, so detecting one is a text classification task over the letters A, C, G and T."))
A(P("The data is `prom_300_all` from the GUE benchmark [1]. Every sequence is 300 letters, and in promoters the transcription start site (TSS) is position 250. We score with the Matthews correlation coefficient (MCC), as the DNABERT-2 paper does, and score test once per final model, after all choices are made on dev."))
A(P("I proposed the data quality check: where the data comes from and how its negatives were built. We then continued with Dan’s cleaned dataset. My part:"))
A(UL(["Exploratory data analysis (EDA) of the dataset",
      "A k-mer logistic regression baseline",
      "Order tests: a shuffle control and Markov chain classifiers",
      "A BiGRU with attention pooling and reverse-complement training",
            "Figures and slides for these results, and the Conclusions slide"]))

A(H2("Methods", "This section defines each model and score I use, with one worked example per formula."))
A(H3("Matthews correlation coefficient", "MCC is a score from −1 to 1 that uses all four cells of the confusion matrix, so it is high only when both classes are predicted well [3]."))
A(EQ(r"\mathrm{MCC}=\frac{TP\cdot TN-FP\cdot FN}{\sqrt{(TP+FP)\,(TP+FN)\,(TN+FP)\,(TN+FN)}}"))
A(P("$TP$, $TN$, $FP$ and $FN$ are true and false positives and negatives. Example: the BiGRU test matrix $TN=2656$, $FP=279$, $FN=225$, $TP=2738$ gives $\\mathrm{MCC}=0.83$, the reported test score."))
A(H3("Logistic regression on k-mers", "A k-mer is a window of k letters; the model sees which k-mers occur but not where, which makes it the order-blind baseline."))
A(EQ(r"p=\sigma(w\cdot x+b)=\frac{1}{1+e^{-(w\cdot x+b)}}"))
A(P("$x$ holds k-mer counts or TF-IDF values, $w$ and $b$ are learned, and $C$ sets the L2 penalty. Example: $w\\cdot x+b=1.2$ gives $p=0.77$, so the sequence is called a promoter. I trained 24 models: counts or TF-IDF, $k\\in\\{3,4,5,6\\}$, $C\\in\\{0.01,0.1,1\\}$."))
A(H3("Markov chain classifier", "A Markov chain of order k predicts each letter from the k letters before it, so its score measures how much local order carries the label [4]."))
A(EQ(r"s(x)=\sum_{i}\;\log P_1(x_i\mid x_{i-k..i-1})-\log P_0(x_i\mid x_{i-k..i-1})"))
A(P("$P_1$ and $P_0$ are fit on train promoters and non-promoters with add-one smoothing, and $s(x)>0$ means promoter. Example: with illustrative values $P_1(G\\mid C)=0.30$ and $P_0(G\\mid C)=0.25$, the pair CG adds $\\log(0.30/0.25)=0.18$ to the score. The shuffle control is the companion test: shuffling letters inside each sequence keeps composition and removes order."))
A(H3("BiGRU with attention pooling", "A GRU is a recurrent network with two gates instead of the LSTM’s three, so it has fewer weights for the same hidden size [5]."))
A(P("Attention pooling scores each of the 300 positions, turns the scores into weights that sum to 1, and averages the GRU outputs with them [6], so the weights show where the model looks:"))
A(EQ(r"\alpha_t=\frac{e^{v\cdot h_t}}{\sum_{s}\; e^{v\cdot h_s}},\qquad\qquad c=\sum_{t}\;\alpha_t\, h_t"))
A(P("$h_t$ is the GRU output at position $t$, $v$ is learned, and $c$ goes to the output layer. Example: scores $(2,1,0)$ give weights $(0.67,0.24,0.09)$. Settings: single letters, embedding 64, hidden 128, Adam at $10^{-3}$, batch 64, early stopping on dev loss with patience 3, the same sizes as the team BiLSTMs so the comparison is fair."))
A(H3("Reverse-complement training", "The reverse complement is the same DNA read from the other strand: reverse the sequence and swap A with T and C with G."))
A(P("Example: ACGTT becomes AACGT. In training, each sequence is replaced by its reverse complement with probability 0.5, so the model learns both strands."))

A(H2("Data quality", "The data quality check asks where each sample comes from and what the labels mean, because a score only means something relative to its negatives."))
A(H3("Where the promoters come from", "The positives are human RNA polymerase II promoters of protein-coding genes from EPDnew, a curated database whose transcription start sites are mapped by experiment [2]."))
A(P("Each promoter is cut from the human reference genome (GRCh38) at 249 letters before to 50 after its TSS, so the TSS is position 250. Our data holds 29,598 promoters, which matches the human EPDnew collection used by DeePromoter: 26,532 promoters without a TATA box and 3,065 with one [7]."))
A(H3("Where the non-promoters come from", "The DNABERT-2 paper calls the non-promoters “randomly substituted sequences”; I traced the recipe to DeePromoter [7], which cuts a promoter into 20 blocks of 15 letters, replaces 12 and keeps 8."))
A(P("For each non-promoter I found the promoter sharing the most blocks at the same positions (`step4_data_quality.py`). 26,532 share exactly 8 and almost none share 1 to 7, so the recipe is exact. The other group, about 3,000 rows, shares no block and looks like real DNA, and 13% of it has a TATA box at exactly position 219."))
A(P("The two group sizes match DeePromoter’s two promoter classes: 26,532 hybrids against 26,532 non-TATA promoters, and about 3,000 others against 3,065 TATA promoters. This is consistent with hybrids built from non-TATA promoters and a separate TATA-containing negative set for the TATA promoters; the DNABERT-2 paper does not document the second recipe."))
A(TABLE(["Split", "Promoters", "Hybrids (8 of 20 blocks kept)", "Other DNA"],
        [["Train", "23,586", "21,242", "2,403"], ["Dev", "2,913", "2,665", "300"], ["Test", "2,963", "2,625", "310"]]))
A(KEEP(H3("Content checks", "The EDA shows the hybrids differ from real DNA in ways that have nothing to do with promoters.") + UL(["Leakage is small: 114 duplicates in train, 39 train rows in dev, 19 in test, all under 0.5% of a split; the cleaned dataset drops them",
      "Promoters are GC-rich, 61.2% against 54.4%, but GC alone reaches only dev MCC 0.34",
      "Hybrids look random: near 25% per letter, CpG near the random level, every 8-mer present",
      "2,091 of 2,625 test hybrids come from a train promoter, so 40% of each was seen in training"])))
A(H3("Class imbalance", "Each split is 49.6 to 50.2% promoters, which is expected, because the benchmark builds one negative for every promoter."))
A(P("The imbalance that matters is hidden inside the negative class, 90% hybrids against 10% other DNA, so one MCC averages two different tests. The genome is the opposite case. 29,598 promoters of 300 letters cover about 0.29% of the 3.1 billion letters, about 1 window in 350. At the BiGRU’s test rates, 92.4% of promoters found and 9.5% of non-promoters flagged, a genome scan would give about 36 false calls per true promoter, a precision near 3%, and real DNA is harder than the hybrids, so the false rate would likely rise."))
A(H3("Is the analysis reliable", "Comparisons between our models are reliable within this benchmark; the absolute scores do not transfer to real genomes."))
A(UL(["Reliable: same splits for every model, choices on dev, test scored once, leakage removed",
      "Limited: one seed per model, so gaps under about 0.01 MCC are not separable",
      "Limited: 90% of negatives test randomness detection, not promoter biology",
      "Limited: test hybrids share 40% of their letters with train promoters"]))

A(H2("Results", "All results are on Dan’s cleaned data unless marked as original data."))
A(KEEP(H3("Logistic regression", "Dev MCC rises with k and TF-IDF beats counts at every k, with smaller gains at larger k.") + chart_logreg()))
A(P("Each dot is the best dev MCC over $C$ for one $k$ (original data, `LogReg_findings.md`). The chosen model, TF-IDF with $k=6$ and $C=1$, scores test MCC 0.76. Its top non-promoter 6-mers put CG next to TA, a pair real DNA avoids, so they mark the random filler, not biology."))
A(H3("Order carries most of the signal", "Shuffling the letters drops the 6-mer model from dev MCC 0.77 to 0.36, so composition is worth about 0.36 and order the remaining 0.41."))
A(chart())
A(P("The line is dev MCC of the Markov chain by order; the dashed lines are the 6-mer model on real and shuffled letters (`step2b_order_models.ipynb`; orders 1 and 3 read from the slide figure). It rises from 0.34 at order 0 to 0.74 at order 6 with no training loop, then falls to 0.61 at order 8, because most 9-letter contexts are seen too rarely to estimate."))
A(H3("BiGRU with attention", "Attention pooling beats mean pooling on dev, and the chosen run ties the team BiLSTMs on test with about 25% fewer weights."))
A(chart_strand())
A(P("Each row scores dev as given and reverse-complemented; the gap between the dots is the cost of a flipped strand (`GRU_attention_findings.md`). Test MCC is 0.83 with 149,826 weights, against 0.83 for both team BiLSTMs at about 199,000; with one run each, this is a tie. For promoters the attention peaks at position 249, next to the TSS, which the model was never given. RC training costs about 0.02 forward, because every sequence here points the same way, but holds 0.84 on the flipped strand where the others fall to 0.72."))
A(H3("What the scores measure", "A one-feature entropy model reaches test MCC 0.64, because the random blocks push hybrids toward maximum entropy."))
A(chart_groups())
A(P("On promoters against other-DNA non-promoters only, entropy falls to ROC-AUC 0.60 and the 6-mer model to MCC 0.20 on a balanced set of 310 each (`step4_data_quality.py`). The headline MCCs are therefore consistent with “real versus randomized promoter”. Other benchmarks avoid this with genomic or shuffled negatives [8, 9]."))

A(H2("Conclusions", "Order matters more than composition, a small attention BiGRU matches the BiLSTMs, and the negatives limit what any score shows."))
A(UL(["Shuffling cuts the 6-mer model from 0.77 to 0.36, and a Markov chain reaches 0.74 by counting",
      "The BiGRU ties the BiLSTMs at 0.83 with fewer weights, and its attention finds the TSS",
      "RC training does not raise the score, but keeps 0.84 on either strand",
      "90% of non-promoters are randomized promoters, so entropy alone reaches 0.64"]))
A(P("Future work, in order of what it would change:"))
A(UL(["Score every model on the other-DNA subset next to its headline MCC",
      "Replace hybrids with GC-matched genomic negatives or dinucleotide-shuffled promoters [8, 9]",
      "Split by promoter family, so test hybrids never share blocks with train promoters",
      "Scan a held-out chromosome and report precision at genome-scale imbalance",
      "Repeat each model over several seeds"]))

A(H2("References", "Sources for the data, methods and the negative-set discussion."))
refs = [
 "Z. Zhou et al. DNABERT-2: Efficient Foundation Model and Benchmark for Multi-Species Genome. ICLR 2024.",
 "R. Dreos et al. EPD and EPDnew, high-quality promoter resources in the next-generation sequencing era. Nucleic Acids Research 41(D1), 2013.",
 "B. W. Matthews. Comparison of the predicted and observed secondary structure of T4 phage lysozyme. BBA 405(2), 1975.",
 "R. Durbin, S. Eddy, A. Krogh, G. Mitchison. Biological Sequence Analysis, ch. 3. Cambridge, 1998.",
 "K. Cho et al. Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation. EMNLP 2014.",
 "D. Bahdanau, K. Cho, Y. Bengio. Neural Machine Translation by Jointly Learning to Align and Translate. ICLR 2015.",
 "M. Oubounyt et al. DeePromoter: Robust Promoter Predictor Using Deep Learning. Frontiers in Genetics 10:286, 2019.",
 "L.-M. Krützfeldt, M. Schubach, M. Kircher. The impact of different negative training data on regulatory sequence predictions. PLoS ONE 15(12), 2020.",
 "K. Grešová et al. Genomic benchmarks: a collection of datasets for genomic sequence classification. BMC Genomic Data 24, 2023.",
]
A('<ol class="refs">' + "".join(f"<li>{html.escape(r)}</li>" for r in refs) + "</ol>")
A(P("Repo: github.com/kerchner/Final-Project-Group4"))

CSS = f"""
@page {{ size: letter portrait; margin: 0.5in; }}
body {{ font-family: Helvetica, "Helvetica Neue", "TeX Gyre Heros", Arial, sans-serif; color: #212427; margin: 0;
       font-size: {F_PROSE:.2f}px; line-height: {LH_PROSE}; }}
h1, h2, h3 {{ white-space: nowrap; overflow: hidden; margin: 0; font-family: "Helvetica Neue", Helvetica, "TeX Gyre Heros", Arial, sans-serif; font-weight: 500; }}
h1 {{ font-size: 24pt; color: #8c1515; margin-bottom: 6px; }}
h2 {{ font-size: 16pt; color: #8c1515; text-transform: uppercase; border-bottom: 1px solid #d4d4d4; padding-bottom: 4px; margin: 18px 0 9px; }}
h3 {{ font-size: 13.5pt; margin: 12px 0 6px; }}
p {{ margin: 0 0 8px; }}
.lead {{ margin: 0 0 10px; }}
.hgroup {{ break-inside: avoid; }}
h2, h3 {{ break-after: avoid; }}
.keep {{ break-inside: avoid; }}

ul {{ margin: 0 0 10px; padding-left: 20px; list-style-type: square; }}
li {{ margin-bottom: 2px; }}
table {{ width: auto; min-width: 60%; border-collapse: collapse; margin: 4px 0 10px; font-size: {F_CELL:.2f}px; line-height: {LH_CELL}; }}
th, td {{ border: 0; border-bottom: 1px solid #d4d4d4; padding: 8px 7px; text-align: left; vertical-align: top; }}
th {{ font-size: 8.6pt; color: #696969; text-transform: uppercase; border-bottom: 1px solid #212427; font-weight: bold; }}
tr {{ break-inside: avoid; }}
code {{ font-family: Menlo, "DejaVu Sans Mono", monospace; font-size: 9pt; background: #f4f4f2; }}
.eq-math {{ text-align: center; margin: 8px 0 10px; }}
img.tex {{ display: inline; }}
img.chart {{ width: 100%; margin: 4px 0 6px; }}
ol.refs {{ padding-left: 22px; margin: 0 0 8px; font-family: Georgia, "Times New Roman", "DejaVu Serif", serif; font-size: 9.5pt; line-height: 1.4; color: #212427; }}
ol.refs li {{ margin-bottom: 3px; }}
ol.refs li::marker {{ font-size: 7.5pt; color: #696969; font-family: Helvetica, Arial, sans-serif; }}
"""
doc = f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{''.join(body)}</body></html>"
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": W, "height": 1000})
    pg.emulate_media(media="print"); pg.set_content(doc); pg.wait_for_timeout(300)
    pass
    clipped = pg.evaluate("() => [...document.querySelectorAll('h1,h2,h3')].filter(h => h.scrollWidth > h.clientWidth).map(h => h.textContent)")
    print("clipped headings:", clipped)
    pg.pdf(path=OUT, format="Letter", print_background=True, display_header_footer=False,
           margin={"top": "0.5in", "bottom": "0.5in", "left": "0.5in", "right": "0.5in"})
    b.close()
print("prose", round(F_PROSE * .75, 2), "pt lh", LH_PROSE)
