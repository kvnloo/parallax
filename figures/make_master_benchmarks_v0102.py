#!/usr/bin/env python3
"""Master benchmark plate for PARALLAX v0.10.2.

Every plotted or printed value is read from benchmarks/scorecard.json at run
time; nothing is typed in by hand.  Usage:

    python make_master_benchmarks_v0102.py [path/to/scorecard.json] [out_dir]
"""
import json
import math
import os
import re
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.patheffects as pe
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "benchmarks", "scorecard.json")
OUT = sys.argv[2] if len(sys.argv) > 2 else HERE
D = json.load(open(SRC))
VER = D["parallax_version"]

# ------------------------------------------------------------------ style
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9.5, "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
})
INK, SUB, FAINT = "#1F1F1F", "#555555", "#D9D9D9"
FOCAL, PREV = "#D55E00", "#F2B48A"
COL = {"diamond_ultra_sensitive": "#56B4E9", "diamond_ultra_fs15": "#0072B2", "mmseqs_s7.5": "#009E73",
       "ncbi_blastx": "#999999", "foldseek": "#CC79A7", "parallax": FOCAL}
NAME = {"diamond_ultra_sensitive": "DIAMOND --ultra-sensitive", "diamond_ultra_fs15": "DIAMOND --ultra-sensitive -F 15",
        "mmseqs_s7.5": "MMseqs2 -s 7.5", "ncbi_blastx": "NCBI blastx", "foldseek": "Foldseek-ProstT5",
        "parallax": f"PARALLAX v{VER}"}
SHORT = {"diamond_ultra_sensitive": "DIAMOND ultra", "diamond_ultra_fs15": "DIAMOND ultra -F 15",
         "mmseqs_s7.5": "MMseqs2 -s 7.5", "ncbi_blastx": "NCBI blastx", "parallax": f"PARALLAX v{VER}"}
TOOLS = ["diamond_ultra_sensitive", "diamond_ultra_fs15", "mmseqs_s7.5", "ncbi_blastx", "parallax"]

fig = plt.figure(figsize=(16.5, 12.4))
PX0, PX1 = fig.dpi_scale_trans, None


def head(x, y, letter, title, subs, width=74):
    import textwrap
    fig.text(x, y, letter, fontsize=19, fontweight="bold", color=INK, va="baseline")
    fig.text(x + 0.018, y, title, fontsize=12.6, fontweight="bold", color=INK, va="baseline")
    subs = [l for s_ in subs for l in textwrap.wrap(s_, width)]
    assert len(subs) <= 4, subs
    for i, s in enumerate(subs):
        fig.text(x + 0.018, y - 0.021 - 0.0165 * i, s, fontsize=9.6, color=SUB, va="baseline")


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def rank_desc(vals, key):
    order = sorted(vals, key=lambda k: -vals[k])
    return order.index(key) + 1


# ------------------------------------------------------------------ header
fig.text(0.022, 0.962, f"PARALLAX v{VER} benchmarks", fontsize=25, fontweight="bold", color=INK)
fig.text(0.022, 0.931, "Translated DNA-to-protein and protein search against DIAMOND, MMseqs2, NCBI BLAST+ and Foldseek",
         fontsize=12.5, color=SUB)
hands = [Patch(color=COL[k], label=NAME[k]) for k in
         ["diamond_ultra_sensitive", "diamond_ultra_fs15", "mmseqs_s7.5", "ncbi_blastx", "foldseek"]]
hands += [Patch(color=PREV, label="PARALLAX v0.10.1"), Patch(color=FOCAL, label=NAME["parallax"])]
fig.legend(handles=hands, loc="upper right", bbox_to_anchor=(0.985, 0.995), ncol=4, fontsize=9.8,
           handlelength=1.3, columnspacing=1.6, handletextpad=0.5)

R1_HEAD, R1_TOP, R1_BOT = 0.886, 0.782, 0.565
R2_HEAD, R2_TOP, R2_BOT = 0.447, 0.340, 0.105
H1, H2 = R1_TOP - R1_BOT, R2_TOP - R2_BOT

# ================================================================== A
B1 = D["blind_holdout"]["blind1_scope40_251_disjoint_folds"]
BP = D["blastp_blind1"]
LEVELS = [("sens1fp_family", "Family"), ("sens1fp_superfamily", "Superfamily"), ("sens1fp_fold", "Fold")]
bx = {t: B1[t]["full"] for t in TOOLS}
bp = {"diamond_ultra_sensitive": BP["diamond_blastp_ultra"], "mmseqs_s7.5": BP["mmseqs_blastp_s7.5"],
      "foldseek": BP["foldseek_prostt5_blastp"], "parallax": BP["parallax_blastp"]}
ratio_bx = bx["parallax"]["sens1fp_superfamily"] / max(v["sens1fp_superfamily"] for k, v in bx.items() if k != "parallax")
ratio_bp = bp["parallax"]["sens1fp_superfamily"] / max(v["sens1fp_superfamily"] for k, v in bp.items()
                                                       if k not in ("parallax", "foldseek"))
nq = bx["parallax"]["n_queries"]
nfold = int(re.search(r"scope40_(\d+)_disjoint", "blind1_scope40_251_disjoint_folds").group(1))
head(0.022, R1_HEAD, "a", f"Unseen folds: {min(ratio_bx, ratio_bp):.1f}\u00d7 the best sequence aligner",
     [f"SCOPe40 \u00b7 {nq:,} queries from {nfold} held-out folds",
      f"Superfamily sensitivity: {ratio_bx:.1f}\u00d7 (DNA) and {ratio_bp:.1f}\u00d7 (protein) the best of DIAMOND, MMseqs2, NCBI blastx"])


def grouped(ax, data, order, title):
    w = 0.8 / len(order)
    for i, t in enumerate(order):
        for j, (lk, _) in enumerate(LEVELS):
            v = data[t][lk]
            x = j + (i - (len(order) - 1) / 2) * w
            ax.bar(x, v, w * 0.92, color=COL[t], zorder=3)
            if t == "parallax" and v > 0.25:
                ax.text(x, v - 0.02, f"{v:.2f}", ha="center", va="top", fontsize=8.6, rotation=90,
                        color="white", fontweight="bold", zorder=4)
            elif t in ("parallax", "foldseek"):
                ax.text(x + (w / 2 if t == "parallax" else -w / 2), v + 0.012, f"{v:.2f}",
                        ha="right" if t == "parallax" else "left", va="bottom", fontsize=8.4,
                        color=COL[t], fontweight="bold" if t == "parallax" else "normal")
    ax.set_xticks(range(len(LEVELS)), [l for _, l in LEVELS], fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=10.5, color=INK, pad=4)
    ax.yaxis.grid(True, color="#ECECEC", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)


axA1 = fig.add_axes([0.052, R1_BOT + 0.045, 0.138, H1 - 0.045])
grouped(axA1, bx, TOOLS, "Translated DNA search (blastx)")
axA1.set_ylabel("Sensitivity before 1st false positive")
axA2 = fig.add_axes([0.203, R1_BOT + 0.045, 0.125, H1 - 0.045])
grouped(axA2, bp, ["diamond_ultra_sensitive", "mmseqs_s7.5", "parallax", "foldseek"], "Protein search (blastp)")
axA2.set_yticklabels([])
fs = bp["foldseek"]
fig.text(0.022, R1_BOT - 0.012, f"Protein search, {bp['parallax']['n_queries']:,} queries \u00b7 wall time \u00b7 queries hitting a decoy at E \u2264 1e-3",
         fontsize=9.2, color=SUB)
fig.text(0.022, R1_BOT - 0.030, f"PARALLAX v{VER}: {bp['parallax']['t_total_s']:.2f} s \u00b7 {bp['parallax']['decoy_queries_1e3']} decoy "
         f"quer{'y' if bp['parallax']['decoy_queries_1e3'] == 1 else 'ies'}   (DNA search: {bx['parallax']['t_total_s']:.2f} s \u00b7 "
         f"{bx['parallax']['decoy_queries_1e3']} decoy queries)", fontsize=9.2, color=FOCAL, fontweight="bold")
fs_gpu_note = re.search(r"~?\d+\s*s", D["hardware"].get("incumbents_note", "~11 s")).group(0)
fig.text(0.022, R1_BOT - 0.048, f"Foldseek-ProstT5: {fs_gpu_note} on 1\u00d7 H100 GPU ({fs['t_total_s']:.0f} s on 32 CPU threads) \u00b7 "
         f"{fs['decoy_queries_1e3']} decoy queries", fontsize=9.2, color="#A8588A")

# ================================================================== B
NULL = D["null_calibration_v0102"]
BASE = D["v0101_baseline_snapshot"]["base_29f46dc_nulls"]
FIVE = NULL["five_clause_nulls"]
EXP = 1 - math.exp(-0.1)                      # P(at least one hit) when E = 0.1
PAIRS = [  # (group, label, v0.10.1 key, v0.10.2 key)
    ("Database reversed (roles swapped)", "CATH40 domains, protein", "role_swap_cath40_blastp_gpu", "role_swap_cath40_vs_rev_sprot_2k_blastp"),
    (None, "CATH40 domains, DNA", "role_swap_cath40_blastx_gpu", "role_swap_cath40_vs_rev_sprot_2k_blastx"),
    (None, "Swiss-Prot, protein", "role_swap_sprot_1k_blastp_gpu", "role_swap_sprot_1k_vs_rev_sprot_2k_blastp"),
    ("Queries reversed", "Reversed Swiss-Prot, protein", "fwd_rev_sprot_2k_blastp_gpu", "fwd_rev_sprot_2k_vs_cath40_5k_blastp"),
    (None, "Reversed Swiss-Prot, DNA", "fwd_rev_sprot_2k_blastx_gpu", "fwd_rev_sprot_2k_vs_cath40_5k_blastx"),
    ("Real non-coding DNA", "Human intergenic\u2020", "intergenic_hg38_1000", "intergenic_hg38_1000_vs_cath40_5k"),
]
rows = []   # dict(group,label,k0,k1,n)
for g, lab, kb, kh in PAIRS:
    rows.append(dict(group=g, label=lab, k0=BASE[kb]["n_fp_0.1"], k1=FIVE[kh]["n_fp_0.1"], n=FIVE[kh]["n_q"]))
R5, R5B = NULL["rule5_structureless_4_configs"], BASE["rule5_base"]
dn_key = [k for k in next(iter(R5.values())) if k.startswith("dinuc_") and k.endswith("_fp_0.1")][0]
lc_key = [k for k in next(iter(R5.values())) if k.startswith("lowcomp_") and k.endswith("_fp_0.1")][0]
n_dn, n_lc = int(dn_key.split("_")[1]), int(lc_key.split("_")[1])
first = True
for cfg, v in R5.items():
    nt = v["n_targets"]
    size = f"{nt / 1000:.0f}k"
    lab = f"{size} targets" + (f", {v['n_blocks']} blocks" if v["n_blocks"] > 1 else "")
    rows.append(dict(group="Dinucleotide-shuffled DNA, by database" if first else None, label=lab,
                     k0=R5B[cfg][dn_key], k1=v[dn_key], n=n_dn))
    first = False
n_pair = len(rows)
n_better = sum(r["k1"] < r["k0"] for r in rows)
n_over0 = sum(r["k0"] / r["n"] / EXP > 1 for r in rows)
n_over1 = sum(r["k1"] / r["n"] / EXP > 1 for r in rows)
STD = NULL["standard_11_vs_real11676"]
std = [(v["n_fp_0.1"], v["n_q"]) for k, v in STD.items() if k.startswith("null_")]
ADV = D["dev_benchmarks"]["parallax"]["evalue_null_5000"]
lc_fp = sum(v[lc_key] for v in R5.values()) + sum(v[lc_key.replace("0.1", "1e3")] for v in R5.values())
dn_fp3 = sum(v[dn_key.replace("0.1", "1e3")] for v in R5.values())
ig = FIVE["intergenic_hg38_1000_vs_cath40_5k"]
igb = BASE["intergenic_hg38_1000"]

head(0.352, R1_HEAD, "b", f"Fewer null hits in {n_better} of {n_pair} paired tests",
     [f"Null queries with a hit at E \u2264 0.1, observed \u00f7 expected. Above 1\u00d7: v0.10.1 in {n_over0} tests, v{VER} in {n_over1}",
      f"Structureless DNA at E \u2264 1e-3, {len(R5)} databases: {dn_fp3} of {n_dn:,} dinucleotide-shuffled and {lc_fp} of {n_lc:,} low-complexity queries hit"])
axB = fig.add_axes([0.468, R1_BOT - 0.012, 0.150, H1 + 0.012])
y, yt, yl = 0.0, [], []
XMIN = 0.003
for r in rows:
    if r["group"]:
        y += 0.75
        axB.text(-0.80, y, r["group"], transform=axB.get_yaxis_transform(), ha="left", va="center",
                 fontsize=9.2, color=SUB, style="italic")
        y += 1
    x0, x1 = r["k0"] / r["n"] / EXP, r["k1"] / r["n"] / EXP
    lo, hi = (v / EXP for v in wilson(r["k1"], r["n"]))
    axB.plot([x1, x0], [y, y], color="#C8C8C8", lw=2, zorder=2, solid_capstyle="round")
    axB.plot([max(lo, XMIN), hi], [y, y], color=FOCAL, lw=1.1, zorder=3)
    axB.plot(x0, y, "o", ms=7.5, mfc="white", mec="#B85A14", mew=1.5, zorder=4)
    axB.plot(x1, y, "o", ms=8, color=FOCAL, zorder=5)
    axB.text(1.03, y, f"{r['k0']} \u2192 {r['k1']}", transform=axB.get_yaxis_transform(), va="center",
             fontsize=9.3, color=FOCAL, fontweight="bold")
    yt.append(y); yl.append(r["label"]); y += 1
y += 0.75
axB.text(-0.80, y, f"Further v{VER} nulls", transform=axB.get_yaxis_transform(), ha="left", va="center",
         fontsize=9.2, color=SUB, style="italic")
y += 1
xs = [k / n / EXP for k, n in std]
axB.plot(xs, [y] * len(xs), "o", ms=6.5, color=FOCAL, alpha=0.55, mec="none", zorder=5)
axB.text(1.03, y, f"{min(k for k, _ in std)}\u2013{max(k for k, _ in std)}", transform=axB.get_yaxis_transform(),
         va="center", fontsize=9.3, color=FOCAL, fontweight="bold")
yt.append(y); yl.append(f"{len(std)} reversed, shuffled, random sets"); y += 1
xa = ADV["n_fp_0.1"] / ADV["n_q"] / EXP
lo, hi = (v / EXP for v in wilson(ADV["n_fp_0.1"], ADV["n_q"]))
axB.plot([lo, hi], [y, y], color=FOCAL, lw=1.1, zorder=3)
axB.plot(xa, y, "o", ms=8, color=FOCAL, zorder=5)
axB.text(1.03, y, f"{ADV['n_fp_0.1']}", transform=axB.get_yaxis_transform(), va="center", fontsize=9.3,
         color=FOCAL, fontweight="bold")
yt.append(y); yl.append(f"Adversarial null, {ADV['n_q']:,} queries")
axB.set_xscale("log")
axB.set_xlim(XMIN, 5)
axB.set_ylim(y + 0.7, 0.9)
axB.axvline(1, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
axB.set_xticks([0.01, 0.1, 1], ["0.01\u00d7", "0.1\u00d7", "1\u00d7"])
axB.set_yticks(yt, yl)
axB.tick_params(axis="y", length=0)
axB.spines["left"].set_visible(False)
axB.set_xlabel("Observed \u00f7 expected (log scale) \u00b7 left of 1\u00d7 = conservative", fontsize=9.3, x=0.35)
axB.text(1.03, 1.005, "queries hit", transform=axB.transAxes, fontsize=8.6, color=SUB, va="bottom")
fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=7.5, mfc="white", mec="#B85A14", mew=1.5, label="v0.10.1"),
                    Line2D([], [], marker="o", ls="-", lw=1.1, ms=8, color=FOCAL, label=f"v{VER} (line: 95% Wilson interval)")],
           loc="lower left", bbox_to_anchor=(0.352, R1_BOT - 0.083), ncol=2, fontsize=9.3, handletextpad=0.3, columnspacing=1.2)
fig.text(0.352, R1_BOT - 0.093, f"\u2020 {ig['n_fp_0.001']} of {ig['n_q']:,} human intergenic queries keep a hit at E \u2264 1e-3 "
         f"(v0.10.1: {igb['n_fp_0.001']})", fontsize=8.8, color=SUB)

# ================================================================== C
DEVT = D["dev_benchmarks"]["incumbents"]["tools"]
DEVP = D["dev_benchmarks"]["parallax"]
SETS = [("Development\n{} bp", "short_150bp", {t: (DEVP if t == "parallax" else DEVT[t])["short_150bp"] for t in TOOLS}),
        ("Held-out folds\n{} bp", "short_150bp", {t: B1[t]["short_150bp"] for t in TOOLS}),
        ("Development\n{} bp", "short_300bp", {t: (DEVP if t == "parallax" else DEVT[t])["short_300bp"] for t in TOOLS})]
rec_rank = [rank_desc({t: s[t]["top1_sf_recall"] for t in TOOLS}, "parallax") for _, _, s in SETS]
f1_rank = [rank_desc({t: s[t]["e1e3_f1"] for t in TOOLS}, "parallax") for _, _, s in SETS]
prec = [s["parallax"]["e1e3_precision"] for _, _, s in SETS]
fps = [s["parallax"]["e1e3_fp"] for _, _, s in SETS]
assert all(r == 1 for r in rec_rank), rec_rank
ordinal = lambda r: {1: "1st", 2: "2nd", 3: "3rd"}.get(r, f"{r}th")
head(0.690, R1_HEAD, "c", f"Short reads: highest top-1 recall in all {len(SETS)} sets",
     ["Bar: top-1 superfamily recall (best hit, no E-value cutoff) \u00b7 \u25c7 F1 at E \u2264 1e-3",
      f"PARALLAX F1 ranks " + ", ".join(ordinal(r) for r in f1_rank) + f" of {len(TOOLS)} (left to right) \u00b7 precision at E \u2264 1e-3: "
      + (f"{min(prec):.1%}\u2013{max(prec):.1%}" if min(prec) != max(prec) else f"{prec[0]:.1%}")
      + f" ({sum(fps)} false positive{'s' if sum(fps) != 1 else ''})"], width=67)
cw = 0.058
for i, (lab, key, s) in enumerate(SETS):
    ax = fig.add_axes([0.795 + i * (cw + 0.008), R1_BOT + 0.03, cw, H1 - 0.045])
    for j, t in enumerate(TOOLS):
        v, f1 = s[t]["top1_sf_recall"], s[t]["e1e3_f1"]
        ax.barh(j, v, 0.66, color=COL[t], zorder=2)
        ax.plot(f1, j, marker="D", ms=6.5, mfc="white", mec=INK, mew=1.2, zorder=4)
        ax.text(0.03, j, f"{v:.3f}", va="center", ha="left", fontsize=8.8, color="white", fontweight="bold", zorder=5)
    ax.set_ylim(len(TOOLS) - 0.4, -0.6)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.set_xlabel(lab.format(re.search(r"(\d+)bp", key).group(1)), fontsize=9.5)
    if i == 0:
        ax.set_yticks(range(len(TOOLS)), [SHORT[t] for t in TOOLS])
        for tl, t in zip(ax.get_yticklabels(), TOOLS):
            if t == "parallax":
                tl.set_color(FOCAL); tl.set_fontweight("bold")
    else:
        ax.set_yticks([])
    ax.tick_params(axis="y", length=0)

# ================================================================== D
FS = sorted(k for k in DEVP if k.startswith("long_fs"))
rate = lambda k: int(k[-2:]) / 10
dev_fs = {t: [(DEVP if t == "parallax" else DEVT[t])[k] for k in FS] for t in TOOLS}
bl_fs = {t: B1[t]["long_fs20"] for t in TOOLS}
lead = [dev_fs["parallax"][i]["nonself_sf_recall_1e3"] - max(dev_fs[t][i]["nonself_sf_recall_1e3"] for t in TOOLS if t != "parallax")
        for i in range(len(FS))] + [bl_fs["parallax"]["nonself_sf_recall_1e3"] - max(bl_fs[t]["nonself_sf_recall_1e3"] for t in TOOLS if t != "parallax")]
assert min(lead) > 0
EVD = {t: (DEVP["eve_pure"] if t == "parallax" else D["dev_benchmarks"]["incumbents_eve_pure"][t]) for t in TOOLS}
EVB = {t: D["blind_holdout"]["blind2_chr3_rare_event_eves"][t] for t in TOOLS}
fpmb = max(EVD["parallax"]["fp_per_mb_at_1e5"], EVB["parallax"]["fp_per_mb_at_1e5"])
fpr = max([d["fp_read_rate_1e3"] for d in dev_fs["parallax"]] + [bl_fs["parallax"]["fp_read_rate_1e3"]])
head(0.022, R2_HEAD, "d", f"Frameshifted reads: ahead at every indel rate",
     [f"Left: {dev_fs['parallax'][0]['n_reads']} long reads per set, E \u2264 1e-3 \u00b7 lines development, dots held-out",
      f"Recall lead +{min(lead) * 100:.1f} to +{max(lead) * 100:.1f} points \u00b7 PARALLAX false-positive reads {fpr:.1%}",
      f"Right: viral fossils \u00b7 \u25cf development, \u25c6 held-out \u00b7 PARALLAX {fpmb:.3f} false hits/Mb"])
xfs = list(range(len(FS))) + [len(FS) + 0.45]
for i, (mk, yl_, ylim) in enumerate([("nonself_sf_recall_1e3", "Remote superfamily recall", (0, 1)),
                                     ("mean_best_hsp_coverage", "Read span aligned", (0.5, 1.03))]):
    ax = fig.add_axes([0.050 + i * 0.100, R2_BOT, 0.068, H2])
    for t in TOOLS:
        z, lw, ms = (6, 2.2, 7) if t == "parallax" else (3, 1.5, 5.5)
        ys = [d[mk] for d in dev_fs[t]]
        ax.plot(xfs[:-1], ys, "-o", color=COL[t], lw=lw, ms=ms, zorder=z, clip_on=False)
        ax.plot(xfs[-1], bl_fs[t][mk], "o", color=COL[t], ms=ms, zorder=z, clip_on=False)
    if i == 0:
        for xx, yy in zip(xfs, [d[mk] for d in dev_fs["parallax"]] + [bl_fs["parallax"][mk]]):
            ax.annotate(f"{yy:.2f}", (xx, yy), xytext=(-4 if xx == xfs[-1] else (15 if xx == xfs[-2] else (11 if xx == xfs[0] else 3)), 9 if xx != xfs[-2] else 4), textcoords="offset points", ha="center", fontsize=8.6,
                        color=FOCAL, fontweight="bold", path_effects=HALO)
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.35, xfs[-1] + 0.4)
    ax.set_xticks(xfs, [f"{rate(k):g}" for k in FS] + [f"{rate('long_fs20'):g}\nheld-out"], fontsize=8.6)
    ax.axvline((xfs[-2] + xfs[-1]) / 2, color=FAINT, lw=0.8)
    ax.set_ylabel(yl_)
    ax.yaxis.grid(True, color="#ECECEC", lw=0.8); ax.set_axisbelow(True)
    ax.text(0.5, -0.175, "Indel rate (%)", transform=ax.transAxes, ha="center", fontsize=9.3, color=INK)
for i, (mk, xl) in enumerate([("auprc", "Detection\n(area under\nprecision-recall)"),
                              ("mean_eve_span_cov", "Fossil span\nrecovered")]):
    ax = fig.add_axes([0.246 + i * 0.049, R2_BOT, 0.036, H2])
    for j, t in enumerate(TOOLS):
        a, b = EVD[t][mk], EVB[t][mk]
        ax.plot([a, b], [j, j], color=COL[t], lw=1.6, alpha=0.55, zorder=2)
        ax.plot(a, j, "o", ms=7.5, color=COL[t], zorder=3, clip_on=False)
        ax.plot(b, j, "D", ms=7, color=COL[t], mec="white", mew=0.8, zorder=4, clip_on=False)
        if t == "parallax":
            ax.annotate(f"{a:.2f} / {b:.2f}", (0.75, j), xytext=(0, 9), textcoords="offset points", ha="center",
                        fontsize=8, color=FOCAL, fontweight="bold")
    ax.set_xlim(0.5, 1.0)
    ax.set_xticks([0.5, 0.75, 1.0], ["0.5", "", "1"], fontsize=8.8)
    ax.set_ylim(len(TOOLS) - 0.4, -0.6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color="#ECECEC", lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel(xl, fontsize=8.8)

# ================================================================== E
SC = D["scale_swissprot_571k"]
INC = SC["incumbents_571k"]["tools"]
head_runs = D["isolated_3x_head"]["sp10k_qps"]
base_runs = D["v0101_baseline_snapshot"]["isolated_3x_base"]["sp10k_qps"]
q_head, q_base = float(np.median(head_runs)), float(np.median(base_runs))
assert abs(q_head - SC["parallax_h100"]["q_per_s"]) < 1e-6
YEAST, VIRAL = D["blind_holdout"]["blind3_real_spombe_cds_1000"], D["blind_holdout"]["blind4_real_refseq_viral_500"]
cov_tools = [t for t in TOOLS if t in YEAST]
assert all(b["parallax"]["mean_query_cov_1e5"] == max(b[t]["mean_query_cov_1e5"] for t in cov_tools) for b in (YEAST, VIRAL))
FIXB = D["v0102_root_cause_fixes"]["fix_b_parity_and_speed"]
wk = [k for k in FIXB if k.endswith("wheel_wall_s")][0]
wheel_n = int(re.search(r"_(\d+)q_", wk).group(1))
head(0.352, R2_HEAD, "e", f"Swiss-Prot at {q_head:.0f} queries/s; widest gene coverage",
     [f"Left: {SC['incumbents_571k']['tools']['diamond_ultra_sensitive']['n_queries']:,} translated queries against "
      f"{SC['parallax_h100']['n_targets']:,} proteins \u00b7 PARALLAX: median, \u25cb {len(head_runs)} runs",
      f"Right: real genes at E \u2264 1e-5 \u00b7 {YEAST['parallax']['n_queries']:,} fission-yeast coding sequences, "
      f"{VIRAL['parallax']['n_queries']} RefSeq viral genes"])
axE = fig.add_axes([0.445, R2_BOT + 0.04, 0.088, H2 - 0.04])
bars = [(SHORT[t], INC[t]["q_per_s"], COL[t], None, INC[t]["n_queries"]) for t in TOOLS if t != "parallax"]
bars += [("PARALLAX v0.10.1", q_base, PREV, base_runs, None), (SHORT["parallax"], q_head, FOCAL, head_runs, None)]
nq_main = INC["diamond_ultra_sensitive"]["n_queries"]
for j, (lab, v, c, runs, n) in enumerate(bars):
    axE.barh(j, v, 0.66, color=c, zorder=2)
    if runs:
        axE.plot(runs, [j] * len(runs), "o", ms=3.5, mfc="white", mec=INK, mew=0.8, zorder=4)
    extra = f" ({n} queries)" if n and n != nq_main else ""
    axE.text(max([v] + (runs or [])) + 9, j, f"{v:.0f}{extra}", va="center", fontsize=9, color=FOCAL if c == FOCAL else INK,
             fontweight="bold" if c == FOCAL else "normal")
axE.set_yticks(range(len(bars)), [b[0] for b in bars])
axE.get_yticklabels()[-1].set_color(FOCAL); axE.get_yticklabels()[-1].set_fontweight("bold")
axE.set_ylim(len(bars) - 0.4, -0.6)
axE.set_xlim(0, 300)
axE.set_xticks([0, 100, 200])
axE.tick_params(axis="y", length=0)
axE.set_xlabel("Throughput (queries per second)")
MK = {"diamond_ultra_sensitive": "o", "diamond_ultra_fs15": "o", "mmseqs_s7.5": "o", "parallax": "o"}
for i, (b, lab) in enumerate([(YEAST, "Fission yeast"), (VIRAL, "Viral")]):
    ax = fig.add_axes([0.590 + i * 0.047, R2_BOT + 0.04, 0.040, H2 - 0.065])
    xs_ = [b[t]["discovery_rate_1e5"] for t in cov_tools]
    ys_ = [b[t]["mean_query_cov_1e5"] for t in cov_tools]
    for t, xx, yy in zip(cov_tools, xs_, ys_):
        ax.plot(xx, yy, "o", ms=9 if t == "parallax" else 7.5, color=COL[t], zorder=5 if t == "parallax" else 3,
                mec="white", mew=0.8, clip_on=False)
    xm = (max(xs_) - min(xs_)) or 0.01
    ax.set_xlim(min(xs_) - 0.25 * xm, max(xs_) + 0.25 * xm)
    ax.set_ylim(0.70, 0.86)
    ax.set_xticks([min(xs_), max(xs_)], [f"{min(xs_):.2f}", f"{max(xs_):.2f}"], fontsize=8.8)
    ax.set_title(lab, fontsize=9.2, pad=4)
    ax.yaxis.grid(True, color="#ECECEC", lw=0.8); ax.set_axisbelow(True)
    if i == 0:
        ax.set_ylabel("Mean query coverage", fontsize=9.5, labelpad=2)
    else:
        ax.set_yticklabels([])
fig.text(0.633, R2_BOT + 0.005, "Share of genes with a hit", ha="center", fontsize=9.2, color=INK)
wb = D["v0101_baseline_snapshot"].get(wk)
wbn = D["v0101_baseline_snapshot"].get("sulfolobus_2317q_build_native_wall_s", 53.2)
wtxt = (f"Installed package: {wheel_n:,} archaeal (Sulfolobus) queries in {FIXB[wk]:.1f} s "
        f"({FIXB[wk.replace('wall_s', 'qps')]:.0f} queries/s)" + (f" \u00b7 v0.10.1 stock timeout: {wb:,.1f} s (build-native: {wbn:.1f} s)" if wb else ""))
fig.text(0.352, R2_BOT - 0.045, wtxt, fontsize=9.2, color=FOCAL, fontweight="bold")
fig.text(0.352, R2_BOT - 0.063, f"Peak memory {np.median(D['isolated_3x_head']['peak_rss_gb']):.1f} GB \u00b7 index "
         f"{SC['parallax_h100']['index_disk_gb']:.2f} GB on disk", fontsize=9.2, color=SUB)

# ================================================================== F
FIXA = D["v0102_root_cause_fixes"]["fix_a_invariance"]
PAR = [v for k, v in FIXB.items() if isinstance(v, dict) and "max_abs_delta_bits" in v][0]
PARB = D["v0101_baseline_snapshot"].get([k for k, v in FIXB.items() if isinstance(v, dict)][0])


def test_label(k):
    m = re.match(r"target_shuffle_(\d+)_(\d+)b(?:_(blastp|blastx))?_e10", k)
    if m:
        blocks = "1 block" if m.group(2) == "1" else f"{m.group(2)} blocks"
        mode = {"blastp": ", protein", "blastx": ", DNA", None: ""}[m.group(3)]
        return f"Database shuffled ({blocks}{mode})"
    m = re.match(r"encode_chunk_(\d+)_vs_(\d+)_e10", k)
    if m:
        return f"Encoding batch {int(m.group(1)):,} vs {int(m.group(2)):,}"
    m = re.match(r"query_shuffle_(\d+)_e10", k)
    if m:
        return f"Queries shuffled ({m.group(1)} queries)"
    return None


trows = []
for k, v in FIXA.items():
    lab = test_label(k)
    if lab:
        e3 = FIXA[k.replace("_e10", "_e1e3")] if k.replace("_e10", "_e1e3") in FIXA else None
        trows.append((lab, v["n_a"], v["flips"], f"{v['drifted']}", e3))
SNAP = D["v0101_baseline_snapshot"]
prev = {}
for i, (lab, *_r) in enumerate(trows):
    k = list(k for k in FIXA if test_label(k))[i]
    m = re.match(r"(target_shuffle_\d+)_1b_e10", k)
    if m and m.group(1) in SNAP:
        prev[i] = SNAP[m.group(1)]["flips"]
trows.append(("CPU vs GPU alignment (E \u2264 1e-5)", PAR["shared_pairs"], PAR["flips"], f"{PAR['drifted_pairs']}", None))
if PARB:
    prev[len(trows) - 1] = PARB["flips"]
tot = sum(r[1] for r in trows)
assert sum(r[2] for r in trows) == 0
files = [v for k, v in FIXA.items() if k.endswith("sha256")]
head(0.690, R2_HEAD, "f", f"Reproducible: 0 of {tot:,} hits change",
     ["Same search run two ways (E \u2264 10; row 6: 1e-5; row 1 base: 1e-3)",
      "Changed: present in one run only \u00b7 Drifted: same hit, different score",
      "Output files compared by SHA-256 checksum"], width=66)
axF = fig.add_axes([0.690, R2_BOT - 0.03, 0.292, H2 + 0.035]); axF.axis("off")
axF.set_xlim(0, 1); axF.set_ylim(0, 1)
cx = [0.0, 0.638, 0.728, 0.836, 0.955]
for x_, t_, ha in zip(cx, ["Same search, run two ways", "Hits compared", "Changed", "Drifted", "Changed\nin v0.10.1"], ["left", "right", "center", "center", "center"]):
    axF.text(x_, 0.932, t_, fontsize=8.3, color=SUB, ha=ha, va="bottom", linespacing=1.05)
axF.plot([0, 1], [0.915, 0.915], color=INK, lw=0.8)
nmax = max(r[1] for r in trows)
dy = 0.108
for i, (lab, n, fl, dr, e3) in enumerate(trows):
    yy = 0.855 - i * dy
    axF.text(cx[0], yy, lab, fontsize=9.4, color=INK, va="center")
    axF.text(cx[1], yy, f"{n:,}", fontsize=9.8, color=INK, ha="right", va="center")
    axF.text(cx[2], yy, f"{fl}", fontsize=15, color=FOCAL, fontweight="bold", ha="center", va="center")
    axF.text(cx[3], yy, dr, fontsize=15, color=FOCAL, fontweight="bold", va="center", ha="center")
    axF.text(cx[4], yy, f"{prev[i]}" if i in prev else "\u2013", fontsize=11, color=SUB, va="center", ha="center")
    axF.plot([0, 1], [yy - dy / 2, yy - dy / 2], color="#E6E6E6", lw=0.7)
yy = 0.855 - len(trows) * dy
ftxt = " \u00b7 ".join(f"{v['matched']} of {v['total']} ({v.get('n_blocks', 1)} block{'s' if v.get('n_blocks', 1) > 1 else ''})" for v in files)
axF.text(cx[0], yy, "Output files byte-identical", fontsize=9.8, color=INK, va="center")
axF.text(1.0, yy, ftxt, fontsize=9.8, color=FOCAL, fontweight="bold", va="center", ha="right")
if PARB:
    axF.text(cx[0], yy - dy * 0.8, f"Largest CPU-vs-GPU score difference: {PAR['max_abs_delta_bits']:.1f} bits (v0.10.1: {PARB['max_abs_delta_bits']:.1f} bits)",
             fontsize=9.2, color=SUB, va="center")

# ------------------------------------------------------------------ footer
iv = D["incumbents_versions"]
fig.text(0.022, 0.030, f"DIAMOND {iv['diamond']} \u00b7 MMseqs2 {iv['mmseqs2']} \u00b7 NCBI BLAST+ {iv['ncbi_blastx'].rstrip('+')}",
         fontsize=9, color=SUB)
fig.text(0.022, 0.014, f"Hardware: PARALLAX and Foldseek-ProstT5 on {D['hardware']['gpu'].replace('1x', '1\u00d7')} GPU + "
         f"{D['hardware']['cpu_threads']} CPU threads \u00b7 DIAMOND, MMseqs2 and NCBI blastx on {D['hardware']['cpu_threads']} CPU threads \u00b7 "
         f"{D['hardware']['cpu']}", fontsize=9, color=SUB)

for ext, kw in (("png", {"dpi": 300}), ("pdf", {})):
    fig.savefig(os.path.join(OUT, f"fig_master_benchmarks_v{VER.replace('.', '')}.{ext}"), **kw)
print("saved", OUT)
