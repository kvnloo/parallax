#!/usr/bin/env python3
"""Master benchmark plate for the PARALLAX v0.12.0 README (2 x 2 panels).

Every plotted or printed number is read at run time from
  1. the release metrics file (this release and the previous one),
  2. benchmarks/scorecard.json in the repository (other tools, older release),
  3. the measured null-test file of this release (database-size series).
Nothing is typed by hand.

    python make_master_benchmarks_v0120.py --bench metrics.json --nulls nulls.json \\
        [--scorecard ../benchmarks/scorecard.json] [--out fig_master_benchmarks_v0120.png]
"""
import argparse
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--bench", required=True, help="release metrics file (this release beside the previous one)")
ap.add_argument("--nulls", required=True, help="measured null-test file of this release (database-size series)")
ap.add_argument("--scorecard", default=os.path.join(HERE, "..", "benchmarks", "scorecard.json"))
ap.add_argument("--out", default=os.path.join(HERE, "fig_master_benchmarks_v0120.png"), help="PNG path; a PDF twin is saved beside it")
ARGS = ap.parse_args()
F_BENCH, F_CARD, F_NULL, OUT = ARGS.bench, ARGS.scorecard, ARGS.nulls, ARGS.out

B = json.load(open(F_BENCH))
CARD = json.load(open(F_CARD))
NUL = json.load(open(F_NULL))
VER, BASEV = B["version"], B["base_version"]
MET = {m["name"]: m for m in B["metrics"]}
REF = CARD["v0110_open_benchmarks"]
V11 = CARD["v0111_open_benchmarks"]
M102 = V11["real_cds_4task_matched_3x_32t_v0102_ref"]
OLDV = "0.10.2"


def head(k):
    return MET[k]["head"]


def base(k):
    return MET[k]["base"]


# ------------------------------------------------------------------ style
C_NEW, C_PREV, C_OLD = "#1D4ED8", "#93C5FD", "#DBEAFE"
C_FS, C_DIA, C_MM = "#64748B", "#CBD5E1", "#E2E8F0"
INK, SUB, RULE, EDGE = "#0F172A", "#475569", "#E2E8F0", "#94A3B8"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 10.5, "axes.edgecolor": "#94A3B8", "axes.linewidth": 0.8,
    "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "axes.labelsize": 10,
    "xtick.major.size": 3, "ytick.major.size": 3, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.6,
})
NAME = {"new": f"PARALLAX v{VER}", "prev": f"PARALLAX v{BASEV}", "old": f"PARALLAX v{OLDV}",
        "fs": "Foldseek-ProstT5 (GPU)", "dia": "DIAMOND -F 15", "mm": "MMseqs2 -s 7.5"}
STY = {"new": dict(color=C_NEW), "prev": dict(color=C_PREV),
       "old": dict(color=C_OLD, edgecolor=C_PREV, linewidth=0.8),
       "fs": dict(color=C_FS), "dia": dict(color=C_DIA, edgecolor=EDGE, linewidth=0.6),
       "mm": dict(color=C_MM, edgecolor=EDGE, linewidth=0.6, hatch="////")}

fig = plt.figure(figsize=(14, 9.5), dpi=300, facecolor="white")
LX, RX = 0.055, 0.555          # left edges of the two columns
PW = 0.415                     # panel width
TOP_T, TOP_B = 0.905, 0.428    # y of the panel-title lines (top row, bottom row)


def panel_title(x, y, letter, title, sub):
    fig.text(x, y, letter, fontsize=15, fontweight="bold", color=INK, va="baseline")
    fig.text(x + 0.018, y, title, fontsize=13, color=INK, va="baseline")
    fig.text(x + 0.018, y - 0.024, sub, fontsize=9.6, color=SUB, va="baseline")


def legend(ax, keys, **kw):
    hs = [Patch(label=NAME[k], **{("facecolor" if a == "color" else a): v for a, v in STY[k].items()}) for k in keys]
    return ax.legend(handles=hs, frameon=False, fontsize=9.2, handlelength=1.3, handleheight=0.9,
                     borderaxespad=0, labelcolor=INK, **kw)


# ================================================================== A  remote homology
TASKS = [("scope40_208", "SCOPe40 2.08\nproteins"), ("cath40_blastp", "CATH40\nproteins"),
         ("cath40_blastx_full", "CATH40\nfull-length DNA"), ("cath40_blastx_300bp", "CATH40\n300 bp reads"),
         ("cath40_blastx_ont_fs5", "CATH40 long reads,\n5% frameshifts"), ("cath40_blastx_150bp", "CATH40\n150 bp reads")]
CI, SI = REF["cath40_incumbents"], REF["scope40_208_incumbents"]


def auc(task, tool):
    k = f"open.{task}.auc1_superfamily"
    if tool == "new":
        return head(k)
    if tool == "prev":
        return base(k)
    if task == "scope40_208":
        key = {"fs": "foldseek_prostt5_gpu", "dia": "diamond_2_2_9_ultra", "mm": "mmseqs2_s75"}[tool]
        return SI[key]["auc1_superfamily"]
    row = CI[task]
    if tool == "fs":
        return row["foldseek_prostt5_gpu"]["auc1_superfamily"] if "foldseek_prostt5_gpu" in row else None
    if tool == "dia":   # frameshift-aware mode exists for DNA queries only
        return row.get("diamond_ultra_F15", row["diamond_ultra"])["auc1_superfamily"]
    return row["mmseqs_s75"]["auc1_superfamily"]


TOOLS_A = ["new", "prev", "fs", "dia", "mm"]
for t, _ in TASKS:   # the panel's claim, checked on every row
    others = [auc(t, k) for k in TOOLS_A[1:] if auc(t, k) is not None]
    assert auc(t, "new") > max(others), t
n_fs = sum(auc(t, "fs") is not None for t, _ in TASKS)
panel_title(LX - 0.035, TOP_T, "a", f"Remote homology: v{VER} leads every tool on all {len(TASKS)} tasks",
            "Superfamily-level sensitivity up to the first false positive (AUC1), higher is better")
axA = fig.add_axes([LX, 0.560, PW, 0.293])
bw = 0.155
for gi, (t, lab) in enumerate(TASKS):
    present = [k for k in TOOLS_A if auc(t, k) is not None]
    x0 = gi - bw * (len(TOOLS_A) - 1) / 2
    for bi, k in enumerate(present):
        v = auc(t, k)
        axA.bar(x0 + bi * bw, v, bw * 0.92, zorder=3, **STY[k])
        if k == "new":
            axA.text(x0 + bi * bw + bw * 0.2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=9.6,
                     fontweight="bold", color=C_NEW)
axA.set_xticks(range(len(TASKS)), [l for _, l in TASKS], fontsize=8.4, color=INK)
axA.tick_params(axis="x", length=0, pad=5)
axA.set_ylim(0, 0.70)
axA.set_yticks(np.arange(0, 0.71, 0.1))
axA.set_ylabel("Superfamily AUC1")
axA.grid(axis="y", color=RULE, lw=0.7, zorder=0)
axA.set_axisbelow(True)
axA.set_xlim(-0.55, len(TASKS) - 0.45)
legend(axA, TOOLS_A, loc="upper right", ncol=1)
fs_vals = " and ".join(f"{auc(t, 'fs'):.3f}" for t, _ in TASKS if auc(t, "fs") is not None)
DEC = [("CATH40", head("open.cath40_blastp.decoys_at_1e3"), CI["cath40_blastp"]["foldseek_prostt5_gpu"]["decoys_at_1e-3"]),
       ("SCOPe40", head("open.scope40_208.decoys_at_1e3"), SI["foldseek_prostt5_gpu"]["decoys_at_1e-3"])]
fig.text(LX, 0.483, f"Foldseek-ProstT5 searches proteins only ({fs_vals} on the {n_fs} protein tasks).\n"
         "DIAMOND: ultra-sensitive mode, with -F 15 on DNA queries.\n"
         f"{DEC[0][0]} decoys at E \u2264 1e-3: {DEC[0][1]} vs Foldseek {DEC[0][2]}; {DEC[1][0]}: {DEC[1][1]} vs {DEC[1][2]}.",
         fontsize=8.6, color=SUB, linespacing=1.35, va="center")

# ================================================================== B  viral fossils
EP = CARD["dev_benchmarks"]["incumbents_eve_pure"]
B2 = CARD["blind_holdout"]["blind2_chr3_rare_event_eves"]
DEV102 = CARD["dev_benchmarks"]["parallax"]["eve_pure"]


def eve(ds, tool, what):
    """what: rec | auprc | fp"""
    bk = {"rec": "recall_1e5", "auprc": "auprc", "fp": "fp_per_mb_1e5"}[what]
    sk = {"rec": "eve_recall_at_1e5", "auprc": "auprc", "fp": "fp_per_mb_at_1e5"}[what]
    if tool == "new":
        return head(f"{ds}.{bk}")
    if tool == "prev":
        return base(f"{ds}.{bk}")
    src = EP if ds == "dev_eve" else B2
    if tool == "old":
        return (DEV102 if ds == "dev_eve" else B2["parallax"])[sk]
    return src[{"dia": "diamond_ultra_fs15", "mm": "mmseqs_s7.5"}[tool]][sk]


TOOLS_B = ["new", "prev", "old", "dia", "mm"]
DS = [("blind2_eve", "Held-out chromosome", B2["diamond_ultra_fs15"]["n_eve_pos"], B2["diamond_ultra_fs15"]["n_contigs"]),
      ("dev_eve", "Development set", EP["diamond_ultra_fs15"]["n_eve_pos"], EP["diamond_ultra_fs15"]["n_contigs"])]
for ds, *_ in DS:
    assert eve(ds, "new", "rec") > eve(ds, "prev", "rec") and eve(ds, "new", "auprc") > eve(ds, "prev", "auprc")
    assert eve(ds, "new", "rec") >= max(eve(ds, k, "rec") for k in TOOLS_B[1:])
rb, rd = [(eve(ds, "prev", "rec"), eve(ds, "new", "rec")) for ds, *_ in DS]
panel_title(RX - 0.035, TOP_T, "b",
            f"Viral fossil recall: {rb[0]:.2f} \u2192 {rb[1]:.2f} held-out, {rd[0]:.2f} \u2192 {rd[1]:.2f} development",
            f"{DS[0][2]} fossils in {DS[0][3]:,} held-out contigs; {DS[1][2]} in {DS[1][3]:,} development contigs \u00b7 higher is better")
gap = 0.035
wB = (PW - 0.115 - gap) / 2
xB0 = RX + 0.115
rows_y = {}
y = 0
yt, yl = [], []
for di, (ds, lab, npos, ncon) in enumerate(DS):
    for k in TOOLS_B:
        rows_y[(ds, k)] = y
        yt.append(y)
        yl.append(NAME[k])
        y += 1
    y += 1.6
ymax = y - 1.6
for ci, (what, xl) in enumerate([("rec", "Recall at E \u2264 1e-5"), ("auprc", "Area under precision-recall")]):
    ax = fig.add_axes([xB0 + ci * (wB + gap), 0.548, wB, 0.305])
    ax.patch.set_alpha(0)
    for (ds, k), yy in rows_y.items():
        v = eve(ds, k, what)
        ax.plot([0.6, v], [yy, yy], color=RULE, lw=1.0, zorder=1)
        st = STY[k]
        ax.scatter([v], [yy], s=95 if k == "new" else 70, zorder=3, facecolor=st["color"],
                   edgecolor=st.get("edgecolor", st["color"]) if k != "new" else C_NEW, linewidth=0.9,
                   hatch=st.get("hatch"))
        ax.text(v + 0.03, yy, f"{v:.3f}", va="center", ha="left", fontsize=9.6 if k == "new" else 8.8,
                fontweight="bold" if k == "new" else "normal", color=C_NEW if k == "new" else SUB)
    ax.set_xlim(0.6, 1.14)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(ymax - 0.3, -1.5)
    ax.set_xlabel(xl)
    ax.grid(axis="x", color=RULE, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if ci == 0:
        ax.set_yticks(yt, yl, fontsize=9.2, color=INK)
        for lab_t, k in zip(ax.get_yticklabels(), yl):
            if k == NAME["new"]:
                lab_t.set_fontweight("bold"); lab_t.set_color(C_NEW)
        for ds, lab, npos, ncon in DS:
            ax.text(0.6, rows_y[(ds, "new")] - 0.95, lab, fontsize=9.6, zorder=6,
                    color=INK, fontweight="bold", va="center", ha="left", clip_on=False,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    else:
        ax.set_yticks([])
fpn, fpp = eve("dev_eve", "new", "fp"), eve("dev_eve", "prev", "fp")
zero_b2 = all(eve("blind2_eve", k, "fp") == 0 for k in TOOLS_B)
zero_dev_rest = all(eve("dev_eve", k, "fp") == 0 for k in TOOLS_B[2:])
assert zero_b2 and zero_dev_rest
fig.text(RX, 0.475, f"False positives per Mb of host DNA at E \u2264 1e-5: held-out 0.00 for all five tools;\n"
         f"development {fpn:.2f} (v{VER}), {fpp:.2f} (v{BASEV}), 0.00 for the other three.", fontsize=8.8, color=SUB, linespacing=1.4, va="center")

# ================================================================== C  speed and GPU memory
CDS = [("sulfolobus_cds_vs_sprot", "$\\it{Sulfolobus}$ genes"), ("synechocystis_300bp_vs_sprot", "$\\it{Synechocystis}$ 300 bp"),
       ("synechocystis_fs5_vs_sprot", "$\\it{Synechocystis}$ 5% frameshifts"),
       ("mpneumoniae_code4_vs_sprot", "$\\it{M. pneumoniae}$ (genetic code 4)")]
SP = REF["sprot_558k_index"]
DKEY = "diamond_ultra_F15"


def cds(task, tool, what):
    """what: wall_s | peak_vram_mb ; task None = mean of the four"""
    if task is None:
        if tool in ("new", "prev"):
            v = (head if tool == "new" else base)(f"matched_cds_32t.four_task_mean.{what}")
            assert abs(v - np.mean([cds(t, tool, what) for t, _ in CDS])) < 0.01 * v
            return v
        if tool == "old":
            v = M102["four_task_mean"][what]
            assert abs(v - np.mean([cds(t, tool, what) for t, _ in CDS])) < 0.01 * v
            return v
        return float(np.mean([cds(t, tool, what) for t, _ in CDS]))
    if tool in ("new", "prev"):
        return (head if tool == "new" else base)(f"matched_cds_32t.{task}.{what}")
    if tool == "old":
        return M102["tasks"][task][what + "_median"]
    return REF["cds_incumbents"][task][{"dia": DKEY, "mm": "mmseqs_s75"}[tool]][what]


wn, wp, wd = cds(None, "new", "wall_s"), cds(None, "prev", "wall_s"), cds(None, "dia", "wall_s")
vn, vp, vo = (cds(None, k, "peak_vram_mb") / 1000 for k in ("new", "prev", "old"))
assert wn < wp and wn < wd and vn < vp < vo
vr = [cds(t, "new", "peak_vram_mb") / 1000 for t, _ in CDS]
CONSUMER = 16.0
assert max(vr) < CONSUMER
nrep = len(MET["matched_cds_32t.sulfolobus_cds_vs_sprot.wall_s"]["head_runs"])
thr = CARD["hardware"]["cpu_threads"]
panel_title(LX - 0.035, TOP_B, "c",
            f"{100 * (1 - wn / wp):.0f}% faster than v{BASEV}, with {min(vr):.1f}\u2013{max(vr):.1f} GB peak GPU memory",
            f"Four genome searches against {SP['n_targets']:,} Swiss-Prot proteins \u00b7 lower is better")
ROWS_C = CDS + [(None, "Mean of the four")]
x0C = LX + 0.135
wC = (PW - 0.135 - 0.03) / 2
bh = 0.165
MOFF = 1.15
for ci, (what, tools, xl, scale, xmax) in enumerate([
        ("wall_s", ["new", "prev", "old", "dia", "mm"], "Wall time (s)", 1, 86),
        ("peak_vram_mb", ["new", "prev", "old"], "Peak GPU memory (GB)", 1000, 38)]):
    ax = fig.add_axes([x0C + ci * (wC + 0.03), 0.108, wC, 0.225])
    for gi, (t, lab) in enumerate(ROWS_C):
        b = 0.36 if t is None else bh
        yc = gi + (MOFF if t is None else 0)
        y0 = yc - b * (len(tools) - 1) / 2
        for bi, k in enumerate(tools):
            v = cds(t, k, what) / scale
            ax.barh(y0 + bi * b, v, b * 0.9, zorder=3, **STY[k])
            if t is None:
                ax.text(xmax, y0 + bi * b, f"{v:.1f}", va="center", ha="right",
                        fontsize=8.4 if k == "new" else 7.6, fontweight="bold" if k == "new" else "normal",
                        color=C_NEW if k == "new" else SUB, zorder=5)
            elif k == "new":
                ax.text(xmax, yc, f"{v:.1f}", va="center", ha="right", fontsize=9.2, fontweight="bold", color=C_NEW, zorder=5)
    ax.set_xlim(0, xmax)
    ax.set_ylim(len(CDS) + MOFF + 1.0, -0.55)
    ax.set_xlabel(xl)
    ax.grid(axis="x", color=RULE, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.axhline(len(CDS) - 0.12, color=EDGE, lw=0.6, ls=(0, (1, 2)))
    if ci == 0:
        ax.set_yticks([g + (MOFF if t is None else 0) for g, (t, _) in enumerate(ROWS_C)], [l for _, l in ROWS_C], fontsize=9.2, color=INK)
        ax.get_yticklabels()[-1].set_fontweight("bold")
        fig.legend(handles=[Patch(label=NAME[k], **{("facecolor" if a == "color" else a): v for a, v in STY[k].items()}) for k in tools], frameon=False, fontsize=9.2, handlelength=1.3, handleheight=0.9, labelcolor=INK, loc="lower left", bbox_to_anchor=(LX - 0.017, 0.353), ncol=3, columnspacing=1.6, labelspacing=0.35, borderaxespad=0)
    else:
        ax.set_yticks([])
        ax.axvline(CONSUMER, color=INK, lw=0.9, ls=(0, (4, 3)), zorder=4)
        ax.text(CONSUMER, 1.015, f"{CONSUMER:.0f} GB consumer GPU", transform=ax.get_xaxis_transform(), fontsize=8.4, color=INK, va="bottom", ha="center")
fig.text(LX, 0.03, f"PARALLAX: medians of {nrep} interleaved runs, {thr} CPU threads + 1 GPU, one host. Blue numbers: v{VER}.\n"
         f"DIAMOND -F 15 and MMseqs2 -s 7.5: {thr} CPU threads, single runs on a separate host (no GPU).", fontsize=8.8, color=SUB, linespacing=1.4, va="center")

# ================================================================== D  calibration and scale
EXP = 1 - math.exp(-0.1)   # expected share of null queries with a hit at E <= 0.1
BAND = (0.5, 1.5)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


PN = V11["pack_nulls"]
SWAP = [("bp", "Protein queries", PN["role_swap_bp"]["N"]), ("bx", "DNA queries", PN["role_swap_bx"]["N"])]
LOW = {"Protein queries": "protein queries", "DNA queries": "DNA queries"}
for s, _, n in SWAP:   # the scorecard's count for the previous release matches the metrics file
    assert PN[f"role_swap_{s}"]["k_0.1"] == base(f"null.role_swap_cath40_{s}_fp_0.1")
ratios = {s: head(f"null.role_swap_cath40_{s}_fp_0.1") / n / EXP for s, _, n in SWAP}
assert all(BAND[0] <= r <= BAND[1] for r in ratios.values())
SS = NUL["struct_sizes"]
SIZES = [("5k", "5 thousand", "struct_5k"), ("15k_cath_nd", "15 thousand", None), ("558k", "558 thousand", "struct_558k_204M"),
         ([k for k in SS if "2blk" in k][0], "1.1 million", "struct_1.1M_408M_2block")]
for k, _, bk in SIZES:   # the measured file agrees with the release metrics wherever both report a count
    if bk:
        assert SS[k]["dinuc"]["k_0.1"] == head(f"null.{bk}_dinuc_fp_0.1") and SS[k]["dinuc"]["k_1e3"] == head(f"null.{bk}_dinuc_fp_1e3")
        assert SS[k]["lowcomp"]["k_0.1"] == head(f"null.{bk}_lowcomp_fp_0.1")
zero = all(SS[k][c][e] == 0 for k, _, _ in SIZES for c in ("dinuc", "lowcomp") for e in ("k_1e3", "k_1e5"))
assert zero
nq_d = {SS[k]["dinuc"]["N"] for k, _, _ in SIZES}
nq_l = {SS[k]["lowcomp"]["N"] for k, _, _ in SIZES}
assert len(nq_d) == 1 and len(nq_l) == 1
panel_title(RX - 0.035, TOP_B, "d",
            f"E-values on target ({ratios['bp']:.2f}\u00d7, {ratios['bx']:.2f}\u00d7); no shuffled-DNA call at E \u2264 1e-3",
            "Searches that have no true answer: any hit is a false call")
# ---- left: observed / expected
wD1 = 0.185
ax = fig.add_axes([RX + 0.085, 0.16, wD1 - 0.075, 0.17])
nsw = {n for _, _, n in SWAP}
assert len(nsw) == 1
ax.axvspan(*BAND, color="#EFF6FF", zorder=0)
ax.axvline(1, color=INK, lw=0.9, zorder=1)
yy = 0
yt, yl = [], []
tails = []
for s, lab, n in SWAP:
    for k, getter in (("prev", base), ("new", head)):
        kk = getter(f"null.role_swap_cath40_{s}_fp_0.1")
        lo, hi = (w / EXP for w in wilson(kk, n))
        ax.plot([lo, hi], [yy, yy], color=STY[k]["color"], lw=2.2, zorder=3, solid_capstyle="round")
        ax.scatter([kk / n / EXP], [yy], s=70, color=STY[k]["color"], zorder=4)
        ax.text(1.62, yy, f"{kk / n / EXP:.2f}\u00d7", va="center", ha="left", fontsize=9.4 if k == "new" else 8.6,
                fontweight="bold" if k == "new" else "normal", color=C_NEW if k == "new" else SUB)
        if k == "new":
            tails.append((lab, getter(f"null.role_swap_cath40_{s}_fp_1e3"), getter(f"null.role_swap_cath40_{s}_fp_1e5")))
        yt.append(yy); yl.append(f"v{VER if k == 'new' else BASEV}")
        yy += 1
    ax.text(-0.02, yy - 2.75, lab, transform=ax.get_yaxis_transform(), fontsize=9.4, fontweight="bold", color=INK, ha="right", va="center")
    yy += 1.3
ax.set_ylim(yy - 1.3 - 0.4, -1.3)
ax.set_xlim(0, 2.2)
ax.set_xticks([0, 0.5, 1, 1.5], ["0", "0.5\u00d7", "1\u00d7", "1.5\u00d7"])
ax.set_yticks(yt, yl, fontsize=9.2, color=INK)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel(f"Queries with a hit at E \u2264 0.1 (of {next(iter(nsw)):,}),\nobserved \u00f7 expected, 95% CI")
ax.text(1.0, 1.04, "nominal band", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.6, color=C_NEW)
fig.text(RX - 0.035 + 0.018, 0.374, "Real queries vs reversed proteins", fontsize=9.6, color=INK, fontweight="bold")
fig.text(RX - 0.017, 0.03, f"v{VER}, queries with a hit at E \u2264 1e-3 / 1e-5:\n" +
         "; ".join(f"{LOW[lab]} {a} / {b}" for lab, a, b in tails) + ".", fontsize=8.8, color=SUB, linespacing=1.4, va="center")
# ---- right: database-size series
tx0 = RX + wD1 + 0.06
fig.text(tx0, 0.374, "Shuffled DNA vs database size", fontsize=9.6, color=INK, fontweight="bold")
ax = fig.add_axes([tx0, 0.075, RX + PW - tx0, 0.285])
ax.set_axis_off()
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
cols = [("k_0.1", "E \u2264 0.1"), ("k_1e3", "\u2264 1e-3"), ("k_1e5", "\u2264 1e-5")]
cx = [0.52, 0.72, 0.92]
rh = 0.145
ytop = 0.90
ax.text(0.0, ytop, "Database\nproteins", fontsize=8.8, color=SUB, va="center", linespacing=1.1)
for x, (_, cl) in zip(cx, cols):
    ax.text(x, ytop, cl, fontsize=8.4, color=SUB, va="center", ha="center")
ax.plot([0, 1], [ytop - 0.075, ytop - 0.075], color=EDGE, lw=0.8)
for ri, (k, lab, _) in enumerate(SIZES):
    yc = ytop - 0.075 - rh * (ri + 0.5)
    ax.text(0.0, yc, lab, fontsize=10, color=INK, va="center")
    for x, (ck, _) in zip(cx, cols):
        v = SS[k]["dinuc"][ck]
        strong = ck != "k_0.1"
        if strong:
            ax.add_patch(Rectangle((x - 0.08, yc - rh * 0.40), 0.16, rh * 0.80, facecolor="#EFF6FF", edgecolor="none"))
        ax.text(x, yc, f"{v}", fontsize=12 if strong else 10, fontweight="bold" if strong else "normal",
                color=C_NEW if strong else SUB, ha="center", va="center")
    ax.plot([0, 1], [yc - rh / 2, yc - rh / 2], color=RULE, lw=0.7)
lc_tot = sum(SS[k]["lowcomp"]["k_0.1"] for k, _, _ in SIZES)
ax.text(0.0, ytop - 0.075 - rh * len(SIZES) - 0.11,
        f"Queries with a hit, of {nq_d.pop():,}, v{VER}.\nLow-complexity DNA ({nq_l.pop():,} queries):\n{lc_tot} hits at E \u2264 0.1 at all {len(SIZES)} sizes.",
        fontsize=8.8, color=SUB, va="center", linespacing=1.4)

# ================================================================== frame
fig.text(0.02, 0.962, f"PARALLAX v{VER}", fontsize=17, fontweight="bold", color=INK, va="baseline")
iv, hw = CARD["incumbents_versions"], CARD["hardware"]
fig.text(0.98, 0.962, f"PARALLAX and Foldseek-ProstT5: {hw['gpu'].replace('1x', '1\u00d7')} + {hw['cpu_threads']} CPU threads \u00b7 "
         f"DIAMOND {iv['diamond']} and MMseqs2 {iv['mmseqs2']}: {hw['cpu_threads']} CPU threads", fontsize=9, color=SUB, ha="right", va="baseline")
fig.add_artist(Line2D([0.02, 0.98], [0.945, 0.945], color=RULE, lw=1.0))
fig.add_artist(Line2D([0.02, 0.98], [0.455, 0.455], color=RULE, lw=1.0))

# ------------------------------------------------------------------ checks: nothing clipped, no text on text
fig.canvas.draw()
rend = fig.canvas.get_renderer()
texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip() and t.get_visible()
         and not (t.axes is not None and not t.axes.axison and t not in t.axes.texts)]
boxes = [(t, t.get_window_extent(rend)) for t in texts]
W, H = fig.bbox.width, fig.bbox.height
bad = [t.get_text() for t, b in boxes if b.x0 < 0 or b.y0 < 0 or b.x1 > W or b.y1 > H]
over = []
for i, (t1, b1) in enumerate(boxes):
    for t2, b2 in boxes[i + 1:]:
        if b1.x0 < b2.x1 - 1 and b2.x0 < b1.x1 - 1 and b1.y0 < b2.y1 - 1 and b2.y0 < b1.y1 - 1:
            over.append((t1.get_text(), t2.get_text()))
assert not bad, bad
assert not [o for o in over if set(o) != {"100", "0"}], over
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=300, facecolor="white")
fig.savefig(os.path.splitext(OUT)[0] + ".pdf", facecolor="white")
print("saved", OUT)
