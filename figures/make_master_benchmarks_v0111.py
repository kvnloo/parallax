#!/usr/bin/env python3
"""Master benchmark plate for PARALLAX v0.11.1.

Every plotted or printed value is read from benchmarks/scorecard.json at run
time; nothing is typed in by hand.  Usage:

    python make_master_benchmarks_v0111.py [path/to/scorecard.json] [out_dir]
"""
import json
import math
import os
import sys
import textwrap

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "benchmarks", "scorecard.json")
OUT = sys.argv[2] if len(sys.argv) > 2 else HERE
D = json.load(open(SRC))
VER, BASEV = D["version"], D["base_version"]
NEW = D["v0111_open_benchmarks"]            # this release
REF = D["v0110_open_benchmarks"]            # previous release: other tools' rows, index facts
OLD = D["v0102_baseline_snapshot"]["independent_open_eval_v0102"]["per_dataset"]
M = NEW["real_cds_4task_matched_3x_32t_v0110_vs_v0111"]
M102 = NEW["real_cds_4task_matched_3x_32t_v0102_ref"]
V102 = sorted(k for k in next(iter(REF["real_cds_4task_matched_3x_32t"]["tasks"].values())) if k.startswith("v"))[0][1:]
assert f"v{VER}" in next(iter(M["tasks"].values())) and f"v{BASEV}" in next(iter(M["tasks"].values())) and V102 != BASEV


def dk(v):
    """Queries with a decoy hit at E <= 1e-3 (two record layouts)."""
    return v["decoy_queries"]["1e-03"] if "decoy_queries" in v else v["decoys_at_1e-3"]


def all_flips(o):
    """Every hit_flips_vs_v0110 count in the release block."""
    if isinstance(o, dict):
        return [v for k, v in o.items() if k == "hit_flips_vs_v0110"] + [x for v in o.values() for x in all_flips(v)]
    return []


FLIPS = all_flips(NEW)
assert FLIPS and sum(FLIPS) == 0

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9.5, "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
})
INK, SUB, GRID = "#1F1F1F", "#555555", "#ECECEC"
FOCAL, PREV, MID = "#D55E00", "#F6CDB0", "#E9935A"
COL = {"diamond": "#56B4E9", "diamond_f15": "#0072B2", "mmseqs": "#009E73", "ncbi": "#999999",
       "hmmer": "#8172B3", "foldseek": "#CC79A7", "prev": PREV, "mid": MID, "new": FOCAL}
NAME = {"diamond": "DIAMOND --ultra-sensitive", "diamond_f15": "DIAMOND --ultra-sensitive -F 15",
        "mmseqs": "MMseqs2 -s 7.5", "ncbi": "NCBI BLAST+", "hmmer": "HMMER phmmer",
        "foldseek": "Foldseek-ProstT5 (GPU)", "prev": f"PARALLAX v{V102}", "mid": f"PARALLAX v{BASEV}", "new": f"PARALLAX v{VER}"}

fig = plt.figure(figsize=(16.5, 12.8))


def head(x, y, letter, title, subs, width=66):
    fig.text(x, y, letter, fontsize=19, fontweight="bold", color=INK, va="baseline")
    fig.text(x + 0.018, y, title, fontsize=12.6, fontweight="bold", color=INK, va="baseline")
    lines = [l for s in subs for l in textwrap.wrap(s, width)]
    assert len(lines) <= 4, lines
    for i, s in enumerate(lines):
        fig.text(x + 0.018, y - 0.021 - 0.0165 * i, s, fontsize=9.6, color=SUB, va="baseline")


def pts(a, b):
    return (a - b) * 100


# ------------------------------------------------------------------ header
fig.text(0.022, 0.962, f"PARALLAX v{VER} benchmarks", fontsize=25, fontweight="bold", color=INK)
fig.text(0.022, 0.933, "Protein and translated-DNA homology search against Foldseek, DIAMOND, MMseqs2, NCBI BLAST+ and HMMER",
         fontsize=12.5, color=SUB)
fig.text(0.022, 0.912, f"v{VER} returns the same hits as v{BASEV} ({sum(FLIPS)} changed across {len(FLIPS)} datasets): panels a\u2013d are unchanged in accuracy; panel e is what changed",
         fontsize=10.6, color="#7A3A0A")
fig.legend(handles=[Patch(color=COL[k], label=NAME[k]) for k in
                    ["new", "prev", "foldseek", "hmmer", "diamond_f15", "diamond", "ncbi", "mmseqs"]],
           loc="upper right", bbox_to_anchor=(0.985, 0.992), ncol=4, fontsize=9.8,
           handlelength=1.3, columnspacing=1.6, handletextpad=0.5)

R1_HEAD, R1_TOP, R1_BOT = 0.876, 0.788, 0.572
R2_HEAD, R2_TOP, R2_BOT = 0.462, 0.372, 0.110
CX = [0.022, 0.352, 0.690]          # panel left edges
AXL = [0.058, 0.388, 0.726]         # axes left edges
AXW = 0.262

# ================================================================== A
CI = REF["cath40_incumbents"]["cath40_blastp"]
SI = REF["scope40_208_incumbents"]
for _k in ("auc1_superfamily", "f1_at_1e-3"):
    assert NEW["scope40_208"][_k] == REF["scope40_208"][_k]
    assert all(NEW["cath40"][t][_k] == REF["cath40"][t][_k] for t in NEW["cath40"])
cath = [("new", NEW["cath40"]["cath40_blastp"]), ("foldseek", CI["foldseek_prostt5_gpu"]), ("prev", OLD["cath40_blastp"]),
        ("hmmer", CI["hmmer_phmmer"]), ("ncbi", CI["ncbi_blast"]), ("diamond", CI["diamond_ultra"]), ("mmseqs", CI["mmseqs_s75"])]
scope_prev_key = [k for k in SI if k.startswith("parallax_")][0]
scope_prev_ver = ".".join(scope_prev_key.split("_")[1:4])
scope = [("new", NEW["scope40_208"]), ("foldseek", SI["foldseek_prostt5_gpu"]), ("prev", SI[scope_prev_key]),
         ("hmmer", None), ("ncbi", [v for k, v in SI.items() if k.startswith("ncbi")][0]),
         ("diamond", [v for k, v in SI.items() if k.startswith("diamond")][0]), ("mmseqs", [v for k, v in SI.items() if k.startswith("mmseqs")][0])]
for rows in (cath, scope):
    best_other = max(v["auc1_superfamily"] for k, v in rows if k != "new" and v)
    assert rows[0][1]["auc1_superfamily"] > best_other
seq_best = max(v["auc1_superfamily"] for rows in (cath, scope) for k, v in rows if v and k in ("hmmer", "ncbi", "diamond", "mmseqs"))
r_c = cath[0][1]["auc1_superfamily"] / max(v["auc1_superfamily"] for k, v in cath if k in ("hmmer", "ncbi", "diamond", "mmseqs"))
r_s = scope[0][1]["auc1_superfamily"] / max(v["auc1_superfamily"] for k, v in scope if v and k in ("ncbi", "diamond", "mmseqs"))
dc = (dk(cath[0][1]), dk(cath[1][1]), dk(scope[0][1]), dk(scope[1][1]))
head(CX[0], R1_HEAD, "a", "Protein search: most remote homologs found",
     [f"Superfamily sensitivity before the first false positive (AUC1)",
      f"{r_c:.1f}\u00d7 and {r_s:.1f}\u00d7 the best sequence aligner (CATH40, SCOPe40)",
      f"Grey: queries with a decoy at E \u2264 1e-3 (Foldseek: {dc[1]} and {dc[3]})"])
aw = 0.093
for i, (rows, title) in enumerate([(cath, "CATH40"), (scope, "SCOPe40 2.08")]):
    ax = fig.add_axes([0.134 + i * (aw + 0.012), R1_BOT, aw, R1_TOP - R1_BOT - 0.012])
    for j, (k, v) in enumerate(rows):
        if v is None:
            ax.text(0.02, j, "not run", va="center", fontsize=8.8, color=SUB, style="italic")
            continue
        s = v["auc1_superfamily"]
        ax.barh(j, s, 0.68, color=COL[k], zorder=2)
        ax.text(s + 0.012, j, f"{s:.3f}", va="center", fontsize=9.2, color=FOCAL if k == "new" else INK,
                fontweight="bold" if k == "new" else "normal")
        ax.text(1.0, j, f"{dk(v)}", transform=ax.get_yaxis_transform(), va="center", ha="right",
                fontsize=9.2, color=SUB)
        if k == "prev" and i == 1:
            ax.text(0.015, j, f"v{scope_prev_ver}\u2020", va="center", fontsize=8.6, color="#7A3A0A", fontweight="bold")
    ax.set_xlim(0, 1.06)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_title(title, fontsize=10.5, color=INK, pad=4, loc="left")
    ax.text(1.0, 1.012, "decoys", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.6, color=SUB)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    if i == 0:
        ax.set_yticks(range(len(rows)), [NAME[k].replace(" --ultra-sensitive", " ultra").replace("NCBI BLAST+", "NCBI blastp") for k, _ in rows])
        ax.get_yticklabels()[0].set_color(FOCAL); ax.get_yticklabels()[0].set_fontweight("bold")
    else:
        ax.set_yticks([])
fig.text(0.134 + aw + 0.006, R1_BOT - 0.042, "Superfamily AUC1", ha="center", fontsize=10, color=INK)
fig.text(CX[0], R1_BOT - 0.064, f"\u2020 On SCOPe40 the previous-release bar is v{scope_prev_ver}, the latest release measured there",
         fontsize=8.8, color=SUB)

# ================================================================== B, C  (CATH40 translated tasks)
TASKS = [("cath40_blastx_full", "Full-length\ngenes"), ("cath40_blastx_300bp", "300 bp\nreads"),
         ("cath40_blastx_150bp", "150 bp\nreads"), ("cath40_blastx_ont_fs5", "Long reads,\n5% frameshifts")]
BXT = ["diamond", "diamond_f15", "mmseqs", "ncbi", "prev", "new"]
INCK = {"diamond": "diamond_ultra", "diamond_f15": "diamond_ultra_F15", "mmseqs": "mmseqs_s75", "ncbi": "ncbi_blast"}


def bx(task, tool):
    if tool == "new":
        return NEW["cath40"][task]
    if tool == "prev":
        return OLD[task]
    return REF["cath40_incumbents"][task][INCK[tool]]


def grouped(ax, groups, tools, get, fmt="{:.2f}", ymax=None):
    w = 0.84 / len(tools)
    for g, (gk, _) in enumerate(groups):
        for i, t in enumerate(tools):
            v = get(gk, t)
            x = g + (i - (len(tools) - 1) / 2) * w
            ax.bar(x, v, w * 0.9, color=COL[t], zorder=3)
            if t == "new":
                ax.text(x, v + (ymax or 1) * 0.012, fmt.format(v), ha="center", va="bottom", fontsize=9.2,
                        color=FOCAL, fontweight="bold")
    ax.set_xticks(range(len(groups)), [l for _, l in groups])
    ax.tick_params(axis="x", length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
    if ymax:
        ax.set_ylim(0, ymax)


lead_b = [pts(bx(t, "new")["auc1_superfamily"], max(bx(t, k)["auc1_superfamily"] for k in BXT[:4])) for t, _ in TASKS]
lead_bp = [pts(bx(t, "new")["auc1_superfamily"], bx(t, "prev")["auc1_superfamily"]) for t, _ in TASKS]
assert min(lead_b) > 0 and min(lead_bp) > 0
head(CX[1], R1_HEAD, "b", "Translated DNA: ahead on all 4 read types",
     ["CATH40 domains encoded as DNA \u00b7 superfamily AUC1",
      f"+{min(lead_b):.1f} to +{max(lead_b):.1f} points over other tools, "
      f"+{min(lead_bp):.1f} to +{max(lead_bp):.1f} over v{V102}"])
axB = fig.add_axes([AXL[1], R1_BOT, AXW, R1_TOP - R1_BOT])
grouped(axB, TASKS, BXT, lambda t, k: bx(t, k)["auc1_superfamily"], ymax=0.6)
axB.set_ylabel("Superfamily AUC1")

lead_c = [pts(bx(t, "new")["f1_at_1e-3"], max(bx(t, k)["f1_at_1e-3"] for k in BXT[:5])) for t, _ in TASKS]
assert min(lead_c) > 0
dec = [dk(bx(t, "new")) for t, _ in TASKS]
head(CX[2], R1_HEAD, "c", "Fixed E-value cutoff: highest F1 on all 4",
     [f"Same four tasks \u00b7 F1 of precision and recall for hits at E \u2264 1e-3",
      f"+{min(lead_c):.1f} to +{max(lead_c):.1f} points over the next-best tool \u00b7 PARALLAX v{VER} queries with a decoy hit: "
      + ", ".join(str(x) for x in dec) + " (left to right)"])
axC = fig.add_axes([AXL[2], R1_BOT, AXW, R1_TOP - R1_BOT])
grouped(axC, TASKS, BXT, lambda t, k: bx(t, k)["f1_at_1e-3"], ymax=1.0)
axC.set_ylabel("F1 at E \u2264 1e-3")

# ================================================================== D
CDS = [("sulfolobus_cds_vs_sprot", "$\\it{Sulfolobus}$\nfull genes"), ("synechocystis_300bp_vs_sprot", "$\\it{Synechocystis}$\n300 bp reads"),
       ("synechocystis_fs5_vs_sprot", "$\\it{Synechocystis}$\n5% frameshifts"), ("mpneumoniae_code4_vs_sprot", "$\\it{M.\\ pneumoniae}$\ngenetic code 4")]
CDT = ["diamond", "diamond_f15", "mmseqs", "prev", "new"]


def cds(task, tool):
    if tool == "new":
        a, b = M["tasks"][task][f"v{VER}"]["accuracy"], M["tasks"][task][f"v{BASEV}"]["accuracy"]
        assert a == b
        return a["disc_rate"]
    if tool == "prev":
        return M102["tasks"][task]["accuracy"]["disc_rate"]
    return REF["cds_incumbents"][task][INCK[tool]]["disc_rate_1e-5"]


lead_d = [pts(cds(t, "new"), max(cds(t, k) for k in CDT[:4])) for t, _ in CDS]
assert min(lead_d) > 0
nq = [M["tasks"][t][f"v{VER}"]["accuracy"]["n_queries"] for t, _ in CDS]
SP = REF["sprot_558k_index"]
head(CX[0], R2_HEAD, "d", "Real genes: most matches in all 4 genomes",
     [f"Share of coding sequences with a Swiss-Prot hit at E \u2264 1e-5 \u00b7 {SP['n_targets']:,} proteins \u00b7 "
      f"{min(nq):,}\u2013{max(nq):,} queries per set",
      f"+{min(lead_d):.1f} to +{max(lead_d):.1f} points over the next-best tool"])
axD = fig.add_axes([AXL[0], R2_BOT, AXW, R2_TOP - R2_BOT])
grouped(axD, CDS, CDT, cds, ymax=0.8)
axD.set_ylabel("Share of queries with a hit")
axD.tick_params(axis="x", labelsize=9)

# ================================================================== E
vn, vm, vo = f"v{VER}", f"v{BASEV}", f"v{V102}"
MKEYS = {"vmhwm_mb_median": "vmhwm_mb", "peak_vram_mb_median": "peak_vram_mb", "wall_s_median": "wall_s"}


def per_task(v, tk):
    return [(M102["tasks"][t] if v == vo else M["tasks"][t][v])[tk] for t, _ in CDS]


def gen_mean(v, tk):
    m = float(np.mean(per_task(v, tk)))
    if v != vo:   # stored 4-task mean must agree with the per-task medians
        assert abs(m - M[f"four_task_mean_{v}"][MKEYS[tk]]) < 0.02 * m
        return M[f"four_task_mean_{v}"][MKEYS[tk]]
    assert abs(m - REF["real_cds_4task_matched_3x_32t"]["four_task_mean"][vo][MKEYS[tk]]) < 1e-3 * m
    return m


def ref_mean(tool, key):
    return float(np.mean([REF["cds_incumbents"][t][INCK[tool]][key] for t, _ in CDS]))


assert M["st_dev_verified"] == REF["real_cds_4task_matched_3x_32t"]["st_dev_all_files"]
assert M["repeats"] == REF["real_cds_4task_matched_3x_32t"]["repeats"] and M["threads"] == REF["real_cds_4task_matched_3x_32t"]["threads"]
REFS = [("diamond_f15", "DIAMOND -F 15 (ref.)"), ("mmseqs", "MMseqs2 -s 7.5 (ref.)")]
chg = lambda tk, base: (gen_mean(vn, tk) / gen_mean(base, tk) - 1) * 100
fast = gen_mean(vm, "wall_s_median") / gen_mean(vn, "wall_s_median")
minus = lambda t: t.replace("-", "\u2212")
assert fast > 1 and chg("vmhwm_mb_median", vm) < 0 and chg("peak_vram_mb_median", vm) <= 0
head(CX[1], R2_HEAD, "e", minus(f"Search {fast:.1f}\u00d7 faster, host memory {chg('vmhwm_mb_median', vm):.0f}% vs {vm}"),
     [f"The four searches of panel d, {M['threads']} CPU threads + 1 GPU \u00b7 bar: mean of the 4 \u00b7 \u25cb each search (median of {M['repeats']} runs)",
      f"Same hits as {vm} \u00b7 (ref.) tools are CPU-only (no GPU memory)"])
SPEC = [("vmhwm_mb_median", 1000, "Peak host memory (GB)", "peak_rss_mb"),
        ("peak_vram_mb_median", 1000, "Peak GPU memory (GB)", None),
        ("wall_s_median", 1, "Wall time (s)", "wall_s")]
UNIT, GAP = 0.0146, 0.0385
ytop = R2_TOP - 0.006
EL = AXL[1] + 0.088
for i, (tk, div, lab, rk) in enumerate(SPEC):
    rows = [(vo, "prev", NAME["prev"]), (vm, "mid", NAME["mid"]), (vn, "new", NAME["new"])] + ([("ref", ck, nm) for ck, nm in REFS] if rk else [])
    h = UNIT * len(rows)
    ax = fig.add_axes([EL, ytop - h, AXL[1] + AXW - 0.012 - EL, h])
    ytop -= h + GAP
    xmax = 0
    for j, (v, ck, nm) in enumerate(rows):
        if v == "ref":
            mean, per = ref_mean(ck, rk) / div, []
        else:
            mean = gen_mean(v, tk) / div
            per = [x / div for x in per_task(v, tk)]
        ax.barh(j, mean, 0.70, color=COL[ck], zorder=2)
        if per:
            ax.plot(per, [j] * len(per), "o", ms=4.2, mfc="white", mec=INK, mew=0.85, zorder=4, clip_on=False)
        end = max(per + [mean]); xmax = max(xmax, end)
        ax.annotate(f"{mean:.1f}", (end, j), xytext=(7 if per else 5, 0), textcoords="offset points", va="center", fontsize=9.6,
                    color=FOCAL if ck == "new" else INK, fontweight="bold" if ck == "new" else "normal")
    ax.set_yticks(range(len(rows)), [nm for _, _, nm in rows])
    ax.get_yticklabels()[2].set_color(FOCAL); ax.get_yticklabels()[2].set_fontweight("bold")
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.set_xlim(0, xmax * 1.2)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=9, pad=2)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
    if tk == "wall_s_median":
        delta = minus(f"{fast:.2f}\u00d7 faster than {vm}, {chg(tk, vo):+.1f}% vs {vo}")
    else:
        dm, do = chg(tk, vm), chg(tk, vo)
        delta = minus(f"{dm:.0f}% vs {vm}, {do:.0f}% vs {vo}" if round(dm) else f"{dm:+.1f}% vs {vm}, {do:.0f}% vs {vo}")
    fig.text(CX[1] + 0.018, ytop + h + GAP + 0.0045, f"{lab}: {delta}", fontsize=9.8, color=INK, va="bottom")
FOOT = [f"PARALLAX v{V102}, v{BASEV} & v{VER}: matched {M['repeats']}-repeat medians",
        f"on one host (st_dev = {M['st_dev_verified']})",
        f"(ref.) bars: single-run {M['threads']}-thread independent-benchmark CPU references",
        f"Encoder: {REF['model'].split(' (')[0]} \u00b7 Swiss-Prot index {SP['v0110_disk_gb']:.2f} GB on disk, read as built by v{BASEV}"]
foot = [fig.text(CX[1], 0.0745 - 0.0135 * i, t, fontsize=8.8, color=SUB) for i, t in enumerate(FOOT)]
fig.canvas.draw()
assert all(t.get_window_extent().x1 / fig.bbox.width < CX[2] - 0.004 for t in foot)

# ================================================================== F
PN, ST, INV = NEW["pack_nulls"], NEW["structureless_3sizes"], NEW["invariance"]
S11, ADV = NEW["std10"], NEW["null_5000q"]
EXP = 1 - math.exp(-0.1)


def ratio(v):
    """Observed / expected share of null queries with a hit at E <= 0.1."""
    return v["k_0.1"] / v["N"] / EXP
BAND = (0.5, 2.0)


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def size_label(k):
    a = k.split("_")
    base = f"{SP['n_targets'] // 1000}k"
    if "block" in k:
        nb = int(a[2].replace("block", ""))
        assert abs(nb * SP["total_aa"] / 1e6 - float(a[1].rstrip("M"))) < 1
        return f"{base} \u00d7 {nb} blocks ({a[1]} AA)"
    assert a[0] in (base, "5k")
    return f"{a[0]} proteins"


def qn(lab, v):
    return f"{lab} ({v['N']:,})"


st_dn = [(k, v) for k, v in ST.items() if "dinuc" in k]
st_lc = [v for k, v in ST.items() if "lowcomp" in k]
ROWS = [("Database reversed, real queries (roles swapped)", None),
        (qn("Protein queries", PN["role_swap_bp"]), PN["role_swap_bp"]), (qn("DNA queries", PN["role_swap_bx"]), PN["role_swap_bx"]),
        ("Queries reversed", None),
        (qn("Protein queries", PN["fwd_rev_sprot_bp_2000"]), PN["fwd_rev_sprot_bp_2000"]), (qn("DNA queries", PN["fwd_rev_sprot_bx_2000"]), PN["fwd_rev_sprot_bx_2000"]),
        (f"Shuffled DNA, by database size ({st_dn[0][1]['N']:,} queries each)", None)] + [(size_label(k), v) for k, v in st_dn] + [
        ("Further nulls", None), (f"{ADV['N']:,}q adversarial null", ADV)]
assert len({v["N"] for _, v in st_dn}) == 1
swap = [ratio(PN["role_swap_bp"]), ratio(PN["role_swap_bx"])]
assert all(BAND[0] <= r <= BAND[1] for r in swap)
others = [v for l, v in ROWS if v and v not in (PN["role_swap_bp"], PN["role_swap_bx"])] + list(S11.values())
assert all(ratio(v) < 1 for v in others)
DB_EXACT = [INV[k] for k in ("1b_bx_sha256_exact", "chunk512_bx_sha256_exact", "4b_bp_sha256_exact", "4b_bx_sha256_exact")]
assert all(v is True for v in DB_EXACT) and INV["query_shuffle_1000_exact"] is True
head(CX[2], R2_HEAD, "f", "At E \u2264 0.1, null hits at or below expected",
     [f"Null queries with a hit, observed \u00f7 expected \u00b7 (n) = query count",
      f"Role swaps {min(swap):.2f}\u00d7 and {max(swap):.2f}\u00d7; every other null below 1\u00d7",
      f"Low-complexity DNA: {sum(v['k_0.1'] for v in st_lc)} of {sum(v['N'] for v in st_lc):,} queries hit"])
FX, FW = 0.848, 0.079
axF = fig.add_axes([FX, 0.196, FW, 0.176])
XMIN = 0.008
axF.axvspan(*BAND, color="#F3E3D6", zorder=0, lw=0)
axF.axvline(1, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
y, yt, yl = 0.0, [], []
tr = axF.get_yaxis_transform()
GX = (CX[2] - FX) / FW
COLS = (1.17, 1.40, 1.63)
for lab, v in ROWS:
    if v is None:
        y += 0.3
        axF.text(GX, y, lab, transform=tr, ha="left", va="center", fontsize=9.0, color=SUB, style="italic")
        y += 1
        continue
    lo, hi = (w / EXP for w in wilson(v["k_0.1"], v["N"]))
    axF.plot([max(lo, XMIN), hi], [y, y], color=FOCAL, lw=1.2, zorder=3)
    axF.plot(ratio(v), y, "o", ms=7.5, color=FOCAL, zorder=5)
    for xx, key in zip(COLS, ("k_0.1", "k_1e3", "k_1e5")):
        axF.text(xx, y, f"{v[key]}", transform=tr, va="center", ha="right", fontsize=9.2,
                 color=FOCAL if key == "k_0.1" else INK, fontweight="bold" if key == "k_0.1" else "normal")
    yt.append(y); yl.append(lab); y += 1
y += 0.35
xs = [ratio(v) for v in S11.values()]
axF.plot(xs, [y] * len(xs), "o", ms=6, color=FOCAL, alpha=0.5, mec="none", zorder=5)
n11 = {v["N"] for v in S11.values()}
for xx, key in zip(COLS, ("k_0.1", "k_1e3", "k_1e5")):
    ks = [v[key] for v in S11.values()]
    axF.text(xx, y, f"{min(ks)}\u2013{max(ks)}" if min(ks) != max(ks) else f"{ks[0]}", transform=tr, va="center", ha="right",
             fontsize=9.2, color=FOCAL if key == "k_0.1" else INK, fontweight="bold" if key == "k_0.1" else "normal")
assert len(n11) == 1
yt.append(y); yl.append(f"{len(S11)} matched standard nulls ({n11.pop():,} each)")
axF.set_xscale("log")
axF.set_xlim(XMIN, 4)
axF.set_ylim(y + 0.7, 0.75)
axF.set_xticks([0.01, 0.1, 1], ["0.01\u00d7", "0.1\u00d7", "1\u00d7"])
axF.set_yticks(yt, yl)
axF.tick_params(axis="y", length=0)
axF.spines["left"].set_visible(False)
for xx, t in zip(COLS, ("0.1", "1e-3", "1e-5")):
    axF.text(xx, 1.0, t, transform=axF.transAxes, ha="right", va="bottom", fontsize=8.6, color=SUB)
axF.text(COLS[2], 1.075, "Queries hit at E \u2264", transform=axF.transAxes, ha="right", va="bottom", fontsize=8.6, color=SUB)
fig.text(CX[2], 0.160, f"Observed \u00f7 expected, log scale \u00b7 shaded: {BAND[0]:g}\u2013{BAND[1]:g}\u00d7 \u00b7 line: 95% Wilson interval",
         fontsize=8.8, color=SUB)

# invariance strip
import re
mb = re.search(r"([\d.]+) max bit diff across ([\d,]+)", NEW["rounding_disclosure"])
assert mb and int(mb.group(2).replace(",", "")) == INV["cpu_vs_cuda_200q_rows"]
checks = [("Database order / chunk size", "5,000 proteins (1 & 4 blocks)", sum(not v for v in DB_EXACT)),
          ("Query order shuffled", f"{INV['query_shuffle_rows']:,} hits compared", int(not INV["query_shuffle_1000_exact"])),
          ("DNA reverse-complemented", f"{INV['revcomp_rows']:,} hits compared", INV["revcomp_flips"]),
          ("CPU vs GPU alignment", f"{INV['cpu_vs_cuda_200q_rows']:,} hits ({float(mb.group(1)):.1f} max bit diff)", INV["cpu_vs_cuda_200q_flips"]),
          (f"v{BASEV} vs v{VER}", f"{len(FLIPS)} datasets, hit flips", sum(FLIPS))]
axT = fig.add_axes([CX[2], 0.036, 0.295, 0.110]); axT.axis("off")
axT.set_xlim(0, 1); axT.set_ylim(0, 1)
axT.text(0, 0.93, "Exact invariance: same search, run two ways", fontsize=8.6, color=SUB, va="bottom")
axT.text(1, 0.93, "Hits changed", fontsize=8.6, color=SUB, va="bottom", ha="right")
axT.plot([0, 1], [0.90, 0.90], color=INK, lw=0.8)
dy = 0.9 / len(checks)
for i, (a, b, n) in enumerate(checks):
    yy = 0.90 - (i + 0.5) * dy
    axT.text(0, yy, a, fontsize=9.4, color=INK, va="center")
    axT.text(0.45, yy, b, fontsize=8.8, color=SUB, va="center")
    axT.text(0.985, yy, f"{n}", fontsize=13, color=FOCAL, fontweight="bold", va="center", ha="right")
    axT.plot([0, 1], [yy - dy / 2, yy - dy / 2], color="#E6E6E6", lw=0.7)

# ------------------------------------------------------------------ footer
iv = D["incumbents_versions"]
fig.text(0.022, 0.030, f"DIAMOND {iv['diamond']} \u00b7 MMseqs2 {iv['mmseqs2']} \u00b7 NCBI BLAST+ {iv['ncbi_blastx'].rstrip('+')}",
         fontsize=9, color=SUB)
hw = D["hardware"]
fig.text(0.022, 0.014, f"Hardware: PARALLAX and Foldseek-ProstT5 on {hw['gpu'].replace('1x', '1\u00d7')} GPU + {hw['cpu_threads']} CPU threads \u00b7 "
         f"sequence aligners on {hw['cpu_threads']} CPU threads \u00b7 {hw['cpu']}", fontsize=9, color=SUB)

for ext, kw in (("png", {"dpi": 300, "metadata": {"Software": None}}),
                ("pdf", {"metadata": {"Creator": None, "Producer": None, "CreationDate": None}})):
    fig.savefig(os.path.join(OUT, f"fig_master_benchmarks_v{VER.replace('.', '')}.{ext}"), **kw)
print("saved", OUT)
