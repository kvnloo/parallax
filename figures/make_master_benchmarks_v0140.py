#!/usr/bin/env python3
"""Master benchmark plate for the PARALLAX v0.14.0 README (2 x 2 panels).

Every plotted or printed number is read at run time from
  1. the release metrics file (default mode and the fast CPU mode),
  2. benchmarks/scorecard.json in the repository (matched 32-thread CPU runs, other tools).
Nothing is typed by hand, and every claim in a title or note is asserted against the data.

    python make_master_benchmarks_v0140.py --bench metrics.json \
        [--scorecard ../benchmarks/scorecard.json] [--out fig_master_benchmarks_v0140.png]
"""
import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--bench", required=True, help="release metrics file")
ap.add_argument("--scorecard", default=os.path.join(HERE, "..", "benchmarks", "scorecard.json"))
ap.add_argument("--out", default=os.path.join(HERE, "fig_master_benchmarks_v0140.png"),
                help="PNG path; a PDF twin is saved beside it")
ARGS = ap.parse_args()

B = json.load(open(ARGS.bench))
CARD = json.load(open(ARGS.scorecard))
VER, PREV = B["head_version"], B["base_version"]
MET = {m["name"]: m["head"] for m in B["metrics"]}
BASE = {m["name"]: m["base"] for m in B["metrics"]}
NMET = {m["name"]: m.get("n") for m in B["metrics"]}
FAST = CARD[f"v{VER}_fast_cpu"]
assert FAST["version"] == VER and FAST["base_version"] == PREV
REF = CARD["v0110_open_benchmarks"]          # other tools on the open remote-homology tasks
THREADS = CARD["hardware"]["cpu_threads"]
N_SPROT = REF["sprot_558k_index"]["n_targets"]
DIA = FAST["comparator_versions"]["diamond"].split()[-1]          # one DIAMOND version in panels a, b and c
assert DIA == CARD["incumbents_versions"]["diamond"]
assert "diamond_" + DIA.replace(".", "_") + "_ultra" in REF["scope40_208_incumbents"]

# ------------------------------------------------------------------ style
C_DEF, C_FAST, C_GHOST = "#0B1F5C", "#1D4ED8", "#9DB8F2"
C_DOT, C_FS = "#475569", "#B0894A"
C_DSF, C_DU, C_DS, C_MM = "#64748B", "#94A3B8", "#CBD5E1", "#F1F5F9"
INK, SUB, RULE, EDGE, SHADE = "#0F172A", "#475569", "#E2E8F0", "#94A3B8", "#EFF4FF"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "mathtext.fontset": "dejavusans",
    "font.size": 10.5, "axes.edgecolor": EDGE, "axes.linewidth": 0.8,
    "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "axes.labelsize": 10,
    "xtick.major.size": 3, "ytick.major.size": 3, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})
NAME = {"def": "PARALLAX default (1 GPU)", "fast": f"PARALLAX --fast ({THREADS}-thread CPU)",
        "fs": "Foldseek-ProstT5 (GPU)", "dsF": "DIAMOND --sensitive -F 15", "du": "DIAMOND --ultra -F 15",
        "ds": "DIAMOND --sensitive", "mm": "MMseqs2 -s 7.5", "dia": "DIAMOND ultra-sensitive"}
OUTLINE = dict(edgecolor=EDGE, linewidth=0.7)
STY = {"def": dict(color=C_DEF), "fast": dict(color=C_FAST), "fs": dict(color=C_FS), "dsF": dict(color=C_DSF),
       "du": dict(color=C_DU), "dia": dict(color=C_DU), "ds": dict(color=C_DS, **OUTLINE),
       "mm": dict(color=C_MM, **OUTLINE)}
MINUS, TIMES, DOT, LE = "\u2212", "\u00d7", "\u00b7", "\u2264"

W, H = 14.5, 10.42                       # inches; vertical positions below are inches from the top
fig = plt.figure(figsize=(W, H), dpi=300, facecolor="white")
LX, RX, PW = 0.052, 0.560, 0.415        # left edges of the two columns, panel width


def yy(inches):
    return 1 - inches / H


def axes(x, top, bottom, w):
    return fig.add_axes([x, yy(bottom), w, (bottom - top) / H])


def panel_title(x, top, letter, title, sub):
    lines = title.split("\n")
    fig.text(x, yy(top), letter, fontsize=15, fontweight="bold", color=INK, va="baseline")
    for i, line in enumerate(lines):
        fig.text(x + 0.017, yy(top + 0.235 * i), line, fontsize=12.6, color=INK, va="baseline")
    fig.text(x + 0.017, yy(top + 0.235 * (len(lines) - 1) + 0.25), sub, fontsize=9.5, color=SUB, va="baseline")


def note(x, top, lines):
    fig.text(x, yy(top), "\n".join(lines), fontsize=8.9, color=SUB, linespacing=1.42, va="top")


def legend(ax, keys, **kw):
    hs = [Patch(label=NAME[k], **{("facecolor" if a == "color" else a): v for a, v in STY[k].items()}) for k in keys]
    return ax.legend(handles=hs, facecolor="white", edgecolor="none", framealpha=1, fontsize=9.0, handlelength=1.3, handleheight=0.9,
                     borderaxespad=0, labelcolor=INK, **kw)


def mean(v):
    return float(np.mean(v))


# ================================================================== data: real coding sequences
CDS = FAST["cds_32t_3x"]
TASKS = ["sulfolobus", "syn_300bp", "syn_fs5", "mpneum_c4"]
OPEN = {"sulfolobus": "sulfolobus_cds_vs_sprot", "syn_300bp": "synechocystis_300bp_vs_sprot",
        "syn_fs5": "synechocystis_fs5_vs_sprot", "mpneum_c4": "mpneumoniae_code4_vs_sprot"}
tag = "parallax_v" + "{}" + "_fast"
CPU = {"fast": tag.format(VER.replace(".", "")), "prev": tag.format(PREV.replace(".", "")),
       "dfast": "diamond_fast", "ds": "diamond_sensitive", "dsF": "diamond_sensitive_F15",
       "mm": "mmseqs_s75", "dultra": "diamond_ultra", "du": "diamond_ultra_F15"}
OTHERS = ["dfast", "ds", "dsF", "mm", "dultra", "du"]
assert set(CPU.values()) == set(CDS)          # every search in the matched run is plotted


def cpu_mean(tool, field, tasks=TASKS):
    return mean([CDS[CPU[tool]][t][field] for t in tasks])


PT = {k: dict(wall=cpu_mean(k, "wall_med_s"), disc=cpu_mean(k, "disc_1e5"), ram=cpu_mean(k, "hwm_med_mb"))
      for k in CPU}
# the release metrics file and the matched-run table must agree, for this release and the previous one
for k, src in (("fast", MET), ("prev", BASE)):
    assert abs(PT[k]["wall"] - src["fast_cpu.cds_32t.mean_wall_s"]) < 0.01
    assert abs(PT[k]["ram"] - src["fast_cpu.cds_32t.mean_vmhwm_mb"]) < 0.1
    assert abs(PT[k]["disc"] - src["fast_cpu.cds_32t.mean_disc_1e5"]) < 1e-4
GPU = dict(wall=MET["matched_cds_32t.four_task_mean.wall_s"], disc=MET["open.real_cds_4task.mean_disc_1e5"],
           ram=MET["matched_cds_32t.four_task_mean.vmhwm_mb"])
F, P, DSF, DU = PT["fast"], PT["prev"], PT["dsF"], PT["du"]
N_REP = {len(CDS[a][t]["wall_runs_s"]) for a in CDS for t in TASKS}
assert len(N_REP) == 1
N_REP = N_REP.pop()

# ================================================================== a  speed against discovery
BEATEN = ["mm", "ds", "dultra"]
for k in BEATEN:                              # the title: better on all three axes, on the four-task mean
    assert F["wall"] < PT[k]["wall"] and F["disc"] > PT[k]["disc"] and F["ram"] < PT[k]["ram"], k
    # and the time lead holds even for the slowest repeats of --fast against the fastest repeats of the others
    assert mean([max(CDS[CPU["fast"]][t]["wall_runs_s"]) for t in TASKS]) \
        < mean([min(CDS[CPU[k]][t]["wall_runs_s"]) for t in TASKS]), k
# the note: only the two -F 15 searches find more, and both take longer and more RAM
assert sorted(k for k in OTHERS if PT[k]["disc"] > F["disc"]) == ["dsF", "du"]
assert all(PT[k]["wall"] > F["wall"] and PT[k]["ram"] > F["ram"] for k in ("dsF", "du"))
assert [k for k in OTHERS if PT[k]["wall"] < F["wall"]] == ["dfast"]
# the note: the lead in yield comes from the frameshifted reads
NOFS = [t for t in TASKS if t != "syn_fs5"]
D3 = {k: cpu_mean(k, "disc_1e5", NOFS) for k in ["fast"] + BEATEN}
assert D3["ds"] < D3["fast"] < D3["mm"] < D3["dultra"] and D3["dultra"] - D3["fast"] < 0.01
# the note: DIAMOND --fast aside, --fast is slower than another search on one task only, the full-length genes,
# and there it is slower in every repeat
SLOWER = {t: sorted(k for k in OTHERS if k != "dfast"
                    and CDS[CPU[k]][t]["wall_med_s"] < CDS[CPU["fast"]][t]["wall_med_s"]) for t in TASKS}
assert SLOWER == {"sulfolobus": ["ds", "dsF", "mm"], "syn_300bp": [], "syn_fs5": [], "mpneum_c4": []}
assert all(max(CDS[CPU[k]]["sulfolobus"]["wall_runs_s"]) < min(CDS[CPU["fast"]]["sulfolobus"]["wall_runs_s"])
           for k in SLOWER["sulfolobus"])
SW = {k: CDS[CPU[k]]["sulfolobus"]["wall_med_s"] for k in ("fast", "ds", "dsF", "mm")}
# same hits as the previous release, with and without AVX2, so the arrow is purely time and memory
assert FAST["v0140_vs_v0130_all_4_cds_sha256_exact"] is True and P["disc"] == F["disc"]
assert all(FAST["avx2_vs_true_scalar_0ymm"][t] is True for t in TASKS)
CUT_T, CUT_M = 1 - F["wall"] / P["wall"], 1 - F["ram"] / P["ram"]
# the time cut was measured on x86-64 with AVX2; the memory cut does not depend on it
assert f"AVX2 wall: {P['wall']:.2f} -> {F['wall']:.2f} s" in B["notes"]
assert f"{P['ram']:.1f} -> {F['ram']:.1f} MB" in B["notes"]


def secs(v):
    return f"{v:.2f} s"


def ram(mb):
    return f"{mb:.0f} MB" if mb < 1000 else f"{mb / 1000:.2f} GB"


def numbers(p):
    return f"{secs(p['wall'])} {DOT} {p['disc']:.3f} {DOT} {ram(p['ram'])}"


panel_title(LX - 0.035, 0.33, "a",
            f"No GPU: on average --fast beats MMseqs2 -s 7.5 and DIAMOND {DIA}\n--sensitive and --ultra on speed, yield and RAM",
            f"Mean of {len(TASKS)} real coding-sequence searches against {N_SPROT // 1000}k Swiss-Prot proteins, "
            f"{THREADS} CPU threads each")
axA = axes(LX, 1.02, 4.02, PW)
XL, YL = (1.75, 160), (0.297, 0.617)
axA.set_xscale("log")
axA.set_xlim(*XL)
axA.set_ylim(*YL)
axA.set_xticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
axA.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
axA.set_yticks(np.arange(0.30, 0.61, 0.05))
axA.grid(color=RULE, lw=0.7, zorder=0)
axA.set_axisbelow(True)
axA.set_xlabel("Mean wall time per search (s, log scale)   \u2190 faster")
axA.set_ylabel("Queries with a hit at E \u2264 1e-5   (\u2191 better)")
# everything slower than --fast that also finds fewer hits
axA.add_patch(Rectangle((F["wall"], YL[0]), XL[1] - F["wall"], F["disc"] - YL[0], facecolor=SHADE, edgecolor="none",
                        zorder=0.5))
inside = [k for k in OTHERS if PT[k]["wall"] > F["wall"] and PT[k]["disc"] < F["disc"]]
assert sorted(inside) == sorted(BEATEN)
axA.text(XL[1] * 0.94, YL[0] + 0.012, "Shaded: slower than --fast, with lower yield.\nAll three searches here also use more RAM.",
         ha="right", va="bottom", fontsize=9.2, color=C_FAST, linespacing=1.4, zorder=3,
         bbox=dict(facecolor=SHADE, edgecolor="none", pad=0.8))


def label(p, name, dx, dy, ha, color, leader=None, extra=()):
    """Lines of text at an offset in points from the mark; dy is the first baseline, leader the offset of its line's end."""
    big = bool(extra)
    lines = [(name, dy, 11 if big else 8.9, big), (numbers(p), dy - (12.6 if big else 11.6), 9.3 if big else 8.9, False)]
    lines += [(t, dy - 25.4 - 11.8 * i, 9.2, True) for i, t in enumerate(extra)]
    back = SHADE if p in [PT[k] for k in ("ds", "dultra")] else "white"      # hides grid lines behind the text
    for text, y, size, bold in lines:
        axA.annotate(text, (p["wall"], p["disc"]), xytext=(dx, y), textcoords="offset points", ha=ha, va="baseline",
                     fontsize=size, fontweight="bold" if bold else "normal", color=color, zorder=7,
                     bbox=dict(facecolor=back, edgecolor="none", pad=0.6))
    if leader:
        axA.annotate("", (p["wall"], p["disc"]), xytext=leader, textcoords="offset points",
                     arrowprops=dict(arrowstyle="-", color=C_DOT, lw=0.8, shrinkA=0, shrinkB=3.2), zorder=4)


LBL = {"dfast": ("DIAMOND --fast", -3, 20, "left", None),
       "mm": ("MMseqs2 -s 7.5", -30, -1.5, "right", (-28, 0)),
       "ds": ("DIAMOND --sensitive", -3, -26, "left", (0, -17)),
       "dultra": ("DIAMOND --ultra", 8, -1.5, "left", None),
       "dsF": ("DIAMOND --sensitive -F 15", -3, 19.5, "left", None),
       "du": ("DIAMOND --ultra -F 15", 8, 2.5, "left", None)}
assert set(LBL) == set(OTHERS)
for k, (lab, dx, dy, ha, lead) in LBL.items():
    axA.scatter(PT[k]["wall"], PT[k]["disc"], s=36, color=C_DOT, edgecolor="white", lw=0.7, zorder=5)
    label(PT[k], lab, dx, dy, ha, SUB, lead)
# previous release -> this release, curved to pass clear of DIAMOND --sensitive -F 15
axA.scatter(P["wall"], P["disc"], s=95, facecolor=C_GHOST, edgecolor="white", lw=0.9, zorder=4)
axA.annotate("", (F["wall"], F["disc"]), xytext=(P["wall"], P["disc"]), zorder=4.5,
             arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.45", color="#5E86E5", lw=1.7, shrinkA=6, shrinkB=8.5,
                             connectionstyle="arc3,rad=-0.32"))
axA.annotate(f"v{PREV}: {secs(P['wall'])} {DOT} {ram(P['ram'])}", (P["wall"], P["disc"]), xytext=(7, -11),
             textcoords="offset points", ha="left", va="baseline", fontsize=8.9, color="#4467C4", zorder=7,
             bbox=dict(facecolor=SHADE, edgecolor="none", pad=0.6))
axA.scatter(F["wall"], F["disc"], s=180, color=C_FAST, edgecolor="white", lw=1.2, zorder=6)
label(F, "PARALLAX --fast", -12, 32, "right", C_FAST,
      extra=(f"{MINUS}{CUT_T:.0%} time (AVX2)", f"{MINUS}{CUT_M:.0%} RAM"))
axA.scatter(GPU["wall"], GPU["disc"], s=80, marker="D", facecolor="white", edgecolor=C_DEF, lw=1.6, zorder=5)
label(GPU, "PARALLAX default (1 GPU)", 11, 2.5, "left", C_DEF)
note(LX, 4.62, [
    f"Labels: time {DOT} yield {DOT} peak RAM. Dots: medians of {N_REP} interleaved runs on one x86-64 AVX2 host,",
    f"DIAMOND {DIA}. Open symbol: ProstT5 mode on a separate host with 1 GPU.",
    f"v{PREV} finds identical hits. The {CUT_T:.0%} time cut needs AVX2; the {CUT_M:.0%} RAM cut does not.",
    f"On full-length $\\mathit{{Sulfolobus}}$ genes alone, DIAMOND --sensitive ({SW['ds']:.1f} s), its -F 15 run ({SW['dsF']:.1f} s)",
    f"and MMseqs2 ({SW['mm']:.1f} s) are faster than --fast ({SW['fast']:.1f} s).",
    "Among CPU searches only -F 15 finds more; the yield lead is mainly on frameshifted reads (b).",
])

# ================================================================== b  per-task discovery
TLAB = [("sulfolobus", r"$\mathit{Sulfolobus}$" + "\nfull-length genes"),
        ("syn_300bp", r"$\mathit{Synechocystis}$" + "\n300 bp reads"),
        ("syn_fs5", r"$\mathit{Synechocystis}$" + "\n5% frameshifts"),
        ("mpneum_c4", r"$\mathit{M.\,pneumoniae}$" + "\ngenetic code 4")]
TOOLS_B = ["def", "fast", "dsF", "du", "ds", "mm"]


def disc(task, tool):
    if tool == "def":
        return MET[f"open.{OPEN[task]}.disc_rate_1e5"]
    return CDS[CPU[tool]][task]["disc_1e5"]


assert all(disc(t, "def") > max(disc(t, k) for k in CPU) for t in TASKS)          # against every CPU search
NO_F15 = ["ds", "dultra", "mm"]
assert disc("syn_fs5", "fast") - max(disc("syn_fs5", k) for k in NO_F15) > 0.10
assert disc("syn_fs5", "du") > disc("syn_fs5", "fast") > disc("syn_fs5", "dsF")
NQ = {t: REF["cds_incumbents"][OPEN[t]]["diamond_ultra"]["n_queries"] for t in TASKS}
assert NQ["syn_300bp"] == NQ["syn_fs5"]
panel_title(RX - 0.035, 0.33, "b", "Default mode finds the most on all 4; --fast withstands frameshifts",
            f"Fraction of queries with a hit at E {LE} 1e-5 against {N_SPROT // 1000}k Swiss-Prot proteins, higher is better")
axB = axes(RX, 1.02, 4.02, PW)
bw = 0.142
for gi, (t, _) in enumerate(TLAB):
    x0 = gi - bw * (len(TOOLS_B) - 1) / 2
    for bi, k in enumerate(TOOLS_B):
        v = disc(t, k)
        axB.bar(x0 + bi * bw, v, bw * 0.92, zorder=3, **STY[k])
        ours = k in ("def", "fast")
        axB.text(x0 + bi * bw + 0.003, v - 0.013, f"{v:.3f}", ha="center", va="top", fontsize=8.6, rotation=90,
                 fontweight="bold" if ours else "normal", color="white" if ours or k == "dsF" else INK, zorder=4)
axB.set_xticks(range(len(TLAB)), [l for _, l in TLAB], fontsize=9.3, color=INK)
axB.tick_params(axis="x", length=0, pad=5)
axB.set_ylim(0, 0.86)
axB.set_yticks(np.arange(0, 0.71, 0.1))
axB.set_ylabel(f"Queries with a hit at E {LE} 1e-5")
axB.grid(axis="y", color=RULE, lw=0.7, zorder=0)
axB.set_axisbelow(True)
axB.set_xlim(-0.52, len(TLAB) - 0.48)
legend(axB, TOOLS_B, frameon=False, loc="upper left", ncol=3, columnspacing=0.8, handletextpad=0.6, bbox_to_anchor=(0.0, 1.0))
note(RX, 4.62, [
    "With 5% frameshifts --fast stays between the two DIAMOND searches that handle them (-F 15).",
    f"The others drop to {min(disc('syn_fs5', k) for k in NO_F15):.2f}\u2013"
    f"{max(disc('syn_fs5', k) for k in NO_F15):.2f} (DIAMOND --ultra without -F 15, not drawn: {disc('syn_fs5', 'dultra'):.3f}).",
    f"Mean without the frameshift set: --fast {D3['fast']:.3f}, --sensitive {D3['ds']:.3f}, MMseqs2 {D3['mm']:.3f}, "
    f"--ultra {D3['dultra']:.3f}.",
    f"Queries: {NQ['sulfolobus']:,} $\\mathit{{Sulfolobus}}$, {NQ['syn_fs5']:,} per $\\mathit{{Synechocystis}}$ set, "
    f"{NQ['mpneum_c4']:,} $\\mathit{{M.\\,pneumoniae}}$. DIAMOND {DIA}.",
])

# ================================================================== c  remote homology
TOP2 = 6.05
RH = [("scope40_208", "scope_bp", "SCOPe40 2.08\nproteins"), ("cath40_blastp", "cath_bp", "CATH40\nproteins"),
      ("cath40_blastx_full", "cath_bx", "CATH40\nfull-length DNA"), ("cath40_blastx_300bp", "cath_300", "CATH40\n300 bp reads"),
      ("cath40_blastx_ont_fs5", "cath_fs5", "CATH40 long reads,\n5% frameshifts"),
      ("cath40_blastx_150bp", "cath_150", "CATH40\n150 bp reads")]
CI, SI = REF["cath40_incumbents"], REF["scope40_208_incumbents"]


def auc(task, fkey, tool):
    if tool == "def":
        return MET[f"open.{task}.auc1_superfamily"]
    if tool == "fast":
        return FAST["structural"][fkey]["sf"]
    if task == "scope40_208":
        key = {"fs": "foldseek_prostt5_gpu", "dia": "diamond_" + DIA.replace(".", "_") + "_ultra"}[tool]
        return SI[key]["auc1_superfamily"]
    row = CI[task]
    if tool == "fs":
        return row["foldseek_prostt5_gpu"]["auc1_superfamily"] if "foldseek_prostt5_gpu" in row else None
    return row.get("diamond_ultra_F15", row["diamond_ultra"])["auc1_superfamily"]   # -F 15 exists for DNA queries only


TOOLS_C = ["def", "fs", "dia", "fast"]
for t, f, _ in RH:                            # the title, against every tool measured on these tasks
    rivals = [r["auc1_superfamily"] for n, r in (SI if t == "scope40_208" else CI[t]).items() if not n.startswith("parallax")]
    assert auc(t, f, "def") > max(rivals + [auc(t, f, "fast")]), t
panel_title(LX - 0.035, TOP2, "c", f"Remote homology: default mode leads every tool on all {len(RH)} tasks",
            f"Superfamily sensitivity up to the first false positive (AUC1) {DOT} --fast trades this reach for speed")
axC = axes(LX, TOP2 + 0.52, TOP2 + 2.64, PW)
bw = 0.19
for gi, (t, f, _) in enumerate(RH):
    x0 = gi - bw * (len(TOOLS_C) - 1) / 2
    for bi, k in enumerate(TOOLS_C):
        v = auc(t, f, k)
        if v is None:
            continue
        axC.bar(x0 + bi * bw, v, bw * 0.92, zorder=3, **STY[k])
        if k == "def":
            axC.text(x0 + bi * bw + bw * 0.1, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=9.2,
                     fontweight="bold", color=C_DEF, zorder=4)
axC.set_xticks(range(len(RH)), [l for *_, l in RH], fontsize=8.6, color=INK)
axC.tick_params(axis="x", length=0, pad=5)
axC.set_ylim(0, 0.68)
axC.set_yticks(np.arange(0, 0.61, 0.1))
axC.set_ylabel("Superfamily AUC1")
axC.grid(axis="y", color=RULE, lw=0.7, zorder=0)
axC.set_axisbelow(True)
axC.set_xlim(-0.55, len(RH) - 0.45)
legend(axC, TOOLS_C, loc="upper right", ncol=1)

# viral fossils on a held-out chromosome
B2 = CARD["blind_holdout"]["blind2_chr3_rare_event_eves"]["diamond_ultra_fs15"]
EF = FAST["eve"]["blind2_pure_eve"]
N_EVE = B2["n_eve_pos"]
EVE = [("PARALLAX default (1 GPU)", MET["blind2_eve.recall_1e5"], MET["blind2_eve.auprc"], MET["blind2_eve.fp_per_mb_1e5"], C_DEF),
       (f"PARALLAX --fast (CPU, {EF['wall_s']:.2f} s)", EF["rec_1e5"], EF["auprc"], EF["fp_mb"], C_FAST),
       ("DIAMOND ultra-sensitive -F 15", B2["eve_recall_at_1e5"], B2["auprc"], B2["fp_per_mb_at_1e5"], SUB)]
assert EF["auprc"] > B2["auprc"] and all(r[3] == 0 for r in EVE)
T0 = TOP2 + 3.24
CX = [LX + 0.228, LX + 0.311, LX + 0.384]
fig.text(LX, yy(T0), "Viral fossils, held-out chromosome", fontsize=9.2, fontweight="bold", color=INK, va="baseline")
for x, h in zip(CX, [f"Found at E {LE} 1e-5", "AUPRC", "False hits / Mb"]):
    fig.text(x, yy(T0), h, fontsize=8.8, color=SUB, ha="center", va="baseline")
fig.add_artist(plt.Line2D([LX, LX + PW], [yy(T0 + 0.065)] * 2, color=EDGE, lw=0.8))
for i, (lab, rec, ap_, fp, c) in enumerate(EVE):
    y = yy(T0 + 0.225 + 0.18 * i)
    found = rec * N_EVE
    assert abs(found - round(found)) < 1e-6
    fig.text(LX, y, lab, fontsize=9.0, color=c, va="baseline", fontweight="bold" if c != SUB else "normal")
    for x, s in zip(CX, [f"{rec:.3f}  ({round(found)} of {N_EVE})", f"{ap_:.3f}", f"{fp:.2f}"]):
        fig.text(x, y, s, fontsize=9.0, color=INK, ha="center", va="baseline")
note(LX, TOP2 + 3.94, [
    f"Decoy hits at E {LE} 1e-3, default vs Foldseek-ProstT5: SCOPe40 {MET['open.scope40_208.decoys_at_1e3']} vs "
    f"{SI['foldseek_prostt5_gpu']['decoys_at_1e-3']}, CATH40 proteins {MET['open.cath40_blastp.decoys_at_1e3']} vs "
    f"{CI['cath40_blastp']['foldseek_prostt5_gpu']['decoys_at_1e-3']}.",
    f"Foldseek-ProstT5 takes proteins only. DIAMOND {DIA}, with -F 15 on DNA queries.",
])

# ================================================================== d  null calibration
N_RS = {NMET[n] for n in ("null.role_swap_cath40_bp_fp_0.1", "null.role_swap_cath40_bx_fp_0.1",
                          "fast_cpu.null.rs_bp.fp_0.1", "fast_cpu.null.rs_bx.fp_0.1")}
assert len(N_RS) == 1
N_RS = N_RS.pop()
EXPECT = N_RS * (1 - math.exp(-0.1))          # queries expected to show a chance hit at E <= 0.1
FN = FAST["nulls"]
assert FN["RS_bp"]["k_0.1"] == MET["fast_cpu.null.rs_bp.fp_0.1"] and FN["RS_bx"]["k_0.1"] == MET["fast_cpu.null.rs_bx.fp_0.1"]
RS = [("Default, protein", MET["null.role_swap_cath40_bp_fp_0.1"], C_DEF),
      ("Default, DNA", MET["null.role_swap_cath40_bx_fp_0.1"], C_DEF),
      ("--fast, protein", FN["RS_bp"]["k_0.1"], C_FAST),
      ("--fast, DNA", FN["RS_bx"]["k_0.1"], C_FAST)]
LO, HI = 0.5, 1.5
assert all(LO < k / EXPECT < HI for _, k, _ in RS)

# dinucleotide-shuffled queries at growing database size
SIZES = [("5k proteins", "5k", "struct_5k"), ("15k", None, "struct_15k"),
         (f"558k {DOT} 204M aa", "558k_204M", "struct_558k"), (f"1.1M {DOT} 408M aa", "1.1M_408M_2block", "struct_1.1M_2b")]


def default_fp(tag):
    if tag is None:
        return None, None
    e3 = MET[f"null.struct_{tag}_dinuc_fp_1e3"]
    assert e3 == 0
    return e3, 0                                          # zero at 1e-3 is zero at 1e-5


def fast_fp(tag):
    e3, e5 = FN[tag]["k_1e3"], FN[tag]["k_1e5"]
    assert e3 == MET[f"fast_cpu.null.{tag}.fp_1e3"] and e5 == MET[f"fast_cpu.null.{tag}.fp_1e5"]
    return e3, e5


ROWS = [(lab, default_fp(d), fast_fp(f)) for lab, d, f in SIZES]
assert all(v in (0, None) for r in ROWS for v in r[1] + r[2])
# the title's claim, over every shuffled-sequence test in the metrics file, short reads included
SHUF = [n for n in MET if n.startswith(("null.", "fast_cpu.null.")) and n.endswith("1e5")
        and any(s in n for s in ("shuf_", "dinuc", "struct_", "short_read"))]
assert len(SHUF) >= 10 and all(MET[n] == 0 for n in SHUF)
n_def = sum(r[1][1] is not None for r in ROWS)
# queries per database size: the same number in both modes and at every size
N_ST = {NMET[f"fast_cpu.null.{f}.fp_1e3"] for *_, f in SIZES} | {
    CARD["v0111_open_benchmarks"]["structureless_3sizes"][f"{d}_dinuc_2k"]["N"] for _, d, _ in SIZES if d}
assert len(N_ST) == 1
N_ST = N_ST.pop()
panel_title(RX - 0.035, TOP2, "d", f"Calibrated E-values; no shuffled query hits at E {LE} 1e-5 at any size tested",
            "Left: real proteins against reversed ones. Right: shuffled queries, growing databases")
axD = axes(RX + 0.085, TOP2 + 0.94, TOP2 + 2.64, 0.125)
fig.text(RX, yy(TOP2 + 0.66), f"Chance hits, {N_RS:,} queries per row", fontsize=9.6, color=INK, va="baseline")
axD.axvspan(LO, HI, color=SHADE, zorder=0)
axD.axvline(1.0, color=EDGE, lw=1.0, zorder=1)
for i, (lab, k, c) in enumerate(RS):
    y = len(RS) - 1 - i
    r = k / EXPECT
    lo, hi = chi2.ppf(0.025, 2 * k) / 2 / EXPECT, chi2.ppf(0.975, 2 * k + 2) / 2 / EXPECT
    axD.plot([lo, hi], [y, y], color=c, lw=1.6, zorder=3, solid_capstyle="round")
    axD.scatter(r, y, s=58, color=c, edgecolor="white", lw=0.8, zorder=4)
    axD.text(1.56, y, f"{r:.2f}{TIMES}", va="center", ha="left", fontsize=9.6, fontweight="bold", color=c)
axD.set_yticks(range(len(RS)), [r[0] for r in RS][::-1], fontsize=9.2, color=INK)
axD.tick_params(axis="y", length=0, pad=6)
axD.set_ylim(-0.6, len(RS) - 0.4)
axD.set_xlim(0, 2.0)
axD.set_xticks([0, 0.5, 1.0, 1.5, 2.0], ["0", "0.5", "1", "1.5", "2"])
axD.set_xlabel(f"Observed / expected\nqueries with a hit at E {LE} 0.1")
axD.spines["left"].set_visible(False)
note(RX, TOP2 + 3.44, [
    f"Left: 95% Poisson intervals; shaded band is {LO}{TIMES} to {HI}{TIMES} of the expected count.",
    f"Right: queries are dinucleotide-shuffled; the 1.1M database is searched as 2 blocks."]
    + ([f"\u2013: not measured at this size in default mode."] if n_def < len(ROWS) else []))

# table
TX = RX + 0.240
TW = RX + PW - TX
axT = axes(TX, TOP2 + 0.52, TOP2 + 2.64, TW)
axT.axis("off")
axT.set_xlim(0, 1)
axT.set_ylim(TOP2 + 2.64, TOP2 + 0.52)                          # inches from the top, as above
COLX = [0.49, 0.64, 0.80, 0.95]
fig.text(TX, yy(TOP2 + 0.66), f"Shuffled queries with a hit, of {N_ST:,}", fontsize=9.6, color=INK, va="baseline")
yh = TOP2 + 0.95
axT.text((COLX[0] + COLX[1]) / 2, yh, "Default", ha="center", fontsize=9.6, fontweight="bold", color=C_DEF, va="baseline")
axT.text((COLX[2] + COLX[3]) / 2, yh, "--fast", ha="center", fontsize=9.6, fontweight="bold", color=C_FAST, va="baseline")
axT.text(0.0, yh + 0.2, "Database", fontsize=8.6, color=SUB, va="baseline")
axT.text(COLX[0] - 0.075, yh + 0.2, f"E {LE}", ha="right", fontsize=8.6, color=SUB, va="baseline")
for x, h in zip(COLX, ["1e-3", "1e-5"] * 2):
    axT.text(x, yh + 0.2, h, ha="center", fontsize=8.6, color=SUB, va="baseline")
yr0, step = yh + 0.29, 0.335
axT.plot([0, 1], [yr0, yr0], color=EDGE, lw=0.8)
for i, (lab, d, f) in enumerate(ROWS):
    y = yr0 + step * (i + 0.5)
    axT.text(0.0, y, lab, ha="left", va="center", fontsize=9.2, color=INK)
    for x, v in zip(COLX, [*d, *f]):
        axT.text(x, y, "\u2013" if v is None else f"{v}", ha="center", va="center", fontsize=11,
                 fontweight="normal" if v is None else "bold", color=SUB if v is None else INK)
    if i < len(ROWS) - 1:
        axT.plot([0, 1], [yr0 + step * (i + 1)] * 2, color=RULE, lw=0.7)

fig.savefig(ARGS.out, dpi=300, facecolor="white")
fig.savefig(os.path.splitext(ARGS.out)[0] + ".pdf", facecolor="white", metadata={"CreationDate": None})
print("saved", os.path.basename(ARGS.out))
