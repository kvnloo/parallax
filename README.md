# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v0.10.2-green.svg)](https://github.com/openevidence/parallax/releases/tag/v0.10.2)
[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper_PDF-v0.2.0_preprint-b31b1b.svg)](https://github.com/openevidence/parallax/blob/main/paper/PARALLAX.pdf)

**PARALLAX** is a **zero-tuning-knob** (no dataset-specific tuning or sensitivity tiers) three-phase structural–evolutionary sequence aligner supporting **`blastx`** (DNA/RNA → protein), **`blastp`** (protein → protein), **`tblastn`** (protein → DNA/RNA), and **`tblastx`** (DNA/RNA → DNA/RNA). It writes standard 12-column BLAST tabular (`outfmt 6`) or extended output from a single unified configuration.

PARALLAX pairs block-sharded memory-mapped indexing (5 B/res hot store, zero persistent seed tables) with transient parallel C++ seeding and Bayesian soft-3Di structural alignment.

It adds native frameshift and stop-codon dynamic programming with cross-window chaining, 18 NCBI genetic codes, dedicated `blastx` and stride-1 `blastp` E-value calibration, and continuous compositional adjustment.

https://github.com/user-attachments/assets/7d64a236-d0f8-4a0d-b248-22f9737d34d3

*PARALLAX v0.1.0 — Two atoms of iron (4:17 explainer; [full 1080p60 master MP4](https://github.com/openevidence/parallax/releases/download/v0.5.0/PARALLAX_explainer_1080p60.mp4)).*

```bash
pip install parallax-align
```

---


## Fixed in 0.10.2 (root-cause patch over 0.10.1)

- **Target-order & multi-block invariance:** Global hash-first canonical sorting and zero-RNG float64 PQ yield 0 flips and 0 drifted scores across 1-block (12/12 files identical), 4-block (39/39 files; 107,785 `blastx` and 27,362 `blastp` pairs at E ≤ 10), `encode_chunk` 512 vs 8,192, and a 265M AA 2-block reversed Swiss-Prot decoy database (21/21 files identical; 0 flips vs 251/214 in 0.10.1).
- **CPU-vs-CUDA float32 parity:** CUDA DP kernels compute exact float32, and AVX2/AVX-512 `int16` builds rescore candidates and Layer-3 reverse alignments in float32. On 200 *Sulfolobus* queries vs 558k Swiss-Prot (E ≤ 1e-5), flips drop from 62 to 0 with 0.0 bits max delta on both portable and AVX2 native builds.
- **Bundled CUDA wheel:** Linux x86_64 wheels bundle a multi-arch static-cudart CUDA library (`sm_75`–`sm_90` + PTX) plus one-time `nvcc` JIT fallback. All 2,317 *Sulfolobus* queries vs 558k Swiss-Prot finish in 43.4 s in-house (53.3 q/s; 0.10.1 stock wheel timed out at 1,509.6 s); in matched 3-repeat 32-thread pack CLI runs on the same host, the 0.10.2 wheel takes 61.3 s vs. 57.4 s for 0.10.1 `build-native` (+6.8%).
- **Bidirectional & role-swap calibration (conservative E-values):** `calibrate_alp` fits all-pairs unfiltered Swiss-Prot via upper-half conditional Gumbel MLE (`alp_dual_v102.json`, auto-upgrading 0.10.1 caches). CATH40 role-swap FPs at E ≤ 0.1 drop 194 → 30 (`blastp`, 1/1 at 1e-3/1e-5) and 145 → 44 (`blastx`, 2/1); forward nulls drop to 29/2,000 (`blastp`) and 52/2,000 (`blastx`).
- **Conservative E-value behavior at fixed cutoffs:** Standard forward reversed and shuffled nulls now fire at 0.07–0.24× of the nominal rate (0.27× on CATH40 `blastx` reversed null) (0 of 11 standard nulls sit inside 0.5–2.0×) and role-swapped nulls up to 0.61×. A fixed threshold such as E ≤ 1e-3 therefore behaves stricter than nominal, trading small fixed-cutoff recall losses on short reads, frameshifts, and CDS discovery for zero decoys across all five CATH40 tasks.

## Benchmarks at a Glance

![PARALLAX v0.10.2 Master Benchmarks](figures/fig_master_benchmarks_v0102.png)

PARALLAX v0.10.2 ran on 1× NVIDIA H100 80GB GPU + 32 CPU threads (AMD EPYC Zen 3, AVX2) using its single unified default.

**DIAMOND 2.2.9**, **MMseqs2 15-6f452**, and **NCBI BLAST+ 2.17.0** ran on 32 CPU threads; **Foldseek-ProstT5** (`blastp` only) ran on 1× H100 GPU and 32 CPU threads. Every value comes from the [benchmark results JSON](benchmarks/scorecard.json).

| Benchmark | DIAMOND `--ultra` (32 CPU threads) | DIAMOND `--ultra -F 15` (32 CPU threads) | MMseqs2 `-s 7.5` (32 CPU threads) | NCBI `blastx` (32 CPU threads) | **PARALLAX v0.10.2** (1× H100 GPU + 32 CPU threads) |
|---|---:|---:|---:|---:|---:|
| **Held-Out SCOPe40 `blastx` (251 folds): Fam / SF / Fold** | 0.407 / 0.204 / 0.0003 | 0.432 / 0.220 / 0.0006 | 0.365 / 0.176 / 0.0005 | 0.408 / 0.202 / 0.0006 | **0.736 / 0.517 / 0.0413** |
| **Held-Out SCOPe40 `blastp` (251 folds): Fam / SF / Fold (Time)** | 0.405 / 0.201 / 0.0003 (3.49 s) | — | 0.381 / 0.182 / 0.0006 (1.54 s) | — | **0.764 / 0.544 / 0.0509 (1.35 s)** *(Foldseek-ProstT5: 0.856 / 0.672 / 0.091, 30/3 decoys, ~11 s on 1× H100 GPU; 458 s on 32 CPU threads)* |
| **Short Reads 150 bp Top-1 SF (Dev / Blind-1)** | 0.569 / 0.577 | 0.575 / 0.580 | 0.549 / 0.597 | 0.581 / 0.620 | **0.643 / 0.689** (F1@1e-3 0.614 / 0.643 at **100.0% precision**) |
| **Long Frameshifts 2% indel (Dev / Blind-1): Non-Self SF · Cov** | 0.385 / 0.420 · 0.657 / 0.651 | 0.593 / 0.602 · 0.994 / 0.993 | 0.398 / 0.408 · 0.881 / 0.875 | 0.430 / 0.455 · 0.833 / 0.846 | **0.655 / 0.652** · **0.997 / 0.997** (**0.00% FP**) |
| **Viral Fossils (Dev / Blind-2 Chr III): AUPRC · FP/Mb · Cov** | 0.943 / 0.760 · 0.00 · 0.591 / 0.550 | 1.000 / 0.880 · 0.00 · 0.968 / 0.818 | 0.844 / 0.799 · 0.00 · 0.601 / 0.599 | 0.973 / 0.880 · 0.00 · 0.622 / 0.607 | **1.0000 / 0.9819 · 0.000 · 0.986 / 0.977** |
| **5,000-Query Adversarial Null (E ≤ 1e-1 / 1e-3 / 1e-5)** | 0.72% / 0.00% / 0.00% | 3.06% / 0.00% / 0.00% | 1.48% / 0.00% / 0.00% | 2.22% / 0.00% / 0.00% | 0.46% / 0.00% / 0.00% *(nom. 9.52%)* |
| **571k Swiss-Prot (570,865 targets, 10,000q) Speed · Index Disk** | 203.6 q/s · — | 124.0 q/s · — | 232.9 q/s · — | 21.4 q/s *(500q)* · — | 209.3 q/s · **1.085 GB** |
| **Real Genes: Blind-3 *S. pombe* / Blind-4 Viral (Disc@1e-5 · Qcov)** | 0.608 · 0.727 / 0.802 · 0.825 | 0.630 · 0.762 / 0.806 · 0.835 | 0.600 · 0.750 / 0.806 · 0.828 | — / — | 0.611 · **0.777** / 0.802 · **0.843** (#1 coverage on both) |

---

## What's New in v0.10.0

- **3.0× Faster End-to-End on Swiss-Prot:** Throughput rises from 73.8 to 222.6 q/s (135.5 → 44.9 s on 1× H100 GPU + 32 CPU threads). Gains span E-value + CUDA traceback (60.6 → 6.8 s, 8.9×), prefilter (40.0 → 15.2 s, 2.6×), and DP (21.8 → 9.2 s, 2.4×), with identical kernel parity vs C++ up to 35,213-AA titin (0/48 traceback diffs).
- **Homolog-Free E-Value Calibration:** Fits evolutionary parameters on reversed queries and joint parameters on a disjoint, freshly encoded reversed-target split using untrimmed Gumbel Q50/Q90 statistics and debiased Bartlett autocorrelation. Reversed Swiss-Prot E ≤ 0.1 ratios move from 0.02–0.11× to 0.51× / 0.55× / 0.58× (150 / 500 / 1,000 bp) and 0.68× (`blastp`).
- **Pinsker-Scaled Hard-3Di Prefilter:** Weights hard-argmax prefilter residues by 0.58 × sqrt(q_conf) while keeping constant 0.58 in Bayesian soft-3Di DP, recovering frameshifted candidates evicted in v0.9.0 with negligible overhead.
- **Dual-Channel Gaps & Per-Target Area:** Pairs joint penalties 2.4 / 0.35 / 2.4 with evolutionary 3.8 / 0.55 / 3.8 and per-target Bonferroni edge-corrected search areas (also used in `tblastn`/`tblastx`). Dev 0.5% / 2.0% / 5.0% indel non-self SF reaches 0.752 / 0.660 / 0.442, and Blind-1 2.0% reaches 0.662 (all 0.00% FP).
- **Stronger Intact-Protein Retrieval:** Enables the existing PQ-60 dense prefilter by default in `blastp` (keeping `blastx` sparse-only). Blind-1 `blastp` SF rises from 0.485 to 0.543 (+5.8 pp; Fold +74%) in 1.82 s on 1× H100 GPU with 2/0 decoys.
- **Zero-Rebuild Indexes & Bundled Calibration:** Existing v0.8.0/v0.9.0 `.pxdb` indexes and `esm3di.pt` weights load unchanged. Native ABI advances to 11 (`scoring_version = 10`); `alp_dual_v102.json` is bundled and auto-staged into the default cache with no re-download.

---

## Installation & Quick Start

Precompiled binary wheels on PyPI ship a portable multi-core C++ shared library (`libparallax_fast.so` on Linux x86_64/aarch64 via OpenMP; `libparallax_fast.dylib` on macOS arm64/x86_64 via C++17 `std::thread` with zero `libomp` conflict against PyTorch).

```bash
pip install parallax-align

# Optional: compile host AVX-512 or custom CUDA arch locally (Linux x86_64 wheels now bundle portable C++ and multi-arch CUDA kernels):
parallax build-native --cuda-arch auto
```

Pretrained MIT-licensed weights (~125 MB, including bundled `esm_config.json` and dual `blastx`/`blastp` `alp_dual.json`) download once with SHA-256 verification and load **100% offline**.

When using the default cache (`model_dir=None`), PARALLAX auto-stages the bundled v0.10.2 `alp_dual_v102.json` without re-downloading weights. For explicit custom `--model-dir` folders holding an older `alp_dual.json`, run `parallax.calibrate_alp(..., save_to_model_dir=True)`.

### Command-Line Interface

```bash
# 1. Build a block-sharded mmap protein database (.pxdb, 5 B/res + 60 B/target PQ-60)
parallax makedb -i targets.faa -d targets.pxdb [--block-aa 250000000] [--resume] [--threads 16]

# 2. Translated DNA/RNA -> protein search (blastx; supports FASTA/FASTQ/.gz/'-' stdin/stdout)
parallax blastx -d targets.pxdb -q reads.fastq.gz -o hits.tsv.gz \
    [--genetic-code 1] [--max-hsps 1] [--outfmt "qseqid sseqid pident length evalue bitscore qcovhsp frames"]

# 3. Protein -> protein remote homology search (native stride-1 blastp)
parallax blastp -d targets.pxdb -q query_proteins.faa -o hits_blastp.tsv

# 4. Protein -> DNA/RNA search (tblastn; multi-copy HSP retention + optional --query-db)
parallax tblastn -q query_proteins.faa -s contigs.fna -o hits_tblastn.tsv [--genetic-code 1]

# 5. Symmetric DNA/RNA -> DNA/RNA search (tblastx; bidirectional frameshifts + optional --subject-db)
parallax tblastx -q query_contigs.fna -s subject_contigs.fna -o hits_tblastx.tsv [--genetic-code 1]
```

### Python API

```python
import parallax

# Index protein targets once (block-sharded mmap v2)
idx = parallax.index("targets.faa", "targets.pxdb")

# Search returns all hit lines by default (pass return_hits=False for O(1)-RAM streaming runs)
hits = parallax.search("reads.fna", idx, out_tsv="hits.tsv", genetic_code=1)
hits_p = parallax.blastp("proteins.faa", idx, out_tsv="hits_p.tsv")
hits_tn = parallax.tblastn("proteins.faa", "contigs.fna", out_tsv="hits_tn.tsv")
hits_tx = parallax.tblastx("queries.fna", "subjects.fna", out_tsv="hits_tx.tsv")
```

---

## Method Overview

1. **Single-Pass Structural–Evolutionary Encoding (`esm3di.py`):** A distilled 35M-parameter ESM-2 backbone (MIT weights, offline `EsmConfig`) predicts per-residue 20-state 3Di posteriors, Bayesian-marginalized 3Di log-odds profiles (`int8`, 1/16 nat), and evolutionary PSSM residuals (`0.5 * p_BLOSUM62 + 0.5 * p_ESM`) quantized into 2 B/res RVQ-4×16 codes. Unused PSSM heads are skipped during search.
2. **Block-Sharded `mmap` v2 Index (`engine.py`, `quantize.py`):** Each block (default 250M AA) stores 5 B/res hot DP arrays (`t_aa`, `t_3di`, `t_rvq`, `t_bias`) plus optional 60 B/target PQ-60 embeddings, with zero persistent CSR storage on disk.
3. **Transient DB-Scaled Seeding (`prefilter.py`, `fsw3_dual_cuda.cu`, `parallax_fast.cpp`):** Builds 4 spaced M11 + 2 3Di CSR tables transiently in parallel C++ with `uint32` positions under `n_aa / |Sigma|^w <= 256`. Hard-3Di prefiltering weights query residues by 0.58 × sqrt(q_conf) and runs the same 2-pass prefilter accumulator on GPU CUDA (packed `uint32` targets, L2-resident multi-CTA batching), C++, and Numba.
4. **Native Frameshift DP & Chaining (`dp.py`, `engine.py`):** Runs dual-channel Gotoh Smith-Waterman in `q_stride = 3` (`blastx`) or `q_stride = 1` (`blastp`) with constant 0.58 structural weight, Bayesian soft-3Di profiles, and separate `(go, ge, fs)` for evolutionary 3.8 / 0.55 / 3.8 and joint 2.4 / 0.35 / 2.4 channels. Saturated pairs rescore in exact `float32`; collinear hits chain via batched Griewank-checkpointed traceback.
5. **Continuous 3-Layer Statistical Calibration (`evalue.py`):** Combines smooth per-target Bonferroni edge correction `N_db * L_eff(Q) * L_eff(T_i)`, variance-debiased per-window Bartlett autocorrelation `tau_LR`, ungated Yu–Altschul and top-1-3Di Product-MGF compositional adjustment, and reflected-window reverse-target null subtraction in a monotone two-stage cascade.

<details>
<summary>Fixed Algorithmic Constants Audit</summary>

PARALLAX requires zero dataset-specific tuning knobs, while retaining the following fixed dimensionless constants:

| Component | Constant(s) | Value | Justification |
|---|---|---|---|
| **Evolutionary Scoring** | `go`, `ge`, `fs`, `stop_pen`, `blastp fs/stop` | 3.8, 0.55, 3.8, -1.8, 500 / -500 | Standard log-odds penalties; `fs` matches `go` for frameshift robustness |
| **Joint Scoring** | `go_j`, `ge_j`, `fs_j`, `w_3di_max` | 2.4, 0.35, 2.4, 0.58 | Lower joint penalties matching soft-3Di's ~0.63× smaller dynamic range vs evolutionary channel (empirically selected on Dev) |
| **Prefilter Weight** | `q_alpha_pref` | 0.58 × sqrt(q_conf) | Pinsker scaling of `q_conf = 1 - H(p3)/ln 20` for hard-argmax prefilter only |
| **Soft-3Di Profile** | `PROF_3DI_SCALE` | 16.0 (1/16 nat) | Exact power-of-2 `int8` scale covering [-7.94, +7.94] nats with zero clipping |
| **3Di Comp-Bias** | `scale`, `half_win`, `global_bg` | 0.95, 20, -0.60 | Local query/target 3Di background subtraction along each reading frame |
| **Windowing** | `WINDOW_SIZE_NT`, `WINDOW_STEP_NT` | 1050 nt, 525 nt | Uniform tiling matching the transformer context window |
| **Block Indexing** | `DEFAULT_BLOCK_AA_LIMIT`, `PQ_M`, `PQ_K` | 250M AA, 60, 256 | Bounds block hot DP store to ~1.25 GB; PQ-60 is on by default in `blastp` only |
| **Seed Load Law** | `_TARGET_SEED_BUCKET_LOAD`, `max_df` | 256, clip(n_aa // 40000, 4096, 2M) | Uniform `n_aa / \|Sigma\|^w <= 256` rule across M11 and 3Di; dead buckets skipped in Pass 0 |
| **Prefilter** | `SPARSE_TOP_K`, `DENSE_TOP_K`, `min_u`, `xdrop`, `b1_min`, `b2_blend`, `ext_thr` | 128, 48, 4.2, 5.5, 2.8, 0.65·b2²/(b2+2.8), min(evalue, 1e-3) | Order-independent 2-pass sparse retrieval with one-shot extension; frame-aware `diag_nt` in `blastx` |
| **Chaining & Modes** | `max_span_nt`, `max_q_gap_nt`, `min_t_gap_aa`, `max_diag_diff_aa`, `overlap`, `tblast*` | 15000, 360, -60, 120, 0.50, 1.1 / 1.2 / 5000 | Collinear multi-window chaining, non-overlapping multi-HSP dedup, and `tblastn`/`tblastx` bounds |
| **FP32 Rescore** | AVX2 / AVX-512 `int16` rescore envelope | `lam * L / 64` | Empirical `int16` quantization envelope (3.6× safety margin over measured drift); GPU DP & portable CPU run native `float32` |
| **Calibration** | `H_B62`, `pseudocounts`, `ya_floor`, `lam_floor`, `lam_rev_floor`, `jnt_floor`, `tau_weights` | 0.3863, 10.0, 0.05, 0.08, 0.10, 0.30, 2.05 / 2.5 / 14.0 | Analytical entropy (`H_joint` from empirical `bg3`); exact upper-half (`U >= Q50`) conditional Gumbel MLE on all-pairs unfiltered Swiss-Prot |
| **GPU Runtime** | `s_win`, CTA-1024 threshold, `max_fin`, VRAM margins (DP / CSR) | clamp(L2 // (6×N×12), 1, 64), Lt > 4,096, 65,536, +2 GiB / +3 GiB | Hardware occupancy, finalist-overflow, and OOM guards; C++ MGF exp-factor crossover at nv = 84 |

</details>

---

## Benchmarks

Every number below is read directly from the [benchmark results JSON](benchmarks/scorecard.json). Hardware tags are stated per column: PARALLAX v0.10.2 ran on 1× NVIDIA H100 80GB GPU + 32 CPU threads (AMD EPYC Zen 3, AVX2); DIAMOND, MMseqs2, and NCBI BLAST+ ran on 32 CPU threads; Foldseek-ProstT5 is reported for both 1× H100 GPU and 32 CPU threads.


### Independent Open Benchmark (v0.10.2, Frozen Eval Pack)

On the 9 frozen open-tier datasets (`parallax-align==0.10.2` bundled-CUDA wheel, `--threads 16`; incumbents on 32 CPU threads or 1× H100 GPU; tie tolerance 0.005):

| Comparison | N | W / T / L | PARALLAX 0.10.2 | Incumbent | Mean Delta |
|---|---:|---:|---:|---:|---:|
| CATH40 (5 tasks) SF AUC1 vs. DIAMOND `--ultra` | 5 | 5/0/0 | 0.2471 | 0.1473 | +0.0998 |
| CATH40 (5 tasks) SF AUC1 vs. MMseqs2 `-s 7.5` | 5 | 5/0/0 | 0.2471 | 0.1349 | +0.1122 |
| CATH40 (5 tasks) SF AUC1 vs. NCBI BLAST+ | 5 | 5/0/0 | 0.2471 | 0.1459 | +0.1012 |
| CATH40 (4 `blastx` tasks) SF AUC1 vs. DIAMOND `--ultra -F 15` | 4 | 4/0/0 | 0.2119 | 0.1464 | +0.0655 |
| CATH40 (4 `blastx` tasks) F1@1e-3 vs. DIAMOND `--ultra -F 15` | 4 | 2/1/1 | 0.7107 | 0.6992 | +0.0116 |
| CATH40 `blastp` SF AUC1 vs. Foldseek-ProstT5 GPU | 1 | 0/0/1 | 0.3881 | 0.5313 | -0.1432 |
| Real unseen CDS (4 tasks, 558k Swiss-Prot) Disc@1e-5 vs. DIAMOND `-F 15` | 4 | 4/0/0 | 0.5624 | 0.5429 | +0.0195 |
| Real unseen CDS (4 tasks) `mean_qcovhsp` vs. DIAMOND `-F 15` | 4 | 0/3/1 | 0.8711 | 0.8780 | -0.0068 |
| Real unseen CDS (4 tasks) Wall time vs. MMseqs2 `-s 7.5` | 4 | 0/0/4 | 46.7 s | 7.3 s | 5.3–8.0× slower |
| Real unseen CDS (4 tasks) Peak RSS vs. DIAMOND `-F 15` | 4 | 0/0/4 | 11,830 MB | 2,764 MB | 4.2–4.5× higher |

- **Wins:** Ahead on all 5 CATH40 superfamily tasks vs. DIAMOND, MMseqs2, and BLAST+, ahead on all 4 real unseen CDS discovery tasks vs. DIAMOND `-F 15` (0.5624 vs. 0.5429), and ahead of Foldseek-ProstT5 on CATH40 Family AUC1 (0.9928 vs. 0.9245) and decoy specificity (0 decoy queries across all 5 CATH40 tasks [4,500 queries total; 0/1,000 on `cath40_blastp` vs. 86/1,000 for Foldseek] at E ≤ 1e-3). Out-of-box CATH40 wall times drop to 11.1–14.7 s (2.5–8.4× faster than 0.10.1 stock wheel).
- **Sensitivity losses vs. incumbents & 0.10.1:** Behind Foldseek-ProstT5 GPU on `cath40_blastp` SF AUC1 (0.3881 vs. 0.5313). Against 0.10.1 on the pack, 5-task CATH40 SF AUC1 moves 0.2558 → 0.2471 and `cath40_blastp` 0.3980 → 0.3881 (matched rerun 0.4022 → 0.3881; reverting only the calibration restores 0.4022).
- **Cause of the `cath40_blastp` AUC1 drop:** About half of the matched drop is the default `-e 10` output cutoff (294/1,000 queries end before any false positive vs. 34/1,000; at `-e 1000 -k 1000`, 0.10.2 reaches 0.3977 and 0.10.1 0.4047). The remaining 0.0070 persists at wide settings, where stricter E-values also narrow adaptive prefilter expansion (SF prefilter recall 0.332 → 0.311); deterministic PQ (+0.0002) and exact float32 DP do not cause the drop.
- **Fixed-cutoff F1 shifts:** Because 0.10.2 E-values are conservative, fixed-cutoff F1@1e-3 trails DIAMOND `-F 15` on 150 bp `cath40_blastx_150bp` (0.5421 vs. 0.5583) and ties on 300 bp `cath40_blastx_300bp` (0.7988 vs. 0.8028; 0.10.1 led 0.8109); on `cath40_blastp` F1@1e-3 (0.8444), HMMER (0.8540) and BLAST+ (0.8477) edge ahead.
- **Coverage on real CDS:** On real unseen CDS `mean_qcovhsp`, PARALLAX ties DIAMOND `-F 15` on 3 of 4 tasks and trails on `synechocystis_fs5` (0.805 vs. 0.827; 0/3/1 overall).
- **Matched 3-repeat CDS speed (pack CLI):** At 32 threads on the same host, 0.10.2 bundled wheel averages 38.7 s (*Sulfolobus* 61.3 s) vs. 36.4 s (*Sulfolobus* 57.4 s) for 0.10.1 `build-native` (+6.2%), and 39.2 s (*Sulfolobus* 62.7 s) for 0.10.2 `build-native`.
- **16-thread & incumbent CDS speed:** At 16 threads, the 0.10.2 wheel averages 45.6 s (*Sulfolobus* 69.6 s; single pack run 46.7 s mean / 71.4 s *Sulfolobus*) vs. 22.9 / 26.4 s for DIAMOND `--ultra` and 7.3 / 8.9 s for MMseqs2 (0.10.1 stock wheel timed out at 1,509.6 s).
- **Memory vs. incumbents & 0.10.1:** On matched 32-thread CDS runs on the same host, 0.10.2 peak RSS is 11,860 MB vs. 11,903 MB for 0.10.1 (−43 MB; 4.2–4.5× DIAMOND `-F 15` 2,764 MB); against the pack's earlier 0.10.1 baseline runs, CDS mean RSS is 11,358 → 11,830 MB, CATH40 RSS is 3.0–3.1 → 3.4–3.6 GB, and CATH40 peak VRAM rose 9–17% on 4 of 5 tasks (exact float32 CUDA DP).

### 1. Remote Homology Sensitivity (SCOPe40 Dev & Blind-1 Held-Out Folds — Internal Panel)

| Benchmark | Metric | DIAMOND `--ultra` (32 CPU threads) | DIAMOND `--ultra -F 15` (32 CPU threads) | MMseqs2 `-s 7.5` (32 CPU threads) | NCBI `blastx` (32 CPU threads) | Foldseek-ProstT5 (1× H100 GPU / 32 CPU threads) | **PARALLAX v0.10.2** (1× H100 GPU + 32 CPU threads) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Dev SCOPe40 `blastx`** (2,000q → 23,352t incl. decoys) | Fam / SF / Fold / Twi | 0.404 / 0.195 / 0.0003 / 0.128 | 0.420 / 0.205 / 0.0003 / 0.133 | 0.365 / 0.179 / 0.0007 / 0.118 | 0.387 / 0.193 / 0.0005 / 0.126 | — | **0.660 / 0.426 / 0.0285 / 0.283** (212.8 q/s) |
| **Dev SCOPe40 Decoys** | Queries @ 1e-3 / 1e-5 / 1e-10 | 3 / 0 / 0 | 7 / 1 / 0 | 2 / 0 / 0 | 3 / 0 / 0 | — | **2 / 0 / 0** |
| **Blind-1 `blastx`** (1,000q → 6,658t, 251 folds) | Fam / SF / Fold (Decoys @ 1e-3/1e-5) | 0.407 / 0.204 / 0.0003 (—) | 0.432 / 0.220 / 0.0006 (7 / —) | 0.365 / 0.176 / 0.0005 (—) | 0.408 / 0.202 / 0.0006 (—) | — | **0.736 / 0.517 / 0.0413** (0 / 0) |
| **Blind-1 `blastp`** (1,000q → 6,658t, 251 folds) | Fam / SF / Fold (Time · Decoys) | 0.405 / 0.201 / 0.0003 (3.49 s · 2/1) | — | 0.381 / 0.182 / 0.0006 (1.54 s · 0/0) | — | 0.856 / 0.672 / 0.091 (~11 s GPU [8.6 s encode]; 458 s CPU · 30/3) | **0.764 / 0.544 / 0.0509** (1.35 s · 1/0) |

*v0.9.0 Dev SCOPe40 ablations (see JSON for full record):* Evolutionary-only 0.368 / 0.180 (1 decoy); default sparse CSR + soft-3Di 0.633 / 0.401 (1 decoy); without Layer-3 reverse-target null 0.636 / 0.404 (28 decoys).

### 2. Short Reads, Long Noisy Frameshifts, Viral Fossils & Null Calibration

| Benchmark | Metric | DIAMOND `--ultra` (32 CPU threads) | DIAMOND `--ultra -F 15` (32 CPU threads) | MMseqs2 `-s 7.5` (32 CPU threads) | NCBI `blastx` (32 CPU threads) | **PARALLAX v0.10.2** (1× H100 GPU + 32 CPU threads) |
|---|---|---:|---:|---:|---:|---:|
| **Dev 150 bp** | Top-1 SF / F1@1e-3 (Prec) | 0.569 / 0.589 (99.8%) | 0.575 / 0.595 (99.8%) | 0.549 / 0.581 (99.7%) | 0.581 / 0.573 (99.8%) | **0.643 / 0.614** (100.0%) |
| **Dev 300 bp** | Top-1 SF / F1@1e-3 (Prec) | 0.768 / 0.829 (99.9%) | 0.790 / 0.838 (99.9%) | 0.752 / 0.809 (99.9%) | 0.762 / 0.817 (99.7%) | **0.841 / 0.839** (99.9%) |
| **Blind-1 150 bp** | Top-1 SF / F1@1e-3 (Prec) | 0.577 / 0.639 (99.8%) | 0.580 / 0.650 (99.8%) | 0.597 / 0.629 (99.8%) | 0.620 / 0.652 (99.8%) | **0.689** / 0.643 (100.0%) |
| **Dev Long 0.5% indel** | Non-Self SF · Cov · FP | 0.633 · 0.737 · 0.00% | 0.725 · 0.998 · 0.00% | 0.592 · 0.823 · 0.00% | 0.653 · 0.792 · 0.00% | **0.738 · 0.999 · 0.00%** |
| **Dev Long 2.0% indel** | Non-Self SF · Cov · FP | 0.385 · 0.657 · 0.33% | 0.593 · 0.994 · 0.33% | 0.398 · 0.881 · 0.00% | 0.430 · 0.833 · 0.00% | **0.655 · 0.997 · 0.00%** |
| **Dev Long 5.0% indel** | Non-Self SF · Cov · FP | 0.108 · 0.547 · 0.00% | 0.352 · 0.985 · 0.00% | 0.147 · 0.909 · 0.00% | 0.170 · 0.868 · 0.00% | **0.432 · 0.991 · 0.00%** |
| **Blind-1 Long 2.0% indel** | Non-Self SF · Cov · FP | 0.420 · 0.651 · 0.00% | 0.602 · 0.993 · 0.00% | 0.408 · 0.875 · 0.00% | 0.455 · 0.846 · 0.00% | **0.652 · 0.997 · 0.00%** |
| **Dev Viral Fossils (EVEs)** | AUPRC · Rec@1e-5 · FP/Mb · Cov | 0.9434 · 0.733 · 0.00 · 0.591 | 0.9998 · 0.987 · 0.00 · 0.968 | 0.8438 · 0.680 · 0.00 · 0.601 | 0.9729 · 0.827 · 0.00 · 0.622 | **1.0000 · 1.000 · 0.000 · 0.986** |
| **Blind-2 Chr III EVEs** | AUPRC · Rec@1e-5 · FP/Mb · Cov | 0.7600 · 0.720 · 0.00 · 0.550 | 0.8800 · 0.840 · 0.00 · 0.818 | 0.7987 · 0.720 · 0.00 · 0.599 | 0.8800 · 0.760 · 0.00 · 0.607 | **0.9819** · 0.840 · 0.000 · **0.977** |
| **5,000q Adversarial Null** | FP @ 1e-1 / 1e-3 / 1e-5 | 0.72% / 0.00% / 0.00% | 3.06% / 0.00% / 0.00% | 1.48% / 0.00% / 0.00% | 2.22% / 0.00% / 0.00% | 0.46% / 0.00% / 0.00% |

### 3. Proteome-Scale (570,865-Protein Swiss-Prot) & Real Biological Queries

Timings below compare **PARALLAX v0.10.2** on 1× NVIDIA H100 80GB GPU + 32 CPU threads (AMD EPYC Zen 3, AVX2) against CPU incumbents on 32 CPU threads.

| Tool (Hardware) | Index Disk | Index Build | 10,000q Throughput | Blind-3 *S. pombe* (1,000 genes) Disc@1e-5 · Qcov · Time | Blind-4 Viral (500 genomes) Disc@1e-5 · Qcov · Time |
|---|---:|---:|---:|---:|---:|
| **DIAMOND `--fast`** (32 CPU threads) | — | — | 6,473 q/s | — | — |
| **DIAMOND `--ultra`** (32 CPU threads) | — | — | 203.6 q/s | 0.608 · 0.727 · 31.1 s | 0.802 · 0.825 · 25.8 s |
| **DIAMOND `--ultra -F 15`** (32 CPU threads) | — | — | 124.0 q/s | 0.630 · 0.762 · 71.0 s | 0.806 · 0.835 · 55.1 s |
| **MMseqs2 `-s 7.5`** (32 CPU threads) | — | — | 232.9 q/s | 0.600 · 0.750 · 15.3 s | 0.806 · 0.828 · 10.5 s |
| **NCBI `blastx`** (32 CPU threads) | — | — | 21.4 q/s *(500q)* | — | — |
| **PARALLAX v0.10.2** (1× H100 GPU + 32 CPU threads) | **1.085 GB** | 475.6 s *(resumable)* | 209.3 q/s (47.8 s) | 0.611 · **0.777** · 20.2 s | 0.802 · **0.843** · 10.0 s |


**Largest verified database (scale & nulls):** 717,081 reversed Swiss-Prot decoy sequences (265.0M AA, 2 blocks at the default 250M AA limit). Index build took 612.6 s (0.10.1: 487.7 s; 1.38 GB disk, 10.42 GB peak RSS); 1,000-query searches took 16.9 s (`blastp`) and 21.2 s (`blastx`) at 12.67 GB peak RSS (0 shuffle/batch flips, 0 role-swap FPs at E ≤ 1e-3, 0 structureless FPs at E ≤ 1e-3).

---

## Known Limitations & Honest Tradeoffs

- **Intact-Protein Ceiling vs Foldseek-ProstT5:** The `blastp` superfamily gap (0.544 vs 0.672) reflects the frozen 35M ESM-2 encoder (52.0% 3Di agreement with ProstT5, traded for 9.9× faster GPU encoding).
- **Conservative E-Values:** E-values are now conservative: standard forward nulls give 0.07–0.24× of the nominal false-positive rate (0.27× on CATH40 `blastx` reversed null) (0 of 11 standard nulls inside 0.5–2.0× at E ≤ 0.1; 5,000q null at 0.46%, 0 at 1e-3) and role-swapped nulls up to 0.61×. A fixed E ≤ 1e-3 cutoff behaves like a stricter cutoff, reducing fixed-cutoff F1/recall on short reads, frameshifts, and CATH40 300 bp / `blastp` F1@1e-3. Human intergenic DNA vs 5k CATH40 still has 20/1,000 hits at E ≤ 1e-3 (0.10.1: 21).
- **Sensitivity Tradeoffs:** Stricter E-values lower Dev SCOPe40 SF (0.430 → 0.426, decoys 1 → 2), short-read F1@1e-3 (Dev 150/300 bp 0.614/0.839, Blind-1 150 bp 0.643), long-read recall (0.738/0.655/0.432; Blind-1 0.652), Blind-2 recall@1e-5 (0.840), and Blind-3 discovery (0.611).
- **Throughput & Memory:** Exact float32 CUDA DP and float64 PQ slow 10,000q Swiss-Prot (224 → 209.3 q/s; Blind-3 18.9 → 20.2 s; Blind-4 9.5 → 10.0 s; 571k build 369.5 → 475.6 s), while peak RSS stays lower (13.03 → 13.00 GB) and Dev `blastx`, Blind-1, and CPU-DP *Sulfolobus* run faster.
- **Calibration Selection Scope & Open Constants:** Because calibration alternatives were inspected on Blind-1 and Blind-2 during diagnosis, those two sets are reported as observed benchmark results rather than untouched hold-outs for this patch. Four empirical scoring and chaining constants remain open for derived replacements.

---

## Citation

```bibtex
@software{tarashansky2026parallax,
  author  = {Tarashansky, Alexander},
  title   = {PARALLAX: Zero-Tuning Three-Phase Structural-Evolutionary Sequence Alignment},
  year    = {2026},
  version = {0.10.2},
  url     = {https://github.com/openevidence/parallax},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
