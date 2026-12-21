# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v0.12.0-green.svg)](https://github.com/openevidence/parallax/releases/tag/v0.12.0)
[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper_PDF-v0.2.0_preprint-b31b1b.svg)](https://github.com/openevidence/parallax/blob/main/paper/PARALLAX.pdf)

**PARALLAX** is a **zero-tuning-knob** (no dataset-specific tuning or sensitivity tiers) structural–evolutionary sequence aligner supporting **`blastx`** (DNA/RNA → protein), **`blastp`** (protein → protein), **`tblastn`** (protein → DNA/RNA), and **`tblastx`** (DNA/RNA → DNA/RNA). It outputs standard 12-column BLAST tabular (`outfmt 6`) or extended fields from one unified default.

PARALLAX pairs a frozen **ProstT5-24L** structural–evolutionary encoder (MIT weights, group-32 `int8`, 1.13 GiB) with block-sharded memory-mapped indexing (5 B/res hot store, zero persistent seed tables), GPU-built virtual-paged seeding, and Bayesian soft-3Di frameshift dynamic programming.

https://github.com/user-attachments/assets/7d64a236-d0f8-4a0d-b248-22f9737d34d3

*PARALLAX — Two atoms of iron (4:17 explainer; [full 1080p60 master MP4](https://github.com/openevidence/parallax/releases/download/v0.5.0/PARALLAX_explainer_1080p60.mp4)).*

```bash
pip install parallax-align
```

---

## What's New in v0.12.0

- **Target-Confidence RVQ Shrinkage:** Scales each target residue's RVQ residual toward BLOSUM62 via `min(1, t_conf / c_cal)` using the 3-bit confidence already packed in `t_3di >> 5` (0 extra index bytes).
- **Viral-Fossil Recall Recovery:** Held-out Blind-2 Pure EVE recall at E ≤ 1e-5 rises 0.7600 → **0.8400** (AUPRC 0.8888 → **0.9154**, **0.0000** FP/Mb), and Dev Pure EVE hits **1.0000** recall (AUPRC **0.9979**).
- **Structural & CDS Gains:** CATH40 `blastp` SF AUC1 rises to **0.5512** (+1.99 pp over Foldseek-ProstT5 GPU), all 5 CATH40 tasks and SCOPe40 2.08 (**0.5905**) improve, and 4-task real CDS discovery rises to **0.5908**.
- **18.3% Faster Search & 32.1% Lower VRAM:** Adds a bitwise-verified narrow bfloat16 T5 encoder with fused `rms1024`, direct-device staging, 64-bit worker-interval CUDA traceback, and last-encoder-use eviction. Matched 32-thread CDS mean wall time drops 39.82 → **32.54 s**, host RAM drops to **5,805 MB**, and solo-GPU VRAM drops 15,117 → **10,271 MB** (6.4–12.5 GB across all 4 CDS tasks; `cath40_blastp` **4,781 MB**, -45.6%).
- **Direct `.pxdb` Compatibility:** Reads v0.11.0 / v0.11.1 (`scoring_version = 11`) `.pxdb` indexes with zero rebuild, bumps native ABI 12 → 13, keeps **0 hit flips** across 30,671 CPU-vs-GPU hits, and includes uppercase `.GZ` and empty-index `pq_m_for_dim` fixes (#16).

## Benchmarks at a Glance

![PARALLAX v0.12.0 Master Benchmarks](figures/fig_master_benchmarks_v0120.png)

PARALLAX v0.12.0 ran on 1× NVIDIA H100 80 GB GPU + 32 CPU threads from one unified default. **DIAMOND 2.2.9**, **MMseqs2 15-6f452**, **NCBI BLAST+ 2.17.0**, and **HMMER** ran on 32 CPU threads; **Foldseek-ProstT5** (`blastp` only) ran on 1× H100 GPU. All values come from the [benchmark results JSON](benchmarks/scorecard.json).

### Independent Open Benchmark (9 Datasets + SCOPe40 2.08)

| Benchmark | Metric | Best Incumbent | PARALLAX v0.11.1 | **PARALLAX v0.12.0** | Delta vs. Best Incumbent |
|---|---|---:|---:|---:|---:|
| **SCOPe40 2.08 `blastp`** (1,000q → 22,422t) | SF AUC1 / Decoys 1e-3 / 1e-5 | Foldseek-ProstT5 GPU: 0.5833 / 64 / — | 0.5872 / 3 / 0 | **0.5905 / 3 / 0** | +0.0072 |
| **CATH40 `blastp`** (1,000q → 68,706t) | SF AUC1 / F1@1e-3 / Decoys | Foldseek-ProstT5 GPU: 0.5313 / 0.9221 / 86 | 0.5449 / 0.9128 / 9 | **0.5512 / 0.9145 / 9** | +0.0199 |
| **CATH40 `blastx` Full** (1,000q) | SF AUC1 / F1@1e-3 / Decoys | DIAMOND `-F 15`: 0.2254 / 0.8514 / 11 | 0.5134 / 0.9134 / 8 | **0.5192 / 0.9168 / 8** | +0.2938 |
| **CATH40 `blastx` 300 bp** (1,000q) | SF AUC1 / F1@1e-3 / Decoys | DIAMOND `-F 15`: 0.1802 / 0.8028 / 5 | 0.3617 / 0.8449 / 1 | **0.3660 / 0.8516 / 1** | +0.1858 |
| **CATH40 `blastx` 150 bp** (1,000q) | SF AUC1 / F1@1e-3 / Decoys | DIAMOND `-F 15`: 0.0905 / 0.5583 / 0 | 0.1392 / 0.5833 / 0 | **0.1397 / 0.5823 / 0** | +0.0492 |
| **CATH40 `blastx` ONT 5% fs** (500q) | SF AUC1 / F1@1e-3 / Decoys | DIAMOND `-F 15`: 0.0896 / 0.5841 / 1 | 0.1950 / 0.6999 / 0 | **0.1982 / 0.6999 / 0** | +0.1086 |
| **CATH40 5-Task Mean** | Mean SF AUC1 | Per-task best: 0.2234 *(DIAMOND `--ultra`: 0.1473)* | 0.3509 | **0.3549** | +0.1315 |
| ***Sulfolobus* CDS vs. 558k Swiss-Prot** (2,317q) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.6098 / 0.8844 | 0.6724 / 0.8971 | **0.6754 / 0.8967** | +0.0656 |
| ***Synechocystis* 300 bp vs. 558k** (1,000q) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.5200 / 0.9285 | 0.5460 / 0.9217 | **0.5450 / 0.9223** | +0.0250 |
| ***Synechocystis* 5% fs vs. 558k** (1,000q) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.4810 / 0.8265 | 0.5440 / 0.8058 | **0.5460 / 0.8024** | +0.0650 |
| ***M. pneumoniae* Code 4 vs. 558k** (724q) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.5608 / 0.8724 | 0.5967 / 0.8636 | **0.5967 / 0.8633** | +0.0359 |
| **Real Unseen CDS 4-Task Mean** | Mean Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.5429 / 0.8780 | 0.5898 / 0.8721 | **0.5908 / 0.8712** | +0.0479 |

### Matched 3-Repeat 32-Thread CDS Speed, Host RAM & Solo-GPU VRAM (558k Swiss-Prot)

| Dataset | PARALLAX v0.10.2 | PARALLAX v0.11.1 | **PARALLAX v0.12.0 (Wall / RAM / VRAM)** | Delta vs. v0.11.1 |
|---|---:|---:|---:|---:|
| **Sulfolobus CDS** | 61.27 s / 15,524 MB / 29,633 MB | 64.75 s / 6,465 MB / 15,743 MB | **55.78 s / 6,179 MB / 11,907 MB** | -13.9% wall / -24.4% VRAM |
| **Synechocystis 300 bp** | 22.96 s / 14,241 MB / 10,119 MB | 20.89 s / 5,844 MB / 8,791 MB | **15.40 s / 5,560 MB / 6,361 MB** | -26.3% wall / -27.6% VRAM |
| **Synechocystis 5% fs** | 34.85 s / 14,460 MB / 23,057 MB | 38.24 s / 6,045 MB / 15,877 MB | **31.55 s / 5,760 MB / 10,335 MB** | -17.5% wall / -34.9% VRAM |
| **M. pneumoniae Code 4** | 35.05 s / 14,617 MB / 21,587 MB | 35.40 s / 6,007 MB / 20,055 MB | **27.41 s / 5,721 MB / 12,479 MB** | -22.6% wall / -37.8% VRAM |
| **4-Task Mean** | 38.53 s / 14,710 MB / 21,099 MB | 39.82 s / 6,090 MB / 15,117 MB | **32.54 s / 5,805 MB / 10,271 MB** | **-18.3% wall / -32.1% VRAM** |
| **CATH40 CLI (`blastp`, 1,000q)** | — | 16.62 s / 5,957 MB / 8,789 MB | **11.10 s / 5,691 MB / 4,781 MB** | **-33.2% wall / -45.6% VRAM** |

*Matched 3-repeat medians on one H100 host (`st_dev = 19`, steady-state encoder self-test cache; a one-time cold-cache first run adds ~5.7 s / ~343 MB host RAM, e.g., 21.15 s / 5,903 MB / 6,361 MB VRAM on Synechocystis 300 bp). Separate-host single-run 32-thread CPU references `(ref.)`: DIAMOND `-F 15` 38.90 s / 2.8 GB; MMseqs2 `-s 7.5` 7.3 s / 3.5 GB.*

### Internal Dev & Held-Out Fold Panel (v0.11.1 vs. v0.12.0)

| Benchmark | Metric | Best Incumbent | PARALLAX v0.11.1 | **PARALLAX v0.12.0** |
|---|---|---:|---:|---:|
| **Dev SCOPe40 `blastx`** (2,000q → 23,352t) | Fam / SF / Fold / Decoys 1e-3 | DIAMOND `-F 15`: 0.420 / 0.205 / 0.0003 / 7 | 0.7951 / 0.5769 / 0.0645 / 13 | **0.7983 / 0.5804 / 0.0649 / 13** |
| **Blind-1 `blastx`** (1,000q → 6,658t, 251 folds) | Fam / SF / Fold / Decoys 1e-3 | DIAMOND `-F 15`: 0.432 / 0.220 / 0.0006 / 7 | 0.8406 / 0.6481 / 0.0912 / 0 | **0.8404 / 0.6532 / 0.0940 / 0** |
| **Blind-1 `blastp`** (1,000q → 6,658t, 251 folds) | Fam / SF / Fold / Decoys 1e-3 | Foldseek GPU: 0.856 / 0.672 / 0.091 / 30 | 0.8699 / 0.6873 / 0.1180 / 2 | **0.8706 / 0.6904 / 0.1195 / 2** |
| **Dev 150 bp / 300 bp** | Top-1 SF / F1@1e-3 (150 bp) | DIAMOND `-F 15`: 0.575 / 0.595 | 0.6853 / 0.6465 | **0.6893 / 0.6438** *(300 bp: 0.9043 / 0.8772)* |
| **Blind-1 150 bp** | Top-1 SF / F1@1e-3 / Prec | NCBI `blastx`: 0.620 / 0.652 / 0.998 | 0.7303 / 0.6846 / 1.0000 | **0.7251 / 0.6864 / 1.0000** |
| **Dev Long 0.5% / 2% / 5% indel** | Non-Self SF (per-domain) | DIAMOND `-F 15`: 0.725 / 0.593 / 0.352 | 0.8000 / 0.7017 / 0.4750 | **0.7983 / 0.7050 / 0.4783** |
| **Blind-1 Long 2.0% indel** | Non-Self SF / Cov / FP | DIAMOND `-F 15`: 0.602 / 0.993 / 0.000 | 0.6817 / 0.9967 / 0.0000 | **0.6950 / 0.9967 / 0.0000** |
| **Dev Pure Viral Fossils (EVEs)** | AUPRC / Rec@1e-5 / FP per Mb / Cov | DIAMOND `-F 15`: 0.9998 / 0.987 / 0.000 / 0.968 | 0.9765 / 0.8800 / 0.5614 / 0.9922 | **0.9979 / 1.0000** / 0.7018 / 0.9826 |
| **Blind-2 Chr III Pure EVEs** | AUPRC / Rec@1e-5 / FP per Mb / Cov | DIAMOND `-F 15`: 0.8800 / 0.840 / 0.000 / 0.818 | 0.8888 / 0.7600 / 0.0000 / 0.9844 | **0.9154 / 0.8400 / 0.0000** / 0.9767 |
| **Blind-3 *S. pombe*** (1,000 genes, excl. self) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.630 / 0.762 | 0.6350 / 0.7813 | **0.6380** / 0.7730 *(558k Swiss-Prot)* |
| **Blind-4 Viral Genomes** (500 genomes) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.806 / 0.835 | 0.8080 / 0.8487 | **0.8160** / 0.8376 *(558k Swiss-Prot)* |
| **10,000q Scale Throughput** (558k Swiss-Prot) | Queries / s | MMseqs2 `-s 7.5`: 232.9 | 98.2 *(101.8 s)* | **121.4** *(82.4 s)* |

### Null Calibration & Invariance Summary (v0.12.0)

| Null / Invariance Test | PARALLAX v0.11.1 | **PARALLAX v0.12.0** |
|---|---:|---:|
| **Role-swap cath40 vs rev-sprot 2k blastp** (E ≤ 0.1 / 1e-3 / 1e-5) | 77 / 6 / 2 *(0.81×)* | **96 / 5 / 1** *(1.01×)* |
| **Role-swap cath40 vs rev-sprot 2k blastx** (E ≤ 0.1 / 1e-3 / 1e-5) | 65 / 5 / 1 *(0.68×)* | **89 / 4 / 0** *(0.94×)* |
| **Forward rev-sprot 2k vs cath34k blastp** (E ≤ 0.1 / 1e-3 / 1e-5) | 49 / 1 / 0 *(0.26×)* | **43 / 1 / 0** *(0.23×)* |
| **Forward rev-sprot 2k vs cath34k blastx** (E ≤ 0.1 / 1e-3 / 1e-5) | 52 / 1 / 0 *(0.27×)* | **58 / 2 / 0** *(0.30×)* |
| **Structureless dinuc 2k 5k / 558k / 558k x 2 blocks** (E ≤ 1e-3) | 0 / 0 / 0 *(15 / 8 / 3 @ 0.1)* | **0 / 0 / 0** *(18 / 8 / 3 @ 0.1)* |
| **Structureless lowcomp 1k 5k / 558k / 558k x 2 blocks** (E ≤ 0.1) | 0 / 0 / 0 | **0 / 0 / 0** |
| **5,000q Adversarial Null vs. Dev 11,676t** (E ≤ 0.1 / 1e-3 / 1e-5) | 34 / 0 / 0 *(0.68%)* | **38 / 1 / 0** *(0.76%)* |
| **10 Matched Standard Nulls vs. Dev 11,676t** (E ≤ 0.1 min / max / 1e-5) | 8 / 35 / 0 *(0.08–0.37×)* | **10 / 32 / 0** *(0.11–0.34×)* |
| **Human Intergenic DNA vs. 5k CATH40** (E ≤ 1e-3 / 1e-5) | 26 / 15 | 30 / 16 |
| **Target-shuffle / Query-shuffle / RevComp / CPU-CUDA DP** (flips) | 0 / 0 / 0 / 0 | **0 / 0 / 0 / 0** |

---

## Installation & Quick Start

Precompiled wheels on PyPI ship portable multi-core C++ (`libparallax_fast.so` on Linux via OpenMP; `libparallax_fast.dylib` on macOS via C++17 `std::thread`), `libparallax_arrays.so`, plus multi-arch static-cudart CUDA kernels (`sm_75`–`sm_90`) on Linux `x86_64`.

```bash
pip install parallax-align

# Optional: compile host AVX-512 or custom CUDA arch locally
parallax build-native --cuda-arch auto
```

Pretrained MIT-licensed ProstT5-24L weights (1.13 GiB compressed archive, `int8` group-32) download once with SHA-256 verification and run **100% offline** thereafter. Default caches auto-stage the bundled `alp_dual_v12.json` calibration automatically.

### Command-Line Interface

```bash
# 1. Build a block-sharded mmap protein database (.pxdb, 5 B/res + 64 B/target PQ-64)
parallax makedb -i targets.faa -d targets.pxdb [--block-aa 250000000] [--resume] [--threads 16]

# 2. Translated DNA/RNA -> protein search (blastx; FASTA/FASTQ/.gz/'-' stdin/stdout)
parallax blastx -d targets.pxdb -q reads.fastq.gz -o hits.tsv.gz [--genetic-code 1] [--max-hsps 1] [--outfmt "qseqid sseqid pident length evalue bitscore qcovhsp frames"]

# 3. Protein -> protein remote homology search (native stride-1 blastp)
parallax blastp -d targets.pxdb -q query_proteins.faa -o hits_blastp.tsv

# 4. Protein -> DNA/RNA (tblastn) and DNA/RNA -> DNA/RNA (tblastx)
parallax tblastn -q query_proteins.faa -s contigs.fna -o hits_tblastn.tsv [--genetic-code 1]
parallax tblastx -q query_contigs.fna -s subject_contigs.fna -o hits_tblastx.tsv [--genetic-code 1]
```

### Python API

```python
import parallax

idx = parallax.index("targets.faa", "targets.pxdb")
hits = parallax.search("reads.fna", idx, out_tsv="hits.tsv", genetic_code=1)
hits_p = parallax.blastp("proteins.faa", idx, out_tsv="hits_p.tsv")
hits_tn = parallax.tblastn("proteins.faa", "contigs.fna", out_tsv="hits_tn.tsv")
hits_tx = parallax.tblastx("queries.fna", "subjects.fna", out_tsv="hits_tx.tsv")
```

---

## Method Overview

1. **Structural–Evolutionary Encoding (`esm3di.py`, `_relative.py`):** A frozen MIT-licensed ProstT5-24L encoder (group-32 `int8` unpacked directly via `_PackedStage`) runs a capability-guarded, bitwise-verified narrow bfloat16 T5 encoder with fused `rms1024`, predicting 3Di posteriors, soft-3Di profiles (`int8`, 1/16 nat), confidence `1 - H(p3)/ln 20`, and 2 B/res RVQ-4×16 PSSM residuals.
2. **Block-Sharded `mmap` v2 Index (`engine.py`, `quantize.py`):** Each block (default 250M AA) stores 5 B/res hot DP arrays (`t_aa`, `t_3di` with 3-bit target confidence packed into `t_3di >> 5`, `t_rvq`, `t_bias`) plus 64 B/target deterministic zero-RNG PQ-64 embeddings, with zero persistent CSR storage on disk.
3. **Device-Built Virtual-Paged Seeding (`prefilter.py`, `fsw3_dual_cuda.cu`, `parallax_fast.cpp`):** Builds 4 spaced M11 + 2 3Di CSR tables directly on GPU in 1-word virtual pages, ranks candidates via register-resident bitonic top-K selection, and adds fused coalesced PQ-64 dense lookup scaled by `max(SPARSE_TOP_K, max_target_seqs // 2)`.
4. **Confidence-Gated Frameshift DP & Worker-Interval Traceback (`dp.py`, `engine.py`):** Runs exact IEEE-754 `float32` dual-channel Gotoh Smith-Waterman (`-ffp-contract=off` / `--fmad=false`) with target-confidence RVQ shrinkage `min(1, t_conf / c_cal)`, symmetric structural weight `min(1.0, w_3di * sqrt(q_conf * t_conf) / c_cal)`, 64-bit per-worker interval traceback, and last-encoder-use eviction.
5. **Two-Sided 3-Layer Calibration (`evalue.py`):** Combines per-target Bonferroni edge correction, Bartlett AA autocorrelation, two-sided RVQ-aware evolutionary MGF (`G = 44`), factored per-query compositional joint MGF (`_LAM_J_UB = 1.00`, `_LAM_E_UB = 2.41`) with Newey–West Bartlett 3Di autocorrelation, and reflected reverse-target null subtraction.

<details>
<summary>Fixed Algorithmic Constants Audit (4 Open Empirical Constants)</summary>

- **Retired in v0.11.0:** `w_3di_max` (derived from calibration Karlin–Altschul 3Di relative entropy vs. Henikoff ungapped BLOSUM62 entropy 0.48374) and `DENSE_TOP_K` (derived from `max_target_seqs`).
- **v0.12.0 RVQ shrinkage:** `min(1, t_conf / c_cal)` anchors its unit-slope knee at the calibration-derived mean 3Di confidence `c_cal = 0.6901` (`dev_sprot50k.faa`, `n_targets_sample = 2,000`, `seed = 4242`; `w_3di_max = 0.7212`), adding zero extra `.pxdb` bytes and no dataset-specific tuning knob.
- **Verified flat:** `MIN_UNGAPPED_SCORE` (1.0 / 2.0 / 4.0, 0.0000 SF delta) and `max_df` (0.5× / 1× / 2×, ±0.0008 SF).
- **Open empirical constants (4):** `same_gene_span` (15,000 nt), AA Bartlett hinge (2.05 nats), repeat scale/lag (14.0 / 8), and 3Di comp-bias (−0.60 / 0.95 / 20).

</details>

---

## Known Limitations & Honest Tradeoffs

- **Encoder Training Overlap:** ProstT5-24L was pretrained on UniRef50 and AlphaFoldDB (identical to Foldseek-ProstT5), so public structural folds overlap its pretraining distribution. Open CATH40 and SCOPe40 gains over sequence aligners and Foldseek-ProstT5 are observed benchmarks pending independent sealed-tier confirmation.
- **Short-Read & Long-Read Tradeoffs (v0.11.1 → v0.12.0):** Shrinking low-confidence RVQ residuals slightly reduces CATH40 150 bp F1 (0.5833 → 0.5823, Top-1 SF 0.626 → 0.621), ONT 5% fs Fold (0.00706 → 0.00694), SCOPe40 F1 (0.9218 → 0.9212), Synechocystis 300 bp discovery (0.5460 → 0.5450), and Dev/Blind-1 150 bp metrics. Dev long 0.5% fs recall moves 0.8000 → 0.7983 with FP rate 0.0067 → 0.0133 (2 → 4/300 reads), and single-run Blind-1 `blastp` wall moves 2.99 → 3.03 s.
- **Coverage & Viral Fossil Tradeoffs:** Mean coverage dips slightly across 5 CDS/holdout tasks (-0.02 to -1.11 pp) and 2 EVE spans (-0.77 to -0.96 pp). Blind-2 Pure EVE recall reaches 0.8400 (0.0000 FP/Mb), though AUPRC (0.9154) stays below v0.10.2 (0.9819); Dev Pure EVE raw FP/Mb rises 0.5614 → 0.7018 (4 → 5/1,425 negative contigs carrying intact 300–1,364 AA eukaryotic host ORFs with genuine 3D helicase/RdRP homology).
- **Decoys & Null Tails:** Unfiltered CATH40 decoys stay 9/3 (`blastp`) and 8/3 (`blastx` full), dominated at E ≤ 1e-5 by β-propellers (0/1,000 globular proteins); Dev SCOPe40 stays 13/5. Role-swap sits at nominal (1.01× `blastp`, 0.94× `blastx`) with tighter extreme tails (5/1 and 4/0); forward `blastx` 1e-3 moves 1 → 2, 5,000q 1e-3 moves 0 → 1, and hg38 intergenic DNA vs. 5k CATH40 moves 63/26/15 → 67/30/16 (0.1/1e-3/1e-5).
- **GPU Budget, Parity & Cache:** Peak 6.4–12.5 GB VRAM was measured on an H100 80 GB card (within a 16 GB budget; not directly tested on a 16 GB card). Forced CPU-vs-GPU evaluation on 30,671 CATH40 hits has 0 hit flips, 1 row with a 0.1-bit decimal rounding shift (57.0 vs. 57.1, identical E = 3.35e-8), and 3 equal-E-value rank swaps; a ~5.7 s one-time encoder self-test caches per environment.
- **v0.10.2 Checks Not Re-Measured & Index Compatibility:** 265M 2-block role-swap/shuffle, AVX2-native CPU–GPU parity, sprot-1k role-swap, 5k-4block/23k structureless, 25 kb biased contigs, 16-thread wheel speed, and 558k index build time were carried forward unchanged. Existing v0.11.0 / v0.11.1 `.pxdb` indexes load directly with zero rebuild; upgrading from v0.10.x requires rebuilding `.pxdb`.

---

## Citation

```bibtex
@software{tarashansky2026parallax,
  author  = {Tarashansky, Alexander},
  title   = {PARALLAX: Zero-Tuning Structural-Evolutionary Sequence Alignment},
  year    = {2026},
  version = {0.12.0},
  url     = {https://github.com/openevidence/parallax},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
