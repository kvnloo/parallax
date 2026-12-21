# PARALLAX

[![PyPI](https://img.shields.io/pypi/v/parallax-align.svg)](https://pypi.org/project/parallax-align/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Release](https://img.shields.io/badge/release-v0.11.0-green.svg)](https://github.com/openevidence/parallax/releases/tag/v0.11.0)
[![Paper PDF (v0.2.0 preprint)](https://img.shields.io/badge/Paper_PDF-v0.2.0_preprint-b31b1b.svg)](https://github.com/openevidence/parallax/blob/main/paper/PARALLAX.pdf)

**PARALLAX** is a **zero-tuning-knob** (no dataset-specific tuning or sensitivity tiers) structural–evolutionary sequence aligner supporting **`blastx`** (DNA/RNA → protein), **`blastp`** (protein → protein), **`tblastn`** (protein → DNA/RNA), and **`tblastx`** (DNA/RNA → DNA/RNA). It outputs standard 12-column BLAST tabular (`outfmt 6`) or extended fields from a single unified configuration.

PARALLAX pairs a frozen **ProstT5-24L** structural–evolutionary encoder (MIT weights, group-32 `int8`, 1.13 GiB) with block-sharded memory-mapped indexing (5 B/res hot store with zero-byte packed target confidence, zero persistent seed tables), GPU-built virtual-paged seeding, and Bayesian soft-3Di frameshift dynamic programming.

https://github.com/user-attachments/assets/7d64a236-d0f8-4a0d-b248-22f9737d34d3

*PARALLAX — Two atoms of iron (4:17 explainer; [full 1080p60 master MP4](https://github.com/openevidence/parallax/releases/download/v0.5.0/PARALLAX_explainer_1080p60.mp4)).*

```bash
pip install parallax-align
```

---

## What's New in v0.11.0

- **Ahead of Foldseek-ProstT5 on Open & Held-Out `blastp`:** Frozen ProstT5-24L with masked LayerNorm PSSM heads and PQ-64 lifts CATH40 SF AUC1 to **0.5449** (vs. 0.5313, 9 vs. 86 decoys), SCOPe40 2.08 to **0.5872** (vs. 0.5833, 3/0 vs. 64), and Blind-1 251-fold to **0.6873** (vs. 0.672, 2/0 vs. 30/3).
- **Stronger Short Reads, Frameshifts & Real CDS:** CATH40 5-task mean SF AUC1 rises 0.2471 → **0.3509** (+12.75 pp over the per-task best-incumbent mean 0.2234). Short 150 bp F1@1e-3 reaches **0.5833** (+2.50 pp over DIAMOND `-F 15`, 0 decoys), ONT 5% fs F1 reaches **0.6999** (+11.57 pp), and 4-species real CDS discovery@1e-5 reaches **0.5898** (+4.69 pp over DIAMOND `-F 15`).
- **Symmetric Target Confidence & Two-Sided Calibration:** Packs 3-bit target confidence in `t_3di >> 5` (0 B/res), derives `w_3di = 0.723` and `c_cal = 0.6875`, and adds two-sided RVQ-aware MGF + Newey–West Bartlett 3Di autocorrelation. Role-swap rates at E ≤ 0.1 sit in nominal (0.81× `blastp`, 0.68× `blastx`; 6/2 and 5/1 tails at 1e-3/1e-5).
- **38% Lower RAM & 28% Lower VRAM:** GPU-built 1-word virtual-paged CSR, bitonic top-K, fused PQ-64 LUT kernels, read-only mapped target views, `meta`-device loading, and multiple-of-32 CUDA slab bucketing cut 558k Swiss-Prot mean host RAM from 14,710 to **9,143 MB** (−37.8%) and peak VRAM from 21,099 to **15,150 MB** (−28.2%, fitting 24 GB GPUs).
- **Exact Invariance & Parity Preserved:** Zero hit or rank flips across CPU-vs-CUDA exact `float32` DP (0/28,409 pairs, `-ffp-contract=off` and `--fmad=false`), 1-block and 4-block target shuffling (exact SHA-256), `encode_chunk` 512 vs. default (exact SHA-256), query shuffling (0/1,000 queries), and reverse complement (0/106,236 pairs).

---

## Benchmarks at a Glance

![PARALLAX v0.11.0 Master Benchmarks](figures/fig_master_benchmarks_v0110.png)

PARALLAX v0.11.0 ran on 1× NVIDIA H100 80 GB GPU + 32 CPU threads from one unified default. **DIAMOND 2.2.9**, **MMseqs2 15-6f452**, **NCBI BLAST+ 2.17.0**, and **HMMER** ran on 32 CPU threads; **Foldseek-ProstT5** (`blastp` only) ran on 1× H100 GPU. All values come from the [benchmark results JSON](benchmarks/scorecard.json).

### Independent Open Benchmark (9 Datasets + SCOPe40 2.08)

| Benchmark | Metric | Best Incumbent | PARALLAX v0.10.2 | **PARALLAX v0.11.0** | Delta vs. Best Incumbent |
|---|---|---:|---:|---:|---:|
| **SCOPe40 2.08 `blastp`** (1,000q → 22,422t) | SF AUC1 / Decoys 1e-3 / 1e-5 | Foldseek-ProstT5 GPU: 0.5833 / 64 / — | 0.4357 / 0 / 0 *(0.10.1)* | **0.5872 / 3 / 0** | +0.0039 |
| **CATH40 `blastp`** (1,000q → 68,706t) | SF AUC1 / F1@1e-3 / Decoys | Foldseek-ProstT5 GPU: 0.5313 / 0.9221 / 86 | 0.3881 / 0.8444 / 0 | **0.5449 / 0.9128 / 9** | +0.0136 |
| **CATH40 `blastx` Full** (1,000q) | SF AUC1 / F1@1e-3 / Decoys | DIAMOND `-F 15`: 0.2254 / 0.8514 / 11 | 0.3628 / 0.8594 / 0 | **0.5134 / 0.9134 / 8** | +0.2880 |
| **CATH40 `blastx` 300 bp** (1,000q) | SF AUC1 / F1@1e-3 / Decoys | DIAMOND `-F 15`: 0.1802 / 0.8028 / 5 | 0.2629 / 0.7988 / 0 | **0.3617 / 0.8449 / 1** | +0.1816 |
| **CATH40 `blastx` 150 bp** (1,000q) | SF AUC1 / F1@1e-3 / Decoys | DIAMOND `-F 15`: 0.0905 / 0.5583 / 0 | 0.1106 / 0.5421 / 0 | **0.1392 / 0.5833 / 0** | +0.0487 |
| **CATH40 `blastx` ONT 5% fs** (500q) | SF AUC1 / F1@1e-3 / Decoys | DIAMOND `-F 15`: 0.0896 / 0.5841 / 1 | 0.1112 / 0.6427 / 0 | **0.1950 / 0.6999 / 0** | +0.1054 |
| **CATH40 5-Task Mean** | Mean SF AUC1 | Per-task best: 0.2234 *(DIAMOND `--ultra`: 0.1473)* | 0.2471 | **0.3509** | +0.1275 |
| ***Sulfolobus* CDS vs. 558k Swiss-Prot** (2,317q) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.6098 / 0.8844 | 0.6155 / 0.8798 | **0.6724 / 0.8971** | +0.0626 |
| ***Synechocystis* 300 bp vs. 558k** (1,000q) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.5200 / 0.9285 | 0.5380 / 0.9316 | **0.5460 / 0.9217** | +0.0260 |
| ***Synechocystis* 5% fs vs. 558k** (1,000q) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.4810 / 0.8265 | 0.5300 / 0.8053 | **0.5440 / 0.8058** | +0.0630 |
| ***M. pneumoniae* Code 4 vs. 558k** (724q) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.5608 / 0.8724 | 0.5663 / 0.8679 | **0.5967 / 0.8636** | +0.0359 |
| **Real Unseen CDS 4-Task Mean** | Mean Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.5429 / 0.8780 | 0.5624 / 0.8711 | **0.5898 / 0.8721** | +0.0469 |

### Matched 3-Repeat 32-Thread CDS Speed, Host RAM & GPU VRAM (558k Swiss-Prot)

Both versions ran interleaved on the same H100 host with identical filesystem backing (`st_dev = 19` verified on every index and checkpoint file; `VmHWM` equals `wait4` RSS on every run).

| Real CDS Dataset (vs. 558k Swiss-Prot, 32t) | v0.10.2 Wall (s) | **v0.11.0 Wall (s)** | v0.10.2 Host RAM (MB) | **v0.11.0 Host RAM (MB)** | v0.10.2 VRAM (MB) | **v0.11.0 VRAM (MB)** |
|---|---:|---:|---:|---:|---:|---:|
| ***Sulfolobus* CDS** (2,317q) | 61.27 | 128.16 | 15,524 | **10,763** | 29,633 | **15,743** |
| ***Synechocystis* 300 bp** (1,000q) | 22.96 | 45.42 | 14,241 | **8,184** | 10,119 | **8,845** |
| ***Synechocystis* 5% fs** (1,000q) | 34.85 | 69.42 | 14,460 | **8,624** | 23,057 | **15,919** |
| ***M. pneumoniae* Code 4** (724q) | 35.05 | 68.84 | 14,617 | **9,002** | 21,587 | **20,091** |
| **4-Task Mean** | 38.53 | 77.96 | 14,710 | **9,143** | 21,099 | **15,150** |

*Independent-benchmark 32-thread CPU references (single run, separate host): MMseqs2 averages 7.3 s (3,535 MB RAM), DIAMOND `--ultra` 22.9 s (2,728 MB), and DIAMOND `--ultra -F 15` 38.9 s (2,764 MB). Indexing 558,661 Swiss-Prot proteins (203.9M AA) with ProstT5-24L takes 1,574.7 s and 1.073 GB on disk (v0.10.2: 1.070 GB).*

### Internal Dev & Held-Out Fold Panel (v0.10.2 vs. v0.11.0)

| Benchmark | Metric | Best Incumbent | PARALLAX v0.10.2 | **PARALLAX v0.11.0** |
|---|---|---:|---:|---:|
| **Dev SCOPe40 `blastx`** (2,000q → 23,352t) | Fam / SF / Fold / Decoys 1e-3 | DIAMOND `-F 15`: 0.420 / 0.205 / 0.0003 / 7 | 0.660 / 0.426 / 0.0285 / 2 | **0.7951 / 0.5769 / 0.0645 / 13** |
| **Blind-1 `blastx`** (1,000q → 6,658t, 251 folds) | Fam / SF / Fold / Decoys 1e-3 | DIAMOND `-F 15`: 0.432 / 0.220 / 0.0006 / 7 | 0.736 / 0.517 / 0.0413 / 0 | **0.8406 / 0.6481 / 0.0912 / 0** |
| **Blind-1 `blastp`** (1,000q → 6,658t, 251 folds) | Fam / SF / Fold / Decoys 1e-3 | Foldseek GPU: 0.856 / 0.672 / 0.091 / 30 | 0.764 / 0.544 / 0.0509 / 1 | **0.8699 / 0.6873 / 0.1180 / 2** |
| **Dev 150 bp / 300 bp** | Top-1 SF / F1@1e-3 (150 bp) | DIAMOND `-F 15`: 0.575 / 0.595 | 0.643 / 0.614 | **0.6853 / 0.6465** *(300 bp: 0.9003 / 0.8738)* |
| **Blind-1 150 bp** | Top-1 SF / F1@1e-3 / Prec | NCBI `blastx`: 0.620 / 0.652 / 0.998 | 0.689 / 0.643 / 1.000 | **0.7303 / 0.6846 / 1.0000** |
| **Dev Long 0.5% / 2% / 5% indel** | Non-Self SF (per-domain) | DIAMOND `-F 15`: 0.725 / 0.593 / 0.352 | 0.738 / 0.655 / 0.432 | **0.8000 / 0.7017 / 0.4750** |
| **Blind-1 Long 2.0% indel** | Non-Self SF / Cov / FP | DIAMOND `-F 15`: 0.602 / 0.993 / 0.000 | 0.652 / 0.997 / 0.000 | **0.6817 / 0.9967 / 0.0000** |
| **Dev Pure Viral Fossils (EVEs)** | AUPRC / Rec@1e-5 / FP per Mb / Cov | DIAMOND `-F 15`: 0.9998 / 0.987 / 0.000 / 0.968 | 1.0000 / 1.000 / 0.000 / 0.986 | 0.9765 / 0.8800 / 0.5614 / **0.9922** |
| **Blind-2 Chr III Pure EVEs** | AUPRC / Rec@1e-5 / FP per Mb / Cov | DIAMOND `-F 15`: 0.8800 / 0.840 / 0.000 / 0.818 | 0.9819 / 0.840 / 0.000 / 0.977 | 0.8888 / 0.7600 / **0.0000 / 0.9844** |
| **Blind-3 *S. pombe*** (1,000 genes, excl. self) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.630 / 0.762 | 0.611 / 0.777 | **0.6350 / 0.7813** *(558k Swiss-Prot)* |
| **Blind-4 Viral Genomes** (500 genomes) | Disc@1e-5 / `qcovhsp` | DIAMOND `-F 15`: 0.806 / 0.835 | 0.802 / 0.843 | **0.8080 / 0.8487** *(558k Swiss-Prot)* |
| **10,000q Scale Throughput** (558k Swiss-Prot) | Queries / s | MMseqs2 `-s 7.5`: 232.9 | 209.3 *(571k)* | 64.0 *(156.3 s)* |

### Null Calibration & Invariance Summary (v0.11.0)

| Null / Invariance Test | v0.10.2 | **PARALLAX v0.11.0** |
|---|---:|---:|
| **Role-swap cath40 vs rev-sprot 2k blastp** (E ≤ 0.1 / 1e-3 / 1e-5) | 30 / 1 / 1 *(0.32×)* | **77 / 6 / 2** *(0.81×)* |
| **Role-swap cath40 vs rev-sprot 2k blastx** (E ≤ 0.1 / 1e-3 / 1e-5) | 44 / 2 / 1 *(0.46×)* | **65 / 5 / 1** *(0.68×)* |
| **Forward rev-sprot 2k vs cath34k blastp** (E ≤ 0.1 / 1e-3 / 1e-5) | 17 / 0 / 0 *(0.09×)* | **49 / 1 / 0** *(0.26×)* |
| **Forward rev-sprot 2k vs cath34k blastx** (E ≤ 0.1 / 1e-3 / 1e-5) | 37 / 2 / 0 *(0.19×)* | **52 / 1 / 0** *(0.27×)* |
| **Structureless dinuc 2k 5k / 558k / 558k x 2 blocks** (E ≤ 1e-3) | 0 / 0 / 0 | **0 / 0 / 0** *(15 / 8 / 3 @ 0.1)* |
| **Structureless lowcomp 1k 5k / 558k / 558k x 2 blocks** (E ≤ 0.1) | 0 / 0 / 0 | **0 / 0 / 0** |
| **5,000q Adversarial Null vs. Dev 11,676t** (E ≤ 0.1 / 1e-3 / 1e-5) | 23 / 0 / 0 *(0.46%)* | **34 / 0 / 0** *(0.68%)* |
| **10 Matched Standard Nulls vs. Dev 11,676t** (E ≤ 0.1 min / max / 1e-5) | 7 / 23 / 1 *(0.07–0.24×)* | **8 / 35 / 0** *(0.08–0.37×)* |
| **Human Intergenic DNA vs. 5k CATH40** (E ≤ 1e-3 / 1e-5) | 20 / 14 | 26 / 15 |
| **Target-shuffle / Query-shuffle / RevComp / CPU-CUDA DP** (flips) | 0 / 0 / 0 / 0 | **0 / 0 / 0 / 0** |

---

## Installation & Quick Start

Precompiled wheels on PyPI ship portable multi-core C++ (`libparallax_fast.so` on Linux via OpenMP; `libparallax_fast.dylib` on macOS via C++17 `std::thread`) plus multi-arch static-cudart CUDA kernels (`sm_75`–`sm_90`) on Linux `x86_64`.

```bash
pip install parallax-align

# Optional: compile host AVX-512 or custom CUDA arch locally
parallax build-native --cuda-arch auto
```

Pretrained MIT-licensed ProstT5-24L weights (1.13 GiB compressed archive, `int8` group-32) download once with SHA-256 verification and run **100% offline** thereafter. Default caches auto-stage the bundled `alp_dual_v11.json` calibration automatically.

### Command-Line Interface

```bash
# 1. Build a block-sharded mmap protein database (.pxdb, 5 B/res + 64 B/target PQ-64)
parallax makedb -i targets.faa -d targets.pxdb [--block-aa 250000000] [--resume] [--threads 16]

# 2. Translated DNA/RNA -> protein search (blastx; FASTA/FASTQ/.gz/'-' stdin/stdout)
parallax blastx -d targets.pxdb -q reads.fastq.gz -o hits.tsv.gz     [--genetic-code 1] [--max-hsps 1] [--outfmt "qseqid sseqid pident length evalue bitscore qcovhsp frames"]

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

1. **Structural–Evolutionary Encoding (`esm3di.py`):** A frozen MIT-licensed ProstT5-24L encoder (group-32 `int8` unpacked directly to device via `meta` init) predicts 20-state 3Di posteriors, Bayesian soft-3Di profiles (`int8`, 1/16 nat), 3Di confidence `1 - H(p3)/ln 20`, and masked LayerNorm PSSM residuals quantized into 2 B/res RVQ-4×16 codes.
2. **Block-Sharded `mmap` v2 Index (`engine.py`, `quantize.py`):** Each block (default 250M AA) stores 5 B/res hot DP arrays (`t_aa`, `t_3di` with 3-bit target confidence packed into `t_3di >> 5`, `t_rvq`, `t_bias`) plus 64 B/target deterministic zero-RNG PQ-64 embeddings, with zero persistent CSR storage on disk.
3. **Device-Built Virtual-Paged Seeding (`prefilter.py`, `fsw3_dual_cuda.cu`, `parallax_fast.cpp`):** Builds 4 spaced M11 + 2 3Di CSR tables directly on GPU in 1-word virtual pages (eliminating host CSR construction), ranks candidates with a register-resident bitonic top-K finalizer, and adds fused coalesced PQ-64 dense lookup scaled by `max(SPARSE_TOP_K, max_target_seqs // 2)`.
4. **Symmetric Confidence-Gated Frameshift DP (`dp.py`, `engine.py`):** Runs exact IEEE-754 `float32` dual-channel Gotoh Smith-Waterman (`-ffp-contract=off` / `--fmad=false`) with symmetric structural weight `min(1.0, w_3di * sqrt(q_conf * t_conf) / c_cal)`, Bayesian soft-3Di profiles, and separate evolutionary (3.8 / 0.55 / 3.8) and joint (2.4 / 0.35 / 2.4) gap penalties.
5. **Two-Sided 3-Layer Calibration (`evalue.py`):** Combines per-target Bonferroni edge correction, Bartlett AA autocorrelation, two-sided RVQ-aware evolutionary MGF (`G = 44` quadratic root, exact BLOSUM62 symmetry), factored per-query compositional joint MGF (`_LAM_J_UB = 1.00`, `_LAM_E_UB = 2.41`) with Newey–West Bartlett 3Di autocorrelation, and reflected reverse-target null subtraction.

<details>
<summary>Fixed Algorithmic Constants Audit (4 Open Empirical Constants)</summary>

- **Retired in v0.11.0:** `w_3di_max = 0.723` (derived from calibration Karlin–Altschul 3Di relative entropy vs. Henikoff ungapped BLOSUM62 entropy 0.48374; sensitivity sweep `0.65 / 0.723 / 0.77` yields smooth `0.5368 / 0.5449 / 0.5473` SF AUC1) and `DENSE_TOP_K` (derived from `max_target_seqs`).
- **Verified flat:** `MIN_UNGAPPED_SCORE` (1.0 / 2.0 / 4.0, 0.0000 SF delta) and `max_df` (0.5× / 1× / 2×, ±0.0008 SF).
- **Open empirical constants (4):** `same_gene_span` (15,000 nt), AA Bartlett hinge (2.05 nats), repeat scale/lag (14.0 / 8), and 3Di comp-bias (−0.60 / 0.95 / 20).

</details>

---

## Known Limitations & Honest Tradeoffs

- **Encoder Training Overlap:** ProstT5-24L was pretrained on UniRef50 and AlphaFoldDB (identical to Foldseek-ProstT5), so public structural folds overlap its pretraining distribution. Open CATH40 and SCOPe40 gains over sequence aligners and Foldseek-ProstT5 are observed benchmarks pending independent sealed-tier confirmation.
- **Wall-Clock Speed vs. v0.10.2:** Matched 4-task 558k CDS wall time rises 38.53 → 77.96 s (2.02×; *Sulfolobus* 128.2 s: 30.1 s ProstT5 encoding and 80.2 s evalue/traceback where exact `_LAM_E_UB = 2.41` passes 97.4% of DP pairs), 10,000q throughput is 64.0 q/s, and 558k indexing is 1,574.7 s, while RAM drops 37.8% and VRAM 28.2%.
- **Reversed-Sequence Decoys:** Unfiltered CATH40 decoys are 9/3 (`blastp`) and 8/3 (`blastx` full), and Dev SCOPe40 decoys rise 2 → 13 (5 at 1e-5) vs. conservative v0.10.2. At `E ≤ 1e-5`, 3/3 CATH40 decoy queries are β-propellers hitting reversed β-propellers (0/1,000 ordinary globular proteins); at `E ≤ 1e-3`, 17/21 rows are β-propellers, 1/21 a β-barrel porin, and 3/21 non-periodic domains.
- **Sensitivity & Null Regressions vs. v0.10.2:** Pure EVEs shift 1.000/1.000/0.000 → 0.9765/0.8800/0.5614 (Dev) and 0.9819/0.840 → 0.8888/0.7600 (Blind-2). Dev 150 bp precision dips 1.000 → 0.9986, Dev long FP rises 0 → 0.67%/0.33%, CATH40 Fam dips 0.9928 → 0.9856, 2 CDS `qcovhsp` dip slightly, and hg38 hits rise 20 → 26 (1e-3) / 14 → 15 (1e-5).
- **Forward Nulls & Index Rebuild:** Role-swap sits in nominal at E ≤ 0.1 (0.81×/0.68×; 6/2 and 5/1 at 1e-3/1e-5); forward and 10 standard nulls stay conservative (0.08–0.37×; 7/10k at 1e-3, 0 at 1e-5). Rebuilding `.pxdb` indexes is required (`scoring_version = 11`).
- **v0.10.2 Checks Not Re-Measured:** 265M 2-block role-swap/shuffle, AVX2-native CPU-GPU parity, sprot-1k role-swap, 5k-4block/23k structureless, 25 kb biased contigs, and 16-thread wheel speed.

---

## Citation

```bibtex
@software{tarashansky2026parallax,
  author  = {Tarashansky, Alexander},
  title   = {PARALLAX: Zero-Tuning Structural-Evolutionary Sequence Alignment},
  year    = {2026},
  version = {0.11.0},
  url     = {https://github.com/openevidence/parallax},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
