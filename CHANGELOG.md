# Changelog

All notable changes to PARALLAX (`parallax-align`). Benchmarks for the current release are in the [README](README.md).

## v0.10.2 (2026-12-20)

### Fixed
- **Target-Order, Multi-Block, Batch-Size & Seed Invariance (`src/parallax/{engine.py,esm3di.py,quantize.py}`):** Global canonical sorting (`(blake2b, length, name)`) before block partitioning, canonical `_block_fingerprint`, canonical window tie-breaking in `esm3di.py`, chunked `float64` embedding mean, and deterministic zero-RNG `float64` `fit_pq60` (`device.startswith("cuda")`) eliminate target-shuffle drift on both single-block (12/12 files SHA-256 byte-identical) and 4-block multi-block indexes (39/39 files byte-identical; 0 flips and 0 drifted scores across 107,785 `blastx` and 27,362 `blastp` pairs at E ≤ 10, and 0 flips across `encode_chunk` 512 vs 8,192). Verified on a 265.0M AA 2-block reversed Swiss-Prot decoy streaming database (717,081 sequences, 265.0M AA, 2 blocks at default 250M AA limit: build 612.6 s [0.10.1: 487.7 s], 1.38 GB disk, 10.42 GB build RSS, 12.67 GB search RSS; 0 flips on shuffled + `encode_chunk=4096`, role-swap 12/0/0 `blastp` and 16/0/0 `blastx`, structureless lowcomp 0/0 and dinuc 3/0).
- **Exact CPU-vs-CUDA `float32` DP Parity & Bundled CUDA Wheel (`src/parallax/{csrc/fsw3_dual_cuda.cu,csrc/parallax_fast.cpp,dp.py,engine.py,_native_loader.py}`, `setup.py`, `.github/workflows/publish.yml`):** Converted CUDA warp and CTA DP kernels from `half2` to exact IEEE-754 `float32` (ABI v11), exported `parallax_cpu_dp_is_int16()` so portable `float32` CPU builds skip redundant rescoring (14% faster on 200q *Sulfolobus* CPU-DP: 92.7 → 79.0 s) while AVX2/AVX-512 `int16` builds rescore within the empirical `lam * L / 64` quantization envelope and Layer-3 reverse DP uses exact `float32`. On 200 *Sulfolobus* queries vs 558,661 Swiss-Prot targets at E ≤ 1e-5, CPU-DP vs CUDA-DP hit flips drop from 62 to 0 (`pair_jaccard = 1.000000`, 0/19,203 drifted pairs, 0.0 bits max delta on both portable CPU and AVX2 `-march=native` builds; 0/44,097 flips on CATH40 `blastx` vs 5k). Linux `x86_64` wheels bundle a multi-arch static-cudart CUDA library (installed via NVIDIA RHEL8 CUDA 12.8 toolkit (`cuda-nvcc-12-8`) in `cibuildwheel`) plus one-time `nvcc` JIT fallback, completing all 2,317 *Sulfolobus* queries in 43.4 s in-house (53.3 q/s vs 1,509.6 s timeout in 0.10.1 stock wheel; matched 3-repeat 32-thread pack CLI: 61.3 s vs. 57.4 s for 0.10.1 `build-native`, +6.8%).
- **Bidirectional & Role-Swap Null Calibration (`src/parallax/{evalue.py,engine.py,_data/alp_dual_v102.json}`):** Replaced two-quantile (`Q50/Q90`) fitting with exact upper-half (`U >= Q50`) conditional Gumbel MLE, removed prefilter censoring from `calibrate_alp`, generated `alp_dual_v102.json` directly via `json.dump` from `calibrate_alp` (`seed=42`, unfiltered Swiss-Prot 2,500 proteins, SHA-256 `e7fd252fce0c...`), and versioned the filename so upgrades over cached 0.10.1 directories load the new calibration automatically. Role-swap false positives at E ≤ 0.1 drop from 194 → 30/1,000 (`blastp`, 1 at 1e-3, 1 at 1e-5), 145 → 44/1,000 (`blastx`, 2 at 1e-3, 1 at 1e-5), and 281 → 58/1,000 (Swiss-Prot `blastp`), while forward reversed nulls drop from 154 → 29/2,000 (`blastp`) and 145 → 52/2,000 (`blastx`).

### Honest Tradeoffs & Open Empirical Constants
- **Recalibration & `float32` tradeoffs:** Removing 0.10.1's optimistic prefilter-censored `evo.K0` lowers Dev SCOPe40 `blastx` SF (0.430 → 0.426, decoys 1 → 2), short-read F1@1e-3 (Dev 150 bp 0.626 → 0.614, Dev 300 bp 0.843 → 0.839, Blind-1 150 bp 0.658 → 0.643; precision stays 99.9–100.0%), long-read non-self recall (0.5/2/5% indel 0.738/0.655/0.432; Blind-1 2% 0.652), Blind-2 recall@1e-5 (0.880 → 0.840), and Blind-3 discovery (0.613 → 0.611). Exact `float32` CUDA DP and deterministic `float64` PQ slow 10,000q Swiss-Prot (224 → 209.3 q/s; 44.7 → 47.8 s), Blind-3 (18.9 → 20.2 s), Blind-4 (9.5 → 10.0 s), and 571k index build (369.5 → 475.6 s), while peak RSS stays lower (13.03 → 13.00 GB) and Dev `blastx`, Blind-1 `blastp`/`blastx`, and CPU-DP *Sulfolobus* run faster than 0.10.1. Because calibration alternatives were inspected on Blind-1 and Blind-2 during diagnosis, those sets are reported as observed benchmark results rather than untouched hold-outs for this patch.
- **Conservative E-values & frozen open-tier eval pack:** Standard forward nulls now run at 0.07–0.24× nominal (0.27× on CATH40 `blastx` reversed null; 0 of 11 inside 0.5–2.0×) and role-swap nulls up to 0.61×, so fixed thresholds (e.g., E ≤ 1e-3) act stricter. On the 9-dataset frozen open-tier suite (`--mode full`, 16 threads): CATH40 5-task mean SF AUC1 is 0.2471 (0.10.1: 0.2558; still 5/0/0 vs DIAMOND/MMseqs2/BLAST+ with 0 decoy queries on all 5 tasks [4,500 queries total] and 2.5–8.4× faster out-of-box wall times 11.1–14.7 s); `cath40_blastx` 4-task F1@1e-3 moves 3/0/1 → 2/1/1 (`300bp` 0.8109 → 0.7988 vs DIAMOND `-F 15` 0.8028); `cath40_blastp` F1@1e-3 moves 0.8722 → 0.8444 (below HMMER 0.8540 / BLAST+ 0.8477, while Fam AUC1 rises 0.9856 → 0.9928); real unseen CDS 4-task discovery@1e-5 stays 4/0/0 vs DIAMOND `-F 15` (0.5624 vs 0.5429, 0.10.1: 0.5657; `mean_qcovhsp` 0/3/1 at 0.8711). In matched 3-repeat 32-thread CLI runs on the 4 CDS tasks, 0.10.2 bundled wheel averages 38.7 s (*Sulfolobus* 61.3 s) vs. 36.4 s (57.4 s) for 0.10.1 `build-native` (+6.2%, RSS 11,903 → 11,860 MB), while 0.10.2 at 16 threads averages 45.6 s (single pack run 46.7 s / 71.4 s *Sulfolobus*, RSS 11,358 → 11,830 MB vs. earlier pack baseline); vs. 0.10.1 stock wheel on the 5 CATH40 tasks, peak RSS rose (3.0–3.1 → 3.4–3.6 GB) and peak VRAM rose 9–17% on 4 of 5 tasks.
- **Open empirical constants:** 4 empirical scoring/chaining constants remain open for derived replacements (`same_gene_span` 15,000 nt, Bartlett `tau_LR` hinge 2.05 nats, Bartlett repeat multiplier 14.0 / `max_lag` 8, and 3Di local comp-bias `-0.60 / 0.95 / 20`).

## v0.10.1 (2026-12-19)

- Masked `<eos>` and `<pad>` tokens in `head_3di` Conv1d for batch-size invariance (`11 -> 0 / 3,148` GPU flips; #5, @birnayt).
- Preserved exact `E = 0.0` hits in nominal and Layer-2 cascade while keeping `v0.10.0` per-pair Bonferroni areas (#6, @birnayt).
- Included window length in Layer-3 reverse-null grouping key `(qi, ti, canon_off, win_len)` (#7, @birnayt).
- Fingerprinted `tblastx` `subject_db` cache against sequence, genetic code, and model changes with atomic metadata replacement (#8, @birnayt).
- Used 2-strand subject count (`2 * n_subj_seqs`) and `sl / 3.0` in `tblastn` `pair_edge_corrected_area` calls (#9, @birnayt).
- Aligned `fsw3_dual_fp32_scalar_cpp` short-query guard (`Lq < qs_step`) with SIMD/CUDA/Numba kernels (#10, @birnayt).
- Applied `--threads` limit before native imports and validated positive thread count (#11, @birnayt).
- Capped CPU worker sharding in `FastESM3DiRunner` by `OMP_NUM_THREADS` (#12, @birnayt).
- Updated `.github/workflows/ci.yml` to run all tests under `tests/`.

## v0.10.0 (2026-12-18)

- **3.0× faster end-to-end on 571k Swiss-Prot (1× H100 GPU + 32 CPU threads):** 73.8 → 222.6 q/s (135.5 → 44.9 s). Stage breakdown: E-value + CUDA traceback 60.6 → 6.8 s (8.9× via single-kernel O(sqrt(Lt)) Griewank-checkpointed traceback, deduplicated Bartlett tau, and factorized Yu–Altschul MGF), prefilter 40.0 → 15.2 s (2.6× via packed `uint32` targets and L2-resident multi-CTA batching), DP 21.8 → 9.2 s (2.4× via shared-memory/warp-shuffle tables and a 1024-thread CTA kernel for targets > 4,096 AA), encoding 11.8 → 11.6 s. Blind-3 *S. pombe* drops 74.3 → 18.4 s (4.0×); Blind-4 viral drops 48.9 → 9.6 s (5.1×).
- **Homolog-free E-value calibration & debiased Bartlett tau:** Reversed-query evolutionary calibration and a strictly disjoint, freshly encoded reversed-target split for the joint channel with untrimmed Gumbel Q50/Q90 order statistics and variance-debiased lag-match autocorrelation. Reversed Swiss-Prot E ≤ 0.1 ratios move from 0.02–0.11× to 0.51× / 0.55× / 0.58× (150 / 500 / 1,000 bp) and 0.68× (`blastp`); 4 of 11 tested null sets sit in 0.5–2.0× and all 11 remain conservative. Blind-1 150 bp F1@1e-3 rises 0.605 → 0.658 (Dev 0.561 → 0.626) at 100.0% precision (0 FP).
- **Pinsker-scaled hard-3Di prefilter & dual-channel gap penalties:** Uses 0.58 × sqrt(q_conf) in the hard-argmax prefilter (keeping constant 0.58 in Bayesian soft-3Di DP) and separate joint penalties (2.4, 0.35, 2.4) alongside evolutionary (3.8, 0.55, 3.8), plus per-target Bonferroni edge-corrected search areas (including `tblastn`/`tblastx` rescaling). Dev 0.5% / 2.0% / 5.0% indel non-self SF rises to 0.752 / 0.660 / 0.442 (0.00% FP); Blind-1 2.0% indel rises 0.612 → 0.662 (0.00% FP); Blind-1 `blastx` SF rises 0.479 → 0.517 (1 decoy@1e-3).
- **Intact-protein retrieval (`blastp`):** Enables the existing PQ-60 dense prefilter by default in `blastp` only (`blastx` stays sparse-only). Blind-1 `blastp` rises 0.712 / 0.485 / 0.0294 → 0.761 / 0.543 / 0.0511 (1.82 s on 1× H100 GPU, 2/0 decoys).
- **Zero-rebuild compatibility & bundled calibration:** `esm3di.pt` and `.pxdb` indexes are unchanged from v0.9.0. Native ABI and `scoring_version` advance to 10; `alp_dual_v10.json` is bundled in the package and auto-staged into the default cache on first run without re-downloading the 125 MB weights archive (explicit `--model-dir` with stale `scoring_version = 9` still raises cleanly).

## v0.9.0 (2026-12-17)

- Bayesian soft-3Di scoring (`w = 0.58`, `int8` at `1/16` nat, ABI v9): Blind-1 unseen-fold `blastx` SF `0.4461 -> 0.4785` (+3.24 pp), Fold `2.38x`; `blastp` SF `0.4497 -> 0.4853` (+3.56 pp), Fold `2.23x`; Dev SCOPe40 decoys `10 -> 1`; Dev EVE AUPRC `1.0000` (`0` FP/Mb); Blind-2 EVE recall `0.84 -> 0.88`.
- Zero-dead-posting `max_df` CSR filtering cuts Swiss-Prot transient CSR RAM `9.882 -> 6.770 GB` (-31.5%); 10,000q throughput `53.9 -> 70.0 q/s` (`1.30x`); outer-loop multi-block × multi-chunk streaming (`1x` CSR build/block, `0` leaks).
- Fixed empirical `idx.bg3` joint entropy, `(qi, ti, canon_win_off)` Layer-3 grouping, frame-aware `blastx` diagonal, `scoring_version = 9` guard, and `scripts/fit_codebook_and_calibrate.py`. Unchanged `esm3di.pt` preserves `.pxdb` index compatibility.

## v0.8.0 — 2026-12-17

Production-scale and calibration release.

### Index and I/O

- **Block-sharded memory-mapped v2 index.** Persistent 36 B/res CSR tables are replaced by 5 B/res DP storage plus 60 B/target PQ-60 embeddings: 1.085 GB on 570,865-target Swiss-Prot vs 9.04 GB in v0.7.1 (8.3× smaller). Opt-in `--resume` fingerprints sequence names, residue bytes, `--block-aa` and the model SHA-256. v1 `.pxdb` indexes still load.
- **Streaming queries.** Chunked FASTA/FASTQ (including wrapped multi-line FASTQ), `.gz`, and `stdin`/`stdout` (`-`) hold constant peak RSS across 10× more reads (10k to 100k reads: +0.000 GB).
- **Transient database-scaled seeding.** A parallel C++ per-block builder with `uint32` target positions removes the 65,535-aa truncation and uses one load rule, n_aa / A^w ≤ 256 with A the alphabet size, for both alphabets (18.86 s build on 571k Swiss-Prot).

### Alignment

- **Cross-window collinear chaining (`blastx`).** Hits across adjacent 1,050-nt windows are chained with batched GPU/C++ traceback, lifting the 350-aa length and coverage ceiling. An 800-aa test gene chains to 800 aa at 100.0% coverage. Mean query coverage rises from 0.672 to 0.779 on *S. pombe* genes and from 0.725 to 0.843 on viral genomes, ahead of DIAMOND `--ultra`, DIAMOND `-F 15` and MMseqs2.
- **Native stride-1 `blastp`.** Protein DP, traceback and prefilter run at stride 1 (3× fewer DP cells) with a dedicated protein calibration. Blind `blastp` runs in 1.57 s (638.7 q/s), 2.23× faster than DIAMOND `--ultra` (3.49 s) and level with MMseqs2 (1.54 s), at Fam 0.694 / SF 0.450 / Fold 0.0132 with 0/0 decoys.
- **Exact float32 rescore.** Saturated alignments (≥ 480 nats on GPU fp16, ≥ 900 nats on CPU int16) are rescored in float32.
- **CLI.** Adds `--genetic-code` (18 NCBI tables; a *Mycoplasma* Table 4 gene goes from 93.33% / 16 mismatches to 100.0% / 0), `--threads`, `--outfmt`, `--max-hsps`, `--block-aa`, `--chunk-nt`, and `--query-db` / `--subject-db`.

### Calibration

- **Per-window reverse-target null and Bartlett autocorrelation.** Removes whole-contig median dilution on long chromosomes: chromosome III viral fossils reach AUPRC 0.9534 (#1 by +7.3 pp) at 0.000 FP/Mb (0.470 FP/Mb in v0.7.0), with 0 false positives across 20 × 25-kb biased-island null contigs.
- **Smooth clamp-free edge correction.** The 0.72 / 0.50 / 5 / 100 effective-length clamps become a smooth Gaussian renewal correction. Dev 150 bp F1 rises from 0.558 to 0.576 and Blind 150 bp F1 from 0.616 to 0.626, both at 100.0% precision.
- **One-shot adaptive DP extension.** Saturated sparse windows extend from 128 candidates up to `max_target_seqs` when the 128th candidate passes `min(evalue, 1e-3)` (Dev SCOPe40: Fam 0.620 / SF 0.376 / Fold 0.0159, 10 / 0 / 0 decoys).

## v0.7.1

- Precompiled multi-core C++ wheels for Linux (x86_64, aarch64) and macOS (arm64, x86_64); no compiler needed. No changes to the math.

## v0.7.0

- Fixes from community issues #1–#4: compositional adjustment, symmetric stop codons and bidirectional `tblastx`, macOS ARM builds and fully offline model loading, and multi-copy HSPs in `tblastn` / `tblastx`.
- Adds a Foldseek-ProstT5 baseline for `blastp` and same-database Swiss-Prot timings.
