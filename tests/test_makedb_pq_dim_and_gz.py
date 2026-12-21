"""Regression tests for makedb PQ subspace count (1024-d / empty DBs) and case-insensitive .gz I/O."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from parallax.engine import ParallaxIndex, _open_text_out, index as build_index, read_sequences
from parallax.quantize import encode_pq60, pq60_topk_cosine, pq_m_for_dim
from parallax.tables import AA_BG_PROBS


class _StubRunner:
    def __init__(self, hidden_size: int = 1024) -> None:
        self.hidden_size = hidden_size

    def encode_aa_list(self, aa_list, need_pssm: bool = True, need_pooled: bool = True):
        n = len(aa_list)
        rng = np.random.default_rng(7)
        s3 = [np.zeros(len(s), dtype=np.uint8) for s in aa_list]
        cf = [np.full(len(s), 0.9, dtype=np.float32) for s in aa_list]
        pssm = [np.zeros((len(s), 20), dtype=np.float32) for s in aa_list]
        pooled = rng.standard_normal((n, self.hidden_size)).astype(np.float32) if n else np.empty((0, self.hidden_size), dtype=np.float32)
        return s3, None, cf, pssm, pooled


def _stub_models(hidden_size: int = 1024):
    return SimpleNamespace(
        runner=_StubRunner(hidden_size=hidden_size),
        rvq_cb=np.zeros((4, 16, 20), dtype=np.float32),
        aa_bg=AA_BG_PROBS.astype(np.float32),
        b62_probs=np.full((20, 20), 0.05, dtype=np.float32),
        device="cpu",
        model_sha256="stub-sha256",
    )


def test_makedb_1024d_manifest_and_empty_db_use_pq_m_for_dim(tmp_path: Path) -> None:
    models = _stub_models(hidden_size=1024)
    expected_m = pq_m_for_dim(1024)
    assert expected_m == 64

    fa = tmp_path / "targets.fa"
    fa.write_text(">t1\nACDEFGHIKLMNPQRSTVWY\n>t2\nMNPQRSTVWYACDEFGHIKL\n", encoding="utf-8")
    db_dir = tmp_path / "db_nonempty"
    idx = build_index(fa, db_dir, models=models, quiet=True)
    man = json.loads((db_dir / "manifest.json").read_text(encoding="utf-8"))
    assert man["pq_m"] == expected_m
    assert idx.pq_centroids.shape == (expected_m, 256, 1024 // expected_m)
    assert idx.blocks[0].t_pq.shape == (2, expected_m)

    empty_fa = tmp_path / "empty.fa"
    empty_fa.write_text("", encoding="utf-8")
    empty_dir = tmp_path / "db_empty"
    empty_idx = build_index(empty_fa, empty_dir, models=models, quiet=True)
    empty_man = json.loads((empty_dir / "manifest.json").read_text(encoding="utf-8"))
    assert empty_man["pq_m"] == expected_m
    assert empty_idx.pq_centroids.shape == (expected_m, 256, 1024 // expected_m)
    assert empty_idx.blocks[0].t_pq.shape == (0, expected_m)

    q = np.ones((1, 1024), dtype=np.float32)
    codes = encode_pq60(q, empty_idx.pq_centroids, device="cpu")
    assert codes.shape == (1, expected_m)
    top_i, top_s = pq60_topk_cosine(q, codes, empty_idx.pq_centroids, 1, device="cpu")
    assert top_i.shape == (1, 1) and top_s.shape == (1, 1)
    reloaded = ParallaxIndex(empty_dir)
    assert reloaded.pq_centroids.shape == (expected_m, 256, 16)


def test_open_text_in_and_out_accept_uppercase_gz_suffix(tmp_path: Path) -> None:
    out_p = tmp_path / "SEQS.FA.GZ"
    fh, should_close = _open_text_out(out_p)
    try:
        fh.write(">q1\nACDEFG\n")
    finally:
        if should_close:
            fh.close()
    assert out_p.read_bytes()[:2] == b"\x1f\x8b"
    assert gzip.decompress(out_p.read_bytes()).decode("utf-8") == ">q1\nACDEFG\n"
    assert read_sequences(out_p) == [("q1", "ACDEFG")]
