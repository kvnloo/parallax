"""Regression tests pinning official NCBI BLOSUM62 & 18 genetic code tables + v0.11.0 invariants."""
import hashlib
import subprocess
import sys
import numpy as np
from parallax.tables import (
    AA_BG_PROBS,
    BLOSUM62_HALFBITS,
    BLOSUM62_NATS,
    _NCBI_TCAG_TABLES,
)
from parallax.evalue import (
    compute_symmetric_bartlett_tau_3di_pairs,
    solve_yu_altschul_batch_fast,
)

EXPECTED_BLOSUM62_SHA256 = "34727e2f4e343a8c168476090c4454dde2fdf65c160078c910a78bd6a4a4da94"
EXPECTED_NCBI_TCAG_18_SHA256 = "d99132456abb4d0e194ab589e4cfaaceef4b7c0807ed89a2be7240972c63e67f"


def test_ncbi_blosum62_and_genetic_codes_sha256_pin():
    got_b62 = hashlib.sha256(np.ascontiguousarray(BLOSUM62_HALFBITS, dtype=np.int8).tobytes()).hexdigest()
    assert got_b62 == EXPECTED_BLOSUM62_SHA256
    assert len(_NCBI_TCAG_TABLES) == 18
    payload = "\n".join(f"{k}:{v}" for k, v in sorted(_NCBI_TCAG_TABLES.items())).encode("utf-8")
    got_gc = hashlib.sha256(payload).hexdigest()
    assert got_gc == EXPECTED_NCBI_TCAG_18_SHA256


def test_lazy_transformers_import():
    code = "import sys, parallax.engine; assert 'transformers' not in sys.modules"
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_t3di_high3_conf_bit_packing_roundtrip():
    states = np.arange(20, dtype=np.uint8)
    confs = np.linspace(0.0, 1.0, 20, dtype=np.float32)
    codes = (1 + np.clip(np.rint(confs * 6.0).astype(np.int32), 0, 6)).astype(np.uint8)
    packed = (states & np.uint8(0x1F)) | (codes << np.uint8(5))
    assert np.array_equal(packed & np.uint8(0x1F), states)
    assert np.all((packed >> np.uint8(5)) >= 1)
    assert np.all((packed >> np.uint8(5)) <= 7)


def test_two_sided_layer2_exact_symmetry():
    rng = np.random.default_rng(17)
    seqs = [rng.integers(0, 20, size=int(rng.integers(50, 260)), dtype=np.uint8) for _ in range(80)]
    off = np.zeros(len(seqs) + 1, dtype=np.int64)
    for i, s in enumerate(seqs):
        off[i + 1] = off[i] + len(s)
    aa = np.concatenate(seqs)
    s3 = rng.integers(0, 20, size=len(aa), dtype=np.uint8)
    rvq_z = np.zeros(len(aa), dtype=np.uint16)
    cb_z = np.zeros((4, 16, 20), dtype=np.float32)
    lens = np.diff(off).astype(np.int32)
    pi = np.arange(0, 40, dtype=np.int32)
    pj = np.arange(40, 80, dtype=np.int32)
    l_qt = solve_yu_altschul_batch_fast(pi, pj, np.zeros(40, np.int32), lens[pi], off, aa, off, aa, rvq_z, cb_z, BLOSUM62_NATS, AA_BG_PROBS, 1.0, True)
    l_tq = solve_yu_altschul_batch_fast(pj, pi, np.zeros(40, np.int32), lens[pj], off, aa, off, aa, rvq_z, cb_z, BLOSUM62_NATS, AA_BG_PROBS, 1.0, True)
    assert float(np.max(np.abs(l_qt - l_tq))) == 0.0
    t_qt = compute_symmetric_bartlett_tau_3di_pairs(pi, pj, np.zeros(40, np.int32), lens[pi], off, s3, off, s3, True)
    t_tq = compute_symmetric_bartlett_tau_3di_pairs(pj, pi, np.zeros(40, np.int32), lens[pj], off, s3, off, s3, True)
    assert float(np.max(np.abs(t_qt - t_tq))) == 0.0
