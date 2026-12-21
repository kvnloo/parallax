"""Unit tests for resolve_model_dir(): flat & nested tarballs, traversal/link rejection,
SHA-256 mismatch cleanup, loose v0.11.0-v0.12.0 cache recovery, and read-only cache fallback.
"""
from __future__ import annotations

import hashlib
import io
import os
import stat
import tarfile
from pathlib import Path

import pytest

from parallax import engine as eng


def _make_tar_gz(dst: Path, entries: list[tuple[str, bytes | None, int, str | None]]) -> str:
    with tarfile.open(dst, "w:gz") as tf:
        for name, payload, mtype, linkname in entries:
            ti = tarfile.TarInfo(name=name)
            ti.type = mtype
            if linkname is not None:
                ti.linkname = linkname
                tf.addfile(ti)
            elif mtype == tarfile.DIRTYPE:
                tf.addfile(ti)
            else:
                data = payload or b""
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    return hashlib.sha256(dst.read_bytes()).hexdigest()


def _model_entries(prefix: str = "") -> list[tuple[str, bytes | None, int, str | None]]:
    files = ["esm3di.pt", "config.json", "codebooks.npz", "t5_config.json", "alp_dual_v11.json"]
    return [(f"{prefix}{fn}", f"dummy-{fn}".encode(), tarfile.REGTYPE, None) for fn in files]


def test_resolve_model_dir_flat_and_nested_tarballs(tmp_path, monkeypatch):
    """Both flat (live parallax_prostt5_v11.tar.gz) and nested archives extract atomically into cache_model."""
    monkeypatch.delenv("PARALLAX_MODEL_DIR", raising=False)
    for layout, prefix in [("flat", ""), ("nested", "parallax_prostt5_v11/")]:
        arc = tmp_path / f"model_{layout}.tar.gz"
        sha = _make_tar_gz(arc, _model_entries(prefix))
        cache_dir = tmp_path / f"cache_{layout}"
        monkeypatch.setenv("PARALLAX_CACHE_DIR", str(cache_dir))
        monkeypatch.setattr(eng, "DEFAULT_MODEL_URL", arc.as_uri())
        monkeypatch.setattr(eng, "DEFAULT_MODEL_SHA256", sha)

        mdir = eng.resolve_model_dir(None, quiet=True)
        assert mdir == cache_dir / eng.DEFAULT_MODEL_NAME
        assert (mdir / "esm3di.pt").read_bytes() == b"dummy-esm3di.pt"
        assert (mdir / "t5_config.json").is_file()
        assert sorted(p.name for p in cache_dir.iterdir()) == [eng.DEFAULT_MODEL_NAME]


def test_resolve_model_dir_rejects_traversal_and_links_and_cleans_up(tmp_path, monkeypatch):
    """Path traversal (../evil), absolute paths, symlinks, and hardlinks must fail closed and leave no temp files."""
    monkeypatch.delenv("PARALLAX_MODEL_DIR", raising=False)
    bad_cases = [
        ("traversal", [("../evil.txt", b"x", tarfile.REGTYPE, None)]),
        ("abs_path", [("/etc/evil.txt", b"x", tarfile.REGTYPE, None)]),
        ("symlink", [("esm3di.pt", None, tarfile.SYMTYPE, "/etc/passwd")]),
        ("hardlink", [("esm3di.pt", None, tarfile.LNKTYPE, "other.pt")]),
    ]
    for label, entries in bad_cases:
        arc = tmp_path / f"bad_{label}.tar.gz"
        sha = _make_tar_gz(arc, entries)
        cache_dir = tmp_path / f"cache_{label}"
        monkeypatch.setenv("PARALLAX_CACHE_DIR", str(cache_dir))
        monkeypatch.setattr(eng, "DEFAULT_MODEL_URL", arc.as_uri())
        monkeypatch.setattr(eng, "DEFAULT_MODEL_SHA256", sha)
        with pytest.raises(ValueError):
            eng.resolve_model_dir(None, quiet=True)
        assert list(cache_dir.iterdir()) == []


def test_resolve_model_dir_sha256_mismatch_cleans_up(tmp_path, monkeypatch):
    """SHA-256 mismatch must raise RuntimeError and remove the temporary tarball."""
    monkeypatch.delenv("PARALLAX_MODEL_DIR", raising=False)
    arc = tmp_path / "model_badsha.tar.gz"
    _make_tar_gz(arc, _model_entries(""))
    cache_dir = tmp_path / "cache_badsha"
    monkeypatch.setenv("PARALLAX_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(eng, "DEFAULT_MODEL_URL", arc.as_uri())
    monkeypatch.setattr(eng, "DEFAULT_MODEL_SHA256", "0" * 64)

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        eng.resolve_model_dir(None, quiet=True)
    assert list(cache_dir.iterdir()) == []


def test_resolve_model_dir_recovers_loose_legacy_cache_without_downloading(tmp_path, monkeypatch):
    """Loose files left in cache_dir by broken 0.11.0-0.12.0 extraction are migrated cleanly without network access."""
    monkeypatch.delenv("PARALLAX_MODEL_DIR", raising=False)
    cache_dir = tmp_path / "cache_loose"
    cache_dir.mkdir()
    for fn in ("esm3di.pt", "config.json", "codebooks.npz", "t5_config.json", "alp_dual_v11.json"):
        (cache_dir / fn).write_bytes(f"loose-{fn}".encode())

    def _boom(*args, **kwargs):
        raise AssertionError("urlretrieve must NOT be called when recovering loose cache!")

    monkeypatch.setenv("PARALLAX_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(eng.urllib.request, "urlretrieve", _boom)

    mdir = eng.resolve_model_dir(None, quiet=True)
    assert mdir == cache_dir / eng.DEFAULT_MODEL_NAME
    assert (mdir / "esm3di.pt").read_bytes() == b"loose-esm3di.pt"
    assert not (cache_dir / "esm3di.pt").exists()


def test_resolve_model_dir_readonly_loose_cache_fallback(tmp_path, monkeypatch):
    """If a loose cache dir is read-only, recover gracefully by returning cache_dir without raising."""
    if os.geteuid() == 0:
        pytest.skip("root bypasses POSIX read-only directory mode bits")
    monkeypatch.delenv("PARALLAX_MODEL_DIR", raising=False)
    cache_dir = tmp_path / "cache_ro"
    cache_dir.mkdir()
    for fn in ("esm3di.pt", "config.json", "codebooks.npz", "t5_config.json"):
        (cache_dir / fn).write_bytes(b"ok")
    cache_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        monkeypatch.setenv("PARALLAX_CACHE_DIR", str(cache_dir))
        mdir = eng.resolve_model_dir(None, quiet=True)
        assert mdir == cache_dir
    finally:
        cache_dir.chmod(stat.S_IRWXU)


def test_resolve_model_dir_interrupted_loose_migration_self_heals(tmp_path, monkeypatch):
    """If a previous run was interrupted after moving some small files, the next call finishes migration without downloading."""
    monkeypatch.delenv("PARALLAX_MODEL_DIR", raising=False)
    cache_dir = tmp_path / "cache_interrupted"
    cache_model = cache_dir / eng.DEFAULT_MODEL_NAME
    cache_model.mkdir(parents=True)
    # config.json already moved into cache_model; remaining files still in parent (weights not yet moved!)
    (cache_model / "config.json").write_bytes(b"cfg")
    for fn in ("codebooks.npz", "t5_config.json", "esm3di.pt"):
        (cache_dir / fn).write_bytes(f"p-{fn}".encode())

    def _boom(*args, **kwargs):
        raise AssertionError("urlretrieve must NOT be called when resuming loose migration!")

    monkeypatch.setenv("PARALLAX_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(eng.urllib.request, "urlretrieve", _boom)

    mdir = eng.resolve_model_dir(None, quiet=True)
    assert mdir == cache_model
    for fn in ("config.json", "codebooks.npz", "t5_config.json", "esm3di.pt"):
        assert (cache_model / fn).is_file()
        assert not (cache_dir / fn).exists()


def test_resolve_model_dir_concurrent_loose_cache_recovery(tmp_path, monkeypatch):
    """Multiple concurrent threads/processes recovering a loose cache must all converge without downloading or broken paths."""
    import concurrent.futures

    monkeypatch.delenv("PARALLAX_MODEL_DIR", raising=False)

    def _boom(*args, **kwargs):
        raise AssertionError("urlretrieve must NOT be called during concurrent loose recovery!")

    monkeypatch.setattr(eng.urllib.request, "urlretrieve", _boom)

    for r in range(25):
        cache_dir = tmp_path / f"race_{r}"
        cache_dir.mkdir()
        for fn in ("esm3di.pt", "config.json", "codebooks.npz", "t5_config.json"):
            (cache_dir / fn).write_bytes(f"v-{fn}".encode())
        monkeypatch.setenv("PARALLAX_CACHE_DIR", str(cache_dir))
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(lambda _: eng.resolve_model_dir(None, quiet=True), range(8)))
        expected = cache_dir / eng.DEFAULT_MODEL_NAME
        assert all(p == expected for p in results)
        for fn in ("esm3di.pt", "config.json", "codebooks.npz", "t5_config.json"):
            assert (expected / fn).is_file()


def test_resolve_model_dir_nonempty_incomplete_target_dir(tmp_path, monkeypatch):
    """If cache_model already exists non-empty without weights, extraction fills it in place without nesting."""
    monkeypatch.delenv("PARALLAX_MODEL_DIR", raising=False)
    arc = tmp_path / "model_flat.tar.gz"
    sha = _make_tar_gz(arc, _model_entries(""))
    cache_dir = tmp_path / "cache_nonempty"
    target = cache_dir / eng.DEFAULT_MODEL_NAME
    target.mkdir(parents=True)
    (target / "stale.tmp").write_bytes(b"leftover")

    monkeypatch.setenv("PARALLAX_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(eng, "DEFAULT_MODEL_URL", arc.as_uri())
    monkeypatch.setattr(eng, "DEFAULT_MODEL_SHA256", sha)

    mdir = eng.resolve_model_dir(None, quiet=True)
    assert mdir == target
    assert (target / "esm3di.pt").read_bytes() == b"dummy-esm3di.pt"
    assert sorted(p.name for p in cache_dir.iterdir()) == [eng.DEFAULT_MODEL_NAME]
