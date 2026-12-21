"""Inference schedule for bfloat16 T5 encoder-only states with relative attention.

All matrix multiplies, SDPA choices, input lengths and real-valued formulas
are unchanged. The encoder shares one attention bias within a forward and is
enabled only after passing a load-time bitwise twin self-test against the
installed HuggingFace T5EncoderModel.
"""
from __future__ import annotations

import ctypes as ct
import functools
import math
import os
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F


def supported(device, dtype):
    """Capability guard for the narrow bfloat16 T5 encoder (no hardcoded version pins)."""
    if not str(device).startswith("cuda") or dtype != torch.bfloat16:
        return False
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 8


def make_config(raw):
    from transformers import T5Config
    c = T5Config(**raw)
    valid = (
        getattr(c, "_experts_implementation", None) is None
        and not c.is_decoder
        and not c.is_encoder_decoder
        and not c.use_cache
        and c.model_type == "t5"
        and not c.is_gated_act
        and c.feed_forward_proj == "relu"
        and c.dense_act_fn == "relu"
        and not c.output_attentions
        and not c.output_hidden_states
        and c.return_dict
        and 0 <= c.dropout_rate <= 1
        and c.num_layers > 0
        and c.num_heads > 0
        and c.d_kv > 0
        and c.d_model > 0
        and c.d_ff > 0
        and c.vocab_size > 0
        and c.relative_attention_num_buckets >= 4
        and c.relative_attention_num_buckets % 2 == 0
        and c.relative_attention_max_distance > c.relative_attention_num_buckets // 4
        and math.isfinite(c.layer_norm_epsilon)
        and c.layer_norm_epsilon > 0
    )
    if not valid:
        return None
    c._attn_implementation = "sdpa"
    return c


def _torch_rms_ref(x, gamma, eps):
    var = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
    y = x * torch.rsqrt(var + eps)
    return gamma * y.to(gamma.dtype)


def _try_normalize(x, gamma, eps):
    if (
        torch.is_grad_enabled()
        or not x.is_cuda
        or x.device != gamma.device
        or x.dtype != torch.bfloat16
        or gamma.dtype != x.dtype
        or x.shape[-1] != 1024
        or gamma.shape != (1024,)
        or not x.is_contiguous()
        or not gamma.is_contiguous()
        or x.is_neg()
        or gamma.is_neg()
        or (x.data_ptr() | gamma.data_ptr()) & 7
        or not (16 * 1024 <= x.numel() < (1 << 29))
        or not (math.isfinite(eps) and eps > 0.0)
        or x.device.index != torch.cuda.current_device()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    fn = _rms_kernel(x.device.index)
    if fn is None:
        return None
    y = torch.empty_like(x)
    err = fn(
        x.numel() // 1024, x.data_ptr(), gamma.data_ptr(), y.data_ptr(),
        float(eps), torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError(f"RMS normalization launch failed (CUDA error {err})")
    return y


@functools.lru_cache(maxsize=8)
def _rms_kernel(dev_idx: int = 0):
    if os.environ.get("PARALLAX_DISABLE_RMS1024", "").strip().lower() in ("1", "true", "yes"):
        return None
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability(dev_idx)
    if major < 8:
        return None
    from ._native_loader import load_native_cuda_lib
    lib = load_native_cuda_lib()
    fn = getattr(lib, "parallax_cuda_rms1024", None) if lib is not None else None
    if fn is None:
        return None
    fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_float, ct.c_void_p]
    fn.restype = ct.c_int
    try:
        dev = torch.device(f"cuda:{dev_idx}")
        gen = torch.Generator(device="cpu").manual_seed(2026)
        eps = 1e-6
        with torch.cuda.device(dev), torch.no_grad():
            g = torch.randn(1024, generator=gen, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16).contiguous()
            for rows in (16, 17, 19, 33, 4096):
                x = torch.randn((rows, 1024), generator=gen, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16).contiguous()
                if rows == 16:
                    x[0].zero_()
                    x[1].fill_(-0.0)
                    x[2].fill_(1e-37)
                    x[3].fill_(1e18)
                    x[4, 0] = float("inf")
                    x[5, 0] = float("-inf")
                    x[6, 0] = float("nan")
                y_ref = _torch_rms_ref(x, g, eps)
                y_cu = torch.empty_like(x)
                err = fn(rows, x.data_ptr(), g.data_ptr(), y_cu.data_ptr(), float(eps), torch.cuda.current_stream().cuda_stream)
                if err != 0:
                    return None
                ref_u = y_ref.view(torch.uint16)
                cu_u = y_cu.view(torch.uint16)
                both_nan = torch.isnan(y_ref) & torch.isnan(y_cu)
                if not bool(torch.all((ref_u == cu_u) | both_nan).item()):
                    return None
    except Exception:
        return None
    return fn


class _Norm(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(cfg.d_model))
        self.epsilon = cfg.layer_norm_epsilon

    def forward(self, x):
        values = _try_normalize(x, self.weight, self.epsilon)
        if values is not None:
            return values
        return _torch_rms_ref(x, self.weight, self.epsilon)


class _Projection(nn.Linear):
    def forward(self, x, storage=None):
        if storage is None:
            return super().forward(x)
        m = x.numel() // self.in_features
        y = storage[:m * self.out_features].view(m, self.out_features)
        torch.mm(x.view(m, self.in_features), self.weight.t(), out=y)
        return y.view(*x.shape[:-1], self.out_features)


def _block_size(words):
    return ((words + 127) // 128) * 128


def _work_size(cfg, b, l):
    return _block_size(b * l * cfg.num_heads * cfg.d_kv), _block_size(b * l * cfg.d_ff)


def _projection_words(cfg, b, l):
    attention, wide = _work_size(cfg, b, l)
    return max(3 * attention, wide)


def _bias_words(cfg, b, l, full):
    return _block_size((1 if full else b) * cfg.num_heads * l * l)


class _Block(nn.Module):
    def __init__(self, c, first):
        super().__init__()
        self.config = c
        d, z = c.d_model, c.num_heads * c.d_kv
        att, ff = nn.Module(), nn.Module()
        self.layer = nn.ModuleList([att, ff])
        p = att.SelfAttention = nn.Module()
        p.q = _Projection(d, z, bias=False)
        p.k = _Projection(d, z, bias=False)
        p.v = _Projection(d, z, bias=False)
        p.o = nn.Linear(z, d, bias=False)
        if first:
            p.relative_attention_bias = nn.Embedding(c.relative_attention_num_buckets, c.num_heads)
        att.layer_norm = _Norm(c)
        q = ff.DenseReluDense = nn.Module()
        q.wi = _Projection(d, c.d_ff, bias=False)
        q.wo = nn.Linear(c.d_ff, d, bias=False)
        ff.layer_norm = _Norm(c)

    def forward(self, x, bias, storage=None):
        att, ff = self.layer
        p, up = att.SelfAttention, ff.DenseReluDense
        v = att.layer_norm(x)
        shape = (*v.shape[:-1], self.config.num_heads, self.config.d_kv)
        if storage is None:
            q, k, value = (m(v).view(shape).transpose(1, 2) for m in (p.q, p.k, p.v))
        else:
            count, _ = _work_size(self.config, *v.shape[:-1])
            q = p.q(v, storage[:count]).view(shape).transpose(1, 2)
            k = p.k(v, storage[count:2 * count]).view(shape).transpose(1, 2)
            value = p.v(v, storage[2 * count:3 * count]).view(shape).transpose(1, 2)
        h = F.scaled_dot_product_attention(
            q, k, value, attn_mask=bias, dropout_p=0.0, scale=1.0, is_causal=False,
        )
        del q, k, value
        h = h.transpose(1, 2).contiguous().reshape(*v.shape[:-1], -1)
        del v
        x = x + p.o(h)
        del h
        h = ff.layer_norm(x)
        h = F.relu(up.wi(h, storage), inplace=True)
        return x + up.wo(h.to(up.wo.weight.dtype))


class RelativeEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = self.config = cfg
        if c.is_decoder or c.model_type != "t5":
            raise ValueError("Expected an encoder-only T5 checkpoint")
        self.shared = nn.Embedding(c.vocab_size, c.d_model)
        s = self.encoder = nn.Module()
        s.embed_tokens = nn.Embedding(c.vocab_size, c.d_model)
        s.block = nn.ModuleList(_Block(c, i == 0) for i in range(c.num_layers))
        s.final_layer_norm = _Norm(c)

    def _work(self, shapes):
        param = self.shared.weight
        if (
            self.training
            or torch.is_grad_enabled()
            or not param.is_cuda
            or param.dtype != torch.bfloat16
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        capacity = max(
            (_projection_words(self.config, b, l) + _bias_words(self.config, b, l, all_real)
             for b, l, all_real in shapes),
            default=0,
        )
        return param.new_empty(capacity)

    def _bias(self, mask, dtype, where=None, all_real=None):
        c = self.config
        ar = torch.arange(mask.shape[1], device=mask.device, dtype=torch.long)
        rel = ar[None, :] - ar[:, None]
        half = c.relative_attention_num_buckets // 2
        sign_offset = (rel > 0).long() * half
        dist = rel.abs()
        exact = half // 2
        far = exact + (
            torch.log(dist.float() / exact)
            / math.log(c.relative_attention_max_distance / exact)
            * (half - exact)
        ).long()
        b = sign_offset + torch.where(dist < exact, dist, torch.minimum(far, torch.full_like(far, half - 1)))
        values = self.encoder.block[0].layer[0].SelfAttention.relative_attention_bias(b)
        bias = values.permute(2, 0, 1).unsqueeze(0)
        if where is None:
            if not mask.all():
                fill = max(torch.finfo(dtype).min, torch.finfo(bias.dtype).min)
                expanded = mask.bool()[:, None, None, :].expand(-1, 1, mask.shape[1], -1)
                bias = torch.where(expanded, bias, fill)
            return bias.contiguous()
        if all_real:
            return where.copy_(bias)
        fill = max(torch.finfo(dtype).min, torch.finfo(bias.dtype).min)
        expanded = mask.bool()[:, None, None, :].expand(-1, 1, mask.shape[1], -1)
        return torch.where(expanded, bias, bias.new_full((), fill), out=where)

    def forward(self, input_ids, attention_mask, _workspace=None):
        if self.training:
            raise RuntimeError("The inference-only T5 runner requires evaluation mode")
        x = self.encoder.embed_tokens(input_ids)
        if _workspace is None:
            scratch = None
            bias = self._bias(attention_mask, x.dtype)
        else:
            scratch, all_real = _workspace
            b, length = input_ids.shape
            offset = _projection_words(self.config, b, length)
            heads = self.config.num_heads
            width = heads * length * length
            copies = 1 if all_real else b
            where = scratch.narrow(0, offset, copies * width).view(copies, heads, length, length)
            bias = self._bias(attention_mask, x.dtype, where, all_real)
            scratch = scratch[:offset]
        for block in self.encoder.block:
            x = block(x, bias, scratch)
        return SimpleNamespace(last_hidden_state=self.encoder.final_layer_norm(x))


def _relative_cache_path(dev, n_buckets: int, max_dist: int, eps: float):
    import hashlib
    from importlib.metadata import version as _pkg_ver
    from pathlib import Path as _Path
    try:
        tf_ver = _pkg_ver("transformers")
    except Exception:
        tf_ver = "unknown"
    cc = torch.cuda.get_device_capability(dev)
    dname = torch.cuda.get_device_name(dev)
    src_sha = hashlib.sha256(_Path(__file__).read_bytes()).hexdigest()[:16]
    esm_p = _Path(__file__).with_name("esm3di.py")
    esm_sha = hashlib.sha256(esm_p.read_bytes()).hexdigest()[:16] if esm_p.is_file() else "none"
    cu_ver = getattr(torch.version, "cuda", None) or "none"
    cudnn_ver = torch.backends.cudnn.version() if hasattr(torch.backends, "cudnn") else None
    key = f"{torch.__version__}|{cu_ver}|{cudnn_ver}|{tf_ver}|{dname}|{cc}|{n_buckets}|{max_dist}|{eps!r}|{src_sha}|{esm_sha}"
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
    cdir = _Path(os.environ.get("PARALLAX_CACHE_DIR", str(_Path.home() / ".cache" / "parallax"))) / "native"
    return cdir / f"rel_enc_twin_{h}.ok", key


@functools.lru_cache(maxsize=8)
def verify_relative_encoder_bitwise(
    device_str: str,
    n_buckets: int,
    max_dist: int,
    eps: float,
    force_recheck: bool = False,
) -> bool:
    """Load-time bitwise twin self-test against stock HF T5EncoderModel (fails closed)."""
    if os.environ.get("PARALLAX_DISABLE_RELATIVE_ENCODER", "").strip().lower() in ("1", "true", "yes"):
        return False
    try:
        dev = torch.device(device_str)
        if not supported(dev, torch.bfloat16):
            return False
        cache_p, cache_key = _relative_cache_path(dev, n_buckets, max_dist, eps)
        if (not force_recheck) and cache_p.is_file():
            try:
                if cache_p.read_text().strip() == f"PASS:{cache_key}":
                    return True
            except OSError:
                pass
        from transformers import T5Config, T5EncoderModel
        tiny_raw = {
            "model_type": "t5",
            "vocab_size": 32,
            "d_model": 64,
            "d_kv": 16,
            "d_ff": 128,
            "num_layers": 2,
            "num_heads": 4,
            "relative_attention_num_buckets": int(n_buckets),
            "relative_attention_max_distance": int(max_dist),
            "dropout_rate": 0.0,
            "layer_norm_epsilon": float(eps),
            "dense_act_fn": "relu",
            "feed_forward_proj": "relu",
            "is_gated_act": False,
            "is_decoder": False,
            "is_encoder_decoder": False,
            "use_cache": False,
        }
        cfg = make_config(tiny_raw)
        if cfg is None:
            return False
        with torch.cuda.device(dev), torch.no_grad(), torch.random.fork_rng(devices=[dev]):
            torch.manual_seed(2026)
            ref = T5EncoderModel(T5Config(**tiny_raw)).to(device=dev, dtype=torch.bfloat16).eval()
            rel = RelativeEncoder(cfg).to(device=dev, dtype=torch.bfloat16).eval()
            rel.load_state_dict(ref.state_dict(), strict=True)
            ids_u = torch.randint(1, 30, (2, 34), device=dev, dtype=torch.long)
            am_u = torch.ones((2, 34), device=dev, dtype=torch.long)
            ids_p = torch.randint(1, 30, (2, 34), device=dev, dtype=torch.long)
            am_p = torch.ones((2, 34), device=dev, dtype=torch.long)
            am_p[0, 20:] = 0
            am_p[1, 29:] = 0
            work = rel._work([(2, 34, True), (2, 34, False)])
            if work is None:
                return False
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                y_ref_u = ref(input_ids=ids_u, attention_mask=am_u).last_hidden_state
                y_rel_u = rel(ids_u, am_u, _workspace=(work, True)).last_hidden_state
                y_ref_p = ref(input_ids=ids_p, attention_mask=am_p).last_hidden_state
                y_rel_p = rel(ids_p, am_p, _workspace=(work, False)).last_hidden_state
            del work, ref, rel
            ok = bool(torch.equal(y_ref_u, y_rel_u) and torch.equal(y_ref_p, y_rel_p))
            if ok:
                try:
                    cache_p.parent.mkdir(parents=True, exist_ok=True)
                    tmp_p = cache_p.with_name(f".{cache_p.name}.{os.getpid()}.tmp")
                    tmp_p.write_text(f"PASS:{cache_key}\n")
                    os.replace(tmp_p, cache_p)
                except OSError:
                    pass
            return ok
    except Exception:
        return False
