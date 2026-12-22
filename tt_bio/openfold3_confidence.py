"""OpenFold3 confidence heads (AF3 Algorithm 31) on Tenstorrent.

Ports ``aux_heads`` (PAE / PDE / pLDDT / distogram / experimentally_resolved) to device,
reusing the gated 4-block confidence ``Pairformer`` (``aux_heads.pairformer_embedding.
pairformer_stack``) for the confidence trunk's pair channel, and the Protenix-v2
``ConfidenceHead`` discipline (z-embedding + output heads host-fp32).

Hybrid confidence Pairformer (precision-motivated split):

  * **z-path on device (bf16, HiFi4 + fp32 dest acc)** -- the heavy pair compute
    (TriangleMultiplication / TriangleAttention / Transition on [N, N, 128]). Gates at
    zij_conf PCC 0.99624 vs the reference.
  * **s-path on host (fp32)** -- LN + AttentionPairBias + Transition on [N, 384]. The
    confidence Pairformer receives the trunk's raw final single ``si_trunk`` at ~196k
    magnitude (the reference passes it with NO glue/LayerNorm, unlike the trunk's own
    Pairformer which starts each cycle at s~187 via the s-glue). At 196k, bf16
    (resolution ~1024) corrupts the small per-block s-updates and the attention amplifies
    the error across the 4 blocks; the plddt / experimentally_resolved LayerNorm then
    strips the dominant residual and exposes the corruption. Running the s-path in fp32
    on host (fed the per-block device z for the pair bias) recovers it -- the s-track is
    light ([N, 384] attention) and the device keeps the heavy pair compute.

The host AttentionPairBias uses the reference formula (q scaled by 1/sqrt(c_hidden),
pair bias = ``linear_z(LN_z(z))`` with no further scaling), matching the fp32 golden.

The OF3 confidence Pairformer block layout is bit-identical to the trunk's
``pairformer_stack`` block (c_z=128, 4 tri-att heads, 16 attn-pair-bias heads,
c_hidden_pair_bias=24, c_s=384), so ``remap_pairformer_stack`` + ``Pairformer`` build it
with no new primitive code. The output heads differ from Protenix's layout (OF3 pLDDT /
resolved are a flat ``[N_tok, 23 * c_out]`` linear -> ``masked_select`` to atoms; PDE /
distogram symmetrise as ``L(z) + L(z).T``; distogram reads the trunk pair, not the
confidence-Pairformer output), so they are ported here rather than reused.

Validated vs the real OF3 reference golden
(``~/of3_ref_out.pkl["intermediates"]["confidence_heads_real"]``, captured by
``scripts/of3_confidence_golden.py``); see ``tests/test_openfold3_confidence.py`` for
per-head PCC.
"""
from tt_bio.envflags import env_flag

import math
import os

import torch
import torch.nn.functional as F
import ttnn

from .tenstorrent import (Pairformer, TraceScratch, _PROGRAM_CACHE_GEN,
                          accurate_softmax_site, device_generation, download,
                          dram_rise, k1_linear, trace_region_size,
                          triatt_sdpa_hifi_site)
from .openfold3_weights import remap_pairformer_stack

# aux_heads.pairformer_embedding distance bins (config.model_config).
_MIN_BIN, _MAX_BIN, _NO_BIN, _INF = 3.25, 50.75, 39, 1e8
_MAX_ATOMS_PER_TOKEN = 23
# Confidence pairformer dims (config.model_config.heads.pairformer_embedding.pairformer
# + attn_pair_bias: c_s=384, c_z=128, c_s_input=449, 16 attn-pair-bias heads, head_dim 24).
_C_S, _C_Z, _C_S_INPUT = 384, 128, 449
_APB_HEADS, _APB_HEAD_DIM = 16, 24
_BLK = "pairformer_embedding.pairformer_stack.blocks.%d."
# The device weights `forward_device` applies, as `_wd` will ask for them: (key, transpose,
# fp32). They are uploaded in `__init__` rather than on first use, because the optimizer's
# parameter set comes from `walk_device_weights`, the walk runs after a forward, and the forward
# it runs is INFERENCE -- which takes the host s-path and never calls `_wd`. So the cache these
# five heads live in was empty at every walk, and `aux_heads.distogram.linear.weight`, 2.8431 %
# of OpenFold3's squared gradient norm on its own, was absent from every optimizer this port has
# ever built. The weight was always on the card; nothing ever handed it to the tape.
#
# transpose=True is a Linear's weight, False a LayerNorm's gain or bias. The fp32 column is
# `_ln(..., fp32=True)` for the two atom heads and the bf16 pair track for the rest, which is
# the split the LayerNorm docstring below argues for on magnitude.
_DEVICE_HEAD_WEIGHTS = (
    ("pairformer_embedding.linear_i.weight", True, False),
    ("pairformer_embedding.linear_j.weight", True, False),
    ("pairformer_embedding.linear_distance.weight", True, False),
    ("distogram.linear.weight", True, False),
    ("pae.layer_norm.weight", False, False),
    ("pae.layer_norm.bias", False, False),
    ("pae.linear.weight", True, False),
    ("pde.layer_norm.weight", False, False),
    ("pde.layer_norm.bias", False, False),
    ("pde.linear.weight", True, False),
    ("plddt.layer_norm.weight", False, True),
    ("plddt.layer_norm.bias", False, True),
    ("plddt.linear.weight", True, True),
    ("experimentally_resolved.layer_norm.weight", False, True),
    ("experimentally_resolved.layer_norm.bias", False, True),
    ("experimentally_resolved.linear.weight", True, True),
)

# Which s-track the host-tensor entry point runs. "host" is torch fp32 and is
# what inference gates against; "device" is the differentiable one. Training
# does not read this -- it calls forward_device directly.
_S_PATH_DEFAULT = "host"
PACK_D2H = False
CONF_DIST_FUSE = False
CONF_SLICE_D2H = False


class OF3ConfidenceHead:
    """OF3 AF3-family confidence heads (device z-path + host-fp32 s-path).

    Args:
        aux_state_dict: ``aux_heads`` sub-state-dict (keys stripped of ``aux_heads.``).
        device: ttnn device.
        compute_kernel_config: HiFi4 + fp32 dest acc.
    """

    def __init__(self, aux_state_dict, device, compute_kernel_config):
        import re

        self._w = dict(aux_state_dict)
        self.dev = device
        self.compute_kernel_config = compute_kernel_config

        _pf_prefix = "pairformer_embedding.pairformer_stack"
        pf_sd = remap_pairformer_stack(self._w, prefix=_pf_prefix)
        _blk = re.compile(rf"^{re.escape(_pf_prefix)}\.blocks\.(\d+)\.")
        n_blocks = 1 + max(int(_blk.match(k).group(1)) for k in self._w if _blk.match(k))
        b0z = _BLK % 0 + "pair_stack."
        tri_att_n_heads = self._w[b0z + "tri_att_start.linear_z.weight"].shape[0]
        tri_att_head_dim = self._w[b0z + "tri_att_start.mha.linear_q.weight"].shape[0] // tri_att_n_heads
        apb0 = _BLK % 0 + "attn_pair_bias."
        att_n_heads = self._w[apb0 + "linear_z.weight"].shape[0]
        att_head_dim = self._w[apb0 + "mha.linear_q.weight"].shape[0] // att_n_heads
        # Pairformer holds the z-path sub-modules (and the s-path sub-modules, used by the
        # device path; the host path runs the s-track in fp32 via _host_s_block).
        # scale_pair_bias=True pre-bakes sqrt(d) into the TOKEN bias, which is what
        # AttentionPairBias needs to add it unscaled; tri_att_scale_pair_bias=False keeps the
        # TRIANGLE bias unbaked, which is what TriangleAttention needs for the same
        # convention. Both triangle attentions here are on the z-path this head's pae/pde
        # logits read, so the flag that fixes the s-track must not reach them.
        self.pf = Pairformer(n_blocks, tri_att_head_dim, tri_att_n_heads,
                             att_head_dim, att_n_heads, True, pf_sd, compute_kernel_config,
                             scale_pair_bias=True,
                             tri_att_scale_pair_bias=False,
                             fp32_softmax=True,
                             accurate_softmax=accurate_softmax_site("openfold3.confidence"),
                             # Default ON: the fused route moves no coordinate (this head runs
                             # after sampling) and at 730 tokens on Wormhole it takes 14 s off
                             # a 184 s fold (spd-of3 ab11c, 5 samples x 4 blocks).
                             tri_att_sdpa_hifi=triatt_sdpa_hifi_site("openfold3.confidence", True),
                             s_fp32_residual=True)
        self.n_blocks = n_blocks

        bins = torch.linspace(_MIN_BIN, _MAX_BIN, _NO_BIN, dtype=torch.float32)
        self._squared_bins = bins ** 2
        self._upper = torch.cat([self._squared_bins[1:], self._squared_bins.new_tensor([_INF])])
        # No `materialize_device_weights()` here: inference takes the host s-path and never
        # reads them, so uploading in `__init__` was 16 `from_torch` per fold for nothing. The
        # training adapter materialises them before its walk (`train/openfold3.py`).

    # The host path reads every weight through these three, so setting `_dtype` to
    # torch.float64 runs it in float64 WITHOUT a second implementation. PROTOCOL SS3c
    # wants a float64 reference that is not another approximation; the cheapest way to
    # be sure of that is for the reference and the shipped path to be one function.
    _dtype = torch.float32

    def _g(self, k):
        return self._w[k].to(self._dtype)

    def _bias(self, k):
        return self._w[k].to(self._dtype) if k in self._w else 0.0

    def _bw(self, i, name):
        return self._w[(_BLK % i) + name].to(self._dtype)

    def _pair_bias_device(self, z_d, i, N):
        """Block ``i``'s attention-pair bias, LN_z + linear_z in fp32 on device -> host [H, N, N]."""
        pfx = (_BLK % i) + "attn_pair_bias."
        f32 = ttnn.float32
        z32 = ttnn.typecast(z_d, f32)
        zn = ttnn.layer_norm(z32, weight=self._wd(pfx + "layer_norm_z.weight", False, f32),
                             bias=self._wd(pfx + "layer_norm_z.bias", False, f32), epsilon=1e-5,
                             compute_kernel_config=self.compute_kernel_config)
        ttnn.deallocate(z32)
        b = ttnn.linear(zn, self._wd(pfx + "linear_z.weight", True, f32),
                        compute_kernel_config=self.compute_kernel_config)
        ttnn.deallocate(zn)
        out = torch.Tensor(download(b)).float().reshape(N, N, _APB_HEADS).permute(2, 0, 1)
        ttnn.deallocate(b)
        return out

    def _host_s_block(self, s, z_host, i, s_mask=None, bias=None):
        """One host-fp32 s-path block: AttentionPairBias + Transition (reference formula).

        ``s`` is [N, c_s] fp32; ``z_host`` is the device-computed [N, N, c_z] pair for this
        block (brought host-side for the pair-bias LN+linear, which must match the
        reference's no-sqrt-scaling formula), unless ``bias`` [H, N, N] is passed already
        computed (:meth:`_pair_bias_device`). Returns the updated ``s``.

        ``s_mask`` is the reference's ``single_mask`` as a [N] float, or None. Upstream's
        AttentionPairBias adds ``inf * (mask - 1)`` to the scores over the key axis and its
        SwiGLUTransition multiplies its output by the mask; both are reproduced here.
        """
        pfx = "attn_pair_bias."
        a = F.layer_norm(s, (_C_S,), self._bw(i, pfx + "layer_norm_a.weight"),
                         self._bw(i, pfx + "layer_norm_a.bias"))
        if bias is None:
            zn = F.layer_norm(z_host, (_C_Z,), self._bw(i, pfx + "layer_norm_z.weight"),
                              self._bw(i, pfx + "layer_norm_z.bias"))
            bias = F.linear(zn, self._bw(i, pfx + "linear_z.weight")).permute(2, 0, 1)  # [H, N, N]
        q = F.linear(a, self._bw(i, pfx + "mha.linear_q.weight"),
                     self._bw(i, pfx + "mha.linear_q.bias"))
        k = F.linear(a, self._bw(i, pfx + "mha.linear_k.weight"))
        v = F.linear(a, self._bw(i, pfx + "mha.linear_v.weight"))
        N = a.shape[0]
        q = q.view(N, _APB_HEADS, _APB_HEAD_DIM).permute(1, 0, 2) / math.sqrt(_APB_HEAD_DIM)
        k = k.view(N, _APB_HEADS, _APB_HEAD_DIM).permute(1, 0, 2)
        v = v.view(N, _APB_HEADS, _APB_HEAD_DIM).permute(1, 0, 2)
        scores = torch.einsum("hqd,hkd->hqk", q, k) + bias
        if s_mask is not None:
            scores = scores + (s_mask.reshape(1, 1, N) - 1.0) * 1e9
        o = torch.einsum("hqk,hkd->hqd", F.softmax(scores, dim=-1), v)
        o = o.permute(1, 0, 2).reshape(N, _APB_HEADS * _APB_HEAD_DIM)
        g = torch.sigmoid(F.linear(a, self._bw(i, pfx + "mha.linear_g.weight")))
        o = F.linear(o * g, self._bw(i, pfx + "mha.linear_o.weight"))
        s = s + o
        # single_transition (SwiGLU)
        tpfx = "single_transition."
        xn = F.layer_norm(s, (_C_S,), self._bw(i, tpfx + "layer_norm.weight"),
                          self._bw(i, tpfx + "layer_norm.bias"))
        t = F.silu(F.linear(xn, self._bw(i, tpfx + "swiglu.linear_a.weight"))) * \
            F.linear(xn, self._bw(i, tpfx + "swiglu.linear_b.weight"))
        t = F.linear(t, self._bw(i, tpfx + "linear_out.weight"))
        if s_mask is not None:
            t = t * s_mask.reshape(-1, 1)
        s = s + t
        return s


    # ------------------------------------------------------------------
    # Device path. Everything from the trunk outputs to the head logits is a
    # ttnn verb, so a tape following those verbs carries a confidence-loss
    # gradient back into the trunk. The host path below is the same arithmetic
    # with the s-track in torch fp32; it is kept for inference and it SEVERS
    # the graph, which is why training does not get to choose it.
    # ------------------------------------------------------------------

    def _wd(self, key, transpose=True, dtype=None):
        """Upload one weight once (TILE), cached. ``transpose`` for a Linear."""
        dtype = dtype or ttnn.bfloat16
        cache = self.__dict__.setdefault("_wd_cache", {})
        v = cache.get((key, transpose, dtype))
        if v is None:
            if key not in self._w:
                return None
            w = self._w[key].float()
            v = ttnn.from_torch(w.t().contiguous() if transpose else w,
                                layout=ttnn.TILE_LAYOUT, device=self.dev, dtype=dtype)
            cache[(key, transpose, dtype)] = v
            # A weight minted after `materialize_device_weights` ran is one the walk that
            # built the optimizer could not have seen, so it will train no matter what the
            # tape does. That is exactly the failure this table exists to close, and it comes
            # back the moment a caller hands `forward_device` an activation dtype the table
            # did not predict. Recorded rather than raised: raising would break the fp32
            # survey arms that legitimately pass float32 z. `late_device_weights()` is the
            # check, and the gradient measurement asserts it is empty.
            if self.__dict__.get("_wd_materialized"):
                self.__dict__.setdefault("_wd_late", []).append((key, transpose, str(dtype)))
        return v

    def materialize_device_weights(self):
        """Upload the heads' device weights now, so a walk can find them.

        Returns the number uploaded. `walk_device_weights` is what the optimizer's parameter
        set is built from and it only sees tensors a module is already holding, so a weight
        this head uploads lazily inside `forward_device` does not exist when the walk runs.
        Inference takes the host s-path and never calls `_wd` at all, which is why the cache
        was empty every time.
        """
        n = 0
        for key, transpose, fp32 in _DEVICE_HEAD_WEIGHTS:
            if self._wd(key, transpose, ttnn.float32 if fp32 else None) is not None:
                n += 1
        self._wd_materialized = True
        return n

    def late_device_weights(self):
        """Device weights minted after :meth:`materialize_device_weights`, as (key, transpose,
        dtype). Non-empty means the optimizer's parameter set is missing one."""
        return list(self.__dict__.get("_wd_late", ()))

    def _release_pf_traces(self, dev=None):
        traces = self.__dict__.get("_pf_traces")
        if traces:
            for tr in traces.values():
                if dev is not None and tr.get("tid") is not None:
                    try:
                        ttnn.release_trace(dev, tr["tid"])
                    except Exception:
                        pass
                for k in ("s", "z", "pm", "am"):
                    t = tr.get(k)
                    if t is not None and t.is_allocated():
                        ttnn.deallocate(t)
                out = tr.get("out")
                if out is not None:
                    for t in out:
                        if t is not None and t.is_allocated():
                            ttnn.deallocate(t)
            traces.clear()
        scratch = self.__dict__.pop("_pf_trace_scratch", None)
        if scratch is not None:
            try:
                scratch.release()
            except Exception:
                pass

    def _pf_traced(self, s_in, z_in, pm_d, attn_d):
        dev = z_in.device()
        gen = device_generation()
        pc_gen = _PROGRAM_CACHE_GEN[0]
        if self.__dict__.get("_pf_trace_gen") != (gen, pc_gen):
            self._release_pf_traces(dev if self.__dict__.get("_pf_trace_gen", (None,))[0] == gen else None)
            self._pf_trace_gen = (gen, pc_gen)
            self.__dict__.pop("_pf_trace_warm", None)
        key = (gen, pc_gen, tuple(s_in.shape), s_in.dtype, tuple(z_in.shape), z_in.dtype,
               pm_d is not None, attn_d is not None)
        traces = self.__dict__.setdefault("_pf_traces", {})
        failed = self.__dict__.setdefault("_pf_trace_failed", set())
        if key in failed:
            return self.pf(s_in, z_in, pm_d, attn_d, attn_d)
        tr = traces.get(key)
        if tr is not None:
            ttnn.copy(s_in, tr["s"])
            ttnn.copy(z_in, tr["z"])
            if pm_d is not None:
                ttnn.copy(pm_d, tr["pm"])
            if attn_d is not None:
                ttnn.copy(attn_d, tr["am"])
            ttnn.execute_trace(dev, tr["tid"], cq_id=0, blocking=False)
            s_out, z_out = tr["out"]
            return ttnn.clone(s_out), ttnn.clone(z_out)
        warm = self.__dict__.setdefault("_pf_trace_warm", {})
        warm[key] = warm.get(key, 0) + 1
        if warm[key] < 2:
            return self.pf(s_in, z_in, pm_d, attn_d, attn_d)
        if traces:
            self._release_pf_traces(dev)
        s_buf = z_buf = pm_buf = am_buf = None
        try:
            scratch = self.__dict__.get("_pf_trace_scratch")
            if scratch is None or scratch.dev is not dev:
                scratch = self._pf_trace_scratch = TraceScratch(dev)
            s_buf = ttnn.clone(s_in)
            z_buf = ttnn.clone(z_in)
            pm_buf = ttnn.clone(pm_d) if pm_d is not None else None
            am_buf = ttnn.clone(attn_d) if attn_d is not None else None
            def _probe():
                return self.pf(ttnn.clone(s_buf), ttnn.clone(z_buf), pm_buf, am_buf, am_buf)
            ttnn.synchronize_device(dev)
            out_p, rise = dram_rise(dev, _probe)
            need = rise + rise // 4 + scratch.CHUNK
            held = {}
            def _cap():
                held["out"] = self.pf(ttnn.clone(s_buf), ttnn.clone(z_buf), pm_buf, am_buf, am_buf)
            tids = scratch.capture(need, max(need, 6 * need // 4), [_cap], settle=lambda: None)
            if tids is None:
                raise RuntimeError(f"no DRAM hole of {need >> 20} MiB for conf_pf_trace")
            traces[key] = dict(tid=tids[0], s=s_buf, z=z_buf, pm=pm_buf, am=am_buf, out=held["out"])
            print(f"[conf_pf_trace] captured rise={rise>>20}MiB need={need>>20}MiB", flush=True)
            return out_p
        except Exception as exc:
            for _b in (s_buf, z_buf, pm_buf, am_buf):
                if _b is not None and _b.is_allocated():
                    try:
                        ttnn.deallocate(_b)
                    except Exception:
                        pass
            print(f"[conf_pf_trace] capture refused ({type(exc).__name__}): {str(exc).splitlines()[0][:220]}", flush=True)
            failed.add(key)
            return self.pf(s_in, z_in, pm_d, attn_d, attn_d)

    def _lin(self, x, key):
        w = self._wd(key, dtype=x.dtype if x.dtype == ttnn.float32 else None)
        return ttnn.linear(x, w, compute_kernel_config=self.compute_kernel_config)

    def distogram_device(self, z_d):
        """The trunk distogram L(z) + L(z).T on the card in fp32, read back as host [N, N, 64]: half
        the bytes of the [N, N, 128] trunk pair it replaces, and no host matmul."""
        N = int(z_d.shape[-2])
        zt = ttnn.typecast(z_d, ttnn.float32)
        # k1_linear: ttnn's own plan on Wormhole put single logits 64 off float64 (dgram_check, .113).
        dl = k1_linear(zt, self._wd("distogram.linear.weight", dtype=ttnn.float32),
                       compute_kernel_config=self.compute_kernel_config, dtype=ttnn.float32)
        ttnn.deallocate(zt)
        dt = ttnn.permute(dl, (0, 2, 1, 3))
        sym = ttnn.add(dl, dt)
        ttnn.deallocate(dt); ttnn.deallocate(dl)
        out = torch.Tensor(download(sym)).float().reshape(N, N, -1)
        ttnn.deallocate(sym)
        return out

    def _ln(self, x, prefix, fp32=False):
        """One head LayerNorm. ``fp32`` casts the input and the gain first.

        The two atom heads need it and the pair heads do not, and the reason is the
        magnitude of what they normalise. ``si_trunk`` reaches the confidence head raw,
        at absmax 2.28e5 with a per-row std of 1.6e4, so the variance a LayerNorm sums
        is of order 3e8; in bf16 that sum keeps 8 mantissa bits and the reciprocal
        square root it feeds is what the pLDDT logits ARE. The pair track arrives at
        absmax 1.1e3 and has no such problem. Measured: bf16 throughout puts
        plddt_logits at 2.44e-01 relative L2 against the host fp32 path, over the
        PROTOCOL SS3d 5.0e-02 per-tensor bar, while the pair heads read 6.2e-03 (pae)
        and 3.3e-03 (distogram) on the same run.
        """
        dt = ttnn.float32 if fp32 else None
        if fp32 and x.dtype != ttnn.float32:
            x = ttnn.typecast(x, ttnn.float32)
        return ttnn.layer_norm(x, weight=self._wd(prefix + ".layer_norm.weight", False, dt),
                               bias=self._wd(prefix + ".layer_norm.bias", False, dt),
                               epsilon=1e-5, compute_kernel_config=self.compute_kernel_config)

    def _distance_bins(self, repr_x_pred, onehot=False):
        """AF3 Algorithm 31 line 3's distance bin of every token pair, in ``self._dtype``.

        ``onehot`` gives the reference's [N, N, no_bin] one-hot, ``(d2 > lower) & (d2 < upper)``.
        Otherwise the bin index [N, N], with ``no_bin`` for a pair in no bin (on or below the first
        edge, or exactly on an edge, where both strict comparisons fail): the bins tile the line,
        so a one-hot row times a weight is the weight row this index picks."""
        x = repr_x_pred.to(self._dtype)
        d = None
        if not onehot and x.dim() == 2 and x.dtype == torch.float32 and x.device.type == "cpu":
            import numpy as _np
            xn = x.detach().numpy()
            dx = xn[:, 0:1] - xn[:, 0:1].T
            dy = xn[:, 1:2] - xn[:, 1:2].T
            dz = xn[:, 2:3] - xn[:, 2:3].T
            d2 = dx * dx + dy * dy + dz * dz
            d = _np.sqrt(d2)
            inv_step = _np.float32((_NO_BIN - 1) / (_MAX_BIN - _MIN_BIN))
            kc = _np.ceil((d - _np.float32(_MIN_BIN)) * inv_step).astype(_np.int32) - 1
            _np.clip(kc, 0, _NO_BIN - 1, out=kc)
            lon = self._squared_bins.numpy()
            upn = self._upper.numpy()
            kc -= (d2 <= lon[kc]) & (kc > 0)
            kc += (d2 >= upn[kc]) & (kc < _NO_BIN - 1)
            ok = (d2 > lon[kc]) & (d2 < upn[kc])
            return torch.from_numpy(_np.where(ok, kc, _np.int32(_NO_BIN)))
        if x.dim() == 2 and x.dtype == torch.float32:
            d = torch.cdist(x.unsqueeze(0), x.unsqueeze(0),
                            compute_mode="donot_use_mm_for_euclid_dist").squeeze(0)
            d2 = d.square()
        else:
            d2 = torch.sum((x[..., None, :] - x[..., None, :, :]) ** 2, dim=-1)    # [N, N]
        lo, up = self._squared_bins.to(d2.dtype), self._upper.to(d2.dtype)
        if onehot:
            return ((d2[..., None] > lo) & (d2[..., None] < up)).to(self._dtype)
        k = torch.searchsorted(lo, d2.contiguous(), right=False) - 1              # lo[k] < d2 <= lo[k+1]
        ok = (k >= 0) & (d2 < up[k.clamp(min=0)])
        return torch.where(ok, k, torch.full_like(k, _NO_BIN))

    def distance_onehot(self, repr_x_pred):
        """The AF3 Algorithm 31 line-3 distance one-hot, host -> device.

        It is built on the host and uploaded as a CONSTANT, and that is a property of
        the loss rather than a shortcut: the confidence head is trained on a rolled-out
        structure that upstream detaches, so no gradient flows to ``repr_x_pred``. The
        one-hot is exact in bf16 (it is 0 and 1), so the upload costs no accuracy.
        """
        oh = self._distance_bins(repr_x_pred.float(), onehot=True).float()
        return ttnn.from_torch(oh.unsqueeze(0), layout=ttnn.TILE_LAYOUT, device=self.dev,
                               dtype=ttnn.bfloat16)

    def _run_cde_fuse(self, z_tr_d, li_d, lj_d, repr_x_pred, N):
        from .of3_cond_fuse import conf_dist_embed_add
        from .tenstorrent import is_wormhole
        if is_wormhole():
            return None
        cde_cache = getattr(self, "_cde_cache", None)
        if cde_cache is None:
            pe = "pairformer_embedding."
            tab = torch.cat([self._g(pe + "linear_distance.weight").t().float(),
                             torch.zeros(1, _C_Z)])
            tab_d = ttnn.from_torch(tab.reshape(1, -1).contiguous(), dtype=ttnn.bfloat16,
                                    layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
            lo_up = torch.zeros(1, 128, dtype=torch.float32)
            lo_up[0, :_NO_BIN] = self._squared_bins.float()
            lo_up[0, 64:64 + _NO_BIN] = self._upper.float()
            lo_up_d = ttnn.from_torch(lo_up, dtype=ttnn.float32,
                                      layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
            cde_cache = (tab_d, lo_up_d)
            self._cde_cache = cde_cache
        tab_d, lo_up_d = cde_cache
        xp = torch.zeros(1, N * 4, dtype=torch.float32)
        xp.view(N, 4)[:, :3] = repr_x_pred.detach().float().cpu()
        x_d = ttnn.from_torch(xp, dtype=ttnn.float32,
                              layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
        z_out = conf_dist_embed_add(x_d, tab_d, lo_up_d, z_tr_d, li_d, lj_d, no_bin=_NO_BIN)
        ttnn.deallocate(x_d)
        return z_out

    def _z_embed_device(self, shared, si_input, repr_x_pred, use_zij_trunk_embedding=True):
        """AF3 Algorithm 31 lines 1-3 on device for one sample, bf16 [1, N, N, c_z].

        The host path's sums in the host path's order, in fp32, rounded to bf16 once as its
        upload did: the trunk pair is the fold's own device tensor (``shared["zij_trunk_d"]``, the
        bf16 the host copy came from), the two ``si_input`` projections are computed on the host in
        fp32 and go up once per fold, and the distance term is the linear_distance weight row of
        each pair's bin, looked up on device. Per sample only the bin indices cross, 4 B a pair
        where the host path uploaded the whole 128-channel pair. ``ttnn.embedding`` only takes a
        bf16 table, so the fp32 table goes up as a bf16 head and the bf16 of its remainder, looked
        up separately and summed in fp32: 16 mantissa bits, well under the final bf16 rounding."""
        cde_fuse = os.environ["TT_BIO_OF3_CONF_DIST_FUSE"] == "1" if "TT_BIO_OF3_CONF_DIST_FUSE" in os.environ else bool(CONF_DIST_FUSE)
        bf16_fast = env_flag("TT_BIO_OF3_CONF_Z_BF16", False) or cde_fuse
        acc_dt = ttnn.bfloat16 if bf16_fast else ttnn.float32
        N = int(si_input.shape[0])
        if "z_ij_d" not in shared:
            up = lambda x, **kw: ttnn.from_torch(x.contiguous(), dtype=acc_dt, device=self.dev, **kw)
            pe = "pairformer_embedding."
            li = F.linear(si_input, self._g(pe + "linear_i.weight"))
            lj = F.linear(si_input, self._g(pe + "linear_j.weight"))
            tables_d = getattr(self, "_dist_tables_d", None)
            if tables_d is None:
                table = torch.cat([self._g(pe + "linear_distance.weight").t().float(),
                                   torch.zeros(1, _C_Z)])                             # row no_bin = no bin
                hi = table.to(torch.bfloat16)
                lo = (table - hi.float()).to(torch.bfloat16)
                bf = lambda x: ttnn.from_torch(x.contiguous(), dtype=ttnn.bfloat16, device=self.dev,
                                               layout=ttnn.ROW_MAJOR_LAYOUT)
                tables_d = (bf(hi), bf(lo))
                self._dist_tables_d = tables_d
            shared["z_ij_d"] = (up(li.reshape(1, N, 1, _C_Z), layout=ttnn.TILE_LAYOUT),
                                up(lj.reshape(1, 1, N, _C_Z), layout=ttnn.TILE_LAYOUT),
                                tables_d)
        li_d, lj_d, tables_d = shared["z_ij_d"]
        if cde_fuse and use_zij_trunk_embedding and _NO_BIN == 39 and _C_Z == 128 and N > 0 and N % 32 == 0:
            z_out = self._run_cde_fuse(shared["zij_trunk_d"], li_d, lj_d, repr_x_pred, N)
            if z_out is not None:
                return z_out
        k = self._distance_bins(repr_x_pred).reshape(1, N * N).to(torch.int32)
        k_d = ttnn.from_torch(k, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
        if bf16_fast:
            # Stay in bf16 with hi-only table (~4x less DRAM traffic vs fp32 hi+lo path).
            z = (ttnn.add(shared["zij_trunk_d"], li_d) if use_zij_trunk_embedding
                 else ttnn.add(ttnn.multiply(shared["zij_trunk_d"], 0.0), li_d))
            z = ttnn.add_(z, lj_d)
            e = ttnn.embedding(k_d, tables_d[0], layout=ttnn.ROW_MAJOR_LAYOUT,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(k_d)
            et = ttnn.to_layout(ttnn.reshape(e, (1, N, N, _C_Z)), ttnn.TILE_LAYOUT)
            ttnn.deallocate(e)
            z = ttnn.add_(z, et)
            ttnn.deallocate(et)
            return z
        z = ttnn.typecast(shared["zij_trunk_d"], acc_dt)
        if not use_zij_trunk_embedding:
            z = ttnn.multiply_(z, 0.0)
        z = ttnn.add_(ttnn.add_(z, li_d), lj_d)
        for table_d in tables_d:
            e = ttnn.embedding(k_d, table_d, layout=ttnn.ROW_MAJOR_LAYOUT,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)             # [1, N*N, c_z]
            et = ttnn.to_layout(ttnn.reshape(e, (1, N, N, _C_Z)), ttnn.TILE_LAYOUT)
            ttnn.deallocate(e)
            e32 = ttnn.typecast(et, acc_dt)
            ttnn.deallocate(et)
            z = ttnn.add_(z, e32)
            ttnn.deallocate(e32)
        ttnn.deallocate(k_d)
        zb = ttnn.typecast(z, ttnn.bfloat16)
        ttnn.deallocate(z)
        return zb

    def forward_device(self, si_input_d, si_trunk_d, zij_trunk_d, oh_d,
                       use_zij_trunk_embedding=True, pair_mask_d=None, attn_mask_d=None):
        """Confidence forward with every tensor on device. The training entry point.

        Shapes are batched-by-one so the shipped ``PairformerLayer`` takes them unchanged:
        ``si_input_d`` [1, N, 449], ``si_trunk_d`` [1, N, 384], ``zij_trunk_d``
        [1, N, N, 128], ``oh_d`` [1, N, N, 39] from :meth:`distance_onehot`.

        Two outputs differ in LAYOUT from the host path, and neither loses information.
        ``plddt_logits`` and ``experimentally_resolved_logits`` come back as
        [1, N_tok, 23 * c_out] rather than gathered to [N_atom, c_out]: the gather is
        ``masked_select`` on a fixed per-batch mask, which on device is either a
        one-hot matmul the size of the token axis squared or a row-major round trip,
        and it buys nothing -- a loss that reads the padded layout with the atom mask
        as its weight computes the same number. :meth:`forward` does the gather for
        inference, where the [N_atom, c_out] shape is what the caller wants.
        """
        N = int(zij_trunk_d.shape[-2])
        pe = "pairformer_embedding."
        z = zij_trunk_d if use_zij_trunk_embedding else ttnn.multiply(zij_trunk_d, 0.0)
        # Out-of-place: zij_trunk_d is the trunk's own output and the distogram head
        # reads it again below. An in-place add here would corrupt both.
        z = ttnn.add(z, ttnn.reshape(self._lin(si_input_d, pe + "linear_i.weight"),
                                     (1, N, 1, _C_Z)))
        z = ttnn.add(z, ttnn.reshape(self._lin(si_input_d, pe + "linear_j.weight"),
                                     (1, 1, N, _C_Z)))
        z = ttnn.add(z, self._lin(oh_d, pe + "linear_distance.weight"))

        # The reference masks this Pairformer (single_mask=repr_x_mask,
        # pair_mask=token_mask outer token_mask); running it unmasked lets every padded token
        # into every k-axis reduction and every softmax key axis, which is the whole of
        # aux_heads' A18 failure (perf/of3t_auxfind/). Both default to None, so the shipped
        # default is unchanged and every existing caller computes the same function.
        #
        # These two masks are the whole repair, which is not obvious: upstream also zeroes both
        # transitions' output on padded positions (_mask_trans, base_blocks.py:453) and the
        # shipped PairformerLayer masks neither. It does not matter. Both transitions are
        # pointwise over the token axis, so that write only ever lands on padded positions, and
        # every op that mixes tokens is masked here. Measured, not argued: upstream 0.4.3 in
        # float64 with _mask_trans=False against the same tree with it True differs by 7.4e+02
        # on the padded rows of z and EXACTLY 0.0 on the real block, on all five heads
        # (perf/of3t_auxfind/arm_p.json, arm P).
        s, z = self.pf(si_trunk_d, z, pair_mask_d, attn_mask_d, attn_mask_d)

        dlog = self._lin(zij_trunk_d, "distogram.linear.weight")
        distogram_logits = ttnn.add(dlog, ttnn.permute(dlog, (0, 2, 1, 3)))
        pae_logits = self._lin(self._ln(z, "pae"), "pae.linear.weight")
        plog = self._lin(self._ln(z, "pde"), "pde.linear.weight")
        pde_logits = ttnn.add(plog, ttnn.permute(plog, (0, 2, 1, 3)))
        plddt_logits = self._lin(self._ln(s, "plddt", fp32=True), "plddt.linear.weight")
        resolved_logits = self._lin(self._ln(s, "experimentally_resolved", fp32=True),
                                    "experimentally_resolved.linear.weight")
        return {
            "plddt_logits": plddt_logits,
            "experimentally_resolved_logits": resolved_logits,
            "pae_logits": pae_logits,
            "pde_logits": pde_logits,
            "distogram_logits": distogram_logits,
            "si_conf": s,
            "zij_conf": z,
        }

    def _forward_device_infer(self, si_input, si_trunk, zij_trunk, repr_x_pred,
                              max_atom_per_token_mask, use_zij_trunk_embedding=True,
                              token_mask=None, shared=None, return_pair=False, bin_vectors=None,
                              need_resolved=True):
        """Fast device-s inference path (lever `conf_dev_s`): runs all 4 confidence Pairformer
        blocks and heads on device (~145 ms at 512 tokens vs ~380 ms for host s-path), reuses
        resident trunk device tensors when provided in `shared`, projects pae/pde on device via
        `bin_vectors`, and skips distogram when `shared` already carries it (including None)."""
        if shared is None:
            shared = {}
        N = int(repr_x_pred.shape[0])
        to_bf16 = lambda x: ttnn.from_torch(
            x.float().contiguous(), layout=ttnn.TILE_LAYOUT, device=self.dev, dtype=ttnn.bfloat16)
        si_in_src = shared.get("si_input_d")
        si_tr_src = shared.get("si_trunk_d")
        z_tr_src = shared.get("zij_trunk_d")
        shared_addrs = {t.buffer_address() for t in (si_in_src, si_tr_src, z_tr_src)
                        if t is not None and t.is_allocated()}
        own = []
        if si_in_src is not None and int(si_in_src.shape[1]) == N:
            si_in_d = si_in_src
        else:
            # Upload host-padded si_input when N != shape[1]: ttnn.pad on TILE_LAYOUT within
            # existing padded_shape aliases the shared buffer and leaves ragged tails unzeroed.
            si_in_d = to_bf16(si_input.unsqueeze(0)); own.append(si_in_d)
        if si_tr_src is None:
            si_tr_d = to_bf16(si_trunk.unsqueeze(0)); own.append(si_tr_d)
        elif int(si_tr_src.shape[1]) != N:
            # Pad in ROW_MAJOR so padded rows [n_tok:N] are strictly zeroed and the resulting
            # TILE buffer never aliases shared["si_trunk_d"] across S>1 samples.
            rm = ttnn.to_layout(si_tr_src, ttnn.ROW_MAJOR_LAYOUT)
            pad_rm = ttnn.pad(rm, [(0, 0), (0, N - int(si_tr_src.shape[1])), (0, 0)], value=0.0)
            ttnn.deallocate(rm)
            si_tr_d = ttnn.to_layout(pad_rm, ttnn.TILE_LAYOUT)
            ttnn.deallocate(pad_rm)
            own.append(si_tr_d)
        else:
            # PairformerStack can deallocate its input `s` on masked/padded paths; keep
            # the caller-shared resident trunk tensor alive across multi-sample calls (S>1).
            si_tr_d = ttnn.clone(si_tr_src); own.append(si_tr_d)
        z_tr_d = z_tr_src
        if z_tr_d is None or int(z_tr_d.shape[1]) != N:
            z_tr_d = to_bf16(zij_trunk.unsqueeze(0)); own.append(z_tr_d)

        pe = "pairformer_embedding."
        z = None
        if ((os.environ["TT_BIO_OF3_CONF_DIST_FUSE"] == "1" if "TT_BIO_OF3_CONF_DIST_FUSE" in os.environ else bool(CONF_DIST_FUSE))
                and use_zij_trunk_embedding and _NO_BIN == 39 and _C_Z == 128
                and N > 0 and N % 32 == 0):
            li = ttnn.reshape(self._lin(si_in_d, pe + "linear_i.weight"), (1, N, 1, _C_Z))
            lj = ttnn.reshape(self._lin(si_in_d, pe + "linear_j.weight"), (1, 1, N, _C_Z))
            z = self._run_cde_fuse(z_tr_d, li, lj, repr_x_pred, N)
            ttnn.deallocate(li); ttnn.deallocate(lj)
        if z is None:
            table_d = self.__dict__.get("_dist_table_bf16_d")
            if table_d is None:
                table = torch.cat([self._g(pe + "linear_distance.weight").t().float(),
                                   torch.zeros(1, _C_Z)])
                table_d = ttnn.from_torch(table.contiguous(), dtype=ttnn.bfloat16,
                                          device=self.dev, layout=ttnn.ROW_MAJOR_LAYOUT)
                self._dist_table_bf16_d = table_d
            k_idx = self._distance_bins(repr_x_pred).reshape(1, N * N).to(torch.int32)
            k_d = ttnn.from_torch(k_idx, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
            e_d = ttnn.embedding(k_d, table_d, layout=ttnn.ROW_MAJOR_LAYOUT,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(k_d)
            ld = ttnn.to_layout(ttnn.reshape(e_d, (1, N, N, _C_Z)), ttnn.TILE_LAYOUT)
            ttnn.deallocate(e_d)
            z0 = z_tr_d if use_zij_trunk_embedding else ttnn.multiply(z_tr_d, 0.0)
            li = ttnn.reshape(self._lin(si_in_d, pe + "linear_i.weight"), (1, N, 1, _C_Z))
            z = ttnn.add(z0, li); ttnn.deallocate(li)
            if z0 is not z_tr_d:
                ttnn.deallocate(z0)
            lj = ttnn.reshape(self._lin(si_in_d, pe + "linear_j.weight"), (1, 1, N, _C_Z))
            z = ttnn.add_(z, lj); ttnn.deallocate(lj)
            z = ttnn.add_(z, ld); ttnn.deallocate(ld)

        pm_d = attn_d = None
        if token_mask is not None:
            tm = torch.as_tensor(token_mask).reshape(-1).float()
            pm_d = to_bf16((tm[:, None] * tm[None, :]).reshape(1, N, N))
            attn_d = to_bf16(((1.0 - tm) * -1e9).reshape(1, 1, 1, N))

        if env_flag("TT_BIO_OF3_CONF_PF_TRACE", False) and trace_region_size() > 0:
            s, z_out = self._pf_traced(si_tr_d, z, pm_d, attn_d)
        else:
            s, z_out = self.pf(si_tr_d, z, pm_d, attn_d, attn_d)
        if z.is_allocated() and z_out.buffer_address() != z.buffer_address():
            ttnn.deallocate(z)
        z = z_out
        if pm_d is not None:
            ttnn.deallocate(pm_d); ttnn.deallocate(attn_d)

        if "distogram" not in shared:
            shared["distogram"] = self.distogram_device(z_tr_d)
        distogram_logits = shared["distogram"]

        # Atom heads (fp32 LN + fp32 linear, exact match to forward_device)
        s_ln_p = self._ln(s, "plddt", fp32=True)
        plddt_d = self._lin(s_ln_p, "plddt.linear.weight"); ttnn.deallocate(s_ln_p)
        res_d = None
        if need_resolved:
            s_ln_r = self._ln(s, "experimentally_resolved", fp32=True)
            res_d = self._lin(s_ln_r, "experimentally_resolved.linear.weight"); ttnn.deallocate(s_ln_r)
        if (s.is_allocated() and s.buffer_address() not in shared_addrs
                and (not si_tr_d.is_allocated() or s.buffer_address() != si_tr_d.buffer_address())):
            ttnn.deallocate(s)

        # Pair heads (pae / pde, reduced on device in bf16 when bin_vectors provided;
        # enqueue all device projections before downloading so device runs without mid-head stalls)
        if bin_vectors is not None:
            bv_f = bin_vectors.float().contiguous()
            bv_key = (tuple(bv_f.shape), bv_f.numpy().tobytes())
            bv_cache = self.__dict__.setdefault("_bin_vec_bf16_cache", {})
            w_d = bv_cache.get(bv_key)
            if w_d is None or not w_d.is_allocated():
                w_d = ttnn.from_torch(bv_f.reshape(1, 1, *bv_f.shape),
                                      layout=ttnn.TILE_LAYOUT, device=self.dev, dtype=ttnn.bfloat16)
                if len(bv_cache) > 16:
                    for old_t in bv_cache.values():
                        if old_t.is_allocated():
                            ttnn.deallocate(old_t)
                    bv_cache.clear()
                bv_cache[bv_key] = w_d
            proj_d = {}
            for h in ("pae", "pde"):
                zn = self._ln(z, h, fp32=False)
                lg = self._lin(zn, h + ".linear.weight"); ttnn.deallocate(zn)
                if h == "pde":
                    lt = ttnn.permute(lg, (0, 2, 1, 3))
                    sym = ttnn.add(lg, lt); ttnn.deallocate(lt); ttnn.deallocate(lg); lg = sym
                pr = ttnn.softmax(lg, dim=-1, numeric_stable=True,
                                   compute_kernel_config=self.compute_kernel_config)
                ttnn.deallocate(lg)
                proj_d[h] = ttnn.matmul(pr, w_d, compute_kernel_config=self.compute_kernel_config)
                ttnn.deallocate(pr)
            plddt_h = torch.Tensor(ttnn.to_torch(plddt_d)).float(); ttnn.deallocate(plddt_d)
            res_h = (torch.Tensor(ttnn.to_torch(res_d)).float() if res_d is not None else None)
            if res_d is not None:
                ttnn.deallocate(res_d)
            m = max_atom_per_token_mask.bool()
            plddt_logits = plddt_h.reshape(N * _MAX_ATOMS_PER_TOKEN, 50)[m]
            resolved_logits = (res_h.reshape(N * _MAX_ATOMS_PER_TOKEN, 2)[m]
                               if res_h is not None else None)
            import os as _os
            proj = {}
            _slice_d2h = _os.environ["TT_BIO_CONF_SLICE_D2H"] == "1" if "TT_BIO_CONF_SLICE_D2H" in _os.environ else bool(CONF_SLICE_D2H)
            _pack_d2h = (_os.environ["TT_BIO_CONF_PACK_D2H"] == "1" if "TT_BIO_CONF_PACK_D2H" in _os.environ else PACK_D2H)
            if _pack_d2h:
                from . import pack_cols as _pc
                packed_d = {}
                for h in ("pae", "pde"):
                    t_d = proj_d[h]
                    cols = int(t_d.shape[-1]) if h == "pae" else 1
                    w_pad = int(t_d.padded_shape[2])
                    rm = _pc.pack(t_d, cols)
                    if rm is not None:
                        ttnn.deallocate(t_d)
                        packed_d[h] = (rm, cols, w_pad)
                    else:
                        packed_d[h] = (t_d, None, w_pad)
                for h in ("pae", "pde"):
                    t_d, cols, w_pad = packed_d[h]
                    if cols is not None:
                        t_h = torch.Tensor(ttnn.to_torch(t_d)).float()
                        ttnn.deallocate(t_d)
                        proj[h] = t_h[:, :N * cols].reshape(N, N, cols)
                    else:
                        proj[h] = torch.Tensor(ttnn.to_torch(t_d)).float().reshape(N, N, -1)
                        ttnn.deallocate(t_d)
            else:
                for h in ("pae", "pde"):
                    t_d = proj_d[h]
                    if _slice_d2h and t_d.layout == ttnn.TILE_LAYOUT and len(t_d.shape) == 4 and int(t_d.shape[-1]) <= 2:
                        cols = int(t_d.shape[-1]) if h == "pae" else 1
                        rm = ttnn.untilize_with_unpadding(t_d, output_tensor_end=[0, int(t_d.shape[1]) - 1, int(t_d.shape[2]) - 1, cols - 1])
                        ttnn.deallocate(t_d)
                        t_d = rm
                    proj[h] = torch.Tensor(ttnn.to_torch(t_d)).float().reshape(N, N, -1)
                    ttnn.deallocate(t_d)
            zij_conf = (torch.Tensor(ttnn.to_torch(z)).float().reshape(N, N, _C_Z)
                        if return_pair else None)
            ttnn.deallocate(z)
            for t in own:
                if t.is_allocated() and t.buffer_address() not in shared_addrs:
                    ttnn.deallocate(t)
            return {
                "plddt_logits": plddt_logits,
                "experimentally_resolved_logits": resolved_logits,
                "pae_logits": None, "pde_logits": None,
                "pae_proj": proj["pae"], "pde_proj": proj["pde"][..., 0],
                "distogram_logits": distogram_logits,
                "si_conf": None, "zij_conf": zij_conf,
            }

        plddt_h = torch.Tensor(ttnn.to_torch(plddt_d)).float(); ttnn.deallocate(plddt_d)
        res_h = (torch.Tensor(ttnn.to_torch(res_d)).float() if res_d is not None else None)
        if res_d is not None:
            ttnn.deallocate(res_d)
        m = max_atom_per_token_mask.bool()
        plddt_logits = plddt_h.reshape(N * _MAX_ATOMS_PER_TOKEN, 50)[m]
        resolved_logits = (res_h.reshape(N * _MAX_ATOMS_PER_TOKEN, 2)[m]
                           if res_h is not None else None)

        z32 = ttnn.typecast(z, ttnn.float32)
        ln_pae = self._ln(z32, "pae", fp32=True)
        pae_d = self._lin(ln_pae, "pae.linear.weight"); ttnn.deallocate(ln_pae)
        pae_logits = torch.Tensor(ttnn.to_torch(pae_d)).float().reshape(N, N, -1); ttnn.deallocate(pae_d)
        ln_pde = self._ln(z32, "pde", fp32=True)
        plog_d = self._lin(ln_pde, "pde.linear.weight"); ttnn.deallocate(ln_pde)
        lt = ttnn.permute(plog_d, (0, 2, 1, 3))
        pde_d = ttnn.add(plog_d, lt); ttnn.deallocate(lt); ttnn.deallocate(plog_d)
        pde_logits = torch.Tensor(ttnn.to_torch(pde_d)).float().reshape(N, N, -1); ttnn.deallocate(pde_d)
        ttnn.deallocate(z32)
        zij_conf = (torch.Tensor(ttnn.to_torch(z)).float().reshape(N, N, _C_Z)
                    if return_pair else None)
        ttnn.deallocate(z)
        for t in own:
            if t.is_allocated() and t.buffer_address() not in shared_addrs:
                ttnn.deallocate(t)
        return {
            "plddt_logits": plddt_logits,
            "experimentally_resolved_logits": resolved_logits,
            "pae_logits": pae_logits, "pde_logits": pde_logits,
            "distogram_logits": distogram_logits,
            "si_conf": None, "zij_conf": zij_conf,
        }

    def forward(self, si_input, si_trunk, zij_trunk, repr_x_pred,
                max_atom_per_token_mask, use_zij_trunk_embedding=True,
                s_path=None, dtype=None, token_mask=None, single_mask=None, shared=None,
                return_pair=False, bin_vectors=None, need_resolved=True):
        """Confidence forward -> dict of head logits (host fp32) + the confidence
        Pairformer (si_conf, zij_conf).

        Inputs are host fp32 tensors:
            si_input:  [N_tok, 449]
            si_trunk:  [N_tok, 384]
            zij_trunk: [N_tok, N_tok, 128]
            repr_x_pred: [N_tok, 3]   representative atom coords per token
            max_atom_per_token_mask: [N_tok * 23] broadcast of token_mask to atom slots
            use_zij_trunk_embedding: reference eval-mode flag (True -> keep zij_trunk)
            token_mask: [N_tok] float/bool, or None. The reference passes
                ``pair_mask = token_mask outer token_mask`` into the confidence Pairformer;
                with None this runs unmasked, which is only equal to the reference when every
                token is real. Pass it whenever the token axis carries padding.
            single_mask: [N_tok], the reference's ``repr_x_mask``. Defaults to ``token_mask``.
            bin_vectors: [64, K] host fp32, fp32 inference only. The pae / pde heads then stay
                on the card through their softmax and come back as ``pae_proj`` [N, N, K] =
                softmax(pae) @ bin_vectors and ``pde_proj`` [N, N] = softmax(pde) @ column 0,
                instead of two [N, N, 64] fp32 logit tensors (134 MB at 512 tokens).
            shared: a dict the caller keeps across the samples of one fold (same trunk
                inputs); the sample-independent z-embedding and distogram are computed into
                it once. None computes them for this call alone.

        Returns:
            plddt_logits:                [N_atom, 50]
            experimentally_resolved_logits: [N_atom, 2]
            pae_logits:      [N_tok, N_tok, 64]
            pde_logits:      [N_tok, N_tok, 64]
            distogram_logits: [N_tok, N_tok, 64]
            si_conf:         [N_tok, 384]   (confidence Pairformer single, host-fp32)
            zij_conf:        [N_tok, N_tok, 128] (device z-path output); in fp32 inference
                             None unless ``return_pair`` (it is not otherwise pulled)
        """
        N = int(si_trunk.shape[0]) if si_trunk is not None else int(shared["si_trunk_d"].shape[1])
        self._dtype = dtype or torch.float32
        from . import tenstorrent as _T
        if (s_path is None and self._dtype == torch.float32 and _T.lever("conf_dev_s")):
            return self._forward_device_infer(
                si_input, si_trunk, zij_trunk, repr_x_pred, max_atom_per_token_mask,
                use_zij_trunk_embedding=use_zij_trunk_embedding, token_mask=token_mask,
                shared=shared, return_pair=return_pair, bin_vectors=bin_vectors,
                need_resolved=need_resolved)
        if (s_path or _S_PATH_DEFAULT) == "device":
            to_dev = lambda x, dt=ttnn.bfloat16: ttnn.from_torch(
                x.float().unsqueeze(0), layout=ttnn.TILE_LAYOUT, device=self.dev, dtype=dt)
            out = self.forward_device(
                to_dev(si_input), to_dev(si_trunk, ttnn.float32), to_dev(zij_trunk),
                self.distance_onehot(repr_x_pred),
                use_zij_trunk_embedding=use_zij_trunk_embedding)
            host = {k: torch.Tensor(ttnn.to_torch(v)).float() for k, v in out.items()}
            m = max_atom_per_token_mask.bool()
            for name, c_out in (("plddt_logits", 50), ("experimentally_resolved_logits", 2)):
                host[name] = host[name].reshape(N * _MAX_ATOMS_PER_TOKEN, c_out)[m]
            for name in ("pae_logits", "pde_logits", "distogram_logits", "zij_conf"):
                host[name] = host[name].reshape(N, N, -1)
            host["si_conf"] = host["si_conf"].reshape(N, _C_S)
            return host

        # --- z-embedding (host, AF3 Algorithm 31 lines 1-3) ---
        # The trunk terms are the same for every sample of a fold: `shared` carries them from the
        # first sample's call to the next (same ops on the same inputs, so the same bits).
        si_input, si_trunk = si_input.to(self._dtype), si_trunk.to(self._dtype)
        repr_x_pred = repr_x_pred.to(self._dtype)
        if shared is None:
            shared = {}
        # zij_trunk None: the trunk pair is shared["zij_trunk_d"], read back only by a host path.
        host_z = lambda: (zij_trunk if zij_trunk is not None else torch.Tensor(
            ttnn.to_torch(shared["zij_trunk_d"])).float().reshape(N, N, -1)).to(self._dtype)
        # In fp32 inference the pair never comes back to the host: each block's attention bias
        # (LN_z + linear_z, 16 channels) and the pae / pde heads run on device in fp32, and only
        # their outputs cross. The float64 reference keeps the whole pair on the host.
        device_pair = self._dtype == torch.float32
        to_dev = lambda x: ttnn.from_torch(x.float(), layout=ttnn.TILE_LAYOUT, device=self.dev,
                                           dtype=ttnn.bfloat16)
        if device_pair and shared.get("zij_trunk_d") is not None:
            z_d, z = self._z_embed_device(shared, si_input, repr_x_pred, use_zij_trunk_embedding), None
        else:
            if "z_trunk" not in shared:
                z = host_z() if use_zij_trunk_embedding else host_z() * 0.0
                shared["z_trunk"] = (
                    z
                    + F.linear(si_input, self._g("pairformer_embedding.linear_i.weight")).unsqueeze(-2)
                    + F.linear(si_input, self._g("pairformer_embedding.linear_j.weight")).unsqueeze(-3))
            z = shared["z_trunk"] + F.linear(self._distance_bins(repr_x_pred, onehot=True),
                                             self._g("pairformer_embedding.linear_distance.weight"))
            z_d = to_dev(z.unsqueeze(0))

        # The reference masks the confidence Pairformer; running it unmasked lets padded tokens
        # into every k-axis reduction and every softmax key axis. pair_mask goes to the two
        # triangle multiplications and to the pair transition's output, the additive -1e9
        # companion to the two triangle attentions, and single_mask to the host s-path.
        pm_d = attn_d = None
        s_mask = None
        if token_mask is not None:
            tm = torch.as_tensor(token_mask).reshape(-1).float()
            s_mask = (tm if single_mask is None
                      else torch.as_tensor(single_mask).reshape(-1).float())
            pm_d = to_dev((tm[:, None] * tm[None, :]).reshape(1, N, N))
            pm_u = ttnn.unsqueeze(pm_d, -1)
            attn_d = to_dev(((1.0 - tm) * -1e9).reshape(1, 1, 1, N))
        s = si_trunk.clone()
        zf = z
        for i, blk in enumerate(self.pf.blocks):
            u = blk.triangle_multiplication_start(z_d, pm_d); z_d = ttnn.add_(z_d, u); ttnn.deallocate(u)
            u = blk.triangle_multiplication_end(z_d, pm_d);   z_d = ttnn.add_(z_d, u); ttnn.deallocate(u)
            u = blk.triangle_attention_start(z_d, attn_d);    z_d = ttnn.add_(z_d, u); ttnn.deallocate(u)
            u = blk.triangle_attention_end(z_d, attn_d);      z_d = ttnn.add_(z_d, u); ttnn.deallocate(u)
            u = blk.transition_z(z_d)
            if pm_d is not None:
                u = ttnn.multiply_(u, pm_u)
            z_d = ttnn.add_(z_d, u); ttnn.deallocate(u)
            if device_pair:
                s = self._host_s_block(s, None, i, s_mask, bias=self._pair_bias_device(z_d, i, N))
            else:
                zf = torch.Tensor(ttnn.to_torch(z_d)).float().reshape(N, N, _C_Z)
                s = self._host_s_block(s, zf, i, s_mask)
        s_single = s

        # --- output heads (host fp32) ---
        # Distogram reads the TRUNK pair (reference: computed before the confidence
        # Pairformer), symmetrised as L(z) + L(z).T (no LayerNorm).
        if "distogram" not in shared:
            if device_pair and shared.get("zij_trunk_d") is not None:
                shared["distogram"] = self.distogram_device(shared["zij_trunk_d"])
            else:
                dlog = F.linear(host_z(), self._g("distogram.linear.weight"))
                shared["distogram"] = dlog + dlog.transpose(-2, -3)
        distogram_logits = shared["distogram"]

        if device_pair and bin_vectors is not None:
            z32 = ttnn.typecast(z_d, ttnn.float32)
            w_d = ttnn.from_torch(bin_vectors.float().reshape(1, 1, *bin_vectors.shape),
                                  layout=ttnn.TILE_LAYOUT, device=self.dev, dtype=ttnn.float32)
            proj = {}
            for h in ("pae", "pde"):
                lg = self._lin(self._ln(z32, h, fp32=True), h + ".linear.weight")
                if h == "pde":
                    lt = ttnn.permute(lg, (0, 2, 1, 3))
                    sym = ttnn.add(lg, lt)
                    ttnn.deallocate(lt); ttnn.deallocate(lg)
                    lg = sym
                pr = ttnn.softmax(lg, dim=-1, numeric_stable=True,
                                   compute_kernel_config=self.compute_kernel_config)
                ttnn.deallocate(lg)
                pj = ttnn.matmul(pr, w_d, compute_kernel_config=self.compute_kernel_config)
                ttnn.deallocate(pr)
                proj[h] = torch.Tensor(ttnn.to_torch(pj)).float().reshape(N, N, -1)
                ttnn.deallocate(pj)
            ttnn.deallocate(w_d)
            ttnn.deallocate(z32)
            zij_conf = (torch.Tensor(ttnn.to_torch(z_d)).float().reshape(N, N, _C_Z)
                        if return_pair else None)
            ttnn.deallocate(z_d)
            pae_logits = pde_logits = None
        elif device_pair:
            z32 = ttnn.typecast(z_d, ttnn.float32)
            pae_logits, plog = (
                torch.Tensor(ttnn.to_torch(self._lin(self._ln(z32, h, fp32=True), h + ".linear.weight")))
                .float().reshape(N, N, -1) for h in ("pae", "pde"))
            ttnn.deallocate(z32)
            zij_conf = (torch.Tensor(ttnn.to_torch(z_d)).float().reshape(N, N, _C_Z)
                        if return_pair else None)
            ttnn.deallocate(z_d)
        else:
            zij_conf = zf
            pae_logits = F.linear(
                F.layer_norm(zij_conf, (_C_Z,)) * self._g("pae.layer_norm.weight") + self._bias("pae.layer_norm.bias"),
                self._g("pae.linear.weight"))
            plog = F.linear(
                F.layer_norm(zij_conf, (_C_Z,)) * self._g("pde.layer_norm.weight") + self._bias("pde.layer_norm.bias"),
                self._g("pde.linear.weight"))
        if bin_vectors is None or not device_pair:
            pde_logits = plog + plog.transpose(-2, -3)

        plddt_logits = self._atom_head(s_single, "plddt", max_atom_per_token_mask, 50)
        exp_resolved_logits = self._atom_head(s_single, "experimentally_resolved",
                                              max_atom_per_token_mask, 2)

        return {
            "plddt_logits": plddt_logits,
            "experimentally_resolved_logits": exp_resolved_logits,
            "pae_logits": pae_logits,
            "pde_logits": pde_logits,
            "distogram_logits": distogram_logits,
            "si_conf": s_single,
            "zij_conf": zij_conf,
            **({"pae_proj": proj["pae"], "pde_proj": proj["pde"][..., 0]}
               if device_pair and bin_vectors is not None else {}),
        }

    def _atom_head(self, s_single, name, max_atom_per_token_mask, c_out):
        """pLDDT / experimentally_resolved: Linear(LN(s)) -> [N_tok, 23*c_out] -> reshape
        to [N_tok*23, c_out] -> masked_select to [N_atom, c_out]."""
        ln = F.layer_norm(s_single, (_C_S,)) * self._g(f"{name}.layer_norm.weight") \
            + self._bias(f"{name}.layer_norm.bias")
        logits = F.linear(ln, self._g(f"{name}.linear.weight"))  # [N_tok, 23*c_out]
        n_tok = s_single.shape[0]
        logits = logits.reshape(n_tok * _MAX_ATOMS_PER_TOKEN, c_out)
        return logits[max_atom_per_token_mask.bool()]  # [N_atom, c_out]
