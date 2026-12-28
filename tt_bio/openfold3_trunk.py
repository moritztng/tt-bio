"""OF3 trunk assembly device port (P8 -> P10 fully-device).

Assembles the OpenFold3 ``run_trunk`` (AF3 Algorithm 1 lines 1-14) end-to-end on device:

    m = msa_module_embedder(msa_feat, s_input)           # constant across cycles
    for cycle in range(num_cycles):                       # num_cycles = num_recycles+1 = 4
        z = z_init + linear_z(layer_norm_z(z))            # top-level z glue  (device code)
        z = z + template_embedder(template_feat, z)       # template embedder  (device)
        z = msa_module(m, z)                              # 4-block MSA module  (device)
        s = s_init + linear_s(layer_norm_s(s))            # top-level s glue  (device code)
        s, z = pairformer_stack(s, z, ...)                # 48-block Pairformer (device)
    return s, z                                           # s_trunk, z_trunk

s/z start at zeros; ``s_input``, ``s_init``, ``z_init`` come from the InputEmbedder
(already PCC-gated end-to-end in P7). The top-level ``linear_z``/``layer_norm_z``/
``linear_s``/``layer_norm_s`` are SEPARATE trunk weights (not the InputEmbedder's
linears): affine LayerNorms (eps=1e-5) + bias-free ``init="final"`` Linears
(128->128 and 384->384). ``OF3TrunkGlue`` is the device code landed in P8 tick 13 and
PCC-gated in isolation (PCC=1.00000 across all 4 cycles).

Fully-device scope (see docs/openfold3-port.md):
  - Top-level cycle glue (OF3TrunkGlue): GATED in isolation (PCC=1.00000) -- unchanged
    from P8 tick 13.
  - Template embedder: REAL device path (``TemplateEmbedder``, un-xfailed since the
    sub-tile head_dim=16 TriangleAttention fix landed, P8 tick 13 cont.: z_template
    PCC=0.99995). ``template_feat`` is host-precomputed mask products (constant across
    cycles, captured in the golden); the device part is the feature linears + pair_stack.
  - MSA module: REAL device path (``MSAModuleEmbedder`` -> ``MSAModule``, 4-block
    ``opm_first`` stack). The MSA pair_stack z-track is an INTRINSIC bf16
    ill-conditioning limit at OF3's activation magnitude (z_pcc ~0.75 over 4 blocks,
    root-caused P8 tick 17 -- NOT a kernel bug, NOT the softmax lever; the fp32-z-path
    fix is release-gated). The trunk accepts this degradation as a known, quantified
    real number and measures its propagation into s_trunk/z_trunk; it is NOT chased
    further here.
  - Assembled trunk (cycle glue + template + MSA + 48-block Pairformer, s AND z tracks,
    NO golden substitution): GATED on the real settled trunk distribution -- see
    tests/test_openfold3_trunk.py::test_of3_trunk_assembly_on_device for the actual
    s_trunk_pcc / z_trunk_pcc numbers (z_trunk drops from the P8 0.99936
    golden-substituted figure once the real, degraded MSA pair_stack feeds the
    Pairformer; the real number is reported by the test, not assumed).
"""
from __future__ import annotations
from tt_bio.envflags import env_flag

import os

PF_TRACE = False
PF_TRACE_SKIP_MASK = False

import os
import ttnn

from . import ops
from .tenstorrent import (Module, Pairformer, TraceScratch, _PROGRAM_CACHE_GEN,
                          accurate_softmax_site, device_generation, dram_rise,
                          msa_embed, trace_region_size, triatt_sdpa_hifi_site)
from .openfold3_weights import remap_pairformer_stack, is_openbind, _sub

# `m` up to this size stays on the chip for the whole trunk, up to this many tokens; past either, it
# waits on the host and every MSA block streams it up and back one depth chunk at a time. Most Galaxy
# chips sit on a PCIe Gen4 x1 link, where that round trip cost the served 835-token fold 26 s of a
# 66 s trunk (10,186 rows, 1.09 GB of m). 1.25 GiB holds every served alignment at that size. The
# token line is the largest size measured to fit with `m` at the cap (1184 tokens x 8,855 rows); at
# 1536 tokens the cycle's updated copy of a 1.34 GB `m` no longer fits on a 12 GiB Wormhole part.
M_KEEP_BYTES = 5 << 28
M_KEEP_MAX_TOKENS = 1184
from .openfold3_template import TemplateEmbedder
from .openfold3_msa_embedder import MSAModuleEmbedder, MSAModule


# OF3 pairformer_stack dims (config.model_config): c_hidden_pair_att=32, no_heads_pair=4,
# c_hidden_pair_bias=24, no_heads_pair_bias=16. transform_s=True.
_PF_DIMS = (32, 4, 24, 16)
_N_PAIRFORMER_BLOCKS = 48


class OF3TrunkGlue(Module):
    """OF3 top-level trunk cycle glue.

    z = z_init + linear_z(layer_norm_z(z_prev))   [128 -> 128, bias-free]
    s = s_init + linear_s(layer_norm_s(s_prev))   [384 -> 384, bias-free]

    Four weight-only ops (two affine LayerNorms, eps=1e-5; two bias-free
    ``init="final"`` Linears). These weights live at the top level of the OpenFold3
    checkpoint, separate from the InputEmbedder's ``linear_s``/``linear_z_i``/
    ``linear_z_j``. This is the genuinely-new device code in the trunk assembly.

    Inputs (device bf16):
        z_prev / s_prev: the previous cycle's Pairformer z / s output (zeros at c0).
        z_init / s_init: the InputEmbedder's constant single/pair init (broadcast-added).
    """

    def __init__(self, state_dict, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.ln_z_w = self.torch_to_tt("layer_norm_z.weight")
        self.ln_z_b = self.torch_to_tt("layer_norm_z.bias")
        self.w_linz = self.torch_to_tt("linear_z.weight")
        self.ln_s_w = self.torch_to_tt("layer_norm_s.weight")
        self.ln_s_b = self.torch_to_tt("layer_norm_s.bias")
        self.w_lins = self.torch_to_tt("linear_s.weight")

    def glue_z(self, z_prev, z_init):
        zn = ttnn.layer_norm(
            z_prev, weight=self.ln_z_w, bias=self.ln_z_b, epsilon=1e-5,
            compute_kernel_config=self.compute_kernel_config)
        dz = self._lin(zn, self.w_linz)
        z = ttnn.add(z_init, dz)
        ttnn.deallocate(zn)
        ttnn.deallocate(dz)
        return z

    def glue_s(self, s_prev, s_init):
        sn = ttnn.layer_norm(
            s_prev, weight=self.ln_s_w, bias=self.ln_s_b, epsilon=1e-5,
            compute_kernel_config=self.compute_kernel_config)
        ds = self._lin(sn, self.w_lins)
        s = ttnn.add(s_init, ds)
        ttnn.deallocate(sn)
        ttnn.deallocate(ds)
        return s

    def glue_z_zero(self, z_init):
        # Cycle 0 identity: LayerNorm(0, w, b, eps) == b, so linear_z(LN(0)) is a constant [1,1,1,C].
        dz0 = self.__dict__.get("_dz_zero")
        dev = z_init.device()
        gen = device_generation()
        if dz0 is None or self.__dict__.get("_dz_zero_gen") != gen or not dz0.is_allocated():
            c = int(self.ln_z_b.shape[-1])
            b_4d = ttnn.reshape(self.ln_z_b, (1, 1, 1, c))
            dz0 = self._lin(b_4d, self.w_linz)
            self._dz_zero = dz0
            self._dz_zero_gen = gen
        return ttnn.add(z_init, dz0)

    def glue_s_zero(self, s_init):
        # Cycle 0 identity: LayerNorm(0, w, b, eps) == b, so linear_s(LN(0)) is a constant [1,1,C].
        ds0 = self.__dict__.get("_ds_zero")
        gen = device_generation()
        if ds0 is None or self.__dict__.get("_ds_zero_gen") != gen or not ds0.is_allocated():
            c = int(self.ln_s_b.shape[-1])
            b_3d = ttnn.reshape(self.ln_s_b, (1, 1, c))
            ds0 = self._lin(b_3d, self.w_lins)
            self._ds_zero = ds0
            self._ds_zero_gen = gen
        return ttnn.add(s_init, ds0)


class OF3Trunk(Module):
    """Assembled OF3 trunk forward -- fully device-real end-to-end (P10).

    Composes ``OF3TrunkGlue`` + ``TemplateEmbedder`` + ``MSAModuleEmbedder`` +
    ``MSAModule`` + the 48-block OF3-dims ``Pairformer``. No golden substitution: the
    template pair_stack and the MSA pair_stack both run on device. The template path is
    un-xfailed (sub-tile head_dim=16 TriangleAttention fix, P8 tick 13 cont.); the MSA
    pair_stack runs at its known intrinsic bf16 ill-conditioning limit (z_pcc ~0.75,
    P8 tick 17), accepted as a quantified degradation.

    Args:
        state_dict: the full OF3 checkpoint (top-level glue keys + ``pairformer_stack``
            + ``template_embedder`` + ``msa_module`` + ``msa_module_embedder``).
        compute_kernel_config: HiFi4 + fp32 dest acc.
        num_cycles: recycle cycles (OF3 default = num_recycles+1 = 4).
    """

    def __init__(self, state_dict, compute_kernel_config, num_cycles: int = 4):
        super().__init__(state_dict, compute_kernel_config)
        self.num_cycles = num_cycles
        self.glue = OF3TrunkGlue(state_dict, compute_kernel_config)
        pf_sd = remap_pairformer_stack(state_dict, prefix="pairformer_stack")
        # Ending-node triangle-attention bias orientation. Every pair stack in the
        # trunk (pairformer, template, MSA) shares one upstream PairBlock, so they
        # all move together. preview2 builds the bias from the TRANSPOSED pair, which
        # indexes it off z_ji where AF3 Algorithm 15 wants z_ij; v0.5.0 added
        # `transpose_bias=True` to PairBlock.tri_att_end to put it back on z_ij. That
        # is tt-bio's `transpose_bias=False` -- the flag names read opposite because
        # ours describes the bias following the pair transpose, theirs describes
        # undoing it. No weights change, so the checkpoint has to select it.
        tri_att_end_bias_follows_pair = not is_openbind(state_dict)
        # Measurement lever, of3t-foldab. Unset -- the only state any shipped path is in --
        # leaves the line above untouched; "1"/"0" force the orientation so a seeded fold A/B
        # can attribute an Angstrom delta to this flag alone. Nothing else reads the variable
        # and no default moves with it. RELEASE-GATED: branch only.
        _forced = os.environ.get("TT_BIO_OF3_TRI_END_BIAS_FOLLOWS_PAIR")
        if _forced is not None:
            tri_att_end_bias_follows_pair = _forced == "1"
        # openfold3 adds both pair biases UNSCALED (q is pre-scaled by 1/sqrt(d) in the
        # reference Attention), and the two kernels under this one layer need opposite flags
        # to deliver that. `AttentionPairBias` folds the bias inside its own score scale, so
        # unscaled-at-the-reference means pre-baked by sqrt(d) here: scale_pair_bias=True.
        # `TriangleAttention` adds it outside, so the same convention is
        # tri_att_scale_pair_bias=False. Passing one False to both is what left the token
        # bias at 1/sqrt(24) = 0.204 of reference for all 48 blocks.
        #
        # The SPLIT is landed; the OF3 trunk DEFAULT is deliberately NOT flipped, and
        # `scale_pair_bias=False` below matches `main`. `of3t-pairbias` measured the
        # corrected bias end to end and its own verdict is "Land the MECHANISM. Do NOT flip
        # the OF3 trunk default on this evidence": over nine seeds on 1UBQ it buys 0.050 A of
        # best-of-5 and costs 0.463 A on the structure a user actually receives, against this
        # target's own 0.324 A seed floor. The loss is the confidence head preferring the
        # looser of two sample modes (D10), not a worse ensemble, so the fix must ship with a
        # selector fix or not at all. `of3t-confhead` owns that pair. Flipping this one token
        # is the whole lever, and `compose_verify.sh` asserts it stays False.
        #
        # What that costs at the ACTIVATION level, which the fold-level reading above cannot
        # see: this one token IS the trunk's A18 single-track failure, all of it. Against
        # upstream 0.4.3's float64 forward on the captured boundary the shipped trunk reads
        # 1.065338e-01 masked at crop 64 and 1.061989e-01 at N=384, both over the 5.0e-02 bar;
        # with the bias pre-scaled it reads 1.655263e-02 and 1.855062e-02, both under it, and
        # the pair track is bit-identical either way because tri_att_scale_pair_bias does not
        # move. In float64 the pre-scaled convention reproduces upstream's single-track update
        # to 4.2e-16, so this is a convention and not a precision cost. It hides until the last
        # blocks only because that is where q.k collapses and the bias stops being negligible:
        # |bias|/|q.k| is 0.0039 at block 8 and 0.0302 at block 45, and the block-45 update is
        # 78.0 % wrong against upstream's 0.9 % bf16 floor. Measured in perf/of3t_trunkcliff.
        self.pairformer = Pairformer(
            _N_PAIRFORMER_BLOCKS, *_PF_DIMS, True, pf_sd, compute_kernel_config,
            scale_pair_bias=True, tri_att_scale_pair_bias=False, fp32_softmax=True,
            transpose_bias=tri_att_end_bias_follows_pair,
            accurate_softmax=accurate_softmax_site("openfold3.trunk"),
            # Default ON. 34.138 -> 22.574 s at 512 aa, 1.5123x, 11.564 s, on A/A floors of
            # 0.888 and 0.950 s, with firing counted 384 served / 0 declined / 0 too_short
            # on every leg. The route also carries the faithful reduction order (see
            # PairformerLayer), which is what makes it clear the accuracy standard: at
            # 298 aa over three matched seeds it moves the structure 2.5805 / 7.7510 /
            # 8.0075 A CA against a six-pair main-vs-main seed floor of 5.2283 / 7.7276 /
            # 9.7768 -- median exactly 1.00x the floor median and worst case 0.82x its
            # maximum, i.e. inside the variation re-seeding already produces. pLDDT moves
            # the same way, 0.50319 -> 0.56667. Without the reduction order the same route
            # fails at 1.61x the floor median, which is why the two are coupled.
            #
            # The template site stays OFF: alone it moves the c730 ipTM from 0.67 to 0.48 (spd-of3
            # ab11t). The confidence site ships ON (openfold3_confidence.py); see there.
            tri_att_sdpa_hifi=triatt_sdpa_hifi_site("openfold3.trunk", True))
        self.template = TemplateEmbedder(
            _sub(state_dict, "template_embedder"), compute_kernel_config,
            transpose_bias=tri_att_end_bias_follows_pair)
        self.msa_embedder = MSAModuleEmbedder(
            _sub(state_dict, "msa_module_embedder"), compute_kernel_config)
        self.msa_module = MSAModule(state_dict, compute_kernel_config,
                                    transpose_bias=tri_att_end_bias_follows_pair)

    def _zeros_like(self, t):
        # TILE_LAYOUT so the cycle-0 zeros are tile-padded (96, not 76) -- a ROW_MAJOR
        # 4D zeros passed straight into ttnn.linear hits the tile-size check (flattened
        # M = 76*76 not %32). The N-dim padding does not affect per-channel LayerNorm.
        shape = tuple(int(x) for x in t.shape)
        return ttnn.zeros(shape, device=self.device, dtype=ttnn.bfloat16,
                          layout=ttnn.TILE_LAYOUT)

    def __call__(self, s_init, z_init, template_feat, msa_feat, s_input,
                 progress_fn=None, template_slots=None, pair_mask=None, attn_mask=None):
        """Fully-device assembled trunk forward.

        s_init, z_init: device bf16 [1,N,384] / [1,N,N,128] (InputEmbedder constants).
        template_feat: dict of per-template feature tensors [N_templ,N,N,c], host or device
            bf16 (host-precomputed mask products, constant across cycles -- see
            TemplatePairFeatureEmbedder). Host features go up one at a time and are freed
            once projected, so only their 64-channel projection stays on the device.
        msa_feat: [1,N_seq,N,34], host float or device bf16 (post-subsample, constant
            across cycles -- ``m`` is identical every cycle in the reference).
        s_input: device bf16 [1,N,449] (InputEmbedder single input, constant).
        pair_mask: device bf16 [1,N,N] or None -- the token bucket's outer-product pad mask,
            multiplied into every TriangleMultiplication contraction.
        attn_mask: device bf16 [1,1,1,N] or None -- the additive -1e9 companion, added to every
            TriangleAttention and PairWeightedAveraging softmax over the token axis.

        Returns (s_trunk, z_trunk): device bf16 [1,N,384] / [1,N,N,128].
        """
        pf_trace = ((os.environ["TT_BIO_OF3_PF_TRACE"] == "1" if "TT_BIO_OF3_PF_TRACE" in os.environ else bool(PF_TRACE))
                    and trace_region_size() > 0 and not ops.taping())
        pre_trace = (env_flag("TT_BIO_OF3_PRE_TRACE", False)
                     and trace_region_size() > 0 and not ops.taping())
        tmpl_trace = (env_flag("TT_BIO_OF3_TMPL_TRACE", False)
                      and trace_region_size() > 0 and not ops.taping())
        msa_trace = (env_flag("TT_BIO_OF3_MSA_TRACE", False)
                     and trace_region_size() > 0 and not ops.taping())
        skip_c0_zeros = not pre_trace
        s = None if skip_c0_zeros else self._zeros_like(s_init)
        z = None if skip_c0_zeros else self._zeros_like(z_init)
        # m is identical across cycles (verified in the reference golden); compute once.
        # A host `msa_feat` past 1 GiB is uploaded and embedded one depth chunk at a time and
        # `m` lands on the host; past 1 GiB the pristine `m` waits there between cycles and each
        # MSA block works on depth chunks (openfold3_msa_embedder.MSAModuleBlock), as in the
        # protenix trunk. A device `msa_feat` is embedded whole and consumed: at 1024 tokens x
        # 14191 alignment rows it is 1 860 042 752 B that must not be held across the trunk.
        # Release cached traces for any previous token bucket before msa_embed
        # allocates large DRAM buffers (prevents multi-input OOM on 12 GiB WH).
        self._evict_stale_traces(z_init)
        keep = M_KEEP_BYTES if msa_feat.shape[2] <= M_KEEP_MAX_TOKENS else None
        m = msa_embed(msa_feat, lambda x: self.msa_embedder(x, s_input), keep=keep)
        # the template feature half is a function of template_feat alone, so it is the
        # same tensor in every cycle -- compute it once, exactly like m above.
        a_tmpl = self.template.features(template_feat)
        for cyc in range(self.num_cycles):
            if progress_fn:
                progress_fn("trunk", step=cyc, total=self.num_cycles)
            if pre_trace:
                s, z = self._pre_traced(
                    s, z, s_init, z_init, template_feat, template_slots, a_tmpl,
                    m, pair_mask, attn_mask, same_consts=(cyc > 0))
            else:
                z = self.glue.glue_z_zero(z_init) if z is None else self.glue.glue_z(z, z_init)
                if tmpl_trace:
                    z = self._tmpl_traced(
                        template_feat, z, template_slots, a_tmpl,
                        pair_mask, attn_mask, same_consts=(cyc > 0))
                else:
                    z_tmpl = self.template(template_feat, z, template_slots, a_tmpl,
                                           pair_mask, attn_mask)
                    z = ttnn.add(z, z_tmpl)
                    ttnn.deallocate(z_tmpl)
                if msa_trace:
                    z = self._msa_traced(m, z, pair_mask, attn_mask, same_masks=(cyc > 0))
                else:
                    z = self.msa_module(m, z, pair_mask, attn_mask)[1]   # device 4-block MSA module (degraded z); m reused next cycle
                s = self.glue.glue_s_zero(s_init) if s is None else self.glue.glue_s(s, s_init)
            if pf_trace:
                s, z = self._pairformer_traced(
                    s, z, pair_mask, attn_mask, clone_out=(cyc == self.num_cycles - 1),
                    same_masks=(cyc > 0)
                )
            else:
                s, z = self.pairformer(s, z, pair_mask, attn_mask, attn_mask)  # device 48-block Pairformer
        return s, z

    def _run_pf_slice(self, blocks, s, z, pair_mask, attn_mask):
        pf = self.pairformer
        for block in blocks:
            s, z = block(s, z, pair_mask, attn_mask, attn_mask, None, None, None)
        return s, z

    def _evict_stale_traces(self, z_init):
        """Release cached trunk traces for a different pair shape before msa_embed runs."""
        dev = z_init.device()
        gen = device_generation()
        want_z = tuple(z_init.shape)
        for cache_attr, gen_attr, rel_fn in (
            ("_pf_traces", "_pf_trace_gen", self._release_pf_traces),
            ("_tmpl_traces", "_tmpl_trace_gen", self._release_tmpl_traces),
            ("_msa_traces", "_msa_trace_gen", self._release_msa_traces),
            ("_pre_traces", "_pre_trace_gen", self._release_pre_traces),
        ):
            traces = self.__dict__.get(cache_attr)
            if not traces:
                continue
            if any(tr.get("z") is None or tuple(tr["z"].shape) != want_z for tr in traces.values()):
                rel_fn(dev if self.__dict__.get(gen_attr, (None,))[0] == gen else None)

    def _release_pf_traces(self, dev=None):
        traces = self.__dict__.get("_pf_traces")
        if traces:
            for tr in traces.values():
                for st in tr.get("spans", ()):
                    if dev is not None and st.get("tid") is not None:
                        try:
                            ttnn.release_trace(dev, st["tid"])
                        except Exception:
                            pass
                    out = st.get("out")
                    if out is not None:
                        for t in out:
                            if t is not None and t.is_allocated():
                                ttnn.deallocate(t)
                for k in ("s", "z", "pm", "am"):
                    t = tr.get(k)
                    if t is not None and t.is_allocated():
                        ttnn.deallocate(t)
            traces.clear()
        scratch = self.__dict__.pop("_pf_trace_scratch", None)
        if scratch is not None:
            try:
                scratch.release()
            except Exception:
                pass

    def _release_msa_traces(self, dev=None):
        traces = self.__dict__.get("_msa_traces")
        if traces:
            for tr in traces.values():
                if dev is not None and tr.get("tid") is not None:
                    try:
                        ttnn.release_trace(dev, tr["tid"])
                    except Exception:
                        pass
                for k in ("m", "z", "pm", "am", "out"):
                    t = tr.get(k)
                    if t is not None and t.is_allocated():
                        ttnn.deallocate(t)
            traces.clear()
        scratch = self.__dict__.pop("_msa_trace_scratch", None)
        if scratch is not None:
            try:
                scratch.release()
            except Exception:
                pass

    def _msa_traced(self, m, z, pair_mask, attn_mask, *, same_masks: bool = False):
        dev = z.device()
        gen = device_generation()
        pc_gen = _PROGRAM_CACHE_GEN[0]
        if self.__dict__.get("_msa_trace_gen") != (gen, pc_gen):
            self._release_msa_traces(dev if self.__dict__.get("_msa_trace_gen", (None,))[0] == gen else None)
            self._msa_trace_gen = (gen, pc_gen)
            self.__dict__.pop("_msa_trace_warm", None)
        key = (gen, pc_gen, tuple(m.shape), m.dtype, tuple(z.shape), z.dtype,
               pair_mask is not None, attn_mask is not None)
        traces = self.__dict__.setdefault("_msa_traces", {})
        failed = self.__dict__.setdefault("_msa_trace_failed", set())
        if key in failed:
            return self.msa_module(m, z, pair_mask, attn_mask)[1]
        tr = traces.get(key)
        if tr is not None:
            ttnn.copy(z, tr["z"])
            if not (same_masks and env_flag("TT_BIO_OF3_MSA_TRACE_SKIP_M", False)):
                ttnn.copy(m, tr["m"])
            if not (same_masks and env_flag("TT_BIO_OF3_MSA_TRACE_SKIP_MASK", False)):
                if pair_mask is not None:
                    ttnn.copy(pair_mask, tr["pm"])
                if attn_mask is not None:
                    ttnn.copy(attn_mask, tr["am"])
            ttnn.execute_trace(dev, tr["tid"], cq_id=0, blocking=False)
            return tr["out"]
        warm = self.__dict__.setdefault("_msa_trace_warm", {})
        warm[key] = warm.get(key, 0) + 1
        if warm[key] < 2:
            return self.msa_module(m, z, pair_mask, attn_mask)[1]
        if traces:
            self._release_msa_traces(dev)
        m_buf = z_buf = pm_buf = am_buf = None
        try:
            scratch = self.__dict__.get("_msa_trace_scratch")
            if scratch is None or scratch.dev is not dev:
                scratch = self._msa_trace_scratch = TraceScratch(dev)
            m_buf = ttnn.clone(m)
            z_buf = ttnn.clone(z)
            pm_buf = ttnn.clone(pair_mask) if pair_mask is not None else None
            am_buf = ttnn.clone(attn_mask) if attn_mask is not None else None
            def _probe():
                return self.msa_module(ttnn.clone(m_buf), ttnn.clone(z_buf), pm_buf, am_buf)[1]
            ttnn.synchronize_device(dev)
            out_p, rise = dram_rise(dev, _probe)
            need = rise + rise // 4 + scratch.CHUNK
            held = {}
            def _cap():
                held["out"] = self.msa_module(ttnn.clone(m_buf), ttnn.clone(z_buf), pm_buf, am_buf)[1]
            tids = scratch.capture(need, max(need, 6 * need // 4), [_cap], settle=lambda: None)
            if tids is None:
                raise RuntimeError(f"no DRAM hole of {need >> 20} MiB for msa_trace")
            traces[key] = dict(tid=tids[0], m=m_buf, z=z_buf, pm=pm_buf, am=am_buf, out=held["out"])
            print(f"[msa_trace] captured rise={rise>>20}MiB need={need>>20}MiB", flush=True)
            return out_p
        except Exception as exc:
            for _b in (m_buf, z_buf, pm_buf, am_buf):
                if _b is not None and _b.is_allocated():
                    try:
                        ttnn.deallocate(_b)
                    except Exception:
                        pass
            if not traces:
                self._release_msa_traces(dev)
            print(f"[msa_trace] capture refused ({type(exc).__name__}): {str(exc).splitlines()[0][:220]}", flush=True)
            failed.add(key)
            return self.msa_module(m, z, pair_mask, attn_mask)[1]

    def _release_tmpl_traces(self, dev=None):
        traces = self.__dict__.get("_tmpl_traces")
        if traces:
            for tr in traces.values():
                if dev is not None and tr.get("tid") is not None:
                    try:
                        ttnn.release_trace(dev, tr["tid"])
                    except Exception:
                        pass
                for k in ("z", "a", "pm", "am", "out"):
                    t = tr.get(k)
                    if t is not None and t.is_allocated():
                        ttnn.deallocate(t)
            traces.clear()
        scratch = self.__dict__.pop("_tmpl_trace_scratch", None)
        if scratch is not None:
            try:
                scratch.release()
            except Exception:
                pass

    def _tmpl_traced(self, template_feat, z, template_slots, a_tmpl, pair_mask, attn_mask,
                     *, same_consts: bool = False):
        def _eager(z_, a_, pm_, am_):
            zt = self.template(template_feat, z_, template_slots, a_, pm_, am_)
            out = ttnn.add(z_, zt)
            ttnn.deallocate(zt)
            return out
        dev = z.device()
        gen = device_generation()
        pc_gen = _PROGRAM_CACHE_GEN[0]
        if self.__dict__.get("_tmpl_trace_gen") != (gen, pc_gen):
            self._release_tmpl_traces(dev if self.__dict__.get("_tmpl_trace_gen", (None,))[0] == gen else None)
            self._tmpl_trace_gen = (gen, pc_gen)
            self.__dict__.pop("_tmpl_trace_warm", None)
        slots_key = tuple(template_slots) if template_slots is not None else None
        key = (gen, pc_gen, tuple(z.shape), z.dtype, tuple(a_tmpl.shape), a_tmpl.dtype,
               slots_key, pair_mask is not None, attn_mask is not None)
        traces = self.__dict__.setdefault("_tmpl_traces", {})
        failed = self.__dict__.setdefault("_tmpl_trace_failed", set())
        if key in failed:
            return _eager(z, a_tmpl, pair_mask, attn_mask)
        tr = traces.get(key)
        if tr is not None:
            ttnn.copy(z, tr["z"])
            if not same_consts:
                ttnn.copy(a_tmpl, tr["a"])
                if pair_mask is not None:
                    ttnn.copy(pair_mask, tr["pm"])
                if attn_mask is not None:
                    ttnn.copy(attn_mask, tr["am"])
            ttnn.execute_trace(dev, tr["tid"], cq_id=0, blocking=False)
            return tr["out"]
        warm = self.__dict__.setdefault("_tmpl_trace_warm", {})
        warm[key] = warm.get(key, 0) + 1
        if warm[key] < 2:
            return _eager(z, a_tmpl, pair_mask, attn_mask)
        if traces:
            self._release_tmpl_traces(dev)
        z_buf = a_buf = pm_buf = am_buf = None
        try:
            scratch = self.__dict__.get("_tmpl_trace_scratch")
            if scratch is None or scratch.dev is not dev:
                scratch = self._tmpl_trace_scratch = TraceScratch(dev)
            z_buf = ttnn.clone(z)
            a_buf = ttnn.clone(a_tmpl)
            pm_buf = ttnn.clone(pair_mask) if pair_mask is not None else None
            am_buf = ttnn.clone(attn_mask) if attn_mask is not None else None
            def _probe():
                return _eager(ttnn.clone(z_buf), a_buf, pm_buf, am_buf)
            ttnn.synchronize_device(dev)
            out_p, rise = dram_rise(dev, _probe)
            need = rise + rise // 4 + scratch.CHUNK
            held = {}
            def _cap():
                held["out"] = _eager(ttnn.clone(z_buf), a_buf, pm_buf, am_buf)
            tids = scratch.capture(need, max(need, 6 * need // 4), [_cap], settle=lambda: None)
            if tids is None:
                raise RuntimeError(f"no DRAM hole of {need >> 20} MiB for tmpl_trace")
            traces[key] = dict(tid=tids[0], z=z_buf, a=a_buf, pm=pm_buf, am=am_buf, out=held["out"])
            print(f"[tmpl_trace] captured rise={rise>>20}MiB need={need>>20}MiB", flush=True)
            return out_p
        except Exception as exc:
            for _b in (z_buf, a_buf, pm_buf, am_buf):
                if _b is not None and _b.is_allocated():
                    try:
                        ttnn.deallocate(_b)
                    except Exception:
                        pass
            print(f"[tmpl_trace] capture refused ({type(exc).__name__}): {str(exc).splitlines()[0][:220]}", flush=True)
            failed.add(key)
            return _eager(z, a_tmpl, pair_mask, attn_mask)

    def _release_pre_traces(self, dev=None):
        traces = self.__dict__.get("_pre_traces")
        if traces:
            for tr in traces.values():
                if dev is not None and tr.get("tid") is not None:
                    try:
                        ttnn.release_trace(dev, tr["tid"])
                    except Exception:
                        pass
                for k in ("s", "z", "si", "zi", "a", "m", "pm", "am"):
                    t = tr.get(k)
                    if t is not None and t.is_allocated():
                        ttnn.deallocate(t)
                out = tr.get("out")
                if out is not None:
                    for t in out:
                        if t is not None and t.is_allocated():
                            ttnn.deallocate(t)
            traces.clear()
        scratch = self.__dict__.pop("_pre_trace_scratch", None)
        if scratch is not None:
            try:
                scratch.release()
            except Exception:
                pass

    def _pre_traced(self, s, z, s_init, z_init, template_feat, template_slots, a_tmpl,
                    m, pair_mask, attn_mask, *, same_consts: bool = False):
        def _eager(s_, z_, si_, zi_, a_, m_, pm_, am_):
            z_ = self.glue.glue_z(z_, zi_)
            zt = self.template(template_feat, z_, template_slots, a_, pm_, am_)
            z_ = ttnn.add(z_, zt)
            ttnn.deallocate(zt)
            z_ = self.msa_module(m_, z_, pm_, am_)[1]
            s_ = self.glue.glue_s(s_, si_)
            return s_, z_
        dev = z.device()
        gen = device_generation()
        pc_gen = _PROGRAM_CACHE_GEN[0]
        if self.__dict__.get("_pre_trace_gen") != (gen, pc_gen):
            self._release_pre_traces(dev if self.__dict__.get("_pre_trace_gen", (None,))[0] == gen else None)
            self._pre_trace_gen = (gen, pc_gen)
            self.__dict__.pop("_pre_trace_warm", None)
        slots_key = tuple(template_slots) if template_slots is not None else None
        key = (gen, pc_gen, tuple(s.shape), s.dtype, tuple(z.shape), z.dtype,
               tuple(a_tmpl.shape), a_tmpl.dtype, tuple(m.shape), m.dtype,
               slots_key, pair_mask is not None, attn_mask is not None)
        traces = self.__dict__.setdefault("_pre_traces", {})
        failed = self.__dict__.setdefault("_pre_trace_failed", set())
        if key in failed:
            return _eager(s, z, s_init, z_init, a_tmpl, m, pair_mask, attn_mask)
        tr = traces.get(key)
        if tr is not None:
            ttnn.copy(s, tr["s"])
            ttnn.copy(z, tr["z"])
            if not same_consts:
                ttnn.copy(s_init, tr["si"])
                ttnn.copy(z_init, tr["zi"])
                ttnn.copy(a_tmpl, tr["a"])
                ttnn.copy(m, tr["m"])
                if pair_mask is not None:
                    ttnn.copy(pair_mask, tr["pm"])
                if attn_mask is not None:
                    ttnn.copy(attn_mask, tr["am"])
            ttnn.execute_trace(dev, tr["tid"], cq_id=0, blocking=False)
            return tr["out"]
        warm = self.__dict__.setdefault("_pre_trace_warm", {})
        warm[key] = warm.get(key, 0) + 1
        if warm[key] < 2:
            return _eager(s, z, s_init, z_init, a_tmpl, m, pair_mask, attn_mask)
        if traces:
            self._release_pre_traces(dev)
        s_buf = z_buf = si_buf = zi_buf = a_buf = m_buf = pm_buf = am_buf = None
        try:
            scratch = self.__dict__.get("_pre_trace_scratch")
            if scratch is None or scratch.dev is not dev:
                scratch = self._pre_trace_scratch = TraceScratch(dev)
            s_buf = ttnn.clone(s)
            z_buf = ttnn.clone(z)
            si_buf = ttnn.clone(s_init)
            zi_buf = ttnn.clone(z_init)
            a_buf = ttnn.clone(a_tmpl)
            m_buf = ttnn.clone(m)
            pm_buf = ttnn.clone(pair_mask) if pair_mask is not None else None
            am_buf = ttnn.clone(attn_mask) if attn_mask is not None else None
            def _probe():
                return _eager(ttnn.clone(s_buf), ttnn.clone(z_buf), si_buf, zi_buf, a_buf, m_buf, pm_buf, am_buf)
            ttnn.synchronize_device(dev)
            out_p, rise = dram_rise(dev, _probe)
            need = rise + rise // 4 + scratch.CHUNK
            held = {}
            def _cap():
                held["out"] = _eager(ttnn.clone(s_buf), ttnn.clone(z_buf), si_buf, zi_buf, a_buf, m_buf, pm_buf, am_buf)
            tids = scratch.capture(need, max(need, 6 * need // 4), [_cap], settle=lambda: None)
            if tids is None:
                raise RuntimeError(f"no DRAM hole of {need >> 20} MiB for pre_trace")
            traces[key] = dict(tid=tids[0], s=s_buf, z=z_buf, si=si_buf, zi=zi_buf,
                               a=a_buf, m=m_buf, pm=pm_buf, am=am_buf, out=held["out"])
            print(f"[pre_trace] captured rise={rise>>20}MiB need={need>>20}MiB", flush=True)
            return out_p
        except Exception as exc:
            for _b in (s_buf, z_buf, si_buf, zi_buf, a_buf, m_buf, pm_buf, am_buf):
                if _b is not None and _b.is_allocated():
                    try:
                        ttnn.deallocate(_b)
                    except Exception:
                        pass
            print(f"[pre_trace] capture refused ({type(exc).__name__}): {str(exc).splitlines()[0][:220]}", flush=True)
            failed.add(key)
            return _eager(s, z, s_init, z_init, a_tmpl, m, pair_mask, attn_mask)

    def _pairformer_traced(self, s, z, pair_mask, attn_mask, *, clone_out: bool, same_masks: bool = False):
        dev = s.device()
        gen = device_generation()
        pc_gen = _PROGRAM_CACHE_GEN[0]
        if self.__dict__.get("_pf_trace_gen") != (gen, pc_gen):
            self._release_pf_traces(dev if self.__dict__.get("_pf_trace_gen", (None,))[0] == gen else None)
            self._pf_trace_gen = (gen, pc_gen)
            self.__dict__.pop("_pf_trace_warm", None)
        chunk = int(os.environ.get("TT_BIO_OF3_PF_TRACE_CHUNK", "0") or 0)
        n_blk = len(self.pairformer.blocks)
        if chunk <= 0 or chunk >= n_blk:
            spans = [(0, n_blk)]
        else:
            spans = [(a, min(a + chunk, n_blk)) for a in range(0, n_blk, chunk)]
        key = (gen, pc_gen, tuple(s.shape), s.dtype, tuple(z.shape), z.dtype,
               pair_mask is not None, attn_mask is not None, tuple(spans))
        traces = self.__dict__.setdefault("_pf_traces", {})
        failed = self.__dict__.setdefault("_pf_trace_failed", set())
        if key in failed:
            return self.pairformer(s, z, pair_mask, attn_mask, attn_mask)
        tr = traces.get(key)
        if tr is not None:
            _skip_m = same_masks and (os.environ["TT_BIO_OF3_PF_TRACE_SKIP_MASK"] == "1" if "TT_BIO_OF3_PF_TRACE_SKIP_MASK" in os.environ else bool(PF_TRACE_SKIP_MASK))
            if not _skip_m:
                if pair_mask is not None:
                    ttnn.copy(pair_mask, tr["pm"])
                if attn_mask is not None:
                    ttnn.copy(attn_mask, tr["am"])
            for ci, (a, b) in enumerate(spans):
                st = tr["spans"][ci]
                ttnn.copy(s, tr["s"])
                ttnn.copy(z, tr["z"])
                if not _skip_m:
                    if pair_mask is not None and tr.get("pm") is not None:
                        ttnn.copy(pair_mask, tr["pm"])
                    if attn_mask is not None and tr.get("am") is not None:
                        ttnn.copy(attn_mask, tr["am"])
                ttnn.execute_trace(dev, st["tid"], cq_id=0, blocking=False)
                s, z = st["out"]
            if clone_out:
                return ttnn.clone(s), ttnn.clone(z)
            return s, z
        # Capture only once this bucket has finished one whole fold in this process
        # (num_cycles eager calls). A cold one-shot fold never amortizes the probe +
        # capture: BH openbind/256 census fold 12.5 s eager vs 14.5 s capturing on
        # cycle 1 (qb1 card 2, 1350 MHz), and no cold win at 512 either. Warm folds
        # (serving, warm-median benches) replay every cycle as before.
        # TT_BIO_OF3_PF_TRACE_AFTER=1 restores capture on the second call.
        warm = self.__dict__.setdefault("_pf_trace_warm", {})
        warm[key] = warm.get(key, 0) + 1
        after = int(os.environ.get("TT_BIO_OF3_PF_TRACE_AFTER", "0") or 0) or self.num_cycles
        if warm[key] <= after:
            return self.pairformer(s, z, pair_mask, attn_mask, attn_mask)
        # Release any stale shape/span traces before capturing a new one.
        if traces:
            self._release_pf_traces(dev)
        # Capture every span into one DRAM-fenced TraceScratch hole.
        # Pairformer mutates/deallocates its inputs (add_to_input=True), so each
        # capture starts by cloning its dedicated pristine input buffers.
        span_entries = []
        s_buf = z_buf = pm_buf = am_buf = None
        try:
            if len(spans) == 1 and spans[0] == (0, n_blk):
                call_fn = lambda s_, z_, pm_, am_: self.pairformer(s_, z_, pm_, am_, am_)
            else:
                call_fn = None
            scratch = self.__dict__.get("_pf_trace_scratch")
            if scratch is None or scratch.dev is not dev:
                scratch = self._pf_trace_scratch = TraceScratch(dev)
            # Share one pristine input set across spans so chunked traces do not
            # duplicate s/z/pm/am K times on 12 GiB Wormhole DRAM.
            s_buf = ttnn.clone(s)
            z_buf = ttnn.clone(z)
            pm_buf = ttnn.clone(pair_mask) if pair_mask is not None else None
            am_buf = ttnn.clone(attn_mask) if attn_mask is not None else None
            span_entries = []
            # Run eager once per span to measure DRAM rise and advance (s, z).
            s_cur, z_cur = s, z
            max_rise = 0
            for (a, b) in spans:
                blks = self.pairformer.blocks[a:b]
                fn = call_fn if call_fn is not None else (
                    lambda s_, z_, pm_, am_, bl=blks: self._run_pf_slice(bl, s_, z_, pm_, am_)
                )
                def _probe(fn=fn, sb=s_cur, zb=z_cur, pb=pm_buf, ab=am_buf):
                    return fn(ttnn.clone(sb), ttnn.clone(zb), pb, ab)
                ttnn.synchronize_device(dev)
                out_p, rise = dram_rise(dev, _probe)
                max_rise = max(max_rise, rise)
                span_entries.append(dict(a=a, b=b, fn=fn))
                s_cur, z_cur = out_p
            # Re-measure / capture all spans inside one TraceScratch hole.
            need = max_rise + max_rise // 4 + scratch.CHUNK
            # Free the eager probe outputs before filling the ballast.
            if len(spans) > 1:
                ttnn.synchronize_device(dev)
            held = [{} for _ in spans]
            runs = []
            for ci, e in enumerate(span_entries):
                def _cap(ci=ci, e=e):
                    s_in = ttnn.clone(s_buf)
                    z_in = ttnn.clone(z_buf)
                    held[ci]["out"] = e["fn"](s_in, z_in, pm_buf, am_buf)
                runs.append(_cap)
            def _settle():
                pass
            tids = scratch.capture(need, max(need, 6 * need // 4), runs, settle=_settle)
            if tids is None:
                raise RuntimeError(f"no DRAM hole of {need >> 20} MiB for pf_trace")
            saved = [dict(tid=tids[ci], out=held[ci]["out"]) for ci in range(len(span_entries))]
            traces[key] = dict(spans=saved, s=s_buf, z=z_buf, pm=pm_buf, am=am_buf)
            print(f"[pf_trace] captured {len(spans)} span(s) {spans} rise={max_rise>>20}MiB need={need>>20}MiB", flush=True)
            return s_cur, z_cur
        except Exception as exc:
            for _b in (s_buf, z_buf, pm_buf, am_buf):
                if _b is not None and _b.is_allocated():
                    try:
                        ttnn.deallocate(_b)
                    except Exception:
                        pass
            print(f"[pf_trace] capture refused ({type(exc).__name__}): {str(exc).splitlines()[0][:220]}", flush=True)
            failed.add(key)
            return self.pairformer(s, z, pair_mask, attn_mask, attn_mask)
