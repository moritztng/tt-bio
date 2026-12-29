"""Run the full ESMFold2 model on Tenstorrent hardware end-to-end.

The vendored ESMFold2 reference (`tt_bio._vendor`, see its NOTICE) does the
host-side work that is *not* the neural network — sequence tokenisation, CCD
reference-conformer lookup, the
atom/token featurisation, the parcae state-space recurrence, the LM BOS/EOS
chain wrapping, and assembling the predicted `mmCIF` structure. This module
keeps all of that and swaps **every learnable submodule** for its ttnn
implementation (`tt_bio.esmc` / `tt_bio.esmfold2`), so the entire neural
forward — ESMC-6B language model, folding trunk, encoders, diffusion structure
head and confidence head — executes on the TT device.

Usage:
    from tt_bio._vendor.esmfold2_hf.modeling_esmfold2 import ESMFold2Model
    from tt_bio.esmfold2_runtime import patch_esmfold2
    from tt_bio.weights import hf_revision

    repo = "biohub/ESMFold2"
    model = ESMFold2Model.from_pretrained(
        repo, load_esmc=False, revision=hf_revision(repo))
    patch_esmfold2(model)                      # replace nn modules with ttnn
    # then drive it through the normal input builder / .forward

Always pass the pinned revision. On 2026-09-14 upstream re-published this repo's
`main` with a config schema the vendored loader cannot parse, and every fold on
the public service failed for three hours. `load_ttnn_esmfold2` below does it for
you; see `weights.HF_REVISIONS`.

`load_esmc=False` skips the 24 GB CPU ESMC checkpoint — the ttnn ESMC-6B is
loaded from its own sharded safetensors instead.
"""

from __future__ import annotations

import contextlib
import os
import types

import torch
import torch.nn.functional as F

from tt_bio import esmfold2 as E
from tt_bio.envflags import env_flag
from tt_bio.token_axis import pad_amount
from tt_bio.esmc import ESMCLanguageModel, esmc6b_tile_dir
from tt_bio.weights import fetch
from tt_bio.tenstorrent import dram_peak, is_wormhole, pair_lookup_device


# The ESMFold2 host-side reference (featurization + mmCIF assembly) and the
# ESMFold2 `transformers` model are vendored under `tt_bio._vendor` (see that
# package's NOTICE), so there are no external clones / sys.path shims: they
# import like any other dependency, on top of the stock `transformers` wheel.


class _ESMCAdapter:
    """Wrap the ttnn ESMC-6B to the `transformers` ESMC call contract.

    `forward(input_ids, sequence_id, output_hidden_states=True)` returns an
    object exposing `.hidden_states` of shape `[n_layers+1, B, L, d_model]`.
    `sequence_id` (chain ids, -1 for PAD) becomes an additive attention mask so
    tokens only attend within their own chain — matching ESMC's chain-aware
    attention for multi-chain / padded batches.
    """

    def __init__(self, repo: str, persistent: bool = True, fast: bool = False, shim=None):
        self._repo = repo
        self._persistent = persistent
        self._fast = fast
        self.lm = None  # loaded lazily on first fold
        # Host tiles of the 6B's weights, kept on Wormhole where fold_complex may release the LM
        # after a fold: the reload uploads them (seconds) instead of re-reading and re-tiling the
        # checkpoint, which cost a warm 1024 aa ESMFold2 fold 96 of its 201 s. ~6.3 GB host RAM,
        # used only when the persistent tile cache is unavailable.
        self._tiles = None
        # Under LM_COMBINE the 6B returns this shim's layer-combined state, one layer instead of 81.
        self._shim = shim

    def preload(self):
        """Load the ESMC-6B weights now (≈60 s) instead of lazily on the first
        fold — lets the CLI attribute that time to the 'loading' stage."""
        if self.lm is None:
            # --fast keeps the 6B's projection/FFN weights in block-fp8 (6.4 GB instead of
            # 12.8 GB resident, which is what fits a 12 GiB Wormhole chip). The fold itself runs
            # under lever_scope with the older bfp8 mode off, so the mode is set here, at build.
            from tt_bio import tenstorrent
            prev = tenstorrent._FAST_MODE
            tenstorrent.set_fast_mode(self._fast)
            try:
                # The persistent tile cache makes a load seconds; without one (disk too full),
                # Wormhole keeps the host tiles in RAM for the reload after a release.
                tile_dir = esmc6b_tile_dir("esmc-6b", fetch("esmc-6b"))
                if self._tiles:
                    with tenstorrent.weight_cache(self._tiles, "load"):
                        self.lm = ESMCLanguageModel()
                        self.lm.load_state_dict({}, strict=False)
                elif tile_dir or not is_wormhole():
                    self.lm = ESMCLanguageModel.from_pretrained(self._repo, tile_dir=tile_dir or False)
                else:
                    self._tiles = {}
                    with tenstorrent.weight_cache(self._tiles, "dump"):
                        self.lm = ESMCLanguageModel.from_pretrained(self._repo, tile_dir=False)
            finally:
                tenstorrent.set_fast_mode(prev)
            dram_peak("esmfold2/lm-loaded")

    # No progress stage of its own: this single forward is a small slice of the band the
    # CLI shows as "Featurize". Measured on ESMFold2-Fast at 20 aa on a p150a: 0.60 s of a
    # 7.94 s first-fold prep band (8%) and 0.10 s of a 0.17 s warm one, 3-5% of the whole
    # fold either way. A label the user sees for a tenth of a second is not worth a stage
    # every other model then has to skip over in the bar.
    def __call__(self, input_ids, sequence_id=None, output_hidden_states=True, **_):
        attn_mask = None
        if sequence_id is not None:
            sid = sequence_id
            same = sid[:, :, None] == sid[:, None, :]          # [B,L,L]
            valid = sid[:, :, None] >= 0
            allow = same & valid & (sid[:, None, :] >= 0)
            attn_mask = torch.where(allow, 0.0, float("-inf"))  # [B,L,L]
        self.preload()
        combine = self._shim.combine_lm() if E.gate(LM_COMBINE, "ef2_lm_combine") and self._shim is not None else None
        hs = self.lm(input_ids, attn_mask=attn_mask, combine=combine)  # [n_layers+1 or 1,B,L,D]
        dram_peak("esmfold2/lm-forward")
        if not self._persistent:
            # Memory-conservative mode: free the ~12.8 GB of 6B device weights
            # after the single LM forward (reloaded lazily next fold). fold_complex
            # turns this on for an MSA fold on Wormhole, where the resident LM and
            # the MSA encoder's activation do not both fit a 12 GiB chip.
            self.lm.release()
            self.lm = None
            dram_peak("esmfold2/lm-released")
        return types.SimpleNamespace(hidden_states=hs)


def _to_t(x):
    return x.float() if torch.is_tensor(x) and x.is_floating_point() else x


class _Adapter(torch.nn.Module):
    """Bridge a reference submodule call to a ttnn TorchWrapper's positional forward.

    `argnames` lists the reference kwarg names in the order the wrapper expects;
    floating tensors are cast to fp32. With no `argnames`, the reference's first
    positional arg is forwarded (single-input modules like the trunk / shim /
    distogram head, which ignore any extra kwargs such as `pair_attention_mask`).
    """

    def __init__(self, mod, *argnames):
        super().__init__()
        self.m = mod
        self.argnames = argnames

    def forward(self, *args, **kw):
        if self.argnames:  # anything past `argnames` (e.g. to_host) is the wrapper's own keyword
            return self.m(*[_to_t(kw.pop(n)) for n in self.argnames], **kw)
        if isinstance(args[0], _DevPair):
            return _dev_forward(self.m, args[0])
        return self.m(_to_t(args[0]))

    # No-ops so a reference module that owns this wrapper (e.g. the confidence
    # head owning a folding trunk) can still call these on it.
    def set_kernel_backend(self, backend):
        pass

    def set_chunk_size(self, chunk_size):
        pass


# Largest diffusion batch B·L² we attempt in one pass. Best-of-N replicates the
# per-sample conditioning, so cost grows ~B·L² and a single B=N pass exceeds the
# device (static circular-buffer clash / L1 OOM, and a hard process abort at very
# large N·L) well before the recommended N=32 fits past short lengths. Calibrated
# on a Blackhole p150a: max safe single-pass batch is K=24@L128, 4@L256, 1@L512;
# 300000 yields caps {32,32,18,4,1,1} with no first-try failure at any length.
# The clash is shape-specific (not a clean budget), so shrink-on-OOM below is the
# real safety net; this just sets a good starting chunk, halved on small grids
# (e.g. Wormhole 8x8, ~55% of Blackhole's aggregate L1). Override per card with
# TT_ESMFOLD2_DIFFUSION_BUDGET.
_DIFFUSION_BUDGET = 300000


def _diffusion_budget() -> int:
    """Largest B·L² to attempt per best-of-N pass: env override wins, else the
    Blackhole-calibrated default, halved on small grids (Wormhole). Shrink-on-OOM
    is the real safety net, so this only needs to be a sensible starting point."""
    env = os.environ.get("TT_ESMFOLD2_DIFFUSION_BUDGET")
    if env:
        return int(env)
    from tt_bio import tenstorrent
    return _DIFFUSION_BUDGET // 2 if getattr(tenstorrent, "_IS_SMALL_GRID", False) else _DIFFUSION_BUDGET


def _is_oom(exc: Exception) -> bool:
    s = str(exc).lower()
    return any(t in s for t in ("out of memory", "circular buffer", "clash", "not enough space", "allocate"))


class _StructureHeadAdapter(_Adapter):
    """Diffusion sampler adapter — runs best-of-N in memory-safe batched chunks.

    A single B=1 sample underutilizes the device, so batching the N samples is a
    big speedup — but the conditioning is replicated per sample, so memory grows
    ~B·L² and a full B=N pass OOMs / hard-crashes for large N·L (e.g. the
    recommended N=32 past short lengths). We therefore run the largest sub-batch
    that fits a B·L² budget, looping until all N are drawn, and shrink-on-OOM as
    a safety net. Distinct per-chunk seeds keep samples independent. Small N·L
    still runs in one pass. Output is [N, n_atoms, 3] — the contract the
    confidence head and best-of-N selection expect."""

    def sample(self, *, z_trunk, s_inputs, relative_position_encoding, ref_pos, ref_charge,
               ref_mask, ref_element, ref_atom_name_chars, ref_space_uid, tok_idx,
               num_diffusion_samples: int = 1, num_sampling_steps=None, seed: int | None = None,
               **_ignored):
        steps = 20 if num_sampling_steps is None else int(num_sampling_steps)
        if seed is None:
            # The vendored forward never threads a fold seed into this call. Take the chunk
            # base from the global generator's seed instead: builder.fold(seed=...) sets it
            # via _seed_context. (Previously the default 0 made --seed a no-op for esmfold2:
            # every fold drew from a private generator seeded 0+done regardless of the seed
            # the caller asked for.)
            seed = torch.initial_seed()
        n = max(1, num_diffusion_samples)
        L = nb = int(s_inputs.shape[1])  # residue (token) count
        relpos = relative_position_encoding
        if isinstance(z_trunk, _DevPair):  # the device tail: prepare consumes (and frees) the device pair
            nb = int(z_trunk.t.shape[1])
            if _device_conf():  # the confidence head reads its own copy on the device, still at the bucket
                import ttnn
                z_trunk.keep = ttnn.clone(z_trunk.t)
            else:
                z_trunk.host = self.m._to_torch(z_trunk.t)[:, :L, :L].float()  # for the confidence head
            z_trunk = z_trunk.t
        if nb != L:  # a pair at the token bucket: the conditioning joins it there, so no program is built per length
            s_inputs = _pad_tokens(s_inputs, (1,), nb)
            relpos = (E.PairLookup(_pad_tokens(relpos.codes, (1, 2), nb), relpos.rows) if isinstance(relpos, E.PairLookup)
                      else _pad_tokens(relpos, (1, 2), nb))
        args = (z_trunk.float() if torch.is_tensor(z_trunk) else z_trunk, s_inputs.float(), relpos.float(),
                ref_pos.float(), ref_charge.float(), ref_mask.float(), ref_element.float(),
                ref_atom_name_chars.float(), ref_space_uid, tok_idx)
        budget = _diffusion_budget()
        chunk = max(1, min(n, budget // (L * L)))
        out, done = [], 0
        self.m.prepare(*args, n_real=L)  # the conditioning is the molecule's, shared by every chunk
        try:
            while done < n:
                k = min(chunk, n - done)
                try:
                    out.append(self.m.draw(steps=steps, seed=seed + done, multiplicity=k))
                    done += k
                    dram_peak(f"esmfold2/diffusion chunk [k={k}]")
                except RuntimeError as exc:
                    if k == 1 or not _is_oom(exc):
                        raise
                    chunk = max(1, k // 2)  # too big for this length/card — halve and retry
        finally:
            self.m.release()
        dram_peak("esmfold2/diffusion-done")
        return {"sample_atom_coords": torch.cat(out, dim=0)}  # [N, n_atoms, 3]


# ---------------------------------------------------------------------------
# Device-resident pair handoffs
# ---------------------------------------------------------------------------
# Several places hand a [1,L,L,256] pair tensor from one ttnn module to the next
# through a host round trip. The device side is bf16 and the host side is fp32, so
# bf16 -> fp32 -> bf16 is lossless and dropping the round trip is bit-exact by
# construction. One of them is gone: the LM shim -> LM encoder handoff inside the
# resident trunk loop.
#
# What cannot go: `parcae_input_norm` and `confidence_head.z_norm` are host fp32
# LayerNorms, and moving a reduction onto the device changes the arithmetic, so the
# pair still comes back to the host once.
#
# The parcae_coda -> distogram handoff was built, measured at -0.242 s at 512 aa, and
# then deleted: keeping `z` on the device means `z + z.transpose(-2, -3)` runs as
# `ttnn.add` on bf16 instead of a host fp32 add, and that moves 11.1 % of
# `distogram_logits` by up to one bf16 ULP at 298, 512 and 640 aa
# (`perf/esmbeat/a_distogram_parity.json`). The whole win IS that add, so there is no
# reduced version to keep. Note what did not catch it: `distogram_logits` reaches
# neither the CIF nor plDDT, so 24 folds of fold-level A/B read the arm as clean.

DEVICE_LM_HANDOFF = True
_DEVICE_LM_HANDOFF = bool(int(os.environ.get(
    "TT_ESMFOLD2_DEVICE_LM_HANDOFF", "1" if DEVICE_LM_HANDOFF else "0")))

# [served, declined]. A zero in `served` means the lever never fired and any A/B
# against it is vacuous.
LM_HANDOFF_STATS = [0, 0]


def set_device_lm_handoff(on: bool) -> None:
    global _DEVICE_LM_HANDOFF
    _DEVICE_LM_HANDOFF = bool(on)


class _DevPair:
    """A pair tensor left on the device, carried through code that only stores it.

    `t` holds `seq_len` real rows and columns and may be padded behind them to the trunk's
    bucket (`_bucket_len`). The pad is never read as data: the trunks mask it, everything else
    is per position, and `_unpad` cuts it. A pair built at the bucket (`_ShimAdapter`,
    `_pair_init`) runs the same device programs for every length of that bucket.

    The device tail (`_device_tail()`) also runs the vendored forward's own pair glue on it:
    `.float()` / `.detach()` are no-ops, `z + z.transpose(-2, -3)` is a device permute and add,
    and `host` keeps the one download the confidence head still needs."""

    __slots__ = ("t", "seq_len", "host", "keep", "_tmp")
    dtype = torch.float32
    device = torch.device("cpu")

    def __init__(self, t, seq_len, tmp=False):
        self.t, self.seq_len, self.host, self.keep, self._tmp = t, int(seq_len), None, None, tmp

    @property
    def shape(self):
        return (1, self.seq_len, self.seq_len, self.t.shape[-1])

    def float(self):
        return self

    detach = float

    def to_host(self):
        if self.host is None:
            from tt_bio import tenstorrent as T
            self.host = T.download(self.t)[:, :self.seq_len, :self.seq_len].float()
        return self.host

    def transpose(self, a, b):
        import ttnn
        assert {a % 4, b % 4} == {1, 2}, (a, b)
        return _DevPair(ttnn.permute(self.t, (0, 2, 1, 3)), self.seq_len, tmp=True)

    def __add__(self, other):
        import ttnn
        out = _DevPair(ttnn.add(self.t, other.t), self.seq_len, tmp=True)
        for x in (self, other):
            if x._tmp and x is not out:
                ttnn.deallocate(x.t)
        return out


# The trunk's output stays on the device through parcae_readout (a device linear instead of the host
# fp32 one), parcae_coda, the distogram's symmetrisation and the diffusion conditioning; it is
# downloaded once, for the confidence head. Removes the trunk download and three pair uploads
# (~1.1 s of transfers at 512 aa on p300c). Not bit-exact (bf16 readout and add): graded PASS on Blackhole
# (ESMFold2 normal bar, ESMFold2-Fast fast bar, 11 complexes x 4 seeds) and on Wormhole (fast bar for ESMFold2,
# which Wormhole folds --fast, normal bar for -Fast; 4-6 s off a 5-sample fold there), so on by default.
def _device_tail() -> bool:
    return env_flag("TT_BIO_ESMFOLD2_DEVICE_TAIL", True)


DEVICE_TAIL_STATS = [0, 0]  # folds whose tail ran on the device, on the host


def _aliases(a, b) -> bool:
    """True when two device tensors share one buffer. Under `ws_resid` every op of a PairUpdateBlock writes into its
    input, so a trunk can return the very tensor it was given; whoever frees the input must not free the output."""
    return a is b or (a.is_allocated() and b.is_allocated() and a.buffer_address() == b.buffer_address())


def _bucket_len(seq_len):
    return seq_len + pad_amount(seq_len, E.PAD_MULTIPLE)


def _pad_tokens(t, dims, n):
    """A host tensor zero-padded along each token axis in `dims` to `n`."""
    pad = [0, 0] * t.dim()
    for d in dims:
        pad[2 * (t.dim() - 1 - d) + 1] = n - t.shape[d]
    return F.pad(t, pad) if any(pad) else t


def _unpad(t, seq_len):
    import ttnn
    if int(t.shape[1]) == seq_len:
        return t
    out = ttnn.slice(t, [0, 0, 0, 0], [1, seq_len, seq_len, int(t.shape[-1])])
    ttnn.deallocate(t)
    return out


_DISTO_BUFS: dict[tuple, object] = {}
_DISTO_BUF_CAP = 8


class _DistoFuture:
    """Deferred distogram logits: hostlane untilizes + casts to float32 while draw_many runs."""

    def __init__(self, fut):
        self._fut = fut

    @property
    def dtype(self):
        return torch.bfloat16

    def float(self):
        return self._fut.result()

    def __getattr__(self, name):
        return getattr(self._fut.result(), name)


def _disto_from_dev(dh_wrap, z):
    """Compute W(z + z^T) + b as h = W z; h = h + h^T + b (4x less DRAM on permute+add) and download bf16."""
    import queue
    import ttnn
    from tt_bio import hostlane, tenstorrent as T
    dm = dh_wrap.module
    nb = int(z.t.shape[1])
    c = int(z.t.shape[-1])
    n_bins = int(dm.w.shape[-1])
    _bfold = env_flag("TT_BIO_ESMFOLD2_DISTO_BFOLD", False)
    _bh = None
    if _bfold:
        _bh = getattr(dm, "_b_half", None)
        if _bh is None:
            _bh = ttnn.multiply(dm.b, 0.5)
            dm._b_half = _bh
    if E.gate(_CONF_FLAT, "ef2_conf_flat") and nb > 1:
        h = dm._lin(ttnn.reshape(z.t, (1, 1, nb * nb, c)), dm.w, bias=_bh)
        h = ttnn.reshape(h, (1, nb, nb, n_bins))
    else:
        h = dm._lin(z.t, dm.w, bias=_bh)
    ht = ttnn.permute(h, (0, 2, 1, 3))
    ttnn.add_(h, ht)
    ttnn.deallocate(ht)
    if not _bfold:
        ttnn.add_(h, dm.b)
    L = z.seq_len
    if (T.lever("ef2_disto_lane") and hostlane.enabled()
            and h.dtype == ttnn.bfloat16 and h.layout == ttnn.TILE_LAYOUT):
        rm = ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(h)
        key = (dm.w.device().id(), nb, n_bins)
        q = _DISTO_BUFS.get(key)
        if q is None:
            q = _DISTO_BUFS.setdefault(key, queue.SimpleQueue())
        try:
            h_buf = q.get_nowait()
        except queue.Empty:
            h_buf = ttnn.from_torch(torch.empty((1, nb, nb, n_bins), dtype=torch.bfloat16),
                                    dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_device_to_host_tensor(rm, h_buf, blocking=True)
        ttnn.deallocate(rm)

        def _finish():
            try:
                return torch.Tensor(ttnn.to_torch(h_buf))[:, :L, :L].float()
            finally:
                if q.qsize() < _DISTO_BUF_CAP:
                    q.put(h_buf)

        return _DistoFuture(hostlane.submit(_finish))
    out = torch.Tensor(T.download(h))[:, :L, :L]
    ttnn.deallocate(h)
    return out


def _dev_forward(m, x):
    """An _Adapter's wrapped module on a device-resident pair: the trunk returns one, the distogram host logits."""
    import ttnn
    if isinstance(m, E.DistogramHeadModel):
        out = m._to_torch(m.module(x.t))[:, :x.seq_len, :x.seq_len]
        if x._tmp:
            ttnn.deallocate(x.t)
        return out
    r = _trunk_on_device(m, x, to_host=False)
    if not _aliases(r, x.t):
        ttnn.deallocate(x.t)
    return _DevPair(r, x.seq_len)  # still at the bucket: every reader goes by seq_len


# The confidence head's L^2 part (ConfidenceHead._pair_outputs) on the device: z_norm, the pair sum, the outer
# product projection, the trunk, row pooling and the PAE/PDE logits. The host keeps what is [L,c]-sized or a lookup
# (summed in fp32, one upload) and the row softmax. Host fp32 there costs ~1.1 s per 512-aa fold (xf2 profile).
# Not bit-exact (bf16 pair): with the device tail, graded PASS on Blackhole (ESMFold2 normal bar, ESMFold2-Fast fast
# bar, 11 complexes x 4 seeds), so on by default like the tail. p150a ESMFold2-Fast --fast: 15.23 vs 16.17 s.
# Wormhole (Blackhole fold path), 11 complexes x 4 seeds against the old WH path, fast and normal bar, PASS for both
# models (ESMFold2 CA-lDDT +0.0034, docking 33/44 as without it); folds clean to 1536 tokens, 3-5 % off the fold.
def _device_conf() -> bool:
    return env_flag("TT_BIO_ESMFOLD2_DEVICE_CONF", True)


DEVICE_CONF_STATS = [0, 0]  # heads on the device, on the host


def _conf_weights(head, ftw):
    w = getattr(head, "_tt_conf_w", None)
    if w is None:
        import ttnn
        vec = lambda t: ttnn.from_torch(t.detach().float(), device=ftw.tt_device, layout=ttnn.TILE_LAYOUT,
                                        dtype=ttnn.bfloat16)
        mat = lambda lin: ftw._from_torch(lin.weight.detach().t().contiguous().float())
        w = head._tt_conf_w = {
            "zn": (vec(head.z_norm.weight), vec(head.z_norm.bias)),
            "pae_ln": (vec(head.pae_ln.weight), vec(head.pae_ln.bias)),
            "pde_ln": (vec(head.pde_ln.weight), vec(head.pde_ln.bias)),
            "po": mat(head.s_to_z_prod_out), "ap": mat(head.row_attention_pooling.attn_proj),
            "pae": mat(head.pae_head), "pde": mat(head.pde_head)}
    return w


# PAE, PDE and pTM read only the expectations of their [L,L,64] logits, so the device reduces them: exp(logits - max)
# projected on [bin centres, TM term, ones] and divided by the ones column on the host. The division keeps the
# denominator exact (ttnn.softmax rows sum to ~0.977, see tenstorrent._accurate_softmax). Two [L,L,3] downloads
# replace two fp32 [L,L,64] ones and the host softmaxes over them: 68 vs 303 ms at 512 tokens on Wormhole, PAE within
# 0.03 A of float64 (perf/spd_gap_esmf/conf_proj.py).


# Finding 12 (bxf-of3, 2026-12-18): a stock matmul on a 4D [1, L, L, c] pair view runs 2.4-3.8x slower than the
# same call on the flattened [1, 1, L*L, c] view. The confidence head is the only ESMFold2 stage that calls stock
# matmuls on a pair tensor (the trunk's are custom kernels), so it is the only place the finding can reach here.
# The flattened view holds the same tiles in the same order, so the reshape is metadata and the arithmetic is the
# call's own: the digest must not move.
_CONF_FLAT = env_flag("TT_BIO_ESMFOLD2_CONF_FLAT", None)  # unset: the ef2_conf_flat lever
CONF_FLAT_STATS = [0, 0]  # pair matmuls run flattened, run as the 4D view


def _pair_mm(x, wt, ck):
    """`ttnn.linear(x, wt)` on a [1, L, L, c] pair, flattened to [1, 1, L*L, c] when `ef2_conf_flat` is on."""
    import ttnn
    if E.gate(_CONF_FLAT, "ef2_conf_flat") and len(x.shape) == 4 and int(x.shape[1]) > 1:
        d = [int(v) for v in x.shape]
        y = ttnn.linear(ttnn.reshape(x, (1, 1, d[1] * d[2], d[3])), wt, compute_kernel_config=ck)
        CONF_FLAT_STATS[0] += 1
        return ttnn.reshape(y, (1, d[1], d[2], int(y.shape[-1])))
    CONF_FLAT_STATS[1] += 1
    return ttnn.linear(x, wt, compute_kernel_config=ck)


def _read_narrow(t, ftw=None):
    """Read a device result whose last dim is narrower than a tile. Under ef2_conf_rm the device untilizes it first,
    which drops the tile padding, so PCIe and the host carry the logical columns only. Narrow ROW_MAJOR rows trigger
    a ~10 ms fixed per-page D2H floor (262k rows x 10 B at L=512); reshaping to wide rows before D2H is bit-exact and
    cuts [1,512,512,5] bf16 from 11.2 ms to 2.5 ms."""
    import ttnn
    if not E.gate(None, "ef2_conf_rm"):
        return ftw._to_torch(t) if ftw is not None else torch.Tensor(ttnn.to_torch(t))
    CONF_RM_STATS[0] += 1
    orig_shape = tuple(int(d) for d in t.shape)
    rm = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
    elem_b = 2 if rm.dtype == ttnn.bfloat16 else 4
    total = 1
    for d in orig_shape:
        total *= d
    if (env_flag("TT_BIO_ESMFOLD2_WIDE_D2H", True)
            and len(orig_shape) >= 3 and orig_shape[-1] * elem_b < 128 and total >= 65536):
        w_shape = None
        for h in (256, 512, 1024, 128, 2048):
            if total % h == 0:
                w = total // h
                if 256 <= w <= 65536 and w % 2 == 0:
                    w_shape = (1, 1, h, w)
                    break
        if w_shape is not None:
            r2 = ttnn.reshape(rm, w_shape)
            ttnn.deallocate(rm)
            out = torch.Tensor(ttnn.to_torch(r2)).view(orig_shape)
            ttnn.deallocate(r2)
            return out
    out = torch.Tensor(ttnn.to_torch(rm))
    ttnn.deallocate(rm)
    return out


#: Narrow confidence-head reads that went through the device untilize (ef2_conf_rm), cumulative.
CONF_RM_STATS = [0]


def _expectations_proj_dev(lg, vecs, ck):
    """[1,L,L,64] logits on the device -> unnormalized [1,L,L,K+1] projection on the device."""
    import ttnn
    from .tenstorrent import lever
    if (env_flag("TT_BIO_ESMFOLD2_CONF_EXP_BF16", False)
            or lever("ef2_conf_exp_bf16")):
        x = lg if lg.dtype == ttnn.bfloat16 else ttnn.typecast(lg, ttnn.bfloat16)
        m = ttnn.max(x, dim=-1, keepdim=True)
        d = ttnn.subtract(x, m)
        ttnn.deallocate(m)
        if x is not lg:
            ttnn.deallocate(x)
        e = ttnn.exp(d)
        ttnn.deallocate(d)
        vb = vecs if vecs.dtype == ttnn.bfloat16 else ttnn.typecast(vecs, ttnn.bfloat16)
        pj = _pair_mm(e, vb, ck)
        if vb is not vecs:
            ttnn.deallocate(vb)
        ttnn.deallocate(e)
        return pj
    x = ttnn.typecast(lg, ttnn.float32)
    m = ttnn.max(x, dim=-1, keepdim=True)
    d = ttnn.subtract(x, m)
    for t in (x, m):
        ttnn.deallocate(t)
    e = ttnn.exp(d)
    ttnn.deallocate(d)
    pj = _pair_mm(e, vecs, ck)
    ttnn.deallocate(e)
    return pj


def _expectations_dev(lg, vecs, ck):
    """[1,L,L,64] logits on the device -> [1,L,L,K] host: E[vecs[:, k]] under softmax(logits) per pair."""
    import ttnn
    pj = _expectations_proj_dev(lg, vecs, ck)
    out = _read_narrow(pj).float()
    ttnn.deallocate(pj)
    return out[..., :-1] / out[..., -1:]


def _conf_pair_dev(head, ftw, z, s_n, relpos, bonds, bins, mask, n, tm_per_bin):
    """ConfidenceHead._pair_outputs with the pair on the device; `z` is a device tensor (not freed here) or a host one.

    The sample-independent part (z_norm, the [L,c] broadcasts, relpos, bonds, the outer product) is built once; each
    of the n samples adds its own distance-bin embedding and runs the trunk and heads (the host path batches the same
    n pairs as B=n).

    A device `z` may be padded to the token bucket (`_bucket_len`). Everything then runs at the bucket, so no program
    is built per length: host inputs are zero-padded, the trunk masks the pad, the row pooling gives pad keys weight
    0, and every result is cut to L on the host.
    """
    import ttnn
    if not _device_conf():
        DEVICE_CONF_STATS[1] += 1
        if isinstance(z, ttnn.Tensor):
            L = int(bins.shape[-1])
            z = ftw._to_torch(z)[:, :L, :L].float()
        return type(head)._pair_outputs(head, z, s_n, _host(relpos), _host(bonds), bins, mask, n, tm_per_bin)
    DEVICE_CONF_STATS[0] += 1
    w, ck, L = _conf_weights(head, ftw), ftw.compute_kernel_config, int(bins.shape[-1])
    lin = lambda x, wt: _pair_mm(x, wt, ck)  # noqa: E731

    def ln(x, wb, mod):
        return ttnn.layer_norm(x, weight=wb[0], bias=wb[1], epsilon=mod.eps, compute_kernel_config=ck)

    def swap(old, new):
        ttnn.deallocate(old)
        return new

    zt = z if isinstance(z, ttnn.Tensor) else ftw._from_torch(z.float())
    nb = int(zt.shape[1])  # L, or the token bucket
    pad = lambda t, *dims: _pad_tokens(t, dims, nb)  # noqa: E731
    p0 = ln(zt, w["zn"], head.z_norm)
    if zt is not z:
        ttnn.deallocate(zt)
    if E.gate(_PAIR_INIT, "ef2_pair_init"):  # the [L,c] broadcasts and the lookups added on the device, as z_init
        for t in (pad(head.s_to_z(s_n).unsqueeze(2), 1), pad(head.s_to_z_transpose(s_n).unsqueeze(1), 2)):
            p0 = _add_pair(p0, t, ftw)
        for t in (relpos, bonds):
            if t is not None:
                p0 = _add_pair(p0, t, ftw, nb)
    else:
        host = head.s_to_z(s_n).unsqueeze(2) + head.s_to_z_transpose(s_n).unsqueeze(1)
        for t in (relpos, bonds):
            if t is not None:
                host = host + _host(t)
        p0 = _add_pair(p0, host, ftw, nb)
    a = ftw._from_torch(pad(head.s_to_z_prod_in1(s_n)[:, :, None, :].float(), 1))
    b = ftw._from_torch(pad(head.s_to_z_prod_in2(s_n)[:, None, :, :].float(), 2))
    op = ttnn.multiply(a, b)  # [1,L,1,c] x [1,1,L,c] -> the outer product [1,L,L,c]
    for t in (a, b):
        ttnn.deallocate(t)
    prod = swap(op, lin(op, w["po"]))
    ttnn.add_(p0, prod)
    ttnn.deallocate(prod)
    singles, pae, pde = [], [], []
    nbins_tm = int(tm_per_bin.shape[-1])
    up = lambda *cols: ttnn.from_torch(torch.stack(cols, -1).float().reshape(1, 1, -1, len(cols)),
                                       layout=ttnn.TILE_LAYOUT, device=ftw.tt_device, dtype=ttnn.float32)
    pde_key = f"pde_vecs_{nbins_tm}"
    cached = w.get(pde_key)
    if cached is None:
        centres = torch.linspace(0.0, 32.0, nbins_tm + 1)
        centres = (centres[:-1] + centres[1:]) / 2  # _categorical_mean's bins
        one = torch.ones_like(centres)
        v_pde = up(centres, one)
        w[pde_key] = (centres, one, v_pde)
    else:
        centres, one, v_pde = cached
    n_s = int(bins.shape[0])
    for k in range(n_s):
        et = pair_lookup_device(pad(bins[k], 0, 1), head.dist_bin_pairwise_embed.weight.detach(), ftw.tt_device)
        if k == n_s - 1:
            ttnn.add_(p0, et)
            p = p0
            p0 = None
        else:
            p = ttnn.add(p0, et)
        ttnn.deallocate(et)
        from .tenstorrent import lever
        if (nb == L and p.dtype == ttnn.bfloat16 and len(p.shape) == 4
                and int(p.shape[0]) == 1 and int(p.shape[1]) == int(p.shape[2])
                and int(p.shape[1]) % 32 == 0 and len(ftw.module.blocks) >= 4
                and lever("pair_bfp8z") and not is_wormhole()
                and env_flag("TT_BIO_ESMFOLD2_CONF_TYPECAST", True)):
            x = ttnn.typecast(p, ttnn.bfloat8_b)
            delta = _trunk_on_device(ftw, _DevPair(x, L), to_host=False)
            if delta.dtype != p.dtype:
                d_in = delta
                delta = ttnn.typecast(d_in, p.dtype)
                ttnn.deallocate(d_in)
        else:
            x = ttnn.clone(p)  # the trunk consumes its input; the residual needs p
            delta = _trunk_on_device(ftw, _DevPair(x, L), to_host=False)
        if nb == L:  # an unpadded pair: the trunk padded its own copy
            delta = _unpad(delta, L)
        ttnn.add_(p, delta)
        pair = p
        for t in (x, delta):
            if t is not pair and t.is_allocated():
                ttnn.deallocate(t)
        sc = lin(pair, w["ap"])
        if env_flag("TT_BIO_ESMFOLD2_CONF_DEV_POOL", True):
            sc_rm = ttnn.to_layout(sc, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(sc)
            sc_sl = ttnn.slice(sc_rm, (0, 0, 0, 0), (1, nb, nb, 1))
            sc_r = ttnn.reshape(sc_sl, (1, nb, 1, nb))
            sc_t = ttnn.to_layout(sc_r, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
            for _t in (sc_r, sc_sl, sc_rm):
                if _t.is_allocated():
                    ttnn.deallocate(_t)
            mk_pad = pad(mask[k].bool().cpu(), 0)
            if not bool(mk_pad.all()):
                mt = ftw._from_torch(torch.where(mk_pad, 0.0, -1e9).reshape(1, 1, 1, nb))
                ttnn.add_(sc_t, mt)
                ttnn.deallocate(mt)
            wt = ttnn.softmax(sc_t, dim=-1, numeric_stable=True)
            ttnn.deallocate(sc_t)
        else:
            scores = _read_narrow(sc, ftw)[:, :L, :L, 0].float()
            ttnn.deallocate(sc)
            mk = mask[k:k + 1]
            scores = scores + torch.where(mk[:, None, :].bool(), torch.zeros_like(scores), torch.full_like(scores, -1e9))
            wt = ftw._from_torch(pad(torch.softmax(scores, dim=-1).reshape(1, L, 1, L), 1, 3))
        pooled = ttnn.matmul(wt, pair, compute_kernel_config=ck)  # per row i: weights[i] @ pair[i]
        ttnn.deallocate(wt)
        _tm_cpu = tm_per_bin[k].float().cpu()
        _vpk = (nbins_tm, _tm_cpu.numpy().tobytes())
        v_pae = w.get(_vpk)
        if v_pae is None:
            v_pae = up(centres, _tm_cpu, one)
            w[_vpk] = v_pae
        if env_flag("TT_BIO_ESMFOLD2_CONF_CAT_EXP", True):
            xn_a = ln(pair, w["pae_ln"], head.pae_ln)
            lg_a = swap(xn_a, lin(xn_a, w["pae"]))
            pj_a = swap(lg_a, _expectations_proj_dev(lg_a, v_pae, ck))
            xn_d = ln(pair, w["pde_ln"], head.pde_ln)
            lg_d = swap(xn_d, lin(xn_d, w["pde"]))
            pj_d = swap(lg_d, _expectations_proj_dev(lg_d, v_pde, ck))
            if env_flag("TT_BIO_ESMFOLD2_CONF_NO_CAT", False):
                pae_h = _read_narrow(pj_a).float()[:, :L, :L, :]
                ttnn.deallocate(pj_a)
                pde_h = _read_narrow(pj_d).float()[:, :L, :L, :]
                ttnn.deallocate(pj_d)
                pae.append(pae_h[..., :2] / pae_h[..., 2:3])
                pde.append(pde_h[..., :1] / pde_h[..., 1:2])
            else:
                pj_cat = ttnn.concat([pj_a, pj_d], dim=-1)
                ttnn.deallocate(pj_a)
                ttnn.deallocate(pj_d)
                cat_h = _read_narrow(pj_cat).float()[:, :L, :L, :]
                ttnn.deallocate(pj_cat)
                pae.append(cat_h[..., :2] / cat_h[..., 2:3])
                pde.append(cat_h[..., 3:4] / cat_h[..., 4:5])
        else:
            for norm, key, out, v in ((head.pae_ln, "pae", pae, v_pae), (head.pde_ln, "pde", pde, v_pde)):
                xn = ln(pair, w[key + "_ln"], norm)
                lg = swap(xn, lin(xn, w[key]))
                out.append(_expectations_dev(lg, v, ck)[:, :L, :L, :])
                ttnn.deallocate(lg)
        ttnn.deallocate(pair)
        singles.append(head.row_attention_pooling.out_proj(ftw._to_torch(pooled)[:, :L, 0, :].float()))
        ttnn.deallocate(pooled)
    if p0 is not None and p0.is_allocated():
        ttnn.deallocate(p0)
    pae, pde = torch.cat(pae), torch.cat(pde)
    return torch.cat(singles), (None, None), (pae[..., 0], pde[..., 0], pae[..., 1])


class _ReadoutAdapter(torch.nn.Module):
    """parcae_readout: the host nn.Linear, or a device linear on a device-resident pair."""

    def __init__(self, lin, ftw):
        super().__init__()
        self.lin, self.ftw, self.w = lin, ftw, None

    def forward(self, z):
        if not isinstance(z, _DevPair):
            return self.lin(z)
        import ttnn
        if self.w is None:
            self.w = self.ftw._from_torch(self.lin.weight.detach().t().contiguous().float())
        out = _pair_mm(z.t, self.w, self.ftw.compute_kernel_config)
        ttnn.deallocate(z.t)
        return _DevPair(out, z.seq_len)


def _trunk_on_device(ftw, dev, to_host=True):
    """`E.FoldingTrunk.forward` on an already-resident input, minus the upload.

    The incoming bf16 device tensor is exactly what `_from_torch` would have
    produced from the host fp32 copy, so this is the same computation. With
    `to_host=False` the output stays on the device, still padded to the trunk's
    tile bucket.
    """
    import ttnn

    seq_len = dev.seq_len
    n = _bucket_len(seq_len)
    pad = n - int(dev.t.shape[1])  # 0 for a pair already at the bucket: the trunk takes it as it is
    z, mask = dev.t, None
    if pad:
        z = ttnn.pad(dev.t, [(0, 0), (0, pad), (0, pad), (0, 0)], value=0.0)
    if n != seq_len:
        real = torch.zeros(1, n, n)
        real[:, :seq_len, :seq_len] = 1.0
        mask = ftw._from_torch(real)
    out = ftw.module(z, mask)
    for t in (z if pad and not _aliases(z, out) else None, mask):
        if t is not None:
            try:
                ttnn.deallocate(t)
            except Exception:
                pass
    if not to_host:
        return out
    return ftw._to_torch(out)[:, :seq_len, :seq_len, :]


class _ShimAdapter(_Adapter):
    """LM shim that hands its pair tensor straight to the LM encoder (lever B)."""

    def forward(self, *args, **kw):
        if not _DEVICE_LM_HANDOFF:
            LM_HANDOFF_STATS[1] += 1
            return super().forward(*args, **kw)
        m = self.m
        hs = _to_t(args[0])
        LM_HANDOFF_STATS[0] += 1
        pre = m.is_precombined(hs)
        if pre:
            hs = m.fill_absent(hs)
        L = int(hs.shape[1])
        hs = _pad_tokens(hs, (1,), _bucket_len(L))
        return _DevPair(m.module(m._from_torch(E.flat_layers(hs)), torch.softmax(m._combine, 0), precombined=pre), L)


# reference attribute -> (ttnn wrapper, state-dict prefix, reference kwarg order).
# An empty kwarg tuple means "forward the first positional arg" (trunk/shim/
# distogram). Block counts and MSA head width follow the checkpoint config, so
# the same code loads both ESMFold2 (48 trunk blocks, msa_head_width 16) and
# ESMFold2-Fast (24 trunk blocks, msa_head_width 32) — see _spec().
def _spec(config):
    """Build the component spec for this checkpoint's config (variant-aware)."""
    ft, lm, pc, msa = (config.folding_trunk, config.lm_encoder,
                       config.parcae, config.msa_encoder)
    spec = {
        "inputs_embedder": (lambda: E.InputsEmbedder(), "inputs_embedder.",
            ("aatype", "profile", "deletion_mean", "ref_pos", "atom_attention_mask",
             "ref_space_uid", "ref_charge", "ref_element", "ref_atom_name_chars", "atom_to_token")),
        "rel_pos": (lambda: E.RelPosEncoding(), "rel_pos.",
            ("residue_index", "asym_id", "sym_id", "entity_id", "token_index")),
        "language_model": (lambda: E.LanguageModelShim(), "language_model.", ()),
        "lm_encoder": (lambda: E.FoldingTrunk(lm.n_layers), "lm_encoder.", ()),
        "folding_trunk": (lambda: E.FoldingTrunk(ft.n_layers), "folding_trunk.", ()),
        "parcae_coda": (lambda: E.FoldingTrunk(pc.coda_n_layers), "parcae_coda.", ()),
        "distogram_head": (lambda: E.DistogramHeadModel(), "distogram_head.", ()),
        "structure_head": (lambda: E.StructureHead(sigma_data=16.0), "structure_head.", None),
    }
    # The MSA encoder exists only when enabled (ESMFold2-Fast ships without it),
    # mirroring the reference (model.msa_encoder is None when disabled). Build it
    # only then — patch_esmfold2 likewise uses it only if model.msa_encoder is set.
    if getattr(msa, "enabled", True):
        spec["msa_encoder"] = (
            lambda: E.MSAEncoder(msa.n_layers, msa.n_heads_msa, msa.msa_head_width),
            "msa_encoder.",
            ("x_pair", "x_inputs", "msa_oh", "has_deletion", "deletion_value", "msa_attention_mask"))
    return spec


def _components(sd, config):
    sub = lambda p: {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}
    built = {}
    for name, (factory, prefix, argnames) in _spec(config).items():
        mod = factory()
        mod.load_state_dict(sub(prefix), strict=False)
        cls = _StructureHeadAdapter if argnames is None else _Adapter
        cls = _ShimAdapter if name == "language_model" else cls
        built[name] = cls(mod, *(argnames or ()))
    return built


def _msa_per_loop(kw, total_steps, max_depth, col_rate):
    """The MSA encoder's inputs for each trunk loop, the way esm 3.4.1 draws them
    (`model.py` forward + `_run_one_loop`, `layers.py::maybe_apply_msa_column_masking` /
    `maybe_subsample_msa`): `col_rate` of the columns masked once in every row but the query,
    then, when the MSA is deeper than `max_depth`, a fresh `max_depth`-row subsample per loop
    that always keeps the query. Draws come from the global torch RNG, which `fold()` seeds.

    `kw` holds the vendored forward's tensors, rows on axis 2: `msa_oh` [B,L,M,C] and
    `has_deletion` / `deletion_value` / `msa_attention_mask` [B,L,M]. Returns one kwargs dict
    per loop, or a single one when every loop would see the same MSA.
    """
    mask, oh = kw["msa_attention_mask"], kw["msa_oh"]
    B, L, M = mask.shape
    if col_rate > 0 and M > 1:
        keep = (torch.rand(B, L) >= col_rate)[:, :, None].expand(B, L, M).clone()
        keep[:, :, 0] = True
        mask = (mask.bool() & keep.to(mask.device)).to(mask.dtype)
        # the bias-free embed needs masked entries zeroed, as upstream does before the encoder
        oh = oh * mask.unsqueeze(-1).to(oh.dtype)
    kw = dict(kw, msa_attention_mask=mask, msa_oh=oh)
    if not max_depth or M <= max_depth:
        return [kw]
    loops = []
    for _ in range(total_steps):
        idx = torch.zeros(max_depth, dtype=torch.long)
        idx[1:] = torch.randperm(M - 1)[: max_depth - 1] + 1
        idx = idx.sort().values
        loops.append(dict(kw, **{k: kw[k].index_select(2, idx.to(kw[k].device))
                                 for k in ("msa_oh", "has_deletion", "deletion_value",
                                           "msa_attention_mask")}))
    return loops


# The device keep mask crosses PCIe as bits: 32 rows of the pair per int32 word (`_fold_words`), 8 MB a loop
# at 512 aa instead of the 128 MB bf16 mask (2.2 s of uploads per fold, p300c). Same mask, same output.
_PACKED_KEEP = True
_KEEP_BITS = 16
# A dyadic dropout p draws the packed words directly (`_draw_packed_keep`); off = the float draw.
# Unset follows the ef2_bit_draw lever (LEVERS_FAST), see esmfold2.gate.
_BIT_DRAW = env_flag("TT_BIO_ESMFOLD2_BIT_DRAW", None)



def _pack_keep(keep):
    """bool [B, L, ...] -> int32 [B, L / 16, ...]: row j * L/16 + g of `keep` is bit j of word row g."""
    k = keep.unflatten(1, (_KEEP_BITS, keep.shape[1] // _KEEP_BITS)).to(torch.int32)
    w = k[:, 0].clone()
    for j in range(1, _KEEP_BITS):
        w |= k[:, j] << j
    return w


def _dyadic(p, max_bits=_KEEP_BITS):
    """(k, m) with p == k / 2**m, 0 < p < 1, or None when p is not such a fraction of at most `max_bits` bits."""
    if not 0 < p < 1:
        return None
    for m in range(1, max_bits + 1):
        k = p * (1 << m)
        if k == int(k):
            return int(k), m
    return None


def _draw_packed_keep(shape, p, gen):
    """`_pack_keep(torch.rand(shape) >= p)` in law, drawn as the packed words themselves.

    For p = k / 2**m every mask bit is an m-bit uniform integer u, dropped when u < k; the m bits
    of 16 elements come from m random 16-bit words and the comparison runs bitwise, MSB first, on
    whole words. p = 0.25 (ESMFold2's LM dropout) is two words and two ops per 16 elements, where
    the float draw spent a 32-bit uniform, a compare and a bit-pack on each element: 0.54 s a loop
    at 512 aa against 0.03 s (p150a host), on the thread the device loop waits for.
    """
    k, m = _dyadic(p)
    w = (shape[0], shape[1] // _KEEP_BITS, *shape[2:])
    full = (1 << _KEEP_BITS) - 1
    lt = torch.zeros(w, dtype=torch.int32)
    eq = torch.full(w, full, dtype=torch.int32)
    for i in reversed(range(m)):
        r = torch.randint(0, 1 << _KEEP_BITS, w, dtype=torch.int32, generator=gen)
        if k >> i & 1:
            lt |= eq & ~r
            eq &= r
        else:
            eq &= ~r
    return ~lt & full


def _fold_words(w):
    """`_pack_keep`'s 16-bit words two to an int32: word row g holds rows g (low half) and g + n/2 (high half).

    The draw keeps its 16-bit stream, so the mask is the same; only half the bytes cross PCIe (0.88 s of
    uploads a fold at 1024 aa on Wormhole). An odd word count stays as it is.
    """
    if w.shape[1] % 2:
        return w
    h = w.shape[1] // 2
    return w[:, :h] | (w[:, h:] << _KEEP_BITS)


def _keep_rows(rows):
    """Rows the packed keep mask carries for a pair of `rows` rows: `rows` on a multiple of 16, else the next
    multiple of 32 (an even word count, so `_fold_words` pairs them). The rows past `rows` are padding.

    Without it a length off the 16 grid (15 of 16 lengths, JapanFold's 640-767 aa complexes among them) sent the
    bf16 mask instead: 286 MB a loop at 748 aa against 18 MB packed, 1.45 s of uploads a fold (p150a, d748)."""
    return rows if rows % _KEEP_BITS == 0 else -(-rows // (2 * _KEEP_BITS)) * 2 * _KEEP_BITS


def _packed_keep(keep):
    """bool keep mask [B, L, ...] -> `_fold_words(_pack_keep(...))` over `_keep_rows(L)` rows, the padding dropped."""
    pad = _keep_rows(keep.shape[1]) - keep.shape[1]
    if pad:
        keep = torch.cat([keep, keep.new_zeros((keep.shape[0], pad, *keep.shape[2:]))], dim=1)
    return _fold_words(_pack_keep(keep))


def _unpack_keep_dev(w, device, rows, drawn=None):
    """`_pack_keep`'s words (or `_fold_words`' pairs of them) to the bf16 0/1 mask of `rows` rows on the device.
    `drawn` is the row count the words were packed for when `rows` asks for more: the rows past the words are 0.

    Slab i is bit j + 16 k of every word (j, k = divmod(i, halves)), rows i * W to (i + 1) * W of the mask for W word
    rows: in row order, so `_keep_rows`' padding is the tail of the last slabs and is never built."""
    import ttnn
    from tt_bio.tenstorrent import upload

    wt = upload(w, dtype=ttnn.int32, device=device)
    W = int(w.shape[1])
    halves = _keep_rows(drawn or rows) // (_KEEP_BITS * W)
    out = []
    for i in range(-(-rows // W)):
        j, k = divmod(i, halves)
        s = ttnn.bitwise_right_shift(wt, j + k * _KEEP_BITS) if i else wt
        b = ttnn.bitwise_and(s, 1)
        if i:
            ttnn.deallocate(s)
        r = ttnn.typecast(b, ttnn.bfloat16)
        ttnn.deallocate(b)
        if (i + 1) * W > rows:
            end = [int(d) for d in r.shape]
            end[1] = rows - i * W
            full, r = r, ttnn.slice(r, [0, 0, 0, 0], end)
            ttnn.deallocate(full)
        out.append(r)
    ttnn.deallocate(wt)
    m = ttnn.concat(out, dim=1)
    for r in out:
        ttnn.deallocate(r)
    return m


def _keep_mul(t, w, drawn):
    """`_unpack_keep_dev(w, ...) * t` in one program (tt_bio/keep_mul.py, lever ef2_keep_mul), bit-identical; None
    where it declines. The words cross PCIe as before; the bf16 mask is never built."""
    import ttnn
    from tt_bio.keep_mul import keep_mul
    from tt_bio.tenstorrent import upload

    wt = upload(w, dtype=ttnn.int32, device=t.device())
    m = keep_mul(t, wt, _keep_rows(drawn) // (_KEEP_BITS * int(w.shape[1])))
    ttnn.deallocate(wt)
    return m


# Off = a length off the 16 grid sends the bf16 mask, as before `_keep_rows` (perf/spd_gap_esmf/ab.py flips it).
PAD_KEEP = True


def _packable(shape):
    return _PACKED_KEEP and len(shape) == 4 and (PAD_KEEP or shape[1] % _KEEP_BITS == 0)


def _lm_dropout(lm_z, p, keep=None):
    """esm 3.4.1's per-loop `F.dropout(lm_z, p, training=True)` (`model.py::_run_one_loop`).

    The keep mask comes from the global torch RNG, which `fold()` seeds, so the draw follows the
    seed and not the card. A device-resident pair is masked on the device: the 0/1 mask is exact
    in bf16, the 1/(1-p) scale is applied after it rather than baked into the mask. `keep` is an
    already drawn host mask (`_KeepDraws`): int32 words from `_fold_words`, or bf16 0/1.
    """
    if not isinstance(lm_z, _DevPair):
        return lm_z * torch.empty(lm_z.shape).bernoulli_(1.0 - p).to(lm_z.dtype) / (1.0 - p)
    import ttnn

    t, n = lm_z.t, int(lm_z.t.shape[1])
    if keep is None:
        keep = torch.empty(lm_z.shape).bernoulli_(1.0 - p).to(torch.bfloat16)
        if _packable(keep.shape):
            keep = _packed_keep(keep.bool())
    # The mask is drawn for the real pair and padded to the resident one: the draw does not depend on the bucket.
    if keep.dtype == torch.int32:
        w = _pad_tokens(keep, (2,), n)
        m = _keep_mul(t, w, lm_z.seq_len or n) if E.gate(None, "ef2_keep_mul") else None
        if m is None:
            m = ttnn.multiply_(_unpack_keep_dev(w, t.device(), n, lm_z.seq_len), t)
    else:
        keep = _pad_tokens(keep, (1, 2), n)
        # Uploaded row-major and tiled on the device: a tile-layout from_torch tilizes the pair-sized
        # mask on the host, 0.24 s a loop at 512 aa (cProfile, p300c), with the device waiting.
        rm = ttnn.from_torch(keep, device=t.device(), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)
        m = ttnn.to_layout(rm, ttnn.TILE_LAYOUT)
        ttnn.deallocate(rm)
        # In place on the mask: the dropout allocates no pair-sized buffer of its own. A fresh one did not fit the
        # fragmented DRAM of a warm 1536 aa ESMFold2 fold on Wormhole (largest free block 100.2 of 100.7 MB a bank).
        m = ttnn.multiply_(m, t)
    m = ttnn.multiply_(m, 1.0 / (1.0 - p))
    return _DevPair(m, lm_z.seq_len)


class _KeepDraws:
    """The fold's per-loop LM dropout masks, each drawn (and bit-packed, `_pack_keep`) on a host
    thread while the device runs the previous loop. Only torch runs on the thread; the upload
    stays on the caller's.

    The generator is seeded with one draw from the global torch RNG, so the masks follow the
    fold's seed and not the card. Drawing them inline cost ~0.4 s of host time per loop at 512 aa.
    """

    def __init__(self, shape, p, n):
        from concurrent.futures import ThreadPoolExecutor

        self.gen = torch.Generator().manual_seed(int(torch.randint(2 ** 62, ())))
        self.shape, self.p, self.left = shape, p, n
        self.pool = ThreadPoolExecutor(1)
        self.nxt = self.pool.submit(self._draw)

    def _draw(self):
        if E.gate(_BIT_DRAW, "ef2_bit_draw") and _packable(self.shape) and _dyadic(self.p):
            shape = (self.shape[0], _keep_rows(self.shape[1]), *self.shape[2:])
            return _fold_words(_draw_packed_keep(shape, self.p, self.gen))
        keep = torch.rand(self.shape, generator=self.gen) >= self.p
        return _packed_keep(keep) if _packable(self.shape) else keep.to(torch.bfloat16)

    def take(self):
        keep = self.nxt.result()
        self.left -= 1
        self.nxt = self.pool.submit(self._draw) if self.left > 0 else None
        if self.nxt is None:
            self.pool.shutdown(wait=False)
        return keep


# The per-loop injection on the device. Since the LM dropout is redrawn every trunk loop
# (43f72be60) the injection `b_mat @ LN(msa_pair + lm_encoder(dropout(lm_z)))` is per-loop,
# and on the host each loop paid the LM encoder's download, a host LayerNorm and linear over
# L^2 x 256, and the upload. On the device the LM encoder's output never leaves it. Declined
# (host path) when the MSA draw itself changes per loop.
_DEVICE_INJECTION = True
INJECTION_STATS = [0, 0]  # [loops served on the device, loops on the host]


def set_device_injection(on: bool) -> None:
    global _DEVICE_INJECTION
    _DEVICE_INJECTION = bool(on)


# The resident trunk's pair-sized transfers (z, the injection, its base, the trunk output) tilize on the chip
# (tenstorrent.upload / download, bit for bit the host permutation). Off = host tilize in ttnn.from_torch.
DEVICE_UPLOAD = True
EF2_INJECT_FUSE = False
WH_LM_COMB_FOLD = False
_DEV_PAIR_STATE = env_flag("TT_BIO_ESMFOLD2_DEV_PAIR_STATE", None)
DEV_PAIR_STATE_STATS = [0, 0]  # [on-device rand+erfinv, host draw+upload]
_DEV_LM_DROPOUT = env_flag("TT_BIO_ESMFOLD2_DEV_LM_DROPOUT", None)
DEV_LM_DROPOUT_STATS = [0, 0]  # [on-device dropout, host keep mask]

#: Cast the fold's resident pair to bf16 on a host thread instead of the main one. Nothing reads `zt` until
#: the trunk's first step has built its injection, so the cast (268 MB at 512 aa, 9 % of the fold's
#: main-thread CPU) runs beside that device work instead of in front of it. Bit-exact: `upload` does the same
#: cast itself, so the bytes that cross PCIe are the ones the inline path sent. Unset follows the ef2_zt_bg lever.
_ZT_BG = env_flag("TT_BIO_ESMFOLD2_ZT_BG", None)
ZT_BG_STATS = [0, 0]  # [folds whose pair cast ran on the pool, folds that cast inline]

# Off = esm 3.4.1's inline draw from the global RNG (perf/spd_gap_esmf/ab.py flips it between folds).
PAIR_STATE_THREAD = True


# The pair state's truncated normal drawn by rejection: a standard normal, the 0.27 % outside +-3
# redrawn until none is left. Same distribution as torch's trunc_normal_ (inverse-CDF through erfinv),
# other values for a seed; 0.20 vs 1.23 s at 512 aa on qb2's host. Off = trunc_normal_ (A/B flag).
TRUNC_REJECT = True


def _trunc_normal_reject(shape, g):
    x = torch.randn(shape, generator=g)
    flat = x.view(-1)
    idx = (flat.abs() > 3.0).nonzero().squeeze(1)
    while idx.numel():
        flat[idx] = torch.randn(idx.numel(), generator=g)
        idx = idx[flat[idx].abs() > 3.0]
    return x


class _PairStateDraw:
    """The trunk's initial pair state, esm 3.4.1's `_init_pair_state`: a truncated normal over the
    [B, L, L, c_z] pair in float32, ~1 s of host at 512 aa that the device used to wait for. It is
    drawn on a host thread from the fold's first line, while the device runs the input embedding,
    ESMC-6B and the LM projection, from a copy of the global RNG taken there. `take` then moves the
    global RNG past the draw, so every later draw follows the seed as the inline one would. With
    TRUNC_REJECT the state's values differ from esm's trunc_normal_ (same distribution); off, they are
    bit for bit the inline ones. If anything drew from the global RNG in between, or no draw was started,
    `take` runs the same `_draw` on the spot, so a seed gives one state whichever way it was drawn.
    """

    def __init__(self):
        self.pool = self.key = self.nxt = self.rng = None

    @staticmethod
    def _draw(shape, rng):
        std = (2.0 / (5.0 * shape[-1])) ** 0.5
        g = torch.Generator()
        g.set_state(rng)
        if TRUNC_REJECT:
            state = _trunc_normal_reject(shape, g).mul_(std)
        else:
            state = torch.nn.init.trunc_normal_(torch.empty(shape, dtype=torch.float32), mean=0.0, std=std,
                                                a=-3 * std, b=3 * std, generator=g)
        return state, g.get_state()

    def start(self, shape):
        from concurrent.futures import ThreadPoolExecutor

        if self.pool is None:
            self.pool = ThreadPoolExecutor(1)
        self.key, self.rng = tuple(shape), torch.get_rng_state()
        self.nxt = self.pool.submit(self._draw, self.key, self.rng)

    def take(self, ref):
        nxt, key, rng, self.nxt = self.nxt, self.key, self.rng, None
        if nxt is None or key != tuple(ref.shape) or not torch.equal(torch.get_rng_state(), rng):
            state, after = self._draw(tuple(ref.shape), torch.get_rng_state())
        else:
            state, after = nxt.result()
        torch.set_rng_state(after)
        return state.to(ref.dtype)


# z_init = z_init_1(x)[i] + z_init_2(x)[j] + relpos[i,j] + bonds[i,j] summed on the device: the host built three
# fp32 [L,L,256] tensors (0.26 s at 512 tokens on qb1) and uploaded the sum. Relative positions stay a PairLookup
# (codes + rows) that the diffusion conditioning and the confidence head build on the device with one embedding,
# so the 134 MB bf16 relpos pair never crosses PCIe. Not bit-exact: the parts are rounded to bf16 before the sum.
_PAIR_INIT = env_flag("TT_BIO_ESMFOLD2_PAIR_INIT", None)  # unset: the ef2_pair_init lever
PAIR_INIT_STATS = [0, 0]  # folds whose pair init ran on the device, on the host


def _host(x):
    """The host tensor of a pair that may be device-resident (_DevPair) or a lookup (PairLookup)."""
    return x.to_host() if isinstance(x, _DevPair) else x.host() if isinstance(x, E.PairLookup) else x


def _install_pair_init(model):
    import types

    import ttnn

    host_init, ftw, rel = model._pair_init, model.folding_trunk.m, model.rel_pos.m

    def _pair_init(self, x, residue_index, asym_id, sym_id, entity_id, token_index, token_bonds):
        if not (E.gate(_PAIR_INIT, "ef2_pair_init") and E.gate(E.RELPOS_LOOKUP, "ef2_relpos_lookup") and x.shape[0] == 1):
            PAIR_INIT_STATS[1] += 1
            return host_init(x, residue_index, asym_id, sym_id, entity_id, token_index, token_bonds)
        PAIR_INIT_STATS[0] += 1
        relpos = rel.rows(residue_index, asym_id, sym_id, entity_id, token_index)
        bonds = self.token_bonds(token_bonds.float()) if bool(token_bonds.any()) else None
        L = x.shape[1]
        n = _bucket_len(L)
        zi, zj = (ftw._from_torch(_pad_tokens(t.float(), (d,), n))
                  for t, d in ((self.z_init_1(x).unsqueeze(2), 1), (self.z_init_2(x).unsqueeze(1), 2)))
        z = ttnn.add(zi, zj)  # [1,n,1,c] + [1,1,n,c] -> [1,n,n,c]
        ttnn.deallocate(zi)
        ttnn.deallocate(zj)
        for t in (relpos, bonds):
            if t is not None:
                z = _add_pair(z, t, ftw, n)
        return _DevPair(z, L), relpos, bonds

    model._pair_init = types.MethodType(_pair_init, model)


def _add_pair(z, t, ftw, n=None):
    """`z + t` on the device for a host pair or a PairLookup; frees `z`'s old buffer and the upload.
    `n` pads `t` to a `z` held at the bucket."""
    import ttnn
    if n is not None:
        t = (E.PairLookup(_pad_tokens(t.codes, (1, 2), n), t.rows) if isinstance(t, E.PairLookup)
             else _pad_tokens(t, (1, 2), n))
    tt = t.device(ftw.tt_device) if isinstance(t, E.PairLookup) else ftw._from_torch(t.float())
    if z.dtype == tt.dtype and tuple(z.shape) == tuple(tt.shape) and not z.is_sharded():
        ttnn.add_(z, tt)
        ttnn.deallocate(tt)
        return z
    out = ttnn.add(z, tt)
    ttnn.deallocate(z)
    ttnn.deallocate(tt)
    return out


def _install_pair_state_draw(model):
    """Start `_PairStateDraw` at forward entry; `_init_pair_state` takes the result (or draws on device)."""
    import functools
    import inspect
    import math
    import types

    draw = _PairStateDraw()
    fwd = model.forward
    sig = inspect.signature(fwd)
    c_z = model.config.d_pair

    def _use_dev(b):
        return (b == 1 and not model.training
                and E.gate(_DEV_PAIR_STATE, "ef2_dev_pair_state"))

    @functools.wraps(fwd)
    def forward(*args, **kwargs):
        mask = sig.bind(*args, **kwargs).arguments["token_attention_mask"]
        if PAIR_STATE_THREAD and not _use_dev(int(mask.shape[0])):
            draw.start((mask.shape[0], mask.shape[1], mask.shape[1], c_z))
        return fwd(*args, **kwargs)

    def _init_pair_state(self, ref):
        if _use_dev(int(ref.shape[0])):
            import ttnn
            L, cz = int(ref.shape[1]), int(ref.shape[-1])
            n = _bucket_len(L)
            std = math.sqrt(2.0 / (5.0 * cz))
            seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
            u = ttnn.rand((1, n, n, cz), device=self.folding_trunk.m.tt_device,
                          dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                          low=-0.9973002, high=0.9973002, seed=seed)
            e = ttnn.erfinv(u)
            ttnn.deallocate(u)
            zt = ttnn.multiply(e, std * math.sqrt(2.0))
            ttnn.deallocate(e)
            DEV_PAIR_STATE_STATS[0] += 1
            return _DevPair(zt, L)
        DEV_PAIR_STATE_STATS[1] += 1
        return draw.take(ref)

    model.forward = forward
    model._init_pair_state = types.MethodType(_init_pair_state, model)


def _install_resident_trunk_loop(model):
    """Replace the reference `_run_one_loop` with an on-device, resident-z version.

    Two wins over the per-module reference loop:
      * Each loop draws what esm 3.4.1 draws: the LM pair input gets a fresh
        `lm_encoder.lm_dropout` mask (upstream keeps it on in eval, as in training;
        `_lm_dropout`) and the MSA encoder a fresh row subsample when the MSA is
        deeper than `msa_encoder.max_depth` (`_msa_per_loop`). Only what no loop
        redraws is computed once.
      * The pair state z stays resident on the TT device across all trunk
        iterations: the parcae recurrence (a*z + inject) and the folding trunk
        both run on-device, so the ~L²·256 pair tensor is never round-tripped
        (host<->device, with tile-layout conversion) per loop.
    """
    import types

    import ttnn

    from tt_bio import esmfold2 as E

    ftw = model.folding_trunk.m  # _Adapter.m -> E.FoldingTrunk TorchWrapper
    overwrite = bool(getattr(model.config, "msa_encoder_overwrite", True))

    msa_cfg = getattr(model.config, "msa_encoder", None)
    max_depth = getattr(msa_cfg, "max_depth", None)
    col_rate = float(getattr(msa_cfg, "column_mask_rate", 0.0) or 0.0)
    lm_cfg = getattr(model.config, "lm_encoder", None)
    lm_p = float(getattr(lm_cfg, "lm_dropout", 0.0) or 0.0) \
        if getattr(lm_cfg, "per_loop_lm_dropout", False) else 0.0

    def _run_one_loop(self, z, z_init, lm_z, _msa_kwargs, pair_mask, a, b_mat, total_steps):
        use_lm = lm_z is not None and self.lm_encoder is not None

        def lm_refined():
            x = _lm_dropout(lm_z, lm_p) if lm_p else lm_z
            if isinstance(x, _DevPair):
                out = _trunk_on_device(self.lm_encoder.m, x)
                if x is not lm_z:
                    ttnn.deallocate(x.t)
            else:
                out = self.lm_encoder(x.to(z_init.dtype), pair_attention_mask=pair_mask)
            return out.to(z_init.dtype)

        msa_loops = None
        if self.msa_encoder is not None and _msa_kwargs is not None:
            msa_loops = _msa_per_loop(_msa_kwargs, total_steps, max_depth, col_rate)

        def msa_inject(msa_kw):
            # reference passes x_pair (the current pair state) separately from _msa_kwargs
            x_pair = z_init.t if isinstance(z_init, _DevPair) else z_init
            msa_pair = self.msa_encoder(x_pair=x_pair, **msa_kw).to(z_init.dtype)
            dram_peak("esmfold2/msa-encoder")
            return msa_pair if overwrite else (_host(z_init) + msa_pair)

        # The injection is loop-invariant only when no loop redraws its LM dropout or MSA rows.
        per_loop = (use_lm and bool(lm_p)) or (msa_loops is not None and len(msa_loops) > 1)
        # The MSA encoder reads z_init and the loop's MSA draw. With one draw for every loop
        # (an MSA no deeper than max_depth) its output is the same in every loop, so it is
        # encoded once even when the LM dropout makes the rest of the injection per-loop.
        # When the injection is built on the device that pair stays there. The host round trip it
        # replaces downloaded and re-uploaded the same bf16 values (L^2 x 128): 0.4 s of a 512 aa
        # fold and 1.1 s at 748 aa on Wormhole.
        msa_fixed = None
        if msa_loops is not None and len(msa_loops) == 1:
            if _DEVICE_INJECTION and per_loop and overwrite and isinstance(lm_z, _DevPair):
                x_pair = z_init.t if isinstance(z_init, _DevPair) else z_init
                out = self.msa_encoder(x_pair=x_pair, to_host=False, **msa_loops[0])
                if out.dtype != ttnn.bfloat16:
                    out = ttnn.typecast(out, ttnn.bfloat16)
                msa_fixed = _DevPair(out, lm_z.seq_len)
                dram_peak("esmfold2/msa-encoder")
            else:
                msa_fixed = msa_inject(msa_loops[0])
        if msa_fixed is not None and overwrite and isinstance(z_init, _DevPair):
            ttnn.deallocate(z_init.t)  # nothing reads z_init past the MSA encoder

        def inject_proj(msa_kw):
            refined = lm_refined() if use_lm else None
            z_inject = _host(z_init)
            if msa_fixed is not None:
                z_inject = msa_fixed
            elif msa_kw is not None:
                z_inject = msa_inject(msa_kw)
            if refined is not None:
                z_inject = z_inject + refined
            injected = self.parcae_input_norm(z_inject)
            return F.linear(injected.to(z.dtype), b_mat)  # [1,L,L,256] (host)

        from tt_bio import tenstorrent as T

        def up(t):
            return T.upload(t, device=ftw.tt_device) if DEVICE_UPLOAD else ftw._from_torch(t)

        # --- resident-z recurrence on device ---
        Lp = z.shape[1]
        pad = (-Lp) % E.PAD_MULTIPLE
        padz = lambda t: F.pad(t, (0, 0, 0, pad, 0, pad)) if pad else t
        mask = None
        if pad:
            real = torch.zeros(1, Lp + pad, Lp + pad)
            real[:, :Lp, :Lp] = 1.0
            mask = ftw._from_torch(real)
            real4 = ftw._from_torch(real.unsqueeze(-1))  # zeroes the pad of a pair built at the bucket
        # A per-loop MSA draw is encoded on the device each loop (overwrite: the MSA pair IS the base).
        msa_dev = msa_loops is not None and msa_fixed is None
        on_dev = (_DEVICE_INJECTION and per_loop and isinstance(lm_z, _DevPair)
                  and (not msa_dev or overwrite))
        dev_drop = on_dev and lm_p > 0.0 and E.gate(_DEV_LM_DROPOUT, "ef2_dev_lm_dropout")
        # The first keep mask draws on its thread while the uploads below run (no RNG use in between).
        draws = _KeepDraws(lm_z.shape, lm_p, total_steps) if (on_dev and not dev_drop) else None
        if isinstance(z, _DevPair):
            zt_pool = zt_cast = None
            zt = z.t
            if pad and int(zt.shape[1]) != Lp + pad:
                src = zt
                zt = ttnn.pad(src, [(0, 0), (0, pad), (0, pad), (0, 0)], value=0.0)
                ttnn.deallocate(src)
            elif pad:
                zt = ttnn.multiply_(zt, real4)
        elif E.gate(_ZT_BG, "ef2_zt_bg"):
            from concurrent.futures import ThreadPoolExecutor

            zt_dt = torch.bfloat16 if DEVICE_UPLOAD else torch.float32
            zt_pool = ThreadPoolExecutor(1)
            zt_cast, zt = zt_pool.submit(lambda: padz(z).to(zt_dt)), None
            ZT_BG_STATS[0] += 1
        else:
            zt_pool = zt_cast = None
            zt = up(padz(z).float())
            ZT_BG_STATS[1] += 1
        ipt = None if per_loop else up(
            padz(inject_proj(msa_loops[0] if msa_loops else None)).float())
        at = ftw._from_torch(a.reshape(1, 1, 1, -1).float())  # parcae a, broadcasts over L,L
        if on_dev:
            # What no loop redraws, uploaded once: the MSA pair (or z_init), LN and b_mat.
            base = None if msa_dev else msa_fixed if msa_fixed is not None else z_init
            if base is None:
                pass
            elif isinstance(base, _DevPair) and int(base.t.shape[1]) != Lp + pad:
                # Nothing reads the unpadded pair past this point (the caller drops z_init after the loop), and
                # keeping it beside the padded copy is a second [L,L,c] for the whole trunk: on a 12 GiB Wormhole
                # chip that OOMed ESMFold2-Fast --fast at ~800 tokens.
                src = base.t
                base = ttnn.pad(src, [(0, 0), (0, pad), (0, pad), (0, 0)], value=0.0)
                ttnn.deallocate(src)
            elif isinstance(base, _DevPair):
                base = ttnn.multiply_(base.t, real4) if pad else base.t
            else:
                base = up(padz(base).float())
            norm = self.parcae_input_norm
            ln_w, ln_b = (ttnn.from_torch(t.detach().float(), device=ftw.tt_device,
                                          layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
                          for t in (norm.weight, norm.bias))
            b_t = ftw._from_torch(b_mat.t().contiguous().float())
            ck = ftw.compute_kernel_config

        def msa_base(msa_kw):
            """This loop's MSA pair on the device, padded like `base`."""
            x_pair = z_init.t if isinstance(z_init, _DevPair) else z_init
            out = self.msa_encoder(x_pair=x_pair, to_host=False, **msa_kw)
            dram_peak("esmfold2/msa-encoder")
            if pad and int(out.shape[1]) != Lp + pad:
                src = out
                out = ttnn.pad(src, [(0, 0), (0, pad), (0, pad), (0, 0)], value=0.0)
                ttnn.deallocate(src)
            elif pad:
                out = ttnn.multiply_(out, real4)
            return out

        def _draw_lm_x():
            if dev_drop:
                seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
                DEV_LM_DROPOUT_STATS[0] += 1
                return _DevPair(
                    ttnn.experimental.dropout(lm_z.t, probability=lm_p, scale=1.0 / (1.0 - lm_p), seed=seed),
                    lm_z.seq_len,
                )
            DEV_LM_DROPOUT_STATS[1] += 1
            return _lm_dropout(lm_z, lm_p, draws.take())

        def inject_dev(step):
            # A per-loop MSA pair is encoded before the LM pair is refined: the MSA encoder is the tighter of the two
            # on a 12 GiB chip, and in the other order it runs with the refined pair held beside it.
            b = base if base is not None else msa_base(msa_loops[min(step, len(msa_loops) - 1)])
            x = _draw_lm_x()
            refined = _trunk_on_device(self.lm_encoder.m, x, to_host=False)
            if not _aliases(refined, x.t):
                ttnn.deallocate(x.t)
            s = ttnn.add(b, refined)
            ttnn.deallocate(refined)
            if b is not base:
                ttnn.deallocate(b)
            n = ttnn.layer_norm(s, weight=ln_w, bias=ln_b, epsilon=norm.eps, compute_kernel_config=ck)
            ttnn.deallocate(s)
            out = _pair_mm(n, b_t, ck)
            ttnn.deallocate(n)
            # The host path pads the projection with zeros and LN(0) @ b is not zero. One multiply at the bucket
            # zeroes it; the slice and pad it replaces compiled for every length.
            return ttnn.multiply_(out, real4) if pad else out

        from . import pair_inject as _pair_inject
        for _step in range(total_steps):
            E.report_progress("trunk", _step, total_steps)
            if on_dev and not pad and EF2_INJECT_FUSE:
                b = base if base is not None else msa_base(msa_loops[min(_step, len(msa_loops) - 1)])
                x = _draw_lm_x()
                refined = _trunk_on_device(self.lm_encoder.m, x, to_host=False)
                if not _aliases(refined, x.t):
                    ttnn.deallocate(x.t)
                if zt is None:
                    zt = up(zt_cast.result())
                    zt_pool.shutdown(wait=False)
                znew = _pair_inject.fused_inject(b, refined, ln_w, ln_b, b_t, at, zt, ck, eps=norm.eps)
                ttnn.deallocate(refined)
                if b is not base:
                    ttnn.deallocate(b)
                if znew is not None:
                    INJECTION_STATS[0] += 1
                    zt = ftw.module(znew, mask)
                    continue
                raise RuntimeError("pair_inject.fused_inject declined unexpectedly")
            if on_dev:
                ipt = inject_dev(_step)
                INJECTION_STATS[0] += 1
            elif per_loop:
                ipt = up(padz(inject_proj(
                    msa_loops[min(_step, len(msa_loops) - 1)] if msa_loops else None)).float())
                INJECTION_STATS[1] += 1
            if zt is None:  # the backgrounded cast, joined behind the first step's injection
                zt = up(zt_cast.result())
                zt_pool.shutdown(wait=False)
            az = ttnn.multiply(zt, at)
            ttnn.deallocate(zt)
            znew = ttnn.add(az, ipt)
            ttnn.deallocate(az)
            if per_loop:
                ttnn.deallocate(ipt)
                ipt = None
            zt = ftw.module(znew, mask)  # folding trunk consumes znew, returns new z
        dram_peak("esmfold2/trunk-done")
        tail = _device_tail()
        DEVICE_TAIL_STATS[not tail] += 1
        if tail:
            z_out, zt = _DevPair(zt, Lp), None  # still at the bucket: the readout is per position, the coda masks
        else:
            z_out = (T.download(zt) if DEVICE_UPLOAD else ftw._to_torch(zt))[:, :Lp, :Lp, :].to(z.dtype)
        for t in (zt, ipt, at, mask, real4 if pad else None) + ((base, ln_w, ln_b, b_t) if on_dev else ()):
            if t is not None:
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
        return z_out

    model._run_one_loop = types.MethodType(_run_one_loop, model)


def patch_esmfold2(model, esmc_repo: str = "biohub/ESMC-6B", persistent_lm: bool = True,
                   fast: bool = False, lm_b8: bool | None = None):
    """Replace every neural submodule of `model` with its ttnn implementation.

    After this, a normal `model.forward(...)` / input-builder fold runs the whole
    network on the TT device. Returns `model` for chaining.

    With ``persistent_lm=True`` (default) the ESMC-6B device weights stay
    resident across folds — so predicting many proteins in one process keeps all
    weights loaded (tt-bio style: pay the ~60 s ESMC load once on the first
    fold, then reuse). The trunk / encoders / structure-head weights are always
    resident. This fits the full supported range: a single Blackhole holds the
    resident 6B (~12.8 GB) plus the L=1024 trunk/diffusion activations with room
    to spare (validated: L=1024 folds in persistent mode without OOM).
    ``persistent_lm=False`` releases+reloads the 6B per fold as extra headroom
    for unusually large inputs, at the cost of an ESMC reload each fold.
    ``lm_b8`` (default: ``fast``) builds the ESMC-6B weights in block-fp8, independent of the fold's mode.
    """
    sd = {k: v.float() for k, v in model.state_dict().items()}
    comps = _components(sd, model.config)

    model.inputs_embedder = comps["inputs_embedder"]
    model.rel_pos = comps["rel_pos"]
    model.language_model = comps["language_model"]
    model.lm_encoder = comps["lm_encoder"]
    model.folding_trunk = comps["folding_trunk"]
    model.parcae_coda = comps["parcae_coda"]
    model.parcae_readout = _ReadoutAdapter(model.parcae_readout, comps["parcae_coda"].m)
    if model.msa_encoder is not None:
        model.msa_encoder = comps["msa_encoder"]
    model.distogram_head = comps["distogram_head"]
    model.structure_head = comps["structure_head"]
    # Confidence head: its dominant cost is an internal 4-block pair trunk
    # (triangle-multiplicative updates, O(L^3)) — move that onto the device too.
    # `FoldingTrunk` returns the fully residual-updated pair, matching the
    # reference, so the head's `pair.add_(folding_trunk(pair))` is unchanged. The
    # reference head keeps the cheap O(L^2) glue (s->z products, pae/pde heads,
    # row pooling) and the logit->value post-processing (pLDDT / pAE / pTM) the
    # output builder needs. pLDDT/pAE/pTM do not affect the predicted structure.
    sub = lambda p: {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}
    n_conf_blocks = len(model.confidence_head.folding_trunk.blocks)
    conf_trunk = E.FoldingTrunk(n_conf_blocks)
    conf_trunk.load_state_dict(sub("confidence_head.folding_trunk."), strict=False)
    model.confidence_head.folding_trunk = _Adapter(conf_trunk)
    head = model.confidence_head
    head._pair_outputs = lambda *a: _conf_pair_dev(head, conf_trunk, *a)

    # Best-of-N: the confidence head replicates the pair state to B=N
    # (`pair = repeat_batch(z, N)` -> [N,L,L,c]) before its triangle-mult trunk,
    # so it OOMs / circular-buffer-clashes at the recommended N=32 past short
    # lengths — independently of the diffusion sampler. Chunk it over samples
    # the same way (same B·L² budget); it runs AFTER the shared LM+trunk, so
    # chunking here costs nothing extra on those. Every confidence output is
    # per-sample ([B,...]), so chunks concatenate cleanly.
    _orig_conf = model.confidence_head.forward

    def _chunked_confidence(*args, **kw):
        E.report_progress("confidence")  # confidence head runs an on-device pair trunk
        keep = None
        if isinstance(kw.get("z"), _DevPair):
            z = kw["z"]
            keep, z.keep = z.keep, None
            kw = dict(kw, z=keep if keep is not None else z.host)
        try:
            return _confidence(*args, **kw)
        finally:
            if keep is not None:
                import ttnn
                ttnn.deallocate(keep)

    def _confidence(*args, **kw):
        n = int(kw.get("num_diffusion_samples", 1))
        x_pred, z = kw.get("x_pred"), kw.get("z")
        if x_pred is None or z is None or n <= 1:
            return _orig_conf(*args, **kw)
        L = int(z.shape[1])
        budget = _diffusion_budget()
        chunk = max(1, min(n, budget // (L * L)))
        if chunk >= n:
            return _orig_conf(*args, **kw)
        outs, done = [], 0
        while done < n:
            k = min(chunk, n - done)
            kw2 = dict(kw, x_pred=x_pred[done:done + k], num_diffusion_samples=k)
            try:
                outs.append(_orig_conf(*args, **kw2))
                done += k
                dram_peak(f"esmfold2/confidence chunk [k={k}]")
            except RuntimeError as exc:
                if k == 1 or not _is_oom(exc):
                    raise
                chunk = max(1, k // 2)
        return {key: torch.cat([o[key] for o in outs], dim=0) for key in outs[0]}

    model.confidence_head.forward = _chunked_confidence

    # ttnn ESMC-6B language model. Loaded lazily on the first fold; with
    # persistent_lm it then stays resident for all subsequent folds.
    model._esmc = _ESMCAdapter(esmc_repo, persistent=persistent_lm, fast=fast if lm_b8 is None else lm_b8,
                               shim=model.language_model.m)
    model._tt_fast = fast
    model._tt_full = getattr(model, "msa_encoder", None) is not None
    model._esmc_fp8 = False

    # Keep the pair state resident on-device across the trunk loop (hoist the
    # loop-invariant LM/MSA/injection work and run the parcae recurrence on
    # device), avoiding per-loop host<->device round-trips of the L²·256 pair.
    _install_resident_trunk_loop(model)
    _install_pair_state_draw(model)
    _install_pair_init(model)
    dram_peak("esmfold2/head-built")
    return model


def load_ttnn_esmfold2(esmfold2_repo: str = "biohub/ESMFold2",
                       esmc_repo: str = "biohub/ESMC-6B", persistent_lm: bool = True,
                       fast: bool = False):
    """Load + patch an ESMFold2 model for on-device inference, weights resident.

    Returns a patched model ready to fold many proteins without reloading. The
    24 GB CPU ESMC checkpoint is skipped (ttnn ESMC-6B is used instead).

    `fast` (the CLI `--fast` flag, off by default) keeps the ESMC-6B projection/FFN
    weights in block-fp8 (resident 12.8 GB -> 6.4 GB) and folds under LEVERS_FAST.
    Everything else is built and folded with the older bfp8 `_FAST_MODE` off, like
    Boltz-2 and OpenFold3: under it the trunk's triangle multiplications lost their
    fused in-projection and ran 8.4 s slower per 512-aa fold than in normal mode.

    On Wormhole the ESMC-6B is block-fp8 in both modes: in bf16 it alone (~12.8 GB) does not fit
    a chip's 12 GiB. The fold's lever set still follows `fast` (fold_levers).
    """
    from tt_bio import tenstorrent
    # Reserve the diffusion step's trace region (esmfold2.StructureHead._step). A device some
    # caller already opened without one stays as it is, and the sampler runs eager.
    if E.DIFFUSION_TRACE:
        tenstorrent.get_device(trace="esmfold2")
    from tt_bio._vendor.esmfold2_hf.modeling_esmfold2 import ESMFold2Model

    # Pinned commit, not `main` — see weights.HF_REVISIONS for why an unpinned repo
    # took production down. A repo with no pin still tracks the hub default.
    from tt_bio.weights import hf_revision

    rev = hf_revision(esmfold2_repo)
    kwargs = {"revision": rev} if rev else {}
    model = ESMFold2Model.from_pretrained(esmfold2_repo, load_esmc=False, **kwargs).eval()
    # Built under the set it folds under: some levers are read when a module is built (kernel configs,
    # weight formats), the rest when it runs.
    with fold_scope(fast, full=getattr(model, "msa_encoder", None) is not None):
        return patch_esmfold2(model, esmc_repo=esmc_repo, persistent_lm=persistent_lm, fast=fast,
                              lm_b8=fast or is_wormhole())


def _msa_from_csv(path, max_sequences):
    """Build an esm ``MSA`` from a Boltz-2 ``{hash}.csv`` cache.

    The CSV is ``key,sequence`` rows (query first) with a3m-style lowercase
    insertions; strip them so every row aligns to the query, matching what
    ``MSA.from_a3m`` does. Lets the esm path reuse a Boltz-2 server search.
    """
    from pathlib import Path

    from tt_bio._vendor.esm.utils.msa.msa import MSA

    seqs = []
    for line in Path(path).read_text().splitlines()[1:]:  # skip "key,sequence" header
        _, _, seq = line.partition(",")
        if seq:
            seqs.append(seq)
        if len(seqs) >= max_sequences:
            break
    return MSA.from_sequences(seqs, remove_insertions=True) if seqs else None


# The most alignment rows upstream ESMFold2 reads: `compute_msa_features(max_seqs=16384)`
# (_vendor/esm/models/esmfold2/prepare_input.py).
ESMFOLD2_MSA_ROWS = 16384


def pair_keyed_msa(msa, paired_a3m, max_sequences=ESMFOLD2_MSA_ROWS):
    """Put a chain's species-paired rows in front of its MSA, headed ``key=j``.

    That header is how upstream ESMFold2 pairs across chains
    (``esm/models/esmfold2/paired_msa.py``: rows sharing a ``key=N`` are paired, anything
    else goes to the chain's block-diagonal section). Row j of every chain's paired a3m is
    one genome, so its key is j. An all-gap row is a genome this chain has no homolog in:
    it is dropped and the partners keep their row j. The unpaired rows follow unkeyed.
    """
    import io

    from tt_bio._vendor.esm.utils.msa.msa import MSA
    from tt_bio._vendor.esm.utils.parsing import FastaEntry

    rows = MSA.from_a3m(io.StringIO(paired_a3m), remove_insertions=True).entries
    keyed = [FastaEntry(f"key={j}", seq) for j, (_h, seq) in enumerate(rows)
             if j and seq.strip("-")]
    query, unpaired = (msa.entries[0], msa.entries[1:]) if msa is not None else (rows[0], [])
    return MSA(([query] + keyed + unpaired)[:max_sequences])


def resolve_msa(msa_spec, sequence, msa_dir=None, max_sequences=ESMFOLD2_MSA_ROWS):
    """Resolve a chain's MSA to an esm ``MSA`` object (or None).

    Tries, in order: an explicit a3m path (``msa_spec``); a cached
    ``{sha256(seq)[:16]}.a3m``; then ``{hash}.csv`` (the Boltz-2 server cache)
    in the shared ``msa_dir``. The a3m and csv caches are written by either
    model, so a sequence searched once serves both. Returns None for
    single-sequence folding.
    """
    from pathlib import Path

    from tt_bio._vendor.esm.utils.msa.msa import MSA
    from tt_bio.cache import EMPTY_MSA, cached, seq_hash

    if msa_spec == EMPTY_MSA:
        return None
    candidates = []
    if msa_spec:
        candidates.append(Path(msa_spec).expanduser())
    if msa_dir:
        h = seq_hash(sequence)
        candidates.append(Path(msa_dir) / f"{h}.a3m")
        candidates.append(Path(msa_dir) / f"{h}.csv")
    for p in candidates:
        if cached(p):
            if p.suffix == ".csv":
                return _msa_from_csv(p, max_sequences)
            return MSA.from_a3m(str(p), max_sequences=max_sequences)
    return None


MOL_TYPES = ("protein", "dna", "rna", "ligand")


def build_spi(chains, bonds=None):
    """Canonical ``chains`` -> the vendored ``StructurePredictionInput``.

    One entry per chain: ``(chain_id, sequence, msa, mol_type, modifications)``, the
    5-tuple ``tt_bio.main._read_bio_chains`` emits — so the CLI, the platform worker and
    the parity harness all build the model's input through this one function instead of
    each assembling dataclasses of its own. Shorter protein-only tuples are accepted
    (``mol_type`` defaults to ``"protein"``, the trailing fields to None).

    * ``protein`` -- ``msa`` is an esm ``MSA`` (or None for single-sequence).
    * ``dna`` / ``rna`` -- nucleotide sequence, single-sequence only.
    * ``ligand`` -- the sequence slot carries the featurizer spec: ``CCD_<code>`` (or
      ``CCD_<code>,<code>`` for a multi-residue ligand chain such as a glycan) selects
      CCD ideal-conformer tokenization, anything else is read as SMILES and gets an
      RDKit conformer on the host. Same encoding Protenix and OpenFold3 already read.
    * ``modifications`` -- ``[{"position": N, "ccd": CODE}]``, 1-indexed (the Boltz YAML
      convention; the featurizer's ``Modification`` is 0-indexed). Polymer chains only.

    Every entry becomes one token-axis chain: a protein residue is one token, a ligand
    atom is one token, so a ligand extends the token axis by its heavy-atom count.
    """
    from tt_bio._vendor.esm.models.esmfold2 import (
        DNAInput, LigandInput, Modification, ProteinInput, RNAInput,
        StructurePredictionInput)

    _POLYMER = {"protein": ProteinInput, "dna": DNAInput, "rna": RNAInput}

    def _entry(c):
        cid, spec = c[0], c[1]
        msa = c[2] if len(c) > 2 else None
        mol_type = (c[3] or "protein") if len(c) > 3 else "protein"
        # The 4-tuple was (cid, seq, msa, modifications) before the readers unified on
        # mol_type; a list in that slot is a modifications list, not a molecule type.
        mods = c[4] if len(c) > 4 else None
        if isinstance(mol_type, (list, tuple)):
            mods, mol_type = mol_type, "protein"
        if mol_type not in MOL_TYPES:
            raise ValueError(f"chain {cid}: unknown molecule type {mol_type!r}, "
                             f"expected one of {MOL_TYPES}")
        if mol_type == "ligand":
            if str(spec).upper().startswith("CCD_"):
                codes = [x.strip().upper() for x in str(spec)[4:].split(",") if x.strip()]
                if not codes:
                    raise ValueError(f"ligand {cid}: empty CCD code")
                return LigandInput(id=cid, ccd=codes)
            return LigandInput(id=cid, smiles=str(spec).strip())
        # Normalise the sequence (strip whitespace, upper-case): otherwise those
        # characters tokenize to unknowns and crash the MSA-feature step. Matches
        # the Boltz-2 parser's behaviour.
        seq = "".join(str(spec).split()).upper()
        modifications = None
        if mods:
            modifications = []
            for mod in mods:
                pos = mod["position"]
                if not isinstance(pos, int) or not (1 <= pos <= len(seq)) or not mod.get("ccd"):
                    raise ValueError(
                        f"Modification {mod!r} on chain {cid} needs a 1-indexed position "
                        f"within the sequence (length {len(seq)}) and a ccd code.")
                modifications.append(Modification(position=pos - 1, ccd=str(mod["ccd"])))
        kwargs = {"id": cid, "sequence": seq, "modifications": modifications}
        if mol_type == "protein":
            kwargs["msa"] = msa
        return _POLYMER[mol_type](**kwargs)

    spi = StructurePredictionInput(sequences=[_entry(c) for c in chains])
    if bonds:
        spi.covalent_bonds = _covalent_bonds(spi, bonds)
    return spi


def _covalent_bonds(spi, bonds):
    """`bond` endpoints ``(chain, 1-indexed residue, atom name)`` as upstream's
    ``CovalentBond``, which names an atom by its index in that residue's atom list.

    The list is read off the featurizer's own tokenization of this input, with the bonded
    chains already marked covalent: a covalently bound CCD ligand drops its leaving atoms,
    so the indices depend on it. A SMILES atom takes the portable name (C1 = first carbon in
    the SMILES), resolved against the heavy atoms in SMILES order the tokenizer emits.
    """
    from collections import defaultdict

    from tt_bio._vendor.esm.models.esmfold2 import CovalentBond, LigandInput
    from tt_bio._vendor.esm.models.esmfold2.prepare_input import build_chains_from_input
    from tt_bio.data.parse import _resolve_bond_atom, portable_atom_names

    spi.covalent_bonds = [CovalentBond(a[0], 0, 0, b[0], 0, 0) for a, b in bonds]
    infos, tokens, atoms = build_chains_from_input(spi, seed=0)
    asym = {c.chain_id: c.asym_id for c in infos}
    smiles = {i for e in spi.sequences if isinstance(e, LigandInput) and e.smiles
              for i in ([e.id] if isinstance(e.id, str) else e.id)}
    residue = defaultdict(list)
    for a in atoms:
        if a.is_valid and a.token_index < len(tokens):
            t = tokens[a.token_index]
            residue[(t.asym_id, t.residue_index)].append(a)

    def end(cid, res, name, key):
        if cid not in asym:
            raise ValueError(f"bond constraint references chain '{cid}', which is not in the "
                             "input.")
        here = residue.get((asym[cid], res - 1))
        if not here:
            raise ValueError(f"bond constraint references residue {res} on chain '{cid}', "
                             "which it does not have.")
        names, shown, asked = [a.name for a in here], None, name
        if cid in smiles:
            portable = portable_atom_names((a.name, a.element) for a in here)
            name, shown = _resolve_bond_atom(portable, cid, name, key), list(portable)
        if name not in names:
            raise ValueError(f"bond constraint references atom '{asked}' on residue {res} of "
                             f"chain '{cid}', which it does not have. Its atoms: "
                             f"{', '.join(shown or names)}.")
        return res - 1, names.index(name)

    out = []
    for a1, a2 in bonds:
        r1, i1 = end(*a1, "atom1")
        r2, i2 = end(*a2, "atom2")
        out.append(CovalentBond(a1[0], r1, i1, a2[0], r2, i2))
    return out


# Largest token count measured to fold on a 12 GiB Wormhole chip with the ESMC-6B resident
# (single sequence, whglx 2026-09-23). Above it the LM is released after its forward.
WH_LM_RESIDENT_MAX_TOKENS = 1088
# An MSA fold costs tokens x drawn rows x 1 KiB (the encoder activation; a deeper MSA is subsampled to max_depth
# rows per loop) plus tokens x depth x 256 B for the full alignment. The cap is the deepest point measured with the
# LM resident on a 12 GiB Wormhole chip: 768 tokens x 4096 rows (1.5 GiB by this count) peaked at 9.78 GiB, --fast
# and normal, 256 and 512 tokens x 1024 and 4096 rows below it (lmr, 2026-10-20). The depth slope measured
# 170-256 B per token and row.
WH_LM_RESIDENT_MSA_BYTES = 3 << 29
WH_LM_RESIDENT_MSA_MAX_TOKENS = 768  # an MSA fold above it releases at any depth (pair track + encoder headroom)


def wh_releases_lm(chains, max_depth=None) -> bool:
    """Whether a Wormhole fold of `chains` releases the ESMC-6B after its forward (see fold_complex)."""
    tokens = sum(len(c[1]) for c in chains)
    depth = max((c[2].depth for c in chains if len(c) > 2 and c[2] is not None), default=0)
    if depth:
        drawn = min(depth, max_depth or depth)
        return (tokens > WH_LM_RESIDENT_MSA_MAX_TOKENS
                or tokens * (drawn * 1024 + depth * 256) > WH_LM_RESIDENT_MSA_BYTES)
    return tokens > WH_LM_RESIDENT_MAX_TOKENS


# The ESMC-6B sums the shim's weighted per-layer LayerNorms on the device and hands over one state instead of
# all 81 (each a blocking copy that drains the dispatch pipeline). Same math as the shim, summed before its
# bias-free linear instead of after, in fp32. Unset: the ef2_lm_combine lever.
LM_COMBINE = env_flag("TT_BIO_ESMFOLD2_LM_COMBINE", None)

# The shared-kernel levers (tenstorrent.LEVERS) ESMFold2 folds under, per mode. Empty until a set is graded on
# ESMFold2 itself: the sets Protenix and Boltz-2 ship were graded on their folds, not on this one. A harness
# grades a candidate through TT_BIO_LEVERS.
# FAST: tenstorrent.NORMAL_LEVERS, graded on ESMFold2-Fast against the fast bar (11 complexes x 4 seeds, 44 paired
# folds vs none): CA-lDDT +0.0009 [-0.0019, +0.0044], pLDDT +0.0007, PASS; 2.6 s off ESMFold2 and 1.1 s off
# ESMFold2-Fast at 512 aa (p300c, 1350 MHz). The same set fails the normal bar on ESMFold2-Fast (TM -0.0051, CI
# excludes 0) and passes it on ESMFold2 (41 paired folds, CA-lDDT +0.0006, top-pose median 0.195 A vs 1.115 A floor).
# NORMAL: the same set without trunk_hifi3 (the trunk matmuls stay HiFi4) passes the normal bar on ESMFold2-Fast
# (44 paired folds vs none: CA-lDDT -0.0006 [-0.0022, +0.0006], TM +0.0007, docking 24/44 both, top-pose median
# 0.93 A vs 1.40 A floor) and folds the 11-set in 9 % less time than none (p300c, paired sums 2498 vs 2751 s).
# FAST adds trimul_b8in (the trimul in-projection writes bfp8 for the gated move), graded with the legacy SiLU gate
# against none on the fast bar, 11 complexes x 4 seeds on Blackhole: ESMFold2-Fast CA-lDDT +0.0012 [-0.0026, +0.0059],
# top-pose median 0.92 A vs 1.40 A floor, docking 24/44 both; ESMFold2 (41 paired) CA-lDDT +0.0021 [-0.0006,
# +0.0061], top-pose median 0.44 A vs 1.12 A floor, docking 30/41 both. ~1 s off ESMFold2 --fast at 512 aa
# (p300c, 1350 MHz: 27.80 vs 28.78 s; -Fast 18.71 vs 19.00).
# trimul_gin (in-projection, both gates and both channel moves in one kernel, as channel slices at c_z 256) passes
# the normal bar on ESMFold2, 11 complexes x 4 seeds, 44 paired folds against the set without it (p150a + p300c,
# 1350 MHz): CA-lDDT -0.0017 [-0.0068, +0.0025], top-pose median 0.24 A vs 1.22 A floor, docking 31 -> 30 of 44.
# Warm fold time at 1350 MHz: 256 and 512 aa unchanged (49.4 vs 49.8 s, 131.1 vs 131.5 s), 1024 aa 436 -> 419 s,
# 1536 aa 1028 -> 939 s. On ESMFold2-Fast the 11-set folds 8.4 % faster (normal bar PASS, 44 paired folds).
# trimul_t2g (output layer norm, p projection, g_out gate and residual add in one kernel) takes only the calls
# the F1 tail would serve with the residual folded in, and is bit-exact against it there (torch.equal, both sets,
# p150a; CIF byte-identical in same-card folds at 544, 576 and 1024 aa). p150a 1350 MHz, ESMFold2's call at
# 512: 9.79 -> 9.39 ms (normal set), 9.49 -> 8.66 ms (fast set); --fast fold warm, 544 aa 30.5 -> 29.1 s, 1024 aa
# 98.7 -> 94.0 s. Wormhole (1000 MHz) folds the same CIF in the same time (544 aa 94.4 vs 94.5 s).
# trimul_gin_hifi2 (gin's kernel at HiFi2) passes the normal bar on ESMFold2 against the same set without it,
# 11 complexes x 4 seeds, 44 paired folds, base and test from one tree (p150a, 1350 MHz): CA-lDDT -0.0025
# [-0.0070, +0.0002], pLDDT -0.0008, top-pose median 0.67 A vs 1.16 A floor, docking 32 -> 30 of 44. Warm fold at
# 1350 MHz: 544 aa 26.8 -> 25.8 s, 1024 aa 89.7 -> 87.2 s.
# Four ef2_* levers (bit draw, device pair init, relpos lookup, atom FFN split) pass ESMFold2's normal bar as a stack
# against the set without them, 11 complexes x 4 seeds, 44 paired folds (p300c, 1350 MHz): CA-lDDT -0.0001
# [-0.0011, +0.0008], TM +0.0092, top-pose median 0.33 A vs 1.15 A seed floor, docking 31 -> 31 of 44. The other
# ef2_lm_combine fails it alone (DockQ, L-RMSD and I-RMSD CIs exclude 0) and stays fast-only.
# trimul_bres (the trimul einsum with b[c] resident in L1, bmm_res) is a pure speed lever in both modes on both archs:
# coords are byte-identical with and without it in ESMFold2 folds under LEVERS_NORMAL and LEVERS_FAST (9DBP, 9LLG x 2
# seeds, p300c, spd-gap-whesmf wbxbh), the Wormhole fast set (11 complexes x 4 seeds x 2 models, p150a, wbgbh) and the
# Wormhole normal set (Galaxy chip, wbxe). It declines above 704 tokens (bf16 b) and the stock matmul runs. 512 aa
# --fast, same chip: p150a ESMFold2 14.47 -> 14.12 s, ESMFold2-Fast 9.06 -> 8.72 s (1350 MHz, wbe3bh); Wormhole
# ESMFold2 30.36 -> 29.24 s, ESMFold2-Fast 18.25 -> 17.65 s (1000 MHz, wbx).
LEVERS_NORMAL = ("normal-trunk_hifi3+trimul_gin+trimul_t2g+trimul_gin_hifi2"
                 "+ef2_bit_draw+ef2_pair_init+ef2_relpos_lookup+ef2_atom_ffn_split+trimul_bres+transition_ws+ws_resid"
                 "+trimul_t1+trimul_t1_c256+trimul_t1w8+trimul_t1_psig+trimul_t2+trimul_t2cm+ws_ln_resid+dit_qkvf+ef2_opm_proj")
# ws_ln_resid (described above _BH_ONLY) passes the normal bar on Blackhole against the set without it, 11 complexes x
# 4 seeds, 44 paired folds per model (qb2, bwlng): ESMFold2 CA-lDDT +0.0034 [+0.0006, +0.0065], top-pose median 0.41 A
# vs 1.17 A seed floor, docking 31 -> 31 of 44; ESMFold2-Fast +0.0011 [+0.0002, +0.0022], 0.89 A vs 1.50 A, 24 -> 24.
# In-process A/B on the Blackhole normal set, repeat 5 (bwln): ESMFold2 512 aa -0.20 s, ESMFold2-Fast 1024 aa -0.45 s.
# dit_qkvf (described above _WH_FAST_EXTRA) passes the normal bar on Blackhole against the set without it, 11 complexes
# x 4 seeds, 44 paired folds per model (qb2, bqng): ESMFold2 CA-lDDT +0.0007 [-0.0002, +0.0016], top-pose median 0.59 A
# vs 1.23 A seed floor, docking 31 -> 31 of 44; ESMFold2-Fast -0.0004 [-0.0011, +0.0003], 0.63 A vs 1.66 A, 24 -> 24.
# In-process A/B on the Blackhole normal set, repeat 5, p150a at 1256-1350 MHz (bqn): ESMFold2 512 aa 12.47 -> 12.05 s,
# ESMFold2-Fast 512 aa 7.79 -> 7.32 s. Normal bar on Wormhole against its normal set without it, 11 complexes x 4
# seeds (Galaxy chip, 1000 MHz, wqng): ESMFold2 CA-lDDT +0.0014 [+0.0006, +0.0021], L-RMSD +0.05 A [-0.34, +0.38],
# top-pose median 0.66 A vs 1.58 A seed floor, docking 32 -> 32 of 44; ESMFold2-Fast -0.0002 [-0.0008, +0.0004],
# 0.75 A vs 1.29 A, 24 -> 24. In-process A/B, repeat 4, 1000 MHz (wqn): ESMFold2 512 aa 25.86 -> 25.01 s,
# ESMFold2-Fast 512 aa 15.95 -> 15.13 s.
# Blackhole's normal mode takes the --fast trimul route (T1 front with bfp8 weights, T2 tail; Wormhole drops it,
# _BH_ONLY). Normal bar against the set without it, 11 complexes x 4 seeds, 44 paired folds per model (qb1/qb2, bt1ng):
# ESMFold2 CA-lDDT -0.0009 [-0.0051, +0.0019], top-pose median 0.54 A vs 1.85 A seed floor, docking 32 -> 31 of 44;
# ESMFold2-Fast -0.0014 [-0.0033, +0.0002], 0.58 A vs 1.64 A, docking 24 -> 24. In-process A/B, repeat 4, 1318-1350 MHz
# (bt1n): ESMFold2 512 aa 14.46 -> 12.78 s, ESMFold2-Fast 512 aa 8.86 -> 7.90 s, 1024 aa 31.75 -> 29.43 s. T1 with the
# gin-era tail loses 0.5-2.9 s; the T2 tail is what makes T1 pay.
# Confirmed on fresh seeds 105-108 (bt1nc, 11 x 4): ESMFold2 CA-lDDT -0.0011 [-0.0049, +0.0022], docking 29 -> 30 of 44;
# ESMFold2-Fast -0.0004 [-0.0014, +0.0005], 24 -> 24 of 43.
# Normal mode runs the pair SwiGLU kernel (transition_ws + ws_resid) on both archs. Without it the pair FFN runs
# row-blocked, ~25k ttnn.linear calls a 512 aa ESMFold2 fold on Blackhole. Normal bar on Blackhole against the set
# without both, 11 complexes x 4 seeds, 44 paired folds per model (p300c, 1350 MHz, bnwg): ESMFold2 CA-lDDT -0.0018
# [-0.0048, +0.0015], top-pose median 0.84 A vs 1.20 A seed floor, docking 31 -> 32 of 44; ESMFold2-Fast CA-lDDT
# +0.0003 [-0.0011, +0.0018], 0.77 A vs 1.73 A, docking 24 -> 24. Same card, in-process A/B, warm, repeat 4 (bnwr):
# ESMFold2 512 aa 18.82 -> 14.76 s, ESMFold2-Fast 512 aa 10.92 -> 8.91 s, 1024 aa 43.5 -> 33.1 s.
# FAST also takes transition_ws (fast grade PASS on both ESMFold2 models, both archs; tenstorrent.FAST_LEVERS)
# and trimul_gin: ESMFold2 fast bar against the set without it, 11 complexes x 4 seeds, 44 paired folds (p300c,
# 1350 MHz): CA-lDDT +0.0026 [-0.0022, +0.0086], pLDDT +0.0005, top-pose median 0.35 A vs 1.30 A floor, docking
# 31 -> 30 of 44. Same-card A/B at 544 and 576 tokens (p150a, 1350 MHz): 34.2 -> 33.1 s and 40.7 -> 38.4 s warm.
# The ef2_* stack (see esmfold2.gate) is graded on the fast bar: ESMFold2-Fast --fast vs the set without it, 11 complexes
# x 4 seeds, 44 paired folds (p300c, 1350 MHz): CA-lDDT -0.0000 [-0.0003, +0.0002], TM +0.0013, docking 24 -> 24;
# ESMFold2 normal-mode folds of the stack also clear the fast bar (CA-lDDT -0.0019). 512 aa --fast on the stack:
# ESMFold2 16.92 s, ESMFold2-Fast 10.14 s (p300c, 1350 MHz). On Wormhole the stack without ef2_pair_init passes the
# same fast bar (ESMFold2-Fast, 44 paired folds, 1000 MHz): CA-lDDT -0.0000 [-0.0025, +0.0019], docking 24 -> 24 of
# 44, and folds 772, 778 and 1024 tokens in both modes on both models. ef2_pair_init joined Wormhole's fast set later
# (see _BH_ONLY).
# ws_resid (the pair SwiGLU adds into z in fc3's fp32 dest) passes the fast bar on ESMFold2-Fast against the shipped
# --fast set, 11 complexes x 4 seeds, 44 paired folds (Blackhole, 1350 MHz): CA-lDDT +0.0008 [-0.0006, +0.0032],
# TM +0.0073, top-pose median 0.55 A vs 1.65 A seed floor, docking 23 -> 24 of 44. p150a 512 aa: ESMFold2 -0.44 s,
# ESMFold2-Fast -0.19 s. On Wormhole the fast set keeps ws_resid and adds trimul_gin_hifi2, graded together on the fast
# bar against the set without both, 11 complexes x 4 seeds, 44 paired folds per model (Galaxy chip, 1000 MHz):
# ESMFold2 CA-lDDT -0.0004 [-0.0032, +0.0025], top-pose median 0.94 A vs 1.84 A seed floor, docking 31 -> 31 of 44;
# ESMFold2-Fast CA-lDDT -0.0002 [-0.0015, +0.0008], docking 24 -> 24. Same-chip A/B, ESMFold2 512 aa --fast: ws_resid
# -1.1 s, trimul_gin_hifi2 -0.8 s.
# ws_lofi (the pair SwiGLU at LoFi) and trimul_gin_hifi2 pass the fast bar as a stack on Blackhole against the set
# without both, 11 complexes x 4 seeds, 44 paired folds per model (p150a/p300c, 1350 MHz): ESMFold2 CA-lDDT +0.0003
# [-0.0012, +0.0023], DockQ +0.015, top-pose median 0.67 A vs 1.39 A seed floor, docking 33 -> 33 of 44; ESMFold2-Fast
# CA-lDDT +0.0016 [+0.0001, +0.0034], docking 24 -> 24. p150a 512 aa --fast warm at 1350 MHz: ws_lofi ESMFold2 16.80 ->
# 15.80 s, ESMFold2-Fast 10.41 -> 10.17 s; trimul_gin_hifi2 -0.28 / -0.20 s. Wormhole drops ws_lofi (not graded there).
# Wormhole used to add trimul_t2m (T2 reads the einsum's last chunk channel-major, so the permute-back pass never
# writes; same digests). It won 1.0-1.5 s before trimul_bres; with bres feeding the tail it costs time: the T2m tail
# runs 7.2 ms a call against 3.9 ms for plain T2 plus 2.2 ms for the permute it saves. 512 aa --fast, D M D M on one
# Galaxy chip at 1000 MHz (spd-gap-whesmf wtm): ESMFold2 31.10 -> 29.49 s, ESMFold2-Fast 18.93 -> 18.15 s, pLDDT equal.
# Blackhole --fast also runs the trimul as T1 (in-projection, c_z 256 plan included) and T2 with the channel-major
# einsum read (trimul_t1 + t1_c256 + t2 + t2cm), graded on the fast bar against the set without them, 11 complexes x
# 4 seeds per model (p300c, 1350 MHz): ESMFold2 CA-lDDT +0.0006 [-0.0001, +0.0014], ipTM +0.0051, top-pose median
# 0.14 A vs 1.17 A seed floor, docking 33 -> 33 of 44; ESMFold2-Fast CA-lDDT -0.0009 [-0.0021, +0.0000], top-pose
# median 0.17 A vs 1.36 A, docking 24 -> 24. 512 aa --fast warm at 1350 MHz, A C A C: ESMFold2 15.75 -> 15.49 s,
# ESMFold2-Fast 9.56 -> 9.31 s. Wormhole loses 2.4 s with them, so it drops them (_BH_ONLY).
LEVERS_FAST = ("normal+trimul_b8in+transition_ws+trimul_gin+trimul_t2g+trimul_gin_hifi2+ws_resid+ws_lofi"
               "+ef2_bit_draw+ef2_pair_init+ef2_lm_combine+ef2_relpos_lookup+ef2_atom_ffn_split"
               "+trimul_t1+trimul_t1_c256+trimul_t2+trimul_t2cm+trimul_bres+trimul_t1w8+trimul_t1_psig+dit_qkvf+ws_ln_resid+ef2_msa_ffn+ef2_opm_proj+trimul_t1g8")
# ef2_msa_ffn runs the MSA encoder's two transitions a block through the trunk's pair SwiGLU kernel with the residual
# folded in (SwiGLUFFN.residual), wherever its row block serves; it pays only when the encoder runs every recycle (MSA
# deeper than max_depth 1024). In-process A/B, 4096-row MSA, repeat 3: p150a at ~1300 MHz (fab2) ESMFold2 --fast 512 aa
# 17.09 -> 15.25 s, 748 aa 40.86 -> 33.88 s; Galaxy chip at 1000 MHz (wfab) 512 aa 34.63 -> 31.71 s. Fast-bar grades,
# against each arch's fast set, 11 complexes x 4 seeds, 44 paired folds: Blackhole (qb2, bfg) CA-lDDT +0.0023 [-0.0047,
# +0.0095], docking 31 -> 30 of 44; Wormhole (.107, wfg) +0.0008 [-0.0011, +0.0039], 31 -> 31. Its normal-bar grade
# on Blackhole (bmg) failed on CA-lDDT, -0.0016 [-0.0033, -0.0005], so Blackhole's normal set leaves it out.
# ws_lofi passes the fast bar on Wormhole too, 11 complexes x 4 seeds, 44 paired folds per model (Galaxy chip, 1000
# MHz, spd-gap-esmf wlg): ESMFold2 CA-lDDT -0.0004 [-0.0024, +0.0015], DockQ +0.017, docking 31 -> 32 of 44;
# ESMFold2-Fast CA-lDDT -0.0001 [-0.0021, +0.0023], docking 24 -> 24. Same chip, 512 aa, 1000 MHz: ESMFold2 33.60 ->
# 33.10 s, ESMFold2-Fast 20.76 -> 20.38 s (spd-gap-whesmf wm, two runs per arm). It costs mean plDDT: ESMFold2-Fast
# cdk2x2_512 at 10 recycles x 100 steps, seeds 0,1 against the fp32 reference, reads a same-seed gap of 0.0167 with it
# and 0.0018 without (one Galaxy chip, 1000 MHz, spd-gap-whesmf wpl; ef2_pair_init moves it 0.0004). pTM 0.792 vs 0.807,
# Kabsch inside the seed floor both ways. Within the fast bar (0.03), which is what the release leg grades --fast at.
# ef2_pair_init passes the fast bar on Wormhole as well, against the WH fast set without it, 11 complexes x 4 seeds, 44
# paired folds per model (Galaxy chip, 1000 MHz, spd-gap-whesmf wpg): ESMFold2 CA-lDDT +0.0015 [-0.0004, +0.0043],
# top-pose median 0.55 A vs 1.73 A seed floor, docking 32 -> 31 of 44; ESMFold2-Fast CA-lDDT +0.0002 [-0.0005, +0.0009],
# 1.00 A vs 1.03 A, docking 24 -> 24. The 1024-token confidence-head DRAM overflow that kept it off no longer reproduces:
# both models fold 1024 and ESMFold2 1536 with it. Same chip, 512 aa, 1000 MHz: ESMFold2 34.0 -> 32.5 s, ESMFold2-Fast
# 21.8 -> 20.1 s (wpi). Its normal-bar grade on Wormhole is above _WH_NORMAL_EXTRA.
# trimul_t1w8 holds T1's resident weights bfp8, so c_z 256 runs in one launch and reads the pair once instead of per
# 128-channel half; T1's DRAM-share cap (was trimul_t1_2g) lets it serve c_z 256 up to ~1152 tokens instead of
# declining above ~900. In-process A/B on the Blackhole --fast set, repeat 4, p150a at 1350 MHz, T1 served in both arms
# (bt1w): t1w8 ESMFold2 512 aa 13.63 -> 12.59 s, ESMFold2-Fast 512 aa 8.75 -> 8.00 s (4 of 4 rounds faster each);
# t1_2g ESMFold2-Fast 1024 aa 30.06 -> 29.54 s, no-op at 512.
# Fast-bar grade bt1g (11 complexes x 4 seeds, qb1/qb2): ESMFold2 CA-lDDT -0.0006 [-0.0032, +0.0025], docking 31 -> 31
# of 44; ESMFold2-Fast -0.0002 [-0.0007, +0.0001], 24 -> 24. At 1024 tokens t1_2g's same-seed CA RMSD sits inside the
# seed spread on both models (bt2s).
# dit_qkvf (its Wormhole grade is in the notes above _WH_FAST_EXTRA) on Blackhole --fast, fresh processes A B A B, p150a at 1350
# MHz (bqkd): diffusion draw ESMFold2-Fast 512 aa 1.98 / 2.04 -> 1.44 / 1.50 s, ESMFold2 1.91 / 2.03 -> 1.47 / 1.67 s.
# Fast-bar grade bqkg (11 complexes x 4 seeds, qb1/qb2, shipped Blackhole --fast set vs + dit_qkvf): ESMFold2 CA-lDDT
# +0.0011 [+0.0001, +0.0021], docking 31 -> 32 of 44; ESMFold2-Fast -0.0002 [-0.0008, +0.0004], 23 -> 23 of 43.
# trimul_t1_psig runs T1's gate sigmoid on the packer thread, overlapping the FPU's next matmul block. Same
# sigmoid_poly on the same values, so a, b and g_out are bit-identical (Protenix-v2 took it on the same c_z 256 T1).
# p150a 1350 MHz, CIFs identical on every fold: T1 3.31 -> 3.06 ms a call at 512; paired fold median ESMFold2 512
# --fast -0.23 s, normal -0.34 s; -Fast 512 --fast -0.02 s, normal +0.02 s, 256 --fast -0.01 s (repeat 9, noise).
# ws_ln_resid moves the pair transition's input LN into the SwiGLU kernel's prologue, where ws_resid adds into the same
# z. Blackhole only: Wormhole's plan with the prologue is over its L1 budget, so the lever declines there. In-process
# A/B on the Blackhole --fast set, repeat 5, p150a at 1275-1350 MHz (bwlr2): ESMFold2 512 aa -0.26 s, ESMFold2-Fast
# 512 aa -0.13 s, 1024 aa -0.52 s. Fast-bar grade bwlg (11 complexes x 4 seeds, qb2, the Blackhole --fast set vs +
# ws_ln_resid): ESMFold2 CA-lDDT +0.0009 [-0.0019, +0.0038], docking 32 -> 31 of 44; ESMFold2-Fast -0.0005 [-0.0029,
# +0.0018], top-pose median 0.98 A vs 1.42 A seed floor, docking 24 -> 24.
# ef2_opm_proj runs the outer product's Wout, (1, L, L, 1024) @ (1024, 256), through tenstorrent._pair_proj_linear
# instead of a core_grid linear (21 ms a call at 748 aa, ~14 TF/s). In-process A/B, warm medians, p150a at 1262-1343 MHz
# (oab): ESMFold2 748 aa with a 4096-row MSA normal 36.04 -> 35.36 s, --fast 34.09 -> 33.36 s, 512 aa page normal
# 12.31 -> 11.97 s. Graded against each Blackhole set without it, 11 complexes x 4 seeds, 44 paired folds (qb2): normal
# bar (bon) CA-lDDT -0.0005 [-0.0042, +0.0037], top-pose median 0.75 A vs 1.41 A seed floor, docking 32 -> 33 of 44;
# fast bar (bog) +0.0024 [+0.0001, +0.0057], docking 29 -> 32. Wormhole reads no change (woab, 1000 MHz: 512 aa 4096
# rows 33.09 vs 33.05 s), so it stays off there.
# trimul_t1g8: T1 writes g_out bfp8 and the DRAM-bound CM tail reads it so, at ESMFold2's T1 key (8, 16, 8). In-process
# A/B on each Blackhole set, 512 aa page, repeat 6, qb2 p300c at AICLK 1250-1300 in both arms (t1g): ESMFold2 --fast
# 10.42 -> 9.76 s (6/6 pairs), normal 12.00 -> 11.03 s; ESMFold2-Fast --fast 6.63 -> 6.30 s, normal 7.61 -> 7.49 s.
# It passes the fast bar for both models (t1gfg: ESMFold2 22 paired folds, docking 17 -> 18; ESMFold2-Fast 43, top-pose
# median 0.94 A vs 1.60 A seed floor). Normal bar (t1gng, 44 paired folds per model): ESMFold2 passes (top-pose median
# 0.50 A vs 1.60 A seed floor, docking 33 -> 31), ESMFold2-Fast fails (CA-lDDT -0.0011, CI [-0.0023, -0.0001] excludes 0).
# Both models fold under one set per mode, so it is fast-only.
# On Wormhole, the T1/T2 stack with bfp8 weights and g_out (trimul_t1 + trimul_t1_c256 + trimul_t1w8 +
# trimul_t1_psig + trimul_t1g8 + trimul_t2 + trimul_t2cm) wins in --fast on both 512 aa and 1280 aa: in-process A/B,
# Galaxy chip at 1000 MHz (w2/w3): ESMFold2 512 aa --fast 21.62 -> 20.40 s (-5.5%), ESMFold2-Fast 512 aa --fast
# 12.90 -> 12.24 s (-5.1%), 1280 aa --fast 89.17 -> 75.51 s (-15.3%). Fast-bar grade on Wormhole, 11 complexes x 4
# seeds, 44 paired folds per model (.103, 1000 MHz, g1): ESMFold2 DockQ +0.0106, CA-lDDT +0.0021 [-0.0003, +0.0061],
# top-pose median 0.52 A vs 1.51 A seed floor, docking 31 -> 32 of 44; ESMFold2-Fast DockQ +0.0020, CA-lDDT -0.0009
# [-0.0018, -0.0000], top-pose median 1.07 A vs 1.53 A seed floor, docking 24 -> 24 of 44. Normal-bar grade on Wormhole
# (g2, 44 paired folds per model): ESMFold2 passes (DockQ +0.0167, CA-lDDT +0.0008, docking 32 -> 33 of 44),
# ESMFold2-Fast fails (tm -0.0062, CI [-0.0121, -0.0010] excludes 0). Dropping trimul_t1g8 (keeping g_out bf16)
# passes all four normal-bar sets on Wormhole (w42+w43, see _WH_NORMAL_EXTRA below), so only trimul_t1g8 stays out.
_BH_ONLY = ("ef2_opm_proj",)
_BH_NORMAL_ONLY = ("trimul_t1g8",)
# Wormhole's normal mode folds with the LM in bfp8 (load_ttnn_esmfold2) and adds ef2_lm_combine to LEVERS_NORMAL.
# The pair SwiGLU kernel was Wormhole-only in normal mode until bnwg (above); its Wormhole grade:
# Without transition_ws ESMFold2's pair FFN runs row-blocked, 65 ms a call against 10 ms, and a 512 aa fold takes
# 50.9 s instead of 34.7 (Galaxy chip, 1000 MHz, spd-gap-whesmf wl). Normal bar on Wormhole, against LEVERS_NORMAL with the LM
# in bfp8: ESMFold2 CA-lDDT +0.0013 [-0.0006, +0.0039], top-pose median 0.73 A vs 1.73 A floor (44 paired folds, wng);
# ESMFold2-Fast CA-lDDT -0.0004 [-0.0015, +0.0009], 1.24 A vs 1.33 A, docking 48 -> 48 of 88 (88 paired folds over
# two seed sets, wng + wng3). Galaxy chip, 1000 MHz.
# lm_qk_chain keeps the 6B's attention off qk_rope_heads (esmc._qkrh, on for Wormhole elsewhere): ESMFold2 normal with
# it against without, 11 complexes x 4 seeds, 44 paired folds (Galaxy chip, 1000 MHz, spd-gap-whlm qrn) fails the normal
# bar, L-RMSD +1.77 A [+0.10, +3.92] and I-RMSD +0.30 A [+0.02, +0.74], though the top-pose median is 0.56 A against a
# 1.20 A seed floor and docking 31 -> 31 of 44. ESMFold2-Fast --fast passes the fast bar with it (qrf, 44 paired folds:
# CA-lDDT -0.0007 [-0.0031, +0.0011], top-pose median 0.79 A vs 1.26 A floor, docking 24 -> 24), so --fast keeps it.
# Normal mode on Wormhole also takes the --fast trimul pair (trimul_t2fold, trimul_gin_w8). With dit_shoist and
# trunk_hifi3 on top the stack failed ESMFold2's normal bar on DockQ (wnsg, -0.011 [-0.022, -0.002]); each half alone
# passed it (wnsp: gin_w8 +0.014 [-0.008, +0.045], t2fold +0.018 [+0.001, +0.044], docking 30 -> 32 of 44), and the
# pair is graded as the stack it ships as (wnp2). The pair carries the speed (wnx3, 1000 MHz, 512 aa): ESMFold2
# 26.44 -> 25.27 s, ESMFold2-Fast 16.33 -> 15.64 s for the four-lever stack.
# ef2_pair_init (graded in --fast above) and ef2_msa_ffn pass Wormhole's normal bar, each against this set without it,
# 11 complexes x 4 seeds, 44 paired folds per model (.107, 1000 MHz): ef2_pair_init (wpn) ESMFold2 CA-lDDT -0.0000
# [-0.0049, +0.0049], docking 32 -> 31 of 44, ESMFold2-Fast -0.0003 [-0.0012, +0.0005], 24 -> 23; ef2_msa_ffn (wmg)
# ESMFold2 +0.0018 [-0.0017, +0.0068], docking 32 -> 33. Same chip, in-process A/B, repeat 3: ef2_pair_init (wpa)
# ESMFold2 512 aa 24.55 -> 23.49 s, 748 aa 59.47 -> 57.28 s, ESMFold2-Fast 512 aa 14.66 -> 13.70 s; ef2_msa_ffn (wfab)
# ESMFold2 512 aa with a 4096-row MSA 36.89 -> 33.33 s.
# trimul_x8 + pair_x8t (both modes; --fast already carries trimul_x8): pair_x8t keeps the trimul einsum's moved x bfp8
# into the T2 GATE tail instead of typecasting it back to bf16. In-process A/B, repeat 3, WH Galaxy chips at 1000 MHz
# every fold (x8s, 512 aa): ESMFold2 normal 22.86 -> 21.84 s, --fast 22.19 -> 21.32 s; -Fast normal 13.53 -> 12.98 s,
# --fast 13.38 -> 12.88 s. Graded as one stack per mode against the set without both, same chips, 11 complexes x 4
# seeds, 44 paired folds per cell (gs): ESMFold2 normal CA-lDDT +0.0006 [-0.0006, +0.0024], I-RMSD -0.05 A [-0.30,
# +0.13], top-pose median 0.63 A vs 1.47 A seed floor, docking 33 -> 33 of 44; -Fast normal CA-lDDT +0.0002 [-0.0012,
# +0.0015], I-RMSD -0.11 A [-0.92, +0.52], 0.86 A vs 1.36 A, docking 24 -> 24; ESMFold2 --fast -0.0003 [-0.0023,
# +0.0021], 0.68 A vs 1.34 A, docking 31 -> 32; -Fast --fast +0.0010 [-0.0006, +0.0028], 0.94 A vs 1.43 A, 24 -> 24.
# Bit-exact WH normal stack (spd-m-esmfold-8 w36/w37/w38, Galaxy .103 at 1000 MHz, identical CIF digests on every cell):
# ef2f 512 normal 13.267 -> 12.882 s (-2.90%, cif cc9e9e11c92ceff0); esmf 512 normal 21.825 -> 21.345 s (-2.20%,
# cif 212c220e28ad43f8); ef2f 1280 normal 99.799 -> 98.999 s (-0.80% with t2k alone, cif 94baad18ae0bf00f).
# ef2_conf_flat is excluded from WH normal because it shifted ef2f 256 pLDDT 0.9454 -> 0.9453 (pTM 0.9699 -> 0.9695)
# in w38-ef2f256-bisect2; every lever below matched base CIF digests across 256 and 512.
# Paired with `_WH_NORMAL_KNOBS` below (strictly saved/restored inside `fold_scope`).
# Wave 42/43 WH normal T1+T2 (without trimul_t1g8, keeping g_out bf16) + ws_ln/t2_sbw4/wmc + atom/disto/cond_pair_ws
# (Galaxy .103, 1000 MHz, interleaved base1/arm/base2):
#   ef2f 256:  4.280 -> 3.748 s (-12.43%);  esmf 256:  6.595 -> 5.695 s (-13.65%)
#   ef2f 512: 12.864 -> 10.900 s (-15.27%); esmf 512: 21.329 -> 18.094 s (-15.17%)
#   ef2f 1280: 97.926 -> 74.179 s (-24.25%)
# Graded on all 4 normal-bar sets (11 complexes x seeds x 5 samples, 0 non-finite, state/spd/grades-spd-m-esmfold-8/w4{2,3}-norm-*):
#   ef2f_512 (44f):  PASS (dockq +0.0006, lddt +0.0006, tm +0.0017, plddt +0.0006)
#   esmf_512 (44f):  PASS (dockq +0.0070, lddt +0.0021, tm +0.0035, plddt +0.0006)
#   esmf_full (44f): PASS (dockq +0.0346 [+0.0013,+0.0789], lddt +0.0035 [+0.0005,+0.0076], lrmsd -4.959, docking 32->34/44)
#   ef2f_full (88f, w42 seeds 101-104 + w43 seeds 201-204): PASS (dockq +0.0011 [-0.0029,+0.0046],
#     lddt -0.0010 [-0.0026,+0.0002], tm -0.0006 [-0.0034,+0.0019], plddt +0.0003, docking 48->48/88,
#     most-reproducible 5/11 complexes median 0.242 A; w42 44f alone lddt -0.0015 [-0.0029,-0.0003],
#     w43 44f alone PASS lddt -0.0005 [-0.0027,+0.0012]).
_WH_NORMAL_EXTRA = (
    "+ef2_lm_combine+lm_qk_chain+trimul_t2fold+trimul_gin_w8+ef2_msa_ffn+trimul_x8+pair_x8t"
    "+ef2_keep_mul+ef2_conf_rm+ef2_atom_a2t_relu+ef2_atom_sparse_bmm+ef2_atom_gather_emb"
    "+dit_qsplit+dit_gres+dit_gres_96+adaln_at+ef2_step_rm"
    "+ws_ln_t1l1+t2_sbw4+trimul_t2_wmc+ef2_atom_rms_adaln+ef2_atom_qknorm_rope"
    "+ef2_atom_out_res+ef2_atom_ffn_fused+ef2_disto_lane+ef2_cond_pair_ws"
)
# Full ESMFold2 (model.msa_encoder is not None) WH normal only; ESMFold2-Fast stays on
# _WH_NORMAL_EXTRA because trimul_sig6 failed its normal bar (iptm CI) and pair_trans_pb_wh_norm
# (C256_WH_NORM_CFG: fc3_fid=HiFi3, r_pace=1, inter_bf16=0, bfp8_precise=True, HiFi4 LN/mean, b_mode=1)
# dropped esmfold2-fast pLDDT (-0.0028 in w83g/w89g).
# Graded PASS on both normal-bar sets in w76g on ea7c85ce2d (11 complexes x 4 seeds x 5 samples,
# 0 non-finite, 0/11 complexes exceeding own A/A pose floor on both sets):
#   esmf_512 (44f):  PASS (dockq +0.0029, lddt +0.0011, tm +0.0005, plddt +0.0019, iptm +0.0134,
#                          docking 32->32/44, med 36.492 -> 32.596 s -10.68%, mean -10.01%)
#   esmf_full (44f): PASS (dockq -0.0135, lddt -0.0010, tm -0.0043, plddt -0.0006, iptm -0.0217,
#                          docking 34->33/44, med 51.591 -> 48.337 s -6.31%, mean -7.49%)
# pair_trans_pb + pair_trans_pb_wh_norm (now inter_bf16=2, b_mode=0, fc3_fid=HiFi2) graded PASS on top in w96g
# (vs sig6 and vs exact, 44f each, 0 non-finite; supersedes w89g inter_bf16=0 fc3_fid=HiFi3):
#   esmf_512 (44f vs sig6):  PASS (dockq -0.0187, lddt -0.0022, plddt +0.0016, iptm -0.0111, pose 1.108 vs 3.445 A)
#   esmf_full (44f vs sig6): PASS (dockq -0.0049, lddt -0.0014, plddt -0.0017, iptm -0.0046, pose 0.584 vs 1.497 A,
#                                  docking 33->33/44, med 48.337 -> 46.371 s -4.07%)
#   w96d/w96f clean ABBA (1000 MHz WH): esmf512 15.001 -> 14.353 s (-4.32%),
#     esmf768 33.362 -> 32.387 s (-2.92%), esmf1024 60.255 -> 58.462 s (-2.98%).
_WH_FULL_NORMAL_EXTRA = (
    "+trimul_t1_or+trimul_t1_wstream+trimul_t1_il4+trimul_t1_fgate"
    "+trimul_t1b8+trimul_t1b8_il16+trimul_sig6"
    "+pair_trans_pb+pair_trans_pb_wh_norm"
)
# Size-gated WH normal stacks (spd-m-esmfold-8 w105a/w106a ABBA 1000 MHz, w107g 44f normal-bar PASS):
# - S <= 512: dit_wh64 wins on ef2f 512 (9.782 -> 9.691 s, -91 ms / -0.93%) and esmf 512 (14.964 -> 14.876 s,
#   -88 ms / -0.59%); neutral or slower at 768/1024/1280.
#   w107g ef2f512 (44f vs exact): PASS (dockq -0.0017, lddt -0.0001, plddt +0.0002, docking 23->23/44, pose 0.389 vs 3.802 A).
#   w107g esmf512 (44f vs ib2h2): PASS (dockq +0.0114, lddt +0.0006, lrmsd -2.0103, irmsd -0.2111, docking 31->31/44, pose 1.096 vs 4.358 A).
_WH_NORMAL_S512_EXTRA = (
    "+dit_shoist+dit_gres_64+dit_fc12g_b2a_64+dit_fc12g_fpu+dit_qkvg_64+dit_qkvg_sig"
)
# ESMFold2-Fast (full=False) WH normal S <= 512 only (spd-m-esmfold-8 w107a ABBA 1000 MHz: -878 ms / -8.16% at 512;
# w108a showed neutral on full esmfold2 normal; w108g-t1b8near-ef2ffull-103 FAIL on S > 512 irmsd CI [+0.0636, +4.3397]).
# Graded 44f normal-bar PASS on .103 (w108g-t1b8near-ef2f512-103, 0 failed/non-finite, warm_med 16.369 -> 15.843 s under load):
#   vs w94g base:  PASS (dockq -0.0078, lddt -0.0007, tm -0.0021, plddt +0.0044, iptm +0.0014, docking 24->23/44, pose 4.007 vs 4.800 A).
#   vs w107g dit64: PASS (dockq +0.0000, lddt -0.0002, tm +0.0017, irmsd -0.2015, plddt +0.0022, docking 23->23/44, repro 2/11 0.123 A).
_WH_EF2F_NORMAL_S512_EXTRA = (
    "+trimul_t1_or+trimul_t1_wstream+trimul_t1_il4+trimul_t1_fgate"
    "+trimul_t1b8+trimul_t1b8_il16+trimul_t1b8_near"
)
# - S > 512 (L >= 768): t2pk_all wins at 768 (ef2f -322 ms / -1.54%, esmf -213 ms / -0.63%),
#   1024 (ef2f -531 ms / -1.47%, esmf -1.135 s / -1.84%), and 1280 (ef2f -1.390 s / -2.30%); hurts at 512 (+118/+160 ms).
#   w107g ef2ffull (44f vs exact): PASS (dockq -0.0017, lddt -0.0002, plddt +0.0007, docking 24->24/44, repro 2/11 0.109 A).
#   w107g esmffull (44f vs ib2h2): PASS (dockq -0.0123, lddt 0.0000, lrmsd -0.5478, plddt +0.0016, docking 33->32/44, 0/11 > own A/A).
_WH_NORMAL_GT512_EXTRA = (
    "+trimul_t2pk+t2_ln_nogb+t2_pk_mb4+t2_retile_batch+t2_rt_alias+t2_ln_fold_gb"
)
# lm_gate_ng keeps the 6B's SwiGLU gate on binary_ng in both modes (esmc._lm_gate_legacy, on for Wormhole elsewhere):
# the legacy multiply is graded on ESMC's embeddings (6B pcc vs fp32 -0.00002 / +0.00001), not yet on a fold.
# ef2_atom_rope is exact (rotate_half as a +-1 permutation matmul): ESMFold2-Fast 512 aa --fast CIF identical with and
# without it, warm fold 16.53 -> 16.26 s mean of 3 pairs (Galaxy chip, 1000 MHz, spd-gap-whesmf wrp2).
# ws_psilu runs the pair SwiGLU's silu on the packer thread, overlapping the matmuls: CIFs identical with and without
# it. In-process A/B, 512 aa --fast, repeat 3, Galaxy chip at 1000 MHz (wps6): ESMFold2 25.32 -> 24.54 s, ESMFold2-Fast
# 15.07 -> 14.57 s, -Fast 256 aa 5.32 -> 5.22 s; normal mode (wpsn) ESMFold2 25.78 -> 25.07 s, -Fast 15.25 -> 14.81 s.
# Wormhole only: on Blackhole -Fast 512 aa --fast reads +0.15 s at 1350 MHz.
# atom_l1 writes the denoise step's linears to L1 where `_atom_l1` admits the output (placement only, so CIFs are
# identical with and without it). In-process A/B, repeat 3, Galaxy chip at 1000 MHz on every sample (wl1), warm pairs:
# ESMFold2-Fast 512 aa --fast -0.30 / -0.47 s, normal -0.17 / -0.13 s, 1024 aa --fast -0.38 / -0.40 s; ESMFold2 512 aa
# normal -0.21 / -0.16 s.
# trimul_bres_wh_dram turns on WH split-B bmm_res configs for (1, 256, 512, 512) (bit-exact on both bfp8 and bf16,
# max_abs=0.0 vs tail_split=8). Interleaved ABBA on .103 at 1000 MHz (spd-m-esmfold-8 w45/w46, identical CIF SHAs):
# --fast ef2f 512 8.977 -> 8.860 s (-1.31%), esmf 512 14.899 -> 14.718 s (-1.21%);
# normal esmf 512 18.100 -> 17.642 s (-2.53%), ef2f 512 10.939 -> 10.921 s (-0.16%).
_WH_EXTRA = "+lm_gate_ng+ef2_atom_rope+ws_psilu+atom_l1+trimul_bres_wh_dram"
# dit_qkvf runs the token DiT's attention as one `_sdpa32_fused` program off a folded q|k|v projection. Fast bar on
# Wormhole against the WH fast set without it, 11 complexes x 4 seeds, 44 paired folds per model (Galaxy chip, 1000
# MHz, spd-bet-ditpersist dsg): ESMFold2-Fast CA-lDDT -0.0002 [-0.0006, +0.0003], top-pose median 0.55 A vs 1.46 A
# seed floor, docking 24 -> 24 of 44; ESMFold2 --fast CA-lDDT +0.0016 [+0.0009, +0.0022], 0.69 A vs 1.33 A, docking
# 32 -> 32 (its L-RMSD reads +2.5 A [+0.4, +5.4]; the normal-set grade wqng reads +0.05 A, see LEVERS_NORMAL).
# Same chip, -Fast, 1000 MHz: diffusion draw 2.52 -> 1.97 s at 384 aa, 3.04 -> 2.15 s at 512 (dst).
# dit_shoist (the DiT conditioning as three wide linears a step) on top, fast bar on Wormhole against that set, 11
# complexes x 4 seeds per model (.107, 1000 MHz, dsq2): ESMFold2-Fast CA-lDDT +0.0005 [-0.0003, +0.0016], top-pose
# median 0.51 A vs 1.32 A seed floor, docking 24 -> 24 of 44, fold -0.73 s median at 515-791 aa (10 of 11 faster);
# ESMFold2 --fast (40 folds) CA-lDDT -0.0004 [-0.0008, -0.0000], 0.39 A vs 1.43 A, docking 32 -> 32.
# trunk_hifi2 on top, fast bar on Wormhole against that set, 11 complexes x 4 seeds per model (.107, 1000 MHz, dh2):
# ESMFold2-Fast CA-lDDT -0.0006 [-0.0027, +0.0013], top-pose median 0.82 A vs 1.19 A seed floor, docking 24 -> 24 of
# 44; ESMFold2 --fast CA-lDDT -0.0004 [-0.0024, +0.0010], 0.56 A vs 1.58 A, docking 32 -> 33. 512 aa: -0.13 / -0.15 s.
# trimul_t2fold on top (the GATE-form tail folds its LN's centring and gamma into Wp), fast bar on Wormhole against
# that set (.107, 1000 MHz, wt2fg2): ESMFold2-Fast 11 complexes x 4 seeds, CA-lDDT +0.0010 [-0.0004, +0.0029], top-pose
# median 0.71 A vs 1.19 A seed floor, docking 24 -> 24 of 44, fold -0.4 % median at 515-791 aa (-3 % at 772+);
# ESMFold2 --fast 9 complexes x 4 seeds, CA-lDDT +0.0009 [-0.0009, +0.0035], 0.53 A vs 1.46 A, docking 27 -> 27 of 36,
# fold -3.2 % median (9 of 9 faster). In-process A/B (wt2f): ESMFold2 512 -0.47 s, -Fast 1024 -1.16 s.
# trimul_bres_b8 on top holds the trimul einsum's b in L1 as bfp8 where bf16 would split the 704+ token einsum, so a is
# read once; below 704 tokens nothing changes. Fast bar on Wormhole against the set without trimul_t2fold (.107, 1000 MHz,
# wbfb4, 9DBP/9PCQ/9W89/9W8A x 4 seeds): ESMFold2-Fast CA-lDDT -0.0003 [-0.0009, +0.0001], docking 8 -> 8 of 16;
# ESMFold2 --fast CA-lDDT +0.0004 [-0.0086, +0.0098], docking 10 -> 10 of 16. In-process A/B (wb8f3): -Fast 1024
# -1.83 s (-3.3 %), 768 -1.38 s, ESMFold2 1024 -2.91 s.
# trimul_gin_w8 holds gin_moved's resident weights bfp8, so c_z 256 runs in one launch and reads the normed pair once
# instead of per 128-channel slice. In-process A/B on the WH --fast set, repeat 3, Galaxy chip at 1000 MHz (wgw8):
# ESMFold2 512 aa 25.11 -> 24.63 s, -Fast 512 14.74 -> 14.53 s, -Fast 256 5.30 -> 5.17 s, -Fast 1024 52.62 -> 52.47 s.
# Fast-bar grade wgw8g (same chip, WH --fast set vs + this, 4 seeds x 5 samples): -Fast 11 complexes CA-lDDT +0.0008
# [-0.0002, +0.0022], docking 23 -> 24 of 44; ESMFold2 10 complexes +0.0028 [-0.0000, +0.0073], docking 28 -> 27 of 40.
# trimul_x8 on top writes the trimul einsum's x as bfp8 into permute_back_pk, halving that pair tensor's DRAM traffic.
# In-process A/B on 5738bda46, repeat 3, .107 at 1000 MHz (wx8): ESMFold2 --fast 512 22.91 -> 22.59 s, -Fast --fast 512
# 13.43 -> 13.29 s. Fast-bar grade on the same chip (gx8ef, 11 complexes x 4 seeds): ESMFold2 --fast CA-lDDT +0.0020
# [+0.0003, +0.0043], top-pose median 0.37 A vs 1.59 A seed floor, docking 31 -> 32 of 44; -Fast --fast (gx8ff) CA-lDDT
# -0.0000 [-0.0012, +0.0011], top-pose median 0.71 A vs 1.41 A seed floor, docking 24 of 44 both. Alone it failed the
# normal bar (gx8en, 35 of 44 folds: interface RMSD +0.72 A [+0.01, +2.12], one binding-mode flip at 35.8 A); normal mode
# takes it only with pair_x8t, graded as that stack (notes above _WH_NORMAL_EXTRA).
# Wave 4/5 Wormhole --fast stack (`w4_full`, spd-m-esmfold-8, verified 1000 MHz AICLK on .103):
# ef2f 512 12.879 -> 9.470 s (-26.47%), esmf 512 20.920 -> 15.784 s (-24.55%), ef2f 768 27.605 -> 20.360 s (-26.25%),
# esmf 768 45.977 -> 34.846 s (-24.21%, 983 MHz), ef2f 1280 74.904 -> 60.857 s (-18.75%), ef2f 256 4.072 -> 3.288 s (-19.25%).
# Graded on BOTH accuracy sets vs WH default, 11 complexes x 4 seeds x 5 samples, fast bar (artifacts/spd-m-esmfold-8/grade-w5-*.md):
#   ef2f_512:  CA-lDDT +0.0031 [-0.0007, +0.0079], pLDDT +0.0011, DockQ -0.0061, docking 24 -> 24/44, pose 1.054 vs 1.813 A. PASS.
#   ef2f_full: CA-lDDT -0.0017 [-0.0043, +0.0005], pLDDT -0.0025, DockQ -0.0044, docking 24 -> 23/44, pose 1.231 vs 1.674 A. PASS.
#   esmf_512:  CA-lDDT -0.0054 [-0.0133, -0.0000], pLDDT -0.0055, DockQ -0.0328, docking 31 -> 29/44, pose 2.057 vs 2.538 A. PASS.
#              (9TH6_512 alone: pLDDT -0.043, DockQ -0.299; A/A pose median 5.76 A).
#   esmf_full: CA-lDDT +0.0059 [-0.0024, +0.0171], pLDDT +0.0009, DockQ -0.0164, docking 32 -> 31/44, pose 0.926 vs 1.479 A. PASS.
#              (9TH6 alone: pLDDT -0.007, DockQ -0.239; A/A pose median 4.63 A).
# `_WH_FAST_KNOBS` carries the accompanying Wormhole-only module globals (strictly saved/restored inside `fold_scope`).
_WH_FAST_EXTRA = (
    "+dit_shoist+trunk_hifi2+trimul_t2fold+trimul_bres_b8+trimul_gin_w8+trimul_x8+pair_x8t"
    "+ef2_dev_pair_state+ef2_dev_lm_dropout+trimul_t2_psig+ef2_keep_mul+ef2_conf_rm+ef2_conf_flat"
    "+trimul_t1b8+trimul_t1b8_il16+trimul_t1_fgate+dit_qsplit+pair_x8+trimul_sig_lut2"
    "+ef2_diff_fuse+ef2_fast_edm+ef2_atom_rms_adaln+adaln_at+dit_gres+dit_gres_96"
    # spd-m-esmfold-8 w13-fast-grade (4/4 fast-bar PASS, 0 errors): +ws_ln_resid+ws_ln_t1l1 + WS_LN_FAST=True.
    # w15-fast-t2sbw4: +t2_sbw4+trimul_t2_wmc are bit-exact on top (ef2f 9.491->9.136 s, esmf 15.806->15.136 s,
    # 1280 58.667->56.281 s, identical CIF SHA256 to wlr_wsf at all three sizes).
    # w38-fast-grade-sig6lnf3 (4/4 fast-bar PASS, 0 non-finite across 176 full-set folds on d7afb89d65):
    # +trimul_sig6 + T1_LN_FUSED=3 (w33/w39 at 1000 MHz: ef2f 1280 -> 54.918 s, esmf 512 15.165->14.940 s,
    # ef2f 512 9.059->8.998 s; trimul_sig_lut2 is BH-only so WH selects SIGPOLY=2).
    # w43-whfast-clean + w48-whfast-1280 (1000 MHz on .103): +ef2_atom_qknorm_rope+ef2_atom_out_res
    # +ef2_atom_ffn_fused+ef2_atom_l1+ef2_cond_pair_ws+ef2_disto_lane (5 of 6 already normal-bar PASS on WH
    # in w42+w43; ef2_atom_l1 is placement-only). ef2f 512 8.998->8.888 s (-1.22%), esmf 512 14.985->14.856 s (-0.86%).
    # w51/w52 dit5 (fast-bar PASS on ef2f_full 44/44 and esmf_full 44/44, 0 non-finite):
    # +dit_w8+dit_hifi2+dit_mask8+dit_qkvf_h2+ef2_coda2_b8 (990-1000 MHz on .103: ef2f 512 8.846->8.684 s -1.82%,
    # esmf 512 14.667->14.570 s -0.66%, ef2f 1280 54.008->53.748 s -0.48%).
    # w53/w54/w55 ws_lut2 (1000 MHz on .103: ef2f 512 8.824->8.403 s -4.77%, esmf 512 14.588->13.983 s -4.15%,
    # ef2f 1280 53.948->51.971 s -3.66%; 4/4 fast-bar PASS, 11 complexes x 4 seeds = 44 paired folds each,
    # 0 non-finite; failed norm_esmf_full so stays --fast only).
    # w63b/w64b/w65a/w67a2/w67b + w70i/w70k/w70m/w70n pair_trans_pb (WH C256_WH_CFG: ln1p=4, act8=0,
    # b_mode=0, j_chunk=16, fc3_sep=0, r_pace=4, bfp8_precise=False, HiFi2, bfp8 w):
    # w64b/w65a (1000 MHz on .103, n=3): esmf 512 14.007->13.661 s (-2.47%), ef2f 1280 51.953->50.755 s (-2.31%),
    # ef2f 512 8.294->8.186 s (-1.30%). w70k/w70n (1000 MHz on .112): ef2f 512 7.851->7.739 s (-1.43%),
    # ef2f 1280 47.856->46.950 s (-1.89%), esmf 512 13.028->12.923 s (-0.81%).
    # w70i/w70m (11 complexes x 5 seeds = 55 paired folds each, 0 non-finite): 4/4 fast-bar PASS.
    "+ws_ln_t1l1+t2_sbw4+trimul_t2_wmc+trimul_sig6"
    "+ef2_atom_qknorm_rope+ef2_atom_out_res+ef2_atom_ffn_fused+ef2_atom_l1+ef2_cond_pair_ws+ef2_disto_lane"
    "+dit_w8+dit_hifi2+dit_mask8+dit_qkvf_h2+ef2_coda2_b8+ws_lut2+pair_trans_pb"
    # whx-of3-esmf ef2f_3x (fast-bar PASS on S11 44/44, S512 44/44, and esmf_3x S512 44/44, 0 non-finite, 1000 MHz
    # on .110; state/whx/grade-{ef2f-s11,ef2f-s512,esmf-s512}-3x.md):
    # ef2f S512 -5.34%, ef2f S11 -3.63% (load 72 vs 26); esmf S512 docking 29->31/44, 0/11 > A/A floor.
    # Excludes ef2_edm_fused/ef2_edm_device/ef2_persist_trace (bench.py ran with trace_region=0).
    "+dit_gres_64+dit_fc12g_b2a_64+dit_fc12g_fpu+dit_qkvg_64+dit_qkvg_sig"
    "+trimul_t1_or+trimul_t2pk+t2_ln_fold_gb+t2_sig_lut2+trimul_t1_wstream+trimul_t1_il4"
    "+ef2_atom_adaln_qkv_rope"
    # spd-m-esmfold-8 w102b/w102g dmm5_t2b (4/4 fast-bar PASS, 11 complexes x 5 seeds = 55 paired folds each,
    # 0 failed/non-finite; 1000 MHz WH ABBA in w102b):
    #   ef2f 512:  7.658 -> 7.569 s (-89 ms, -1.16%);  esmf 512: 12.798 -> 12.697 s (-101 ms, -0.79%);
    #   ef2f 1280: 47.166 -> 47.198 s (neutral).
    #   ef2f_512 (55f):  PASS (dockq -0.0067, lddt +0.0006, plddt -0.0010, iptm -0.0060, docking 29->30/55, pose 1.388 vs 4.800 A).
    #   ef2f_full (55f): PASS (dockq -0.0054, lddt +0.0009, plddt -0.0002, iptm -0.0077, docking 30->29/55, pose 0.574 vs 1.796 A).
    #   esmf_512 (55f):  PASS (dockq +0.0078, lddt +0.0002, tm +0.0033, lrmsd -3.5720, irmsd -0.8144, plddt -0.0018, docking 36->37/55).
    #   esmf_full (55f): PASS (dockq -0.0089, lddt +0.0030, plddt +0.0010, iptm -0.0144, docking 39->38/55, pose 0.735 vs 1.361 A).
    "+dit_kv_res+dit_mmgate+dit_sdpa_rd+dit_shoist_mm+dit_sig_cons"
    "+t2_ln_nogb+t2_pk_mb4+t2_retile_batch+t2_rt_alias"
    # spd-m-esmfold-8 w105b/w106g n4t1 (4/4 fast-bar PASS, 11 complexes x 5 seeds = 55 paired folds each,
    # 0 failed/non-finite; 1000 MHz WH ABBA in w105b on top of dmm5_t2b):
    #   ef2f 512:  7.682 -> 7.587 s (-95 ms);  esmf 512: 12.762 -> 12.736 s (-26 ms);
    #   ef2f 1280: 47.201 -> 47.109 s (-92 ms).
    #   ef2f_512 (55f):  PASS (dockq -0.0062, lddt +0.0007, plddt -0.0010, iptm -0.0056, docking 29->30/55, pose 1.815 vs 4.800 A).
    #   ef2f_full (55f): PASS (dockq -0.0052, lddt +0.0009, plddt -0.0002, iptm -0.0076, docking 30->29/55, pose 0.574 vs 1.796 A).
    #   esmf_512 (55f):  PASS (dockq -0.0009, lddt +0.0003, lrmsd -2.8250, plddt -0.0018, docking 36->36/55, pose 1.467 vs 4.114 A).
    #   esmf_full (55f): PASS (dockq -0.0086, lddt +0.0030, plddt +0.0010, iptm -0.0144, docking 39->38/55, pose 0.735 vs 1.361 A).
    "+ef2_atom_a2t_relu+ef2_atom_gather_emb+ef2_atom_sparse_bmm+ef2_step_rm"
    "+t1_ln_nogb+trimul_t1_hrr+trimul_t1b8_near+trimul_ln_fused"
    # spd-m-esmfold-8 z8_ptpbprec: the FoldingTrunk carries z in bfloat8_b on WH --fast (BH's pair_bfp8z path,
    # 48-block trunk only) and C256_WH_CFG packs its bfp8 z out precise. 1000 MHz on .110, w121c/w124c ABBA n=4:
    #   ef2f 512 7.655 -> 7.382 s (-3.6%), esmf 512 12.693 -> 12.227 s (-3.7%), ef2f 1280 46.709 -> 45.239 s (-3.1%).
    #   w125 fast-bar grade (28VJ/9LV4/9W89 x seeds 101-104): PASS both models (pLDDT -0.020 / -0.012).
    "+pair_bfp8z"
)
# lm_sdpa_stock keeps the LM's stock SDPA over the full mask on both arches (esmc._key_lens, shsdpa elsewhere);
# lm_ln_stock its ttnn.layer_norm where ESMC runs ln_split (esmc._ln).
_LM_STOCK = "+lm_sdpa_stock+lm_ln_stock"
# The ESMC language model on Blackhole as ESMFold2 folded it before ESMC took the Wormhole LM path there: graded on
# ESMC's embeddings only, not on a fold yet.
_BH_LM_KEEP = "+lm_qk_chain+lm_gate_ng+lm_k64+lm_linear"
# ef2_atom_rope and atom_l1 sat in _WH_EXTRA only, so Blackhole never took either, though neither is
# Wormhole-specific: the rope lever is an exact permutation matmul and atom_l1 is placement only. Both are
# BIT-EXACT on Blackhole (CIF digest 34068b4cbb70dfbd with and without, 512 aa cdk2x2) and both pay there.
# In-process A/B against LEVERS_FAST, p150a qb1 card 3 at 1350 MHz in every leg, ESMFold2-Fast --fast 512 aa
# (artifacts/bxf-esmf/probe_fold_levers.json, probe_fold_detached.log): ef2_atom_rope 6.681 -> 6.433 s
# (diffusion draw 1.187 -> 0.915 s), atom_l1 6.681 -> 6.599 s (draw -> 1.120 s), and the PAIR 6.730 -> 6.217 s
# (-0.513 s, draw 1.244 -> 0.785 s). They overlap in the atom transformer, so the pair beats the sum of the two.
# ef2_keep_mul joins them: the per-loop LM dropout masks the pair from the packed keep words in one program
# (tt_bio/keep_mul.py) instead of 32 unpack slabs, a concat and a multiply. BIT-EXACT: diff 0 at 100/400/448/512 aa
# against the slab path, padding rows included (perf/bxf_esmf/keep_mul_check.py), 5.87 -> 1.59 ms a loop at 512 aa.
# In-fold A-B-B-A, qb1 p150a card 1, ESMFold2-Fast --fast 512 aa, 120 s steady a leg, AICLK 1350 in every leg,
# digest 156f1d824a97d3ce on all four, 275 of 275 loops served (artifacts/bxf-esmf/keepmul_ab):
# 5.5558 / 5.5214 / 5.5003 / 5.5930 s/fold, -0.064 s (-1.1 %). Tested on Blackhole only, so it stays off Wormhole.
# ef2_conf_rm too: the confidence head untilizes its narrow results on the device before reading them (_read_narrow),
# so a [1,L,L,3] fp32 expectation crosses as 3 columns, not a 32-wide tile. Same values: bit-equal reads
# (perf/bxf_esmf/conf_rm_check.py, 51 -> 12 ms a fp32 read), same digest. In-fold A-B-B-A, qb1 p150a card 1, -Fast
# --fast 512 aa, AICLK 1350 every leg, digest 156f1d824a97d3ce on all four, 78 of 78 reads served
# (artifacts/bxf-esmf/confrm_ab), medians 5.5276 / 5.4276 / 5.4268 / 5.5679 s/fold: -0.121 s (-2.2 %).
# ef2_dev_pair_state and ef2_dev_lm_dropout are FAST ONLY (they sit at the head of _BH_FAST_EXTRA): both move the
# random draw, and normal mode is graded on a pLDDT CI test that the Blackhole group did not clear.
# They draw on the device instead of on the host. The pair state was
# 184.3 ms of host RNG plus a 117.7 ms upload a fold; ttnn.rand -> erfinv -> multiply reproduces it in 4.44 ms
# (mean 0.00008, std 0.03870 against 0.03900, range +-0.1133, all finite). The 11 per-loop LM dropout masks were
# 74.8 ms; ttnn.experimental.dropout runs them in 0.69 ms a call (zero fraction 0.2452, mean 1.0024). Both change
# the random draw, so they move the structure and are graded, not asserted bit-exact. Galaxy .33 chip 18,
# ESMFold2-Fast --fast 512 aa, warm median of 4, AICLK 1325-1350 in-fold: 4.800 -> 4.528 s on top of the knob
# block (-0.272 s, 1.175x against the 5.311/5.324 s base bracket).
_BH_EXTRA = "+ef2_atom_rope+atom_l1+ef2_keep_mul+ef2_conf_rm"
# Blackhole --fast takes three more on top of _BH_EXTRA. ws_lut2 runs the pair SwiGLU sigmoid from the 3-segment
# LUT instead of the degree-2 polynomial, ws_psilu moves that silu onto the packer thread, and trimul_bres_hifi2 runs
# the trimul einsum at HiFi2. None is Wormhole-specific; Blackhole simply had no --fast set of its own to hold them.
# (The remark above _WH_EXTRA that ws_psilu costs +0.15 s on Blackhole is a loaded-box page reading; it pays here.)
# In-process A/B against LEVERS_FAST + _BH_EXTRA, p150a qb1 card 3 at 1350 MHz in every leg, ESMFold2-Fast --fast
# 512 aa cdk2x2: 6.730 -> 5.730 s for the three as a stack (ws_lut2 + ws_psilu alone 6.262 s).
# They move the CIF digest, so they are graded as a stack (sub-additive, never summed) on BOTH accuracy sets,
# 11 complexes x 5 seeds x 5 samples = 55 paired folds each, qb1 card 3, fast bar
# (artifacts/bxf-esmf/grade, reports in ~/bxf-esmf/report-{s512,full}.md on pc):
#   512-token set: CA-lDDT +0.0037 [+0.0002, +0.0079], DockQ +0.0077 [+0.0007, +0.0168], pLDDT -0.0002,
#     docking 29 -> 30 of 55, same-seed top-pose median 1.588 A against a 2.827 A A/A seed floor. PASS.
#   full set:      CA-lDDT -0.0001 [-0.0016, +0.0013], DockQ -0.0007 [-0.0050, +0.0040], pLDDT -0.0012,
#     docking 30 of 55 both, top-pose median 1.270 A against a 1.616 A seed floor. PASS.
# Normal mode keeps only the bit-exact _BH_EXTRA pair: these three are graded at the fast bar, not the normal one.
#
# trimul_t1b8 + trimul_t1b8_il16 join them: the native bfp8 T1 gather, which used to decline at ESMFold2's IL=16
# (a gather.hpp static_assert) and is now expressed there directly. Graded as the whole stack against the stack
# without it, 11 complexes x 5 seeds x 5 samples, qb1 card 3, fast bar (artifacts/bxf-esmf/grade_il16, reports
# in ~/bxf-esmf/report-il16-{s512,full}.md on pc):
#   512-token set: CA-lDDT -0.0010 [-0.0025, +0.0000], DockQ -0.0009 [-0.0041, +0.0025], pLDDT +0.0001,
#     docking 30 of 55 both, same-seed top-pose median 1.057 A against a 2.017 A A/A seed floor. PASS.
#   full set:      CA-lDDT +0.0001 [-0.0011, +0.0015], DockQ -0.0014 [-0.0071, +0.0030], ipTM -0.0094, pLDDT
#     -0.0013, docking 27 of 52 both, top-pose median 0.946 A against a 1.430 A seed floor. PASS.
#     (its g0 leg took a SIGBUS at 52 of 55 reps, so one complex pairs 2 seeds instead of 5; 11 complexes stand.)
# In-fold screen on the graded stack: 5.712 -> 5.543 s (-0.169 s) at 1350 MHz, inside that loaded box's
# leg-to-leg drift, so the benchlocked A-B-B-A rate cell is what confirms the second.
# The DiT group that `wk/bxf-esmf` graded is NOT here, and that is measured, not an oversight. `dit_shoist`
# hoists the diffusion transformer's conditioning, and on this tree its static circular buffers clash with
# the `dit_act_l1` placement the pair-bias attention makes today: "Statically allocated circular buffers in
# program 241 clash with L1 buffers", thrown inside the sampler on a 512-residue fold. A one-out bisect
# (qb2 card 1, artifacts/bxf-esmf/land/bisect.log) found it is the only name that does this: dropping
# `dit_shoist` folds, dropping any other single name still throws. The graded branch hid the clash behind
# `ef2_bh_knobs`, a block of module globals that only exists with its kernel work.
# Without the hoist the other seven (`adaln_at`, `dit_gres`, `dit_gres_n3`, `dit_gres_m2`, `dit_shoist_mm`,
# `dit_w8`, `dit_hifi2`) do nothing: A-B-C-C-B-A on qb2 card 1, warm median of 4, AICLK 1325-1350 in-fold,
# reads 4.614 / 4.654 s with them and 4.588 / 4.597 s without, on the same fold digest `aba4550494980265`.
# Same bits at the same clock is not a lever, so the set does not name them.
# Blackhole --fast also enables the BXF-ESMF-2X stack (measured 3.3855 s/fold/chip, 2.055x vs
# 8x A100 ColabFold-CUDA at 160 W, in-fold AICLK 1300-1350 MHz on cfcb_512 B=6 fold_many;
# state/bxf/ESMF-2X.md) and drops _BH_LM_KEEP so ESMC-6B takes the fast LM kernels.
_BH_FAST_EXTRA = ("+ef2_dev_pair_state+ef2_dev_lm_dropout"
                  "+ws_lut2+ws_psilu+trimul_bres_hifi2+trimul_t1b8+trimul_t1b8_il16"
                  "+ef2_conf_flat+trimul_t2_psig+trimul_sig_lut2"
                  "+t1_ln_nogb+trimul_t1_hrr+trimul_t1b8_near+ws_ln_t1l1+trimul_t2_wmc"
                  "+dit_shoist+dit_shoist_mm+adaln_at+dit_gres+dit_gres_n3+dit_gres_96"
                  "+dit_w8+dit_hifi2+dit_qkvg_104+dit_qkvf_h2+dit_act_l1_tok+dit_sig_cons"
                  "+dit_qsplit+dit_sdpa_rd+dit_mmgate+ef2_diff_fuse+ef2_atom_rms_adaln"
                  "+ef2_fast_edm+ef2_swa_mmgate+ef2_atom_gather_emb+ef2_rope_lofi"
                  "+trimul_bres_lofi+trimul_t2_lofi+trimul_x8+pair_x8+pair_x8t+ef2_bh_knobs"
                  "+trimul_t1_lofi+trimul_t1_fgate+ef2_step_rm"
                  "+pair_bfp8z+dit_fc12g_b2a_96+ef2_atom_sparse_bmm+ef2_atom_a2t_relu"
                  "+ef2_atom_qknorm_rope+ef2_shoist_fast+dit_mask8+ef2_atom_ffn_fused"
                  "+dit_fc12g_fpu+ef2_atom_out_res+dit_qkvg_sig+ef2_adaln_g1_fast"
                  "+ef2_adaln_fsig+ef2_sc_in_hoist+ef2_shoist_b8out+ef2_disto_lane"
                  "+ef2_qkvg_l1+ef2_atom_l1+ef2_lm6_lofi+ef2_conf_exp_bf16"
                  "+ef2_cond_pair_ws+ef2_coda2_b8+dit_kv_res"
                  "+trimul_bres_bh_dram+trimul_t2pk+t2_ln_nogb+t2_ln_fold_gb"
                  "+t2_retile_batch+t2_sbw4+t2_pk_mb4+t2_rt_alias"
                  "+pair_trans_pb+trimul_ln_fused"
                  "+ef2_edm_fused+dit_gres_10x12+dit_fc12g_b2a_120+dit_gres_ingate"
                  "+ef2_atom_adaln_qkv_rope")
# Blackhole NORMAL takes none of these, and that is a measured verdict, not an omission. The same group was
# armed in normal mode and graded on both accuracy sets, 11 complexes x 5 seeds x 5 samples a leg: the
# 512-token set failed on pose (median same-seed deviation 2.487 A against a 1.859 A bar) and the full set on
# confidence (pLDDT -0.0089, CI [-0.0130, -0.0049], bar 0.005). It is a MODE split, not a set split: the fast
# bar is a flat 0.03 on pLDDT and the normal bar is 0.005 with a CI test, so the same perturbation clears one
# and not the other. Two repairs were graded on four more legs and both failed. A leave-one-out screen on the
# three complexes that dropped most ranked trimul_sig_lut2 as +0.0114 of the group's -0.0178 pLDDT, and cutting
# it (g2b) did fix confidence (-0.0031 on the panel) while the 512 set still failed on POSE at 2.359 A, which
# the screen never measured; cutting trimul_t1g8 as well (g3b) passed the full set and made 512 worse at
# 3.211 A. So the screen ranked the wrong quantity and the normal group has no subset that clears both sets.
# Speed cost of staying out: the group reads 1.16x in normal mode on p150a (10.62 -> 9.15 s, ESMFold2 --normal,
# 512 aa cdk2x2, AICLK 1350 in-fold, A-B-B-A in one lane). That ratio is not available at the normal accuracy
# bar. ws_lofi is a separate, older exclusion: it is the whole normal-mode pLDDT move on its own (0.9172 ->
# 0.8865 for -0.27 s) and stays fast-only for the same reason.


def fold_levers(fast: bool, full: bool = False, seq_len: int | None = None) -> str:
    """The lever set ESMFold2 builds and folds under: TT_BIO_LEVERS when a harness grades a set through the
    serving path (no user sets it), else the mode's; a harness set that opens with a sign edits the mode's."""
    spec = os.environ.get("TT_BIO_LEVERS", "").strip()
    if spec[:1] not in ("", "+", "-"):
        return spec
    levers = LEVERS_FAST if fast else LEVERS_NORMAL
    if is_wormhole():
        # ws_lofi too, since 2026-10-20: LoFi hangs Wormhole chips (tenstorrent.lofi_allowed)
        drop = _BH_ONLY + ("ws_lofi",) if fast else _BH_ONLY + _BH_NORMAL_ONLY
        levers = "+".join(n for n in levers.split("+") if n not in drop)
        if fast:
            levers += _WH_FAST_EXTRA + _WH_EXTRA
        else:
            levers += _WH_NORMAL_EXTRA + (_WH_FULL_NORMAL_EXTRA if full else "")
            if seq_len is not None:
                if seq_len <= 512:
                    levers += _WH_NORMAL_S512_EXTRA + ("" if full else _WH_EF2F_NORMAL_S512_EXTRA)
                else:
                    levers += _WH_NORMAL_GT512_EXTRA
            levers += _WH_EXTRA
    else:
        levers += _BH_EXTRA + (_BH_FAST_EXTRA if fast else _BH_LM_KEEP)
    return levers + _LM_STOCK + spec


BH_KNOB_SKIPS: list[str] = []
_BH_KNOBS = (
    ("trimul_tail", "T2_ROT_CM", True),
    ("trimul_tail", "T2PK_ROT", True),
    ("pair_swiglu_ws", "Z8_SEED", True),
    ("trimul_tail", "T2_LN_BLK", 4),
    ("trimul_tail", "T2_LN_FAST", True),
    ("trimul_tail", "T2_HIFI2", True),
    ("trimul_tail", "T1_LN_BLK", 4),
    ("trimul_tail", "T1_LN_FAST", True),
    ("trimul_tail", "T1_HIFI2", True),
    ("trimul_tail", "T1_LN_FUSED", 3),
    ("trimul_tail", "T1_LN_BATCH", 2),
    ("trimul_tail", "T1_ZPRE", 4),
    ("trimul_tail", "T2_STAGE_DBL", True),
    ("trimul_tail", "T2_WOVERLAP", True),
    ("trimul_tail", "T2_RD_GZ", 1),
    ("trimul_tail", "T1_PLANS", {(4, 8, 4): (1, 32), (8, 16, 8): (2, 8), (12, 24, 12): (3, 8), (12, 16, 12): (2, 8)}),
    ("trimul_tail", "T1_NB", {(12, 16, 12): 8, (8, 16, 8): 8}),
    ("trimul_tail", "T1_H_OUTER", True),
    ("trimul_tail", "T1_RR", True),
    ("trimul_tail", "T1_GOUT_FL", 3),
    ("trimul_tail", "T1_PSIG_NOSTALL", True),
    ("trimul_tail", "T1_GATH_WR", {(8, 16, 8): 2}),
    ("trimul_tail", "T1_WPAIR_OP", 1),
    ("trimul_tail", "T1_ZPIPE", 2),
    ("bmm_res", "DRAM_TAIL_SPLIT", 8),
    ("bmm_res", "WHOLE_CH", True),
    ("pair_swiglu_ws", "WS_LN_BLK", 4),
    ("pair_swiglu_ws", "WS_LN_FAST", True),
    ("esmfold2", "EF2_DIFF_FUSE", True),
    ("esmfold2_runtime", "EF2_INJECT_FUSE", True),
)


_WH_NORMAL_KNOBS = (
    ("trimul_tail", "T1_NB", {(12, 16, 12): 8, (8, 16, 8): 4}),
    ("trimul_tail", "T1_GATH_WR", 2),
    ("trimul_tail", "T1_H_OUTER", True),
    ("trimul_tail", "T1_RR", True),
    ("trimul_tail", "T1_LN_BATCH", 2),
    ("trimul_tail", "T1_GOUT_FL", 2),
    ("trimul_tail", "T1_PSIG_NOSTALL", True),
    ("trimul_tail", "T1_ZPRE", 3),
    ("trimul_tail", "T1_ZIL", 1),
    ("trimul_tail", "T1_WPAIR_TRID", 1),
    ("trimul_tail", "T1_LN_FUSED", 3),
    ("trimul_tail", "T2_GPACE", 2),
    ("trimul_tail", "T2_STAGE_DBL", True),
    ("trimul_tail", "T2_LN_BATCH", True),
    ("trimul_tail", "T2_LN_FUSED", 3),
    ("trimul_tail", "T2_WOVERLAP", True),
    ("trimul_tail", "T2_LN_FAST", True),
    ("trimul_tail", "T2_XPACE", 4),
    ("trimul_tail", "T2PK_IN", 4),
    ("trimul_tail", "T2_MR_ALIAS", 1),
    ("trimul_tail", "T2_XC_P_ALIAS", 1),
    ("trimul_tail", "T2_DROP_VAR", 1),
    ("trimul_tail", "T2PK_TAIL_SPLIT", 4),
    ("pair_swiglu_ws", "WS_LN_BLK", 4),
    ("pair_swiglu_ws", "WS_LN_FAST", True),
    ("esmfold2_runtime", "EF2_INJECT_FUSE", True),
    ("esmfold2", "EF2_DIFF_FUSE", True),
    ("bmm_res", "DRAM_TAIL_SPLIT", 8),
)


_WH_FAST_KNOBS = (
    ("trimul_tail", "T1_NB", {(12, 16, 12): 8, (8, 16, 8): 8}),
    ("trimul_tail", "T1_GATH_WR", 2),
    ("trimul_tail", "T2_LN_FAST", True),
    ("esmfold2_runtime", "EF2_INJECT_FUSE", True),
    ("pair_swiglu_ws", "WS_LN_BLK", 4),
    ("trimul_tail", "T1_H_OUTER", True),
    ("trimul_tail", "T1_RR", True),
    ("trimul_tail", "T2_LN_BATCH", True),
    ("trimul_tail", "T1_LN_BATCH", 2),
    ("trimul_tail", "T1_GOUT_FL", 4),
    ("trimul_tail", "T2_XPACE", 4),
    ("trimul_tail", "T2_GPACE", 2),
    ("trimul_tail", "T1_PSIG_NOSTALL", True),
    ("trimul_tail", "T1_FGD", 4),
    ("trimul_tail", "T1_ZPRE", 4),
    ("trimul_tail", "T1_ZIL", 1),
    ("trimul_tail", "T1_WPAIR_TRID", 1),
    ("trimul_tail", "T1_LN_FUSED", 3),
    ("trimul_tail", "T2_LN_FUSED", 3),
    ("trimul_tail", "T2PK_IN", 4),
    ("trimul_tail", "T2_MR_ALIAS", 1),
    ("trimul_tail", "T2_XC_P_ALIAS", 1),
    ("trimul_tail", "T2_DROP_VAR", 1),
    ("trimul_tail", "T2PK_TAIL_SPLIT", 4),
    ("pair_swiglu_ws", "WS_LN_FAST", True),
    ("bmm_res", "DRAM_TAIL_SPLIT", 8),
    ("trimul_tail", "T2PK_ROT", True),
    ("esmfold2_runtime", "WH_LM_COMB_FOLD", True),
)


@contextlib.contextmanager
def _apply_knob_scope(knobs, skip=(), skips_out=None):
    import importlib

    if skips_out is not None:
        skips_out.clear()
    saved = []
    for mod_name, attr, value in knobs:
        if (mod_name, attr) in skip:
            continue
        try:
            mod = importlib.import_module(f"tt_bio.{mod_name}")
        except ImportError:
            if skips_out is not None:
                skips_out.append(f"{mod_name}.{attr}:no-module")
            continue
        if not hasattr(mod, attr):
            if skips_out is not None:
                skips_out.append(f"{mod_name}.{attr}:no-attr")
            continue
        saved.append((mod, attr, getattr(mod, attr)))
        setattr(mod, attr, value)
    try:
        yield
    finally:
        for mod, attr, prev in reversed(saved):
            setattr(mod, attr, prev)


@contextlib.contextmanager
def _bh_knob_scope():
    from tt_bio.tenstorrent import lever

    skip = set() if lever("trimul_t2_psig") else {("trimul_tail", "T2_LN_FAST")}
    with _apply_knob_scope(_BH_KNOBS, skip=skip, skips_out=BH_KNOB_SKIPS):
        yield


@contextlib.contextmanager
def _wh_normal_knob_scope():
    with _apply_knob_scope(_WH_NORMAL_KNOBS):
        yield


@contextlib.contextmanager
def _wh_fast_knob_scope():
    with _apply_knob_scope(_WH_FAST_KNOBS):
        yield


def fold_scope(fast: bool, full: bool = False, seq_len: int | None = None):
    """The context ESMFold2 builds and folds in: `lever_scope(fold_levers(fast, full=full, seq_len=seq_len))` (+ `_wh_fast_knob_scope` on
    default Wormhole `--fast`, `_wh_normal_knob_scope` on default Wormhole normal, or `_bh_knob_scope` when
    `ef2_bh_knobs` is armed)."""
    from tt_bio import tenstorrent

    @contextlib.contextmanager
    def scope():
        spec = os.environ.get("TT_BIO_LEVERS", "").strip()
        with contextlib.ExitStack() as stack:
            stack.enter_context(tenstorrent.lever_scope(fold_levers(fast, full=full, seq_len=seq_len)))
            if is_wormhole() and spec[:1] in ("", "+", "-"):
                stack.enter_context(_wh_fast_knob_scope() if fast else _wh_normal_knob_scope())
            elif tenstorrent.lever("ef2_bh_knobs"):
                stack.enter_context(_bh_knob_scope())
            yield

    return scope()


def fold_complex(model, chains, *, num_loops=3, num_sampling_steps=20,
                 num_diffusion_samples=1, seed=0, return_all=False, bonds=None):
    """Fold one (possibly multi-chain) complex on an already-patched model.

    `chains` is the canonical chain list :func:`build_spi` documents: protein, DNA, RNA
    and ligand (CCD code or SMILES) entries, with optional MSA and modified residues on
    the polymers. Non-protein chains are atom-tokenized by the vendored featurizer, the
    same machinery a modified residue already goes through. When an MSA is given the
    on-device MSA encoder runs. Returns the reference fold result (with `.complex`,
    `.plddt`, `.ptm`).

    With ``num_diffusion_samples > 1`` the diffusion head emits one structure per
    sample (distinct seeds); the reference ``fold`` returns them as a list. This
    is best-of-N folding, so we return the single highest-confidence sample,
    ranked by mean pLDDT (ESMFold's confidence metric) — not sample 0.

    ``return_all=True`` returns the whole list instead, ranked best-first by the
    same key. The samples are drawn either way; without this they are computed
    and dropped on the floor here, which is why esmfold2 could report "samples:
    16" while writing one structure and no per-sample confidences. Anything that
    needs the *distribution* over samples rather than its maximum — a
    sample-scaling curve, say — needs the list. The default is unchanged, so the
    single-result callers keep the exact object they had.
    """
    from tt_bio._vendor.esm.models.esmfold2 import ESMFold2InputBuilder

    spi = build_spi(chains, bonds)
    # A 12 GiB Wormhole chip cannot hold the resident block-fp8 ESMC-6B (6.29 GiB)
    # plus the MSA encoder's [1, L, M, d] activation, which is 1.0 GiB at 128 aa for
    # M=8192 and grows with L and M: those MSA folds died in the encoder with ~70 MiB of
    # contiguous DRAM left. Release the language model after its single forward (it runs
    # once per fold, outside the recycling loop) and pay one reload from host tiles (_ESMCAdapter._tiles).
    # Bit-exact: same weights, same dtype, same order, only the device buffers move.
    # Blackhole (32 GB) always keeps the LM resident, and so does a Wormhole fold without an
    # MSA up to WH_LM_RESIDENT_MAX_TOKENS, or with one up to WH_LM_RESIDENT_MSA_MAX_TOKENS whose
    # footprint stays within WH_LM_RESIDENT_MSA_BYTES. Since the encoder draws max_depth rows a loop, that covers
    # JapanFold's typical deep MSAs up to 768 aa, so they no longer pay the ~4 s reload.
    #
    # The same holds without an MSA once the pair track is large: single-sequence esmfold2 folded
    # 1088 tokens on the Galaxy with the LM resident and died at 1152 in the MSA encoder's pair FFN
    # with 10.6 MiB per bank free, the LM holding ~537 of each bank's 1024 MiB. One fold per process
    # pays nothing for the release; a server folding many large targets pays one reload each.
    esmc = getattr(model, "_esmc", None)
    release_lm = (esmc is not None and getattr(esmc, "_persistent", False)
                  and is_wormhole()
                  and wh_releases_lm(chains, getattr(getattr(model.config, "msa_encoder", None), "max_depth", None)))
    if release_lm:
        esmc._persistent = False
    from tt_bio import tenstorrent
    try:
        # A worker folds many inputs on one open chip, and the kernel binaries of every shape it
        # has folded stay in DRAM until the program cache is cleared (evicting_programs_on_refusal).
        with fold_scope(getattr(model, "_tt_fast", False), full=getattr(model, "_tt_full", False),
                        seq_len=sum(len(c[1]) for c in chains)):
            res = tenstorrent.evicting_programs_on_refusal(lambda: ESMFold2InputBuilder().fold(
                model, spi, num_loops=num_loops, num_sampling_steps=num_sampling_steps,
                num_diffusion_samples=num_diffusion_samples, seed=seed))
    finally:
        if release_lm:
            esmc._persistent = True
    if isinstance(res, list):
        ranked = sorted(res, key=lambda r: float(r.plddt.mean()), reverse=True)
        return ranked if return_all else ranked[0]
    return [res] if return_all else res


def _run_trunk_stage(model, features, *, num_loops=3, seed=0):
    """Run ESMFold2's per-fold LM + resident trunk + distogram stage up to diffusion conditioning.
    Mirrors ESMFold2Model.forward() lines 876-1014 without modifying _vendor."""
    from contextlib import nullcontext
    from tt_bio._vendor.esm.models.esmfold2.processor import _seed_context
    from tt_bio._vendor.esmfold2_hf.modeling_esmfold2 import (
        CHAR_VOCAB_SIZE, MAX_ATOMIC_NUMBER, NUM_RES_TYPES,
    )
    import ttnn

    tok_mask = features["token_attention_mask"]
    atm_mask = features["atom_attention_mask"]
    disto_idx = features["distogram_atom_idx"]
    res_type = features["res_type"]
    msa = features.get("msa")
    msa_attention_mask = features.get("msa_attention_mask")
    has_deletion = features.get("has_deletion")
    deletion_value = features.get("deletion_value")
    deletion_mean = features.get("deletion_mean")
    ref_pos = features["ref_pos"]
    ref_element = features["ref_element"]
    ref_charge = features["ref_charge"]
    ref_atom_name_chars = features["ref_atom_name_chars"]
    ref_space_uid = features["ref_space_uid"]
    atom_to_token = features["atom_to_token"]
    residue_index = features["residue_index"]
    asym_id = features["asym_id"]
    sym_id = features["sym_id"]
    entity_id = features["entity_id"]
    token_index = features["token_index"]
    token_bonds = features["token_bonds"]
    mol_type = features["mol_type"]
    input_ids = features.get("input_ids")
    lm_hidden_states = features.get("lm_hidden_states")

    total_steps = max(1, int(num_loops) + 1)

    with torch.no_grad(), (_seed_context(seed) if seed is not None else nullcontext()):
        if PAIR_STATE_THREAD and not (
            int(tok_mask.shape[0]) == 1 and not model.training
            and E.gate(_DEV_PAIR_STATE, "ef2_dev_pair_state")
        ):
            pass  # _init_pair_state falls back cleanly if thread was not pre-started

        if res_type.dim() == 2:
            res_type_oh = F.one_hot(res_type.long(), num_classes=NUM_RES_TYPES).float()
            res_type_oh = res_type_oh * tok_mask.unsqueeze(-1).float()
        else:
            res_type_oh = res_type.float()

        if msa is not None:
            msa_oh_profile = F.one_hot(msa.long(), num_classes=NUM_RES_TYPES).float()
            if msa_attention_mask is not None:
                mask_f = msa_attention_mask.float().unsqueeze(-1)
                msa_oh_profile = msa_oh_profile * mask_f
                valid_seq_count = msa_attention_mask.float().sum(dim=1).clamp(min=1)
                profile = msa_oh_profile.sum(dim=1) / valid_seq_count.unsqueeze(-1)
            else:
                profile = msa_oh_profile.mean(dim=1)
        else:
            profile = res_type_oh

        if deletion_mean is None:
            deletion_mean = torch.zeros(
                res_type.shape[0], res_type.shape[1], device=res_type.device
            )

        ref_element_oh = features.get("_ref_element_oh")
        ref_atom_name_chars_oh = features.get("_ref_atom_name_chars_oh")
        if ref_element_oh is None or ref_atom_name_chars_oh is None:
            ref_element_oh = F.one_hot(ref_element.long(), num_classes=MAX_ATOMIC_NUMBER).float()
            ref_atom_name_chars_oh = F.one_hot(ref_atom_name_chars.long(), num_classes=CHAR_VOCAB_SIZE).float()
            atm_mask_f = atm_mask.float()
            ref_element_oh = ref_element_oh * atm_mask_f.unsqueeze(-1)
            ref_atom_name_chars_oh = ref_atom_name_chars_oh * atm_mask_f.unsqueeze(-1).unsqueeze(-1)
        atom_to_token = atom_to_token * atm_mask.long()

        x_inputs = features.get("_x_inputs")
        if x_inputs is None:
            x_inputs = model.inputs_embedder(
                aatype=res_type_oh,
                profile=profile.float(),
                deletion_mean=deletion_mean.float(),
                ref_pos=ref_pos,
                atom_attention_mask=atm_mask,
                ref_space_uid=ref_space_uid,
                ref_charge=ref_charge,
                ref_element=ref_element_oh,
                ref_atom_name_chars=ref_atom_name_chars_oh,
                atom_to_token=atom_to_token,
            )
        z_init, relative_position_encoding, token_bonds_encoding = model._pair_init(
            x_inputs, residue_index, asym_id, sym_id, entity_id, token_index, token_bonds
        )
        lm_x_dev = features.get("_lm_x_dev")
        if lm_x_dev is not None:
            _sm = model.language_model.m.module
            lm_z = _DevPair(_sm._pair_init(lm_x_dev, int(lm_x_dev.shape[1])), int(lm_x_dev.shape[1]))
            ttnn.deallocate(lm_x_dev)
            del lm_hidden_states
        else:
            if lm_hidden_states is None and input_ids is not None and model._esmc is not None:
                lm_hidden_states = model._compute_lm_hidden_states(
                    input_ids, asym_id, residue_index, mol_type, tok_mask
                )
            lm_z = model.language_model(lm_hidden_states.detach()) if lm_hidden_states is not None else None
            del lm_hidden_states

        pair_mask = tok_mask[:, :, None].float() * tok_mask[:, None, :].float()
        z = model._init_pair_state(z_init)
        a, b = model._discretized_dynamics()
        a = a.view(1, 1, 1, -1).to(device=z.device, dtype=z.dtype)
        b_mat = b.to(device=z.device, dtype=z.dtype)

        _msa_kwargs = None
        if model.msa_encoder is not None and msa is not None:
            B_msa, M, L_msa = msa.shape
            msa_oh = F.one_hot(msa.permute(0, 2, 1).long(), num_classes=NUM_RES_TYPES).float()
            msa_attn = (
                msa_attention_mask.permute(0, 2, 1).float()
                if msa_attention_mask is not None
                else tok_mask[:, :, None].expand(-1, -1, M).float()
            )
            msa_oh = msa_oh * msa_attn.unsqueeze(-1)
            hd = (has_deletion.permute(0, 2, 1).float() if has_deletion is not None
                  else torch.zeros(B_msa, L_msa, M, device=msa.device))
            dv = (deletion_value.permute(0, 2, 1).float() if deletion_value is not None
                  else torch.zeros(B_msa, L_msa, M, device=msa.device))
            _msa_kwargs = dict(
                x_inputs=x_inputs, msa_oh=msa_oh, has_deletion=hd,
                deletion_value=dv, msa_attention_mask=msa_attn,
            )

        z = model._run_one_loop(
            z=z, z_init=z_init, lm_z=lm_z, _msa_kwargs=_msa_kwargs,
            pair_mask=pair_mask, a=a, b_mat=b_mat, total_steps=total_steps,
        )
        del z_init, lm_z, _msa_kwargs, a, b_mat
        z = model.parcae_readout(z)
        z = model.parcae_coda(z, pair_attention_mask=pair_mask)
        z = z.float()
        if (env_flag("TT_BIO_ESMFOLD2_FAST_DISTO", True)
                and isinstance(z, _DevPair)
                and isinstance(model.distogram_head, _Adapter)
                and isinstance(model.distogram_head.m, E.DistogramHeadModel)):
            distogram_logits = _disto_from_dev(model.distogram_head.m, z)
        else:
            distogram_logits = model.distogram_head(z + z.transpose(-2, -3))

        sh = model.structure_head.m
        L = nb = int(x_inputs.shape[1])
        relpos = relative_position_encoding
        z_keep = z_host = None
        if isinstance(z, _DevPair):
            nb = int(z.t.shape[1])
            if _device_conf():
                if env_flag("TT_BIO_ESMFOLD2_CLONE_ZKEEP", False):
                    z_keep = ttnn.clone(z.t)
                else:
                    z_keep = z.t
            else:
                z_host = sh._to_torch(z.t)[:, :L, :L].float()
            z_dev = z.t
        else:
            z_host = z.float()
            z_dev = z_host
        s_in = x_inputs
        if nb != L:
            s_in = _pad_tokens(s_in, (1,), nb)
            relpos = (E.PairLookup(_pad_tokens(relpos.codes, (1, 2), nb), relpos.rows)
                      if isinstance(relpos, E.PairLookup) else _pad_tokens(relpos, (1, 2), nb))
        item = sh.prepare_item(
            z_dev, s_in.float(), relpos.float(),
            ref_pos.float(), ref_charge.float(), atm_mask.float(),
            ref_element_oh.float(), ref_atom_name_chars_oh.float(),
            ref_space_uid, atom_to_token, n_real=L,
            free_z=(z_keep is None or z_keep is not z_dev),
        )
    return dict(
        item=item, distogram_logits=distogram_logits,
        x_inputs=x_inputs, z_keep=z_keep, z_host=z_host, z_seq_len=L,
        disto_idx=disto_idx, tok_mask=tok_mask, atom_to_token=atom_to_token,
        atm_mask=atm_mask, asym_id=asym_id, mol_type=mol_type,
        relative_position_encoding=relative_position_encoding,
        token_bonds_encoding=token_bonds_encoding,
        residue_index=residue_index, entity_id=entity_id,
    )


def fold_many(model, items_spec, *, num_loops=3, num_sampling_steps=200, seeds=None,
              complex_ids=None, workers=1):
    """Fold B distinct complexes sharing the same token bucket by running one B-wide traced
    diffusion trajectory across all B items (`StructureHead.draw_many`), overlapping CPU
    featurization and CIF decode via a small thread pool.

    Each entry in `items_spec` is a `chains` list accepted by :func:`build_spi` (or a tuple
    `(chains, bonds)`). Falls back to serial `fold_complex` if B <= 1 or token buckets differ.
    Returns a list of B `MolecularComplexResult` objects in input order.
    """
    from concurrent.futures import ThreadPoolExecutor
    from tt_bio._vendor.esm.models.esmfold2 import ESMFold2InputBuilder
    from tt_bio import tenstorrent

    B = len(items_spec)
    if B == 0:
        return []
    if seeds is None:
        seeds = [0] * B
    if complex_ids is None:
        complex_ids = [f"pred_{i}" for i in range(B)]
    if B == 1:
        spec = items_spec[0]
        chains, bonds = spec if isinstance(spec, tuple) else (spec, None)
        return [fold_complex(model, chains, bonds=bonds, num_loops=num_loops,
                             num_sampling_steps=num_sampling_steps,
                             num_diffusion_samples=1, seed=seeds[0])]

    from tt_bio import esmfold2_fast_io as _fast_io
    _builder_box = [None]

    def _get_builder():
        if _builder_box[0] is None:
            _builder_box[0] = ESMFold2InputBuilder()
        return _builder_box[0]

    def _prep(i):
        spec = items_spec[i]
        chains, bonds = spec if isinstance(spec, tuple) else (spec, None)
        spi = build_spi(chains, bonds)
        fast = _fast_io.fast_prepare_input(spi, device=model.device)
        if fast is not None:
            return fast
        return _get_builder().prepare_input(spi, seed=seeds[i], device=model.device)

    # Parallel CPU featurization before touching device
    n_w = min(B, max(1, workers))
    if n_w > 1:
        with ThreadPoolExecutor(n_w) as pool:
            prepped = list(pool.map(_prep, range(B)))
    else:
        prepped = [_prep(i) for i in range(B)]

    buckets = {_bucket_len(int(f["token_attention_mask"].shape[1])) for f, _c in prepped}
    if len(buckets) > 1 or (is_wormhole() and not env_flag("TT_BIO_ESMFOLD2_WH_BATCH", True)):
        out = []
        for i, spec in enumerate(items_spec):
            chains, bonds = spec if isinstance(spec, tuple) else (spec, None)
            out.append(fold_complex(model, chains, bonds=bonds, num_loops=num_loops,
                                    num_sampling_steps=num_sampling_steps,
                                    num_diffusion_samples=1, seed=seeds[i]))
        return out

    import ttnn

    def _batch_lm():
        if getattr(model, "_esmc", None) is None:
            return None
        if not all(f.get("input_ids") is not None and f.get("lm_hidden_states") is None
                   for f, _c in prepped):
            return None
        lens = [int(f["input_ids"].shape[1]) for f, _c in prepped]
        max_l = max(lens)

        def _cat_pad(key, val):
            parts = []
            for f, _c in prepped:
                x = f[key]
                if int(x.shape[1]) < max_l:
                    x = F.pad(x, (0, max_l - int(x.shape[1])), value=val)
                parts.append(x)
            return torch.cat(parts, dim=0)

        # Zero-D2H device handoff: run ESMC-6B combine + shim zl_w + dp_w once at B=batch on device,
        # skipping the 47.4 ms [B, Lb, 2560] fp32 D2H + 15 ms H2D roundtrip and 6x separate matmuls.
        _esmc_ad = model._esmc
        _shim_ad = getattr(model, "language_model", None)
        if (env_flag("TT_BIO_ESMFOLD2_LM_DEV_HANDOFF", True)
                and _DEVICE_LM_HANDOFF
                and getattr(_esmc_ad, "_persistent", False)
                and E.gate(LM_COMBINE, "ef2_lm_combine")
                and getattr(_esmc_ad, "_shim", None) is not None
                and isinstance(_shim_ad, _ShimAdapter)
                and len(set(lens)) == 1
                and lens[0] == _bucket_len(lens[0])
                and all(bool((f["mol_type"] == 0).all()) and bool((f["token_attention_mask"] == 1).all())
                        and bool((f["asym_id"] == 0).all())
                        and torch.equal(f["residue_index"][0], torch.arange(lens[0], dtype=f["residue_index"].dtype))
                        for f, _c in prepped)):
            from tt_bio import esmc as _EC
            L = lens[0]
            _esmc_ad.preload()
            _combine = _esmc_ad._shim.combine_lm()
            _lm_obj = _esmc_ad.lm
            _shim_m = _shim_ad.m.module
            _ids = torch.cat([f["input_ids"] for f, _c in prepped], dim=0)
            _bos = torch.zeros((B, 1), dtype=_ids.dtype)
            _eos = torch.full((B, 1), 2, dtype=_ids.dtype)
            _lm_ids = torch.cat([_bos, _ids, _eos], dim=1)
            Lm = int(_lm_ids.shape[1])
            Lb = ((Lm + _EC.BUCKET - 1) // _EC.BUCKET) * _EC.BUCKET
            _attn_mask = None
            _kv_tt = None
            if Lb != Lm:
                _lm_ids = F.pad(_lm_ids, (0, Lb - Lm), value=_EC.PAD_TOKEN)
                _attn_mask = torch.zeros(B, Lb, Lb, dtype=torch.float32)
                _attn_mask[:, :, Lm:] = float("-inf")
                _kv = torch.ones(1, 1, Lb, 1); _kv[:, :, Lm:, :] = 0.0
                _kv_tt = ttnn.from_torch(_kv.to(torch.bfloat16), device=_lm_obj.tt_device,
                                         layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
            _cf_env = os.environ.get("TT_BIO_ESMFOLD2_LM_COMB_FOLD")
            _use_comb_fold = WH_LM_COMB_FOLD if _cf_env is None else (_cf_env == "1")
            _use_lm_trace = env_flag("TT_BIO_ESMFOLD2_LM_TRACE", False)
            _cc = None
            if _use_comb_fold:
                _cw, _ln_w, _ln_b = _combine
                _w_sum = float(sum(float(v) for v in _cw))
                _ckey = (id(_shim_m.zl_w), id(_shim_m.dp_w), id(_ln_w), id(_ln_b), round(_w_sum, 9))
                _cc = getattr(_shim_m, "_comb_fold_cache", None)
                if _cc is None or _cc[0] != _ckey:
                    _ln_wf = torch.Tensor(ttnn.to_torch(_ln_w)).double().reshape(-1)
                    _ln_bf = torch.Tensor(ttnn.to_torch(_ln_b)).double().reshape(-1)
                    _zw = torch.Tensor(ttnn.to_torch(_shim_m.zl_w)).double()
                    _dw = torch.Tensor(ttnn.to_torch(_shim_m.dp_w)).double()
                    _db = torch.Tensor(ttnn.to_torch(_shim_m.dp_b)).double().reshape(-1)
                    _zd = _zw @ _dw
                    _wc = (_ln_wf.unsqueeze(1) * _zd).to(torch.bfloat16).contiguous()
                    _bc = ((_w_sum * _ln_bf) @ _zd + _db).reshape(1, 1, -1).to(torch.bfloat16).contiguous()
                    _dev_s = _shim_m.zl_w.device()
                    _wc_tt = ttnn.from_torch(_wc, device=_dev_s, layout=ttnn.TILE_LAYOUT, dtype=_shim_m.zl_w.dtype)
                    _bc_tt = ttnn.from_torch(_bc, device=_dev_s, layout=ttnn.TILE_LAYOUT, dtype=_shim_m.dp_b.dtype)
                    _cc = (_ckey, _wc_tt, _bc_tt)
                    _shim_m._comb_fold_cache = _cc
            _rc = getattr(_lm_obj, "_ef2_rope_cache", None)
            if _rc is None:
                _rc = {}
                _lm_obj._ef2_rope_cache = _rc
            _rkey = (Lb, int(_lm_obj.module.norm_weight.shape[-1]) // int(_lm_obj.module.n_heads))
            _rope = _rc.get(_rkey)
            if _rope is None:
                _rope = _EC.rope_tables(_rkey[0], _rkey[1], device=_lm_obj.tt_device)
                _rc[_rkey] = _rope

            def _lm_body(_tk, _mk, _kv):
                _ad = _lm_obj.module(
                    _tk, _mk, _kv, combine=_combine, keep_device=True,
                    apply_affine=not _use_comb_fold, _rope=_rope,
                )[0]
                _ab = ttnn.typecast(_ad, ttnn.bfloat16)
                ttnn.deallocate(_ad)
                if _use_comb_fold:
                    _xa = _shim_m._lin(_ab, _cc[1], _cc[2])
                    ttnn.deallocate(_ab)
                else:
                    _pr = _shim_m._lin(_ab, _shim_m.zl_w)
                    ttnn.deallocate(_ab)
                    _xa = _shim_m._lin(_pr, _shim_m.dp_w, _shim_m.dp_b)
                    ttnn.deallocate(_pr)
                _xr = ttnn.to_layout(_xa, ttnn.ROW_MAJOR_LAYOUT)
                ttnn.deallocate(_xa)
                return _xr

            from tt_bio import tenstorrent as _TT
            if _use_lm_trace and _TT.trace_region_size() > 0:
                _tc = getattr(_lm_obj, "_ef2_lm_trace", None)
                if _tc is None:
                    _tc = {}
                    _lm_obj._ef2_lm_trace = _tc
                _tkey = (B, L, Lb, bool(_use_comb_fold), id(_lm_obj.module), id(_shim_m))
                _tr = _tc.get(_tkey)
                if _tr is None:
                    _tok_d = ttnn.from_torch(_lm_ids.to(torch.int32), device=_lm_obj.tt_device,
                                             layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint32)
                    _mask_d = _EC._lm_mask(_attn_mask, _EC._key_lens(_attn_mask), _lm_obj.tt_device) if _attn_mask is not None else None
                    _kv_d = _kv_tt
                    for _ in range(2):
                        _w = _lm_body(_tok_d, _mask_d, _kv_d)
                        ttnn.deallocate(_w)
                    ttnn.synchronize_device(_lm_obj.tt_device)
                    _tid, _x_out = _TT.capture_trace(_lm_obj.tt_device, lambda: _lm_body(_tok_d, _mask_d, _kv_d))
                    _tr = {"tid": _tid, "tokens": _tok_d, "mask": _mask_d, "kv": _kv_d, "x_rm": _x_out}
                    _tc[_tkey] = _tr
                else:
                    if _kv_tt is not None:
                        ttnn.deallocate(_kv_tt)
                    ttnn.copy_host_to_device_tensor(
                        ttnn.from_torch(_lm_ids.to(torch.int32), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint32),
                        _tr["tokens"],
                    )
                ttnn.execute_trace(_lm_obj.tt_device, _tr["tid"], cq_id=0, blocking=False)
                _x_rm = _tr["x_rm"]
                _C = int(_x_rm.shape[-1])
                _devs = []
                for i in range(B):
                    _sl = ttnn.slice(_x_rm, (i, 1, 0), (i + 1, L + 1, _C))
                    _devs.append(ttnn.to_layout(_sl, ttnn.TILE_LAYOUT))
                    ttnn.deallocate(_sl)
                return ("_dev_x", _devs)

            _tok_tt = ttnn.from_torch(_lm_ids.to(torch.int32), device=_lm_obj.tt_device,
                                      layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint32)
            _mask_tt = _EC._lm_mask(_attn_mask, _EC._key_lens(_attn_mask), _lm_obj.tt_device) if _attn_mask is not None else None
            _x_rm = _lm_body(_tok_tt, _mask_tt, _kv_tt)
            for _t in (_tok_tt, _mask_tt, _kv_tt):
                if _t is not None:
                    ttnn.deallocate(_t)
            _C = int(_x_rm.shape[-1])
            _devs = []
            for i in range(B):
                _sl = ttnn.slice(_x_rm, (i, 1, 0), (i + 1, L + 1, _C))
                _devs.append(ttnn.to_layout(_sl, ttnn.TILE_LAYOUT))
                ttnn.deallocate(_sl)
            ttnn.deallocate(_x_rm)
            return ("_dev_x", _devs)
        with torch.no_grad():
            hs = model._compute_lm_hidden_states(
                _cat_pad("input_ids", 1),
                _cat_pad("asym_id", 0),
                _cat_pad("residue_index", 0),
                _cat_pad("mol_type", 0),
                _cat_pad("token_attention_mask", 0),
            )
        return [hs[i:i + 1, :lens[i]] for i in range(B)]

    def _dec_one(i, o):
        dl = o.get("distogram_logits")
        if dl is not None and dl.dtype != torch.float32:
            o = dict(o, distogram_logits=dl.float())
        feats, ci = prepped[i]
        fast = _fast_io.fast_decode(o, feats, ci,
                                     num_diffusion_samples=1, complex_id=complex_ids[i])
        if fast is not None:
            return fast
        return _get_builder().decode(o, feats, ci,
                                     num_diffusion_samples=1, complex_id=complex_ids[i])

    trunks = []
    dec_pool = ThreadPoolExecutor(n_w) if n_w > 1 else None
    try:
        with fold_scope(getattr(model, "_tt_fast", False), full=getattr(model, "_tt_full", False)):
            def _batch_inp_emb():
                if (not env_flag("TT_BIO_ESMFOLD2_BATCH_INP_EMB", True)):
                    return None
                from tt_bio._vendor.esmfold2_hf.modeling_esmfold2 import (
                    CHAR_VOCAB_SIZE, MAX_ATOMIC_NUMBER, NUM_RES_TYPES,
                )
                emb_items = []
                for f, _ci in prepped:
                    tok_m = f["token_attention_mask"]
                    atm_m = f["atom_attention_mask"]
                    rt = f["res_type"]
                    if rt.dim() == 2:
                        rt_oh = F.one_hot(rt.long(), num_classes=NUM_RES_TYPES).float() * tok_m.unsqueeze(-1).float()
                    else:
                        rt_oh = rt.float()
                    msa = f.get("msa")
                    if msa is not None:
                        mp = F.one_hot(msa.long(), num_classes=NUM_RES_TYPES).float()
                        mm = f.get("msa_attention_mask")
                        if mm is not None:
                            mf = mm.float().unsqueeze(-1)
                            prof = (mp * mf).sum(dim=1) / mm.float().sum(dim=1).clamp(min=1).unsqueeze(-1)
                        else:
                            prof = mp.mean(dim=1)
                    else:
                        prof = rt_oh
                    dm = f.get("deletion_mean")
                    if dm is None:
                        dm = torch.zeros(rt.shape[0], rt.shape[1], device=rt.device)
                    amf = atm_m.float()
                    re_oh = F.one_hot(f["ref_element"].long(), num_classes=MAX_ATOMIC_NUMBER).float() * amf.unsqueeze(-1)
                    ra_oh = F.one_hot(f["ref_atom_name_chars"].long(), num_classes=CHAR_VOCAB_SIZE).float() * amf.unsqueeze(-1).unsqueeze(-1)
                    a2t = f["atom_to_token"] * atm_m.long()
                    emb_items.append((rt_oh, prof.float(), dm.float(), f["ref_pos"], atm_m,
                                      f["ref_space_uid"], f["ref_charge"], re_oh, ra_oh, a2t))
                lens_t = [int(it[0].shape[1]) for it in emb_items]
                lens_a = [int(it[3].shape[1]) for it in emb_items]
                max_lt, max_la = max(lens_t), max(lens_a)
                if len(set(lens_t)) > 1:
                    return None

                def _cat_d1(idx, val=0):
                    parts = []
                    for it in emb_items:
                        t = it[idx]
                        pad_n = max_la - int(t.shape[1]) if idx >= 3 else max_lt - int(t.shape[1])
                        if pad_n > 0:
                            pads = [0] * (2 * (t.dim() - 1))
                            pads[-1] = pad_n
                            t = F.pad(t, tuple(pads), value=val)
                        parts.append(t)
                    return torch.cat(parts, dim=0)

                with torch.no_grad():
                    xs = model.inputs_embedder(
                        aatype=_cat_d1(0),
                        profile=_cat_d1(1),
                        deletion_mean=_cat_d1(2),
                        ref_pos=_cat_d1(3),
                        atom_attention_mask=_cat_d1(4),
                        ref_space_uid=_cat_d1(5),
                        ref_charge=_cat_d1(6),
                        ref_element=_cat_d1(7),
                        ref_atom_name_chars=_cat_d1(8),
                        atom_to_token=_cat_d1(9),
                    )
                return [
                    {"_x_inputs": xs[i:i + 1, :lens_t[i]],
                     "_ref_element_oh": emb_items[i][7],
                     "_ref_atom_name_chars_oh": emb_items[i][8]}
                    for i in range(B)
                ]

            def _run_all():
                trunks.clear()
                hs_list = _batch_lm()
                emb_list = _batch_inp_emb()
                for i in range(B):
                    feats, _ci = prepped[i]
                    upd = {}
                    if hs_list is not None:
                        if isinstance(hs_list, tuple) and hs_list[0] == "_dev_x":
                            upd["_lm_x_dev"] = hs_list[1][i]
                            hs_list[1][i] = None
                        else:
                            upd["lm_hidden_states"] = hs_list[i]
                    if emb_list is not None:
                        upd.update(emb_list[i])
                    if upd:
                        feats = dict(feats, **upd)
                    trunks.append(_run_trunk_stage(model, feats, num_loops=num_loops, seed=seeds[i]))
                del hs_list, emb_list
                coords_list = model.structure_head.m.draw_many(
                    [t["item"] for t in trunks],
                    steps=int(num_sampling_steps),
                    seeds=seeds,
                )
                results = [None] * B
                futs = []
                for i, t in enumerate(trunks):
                    sc = coords_list[i]
                    z_arg = (_DevPair(t["z_keep"], t["z_seq_len"])
                             if t["z_keep"] is not None else t["z_host"])
                    if t["z_keep"] is not None:
                        z_arg.keep = t["z_keep"]
                        t["z_keep"] = None
                    with torch.no_grad():
                        conf = model.confidence_head(
                            s_inputs=t["x_inputs"].detach(),
                            z=z_arg,
                            x_pred=sc.detach(),
                            distogram_atom_idx=t["disto_idx"],
                            token_attention_mask=t["tok_mask"],
                            atom_to_token=t["atom_to_token"],
                            atom_attention_mask=t["atm_mask"],
                            asym_id=t["asym_id"],
                            mol_type=t["mol_type"],
                            num_diffusion_samples=1,
                            relative_position_encoding=t["relative_position_encoding"].detach(),
                            token_bonds_encoding=(None if t["token_bonds_encoding"] is None
                                                  else t["token_bonds_encoding"].detach()),
                        )
                    o = {"distogram_logits": t["distogram_logits"], "sample_atom_coords": sc}
                    o.update(conf)
                    am = t["atm_mask"]
                    o["atom_pad_mask"] = am.unsqueeze(0) if am.dim() == 1 else am
                    o["residue_index"] = t["residue_index"]
                    o["entity_id"] = t["entity_id"]
                    if dec_pool is not None:
                        futs.append((i, dec_pool.submit(_dec_one, i, o)))
                    else:
                        results[i] = _dec_one(i, o)
                for i, fut in futs:
                    results[i] = fut.result()
                return results

            return tenstorrent.evicting_programs_on_refusal(_run_all)
    finally:
        if dec_pool is not None:
            dec_pool.shutdown(wait=True)
        for t in trunks:
            zk = t.get("z_keep")
            if zk is not None:
                try:
                    ttnn.deallocate(zk)
                except Exception:
                    pass
            it = t.get("item")
            if it is not None and it.get("z") is not None:
                try:
                    ttnn.deallocate(it["z"])
                except Exception:
                    pass
