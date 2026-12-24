"""OpenDDE StructuralTokenExpander on Tenstorrent.

OpenDDE (Aureka AI Research) is an AF3-family co-folding model whose entire
trunk / MSA / diffusion / confidence graph is Protenix-v2's, already ported in
``tt_bio.tenstorrent`` + ``tt_bio.protenix``. Its one novel compute block is
``StructuralTokenExpander``: it expands the residue-level trunk (``s_inputs``,
``s``, ``z``) onto the structural-token axis, adding role conditioning and
same-residue pair structure, before diffusion. The rest of the pipeline then
runs unchanged on the structural-token axis (the ttnn ops are axis-agnostic).

This module ports that one block; assembly reuses the Protenix-v2 stack verbatim.
The integer index maps (parent, prev/next-parent
adjacency, role-pair-type) are precomputed host-side; the gathers themselves,
the split-MLP, the 49 role-pair pair projections, and the bias adds run on
device.
"""
from tt_bio.envflags import env_flag
import contextlib
import functools
import os

import torch
import ttnn

from .protenix import (NORMAL_LEVERS as _FAMILY_NORMAL, BRES_NORMAL, T1_PSIG, T2_TAIL, TRIATT_K1, TRIATT_LN, TRIATT_LN_B8_FAST,
                       WS_CHAIN, WS_FAST, _KeyedWeights)
from . import hostlane
from .opendde_data import STRUCTURAL_TOKEN_ROLES
from .confidence_export import DISTOGRAM_GRID
from . import page_copy as _page_copy
from .token_axis import bounded_rows as _group_rows
from . import tenstorrent as _T
from .tenstorrent import _acc_concat, concat_host_bytes, dram_peak, get_device, under_levers

_BACKBONE = (STRUCTURAL_TOKEN_ROLES["protein_bb"],
             STRUCTURAL_TOKEN_ROLES["dna_bb"],
             STRUCTURAL_TOKEN_ROLES["rna_bb"])
_SIDECHAIN = STRUCTURAL_TOKEN_ROLES["protein_sc"]
_BASE = (STRUCTURAL_TOKEN_ROLES["dna_base"], STRUCTURAL_TOKEN_ROLES["rna_base"])


# Keep the OpenDDE trunk->structural z_trunk host copy in the bf16 the device held instead of
# upcasting it to fp32 that both consumers immediately undo. Bit-exact; ON by default.
_SEAM_BF16 = True



def _padded_group_order(key: torch.Tensor, tile: int):
    """Rows grouped by `key` (stable), each group padded to `_group_rows(count, tile)` rows
    (a multiple of `tile` from a bounded set of widths).

    Returns (uniq, starts, padded, gather, inv): group g holds rows starts[g]:starts[g]+padded[g]
    of the grouped order, `gather[p]` is the source row of grouped row p (padding rows read row 0)
    and `inv[i]` is the grouped row of source row i, so `grouped[inv] == source`."""
    perm = torch.argsort(key, stable=True)
    uniq, counts = torch.unique_consecutive(key.index_select(0, perm), return_counts=True)
    padded = torch.tensor([_group_rows(c, tile) for c in counts.tolist()], dtype=torch.int64)
    starts = torch.cumsum(padded, 0) - padded
    slot = (torch.arange(perm.numel()) - torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
            + torch.repeat_interleave(starts, counts))
    gather = torch.zeros(int(padded.sum()), dtype=torch.int64)
    gather[slot] = perm
    inv = torch.empty_like(perm)
    inv[perm] = slot
    return uniq, starts, padded, gather, inv


class StructuralTokenExpander(_KeyedWeights):
    """ttnn port of OpenDDE's residue->structural-token expander (opendde_v1:
    pair_projection_mode="full", 49 role-pair projections, chunked).

    Takes host-side residue-trunk tensors + the integer input-feature dict, and
    returns the expanded structural-token tensors as resident ttnn tensors:
    ``(s_inputs_struct, s_struct, z_struct, structural_pair_attn_bias)``.
    """

    def __init__(self, state_dict, compute_kernel_config, *, c_s=384, c_z=384,
                 c_s_inputs=449, n_roles=7, pair_chunk_size=128):
        self._w = {k: v for k, v in state_dict.items()}
        self.compute_kernel_config = compute_kernel_config
        self.c_s, self.c_z, self.c_s_inputs = c_s, c_z, c_s_inputs
        self.n_roles = n_roles
        self.pair_chunk_size = pair_chunk_size

    # --- host-side integer/mask features for a block of rows vs all columns.
    # Mirrors OpenDDE _build_structural_pair_context + _for_rows exactly; only
    # the terms consumed downstream (pair-init bias + attn bias) are kept. ---
    def _pair_features_rows(self, ifd, role, parent, row_index):
        Ns = role.shape[0]
        asym = ifd["asym_id"].long().index_select(0, parent)
        is_bb = (role == _BACKBONE[0]) | (role == _BACKBONE[1]) | (role == _BACKBONE[2])
        is_sc = role == _SIDECHAIN
        is_base = (role == _BASE[0]) | (role == _BASE[1])
        prev_parent = ifd.get("prev_parent_residue_idx")
        next_parent = ifd.get("next_parent_residue_idx")
        prev_parent = parent.new_full((Ns,), -1) if prev_parent is None else prev_parent.long()
        next_parent = parent.new_full((Ns,), -1) if next_parent is None else next_parent.long()

        ri = row_index
        rp = parent.index_select(0, ri)
        ra = asym.index_select(0, ri)
        r_bb = is_bb.index_select(0, ri)
        r_sc = is_sc.index_select(0, ri)
        r_base = is_base.index_select(0, ri)
        r_prev = prev_parent.index_select(0, ri)
        r_next = next_parent.index_select(0, ri)

        same_parent = rp[:, None] == parent[None, :]
        same_chain = ra[:, None] == asym[None, :]
        same_twin = same_parent & (
            (r_bb[:, None] & (is_sc[None, :] | is_base[None, :]))
            | (is_bb[None, :] & (r_sc[:, None] | r_base[:, None]))
        )
        prev_bb = r_bb[:, None] & is_bb[None, :] & same_chain & (r_prev[:, None] == parent[None, :])
        next_bb = r_bb[:, None] & is_bb[None, :] & same_chain & (r_next[:, None] == parent[None, :])

        clen = ri.numel()
        rpt = torch.full((clen, Ns), 7, dtype=torch.long)
        rpt[r_bb[:, None] & is_bb[None, :]] = 0
        rpt[r_bb[:, None] & is_sc[None, :]] = 1
        rpt[r_sc[:, None] & is_bb[None, :]] = 2
        rpt[r_sc[:, None] & is_sc[None, :]] = 3
        rpt[r_bb[:, None] & is_base[None, :]] = 4
        rpt[r_base[:, None] & is_bb[None, :]] = 5
        rpt[r_base[:, None] & is_base[None, :]] = 6
        return {
            "same_parent_residue": same_parent, "same_residue_twin": same_twin,
            "prev_bb_chain": prev_bb, "next_bb_chain": next_bb, "role_pair_type": rpt,
        }

    def _emb(self, name, idx):
        """Host gather of an embedding table (idx-shaped -> +last dim)."""
        w = self._w[name]
        return w.index_select(0, idx.reshape(-1)).reshape(*idx.shape, w.shape[-1])

    def _emb_tt(self, key):
        """Pair-init embedding table, uploaded once as fp32 TILE and cached.
        fp32 so the five-way sum below rounds once at the final fp32->bf16
        cast, bit-identical to the old host fp32 sum + from_torch upload."""
        cache = self.__dict__.setdefault("_wc", _T.LazyWeights())
        v = cache.get((key, "emb_fp32"))
        if v is None:
            v = ttnn.from_torch(self._w[key], layout=ttnn.TILE_LAYOUT,
                                device=get_device(), dtype=ttnn.float32)
            cache[(key, "emb_fp32")] = v
        return v

    _PIB_TABLES = (("same_parent_embedding.weight", "same_parent_residue", 2),
                   ("same_residue_twin_embedding.weight", "same_residue_twin", 2),
                   ("prev_bb_chain_embedding.weight", "prev_bb_chain", 2),
                   ("next_bb_chain_embedding.weight", "next_bb_chain", 2),
                   ("role_pair_type_embedding.weight", "role_pair_type", 8))

    @classmethod
    def _pib_joint(cls, weights):
        """(128, c_z) bf16: row j is the fp32 sum, in table order, of the five
        rows that joint index j (`_pib_index`) selects, rounded once."""
        acc = None
        for w, (_, _, n) in zip(weights, cls._PIB_TABLES):
            w = w.float()[:n]
            acc = w if acc is None else (acc[:, None, :] + w[None, :, :]).reshape(-1, w.shape[-1])
        return acc.to(torch.bfloat16)

    @classmethod
    def _pib_index(cls, pf):
        idx = None
        for _, ikey, n in cls._PIB_TABLES:
            v = pf[ikey].long()
            idx = v if idx is None else idx * n + v
        return idx

    def _pair_init_bias(self, pf):
        """Sum of the five additive pair-init embeddings as ONE row gather. The
        five indices take 2*2*2*2*8 = 128 joint values, so the host sums the five
        table rows of every joint value in fp32 in the old order and rounds once
        to bf16 (the same IEEE fp32 adds + RNE cast as _pair_init_bias_where and
        the host gather before it), and the device gathers rows of that (128, c_z)
        bf16 table by one combined index per pair. Replaces 16 eq + 16 where +
        4 fp32 adds over (clen, Ns, c_z) per chunk (fr 0.08 on WH, 15.4 ms/chunk
        on the OpenDDE census). Gathered row-major and reshaped before tilize,
        like the z gather in __call__; a TILE reshape on Ns=249 is what
        corrupted 6c3f5ecaf."""
        if _T.lever("pib_where"):
            return self._pair_init_bias_where(pf)
        cache = self.__dict__.setdefault("_wc", _T.LazyWeights())
        tab = cache.get("pib_joint")
        if tab is None:
            tab = ttnn.from_torch(self._pib_joint([self._w[k] for k, _, _ in self._PIB_TABLES]),
                                  layout=ttnn.ROW_MAJOR_LAYOUT,
                                  device=get_device(), dtype=ttnn.bfloat16)
            cache["pib_joint"] = tab
        clen, Ns = pf["role_pair_type"].shape
        idx = self._pib_index(pf)
        g = ttnn.embedding(
            ttnn.from_torch(idx.reshape(1, -1).to(torch.int32), layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=get_device(), dtype=ttnn.uint32),
            tab, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        g = ttnn.to_layout(ttnn.reshape(g, (clen, Ns, self.c_z)), ttnn.TILE_LAYOUT)
        dt = getattr(self, "dtype", ttnn.bfloat16)
        return g if dt == ttnn.bfloat16 else ttnn.typecast(g, dt)

    def _pair_init_bias_where(self, pf):
        """Sum of the five additive pair-init embeddings, on device. Each table
        lookup is a where-chain row select in fp32 (pure selection, no
        arithmetic, so the row comes through exactly), the five results add in
        the host's order in fp32, and one fp32->bf16 cast rounds at the end --
        bit-identical to the old host fp32 gather/sum + from_torch upload
        (IEEE fp32 adds, both casts round-to-nearest-even). Per chunk only the
        five (clen,Ns,1) index grids upload instead of a (clen,Ns,c_z) fp32
        gather+sum+upload. (ttnn.embedding is bf16-only and ttnn.matmul rounds
        fp32 inputs to bf16, hence the where-chain.)

        The index grid uploads already shaped (clen, Ns, 1) so the where-chain
        result comes out (clen, Ns, c_z) directly. The first version of this
        uploaded it flat and reshaped the (1, clen*Ns, c_z) result at the end,
        which splits a TILE tensor's row axis on Ns=249 -- not a multiple of 32.
        That tensor reads back through ttnn.to_torch bit-exact and computes
        WRONG as an operand of the ttnn.add below, so every host-side check
        passed while the fold's pair track was corrupted (`6c3f5ecaf`; the
        isolated shapes do not reproduce it, only a fold does --
        perf/wh-correctness/pairbias_wherechain_probe.py)."""
        dev = get_device()
        C = self.c_z
        clen, Ns = pf["role_pair_type"].shape
        b = None
        for tkey, ikey, n in (("same_parent_embedding.weight", "same_parent_residue", 2),
                              ("same_residue_twin_embedding.weight", "same_residue_twin", 2),
                              ("prev_bb_chain_embedding.weight", "prev_bb_chain", 2),
                              ("next_bb_chain_embedding.weight", "next_bb_chain", 2),
                              ("role_pair_type_embedding.weight", "role_pair_type", 8)):
            tab = self._emb_tt(tkey)
            idx = ttnn.from_torch(pf[ikey].reshape(clen, Ns, 1).to(torch.int32),
                                  layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.uint32)
            g = ttnn.reshape(ttnn.slice(tab, [n - 1, 0], [n, C]), (1, 1, C))
            for k in range(n - 2, -1, -1):
                rowk = ttnn.reshape(ttnn.slice(tab, [k, 0], [k + 1, C]), (1, 1, C))
                g = ttnn.where(ttnn.eq(idx, k), rowk, g)
            b = g if b is None else ttnn.add(b, g)
        return ttnn.typecast(b, getattr(self, "dtype", ttnn.bfloat16))

    def _attn_bias(self, pf):
        """Scalar-weighted mask sum + role-pair-type bias -> ttnn (clen, Ns).
        Assembled in fp32 on host so only one tensor crosses PCIe per chunk."""
        w = self._w
        rpt = pf["role_pair_type"]
        ab_h = w["attn_bias_role_pair_type"].index_select(0, rpt.reshape(-1)).reshape(rpt.shape).float()
        ab_h = (ab_h
                + pf["same_parent_residue"].float() * float(w["attn_bias_same_parent"])
                + pf["same_residue_twin"].float() * float(w["attn_bias_same_residue_twin"])
                + pf["prev_bb_chain"].float() * float(w["attn_bias_prev_bb_chain"])
                + pf["next_bb_chain"].float() * float(w["attn_bias_next_bb_chain"]))
        return self._up(ab_h)

    def _pair_project_full(self, z_chunk_dev, role, row_index):
        """delta[a,b] = W[role[a]*n+role[b]] @ z[a,b], full 49-projection mode.
        The z chunk arrives device-resident (bf16, row-major (clen*Ns, C)); the
        role-pair grouping is a device gather by the host-computed permutation,
        each group is one device matmul, then scattered back via a second
        device gather -- numerically identical to OpenDDE's per-(role_i,role_j)
        masked projection, reordered.

        Each group owns a tile-aligned run of the sorted rows, its count rounded up to
        `_group_rows(count)` (a multiple of 32 from a bounded set of widths), the padding
        rows gathering row 0 and never read back. Whole tiles let each group's output be
        written into one preallocated tensor by `page_copy` (a ttnn.concat of the ~49
        row-major group outputs hung Wormhole on the all-features job), and the bounded
        widths keep a matmul from compiling new kernels for every new protein (~37
        programs, ~6-10 s of a fold on WH, at the raw counts). A matmul row depends on
        its own row alone, so the values are unchanged."""
        clen = row_index.numel()
        Ns = role.shape[0]
        C = self.c_z
        row_role = role.index_select(0, row_index)
        role_i = row_role[:, None].expand(clen, Ns).reshape(-1)
        role_j = role[None, :].expand(clen, Ns).reshape(-1)
        pidx = role_i * self.n_roles + role_j

        uniq, starts, padded, gather, inv = _padded_group_order(pidx, _page_copy.TILE)
        P = int(padded.sum())

        dev = get_device()
        sorted_dev = ttnn.embedding(
            ttnn.from_torch(gather.reshape(1, -1).to(torch.int32),
                            layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, dtype=ttnn.uint32),
            z_chunk_dev, layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG)
        sorted_dev = ttnn.reshape(sorted_dev, (1, 1, P, C))

        sorted_delta = ttnn.empty((1, 1, P, C), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
        for g, off, c in zip(uniq.tolist(), starts.tolist(), padded.tolist()):
            out = self._lin(ttnn.slice(sorted_dev, [0, 0, off, 0], [1, 1, off + c, C]),
                            "pair_block_proj.%d.weight" % g)
            _page_copy.write_cols(sorted_delta, out, off)
            ttnn.deallocate(out)
        ttnn.deallocate(sorted_dev)
        sorted_delta = ttnn.to_layout(ttnn.reshape(sorted_delta, (P, C)), ttnn.ROW_MAJOR_LAYOUT)

        inv_idx = ttnn.from_torch(inv.reshape(1, -1).to(torch.int32),
                                  layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                                  dtype=ttnn.uint32)
        flat_delta = ttnn.embedding(inv_idx, sorted_delta, layout=ttnn.ROW_MAJOR_LAYOUT,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.to_layout(ttnn.reshape(flat_delta, (clen, Ns, C)), ttnn.TILE_LAYOUT)

    def __call__(self, ifd, s_inputs_res, s_res, z_res):
        parent = ifd["parent_residue_idx"].long()
        role = ifd["subtoken_role_id"].long()

        # --- single: gather parent rep (host) + role embedding, add on device ---
        s_inputs_struct = ttnn.add(
            self._up(s_inputs_res.index_select(0, parent).contiguous()),
            self._up(self._emb("single_input_role_embedding.weight", role)),
        )
        s_parent = self._up(s_res.index_select(0, parent).contiguous())
        mlp = self._ln(s_parent, "single_split_mlp.0.weight", "single_split_mlp.0.bias")
        mlp = self._lin(mlp, "single_split_mlp.1.weight")
        mlp = ttnn.silu(mlp)
        mlp = self._lin(mlp, "single_split_mlp.3.weight")
        s_struct = ttnn.add(ttnn.add(s_parent, mlp),
                            self._up(self._emb("single_role_embedding.weight", role)))

        # --- pair: chunked over rows (opendde_v1 pair_chunk_size) ---
        Ns = role.shape[0]
        chunk = min(self.pair_chunk_size or Ns, Ns)
        # z_res stays resident: upload once as bf16 and do both gathers on
        # device -- the (row_parent x parent) chunk gather below, and the
        # role-pair permutation inside _pair_project_full -- instead of a
        # (chunk,Ns,c_z) fp32 host gather + ~118 MB of per-chunk uploads.
        # Bit-exact: the gathers are pure movement and the fp32->bf16 cast is
        # elementwise, so it commutes with them.
        if isinstance(z_res, ttnn.Tensor):
            Nr = int(z_res.shape[-2])
            z_flat = ttnn.to_layout(ttnn.reshape(z_res, (Nr * Nr, self.c_z)),
                                    ttnn.ROW_MAJOR_LAYOUT)
        else:
            Nr = z_res.shape[0]
            z_flat = ttnn.from_torch(
                z_res.reshape(Nr * Nr, self.c_z), layout=ttnn.ROW_MAJOR_LAYOUT,
                device=get_device(), dtype=getattr(self, "dtype", ttnn.bfloat16))
        # Assemble z_struct on the host once it is large, and upload it as ONE allocation
        # after the row loop's transients are gone.
        #
        # This is placement, not footprint. Measured on the Galaxy at Ns=2113: the trunk hands
        # the seam a single 912.8 MiB/bank hole, and by the time this function returns the
        # largest hole is 208.7 MiB -- already the number the refiner is then refused at, before
        # it has allocated anything. The device concat asks for its [Ns,Ns,c_z] result while all
        # ceil(Ns/128) row chunks are still live beside it (~3.4 GB at Ns=2113), so the result
        # lands above them and its neighbours never coalesce. Accumulating on the host leaves at
        # most one chunk on device, so the upload takes the bottom of an intact hole and what
        # remains above it stays contiguous -- which is what the refiner's own pair tensor needs.
        #
        # Bit-exact: to_torch preserves the bf16 bytes, the concat is along the row axis so no
        # tile padding is crossed, and from_torch re-tilizes the same values. bf16 only, for the
        # reason _host_concat gives: a bf8 or fp32 round trip through torch bf16 would not be.
        pair_bytes = Ns * Ns * self.c_z * 2
        host_z = (z_flat.dtype == ttnn.bfloat16
                  and pair_bytes > concat_host_bytes())
        # Unchunk when the whole pair fits comfortably in DRAM (avoids the chunk loop and
        # _acc_concat copy on 32 GiB BH; keeps chunking on 12 GiB WH and larger complexes).
        if not host_z and z_flat.dtype == ttnn.bfloat16 and pair_bytes * 4 <= concat_host_bytes():
            chunk = Ns
        dram_peak("expander enter")
        z_chunks, ab_chunks = [], []
        for start in range(0, Ns, chunk):
            end = min(start + chunk, Ns)
            row_index = torch.arange(start, end)
            pf = self._pair_features_rows(ifd, role, parent, row_index)
            row_parent = parent.index_select(0, row_index)
            gidx = (row_parent[:, None] * Nr + parent[None, :]).reshape(1, -1).to(torch.int32)
            z_dev = ttnn.embedding(
                ttnn.from_torch(gidx, layout=ttnn.ROW_MAJOR_LAYOUT, device=get_device(),
                                dtype=ttnn.uint32),
                z_flat, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            z_dev = ttnn.reshape(z_dev, ((end - start) * Ns, self.c_z))
            z_tile = ttnn.to_layout(
                ttnn.reshape(z_dev, (end - start, Ns, self.c_z)), ttnn.TILE_LAYOUT)
            z_tile = ttnn.add(z_tile, self._pair_project_full(z_dev, role, row_index))
            z_tile = ttnn.add(z_tile, self._pair_init_bias(pf))
            if host_z:
                # Freed as soon as its bytes are on the host. Holding every chunk to the end of
                # the loop kept the whole z_struct on device beside its host copy, 7.1 GB at
                # Ns=3008 (1536 residues), and refused the last chunks' pair-init bias. The
                # freeing order inside this loop was measured value-neutral
                # (state/ttnn-retilize-zstruct-anomaly.md); what moves the fold is the tilize.
                # Offload ab_chunks too: keeping them on device while z_flat (1.8 GB at 1536) is
                # live pins them above z_flat's hole and splits the free DRAM z_struct needs.
                z_chunks.append(ttnn.to_torch(z_tile))
                ttnn.deallocate(z_tile)
                ab = self._attn_bias(pf)
                ab_chunks.append(ttnn.to_torch(ab))
                ttnn.deallocate(ab)
            else:
                z_chunks.append(z_tile)
                ab_chunks.append(self._attn_bias(pf))
        dram_peak("expander row loop done")
        ttnn.deallocate(z_flat)
        z_struct = _acc_concat(z_chunks, -3, host_z)
        dram_peak("expander z_struct assembled")
        attn_bias = _acc_concat(ab_chunks, 0, host_z)
        return s_inputs_struct, s_struct, z_struct, attn_bias


# ---------------------------------------------------------------------------
# Pipeline assembly + real-weight load.
#
# OpenDDE's compute graph = Protenix-v2's trunk/MSA/template/diffusion/confidence
# (byte-identical checkpoint key names, verified 2026-07-12 against protenix-v2.pt:
# 0 keys missing) + this module's novel StructuralTokenExpander + a 4-block
# structural-token refiner (a reused PairformerStack). So the real-weight "remap"
# is mostly a routing split; the shared subtree feeds the existing Protenix stack
# unchanged, the expander keys match 1:1 under a prefix strip, and the refiner
# reuses the Protenix pairformer-block remap.
# ---------------------------------------------------------------------------

OPENDDE_REPO = "aurekaresearch/OpenDDE"
# Alignment rows each recycling cycle reads (upstream config/data.py msa.msa_depth).
MSA_DEPTH = 1280

# Measured from opendde.pt (opendde_v1, 656M; config/model_base.py + weight shapes,
# 2026-07-12). NOTE these correct the earlier "dims match Protenix-v2 exactly" note:
# OpenDDE's pair channel is c_z=384 (not the tt-bio Protenix-v2 checkpoint's 256) and
# its triangle attention has 12 heads (not 8). c_s/c_s_inputs/MSA-depth do match.
OPENDDE_CONFIG = dict(
    c_s=384, c_z=384, c_s_inputs=449, n_roles=7, pair_chunk_size=128,
    pairformer_blocks=48, pairformer_tri_heads=12, pairformer_att_heads=16,
    msa_blocks=4,
    refiner_blocks=4, refiner_tri_heads=12, refiner_att_heads=8,
)


def opendde_config(state_dict):
    """The widths and head counts of an OpenDDE-family checkpoint, read off its weights.

    OPENDDE_CONFIG is what opendde.pt reads as. Wider checkpoints of the same graph change
    c_s, c_z and the head counts that follow from them; reading them here means a width the
    caller passes can never disagree with the weights it passes alongside."""
    sinit = state_dict["linear_no_bias_sinit.weight"]
    rb0 = "structural_token_refiner.blocks.0."
    return dict(
        OPENDDE_CONFIG,
        c_s=int(sinit.shape[0]), c_s_inputs=int(sinit.shape[1]),
        c_z=int(state_dict["layernorm_z_cycle.weight"].shape[0]),
        pairformer_tri_heads=int(state_dict["pairformer_stack.blocks.0.tri_att_start.linear.weight"].shape[0]),
        refiner_tri_heads=int(state_dict[rb0 + "tri_att_start.linear.weight"].shape[0]),
        refiner_att_heads=int(state_dict[rb0 + "attention_pair_bias.linear_nobias_z.weight"].shape[0]),
    )


def load_opendde_checkpoint(path=None, *, abag=False):
    """Load an OpenDDE checkpoint to a flat ``{name: tensor}`` state_dict (``module.``
    prefix stripped, untrusted weights read with ``weights_only=True``). ``path=None``
    fetches from HF ``aurekaresearch/OpenDDE`` (``opendde.pt`` general, or
    ``opendde_abag.pt`` for the antibody-antigen checkpoint when ``abag=True``)."""
    import torch
    if path is None:
        from tt_bio import weights
        path = weights.fetch("opendde-abag" if abag else "opendde")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    ck = ck.get("model", ck)
    return {k[len("module."):] if k.startswith("module.") else k: v for k, v in ck.items()}


def route_opendde_weights(state_dict):
    """Split an OpenDDE state_dict into the three subtrees the tt-bio assembly consumes,
    asserting full coverage (every checkpoint key is routed exactly once, no leftovers):

      - ``expander`` : ``structural_token_expander.*`` -> identity under the prefix strip
        (the names match ``StructuralTokenExpander``'s consumed keys 1:1).
      - ``refiner``  : ``structural_token_refiner.*`` -> N x ``remap_pairformer_block``
        (the reused Protenix-v2 pairformer-block remap; the refiner IS a PairformerStack).
      - ``constraint``: ``constraint_embedder.*`` (prefix stripped), empty on checkpoints
        without a constraint embedder.
      - ``design_condition_embedder.*`` is dropped: upstream builds it for training only, and
        inference never reads it.
      - ``shared``   : everything else -> the Protenix-v2-family graph, keys byte-identical
        to protenix-v2.pt, so it feeds the existing ``protenix.Protenix`` stack unchanged.

    Returns ``dict(expander=..., refiner=..., refiner_blocks=int, constraint=..., shared=...)``.
    """
    import re
    import tt_bio.protenix_weights as PW
    EP, RP, CP = "structural_token_expander.", "structural_token_refiner.", "constraint_embedder."
    TRAINING_ONLY = "design_condition_embedder."
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith(TRAINING_ONLY)}
    exp = {k[len(EP):]: v for k, v in state_dict.items() if k.startswith(EP)}
    ref_raw = {k: v for k, v in state_dict.items() if k.startswith(RP)}
    con = {k[len(CP):]: v for k, v in state_dict.items() if k.startswith(CP)}
    shared = {k: v for k, v in state_dict.items()
              if not k.startswith((EP, RP, CP))}
    assert len(exp) + len(ref_raw) + len(con) + len(shared) == len(state_dict), "routing dropped keys"

    nb = 1 + max(int(re.search(r"blocks\.(\d+)\.", k).group(1)) for k in ref_raw if "blocks." in k)
    refiner = {}
    for i in range(nb):
        pfx = f"{RP}blocks.{i}."
        blk = {k[len(pfx):]: v for k, v in ref_raw.items() if k.startswith(pfx)}
        for k, v in PW.remap_pairformer_block(blk).items():
            refiner[f"layers.{i}.{k}"] = v
    return dict(expander=exp, refiner=refiner, refiner_blocks=nb, constraint=con, shared=shared)


# --fast: the shared fast set (transition_ws included: OpenDDE fast grade PASS on Wormhole and Blackhole, 11-set)
# without dit_b8. Wormhole 11-set, 44 paired cold folds at 1000 MHz (spd-fastmode ddb/ddc, 2026-10-13): fast vs exact
# CA-lDDT -0.0248 [-0.0339, -0.0158], fast minus dit_b8 -0.0016 [-0.0035, +0.0005] (same-seed top pose 1.71 -> 0.79 A,
# A/A floor 1.34 A); dropping each other diffusion lever left the drop in place. dit_b8 buys ~2.5 s of a 255 s fold.
# trimul_b8in + trimul_t2w: Wormhole 11-set fast grade, fast vs fast+both, 44 paired folds (spd-gap-small gstk,
# 2026-10-13): PASS, same-seed top pose median 0.327 A against the 0.60 A bar (A/A floor 1.316 A), CA-lDDT
# +0.0016 [+0.0001, +0.0039]. OpenDDE WH fast 512 x 1 121.4 -> 106.1 s with ws_resid. Protenix-v2 and Boltz-2 fast
# read null (their c256 / c128 pair shapes miss both routes), so they stay off the shared set.
# Both modes take ws_chain (graded on Wormhole, see protenix.WS_CHAIN). Blackhole 11-set grades, shipped set vs
# + ws_chain (spd-gap-small gwchbh, 2026-10-15): fast PASS, top pose median 0.369 A vs the 1.277 A A/A floor (39
# paired folds); normal FAIL, DockQ worse with the CI excluding 0 ([-0.0286, -0.0012], 44 paired folds, docking 25 -> 24),
# so Blackhole normal runs without it (`BH_NORMAL_LEVERS`).
# Wormhole normal also takes the T2 tail (protenix.T2_TAIL). WH 11-set normal grade, shipped set vs + T2_TAIL
# (spd-integrate gpsn, 2026-10-17, 8 seeds, 85 paired folds): PASS, same-seed top pose median 0.000 A (A/A floor
# 1.201 A), CA-lDDT +0.0001 [-0.0003, +0.0006], DockQ -0.0022 [-0.0110, +0.0046], docking 50 -> 49 of 85. cdk2x2 512 x 1
# at 1000 MHz: 112.17 -> 108.46 s (-3.3 %); trimul_t2 itself declines c_z 384, t2cm and t2w carry the saving.
# Wormhole normal also takes ws_resid + ws_resid2: the transition adds z into its last hidden chunk's fp32 dest, so the
# residual add_ pass goes. WH 11-set normal grade, shipped set vs + both (spd-m-opendde rr2g, 2026-10-18, seeds 109-112,
# 44 paired folds): PASS, same-seed top pose median 0.183 A (A/A floor 1.320 A), CA-lDDT -0.0003 [-0.0007, +0.0001].
# cdk2x2 x 1 at 1000 MHz: normal 512 -0.56 s, 576 -1.59 s.
# Wormhole normal also takes trimul_bres (protenix.BRES_NORMAL), bit-exact: Galaxy chip, cdk2x2 x 1, 1000 MHz, paired
# warm folds (spd-m-opendde bnab, 2026-10-19), CIFs identical on and off, 512 -0.72 s (3 of 3 pairs), 576 -0.94 s.
# Both Wormhole modes take inproj_split: the trimul projects all its channel chunks in one split call instead of one
# call per chunk, so the pair tensor is read once. Bit-exact (same full-K contraction per output tile; CIFs identical
# on and off). Galaxy chip, cdk2x2 x 1, 1000 MHz, 2 paired warm folds (spd-m-opendde isp2, 2026-10-21): normal 256
# 42.9 -> 36.6 s, fast 256 35.6 -> 33.6 s; 288 is null (the lever does not reach its trimuls).
# Both Wormhole modes take trimul_t1_dram: below 352 tokens the trimul loop runs from L1 and T1 declined there; on the
# DRAM path T1 serves those folds too. Galaxy chip, cdk2x2 x 1, 1000 MHz, 2 paired warm folds (spd-m-opendde t1f,
# 2026-10-21): normal 256 35.2 -> 29.7 s, fast 256 -1.6 s (noisy). 256-token truth set, shipped set vs + the lever, seeds
# 101-104, 44 paired folds each (t1h): normal PASS, same-seed top pose median 0.572 A (A/A floor 1.907 A), CA-lDDT
# -0.0013 [-0.0032, +0.0001], docking 25 -> 24; fast PASS, top pose median 0.624 A (floor 2.240 A), CA-lDDT -0.0001
# [-0.0010, +0.0007], docking 26 -> 26. The 11-set (515-791 tokens) never reaches it.
# Normal runs the trunk's matmuls at HiFi3 (the family's trunk_hifi3), not HiFi2. trunk_hifi2 took 2.5 s off WH 608
# (spd-m-opendde th2p) but moved the confidence head: WH 11-set grade th2g ipTM -0.018 [-0.048, -0.002]. Once it went
# Blackhole-only (`hifi2_allowed`, 11-07) Blackhole normal was the one arm still running it, and there it put 9W3L seeds
# 42 and 2024 in a low-ipTM mode (ipTM 0.20 vs 0.79 at HiFi3, pTM 0.61 vs 0.75) and failed a graded subset
# (2026-11-13).
# Fast takes trunk_hifi2. It was dropped 10-22 because the 608 fast set
# hung 15 of 54 processes with it; the hang was bmm_res's transposed-a call at HiFi2, which fast now runs at HiFi3
# (bres_ta_hifi3). With both, 0 of 12 processes hung (cold + 6 warm each) and fast 608 read 111.7 s against 114.2 s for
# the set without them (Galaxy chips, 1000 MHz, spd-m-opendde bta, 2026-10-24). WH 11-set fast grade, shipped set vs +
# both, seeds 109-112, 44 paired folds (bgf): PASS, same-seed top pose median 0.363 A (A/A floor 1.493 A), CA-lDDT -0.0004
# [-0.0013, +0.0004], DockQ -0.0065 [-0.0172, +0.0008], docking 26 -> 26. Normal does not take bres_ta_hifi3: its grade
# (bgn, 36 paired folds) FAILed on DockQ -0.030 [-0.078, -0.001], one 9TH6 flip (0.859 -> 0.005).
# Wormhole normal runs the pair transition on bfp8 weights in one hidden chunk (transition_b8 + ws_b8_plain), as fast does:
# trunk_hifi2 showed the four-chunk HiFi3 schedule, not its fidelity, was the cost. Galaxy chip, 1000 MHz, separate-process
# ABBA, 2 warm folds per arm (spd-m-opendde tbp, 2026-10-21): normal 608 122.2 -> 115.7 s (-5.3 %), 288 32.2 -> 30.4 s
# (-5.7 %). WH 11-set normal grade, shipped set vs + both, seeds 109-112, 44 paired folds (tbg): PASS, same-seed top pose
# median 0.190 A (A/A floor 1.236 A), CA-lDDT -0.0003 [-0.0011, +0.0002], DockQ +0.0015 [-0.0023, +0.0057], iRMSD +0.058
# [-0.498, +0.662], docking 26 -> 26.
# Both Wormhole modes keep the diffusion-conditioned pair on the chip (pz_device: one device LN feeds the bf16 DiT and the
# atom z term, no host round trip) and run the bf16 AdaLN modulation and the DiT's gated residuals as one addcmul each
# (dit_mod16). Galaxy chip, separate-process, 3 on / 3 off warm folds, AICLK 1000 MHz (spd-m-opendde dsm / dsmf,
# 2026-10-22): normal 608 -2.05 s (-1.7 %), fast 608 119.67 -> 117.59 s (-1.7 %). WH 11-set grades, seeds 109-112, 44
# paired folds each (dsg): fast vs main 7c42f9778 PASS, same-seed top pose median 0.267 A (A/A floor 1.482 A), CA-lDDT
# +0.0012 [+0.0006, +0.0018], docking 26 -> 26; normal PASS, top pose median 0.248 A (floor 1.410 A), CA-lDDT +0.0016
# [+0.0003, +0.0037], DockQ +0.0138 [-0.0101, +0.0547], docking 26 -> 27. Blackhole is ungraded.
DIT_SEAM = frozenset({"pz_device", "dit_mod16"})
# Both Wormhole modes let padded triangle attention take a 10-tile q chunk at the k chunk the ranking already picks
# (triatt_q10): at 608 tokens q320 x k640 replaces q256 x k640, 23.46 -> 20.58 ms per call, torch.equal. Galaxy chip,
# 2 paired warm folds, AICLK 1000 MHz, CIFs identical (spd-m-opendde q10ab, 2026-10-22): normal 608 115.76 -> 112.51 s
# (-2.8 %), fast 608 115.72 -> 112.63 s (-2.7 %). Bit-exact, so no grade. Blackhole is unmeasured.
TRIATT_Q10 = frozenset({"triatt_q10"})
# Wormhole normal also takes triatt_k1, as fast does: since k1q the one-k pick is offered in both modes, and normal still
# chunked k at 320 (k64), 576 (k192) and 640 (k160). Per call at 1000 MHz, float64 rel_rms (spd-m-opendde k1op, 2026-10-22):
# 320 6.24 -> 4.09 ms (0.0289 -> 0.0265), 576 19.84 -> 17.21 ms (0.0275 -> 0.0266), 640 28.74 -> 22.71 ms (0.0279 ->
# 0.0269), so it is faster and closer to float64 at every size it reaches. Galaxy chip, 2 paired warm folds (k1n): normal
# 640 133.10 -> 126.80 s (-4.7 %), 576 111.85 -> 109.76 s. The 10-18 normal grade (512-token set, before k1q) FAILed on iRMSD.
# Graded on the shipped normal set (k1g, 11 complexes x 4 seeds, native size): PASS, same-seed top pose median 0.108 A
# (A/A floor 1.273 A), iRMSD -0.145 [-0.359, -0.005], DockQ +0.003 [+0.000, +0.007], docking 27 -> 27 of 44.
# Both chips take the two packer-thread levers, ws_psilu and T1_PSIG, bit-identical by construction. Wormhole, cdk2x2 512,
# separate-process A/B x5 on Galaxy chips at 1000 MHz (spd-m-opendde-2 wl2, 2026-11-06), CIFs identical on every pair:
# median of the four warm pairs -0.85 s normal (79.4 s), -0.69 s fast (73.6 s).
PACKER = frozenset({"ws_psilu"}) | T1_PSIG
# Wormhole normal takes apb_cat (the token attention's heads re-assembled by one concat). Galaxy chip at 1000 MHz, warm
# fold A/B (spd-integrate apbcat, 2026-11-12): l384 77.52 -> 75.87 s, l448 90.47 -> 88.70 s (-2 %). WH 11-set normal grade
# (gapb, 43 paired folds): PASS, same-seed top pose median 0.114 A (A/A floor 1.409 A), ipTM -0.0013, docking 24 -> 24.
# Not graded on Blackhole, so BH_NORMAL_LEVERS drops it; BH normal's dit_qkvf takes the same path anyway. On the c_z 512
# model (WH Galaxy chip, 1000 MHz, 2026-11-12): 256 tokens 50.75 -> 49.93 s, 512 tokens 143.54 -> 143.15 s, every sample
# 0.05-0.18 A CA from its same-seed counterpart (seed floor 0.23 A at 256, 0.44 A at 512).
WH_APB = frozenset({"apb_cat"})
# Wormhole fast: the triangle contraction writes x bfp8 into the one-pass move back (trimul_x8) and the T2 tail reads
# the moved x bfp8 (pair_x8t), as Protenix-v2 ships on Wormhole (protenix.X8_WH). Galaxy chip, cdk2x2 512, AICLK 1000 MHz,
# one process per arm, 2 x 2 warm folds on main a80c14e6e (spd-m-opendde-5 x2, 2026-11-19): fast 71.72 -> 70.37 s (-1.9 %).
# WH 11-set fast grade (g2, 44 paired folds): PASS, same-seed top pose median 0.223 A (A/A floor 1.511 A), CA-lDDT
# -0.0002 [-0.0006, +0.0001], ipTM +0.0133, docking 26 -> 26. Normal stays off: 75.94 vs 77.03 s (-1.4 %), but its g2
# grade (42 pairs) FAILs on ipTM -0.0078 [-0.0174, -0.0002] (top pose 0.328 A). Not graded on Blackhole.
WH_X8 = frozenset({"trimul_x8", "pair_x8t"})
# T1's output cap (was trimul_t1_3g, now `tenstorrent._t1_cap`'s DRAM share) is what this evidence read. At c_z 384 T1's a, b and g_out pass the 1 GiB cap at 682
# tokens, so from the 704 bucket up every trimul call declined to the channel loop (T1 served 0 of 1056). The cap now
# covers the pair to 1182 tokens, and T1 itself stops at 1088 on a 12 GiB chip (chunked pair above), so the lever
# reaches the 704-1088 buckets. .110 Galaxy chip, cdk2x2, 3 recycles, in-process on/off x2, AICLK median 1000 MHz in
# every fold (spd-bet-plancliff t1g, 2026-11-29), best warm fold off -> on: 704 101.6 -> 87.2 s, 768 139.3 -> 116.9 s,
# 896 174.4 -> 156.9 s, 1024 240.9 -> 218.1 s, 1088 294.1 -> 255.0 s; the trimul phase 1.6-1.9x. Same kernel that
# serves below 704. WH normal grade at the 704 and 800 buckets (spd-integrate gt13g, 2026-11-30, 5 complexes x 16
# seeds, 80 paired folds): PASS, DockQ +0.011 [-0.002, +0.033], ipTM +0.0055 [-0.0074, +0.0224], pLDDT +0.0001, top pose
# 0.409 A against a 1.374 A seed floor.
# Both chips store the fp32 diffusion's conditioned pair bf16 (dit_z16) and Wormhole reads the DiT's cached pair-bias
# masks bf16 (dit_mask16; Blackhole ignores it). At 1924 structural tokens (1024 residues) the fp32 pair, its LN and 24
# fp32 masks pushed trunk and DiT tensors to row blocks and the host. Float64 replay of the 7zj4 DiT (dit_narrow.py),
# rel |a_out error| at 80-120 A: shipping 1.88e-2, both 1.8e-2. c_z 512 model, same chip, 1000 MHz (
# 2026-11-12/13): WH 1024 warm 1288.7 -> 1187.5 s, top sample 0.17-0.29 A CA from base (floor 1.43 A); BH 512 warm
# 79.37 -> 79.23 s, 7zj4 top sample 0.29 A. WH 11-set normal grade (44 paired folds): every metric's shift inside its A/A
# floor (dockq -0.0020 vs 0.0142), top pose median 0.115 A, docking 25 -> 25.
PAIR16 = frozenset({"dit_z16", "dit_mask16"})
# Both chips take dit_qbox (Blackhole through BH_DIT): the DiT's fp32 attention as per-core (sample, head, q chunk)
# boxes. On Wormhole's 72 cores the cuboid split (`sdpa_generic.box_split`) puts 10 q-chunk units on the busiest core
# at 1024 tokens where the factored split left 16, and 5 where it left 8 at 512. Same Galaxy chip, 1000 MHz mean,
# coords identical on every seed: 512 warm 174.2/174.5 -> 168.3/168.3 s.
# Wormhole normal takes dit_qkvf and dit_rec_k, both coordinate-identical to the set before them on WH (.103 Galaxy, chip 0,
# 2026-11-21, AICLK median 1000 MHz, 4 folds an arm): DiT loop 256 -1.34 s (qkvf) and -3.61 s (rec_k), 512 -1.99 / -5.42 s,
# coords sha256 equal per arm (rec_check max_vs_shipped 0.0 at N 512/1024, bf16 and fp32). Blackhole already had both.
# OpenDDE-v2-WC stack S2 (GATED, Wormhole normal, graded as one stack): the rest of WH_DIT (below). dit_shoist (every DiT block's
# conditioning as three wide linears a step) moves the output; atom_mm16 and dit_mask_chain did not on the .103 probe.
# .103 Galaxy, AICLK median 1000 MHz, 4 folds an arm (2026-11-21): DiT loop 512 -3.52 s, 256 -1.66 s beyond dit_qkvf.
# Blackhole normal already carries all three through BH_DIT. Plus dit_kc, the fp32 DiT attention's full k chunk on
# Wormhole: -24.9 ms a 512 denoise step on the same probe, float64 error 1.00-1.01x today's in emulation (s2wh/kchunk_f64).
WH_S2 = frozenset({"dit_shoist", "atom_mm16", "dit_mask_chain", "dit_kc"})
# Wormhole normal fp32 DiT stack: dit_mmgate, dit_shoist_mm, dit_step_mm, dit_adaln_m5, dit_gres, dit_kv_res,
# dit_mask_mcast (all already in BH_NORMAL_LEVERS). Paired in-process A/B x4 on cdk2x2 512, main 1b485f9ae, .110 chip 12,
# AICLK 1000 MHz (spd-m-opendde-7 wh_n_ab2/dit, 2026-12-07): warm1-3 median -2.468 s (-3.09%, reps -2.468/-2.335/-2.472 s,
# 79.85 -> 77.38 s), pLDDT 0.758214 -> 0.758215. WH 11-set normal grade (44 paired folds, seeds 101-104, 2026-12-08): PASS,
# top-pose median 0.146 A (bar 0.60 A, A/A floor 1.384 A), DockQ -0.0003 [-0.0029, +0.0021], CA-lDDT +0.0016 [+0.0011, +0.0022],
# pLDDT +0.0000, ipTM -0.0001, docking 25/44 -> 25/44.
WH_DIT_N = frozenset({"dit_mmgate", "dit_shoist_mm", "dit_step_mm", "dit_adaln_m5", "dit_gres", "dit_kv_res",
                      "dit_mask_mcast"})
# Wormhole normal x8 + APB stack: trimul_x8, pair_x8t, trimul_t1g8, apb_sdpa, apb_qkvf (no trimul_t2_psig). Paired
# in-process A/B x4 on cdk2x2 512, main c7c513ef1f (with WH_DIT_N), .108 chip 13, AICLK 1000 MHz (spd-m-opendde-7
# wh_n_ab4/x8_apb_nopsig, 2026-12-08): median -2.298 s (-3.00%, reps -2.192/-2.177/-2.403/-2.421 s, 76.458 -> 74.184 s),
# 100% deterministic across all 4 reps, pLDDT 0.758215 -> 0.758154. WH 11-set normal grade (44 paired folds, seeds
# 101-104, 2026-12-08): PASS, top-pose median 0.193 A (bar 0.60 A, A/A floor 1.154 A), DockQ +0.0057 [-0.0048, +0.0221],
# CA-lDDT +0.0004 [-0.0002, +0.0013], pLDDT +0.0003, ipTM +0.0072, docking 25/44 -> 26/44.
WH_X8_N = WH_X8 | {"trimul_t1g8", "apb_sdpa", "apb_qkvf"}
# Wormhole normal fused triangle attention SDPA+tail (<=512) + T2 packer sigmoid (graded PASS on WH 11-set, 44 paired
# folds, 2026-12-10: top-pose median 0.185 A vs 0.60 A bar / 1.670 A A/A floor, DockQ -0.0043 [-0.0221, +0.0077],
# CA-lDDT -0.0004 [-0.0013, +0.0002], pLDDT -0.0005, ipTM -0.0043 [-0.0105, +0.0002]).
WH_PVD_N = frozenset({"triatt_sdpa_tail", "trimul_t2_psig"})
NORMAL_LEVERS = (_FAMILY_NORMAL | PAIR16 | WS_CHAIN | T2_TAIL | TRIATT_LN | BRES_NORMAL | DIT_SEAM | TRIATT_Q10 | TRIATT_K1 | PACKER
                 | {"ws_resid", "ws_resid2", "trimul_t1w8", "dit_bpad", "inproj_split", "trimul_t1_dram",
                    "transition_b8", "ws_b8_plain", "trimul_t1_c512", "dit_qbox", "dit_qkvf",
                    "dit_rec_k"} | WH_APB | WH_S2 | WH_DIT_N | WH_X8_N | WH_PVD_N)
# Blackhole normal takes the Wormhole normal set without ws_chain (still graded FAIL on BH, above), plus the BH trimul
# route (trimul_bres_bh), ws_psilu and T1_PSIG. p150a, cdk2x2 512, one process per arm, 1 cold + 3 warm
# folds, AICLK 1331-1350 MHz sampled during the folds (spd-m-opendde-2 l1, 2026-11-04): 52.09 -> 40.26 s (-22.7 %).
# BH 11-set normal grade vs TT_BIO_LEVERS=none, seed 101 + 3 warm, 44 paired folds (spd-m-opendde-2, 2026-11-05):
# PASS, same-seed top pose median 0.465 A (bar 0.60 A, A/A floor 1.241 A), CA-lDDT +0.0041 [+0.0017, +0.0068], DockQ
# +0.025 [-0.003, +0.069], pLDDT -0.0003 [-0.0016, +0.0011], docking 24 -> 26 of 44.
# Blackhole takes Mol-1's graded BH diffusion levers (BH_DIT, protenix.MOL1_DIT_BH plus the DiT and atom routes) and its
# trunk routes (BH_TRUNK). p150a, cdk2x2 512, one process per arm, 1 cold + 3 warm, AICLK 1343-1350 MHz (spd-m-opendde-2
# lad3, 2026-11-05): normal 40.55 -> 39.04 s (BH_DIT) and 39.57 s (BH_TRUNK); fast 36.92 -> 35.67 s and 35.44 s.
# Both stacked (lad4, same window, 1343-1350 MHz): normal 40.45 -> 38.40 s, fast 36.38 -> 34.64 s. Graded vs
# TT_BIO_LEVERS=none on the BH 11-set, seed 101 + 3 warm, 44 paired folds: normal PASS, same-seed top pose median 0.341 A
# (bar 0.60 A, A/A floor 1.241 A), CA-lDDT +0.0051 [+0.0031, +0.0073], pLDDT -0.0006 [-0.0020, +0.0007], docking 24 -> 25
# of 44; fast PASS, top pose 0.934 A, pLDDT -0.0136 [-0.0207, -0.0067] (tolerance 0.03), docking 24 -> 26 of 44.
# Wormhole fast takes the part of BH_DIT that is a DiT route (WH_DIT). .110 Galaxy, cdk2x2 512, paired A/B x5 at
# SHARE=8, AICLK median 1000 MHz every fold (spd-m-opendde-2 wl2, 2026-11-06): fast -2.01 s median of the warm pairs
# (-2.06, -1.68, -1.97, -2.04). WH 11-set fast grade vs the shipped WH fast set, seed 101 + 3 warm, 44 paired folds
# (gdf, 2026-11-07): PASS, same-seed top pose median 0.358 A (A/A floor 1.483 A), CA-lDDT +0.0019 [+0.0008, +0.0029],
# pLDDT -0.0000, DockQ +0.0005, docking 26 -> 26 of 44. Normal with adaln_mod and atom_l1 read -0.14 s, inside noise.
WH_DIT = frozenset({"dit_shoist", "atom_mm16", "dit_qbox", "dit_mask_chain", "dit_qkvf"})
# Blackhole runs the fp32 DiT's recentre as one program (dit_rec_k): bit-identical to the six-op composition (rec_check
# max_vs_shipped 0 at 512 and 1024 tokens, bf16 and fp32 qkv; OpenDDE v2 512 fold coords sha256 equal on 3 of 3 seeds) and
# 13.1 ms off a 108.5 ms denoise step at 1350 MHz, -2.6 s a 512 fold (qb2 p300c c2, 2026-11-18, opendde-v2-wc-diffusion).
# dit_q128: dit_qbox's attention in 128-row q chunks where that leaves the busiest core fewer rows (512 padded tokens:
# 384 against 512), outputs equal; qbox boxes at q 128 read 0.285 ms a call against 0.308-0.319 at q 256, 1350 MHz
# (qb2 p300c c2, 2026-11-21, opendde-v2-wc-apb sdpa_probe and the 11-20 census).
BH_DIT = WH_DIT | {"adaln_mod", "edm_device", "atom_l1", "dit_rec_k", "dit_q128"}
BH_TRUNK = frozenset({"trimul_t1split", "ws_l1dest"})
# triatt_ln_b8 stays fast-only on Blackhole: ~-0.8 s on this set (arms6), but the BH 11-set normal grade vs
# TT_BIO_LEVERS=none (glg, 44 paired folds, 2026-11-06) FAILs, pLDDT -0.0070 [-0.0130, -0.0013] and top pose 0.634 A.
# Both chips take trimul_t1_c512 (NORMAL_LEVERS): it fuses both trimul halves at a c_z 512 pair and is a no-op at
# narrower ones. Graded on a c_z 512 model, same sha +/- the lever (2026-11-11). BH p150a, 5 warm
# folds per size, AICLK 1268-1343 MHz: 256 tokens 43.8 -> 30.1 s, same-seed RMSD 0.137 A vs a 0.399 A seed floor;
# 512 tokens 89.3 -> 74.0 s, 0.141 A vs 0.988 A. WH Galaxy chip, 2 warm folds per size at 1000 MHz: 256 tokens
# 64.5 -> 51.4 s, 0.141 A vs 0.362 A; 512 tokens 193.8 -> 147.8 s, 0.186 A vs 0.877 A. lDDT >= 0.997 everywhere.
# Blackhole normal also drops PAIR16. It buys BH nothing at 512 and costs bond precision at fixed conditioning: on 7zj4
# (shipping 35b6df357 +/- dit_z16, same trunk, 10 paired seeds x 5 samples, qb2 p150a, 2026-11-14) the 40-60 A
# inter-bond rms reads 0.024 A without it and 0.026 A with it, worse at all 10 seeds; the 80-120 A rim 0.042 vs 0.043 A.
# TRIMUL_HIFI2: the triangle multiplication's T1 kernel (a/b projections and gates) and its bmm_res einsum at HiFi2,
# the tail's output projection kept at the trunk's HiFi3. Blackhole only: a HiFi2 fp32-dest bmm_res hangs Wormhole
# (`tenstorrent.hifi2_allowed`). In no set. Emulated on the PairformerBlock 24 golden against float64 it reads block z
# error 1.03x today's map; the whole pair stack at HiFi2 (trunk_hifi2) read 1.36x and failed the BH grade on 9W3L.
TRIMUL_HIFI2 = frozenset({"trimul_gin_hifi2", "trimul_bres_hifi2"})
# TRIMUL_HIFI2T: TRIMUL_HIFI2 plus the tail's p GEMM at HiFi2 (trimul_tail_hifi2 at the c_z 512 key), so every
# matmul of the triangle multiplication's fused kernels runs HiFi2. Blackhole only, in no set (GATED, stack grade).
TRIMUL_HIFI2T = TRIMUL_HIFI2 | {"trimul_tail_hifi2"}
# OpenDDE-v2-WC stack S3 (GATED, Blackhole normal only, graded as one stack): the DiT's bf16-operand linears at HiFi2,
# dit_step_mm's BH blocks, the tri-att tail priced against free L1, tri-att SDPA in head groups at the 1024 refiner,
# the c_z 512 transition as one hidden-split program. Fold A/Bs on qb2 p300c (state/opendde-v2/WC/LEDGER.md).
BH_S3 = frozenset({"dit_hifi2", "dit_step_mm", "triatt_tail_free", "triatt_head_groups", "ws_hsplit"})
# Stack S5 (GATED, Blackhole normal only): S3 on top of trimul_t1_3g, plus small_mm (the atom k1 linears, the
# pair-bias projection and the OPM output on measured minimal_matmul blocks).
BH_S5 = BH_S3 | {"small_mm"}
# Stack S6 candidate (GATED, Blackhole normal only, graded as one stack): S5 plus the conditioned pair kept on the chip
# row-blocked (pz_rows_dev), the DiT gate on the fused q|k|v projection (apb_qkvg), the fp32 atom AdaLN as one program
# (atom_adaln32). dit_q128 rides BH_DIT (outputs equal). atom_ws is out: 1.51x today's error vs float64 (rule 1.1x).
BH_S6 = BH_S5 | {"pz_rows_dev", "apb_qkvg", "atom_adaln32"}
# Stack S7 candidate (GATED, Blackhole normal only, graded as one stack): S6 plus the hoisted DiT conditioning linears
# on minimal_matmul (dit_shoist_mm, closer to float64 than ttnn.linear) and the DiT gated residual in the matmul
# epilogue (dit_gres, same-seed CA 0.03-0.06 A).
BH_S7 = BH_S6 | {"dit_shoist_mm", "dit_gres"}
# The atom transformer in its key frame (bit-identical by construction: masked keys, dropped queries; opendde-v2-wc-atomtx).
BH_ATOM = frozenset({"atom_frame"})
# Stack S8 candidate (GATED, Blackhole normal only, graded as one stack): S7 plus the atom transition as one program
# with a2 rounded before the gate (atom_ws, f64 rel_rms 3.124e-3 vs 3.131e-3 today at F 1888), the atom K and V as one
# linear read by the frame SDPA (atom_kvcat, 1.69e-3 vs 1.82e-3), the hsplit LN row means as a 1/K matmul
# (ws_hsplit_mmred, 0.949x today's error vs float64) and triatt_tail_zt: the starting tri-att tail writes z^T for the
# ending block, which skips its pair_transpose (>= 512 rows; a copy of the same values, torch.equal at every N).
BH_S8 = BH_S7 | {"atom_ws", "atom_kvcat", "ws_hsplit_mmred", "triatt_tail_zt"}
# Stack S8' (GATED, Blackhole normal only): S8 plus the DiT transition hidden silu(x a1) * (x a2) as one mm_gate program
# (dit_mmgate; unit qb2 c1: 512 rows 0.207 -> 0.150 ms a call, rel_rms vs float64 0.97-1.00x today's).
BH_S8P = BH_S8 | {"dit_mmgate"}
# Stack S9 (GATED, Blackhole normal only): S8' plus the atom transition's gated residual inside the atom_ws program
# (atom_gres; float64 unit test_atom_gres_against_float64, rel_rms 1.00x today's).
BH_S9 = BH_S8P | {"atom_gres"}
# Bit-identical, 256 tokens only: trimul_t1_il4 moves T1 rows between cores (balance_split's 10 % rule fires it at 256,
# not at 512+; module A/B on qb2 p300c, 1350 MHz: 3.63 -> 3.13 ms a call, torch.equal at 256/512/1024) and
# trimul_t2_wmc multicasts the T2 weights (1.30 -> 1.08 ms a call, torch.equal; gated off above 256 where it loses).
# Together, fold ABBA at 256 (qb2 c0): trunk 12.35 -> 11.99 s, coords sha256 equal per seed at 256 and 512.
# ws_hsplit_wmc (bit-identical, every size): one hsplit call 3.51 -> 3.32 ms at 256, 11.81 -> 11.68 at 512.
# triatt_tail_wmc (bit-identical, 256 tokens only): gated_out_proj 1.27 -> 1.13 ms (plain), 2.53 -> 2.28 ms (z^T form)
# a call at 256, torch.equal at 256/512/1024; neutral at 512 and 2.6 % slower at 1024, so TAIL_WMC_MAX_ROWS stops it.
# triatt_tail_t_pipe (bit-identical, every size): the z^T ending tail's shuffle moves to the reader RISC, z/shuffle rings
# deepen; 2.26 -> 1.61 ms a call at 256, 5.82 -> 5.36 at 512, 20.4 -> 19.2 at 1024, torch.equal (triatt_qkv.py).
# dit_mask_mcast (bit-identical, n >= 512): contiguous sample-span strip packing + 1-hop mask multicast in DiT SDPA;
# fold ABBA BH 512 (qb2 c1, 1168-1175 MHz) -0.40 s/fold, coords sha256 equal per seed; module -4.7..-5.8 s/fold at 1024.
# S15, one stack, one fold grade. triatt_pack_grid is bit-identical (torch.equal 256/512/1024); the rest move the
# digest: triatt_stream (serves from 512 tokens up), trimul_t1_big (1024), triatt_tail_pg, dit_mask_bf16 + dit_adaln_m5.
BH_S15 = frozenset({"triatt_pack_grid", "triatt_stream", "trimul_t1_big", "triatt_tail_pg", "dit_mask_bf16",
                    "dit_adaln_m5"})
# S15b, bit-identical levers on top of S15 (fold coords sha256 equal per seed, so the S15 grade carries them).
# dit_kv_res: the token DiT SDPA keeps a head's K and V in L1 over a core's q chunks, -0.34 s a fold at 512.
BH_S15B = frozenset({"dit_kv_res"})
# S16, graded as one stack on top of S15b. dit_lean moves the digest (CA RMSD 0.075 A median, 0.139 max at 512 against
# the 0.60 A bar): the token DiT's DRAM-bound projections on blocks that re-read less, -1.65 s a fold at 512 (one ABBA,
# 1206-1218 MHz). Its block wins over dit_gres_n3's at every site, so that lever stays off.
# triatt_sdpa_tail moves the digest too (CA RMSD 0.09 A median, 1.04 max at 512, seed floor 1.84): triangle attention's
# SDPA, gated out-projection and residual add in one program up to 512 tokens, -1.44 s a fold at 512 (ABBA,
# 1200-1206 MHz). Above 512 the S15 site (pack grid + streaming SDPA) serves unchanged.
BH_S16 = frozenset({"dit_lean", "triatt_sdpa_tail"})
# Blackhole normal x8 + TRIMUL_HIFI2 + APB stack: trimul_x8, pair_x8t, trimul_t1g8, trimul_gin_hifi2,
# trimul_bres_hifi2, apb_sdpa, apb_qkvf (no trimul_t2_psig, which is non-deterministic on BH). Paired in-process A/B x4
# on cdk2x2 512, main 996af1d97, qb1 p150a card 2, AICLK 1350 MHz median (1337-1350, spd-m-opendde-7 bh_n_ab4/x8_h2_apb,
# 2026-12-08): median -1.478 s (-4.04%, reps -1.574/-1.382/-1.341/-1.932 s, 36.57 -> 35.06 s), 100% deterministic across
# all 4 reps, pLDDT 0.803776 -> 0.804543. BH 11-set normal grade (44 paired folds, seeds 101-104, 2026-12-08): PASS,
# top-pose median 0.175 A (bar 0.60 A, A/A floor 1.305 A), DockQ +0.0012 [-0.0035, +0.0061], CA-lDDT +0.0003
# [+0.0001, +0.0005], pLDDT -0.0002, ipTM -0.0015, docking 25/44 -> 25/44.
BH_X8_N = WH_X8 | {"trimul_t1g8", "apb_sdpa", "apb_qkvf"} | TRIMUL_HIFI2
# Blackhole normal and --fast arm trimul_t1_wstream (single-launch weight-streaming T1 via multicast).
# In-lane ABBA on .33 galaxy-blackhole (160 W, 16t/lane, bxf-t1next, 2026-12-20), 100% bit-identical across all 4 seeds:
#   opendde-v2 normal, 9TH6_512 (samples=1, 1331-1350 MHz): 41.2944 -> 40.2866 s (1.0250x, -1.008 s, reach 1056/fold)
#   opendde-v2 normal, 28VJ_512 (samples=1, 1262-1337 MHz): 42.8141 -> 41.6248 s (1.0286x, -1.189 s)
#   opendde-v2 --fast, 9TH6_512 (samples=5, 1331-1350 MHz): 48.5378 -> 47.5963 s (1.0198x, -0.942 s, reach 1088/fold)
# Blackhole normal BXF-DDEV2-2X stack (nt2): fused OPM prologue+chunked core, bfp8 near-rounded IL16 T1
# with fused gate + 4-warp gather, direct relp_gather, and 96-core multicast gated residual (`dit_gres_96`).
# S512 normal grade vs base (44/44 paired folds, report_norm_s512_nt2.md): PASS (dockq +0.0161, iptm +0.0022,
# docking 30/44 -> 31/44, pose med 0.377 A vs 1.558 A floor, 0/11 over A/A floor).
# Omitted: `trimul_tail_hifi2` (v3 S512 FAIL iptm -0.0106, driven by 9W8A_512 s103), `dit_z16` (failed
# inter-bond RMS on 7zj4), `dit_lp_w8` (S512 9LLG_512 TM drop; bf16 DiT --fast lddt_ca -0.021..-0.026),
# and `ws_lut2` (0.021 s on cfcb_512, hurt 9W89_512 s103 dockq 0.104 -> 0.007).
BH_NORMAL_BXF2X = frozenset({
    "opm_prologue", "opm_fused_chunked",
    "trimul_t1b8", "trimul_t1b8_near", "trimul_t1b8_il16",
    "trimul_t1_fgate", "trimul_t1_gwrp4",
    "relp_gather", "dit_gres_96",
})
BH_NORMAL_LEVERS = ((NORMAL_LEVERS - WS_CHAIN - WH_APB - PAIR16 - {"dit_kc"} - WH_PVD_N)
                    | {"trimul_bres_bh", "trimul_t1_il4", "trimul_t1_wstream", "trimul_t2_wmc", "ws_hsplit_wmc",
                       "triatt_tail_wmc", "triatt_tail_t_pipe", "dit_mask_mcast"}
                    | BH_S15 | BH_S15B | BH_S16
                    | BH_DIT | BH_TRUNK | BH_S9 | BH_ATOM | BH_X8_N | BH_NORMAL_BXF2X)
FAST_LEVERS = (_T.FAST_LEVERS - {"dit_b8"}) | {"trimul_b8in", "trimul_t2w"} | WS_CHAIN
# Wormhole fast also runs T1 on OpenDDE's c_z 384 pair (trimul_t1_c384). WH 11-set fast grade, FAST_LEVERS vs +
# trimul_t1_c384 (spd-integrate gpsf, 2026-10-17, 44 paired folds): PASS, CA-lDDT -0.0005 [-0.0016, +0.0002], pLDDT
# -0.0002, docking 25 -> 24 of 44. cdk2x2 512 x 1 at 1000 MHz: 104.16 -> 101.52 s (-2.5 %). Blackhole is ungraded.
# Wormhole fast takes DIT_SEAM too (above), and WH_T1_3G as normal does. Same chip and protocol under --fast
# (spd-bet-plancliff t1gf, 2026-11-30, AICLK median 1000 MHz in every fold), best warm fold off -> on:
# 768 107.6 -> 90.9 s, 1088 273.4 -> 234.0 s; pLDDT +0.005 and +0.001. Not graded above 704, as normal.
# Wormhole fast bf16 DiT + APB/T2 stack: apb_sdpa, apb_qkvf, trimul_t2_psig, dit_fc123g, dit_mask8, dit_shoist_mm,
# dit_step_mm, edm_device (adaln_at, dit_shard, dit_kl1 are already in FAST_LEVERS). Paired in-process A/B x4 on
# cdk2x2 512, main 1b485f9ae, .111 chip 14, AICLK 1000 MHz (spd-m-opendde-7 wh_f_ab2/all, 2026-12-07): warm1-3 median
# -2.166 s (-3.08%, reps -1.893/-2.299/-2.166 s, 70.32 -> 68.16 s), pLDDT 0.740747 -> 0.740875. WH 11-set fast grade
# (44 paired folds, seeds 101-104, 2026-12-08): PASS, top-pose median 0.311 A (bar 0.60 A, A/A floor 1.164 A), DockQ
# +0.0061 [-0.0090, +0.0258], CA-lDDT +0.0000 [-0.0007, +0.0012], pLDDT +0.0001, ipTM -0.0007, docking 25/44 -> 26/44.
WH_FAST_S2 = frozenset({"apb_sdpa", "apb_qkvf", "trimul_t2_psig", "dit_fc123g", "dit_mask8", "dit_shoist_mm",
                        "dit_step_mm", "edm_device"})
# Wormhole fast fused triangle attention SDPA+tail (<=512) + T1 bfp8 gated output (graded PASS on WH 11-set, 44 paired
# folds, 2026-12-10: top-pose median 0.386 A vs 0.60 A bar / 1.659 A A/A floor, DockQ -0.0005 [-0.0064, +0.0061],
# CA-lDDT +0.0001 [-0.0004, +0.0007], pLDDT +0.0001, ipTM +0.0047, docking 26/44 -> 26/44).
WH_PVD_F = frozenset({"triatt_sdpa_tail", "trimul_t1g8"})
# Wormhole fast g11 pack (44 levers ported from Blackhole 2.5x OpenDDE v2 to Wormhole 8x8/7x8 grids, graded PASS
# on both S11 and S512, 44/44 paired folds each, 0 failed/non-finite, UF-EV-A5-GWH02, state/whx/MOL1-DDEV2.md):
# - S11: top-pose median 0.812 A (A/A 1.229 A, most-repro 5/11 0.436 A vs 0.6 A), docking 28/44 vs 28/44,
#   DockQ -0.0110 [-0.0269, +0.0026], CA-lDDT -0.0041 [-0.0062, -0.0022], pLDDT -0.0002.
# - S512: top-pose median 1.224 A (A/A 1.773 A), docking 28/44 vs 30/44,
#   DockQ -0.0393 [-0.1173, +0.0040], CA-lDDT -0.0061 [-0.0111, -0.0024], pLDDT -0.0019.
# 9TH6_512 --fast (AICLK med 1000 MHz, s=5): 153.26 -> 111.74 s (1.37x vs origin/main --fast).
WH_FAST_G11 = frozenset({
    "atom_gres", "atom_kvcat", "atom_ws",
    "dit_act_l1", "dit_act_l1_tok", "dit_adaln_m5", "dit_bias8",
    "dit_cond_l1", "dit_cond_l1_b1", "dit_cond_sh8", "dit_ew_f32",
    "dit_fc12g_b2a_64", "dit_gres", "dit_gres_64", "dit_hifi2",
    "dit_lean", "dit_mask_mcast", "dit_mmgate", "dit_qkvf_h2",
    "dit_qkvg_64", "dit_sdpa_rd", "dit_sig_bf16", "dit_sig_cons", "dit_w8",
    "opm_fused_chunked", "opm_prologue", "relp_gather", "small_mm",
    "triatt_pack_grid", "triatt_stream", "triatt_tail_t_pipe", "triatt_tail_wh_noc",
    "trimul_bres_hifi2", "trimul_bres_wh_dram", "trimul_gin_hifi2",
    "trimul_t1_big", "trimul_t1_c256", "trimul_t1_il4", "trimul_t1_or", "trimul_t2_wmc",
    "ws_l1dest", "ws_ln_resid", "ws_ln_t1l1",
})
# Wormhole fast Wave 2 pack (whx-ddev2-mol1-w2, 19 levers + _OPENDDE_WH_FAST_KNOBS, DD_DIT_HIFI=1, graded PASS on
# S11 and S512, 44/44 paired folds each, 0 failed/non-finite, AICLK med 1000.0 MHz, state/whx/DDEV2-MOL1-W2.md):
# - S512: warm med 107.31 -> 95.23 s (9TH6_512 94.79 s, 1.609x/1.617x vs pre-WHX fast 153.26 s),
#   DockQ -0.0023, CA-lDDT +0.0011, TM +0.0006, pLDDT -0.0002, ipTM -0.0152, docking 31/44 -> 31/44.
# - S11: warm med 181.77 -> 170.17 s, DockQ -0.0010, CA-lDDT -0.0000, TM +0.0014, pLDDT +0.0003, ipTM +0.0028.
WH_FAST_W2 = frozenset({
    "atom_dit_fuse", "dit_fc12g_fpu", "dit_qkvg_sig",
    "t2_ln_fold_gb", "t2_retile_batch", "t2_sbw4", "t2_sig_lut2", "t2_wh_h3_m4",
    "triatt_ln_w8", "triatt_tail_pg", "triatt_tail_wh_gpt", "triatt_tail_zt",
    "trimul_t1_fgate", "trimul_t1_gwrp4", "trimul_t1_wpair", "trimul_t1_wstream",
    "trimul_t2_w8", "trimul_t2pk", "ws_lut2",
})
_OPENDDE_WH_FAST_T1_NB = {
    (4, 8, 4): 8, (8, 16, 8): 8, (10, 20, 10): 8,
    (12, 16, 12): 8, (14, 28, 14): 8, (16, 32, 16): 8,
}
_OPENDDE_WH_FAST_KNOBS = (
    ("triatt_ln", "LN_MMRED_FAST", True),
    ("triatt_ln", "MV_CACHE", True),
    ("triatt_ln", "BBLK", 4),
    ("triatt_ln", "FINE_SPLIT", {"wormhole": True, "blackhole": True}),
    ("triatt_sdpa_tail", "GATE_LUT2", True),
    ("triatt_sdpa_tail", "WO_B8", True),
    ("triatt_sdpa_tail", "READ_PACE", 8),
    ("triatt_sdpa_tail", "WH_KV_TRID", True),
    ("triatt_sdpa_tail", "WH_READ_PACE", 4),
    ("triatt_sdpa_tail", "WH_H2", True),
    ("triatt_sdpa", "_STREAMING", 1),
    ("triatt_sdpa", "_FAST_READ", 1),
    ("trimul_tail", "T2_STAGE_DBL", True),
    ("trimul_tail", "T2_RD_GZ", 1),
    ("trimul_tail", "T2_PSIG_FIRST", True),
    ("trimul_tail", "T2_WOVERLAP", True),
    ("trimul_tail", "T2_WMC_512", True),
    ("trimul_tail", "T2_MV_CACHE", True),
    ("trimul_tail", "T2_XPACE", 4),
    ("trimul_tail", "T2_GPACE", 4),
    ("trimul_tail", "T2_WPACE", 4),
    ("trimul_tail", "T2_DROP_VAR", 1),
    ("trimul_tail", "T2_LN_FAST", True),
    ("trimul_tail", "T2_RETILE_BATCH", 0),
    ("trimul_tail", "T2_LN_BATCH", True),
    ("trimul_tail", "T2_LN_FUSED", 1),
    ("trimul_tail", "T2_MR_ALIAS", 1),
    ("trimul_tail", "T2_RT_ALIAS", 1),
    ("trimul_tail", "T2_XC_P_ALIAS", 1),
    ("trimul_tail", "T2_Z_SINGLE", 1),
    ("trimul_tail", "T1_ZPRE", 4),
    ("trimul_tail", "T1_FGD", 4),
    ("trimul_tail", "T1_GOUT_FL", 3),
    ("trimul_tail", "T1_PSIG_NOSTALL", True),
    ("trimul_tail", "T1_WFL", 1),
    ("trimul_tail", "T1_LN_FUSED", 3),
    ("trimul_tail", "T1_LN_BLK", 4),
    ("trimul_tail", "T1_ZPIPE", 2),
    ("trimul_tail", "T1_WPAIR_OP", 1),
    ("trimul_tail", "T1_GATH_WR", 8),
    ("pair_swiglu_ws", "WH_PSILU_NOSTALL", True),
    ("pair_swiglu_ws", "WH_STAGGER", True),
    ("pair_swiglu_ws", "WH_MERGE_RD", True),
    ("pair_swiglu_ws", "WH_RD_PACE", 2),
    ("pair_swiglu_ws", "WS_LN_FAST", True),
    ("pair_swiglu_ws", "WS_LN_BLK", 4),
    ("bmm_res", "W_TRID", True),
    ("bmm_res", "WH_AMC512", True),
    ("bmm_res", "WH_AMC_ALL", True),
    ("dit_mcast", "QKVG_M_BLK", 5),
    ("protenix", "_DIT_FC12G_LOFI", False),
    ("protenix", "_DIT_FC12G_W8_WH", False),
    ("protenix", "_DIT_SHOIST_GX", 12),
    ("protenix", "_DIT_SHOIST_LOFI", False),
    ("protenix", "_DIT_SHOIST_SBW", 4),
    ("protenix", "_ATOM_LIN_HIFI2", False),
    ("protenix", "_ATOM_DIT_B8", False),
    ("tenstorrent", "_ADALN_FSIG", False),
    ("tenstorrent", "_ADALN_G1_FAST", True),
    ("tenstorrent", "_DIT_GRES_LOFI", False),
    ("tenstorrent", "_DIT_QKVG_LOFI", False),
    ("tenstorrent", "_WH_QKVG_DRAM", True),
)
WH_FAST_LEVERS = (FAST_LEVERS | {"trimul_t1_c384", "trimul_t1_c512", "ws_resid2", "trimul_t1w8", "dit_bpad", "inproj_split",
                                   "trimul_t1_dram", "trunk_hifi2", "bres_ta_hifi3"}
                  | TRIATT_LN | TRIATT_K1 | DIT_SEAM | TRIATT_Q10 | TRIATT_LN_B8_FAST | PACKER | WH_DIT | WH_X8
                  | WH_FAST_S2 | WH_PVD_F | WH_FAST_G11 | WH_FAST_W2)
# Blackhole fast takes the Wormhole fast set plus WS_FAST, ws_lofi, the BH trimul routes and T1_PSIG. p150a, cdk2x2 512,
# one process per arm, 1 cold + 3 warm folds, AICLK 1331-1350 MHz sampled during the folds (spd-m-opendde-2 l1,
# 2026-11-04): 47.20 -> 36.32 s (-23.1 %).
# Graded vs TT_BIO_LEVERS=none on the BH 11-set, 44 paired folds: PASS on the fast bar, same-seed top pose median 1.092 A
# (A/A floor 1.241 A), pLDDT -0.0148 [-0.0212, -0.0091] (tolerance 0.03), CA-lDDT +0.0016, docking 24 -> 24 of 44.
# Blackhole fast x8 + APB + bf16 DiT stack: trimul_x8, pair_x8t, trimul_t1g8, apb_sdpa, apb_qkvf, dit_fc123g,
# dit_mask8, dit_shoist_mm, dit_step_mm, dit_lean, dit_mmgate, dit_gres, atom_ws, atom_gres, atom_kvcat (no
# trimul_t2_psig; adaln_at and dit_shard are already in FAST_LEVERS). Paired in-process A/B x4 on cdk2x2 512,
# main 996af1d97, qb1 p150a card 2, AICLK 1350 MHz median (1343-1350, spd-m-opendde-7 bh_f_ab3/x8_apb_dit,
# 2026-12-08): median -2.063 s (-6.01%, reps -1.920/-2.165/-1.962/-2.455 s, 34.31 -> 32.22 s), 100% deterministic
# across all 4 reps, pLDDT 0.762423 -> 0.766591. BH 11-set fast grade (44 paired folds, seeds 101-104, 2026-12-08):
# PASS, top-pose median 0.522 A (A/A floor 1.279 A), DockQ +0.0132 [-0.0131, +0.0572], CA-lDDT +0.0007
# [-0.0004, +0.0019], pLDDT +0.0002 [-0.0004, +0.0009], ipTM +0.0085, docking 25/44 -> 26/44.
BH_X8_F = (WH_X8 | {"trimul_t1g8", "apb_sdpa", "apb_qkvf", "dit_fc123g", "dit_mask8", "dit_shoist_mm", "dit_step_mm",
                    "dit_lean", "dit_mmgate", "dit_gres", "atom_ws", "atom_gres", "atom_kvcat"})
# Blackhole fast also takes trimul_t1_c512, which normal has carried since 2026-11-11 (above). Without it OpenDDE v2's
# c_z 512 pair declines T1 on every call under --fast (T1_STATS 0 served / 5480 declined, cdk2x2 512) and falls back
# to the unfused gated path: fast read 55.1 s against normal's 41.8 s (qb1 card 0, 2026-12-18). No-op at c_z 384.
# Blackhole fast was built off the Wormhole fast set and so never took 27 kernel wins BH normal has carried
# for weeks. Re-using them in fast is worth 1.15x on the 512-aa page cell and costs nothing in accuracy:
# both verdict sets PASS (s11 CA-lDDT +0.0003 / pLDDT +0.0006, s512 -0.0004 / -0.0026), and the same-seed
# top-pose move is under each complex's OWN re-seed move on 11 of 11 complexes of both sets (0.262 A on the
# 4 complexes of s512 that reproduce within 2x the 0.60 A bar, N=16 of 44 folds, seed floor 1.798 A).
# ws_chain and ws_ln come OFF: the hsplit pair below supersedes them and they collide at the same site.
BH_FAST_NK = ({"triatt_sdpa_tail", "triatt_tail_wmc", "triatt_tail_t_pipe", "triatt_tail_pg", "triatt_tail_zt",
               "triatt_tail_free", "triatt_head_groups", "triatt_pack_grid", "triatt_stream", "ws_hsplit",
               "ws_hsplit_mmred", "ws_hsplit_wmc", "ws_b8_plain", "ws_l1acc", "trimul_t1_big", "trimul_t1_c256",
               "trimul_t1_il4", "trimul_t2_wmc", "dit_adaln_m5", "dit_mask_mcast", "dit_hifi2", "dit_kv_res",
               "pz_rows_dev", "small_mm", "atom_frame", "trimul_bres_hifi2", "trimul_gin_hifi2"})
# Blackhole fast takes a 17-lever DiT + atom block (BH_FAST_DIT17). It is a PAGE-CELL lever and nothing more:
# the saving sits in the fold's fixed part, not in the per-sample marginal cost, so it does not move a rate cell.
# In-lane ABBA on .33 galaxy-blackhole, 9TH6_512, 2 timed warm folds per leg, base = this set without the block,
# AICLK 1318-1350 MHz sampled during every fold (bxf-ddev2 dit17_abba/abba, 2026-12-18):
#   --samples 5 (the shipped cap), 4 legs per arm on chips 14/3: 52.47 -> 50.67 s (1.0355x)
#   --samples 8,  mps 8,  2 legs per arm on chips 26/31:          61.90 -> 61.56 s (1.006x)
#   --samples 16, mps 16, 4 legs per arm on chips 13/24:          87.02 -> 87.33 s (0.996x)
# Latches and `refused` are identical at all three widths, so the block is fully engaged everywhere; base marginal
# cost is ~3.1 s per extra sample and the fixed part ~37 s.
# Graded against the same set without the block, both verdict sets, 44 paired folds each, seeds 101-104, --samples 5
# (grade_dit17, 88 reps per set, 0 non-finite, 2026-12-18): BOTH PASS.
#   11-set:  pLDDT -0.0001 [-0.0002, +0.0000], CA-lDDT -0.0011, DockQ -0.0011, docking 28/44 -> 28/44, same-seed top
#            pose median 0.481 A against a 1.237 A A/A floor, 0 of 11 complexes move more than their own A/A floor.
#   512-set: pLDDT -0.0001 [-0.0004, +0.0001], docking 33/44 -> 33/44, pose median 0.784 A against a 1.340 A floor,
#            most-reproducible 5-complex subset 0.278 A. Per-complex pLDDT is +-0.001 on both sets.
# dit_act_l1 needs the attention-output L1 chain budget (tenstorrent.py, same branch): without it the three-link
# qkv -> attention-output -> out-projection chain clashes in L1 exactly at the shipped --max-parallel-samples 5.
# apb_* is deliberately NOT here: DIT17 + APB buys a further 0.4 % at the page width and costs -0.017 pLDDT, though
# each of the two is accuracy-neutral alone (bxf-ddev2 abba/ditapb_*, 2026-12-18).
BH_FAST_DIT17 = frozenset({"dit_w8", "dit_act_l1", "dit_act_l1_tok", "dit_bias8", "dit_cond_l1", "dit_cond_l1_b1",
                           "dit_cond_sh8", "dit_cond_hifi2", "dit_qkvf_h2", "dit_sdpa_rd", "dit_qsplit",
                           "dit_sig_bf16", "dit_sig_cons", "atom_adaln32", "atom_kvw", "atom_mod",
                           "atom_trans_gres"})
# Blackhole fast BXF-DDEV2-2X stack (v3) plus graded BXF-DDEV2-25X stack (cand_bte):
# keeps `dit_w8` from BH_FAST_DIT17, drops triatt_ln_b8/triatt_ln_b8g (BH regression), dit_lofi (S512 collapse),
# dit_lp_w8 (systematic lddt_ca -0.021..-0.026 on 9LLG/9PCQ), ws_lut2, and triatt_lofi (9W8A lddt_ca drop).
# S11 and S512 --fast grades (44/44 paired folds each, 0 failed/non-finite) PASS against both v3 and pre-bxf2x base:
# S512 vs v3 DockQ +0.0080, lDDT-CA +0.0002, docking 31/44 -> 32/44; vs base DockQ -0.0400, lDDT-CA -0.0031, 33 -> 32/44.
# S11 vs v3 DockQ +0.0010, lDDT-CA -0.0004, LRMSD -0.3015 A, 28 -> 28/44; vs base DockQ -0.0013, lDDT-CA -0.0004, 28 -> 28/44.
BH_FAST_BXF2X = frozenset({
    "opm_prologue", "opm_fused_chunked",
    "trimul_t1b8", "trimul_t1b8_near", "trimul_t1b8_il16",
    "trimul_tail_hifi2", "trimul_t1_fgate", "trimul_t1_gwrp4",
    "relp_gather", "dit_gres_96", "dit_fc12g_b2a_96",
    "trimul_ln_fused", "trimul_bres_lofi", "trimul_t1_lofi", "dit_ew_f32",
})
_DEV_Z_FULL = False
# Blackhole fast BXF-DDEV2-3X stack (zero-env): pair_bfp8z dropped after S11 9W3L regression (W158/W160).
BH_FAST_BXF3X = frozenset({
    "atom_sdpa_frame", "dit_fc12g_b2a_120", "dit_fc12g_fpu", "dit_gres_10x12",
    "dit_qkvg_104", "t1_ln_nogb", "t2_ln_fold_gb", "t2_pk_mb4",
    "t2_z8_fpu", "triatt_ln_b8", "triatt_ln_b8g", "triatt_ln_w8", "triatt_lofi",
    "trimul_bres_bh_dram", "trimul_skip_ones_mask", "trimul_t2_w8", "ws_hsplit_mmred",
    "ws_hsplit_seed",
})
_OPENDDE_BH_FAST_KNOBS = (
    ("opendde", "_DEV_Z_FULL", True),
    ("bmm_res", "WHOLE_CH", True),
    ("bmm_res", "DRAM_B_PACE", 0),
    ("pair_swiglu_ws", "WS_LN_BLK", 4),
    ("pair_swiglu_ws", "WS_LN_FAST", True),
    ("pair_swiglu_ws", "HS_LUT2", True),
    ("pair_swiglu_ws", "HS_X8", True),
    ("pair_swiglu_ws", "HS_LNFID", "LoFi"),
    ("pair_swiglu_ws", "HS_MUL_LOFI", True),
    ("pair_swiglu_ws", "HS_TAIL_WMC", True),
    ("pair_swiglu_ws", "HS_WBLK", 4),
    ("protenix", "_DIT_FC12G_W8", True),
    ("protenix", "_DIT_FC12G_LOFI", True),
    ("protenix", "_DIT_SHOIST_GX", 12),
    ("protenix", "_DIT_SHOIST_LOFI", True),
    ("protenix", "_DIT_SHOIST_FP32", False),
    ("protenix", "_DIT_SHOIST_SBW", 8),
    ("tenstorrent", "_DIT_GRES_LOFI", True),
    ("tenstorrent", "_DIT_QKVG_LOFI", True),
    ("tenstorrent", "_SDPA32_Q64", True),
    ("tenstorrent", "_SDPA32_K512_ANY", True),
    ("tenstorrent", "_ADALN_G1_FAST", True),
    ("tenstorrent", "_ADALN_FSIG", True),
    ("triatt_ln", "LN_FIDELITY", ttnn.MathFidelity.LoFi),
    ("triatt_ln", "LN_OP_FID", "HiFi2"),
    ("triatt_ln", "BIAS_B8", False),
    ("triatt_ln", "BIAS_B8_MULTI", True),
    ("triatt_ln", "LN_BLK", 4),
    ("triatt_ln", "BBLK", 4),
    ("triatt_ln", "LN_FAST", True),
    ("triatt_ln", "R_PACE", 4),
    ("triatt_sdpa_tail", "K_BUF_OVERRIDE", 2),
    ("triatt_sdpa_tail", "FAST_RECIP", 1),
    ("triatt_sdpa_tail", "MAX_S", 1024),
    ("triatt_sdpa_tail", "PACK_H16_EXTRA", True),
    ("triatt_sdpa_tail", "WO_B8", True),
    ("triatt_sdpa_tail", "ZT_NCRISC_TILES", 3),
    ("triatt_sdpa_tail", "READ_PACE", 8),
    ("trimul_tail", "T2_LN_BLK", 4),
    ("trimul_tail", "T2_LN_FAST", True),
    ("trimul_tail", "T1_LN_BLK", 4),
    ("trimul_tail", "T1_WSTREAM", 2),
    ("trimul_tail", "T1_XN8", True),
    ("trimul_tail", "T1_L1_FRAC", 0.95),
    ("trimul_tail", "T1_WS_XN8", True),
    ("trimul_tail", "T1_WS_QC", 4),
    ("trimul_tail", "T1_WS_IL", 16),
    ("trimul_tail", "T1_LN_FID", "LoFi"),
    ("trimul_tail", "T1_WFL", 1),
    ("trimul_tail", "T1_PSIG_NOSTALL", True),
    ("trimul_tail", "T2_XPACE", 4),
    ("trimul_tail", "T2_GPACE", 4),
    ("trimul_tail", "T2_WPACE", 4),
    ("trimul_tail", "T2_WOVERLAP", True),
    ("trimul_tail", "T2_SBW", 4),
    ("trimul_tail", "T2_DROP_VAR", 1),
    ("trimul_tail", "T2_RETILE_BATCH", 1),
    ("trimul_tail", "T2_WMC_512", True),
    ("trimul_tail", "T2_RT_ALIAS", 1),
    ("trimul_tail", "T2_Z8_FP32", 1),
    ("trimul_tail", "T2_MV_CACHE", True),
    ("dit_mcast", "SIG_POLY", True),
    ("dit_mcast", "SILU_POLY", True),
    ("pair_swiglu_ws", "HS_LN_FAST", True),
    ("pair_swiglu_ws", "HS_PIPE", 1),
    ("protenix", "Trunk.PF_TRACE", True),
    ("protenix", "Trunk.PF_TRACE_NOCLONE", True),
    ("triatt_ln", "LN_MMRED_FAST", True),
    ("triatt_ln", "L1_OUTS", "b"),
    ("triatt_ln", "MIN_FREE_L1", 400000),
    ("trimul_tail", "T2_STAGE_DBL", True),
    ("trimul_tail", "T2_RD_GZ", 1),
    ("trimul_tail", "T2_PSIG_FIRST", True),
)
def _apply_bh_fast_knobs():
    import importlib
    for _mod, _attr, _val in _OPENDDE_BH_FAST_KNOBS:
        _obj = importlib.import_module(f"tt_bio.{_mod}")
        if "." in _attr:
            _cls, _name = _attr.split(".", 1)
            _obj = getattr(_obj, _cls)
            _attr = _name
        setattr(_obj, _attr, _val)


@contextlib.contextmanager
def _wh_fast_scope():
    import importlib
    saved = []
    for _mod, _attr, _val in _OPENDDE_WH_FAST_KNOBS:
        _obj = importlib.import_module(f"tt_bio.{_mod}")
        if "." in _attr:
            _cls, _name = _attr.split(".", 1)
            _obj = getattr(_obj, _cls)
            _attr = _name
        saved.append((_obj, _attr, getattr(_obj, _attr)))
        setattr(_obj, _attr, _val)
    tt_mod = importlib.import_module("tt_bio.trimul_tail")
    prev_nb = tt_mod.T1_NB
    saved.append((tt_mod, "T1_NB", prev_nb))
    tt_mod.T1_NB = {**dict(prev_nb), **_OPENDDE_WH_FAST_T1_NB}
    try:
        yield
    finally:
        for _obj, _attr, _prev in reversed(saved):
            setattr(_obj, _attr, _prev)


def _with_wh_fast(fn):
    @functools.wraps(fn)
    def run(self, *args, **kwargs):
        with self._wh_fast_scope():
            return fn(self, *args, **kwargs)
    return run
BH_FAST_LEVERS = (((WH_FAST_LEVERS - WH_X8 - WH_FAST_S2 - WH_PVD_F - WH_FAST_G11 - WH_FAST_W2) | WS_FAST
                  | {"ws_lofi", "trimul_bres_bh", "trimul_t1_c512", "trimul_t1_wstream"}
                  | BH_DIT | BH_TRUNK | BH_X8_F | BH_FAST_NK | BH_FAST_DIT17 | BH_FAST_BXF2X | BH_FAST_BXF3X)
                  - {"ws_chain", "ws_ln"})
# Wormhole fast writes triangle attention's q, k, v and gate bfp8 out of the fused LayerNorm (protenix.TRIATT_LN_B8_FAST),
# now that the kernel does it on OpenDDE's two column groups. At fast's HiFi2 trunk the bf16 write was the cost: 640 x
# c384 15.76 -> 11.05 ms per call (1000 MHz, spd-m-opendde lbg). Galaxy chip, separate-process ABBA, 2 warm folds per
# arm, AICLK 1000 MHz (spd-m-opendde lbs, 2026-10-24): fast 608 111.26 -> 109.61 s, 640 124.71 -> 117.51 s (-5.8 %).
# Fast grade vs the shipped WH fast set, 11 complexes x seeds 109-112, 44 paired folds (spd-m-opendde lbtg2, 2026-10-25):
# PASS, CA-lDDT -0.0001 [-0.0014, +0.0013], DockQ +0.006, docking 26 -> 26, pLDDT -0.008, top pose median 0.86 A (A/A 1.17).
# Both Wormhole modes fuse triangle attention's LayerNorm into its qkvgb projection (triatt_ln), now that the
# kernel splits OpenDDE's 1.2 MB weight over column groups instead of declining. WH 11-set grades vs the model set
# before T2_TAIL / trimul_t1_c384, 4 seeds, 44 paired folds each, 1000 MHz (spd-m-opendde tlng, 2026-10-17): normal PASS, same-seed top pose median
# 0.127 A (A/A floor 1.295 A), CA-lDDT -0.0003 [-0.0007, +0.0001], docking 24 -> 24; fast PASS, top pose median
# 0.372 A (floor 1.146 A), CA-lDDT -0.0010 [-0.0023, -0.0001], docking 25 -> 25. Warm fold median -1.05 % normal,
# -1.13 % fast; ~-2 % at 600-800 aa, flat at 546-559 aa. Blackhole is ungraded.
# They also take apb_ln, the same fused LayerNorm in front of the attention pair-bias projection (protenix.TRIATT_LN).
# Galaxy chip, cdk2x2 x 1, 1000 MHz, 2 paired warm folds (spd-m-opendde apbab, 2026-10-18): normal 512 -1.23 s,
# fast 512 -1.19 s, normal 576 -2.41 s. WH 11-set grades vs main 08fe51af7, seeds 109-112, 44 paired folds each
# (spd-m-opendde apbg, 2026-10-18): normal PASS, same-seed top pose median 0.147 A (A/A floor 1.098 A), CA-lDDT
# +0.0007 [+0.0000, +0.0017], docking 25 -> 26; fast PASS, top pose median 0.247 A (floor 1.476 A), CA-lDDT -0.0001
# [-0.0005, +0.0003], docking 26 -> 26.
# Wormhole fast also takes triatt_k1 (protenix.TRIATT_K1). 512-token truth set, WH_FAST_LEVERS vs + triatt_k1, 4 seeds,
# 44 paired folds, every digest moved (spd-gap-small gk1os, 2026-10-18): PASS, same-seed top pose median 0.450 A vs the
# 1.902 A A/A floor. cdk2x2 512 x 1 at 1000 MHz, 5 paired warm folds (k1o): fast 93.77 -> 92.44 s. Normal
# took it later, once k1q had moved 512 to one k (NORMAL_LEVERS, above).
# Wormhole fast also takes ws_resid2: the transition's last hidden chunk adds z and the chain's partial sum in its fp32
# dest, so the residual add_ pass goes. Galaxy chip, cdk2x2 x 1, 1000 MHz, 2 paired warm folds (spd-m-opendde rr2ab,
# 2026-10-18): fast 512 -1.03 s, fast 576 -1.36 s. WH 11-set fast grade vs the shipped fast set, seeds 109-112, 44
# paired folds (rr2g): PASS, same-seed top pose median 0.211 A (A/A floor 1.318 A), CA-lDDT -0.0002 [-0.0008, +0.0004],
# docking 26 -> 26. Normal takes it with ws_resid (NORMAL_LEVERS).
# trimul_bres has sat in the family fast set since before acc_off; it fires there now that bmm_res takes an fp32 dest
# of its own (einsum rel rms vs float64 at c384 x 512: 1.4e-2 -> 1.7e-3). WH 11-set fast grade, shipped fast set with
# and without it firing, seeds 109-112, 44 paired folds (spd-m-opendde b32g, 2026-10-19): PASS, same-seed top pose median
# 0.128 A (A/A floor 1.148 A), CA-lDDT +0.0003 [-0.0001, +0.0009], docking 26 -> 26. cdk2x2 x 1 at 1000 MHz, 2 paired
# warm folds (b32): fast 512 -1.12 s, fast 576 -2.42 s. Blackhole fast is ungraded with it firing, so there bmm_res
# keeps the bf16 dest and declines (tenstorrent._bres_ckc).
# Both Wormhole modes run T1 on bfp8 resident weights (trimul_t1w8), so c_z 384 fits two channel groups instead of
# three: one launch and one xn pass fewer. T1 at 512, HiFi4: 13.32 -> 12.23 ms, rel rms vs float64 0.005 -> 0.009 (the
# bf16 ttnn chain reads 0.0038). Galaxy chip, cdk2x2 x 1, 1000 MHz, paired warm folds (spd-m-opendde w8ab, 2026-10-19):
# fast 512 ~-1.8 s, normal 512 ~-1.4 s, normal 576 -1.3 s. WH 11-set grades, shipped set with and without it, seeds
# 109-112, 44 paired folds each (w8f, w8n): fast PASS, same-seed top pose max 3.1 A, CA-lDDT +0.0000 [-0.0001, +0.0002],
# docking 26 -> 26 (A/A floor 1.187 A); normal PASS, CA-lDDT -0.0002 [-0.0004, +0.0000], docking 26 -> 26 (floor
# 1.333 A). T1 served only the five complexes at 515-559 tokens; the six at 611-791 were bit-identical on and off.
# Wormhole fast also takes dit_bpad: the bf16 token DiT runs its whole token axis at dit_bias_pad_len, so a ragged
# length (1216 tiles, no dit_chunk divisor) gets a chunk-friendly SDPA grid and the bias key tail is filled once per
# fold, not every call. 9LLG (1199 DiT tokens, 5 samples), Galaxy chip, 1000 MHz, 2x2 paired warm folds (spd-m-opendde
# bpab4, 2026-10-19): 175.9 -> 171.1 s (-2.7 %). WH 11-set fast grade, shipped fast set with and without it, seeds
# 109-112, 44 paired folds (bpg): PASS, same-seed top pose median 0.083 A (A/A floor 1.447 A), CA-lDDT +0.0002
# [-0.0000, +0.0004], docking 26 -> 26. Normal takes it too: OpenDDE's normal DiT is bf16, so dit_sdpa32 (fp32 DiT
# only) is inert there. 9LLG x 5, 1000 MHz, 2x2 paired warm folds (bpn, 2026-10-20): ~-1.3 s. WH 11-set normal grade,
# seeds 109-112, 44 paired folds (bpgn): PASS, same-seed top pose median 0.073 A (A/A floor 1.262 A), CA-lDDT +0.0000
# [-0.0001, +0.0002], docking 26 -> 26.


class OpenDDE:
    """OpenDDE co-folding on Tenstorrent: the Protenix-v2 trunk/diffusion/confidence stack
    (reused verbatim, ``tt_bio.protenix``) + the novel :class:`StructuralTokenExpander` +
    a 4-block structural-token refiner (a reused ``Pairformer``), on the structural-token
    axis. Ships co-folding only (no design/affinity)."""

    def __init__(self, state_dict, compute_kernel_config, device=None, diffusion_fp32=None, levers=None):
        """diffusion_fp32: the diffusion module's precision; None resolves it as Protenix-v2 does (fp32,
        bf16 under the `diffusion_bf16` lever). Guided runs pass True (host_controller.diffusion_precision).
        levers: the precision levers this model builds and folds under, the same switches
        Protenix-v2 runs (`tenstorrent.LEVERS`); None takes the mode's set
        (`tenstorrent.model_levers`): `NORMAL_LEVERS` (Protenix family set + ws_chain + T2 tail; `BH_NORMAL_LEVERS` on
        Blackhole), or `WH_FAST_LEVERS` / `BH_FAST_LEVERS` under `--fast`."""
        import tt_bio.tenstorrent as _TT
        wh = _TT.is_wormhole()
        self._fast = bool(_TT._FAST_MODE)
        if not wh and self._fast:
            _apply_bh_fast_knobs()
        self._levers = _TT.model_levers(NORMAL_LEVERS if wh else BH_NORMAL_LEVERS,
                                        WH_FAST_LEVERS if wh else BH_FAST_LEVERS, spec=levers)
        self._wh_fast_knobs = wh and WH_FAST_W2 <= self._levers
        with _TT.levers(self._levers), self._wh_fast_scope():
            self._build(state_dict, compute_kernel_config, device, diffusion_fp32)

    def _wh_fast_scope(self):
        if not getattr(self, "_wh_fast_knobs", False):
            return contextlib.nullcontext()
        return _wh_fast_scope()

    def _build(self, state_dict, compute_kernel_config, device, diffusion_fp32):
        from .tenstorrent import get_device, Pairformer, accurate_softmax_site
        from .protenix import Protenix
        self.dev = device or get_device()
        self.compute_kernel_config = compute_kernel_config
        C = self.config = opendde_config(state_dict)
        routed = route_opendde_weights(state_dict)
        self._shared = routed["shared"]         # Protenix-v2-family graph (for step-2 trunk/diffusion)
        # Content fingerprint of the checkpoint (opendde vs opendde_abag), for the trunk cache key.
        import hashlib
        self._weights_tag = hashlib.sha256(
            self._shared["distogram_head.linear.weight"].float().numpy().tobytes()).hexdigest()[:16]
        # Shared Protenix-v2-family stack (input embedder, trunk, diffusion, confidence),
        # built at the checkpoint's c_z.
        # Reused verbatim -- no duplicated orchestration class. The diffusion stack runs fp32 like
        # Protenix-v2 and upstream: in bf16 the atom stack and the token DiT's attention carry absolute
        # position on a ~|x|/256 grid, and inter-residue bonds came out 0.40 A off at 80-120 A from the
        # centroid (A100 0.02 A).
        # gated_move=True: E6 fires on 1048 of the fold's 1216 trimul channel moves at c_z=384
        # and is torch.equal to the sequence it replaces at both slice widths.
        self._protenix = Protenix(
            self._shared, compute_kernel_config, self.dev, c_z=C["c_z"], msa_update_first=True,
            diffusion_fp32=diffusion_fp32, gated_move=True,
            softmax_scope="opendde", levers=self._levers, distogram_grid=DISTOGRAM_GRID["opendde"])
        # OpenDDE v2's constraint embedder (none on the earlier checkpoints): the trunk reads
        # feats["constraint_feature.distance"] through it, and refuses that feature without it.
        from .opendde_v2 import ConstraintEmbedder
        self._protenix.trunk.constraint = (ConstraintEmbedder(routed["constraint"])
                                           if routed["constraint"] else None)
        self.expander = StructuralTokenExpander(
            routed["expander"], compute_kernel_config, c_s=C["c_s"], c_z=C["c_z"],
            c_s_inputs=C["c_s_inputs"], n_roles=C["n_roles"], pair_chunk_size=C["pair_chunk_size"])
        self.refiner = Pairformer(
            routed["refiner_blocks"], C["c_z"] // C["refiner_tri_heads"], C["refiner_tri_heads"],
            C["c_s"] // C["refiner_att_heads"], C["refiner_att_heads"], True,
            routed["refiner"], compute_kernel_config, gated_move=True,
            accurate_softmax=accurate_softmax_site("opendde.refiner", default=True))

    @classmethod
    def load_from_checkpoint(cls, path=None, *, abag=False, compute_kernel_config=None, device=None,
                             diffusion_fp32=None, levers=None):
        """Fetch/load ``opendde.pt`` (or ``opendde_abag.pt`` when ``abag=True``) and build
        the model on ``device`` (card 0 by default)."""
        import ttnn
        from .tenstorrent import get_device
        dev = device or get_device()
        ckc = compute_kernel_config or ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True)
        return cls(load_opendde_checkpoint(path, abag=abag), ckc, dev, diffusion_fp32, levers=levers)

    @under_levers
    def expand_and_refine(self, ifd, s_inputs_res, s_res, z_res, *,
                          extra_attn_bias=True, return_attn_bias=False, keep_padded=False):
        """The novel seam (opendde/model/opendde.py forward): residue-trunk (s_inputs, s, z)
        -> structural-token (s_inputs, s, z). The expander produces the structural-token
        tensors + the additive pair attention bias; the 4-block refiner then refines (s, z),
        with that bias fed to the pair/triangle attention (matching OpenDDE's
        ``extra_attn_bias``). Returns ``(s_inputs_struct, s_struct, z_struct)`` as resident
        ttnn tensors. All inputs are host tensors / the integer feature dict, as for
        :meth:`StructuralTokenExpander.__call__`.

        ``keep_padded`` returns the refined (s, z) at the bucketed width instead of Ns (padded rows
        are finite and masked out of every key the refiner read); s_inputs and the bias stay at Ns."""
        import ttnn
        s_inputs_st, s_st, z_st, attn_bias = self.expander(ifd, s_inputs_res, s_res, z_res)
        Ns = s_st.shape[0]
        # Build the refiner trimuls' fused input-weight cache up front, so the first (timed)
        # call does not interleave the 96-tensor `_gp_cache` uploads with its compute.
        # Numerically inert, measured: a fold with this prewarm produces the same numbers as
        # one without. Warm the BUCKETED width: prewarm derives (chunk_size, group) from the
        # width it is given, so warming Ns while the refiner runs at the padded Ns warms an
        # entry the call never reads and leaves the upload back inside the first call.
        from .protenix import bucketed_pairformer, bucketed_width
        Nsw = bucketed_width(Ns)
        for blk in self.refiner.blocks:
            blk.triangle_multiplication_start.prewarm(Nsw, 1)
            blk.triangle_multiplication_end.prewarm(Nsw, 1)
        z4 = ttnn.reshape(z_st, (1, Ns, Ns, self.expander.c_z))
        s3 = ttnn.reshape(s_st, (1, Ns, self.expander.c_s))
        bias = None
        if extra_attn_bias:
            bias = ttnn.reshape(attn_bias, (1, 1, Ns, Ns))
        # The refiner is a THIRD ragged token axis: Ns structural tokens, not residues, and the
        # census caught 8 ragged fused-SDPA calls here at Ns=181 after the trunk and the
        # confidence head were both bucketed. Same helper, same gate, on by default.
        from .tenstorrent import get_device as _gd
        s_ref, z_ref = bucketed_pairformer(self.refiner, s3, z4, _gd(),
                                           extra_attn_bias=bias, keep_padded=keep_padded)
        result = (s_inputs_st, ttnn.reshape(s_ref, (int(s_ref.shape[1]), self.expander.c_s)), z_ref)
        if return_attn_bias:
            return (*result, attn_bias)
        return result

    def _residue_trunk(self, feats, n_cycles, seed, progress_fn, *, keep_z_device=False,
                       dev_z_budget=1):
        """Protenix's trunk stage on the residue axis (input embedder, atom cache, trunk). Returns
        fi and (s_inputs, s_trunk, z_trunk, c_l, p_lm). When `keep_z_device` is True and the trunk
        pair fits comfortably in device DRAM (`z_bytes * 8 <= concat_host_bytes()`), `z_trunk` stays
        resident on device to skip the triple PCIe bounce (download, expander upload, confidence
        upload); the caller owns deallocating it."""
        P = self._protenix
        # Each recycling cycle reads its own MSA_DEPTH random alignment rows, drawn from the seed
        # as upstream's MSAModule does.
        gen = torch.Generator()
        gen.seed() if seed is None else gen.manual_seed(seed)
        st = P._trunk_stage(feats, progress_fn=progress_fn, n_cycles=n_cycles, seed=seed,
                            msa_sample=(MSA_DEPTH, gen))
        fi, s_inputs, c_l, p_lm = st["fi"], st["s_inputs"], st["c_l"], st["p_lm"]
        s_trunk_tt, z_tt = st["s_trunk_tt"], st["z_tt"]
        NT = fi["NT"]
        s_trunk = P._to_host(s_trunk_tt, (NT, s_trunk_tt.shape[-1]))
        ttnn.deallocate(s_trunk_tt)
        budget = 8 if dev_z_budget <= 1 else 4 * dev_z_budget
        keep = (keep_z_device and _SEAM_BF16 and NT >= 128
                and z_tt.dtype == ttnn.bfloat16
                and z_tt.layout == ttnn.TILE_LAYOUT
                and z_tt.volume() * 2 * budget <= _T.concat_host_bytes())
        if keep:
            z_trunk = z_tt
        else:
            # The z_trunk host copy stays bf16 when `_SEAM_BF16` is on. Its two consumers both
            # accept it: the expander re-uploads it as bf16 (`ttnn.from_torch(..., dtype=bfloat16)`,
            # a no-op cast), and the confidence head only ever adds it to fp32 tensors, where torch
            # promotes bf16 -> fp32 exactly. Deletes 402 MB of host fp32 writes per fold.
            z_trunk = P._to_host(z_tt, (NT, NT, P.trunk.C_Z), fp32=not _SEAM_BF16)
            # Free the residue-axis device pair before the expander allocates the structural-scale
            # pair tensor (~1.9x the residue axis): on 12 GiB Wormhole parts its hole is what the
            # refiner's full-size concats squeeze into.
            ttnn.deallocate(z_tt)
        # Settle any trimul width variants or lazy weights built mid-trunk (above z/tpl/m) down
        # beside the eager weights before the expander uploads z_struct (6.9 GB at 1536 tokens).
        # No-op when nothing new was built; skipped when a trace region is active.
        _T.settle_shape_keyed()
        return fi, s_inputs, s_trunk, z_trunk, c_l, p_lm

    @_with_wh_fast
    @under_levers
    def fold(self, feats, *, n_step=20, n_cycles=2, seed=None, n_sample=1,
             return_confidence=False, progress_fn=None, trace=False, dump_fn=None,
             max_parallel_samples=None, distogram=False, guidance=None, trunk_cache=None,
             return_logits=False, confidence_later=False):
        """End-to-end residue-to-structure co-fold. feats: a tt_bio.protenix_data-style
        residue-token feature dict (as tt_bio.protenix.Protenix.fold consumes -- e.g.
        tt_bio.protenix_data.build_complex_features for a single protein chain).

        Pipeline (opendde/model/opendde.py get_pairformer_output -> expand_to_structural_tokens
        -> EDM diffusion, reusing the Protenix-v2 stack throughout):
          1. input embedder + trunk at the RESIDUE axis (self._protenix, c_z=384) -> s_inputs,
             s_trunk, z_trunk.
          2. expand_and_refine (the novel seam) -> structural-axis (s_inputs, s, z).
          3. diffusion pair conditioning + EDM sampler at the STRUCTURAL axis (atom broadcast
             via atom_to_structural_token_idx, not the residue atom_to_token_idx).

        Confidence + best-of-N selection reuses Protenix-v2's ConfidenceHead verbatim
        (self._protenix.confidence_head), called with the RESIDUE-axis s_inputs/s_trunk/
        z_trunk from step 1 and the ORIGINAL residue-level feats -- matching OpenDDE's own
        select_pair_output_branch(pair_output_space="residue"), which for the shipped config
        returns the pre-expansion residue tensors unchanged rather than pooling the
        structural-token pair back down (verified by reading opendde/model/opendde.py, not
        assumed). Confidence is independent of the structural-token diffusion axis, so no
        structural-token distogram-rep-atom machinery is needed here.

        --fast is the model's lever set (FAST_LEVERS, see __init__) and multi-card fanout is the
        predict scheduler's, both shared with Protenix-v2. trace=True replays a
        captured ttnn trace of the shared denoise stream (lossless; faster on
        dispatch-bound diffusion, mirroring Protenix-v2.fold(trace=)); needs a device
        opened with get_device(trace="protenix"). Returns
        coords (n_sample, N_atom, 3) host tensor; if
        return_confidence, returns (coords, conf) where conf is a dict (n_sample==1) or a
        list of dicts (n_sample>1), same shape as tt_bio.protenix.Protenix.fold.
        confidence_later: as in Protenix.fold, conf comes back as a zero-argument callable.

        guidance (tt_bio.tfg.Guidance) applies constraint guidance inside the sampler
        (OpenDDE 1.2.0's ``--use_tfg_guidance``); None samples exactly as before.
        trunk_cache (tt_bio.cache.TrunkCache) reuses the residue trunk of an earlier fold of
        the same features, so constraint variants of one input pay for one trunk.
        """
        import torch
        from .protenix import DEFAULT_MAX_PARALLEL_SAMPLES, _conf_shape, edm_sample

        if trace:
            import tt_bio.tenstorrent as _TTd
            _TTd.require_trace_region("fold(trace=True)")
        # Same fold entry as Protenix.fold: clear on new shapes (ttnn 0.68's colliding program
        # hash), evict after a refused fold, and settle lazy weights down to the bottom of DRAM.
        _T.program_cache_for(_T.input_shapes(feats), self.dev)
        P = self._protenix
        cond, aux = self._trunk_cond(
            feats, n_cycles=n_cycles, seed=seed, progress_fn=progress_fn,
            return_confidence=return_confidence, distogram=distogram,
            return_logits=return_logits, trunk_cache=trunk_cache,
            early_conf=True, dev_z_budget=1)
        N = aux["N"]
        # Multiplicity batching (see Protenix.fold): one batched trajectory when
        # P.diffusion.supports_multiplicity is on; else the per-sample loop (bit-exact).
        if n_sample > 1 and getattr(P.diffusion, "supports_multiplicity", False):
            _mps = DEFAULT_MAX_PARALLEL_SAMPLES if max_parallel_samples is None else max_parallel_samples
            _df = (lambda step, x: dump_fn(step, step, x)) if dump_fn is not None else None
            coords = edm_sample(P.diffusion, cond, N, n_step=n_step, multiplicity=n_sample,
                                 max_parallel_samples=_mps, seed=seed, trace=trace,
                                 progress_fn=progress_fn, dump_fn=_df, guidance=guidance)
        else:
            coords = []
            for k in range(n_sample):
                sd_seed = None if seed is None else seed + k
                _df = (lambda step, x, _k=k: dump_fn(_k, step, x)) if dump_fn is not None else None
                coords.append(edm_sample(P.diffusion, cond, N, n_step=n_step, seed=sd_seed,
                                         trace=trace, progress_fn=progress_fn, dump_fn=_df,
                                         guidance=guidance)[0])
            coords = torch.stack(coords, 0)
        # The conditioning is sampler-only state (dit_z alone is ~1.1 GiB at Ns=2113, and the
        # per-block DiT biases and the atom-pair track sit beside it); the residue-axis
        # confidence head never reads it, and its pairformer needs the room back.
        from .esmc import _free_ttnn_tensors
        _free_ttnn_tensors(cond)
        if return_confidence:
            if progress_fn:
                progress_fn("confidence")
            confs = P._confidences(aux["s_inputs"], aux["s_trunk"], hostlane.done(aux["z_trunk"]),
                                   aux["z_base"], list(coords), aux["feats"],
                                   keep_logits=return_logits,
                                   distogram=distogram, later=confidence_later,
                                   pre_dist=aux["pre_dist"])
            return coords, _conf_shape(confs, n_sample)
        return coords

    def _trunk_cond(self, feats, *, n_cycles=2, seed=None, progress_fn=None,
                    return_confidence=False, distogram=False, return_logits=False,
                    trunk_cache=None, early_conf=True, dev_z_budget=1):
        """Residue trunk, structural-token expansion/refiner, and t-independent diffusion
        conditioning for one target: everything fold() does before the sampler. Returns
        ``(cond, aux)``; ``aux`` holds the residue-axis state the confidence head needs plus
        the conformer-placed ``feats``. Preserves ``dev_z_seam`` whenever ``dev_z_budget`` fits
        the device DRAM budget. Shared by ``fold()`` and ``fold_many()``."""
        import torch
        from .opendde_data import build_structural_token_features
        from .protenix_data import place_ref_conformers

        P = self._protenix
        feats = place_ref_conformers(feats, seed)
        ifd = build_structural_token_features(feats)
        Ns = ifd["parent_residue_idx"].shape[0]

        key = hit = None
        if trunk_cache is not None:
            key = trunk_cache.key(feats, "opendde", n_cycles, seed, self._weights_tag, sorted(self._levers))
            hit = trunk_cache.load(key)
        nt_raw = int(feats["restype"].shape[0])
        nt_est = _T.bucketed_width(nt_raw) if hasattr(_T, "bucketed_width") else nt_raw
        # z_trunk is single-member (freed right after expand_and_refine) and fold_many
        # parks z_base via place_by_reserve before the next member starts, so gate
        # dev_z_seam on the single-member footprint rather than multiplying by B.
        _dz_cap = _T.concat_host_bytes() if ((_DEV_Z_FULL or env_flag("TT_BIO_DEV_Z_FULL", False)) and not _T.is_wormhole()) else (_T.concat_host_bytes() // 8)
        dev_z_ok = (dev_z_budget == 1) or (
            nt_est >= 128
            and nt_est * nt_est * int(self.config["c_z"]) * 2
            <= _dz_cap
        )
        want_dev_z = (key is None and return_confidence
                      and P.confidence_head.device_confidence_enabled() and dev_z_ok)
        if hit is None:
            fi, s_inputs, s_trunk, z_trunk, c_l, p_lm = self._residue_trunk(
                feats, n_cycles, seed, progress_fn, keep_z_device=want_dev_z)
            if key is not None:
                trunk_cache.save(key, dict(s_inputs=s_inputs, s_trunk=s_trunk, z_trunk=z_trunk,
                                           c_l=c_l, p_lm=p_lm))
        else:
            fi = P._atom_feat_inputs(feats)
            s_inputs, s_trunk, z_trunk, c_l, p_lm = (
                hit[k] for k in ("s_inputs", "s_trunk", "z_trunk", "c_l", "p_lm"))
        N, NT, nb, nq, nk, mt = (fi[k] for k in ("N", "NT", "nb", "nq", "nk", "mt"))
        z_is_dev = not isinstance(z_trunk, torch.Tensor)
        pre_dist = None
        if z_is_dev:
            z_base = hostlane.done(P.confidence_head.z_base_from_device(
                s_inputs, z_trunk, NT, fp32=not self._fast))
        else:
            z_base = (P._confidence_start(s_inputs, hostlane.done(z_trunk), NT)
                      if (return_confidence and early_conf) else None)

        parent = ifd["parent_residue_idx"]
        relp_feats = {
            "asym_id": feats["asym_id"].index_select(0, parent),
            "residue_index": feats["residue_index"].index_select(0, parent),
            "entity_id": feats["entity_id"].index_select(0, parent),
            "sym_id": feats["sym_id"].index_select(0, parent),
            "token_index": ifd["structural_token_index"],
        }
        relp_struct = None if _T.lever("relp_gather") else hostlane.submit(P._generate_relp, relp_feats)

        if z_is_dev:
            try:
                if return_logits or distogram:
                    pre_dist = hostlane.done(P.distogram_logits_device(z_trunk, NT))
                s_inputs_st, s_st, z_st, structural_attn_bias = self.expand_and_refine(
                    ifd, s_inputs, s_trunk, z_trunk, return_attn_bias=True, keep_padded=True)
            finally:
                ttnn.deallocate(z_trunk)
            z_trunk = None
        else:
            s_inputs_st, s_st, z_st, structural_attn_bias = self.expand_and_refine(
                ifd, s_inputs, s_trunk, z_trunk, return_attn_bias=True, keep_padded=True)
        if early_conf and z_base is not None:
            z_base = P._confidence_upload_early(z_base)
        Nw = int(s_st.shape[0])
        pad = Nw - Ns
        dram_peak(f"refiner done [Ns={Ns}, Nw={Nw}]")
        F = torch.nn.functional
        pdt = ttnn.bfloat16 if _T.lever("dit_z16") else P.diffusion.dtype
        if relp_struct is None:
            def _build_relp_gather():
                rg = P._paircond_relp_from_feats(relp_feats, Nw, pdt)
                return rg if rg is not None else F.pad(P._generate_relp(relp_feats), (0, 0, 0, pad, 0, pad))
            relp_struct = hostlane.submit(_build_relp_gather)
        else:
            relp_struct = hostlane.submit(lambda r: F.pad(r.result(), (0, 0, 0, pad, 0, pad)), relp_struct)
        s_inputs_struct = F.pad(P._to_host(s_inputs_st, (Ns, self.expander.c_s_inputs)), (0, 0, 0, pad))
        s_struct = P._to_host(s_st, (Nw, self.expander.c_s))
        structural_attn_bias = F.pad(P._to_host(structural_attn_bias, (Ns, Ns)), (0, pad, 0, pad), value=-1e9)

        relp_struct = relp_struct.result()
        pz = P._diffusion_pair_cond(z_st, relp_struct, device=P._pz_device())
        dram_peak("structural pair conditioned")
        a2s = ifd["atom_to_structural_token_idx"]
        NA = int(c_l.shape[0])
        S_struct = torch.zeros(NA, Nw); S_struct[torch.arange(N), a2s] = 1.0
        z_term, pz_cond = P._pair_z_seam(pz, Nw, a2s, nb, nq, nk)
        p_lm = p_lm + z_term

        if early_conf and z_base is not None:
            z_base = P._confidence_upload_early(z_base)
        cond = {"s_trunk": s_struct, "s_inputs": s_inputs_struct, "c_l": c_l,
                "p_lm": p_lm, "S": S_struct, "mask_trunked": mt.float(), "n_real_atoms": N,
                "structural_pair_attn_bias": structural_attn_bias, **pz_cond}
        aux = dict(N=N, NT=NT, Nw=Nw, s_inputs=s_inputs, s_trunk=s_trunk,
                   z_trunk=z_trunk, z_base=z_base, pre_dist=pre_dist, feats=feats)
        return cond, aux

    @_with_wh_fast
    @under_levers
    def fold_many(self, feats_list, *, n_step=20, n_cycles=2, seed=None,
                  return_confidence=False, progress_fn=None, trace=False,
                  distogram=False, trunk_cache=None, return_logits=False,
                  confidence_later=False):
        """Fold B targets with ONE batched structural-axis diffusion trajectory. Returns a list
        of B coord tensors ``(1, N, 3)``, or ``(coords, confs)`` when ``return_confidence``
        (``confs`` is a zero-argument callable when ``confidence_later=True``).

        Preserves ``dev_z_seam`` per member (building ``z_base`` on device and freeing
        ``z_trunk`` right after ``expand_and_refine``) whenever device DRAM budget allows.
        All targets must share padded atom count ``NA`` and bucketed structural token width
        ``Nw``. ``seed`` may be one int/None or a length-B sequence of per-member seeds."""
        from .protenix import edm_sample, merge_conds

        B = len(feats_list)
        member_seeds = list(seed) if isinstance(seed, (list, tuple)) else [seed] * B
        if len(member_seeds) != B:
            raise ValueError(f"seed sequence has length {len(member_seeds)}, expected {B}")
        if B == 1:
            out = self.fold(feats_list[0], n_step=n_step, n_cycles=n_cycles, seed=member_seeds[0],
                            n_sample=1, return_confidence=return_confidence, progress_fn=progress_fn,
                            trace=trace, distogram=distogram, trunk_cache=trunk_cache,
                            return_logits=return_logits, confidence_later=confidence_later)
            if not return_confidence:
                return [out]
            coords1, conf1 = out
            if confidence_later:
                return [coords1], (lambda c=conf1: [c()])
            return [coords1], [conf1]
        if trace:
            _T.require_trace_region("fold_many(trace=True)")
        _T.program_cache_for(tuple(_T.input_shapes(f) for f in feats_list), self.dev)
        P = self._protenix
        conds, auxs = [], []
        for idx, (feats, m_seed) in enumerate(zip(feats_list, member_seeds)):
            cond, aux = self._trunk_cond(
                feats, n_cycles=n_cycles, seed=m_seed, progress_fn=progress_fn,
                return_confidence=return_confidence, distogram=distogram,
                return_logits=return_logits, trunk_cache=trunk_cache,
                early_conf=False, dev_z_budget=B)
            na_i = int(cond["c_l"].shape[0])
            na_0 = int(conds[0]["c_l"].shape[0]) if conds else na_i
            if idx > 0 and (na_i != na_0 or aux["Nw"] != auxs[0]["Nw"]):
                from .esmc import _free_ttnn_tensors
                _free_ttnn_tensors((cond, conds, [a["z_base"] for a in auxs if a.get("z_base") is not None], aux.get("z_base")))
                raise ValueError(
                    f"batch member {idx} has (atoms, struct_tokens) ({na_i}, {aux['Nw']}), "
                    f"member 0 has ({na_0}, {auxs[0]['Nw']}); "
                    "bucket targets by shape before batching")
            # Materialise atom conditioning and per-block DiT biases per member so dit_z leaves
            # DRAM before the next target's trunk and refiner run.
            P.diffusion._atom_cond(cond, compute_terms=False)
            if P.diffusion.device_dit and cond.get("dit_z") is not None and "dit_block_biases" not in cond:
                cond["dit_block_biases"] = P.diffusion._dit_block_biases(
                    cond["dit_z"], cond.get("structural_pair_attn_bias"))
                dz = cond.pop("dit_z", None)
                if dz is not None and hasattr(dz, "storage_type") and dz.storage_type() == ttnn.StorageType.DEVICE:
                    ttnn.deallocate(dz)
            # Keep z_base on device when DRAM headroom allows; park to host if tight.
            zb = aux.get("z_base")
            if zb is not None:
                zb_val = zb.result() if hasattr(zb, "result") else zb
                if zb_val is not None and hasattr(zb_val, "storage_type") and zb_val.storage_type() == ttnn.StorageType.DEVICE:
                    zb_bytes = _T._padded_bytes(tuple(int(d) for d in zb_val.shape), 2)
                    zb_val = _T.place_by_reserve(zb_val, max(4 * zb_bytes, 2 << 30))
                aux["z_base"] = hostlane.done(zb_val)
            conds.append(cond)
            auxs.append(aux)
        merged = merge_conds(P.diffusion, conds)
        N = int(conds[0]["c_l"].shape[0])
        merged["_same_n_real"] = all(a["N"] == auxs[0]["N"] for a in auxs)
        from .protenix import _free_merged_conds
        _free_merged_conds(merged, conds)
        conds.clear()
        coords = edm_sample(P.diffusion, merged, N, n_step=n_step, multiplicity=B,
                            max_parallel_samples=B, member_seeds=member_seeds,
                            trace=trace, progress_fn=progress_fn)
        out = [coords[b:b + 1, :auxs[b]["N"]] for b in range(B)]
        from .esmc import _free_ttnn_tensors
        _free_ttnn_tensors((merged, conds))
        if not return_confidence:
            return out
        if progress_fn:
            progress_fn("confidence")
        conf_items = []
        for b in range(B):
            ax = auxs[b]
            zb = ax["z_base"]
            if zb is None:
                zb = P._confidence_start(ax["s_inputs"], hostlane.done(ax["z_trunk"]), ax["NT"])
            else:
                zv = zb.result() if hasattr(zb, "result") else zb
                zb = hostlane.done(_T.host_unpark(zv)) if zv is not None else None
            conf_items.append(P._confidences(
                ax["s_inputs"], ax["s_trunk"], hostlane.done(ax["z_trunk"]), zb,
                [out[b][0]], ax["feats"],
                keep_logits=return_logits, distogram=distogram, later=confidence_later,
                pre_dist=ax["pre_dist"]))
        if confidence_later:
            return out, (lambda items=conf_items: [fn()[0] for fn in items])
        return out, [c[0] for c in conf_items]
