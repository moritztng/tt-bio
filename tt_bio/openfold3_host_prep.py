"""Host-side derivation of every OpenFold3 ``fold()`` input that the P11/P12 accuracy
path used to read from the ``~/of3_ref_out.pkl`` golden fixture.

Everything here is a pure function of ``build_openfold3_features()`` output plus the
checkpoint state dict -- no golden intermediates anywhere:

- ``derive_template_feat``: the template-embedder feature block from the raw
  ``template_*`` feature keys (the same construction
  ``scripts/of3_template_embedder_golden.py`` used to capture the fixture). For a
  template-free query this is the all-dummy block (restype one-hot 31, zeros elsewhere).
- ``derive_relpos``: the 139-d ``relpos_complex`` feature (input-embedder config
  ``max_relative_idx=32``, ``max_relative_chain=2``).
- ``derive_block_aux``: the atom-attention block/mask auxiliaries (``nb``, ``NP``,
  ``key_block_idxs``, ``invalid_mask``, ``mask_trunked``, ``npe_q/k_indices``,
  ``zij_mask``, ``atom_to_token_mean``, ``max_atom_per_token_mask``, ``ca_mask``) from
  ``atom_mask`` / ``atom_to_token_index`` / ``token_mask`` -- the same derivations the
  golden capture scripts ran once and froze into the pickle.
- ``ref_atom_embed``: host replica of OF3 ``RefAtomFeatureEmbedder`` (eight bias-free
  linears + the block construction), yielding the DM encoder's pre-noisy-position
  conditioning ``cl0``/``plm0`` and the input embedder's ``cl``/``plm``.
- ``run_input_atom_encoder``: the input embedder's atom-encoder leg (-> ``ai``):
  host ref-atom embedding + ``linear_l``/``linear_m``/``pair_mlp`` pair completion,
  then the PCC-gated device ``OF3AtomTransformer`` and the mean aggregation to tokens.

Validated tensor-by-tensor against the 1UBQ fixture by
``scripts/of3_host_prep_check.py`` (PCC / exact-match per tensor).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import ttnn

from ._vendor.openfold3.core.utils.atom_attention_block_utils import (
    convert_single_rep_to_blocks,
    get_block_indices,
    get_pair_atom_block_mask,
    get_query_block_padding,
)
from ._vendor.openfold3.core.utils.relpos import apply_cyclic_offsets, relpos_complex
from .envflags import env_flag
from .openfold3_weights import _sub

N_QUERY = 32
N_KEY = 128
MAX_RELATIVE_IDX = 32
MAX_RELATIVE_CHAIN = 2
ATOM_SLOTS_PER_TOKEN = 23


def derive_template_feat(features: dict) -> dict:
    """Template-embedder feature block from the raw ``template_*`` keys.

    Mirrors the fixture capture in ``scripts/of3_template_embedder_golden.py``:
    pair masks are the outer product of the per-token mask with itself, restricted to
    same-chain pairs; ``restype_ti/tj`` broadcast the per-token restype one-hot over
    the pair axes; the unit vector is split per component.
    """
    asym = features["asym_id"]
    mcm = (asym[:, None] == asym[None, :]).float()          # [N, N]
    pbm = features["template_pseudo_beta_mask"].float()      # [N_t, N]
    bbfm = features["template_backbone_frame_mask"].float()  # [N_t, N]
    restype = features["template_restype"].float()           # [N_t, N, 32]
    n_tok = restype.shape[-2]
    uv = features["template_unit_vector"].float()            # [N_t, N, N, 3]
    ux, uy, uz = uv.unbind(dim=-1)
    def _z0(t):
        return torch.zeros(1, dtype=t.dtype).expand(t.shape) if not _unexpanded(t).any() else t
    pbm_pair = (torch.zeros(1, dtype=pbm.dtype).expand(*pbm.shape[:-1], n_tok, n_tok, 1)
                if not pbm.any() else (pbm[..., None] * pbm[..., None, :])[..., None] * mcm[..., None])
    bbfm_pair = (torch.zeros(1, dtype=bbfm.dtype).expand(*bbfm.shape[:-1], n_tok, n_tok, 1)
                 if not bbfm.any() else (bbfm[..., None] * bbfm[..., None, :])[..., None] * mcm[..., None])
    return {
        "distogram": _z0(features["template_distogram"].float()),
        "pseudo_beta_pair_mask": pbm_pair,
        # Stride-0 views: the template embedder projects the row they broadcast (_unbroadcast).
        "restype_ti": restype[..., None, :].expand(*restype.shape[:-2], -1, n_tok, -1),
        "restype_tj": restype[..., None, :, :].expand(*restype.shape[:-2], n_tok, -1, -1),
        "unit_vec_x": _z0(ux[..., None]),
        "unit_vec_y": _z0(uy[..., None]),
        "unit_vec_z": _z0(uz[..., None]),
        "backbone_frame_pair_mask": bbfm_pair,
    }


def _unexpanded(t: torch.Tensor) -> torch.Tensor:
    """``t`` with every broadcast (stride-0) dimension cut to length 1: the same set of values."""
    for d, (n, st) in enumerate(zip(t.shape, t.stride())):
        if st == 0 and n > 1:
            t = t.narrow(d, 0, 1)
    return t


def dedup_template_slots(feat: dict) -> tuple[dict, list[int]]:
    """Drop template slots that repeat an earlier one, and say where each slot went.

    A query with fewer real templates than ``n_templates`` fills the rest of the slots
    from the same GAP/NaN precursor, so every derived feature is byte-identical across
    them and the pair stack runs the same two blocks on the same values several times.
    Returns the feature dict restricted to the distinct slots plus, per original slot,
    the row of that dict it maps to. Slots that genuinely differ are all kept, so a
    query with real templates takes the unchanged path.
    """
    nt = int(next(iter(feat.values())).shape[0])
    reps: list[int] = []          # original index of each distinct slot
    slot_index: list[int] = []    # per original slot, its row in the returned dict
    for t in range(nt):
        for j, r in enumerate(reps):
            # A stride-0 slot axis is one slot seen nt times.
            if all(v.stride(0) == 0 or torch.equal(v[t], v[r]) for v in feat.values()):
                slot_index.append(j)
                break
        else:
            slot_index.append(len(reps))
            reps.append(t)
    if len(reps) == nt:
        return feat, slot_index
    return {k: v[:len(reps)] if v.stride(0) == 0 else v[reps].contiguous()
            for k, v in feat.items()}, slot_index


# The raw per-slot keys `derive_template_feat` reads. Each derived slot is an injective function
# of its own raw slot (the pair masks keep their diagonal, so a mask that differs anywhere shows),
# so two slots derive byte-identically exactly when these match.
TEMPLATE_RAW_KEYS = ("template_distogram", "template_pseudo_beta_mask",
                     "template_backbone_frame_mask", "template_restype", "template_unit_vector")


def derived_template_slots(features: dict) -> tuple[dict, list[int]]:
    """``dedup_template_slots(derive_template_feat(features))``, deduped on the raw keys first.

    Same tensors and slot map, but the [N, N] blocks are built once per distinct slot instead of
    once per slot: on a query with one real template or none, the duplicate slots are never
    expanded (0.20 -> 0.06 s on one core at 512 tokens).
    """
    raw, slot_index = dedup_template_slots({k: features[k] for k in TEMPLATE_RAW_KEYS})
    return derive_template_feat({**features, **raw}), slot_index


def derive_relpos(features: dict) -> torch.Tensor:
    """139-d ``relpos_complex`` feature, input-embedder clipping config."""
    return relpos_complex(
        batch=features,
        max_relative_idx=MAX_RELATIVE_IDX,
        max_relative_chain=MAX_RELATIVE_CHAIN,
    ).float()


# The relpos feature as codes: `table[codes]` is `derive_relpos` exactly, but the host builds [N, N] int32
# and a few hundred one-hot rows instead of 145 MB of float one-hots (0.16 s) and tilizing them (0.26 s on
# pc), and the device expands it with one embedding. Same digest as the dense feature on OpenFold3 and
# OpenBind-0 (qb2 p300c, cdk2x2_512). OF3_RELPOS_CODES=0 uploads the dense feature.
RELPOS_CODES = "OF3_RELPOS_CODES"


def derive_relpos_codes(features: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """``(codes [N, N] int32, table [U, 139] float32)`` with ``table[codes] == derive_relpos(features)``.

    The same bins as ``relpos_complex``: three clipped offsets and the same-entity bit, packed into one
    integer per pair; each distinct packed value is one row of the table."""
    asym, ent = features["asym_id"], features["entity_id"]
    same_chain = asym[:, None] == asym[None, :]
    same_ent = ent[:, None] == ent[None, :]
    res = features["residue_index"]
    cyc = features.get("cyclic_mask")

    def binned(pos, cond, clip):
        off = apply_cyclic_offsets(offset=pos[:, None] - pos[None, :], pos=pos, cyclic_mask=cyc,
                                   asym_id=asym)
        return torch.where(cond, torch.clamp(off + clip, 0, 2 * clip), 2 * clip + 1).long()

    nr, nc = 2 * MAX_RELATIVE_IDX + 2, 2 * MAX_RELATIVE_CHAIN + 2
    parts = (binned(res, same_chain, MAX_RELATIVE_IDX),
             binned(features["token_index"], same_chain & (res[:, None] == res[None, :]), MAX_RELATIVE_IDX),
             same_ent.long(), binned(features["sym_id"], same_ent, MAX_RELATIVE_CHAIN))
    packed = ((parts[0] * nr + parts[1]) * 2 + parts[2]) * nc + parts[3]
    uniq, codes = torch.unique(packed, return_inverse=True)
    ch, rest = uniq % nc, uniq // nc
    e, rest = rest % 2, rest // 2
    table = torch.cat([F.one_hot(rest // nr, nr), F.one_hot(rest % nr, nr), e[:, None],
                       F.one_hot(ch, nc)], dim=-1).float()
    return codes.to(torch.int32), table


def derive_block_aux(features: dict) -> dict:
    """Atom-attention block auxiliaries from ``atom_mask``/``atom_to_token_index``.

    Same derivations as the ``diffusion_module_xlout`` / ``atom_transformer`` golden
    captures (scripts/of3_diffusion_module_xlout_golden.py).
    """
    atom_mask = features["atom_mask"].float()
    atom_to_token_index = features["atom_to_token_index"].long()
    n_atom = int(atom_mask.shape[0])
    n_token = int(features["token_mask"].shape[0])
    nb = math.ceil(n_atom / N_QUERY)
    NP = nb * N_QUERY
    pad_right = get_query_block_padding(n_atom, N_QUERY)
    key_block_idxs, invalid_mask = get_block_indices(
        atom_mask=atom_mask, n_query=N_QUERY, n_key=N_KEY, device=torch.device("cpu"))
    mask_trunked = get_pair_atom_block_mask(
        atom_mask=atom_mask, num_blocks=nb, n_query=N_QUERY, n_key=N_KEY,
        pad_len_right_q=pad_right, key_block_idxs=key_block_idxs,
        invalid_mask=invalid_mask)
    npe_q_indices = F.pad(atom_to_token_index, (0, pad_right), value=0).reshape(nb, N_QUERY).long()
    npe_k_indices = torch.gather(
        atom_to_token_index.unsqueeze(0).expand(nb, n_atom), 1, key_block_idxs.long())
    zij_mask = ((~invalid_mask).float())[:, None, :].expand(nb, N_QUERY, N_KEY) * mask_trunked

    atom_to_token_mean = torch.zeros(n_token, n_atom)
    atom_to_token_mean[atom_to_token_index, torch.arange(n_atom)] = atom_mask
    atom_to_token_mean = atom_to_token_mean / atom_to_token_mean.sum(-1, keepdim=True).clamp_min(1.0)

    # broadcast_token_feat_to_atoms layout: per token, the first num_atoms_per_token
    # slots carry the token value, the remaining 23 - n slots are zero.
    napt = features["num_atoms_per_token"].long() * features["token_mask"].long()
    max_atom_per_token_mask = (
        (torch.arange(ATOM_SLOTS_PER_TOKEN)[None, :] < napt[:, None]).float()
        * features["token_mask"].float()[:, None]
    ).reshape(-1)

    # Representative ("token center") atom per token for the confidence head: CA for
    # protein, C1' for nucleic acids — the upstream TOKEN_CENTER_ATOMS convention the
    # vendored tokenizer already annotates. A protein-only "== CA" mask leaves RNA/DNA
    # tokens with zero representatives and crashes the confidence head on an empty
    # one-hot. Fall back to CA only if the annotation is absent.
    #
    # `atom_array` is the biotite structure, and it is the one input here that a TRAINING
    # batch does not carry: upstream's featuriser emits tensors, and its own convention for
    # the representative atom is `ground_truth.start_atom_index` (each token's first atom)
    # rather than a name lookup. `None` says the caller has to supply its own; every
    # inference path builds `features` through `build_openfold3_features`, which always
    # sets it, so this branch is unreachable there and nothing about a fold moves.
    atom_array = features.get("atom_array")
    if atom_array is None:
        ca_mask = None
    elif "token_center_atom" in atom_array.get_annotation_categories():
        ca_mask = torch.from_numpy(atom_array.token_center_atom).bool()
    else:
        ca_mask = torch.from_numpy(atom_array.atom_name == "CA").bool()

    return dict(
        atom_mask=atom_mask, atom_to_token_index=atom_to_token_index,
        n_atom=n_atom, n_token=n_token, nb=nb, NP=NP,
        key_block_idxs=key_block_idxs, invalid_mask=invalid_mask,
        mask_trunked=mask_trunked, npe_q_indices=npe_q_indices,
        npe_k_indices=npe_k_indices, zij_mask=zij_mask,
        atom_to_token_mean=atom_to_token_mean,
        max_atom_per_token_mask=max_atom_per_token_mask, ca_mask=ca_mask)


def _lin(x: torch.Tensor, w: dict, name: str) -> torch.Tensor:
    out = x @ w[f"{name}.weight"].t().float()
    bias = w.get(f"{name}.bias")
    if bias is not None:
        out = out + bias.float()
    return out


# The gate that moves the atom-featurization legs off the host and onto the card. Default OFF:
# a device linear in bf16 or fp32 is not bit-identical to the host float32 one it replaces, and
# the OF3T charter's hard constraint is that nothing may change inference's output or slow it
# down. On, the eight `ref_atom_feature_embedder` linears and the input embedder's
# `linear_q.0.weight` run where a cotangent can reach them -- which is what `HOST_APPLIED`
# names in `perf/of3t_readable_mass/READABLE_MASS.json`.
DEVICE_REF_ATOM = "TT_BIO_OF3_DEVICE_REFATOM"
COMPACT_APC = False
# Single folds take the compact device path too (builds both pair embeddings on the card).
COMPACT_APC_SINGLE = False
DEV_LQ = False


def ref_atom_single_inputs(features: dict, n_pad: int | None = None) -> list[torch.Tensor]:
    """The five per-atom feature blocks the single leg consumes, in reference order.

    ``n_pad`` zero-pads the atom axis to that many rows. All five linears are bias-free, so a
    zero row is a zero row out and the padded ``cl`` equals the host ``cl`` padded after the
    fact -- which is exactly what ``build_dm_device_aux`` does when the leg runs on the host.
    """
    x = [features["ref_pos"].float(),
         torch.arcsinh(features["ref_charge"].unsqueeze(-1).float()),
         features["ref_mask"].unsqueeze(-1).float(),
         features["ref_element"].float(),
         features["ref_atom_name_chars"].flatten(start_dim=-2).float()]
    if n_pad is not None:
        x = [F.pad(t, (0, 0, 0, n_pad - t.shape[-2])) for t in x]
    return x


def ref_atom_block_inputs(features: dict, atom_mask: torch.Tensor):
    """``dlm``, ``vlm``, ``inv_sq_dists``: the pair leg's inputs, and no weight in any of them.

    Mask-derived gathers (``convert_single_rep_to_blocks``) plus one reciprocal. Shared by the
    host and device legs so that only the eight linears differ between them, and so the device
    leg's gradient is the gradient of the same function.
    """
    ref_pos = features["ref_pos"].float()
    d_l, d_m, pair_mask = convert_single_rep_to_blocks(
        ql=ref_pos, n_query=N_QUERY, n_key=N_KEY, atom_mask=atom_mask)
    v_l, v_m, _ = convert_single_rep_to_blocks(
        ql=features["ref_space_uid"].unsqueeze(-1).float(),
        n_query=N_QUERY, n_key=N_KEY, atom_mask=atom_mask)
    dlm = (d_l.unsqueeze(-2) - d_m.unsqueeze(-3)) * pair_mask.unsqueeze(-1)
    vlm = (v_l.unsqueeze(-2) == v_m.unsqueeze(-3)).float() * pair_mask.unsqueeze(-1)
    inv_sq_dists = 1.0 / (1.0 + (dlm ** 2).sum(dim=-1, keepdim=True))
    return dlm, vlm, inv_sq_dists


def ref_atom_inputs(features: dict):
    """Precompute ``(single_inputs, block_inputs)`` once for both input and DM ref-atom embedders."""
    return (ref_atom_single_inputs(features),
            ref_atom_block_inputs(features, features["atom_mask"].float()))


def ref_atom_embed(w: dict, features: dict, precomputed=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Host replica of OF3 ``RefAtomFeatureEmbedder`` (Algorithm 5, line 1-7).

    ``w`` is the encoder's ``ref_atom_feature_embedder`` sub-state-dict (all eight
    linears are bias-free in the OF3 checkpoint). Returns ``cl`` [n_atom, c_atom] and
    ``plm`` [nb, n_query, n_key, c_atom_pair].
    """
    names = ("linear_ref_pos", "linear_ref_charge", "linear_ref_mask",
             "linear_ref_element", "linear_ref_atom_chars")
    if precomputed is None:
        singles, (dlm, vlm, inv_sq_dists) = ref_atom_inputs(features)
    else:
        singles, (dlm, vlm, inv_sq_dists) = precomputed
    cl = sum(_lin(x, w, n) for x, n in zip(singles, names))
    pair = ("linear_ref_offset", "linear_inv_sq_dists", "linear_valid_mask")
    if any(f"{n}.bias" in w for n in pair):
        plm = (
            _lin(dlm, w, "linear_ref_offset") * vlm
            + _lin(inv_sq_dists, w, "linear_inv_sq_dists") * vlm
            + _lin(vlm, w, "linear_valid_mask") * vlm
        )
        return cl, plm
    # The same sum in one buffer. vlm is 0/1, so multiplying each term by it and then the sum
    # once are equal values, and a one-wide linear is one product per element. Bit-identical
    # to the three-term form, at half the host time (eight 34 MB passes become four).
    plm = _lin(dlm, w, "linear_ref_offset")
    plm.add_(inv_sq_dists * w["linear_inv_sq_dists.weight"].float()[:, 0])
    plm.add_(w["linear_valid_mask.weight"].float()[:, 0])
    return cl, plm.mul_(vlm)


def ref_atom_device_inputs(dev, features: dict, atom_mask: torch.Tensor,
                           n_pad: int | None = None, dtype=None) -> list:
    """The eight device tensors ``RefAtomFeatureEmbedder`` consumes, built once.

    Kept separate from the call so a taped instrument can hoist the transfers out of the loop
    and re-run only the module inside each tape, which is what makes the 48 structures
    accumulate into one weight gradient instead of 48 copies of the transfer. ``dtype`` is the
    consuming module's; the default is the one a bf16 module is built at.
    """
    from .tenstorrent import _dtype

    dtype = dtype or _dtype(ttnn.bfloat16)
    ft = lambda t: ttnn.from_torch(t.float().unsqueeze(0), layout=ttnn.TILE_LAYOUT,
                                   device=dev, dtype=dtype)
    return [ft(t) for t in ref_atom_single_inputs(features, n_pad)] + \
           [ft(t) for t in ref_atom_block_inputs(features, atom_mask)]


def ref_atom_embed_device(compute_kernel_config, w: dict, features: dict,
                          atom_mask: torch.Tensor, n_pad: int | None = None):
    """The same eight linears on the card, returning DEVICE ``cl`` and ``plm``.

    The point of this path is that nothing crosses back to the host between a weight and its
    consumer. ``cl`` is [1, ``n_pad`` or n_atom, 128] and ``plm`` is
    [1, nb, N_QUERY, N_KEY, 16], which is the shape ``OF3DiffusionModule`` already takes.
    """
    from .openfold3 import RefAtomFeatureEmbedder
    from .tenstorrent import get_device

    dev = get_device()
    rafe = RefAtomFeatureEmbedder(w, compute_kernel_config)
    return rafe(*ref_atom_device_inputs(dev, features, atom_mask, n_pad))


def input_atom_transformer(compute_kernel_config, sd: dict):
    """The input embedder's ``OF3AtomTransformer``. Build it once per model and pass it to
    every ``run_input_atom_encoder`` call: a fresh one uploads its weights again on each fold."""
    from .openfold3_atom_transformer import OF3AtomTransformer

    return OF3AtomTransformer(_sub(sd, "input_embedder.atom_attn_enc.atom_transformer"),
                              compute_kernel_config)


def atom_pair_completion(enc: dict, cl: torch.Tensor, plm: torch.Tensor,
                         atom_mask: torch.Tensor) -> torch.Tensor:
    """Algorithm 5 lines 13-14 (pair completion), host replica."""
    # Hoist bias-free linear_l/linear_m before block gather (n_atom rows instead of nb*(NQ+NK) rows,
    # bit-identical because relu(0)==0 and masked pairs are zeroed by pm).
    if "linear_l.bias" not in enc and "linear_m.bias" not in enc:
        cl_r = cl.relu()
        lm_a = torch.cat([cl_r @ enc["linear_l.weight"].t().float(),
                          cl_r @ enc["linear_m.weight"].t().float()], dim=-1)
        cl_l_a, cl_m_a, pair_mask = convert_single_rep_to_blocks(
            ql=lm_a, n_query=N_QUERY, n_key=N_KEY, atom_mask=atom_mask)
        c_p = enc["linear_l.weight"].shape[0]
        pm = pair_mask.unsqueeze(-1)
        cl_lm = torch.add(cl_l_a[..., :c_p].unsqueeze(-2), cl_m_a[..., c_p:].unsqueeze(-3))
    else:
        cl_l, cl_m, pair_mask = convert_single_rep_to_blocks(
            ql=cl, n_query=N_QUERY, n_key=N_KEY, atom_mask=atom_mask)
        pm = pair_mask.unsqueeze(-1)
        cl_lm = torch.add(_lin(cl_l.relu().unsqueeze(-2), enc, "linear_l"),
                          _lin(cl_m.relu().unsqueeze(-3), enc, "linear_m"))
    plm = cl_lm.mul_(pm).add_(plm)
    flat = plm.view(-1, plm.shape[-1])
    a, b = torch.empty_like(flat), torch.empty_like(flat)
    torch.clamp_min(flat, 0, out=a)
    for i, key in enumerate(("pair_mlp.1", "pair_mlp.3", "pair_mlp.5")):
        torch.mm(a, enc[f"{key}.weight"].t().float(), out=b)
        if f"{key}.bias" in enc:
            b.add_(enc[f"{key}.bias"].float())
        a, b = (b.clamp_min_(0) if i < 2 else b), a
    plm = a.view_as(plm).add_(plm).mul_(pm)
    return plm


def prep_input_atom_encoder(sd: dict, features: dict, aux: dict, precomputed=None) -> dict:
    """Pure-host half of ``run_input_atom_encoder`` (thread-safe, no device calls)."""
    enc = _sub(sd, "input_embedder.atom_attn_enc")
    atom_mask = aux["atom_mask"]
    n_atom, nb, NP = aux["n_atom"], aux["nb"], aux["NP"]
    cl, plm = ref_atom_embed(_sub(enc, "ref_atom_feature_embedder"), features, precomputed=precomputed)
    plm = atom_pair_completion(enc, cl, plm, atom_mask)
    a_pad = torch.zeros(1, NP, 128)
    a_pad[0, :n_atom] = cl
    atom_mask_col = torch.zeros(1, NP, 1)
    atom_mask_col[0, :n_atom, 0] = atom_mask
    valid = (~aux["invalid_mask"]).float().reshape(1, nb, N_KEY, 1)
    mask_bias = (1e9 * (aux["mask_trunked"] - 1)).reshape(1, nb, 1, N_QUERY, N_KEY)
    kidx = aux["key_block_idxs"].reshape(1, nb * N_KEY).to(torch.int32)
    return dict(a_pad=a_pad, plm=plm, atom_mask_col=atom_mask_col,
                valid=valid, mask_bias=mask_bias, kidx=kidx)



_DEV_APC_WEIGHTS: dict = {}


def _dev_apc_weights(dev, sd: dict):
    key = (id(dev), id(sd))
    w = _DEV_APC_WEIGHTS.get(key)
    if w is not None:
        return w
    rafe = _sub(sd, "input_embedder.atom_attn_enc.ref_atom_feature_embedder")
    enc = _sub(sd, "input_embedder.atom_attn_enc")
    if any(f"{n}.bias" in rafe for n in ("linear_ref_offset", "linear_inv_sq_dists", "linear_valid_mask")):
        return None
    if "linear_l.bias" in enc or "linear_m.bias" in enc:
        return None
    ft = lambda t: ttnn.from_torch(t.float().contiguous(), layout=ttnn.TILE_LAYOUT,
                                   device=dev, dtype=ttnn.bfloat16)
    w_raw = torch.zeros(8, 16, dtype=torch.float32)
    w_raw[0:3] = rafe["linear_ref_offset.weight"].float().t()
    w_raw[3:4] = rafe["linear_inv_sq_dists.weight"].float().t()
    w_raw[4:5] = rafe["linear_valid_mask.weight"].float().t()
    mlp = []
    for k in ("pair_mlp.1", "pair_mlp.3", "pair_mlp.5"):
        wt = ft(enc[f"{k}.weight"].t())
        bt = ft(enc[f"{k}.bias"]) if f"{k}.bias" in enc else None
        mlp.append((wt, bt))
    w = (ft(w_raw), tuple(mlp))
    _DEV_APC_WEIGHTS[key] = w
    return w


_DEV_COMPACT_APC_WEIGHTS: dict = {}


def _dev_compact_apc_weights(dev, sd: dict):
    key = (id(dev), id(sd))
    w = _DEV_COMPACT_APC_WEIGHTS.get(key)
    if w is not None:
        return w
    rafe = _sub(sd, "input_embedder.atom_attn_enc.ref_atom_feature_embedder")
    dm_rafe = _sub(sd, "diffusion_module.atom_attn_enc.ref_atom_feature_embedder")
    enc = _sub(sd, "input_embedder.atom_attn_enc")
    for r in (rafe, dm_rafe):
        if any(f"{n}.bias" in r for n in ("linear_ref_offset", "linear_inv_sq_dists", "linear_valid_mask")):
            return None
    if "linear_l.bias" in enc or "linear_m.bias" in enc:
        return None
    ft = lambda t: ttnn.from_torch(t.float().contiguous(), layout=ttnn.TILE_LAYOUT,
                                   device=dev, dtype=ttnn.bfloat16)
    def _pack_r(r):
        return (
            ft(r["linear_ref_offset.weight"].float().t()),
            ft(r["linear_inv_sq_dists.weight"].float().t()),
            ft(r["linear_valid_mask.weight"].float().t()),
        )
    w_enc = _pack_r(rafe)
    w_dm = _pack_r(dm_rafe)
    mlp = []
    for k in ("pair_mlp.1", "pair_mlp.3", "pair_mlp.5"):
        wt = ft(enc[f"{k}.weight"].t())
        bt = ft(enc[f"{k}.bias"]) if f"{k}.bias" in enc else None
        mlp.append((wt, bt))
    w = (w_enc, w_dm, tuple(mlp))
    _DEV_COMPACT_APC_WEIGHTS[key] = w
    return w


def ref_atom_embed_singles(w: dict, singles: list[torch.Tensor]) -> torch.Tensor:
    names = ("linear_ref_pos", "linear_ref_charge", "linear_ref_mask",
             "linear_ref_element", "linear_ref_atom_chars")
    return sum(_lin(x, w, n) for x, n in zip(singles, names))


def prep_input_atom_encoder_compact(sd: dict, features: dict, aux: dict,
                                    precomputed_singles=None) -> dict | None:
    """Compact host prep (TT_BIO_OF3_COMPACT_APC=1): uploads ~3.6 MB (pack/qpack/kidx)
    instead of ~203 MB (raw8 + dm plm0) and builds both plm and dm plm0 on device."""
    uid = features["ref_space_uid"].long()
    if uid.numel() and (int(uid.min()) < 0 or int(uid.max()) >= (1 << 24)):
        return None
    enc = _sub(sd, "input_embedder.atom_attn_enc")
    rafe = _sub(enc, "ref_atom_feature_embedder")
    if "linear_l.bias" in enc or "linear_m.bias" in enc:
        return None
    atom_mask = aux["atom_mask"].float()
    n_atom, nb, NP = aux["n_atom"], aux["nb"], aux["NP"]
    singles = ref_atom_single_inputs(features) if precomputed_singles is None else precomputed_singles
    cl = ref_atom_embed_singles(rafe, singles)
    cl_r = cl.relu()
    cl_l = cl_r @ enc["linear_l.weight"].t().float()
    cl_m = cl_r @ enc["linear_m.weight"].t().float()
    c_p = int(cl_l.shape[-1])
    if c_p != 16:
        return None
    ref_pos = features["ref_pos"].float()
    pack = torch.zeros(NP, 32, dtype=torch.bfloat16)
    pack[:n_atom, 0:3] = ref_pos.to(torch.bfloat16)
    pack[:n_atom, 3] = atom_mask.to(torch.bfloat16)
    pack[:n_atom, 4] = (uid & 0xFF).float().to(torch.bfloat16)
    pack[:n_atom, 5] = ((uid >> 8) & 0xFF).float().to(torch.bfloat16)
    pack[:n_atom, 6] = ((uid >> 16) & 0xFF).float().to(torch.bfloat16)
    pack[:n_atom, 16:32] = cl_m.to(torch.bfloat16)
    qpack = pack.clone()
    qpack[:n_atom, 16:32] = cl_l.to(torch.bfloat16)
    a_pad = torch.zeros(1, NP, 128)
    a_pad[0, :n_atom] = cl
    atom_mask_col = torch.zeros(1, NP, 1)
    atom_mask_col[0, :n_atom, 0] = atom_mask
    valid = (~aux["invalid_mask"]).float().reshape(1, nb, N_KEY, 1)
    kidx = aux["key_block_idxs"].reshape(1, nb * N_KEY).to(torch.int32)
    return dict(
        compact_apc=True,
        pack=pack.contiguous(),
        qpack=qpack.reshape(nb, N_QUERY, 32).contiguous(),
        a_pad=a_pad, atom_mask_col=atom_mask_col,
        valid=valid, kidx=kidx)


def _exec_compact_dev_plm(dev, compute_kernel_config, sd: dict, preppeds: list,
                          nb: int, NP: int, valid_B, want_dm_aux: bool = False):
    w = _dev_compact_apc_weights(dev, sd)
    if w is None:
        return None
    (w_d3_enc, w_i1_enc, w_v1_enc), (w_d3_dm, w_i1_dm, w_v1_dm), mlp = w
    B = len(preppeds)
    M2 = B * nb * N_QUERY * N_KEY
    Bn = B * nb

    idx_host = torch.cat([p["kidx"] + b * NP for b, p in enumerate(preppeds)], dim=0).contiguous()
    k_d = ttnn.from_torch(idx_host, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, dtype=ttnn.uint32)
    p_d = ttnn.from_torch(torch.cat([p["pack"] for p in preppeds], dim=0).contiguous(),
                          layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, dtype=ttnn.bfloat16)
    q_rm = ttnn.from_torch(torch.cat([p["qpack"] for p in preppeds], dim=0).contiguous(),
                           layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, dtype=ttnn.bfloat16)
    q_d = ttnn.to_layout(q_rm, ttnn.TILE_LAYOUT)
    ttnn.deallocate(q_rm)
    m_rm = ttnn.embedding(k_d, p_d)
    ttnn.deallocate(k_d)
    ttnn.deallocate(p_d)
    m_rm3 = ttnn.reshape(m_rm, (Bn, N_KEY, 32))
    m_d = ttnn.to_layout(m_rm3, ttnn.TILE_LAYOUT)
    ttnn.deallocate(m_rm)

    notail = env_flag("TT_BIO_OF3_COMPACT_NOTAIL", False)
    pos_q = ttnn.slice(q_d, [0, 0, 0], [Bn, N_QUERY, 3])
    pos_m = ttnn.slice(m_d, [0, 0, 0], [Bn, N_KEY, 3])
    mq = ttnn.slice(q_d, [0, 0, 3], [Bn, N_QUERY, 4])
    mm = ttnn.slice(m_d, [0, 0, 3], [Bn, N_KEY, 4])
    pm_3d = None
    if notail:
        # Keep scalar masks/distances in [Bn, N_QUERY, N_KEY] (6 MB) instead of [..., 1] (203 MB tile-padded).
        mm_row = ttnn.transpose(mm, -2, -1)
        pm_3d = ttnn.multiply(mq, mm_row)
        ttnn.deallocate(mm_row)
        pm_4d = ttnn.unsqueeze(pm_3d, -1)
    else:
        pm_4d = ttnn.multiply(ttnn.unsqueeze(mq, 2), ttnn.unsqueeze(mm, 1))
    ttnn.deallocate(mq); ttnn.deallocate(mm)
    dlm = ttnn.multiply(ttnn.subtract(ttnn.unsqueeze(pos_q, 2), ttnn.unsqueeze(pos_m, 1)), pm_4d)
    ttnn.deallocate(pos_q); ttnn.deallocate(pos_m)
    dlm_sq = ttnn.square(dlm)
    dist_sq = ttnn.sum(dlm_sq, dim=-1, keepdim=not notail)
    ttnn.deallocate(dlm_sq)
    denom = ttnn.add(dist_sq, 1.0)
    ttnn.deallocate(dist_sq)
    inv_sq = ttnn.reciprocal(denom)
    ttnn.deallocate(denom)

    # Exact 24-bit integer ref_space_uid equality split across three 8-bit bf16 lanes.
    vlm = None
    for ch in (4, 5, 6):
        uq = ttnn.slice(q_d, [0, 0, ch], [Bn, N_QUERY, ch + 1])
        um = ttnn.slice(m_d, [0, 0, ch], [Bn, N_KEY, ch + 1])
        if notail:
            um_row = ttnn.transpose(um, -2, -1)
            diff = ttnn.subtract(uq, um_row)
            ttnn.deallocate(um_row)
        else:
            diff = ttnn.subtract(ttnn.unsqueeze(uq, 2), ttnn.unsqueeze(um, 1))
        ttnn.deallocate(uq); ttnn.deallocate(um)
        eq = ttnn.eqz(diff)
        ttnn.deallocate(diff)
        if vlm is None:
            vlm = ttnn.multiply(eq, pm_3d if notail else pm_4d)
            ttnn.deallocate(eq)
        else:
            vlm2 = ttnn.multiply(vlm, eq)
            ttnn.deallocate(vlm); ttnn.deallocate(eq)
            vlm = vlm2

    cl_l = ttnn.slice(q_d, [0, 0, 16], [Bn, N_QUERY, 32])
    cl_m = ttnn.slice(m_d, [0, 0, 16], [Bn, N_KEY, 32])
    ttnn.deallocate(q_d); ttnn.deallocate(m_d)

    dlm_2d = ttnn.reshape(dlm, (M2, 3))
    inv_u = vlm_u = None
    if notail:
        inv_u = ttnn.unsqueeze(inv_sq, -1)
        vlm_u = ttnn.unsqueeze(vlm, -1)
        inv_2d = ttnn.reshape(inv_u, (M2, 1))
        vlm_2d = ttnn.reshape(vlm_u, (M2, 1))
    else:
        inv_2d = ttnn.reshape(inv_sq, (M2, 1))
        vlm_2d = ttnn.reshape(vlm, (M2, 1))
    pm_2d = ttnn.reshape(pm_4d, (M2, 1))

    def _rafe_pair(wd3, wi1, wv1):
        t0 = ttnn.linear(dlm_2d, wd3, compute_kernel_config=compute_kernel_config)
        t1 = ttnn.multiply(inv_2d, wi1)
        s = ttnn.add_(t0, t1)
        ttnn.deallocate(t1)
        t2 = ttnn.multiply(vlm_2d, wv1)
        s = ttnn.add_(s, t2)
        ttnn.deallocate(t2)
        out = ttnn.multiply(s, vlm_2d)
        ttnn.deallocate(s)
        return out

    p0 = _rafe_pair(w_d3_enc, w_i1_enc, w_v1_enc)
    plm0_2d = _rafe_pair(w_d3_dm, w_i1_dm, w_v1_dm) if want_dm_aux else None
    # unsqueeze/reshape on TILE_LAYOUT can alias storage; only free unique buffers after consumers finish.
    ttnn.deallocate(dlm)
    _freed = set()
    for _t in (inv_2d, vlm_2d, inv_u, vlm_u, inv_sq, vlm):
        if _t is not None and _t.is_allocated():
            _a = _t.buffer_address()
            if _a not in _freed:
                _freed.add(_a)
                ttnn.deallocate(_t)

    cl_lm = ttnn.add(ttnn.unsqueeze(cl_l, 2), ttnn.unsqueeze(cl_m, 1))
    ttnn.deallocate(cl_l); ttnn.deallocate(cl_m)
    cl_lm_2d = ttnn.reshape(cl_lm, (M2, 16))
    plm = ttnn.add_(p0, cl_lm_2d)
    ttnn.deallocate(cl_lm)
    _plm2 = ttnn.multiply(plm, pm_2d)
    ttnn.deallocate(plm)
    plm = _plm2
    h = ttnn.relu(plm)
    for i, (wt, bt) in enumerate(mlp):
        h2 = ttnn.linear(h, wt, bias=bt, activation="relu" if i < 2 else None,
                         compute_kernel_config=compute_kernel_config)
        ttnn.deallocate(h)
        h = h2
    plm = ttnn.add_(plm, h)
    ttnn.deallocate(h)
    _plm2 = ttnn.multiply(plm, pm_2d)
    ttnn.deallocate(plm)
    plm = ttnn.reshape(_plm2, (B, nb, N_QUERY, N_KEY, 16))

    # Derive mask_trunked (pm * valid) and attention mask_bias on device (saves 15.6 MB H2D).
    if notail:
        if pm_4d.is_allocated() and pm_4d.buffer_address() != pm_3d.buffer_address():
            ttnn.deallocate(pm_4d)
        pm_4d_s = ttnn.reshape(pm_3d, (B, nb, N_QUERY, N_KEY))
        valid_4d = ttnn.transpose(valid_B, -2, -1)  # [B, nb, 1, N_KEY]
        pm_tr_4d = ttnn.multiply(pm_4d_s, valid_4d)
        ttnn.deallocate(pm_3d); ttnn.deallocate(valid_4d)
        mb_1 = ttnn.subtract(pm_tr_4d, 1.0)
        mb_2 = ttnn.multiply(mb_1, 1.0e9)
        ttnn.deallocate(mb_1)
        mb_B = ttnn.unsqueeze(mb_2, 2)  # [B, nb, 1, N_QUERY, N_KEY]
        dm_aux_list = None
        if want_dm_aux:
            plm0_5d = ttnn.reshape(plm0_2d, (B, nb, N_QUERY, N_KEY, 16))
            dm_aux_list = []
            for k in range(B):
                pm_k = _fold_row(pm_tr_4d, k, B)
                dm_aux_list.append(dict(
                    plm0_d=_fold_row(plm0_5d, k, B),
                    pm_d=ttnn.unsqueeze(pm_k, -1),
                    mb_d=_fold_row(mb_B, k, B),
                ))
            ttnn.deallocate(plm0_5d)
        ttnn.deallocate(pm_tr_4d)
        return plm, mb_B, dm_aux_list

    pm_5d = ttnn.reshape(pm_4d, (B, nb, N_QUERY, N_KEY, 1))
    valid_5d = ttnn.unsqueeze(valid_B, 2)  # [B, nb, 1, N_KEY, 1]
    pm_tr_5d = ttnn.multiply(pm_5d, valid_5d)
    ttnn.deallocate(pm_4d)
    mb_1 = ttnn.subtract(pm_tr_5d, 1.0)
    mb_2 = ttnn.multiply(mb_1, 1.0e9)
    ttnn.deallocate(mb_1)
    mb_B = ttnn.permute(mb_2, (0, 1, 4, 2, 3))  # [B, nb, 1, N_QUERY, N_KEY]
    ttnn.deallocate(mb_2)

    dm_aux_list = None
    if want_dm_aux:
        plm0_5d = ttnn.reshape(plm0_2d, (B, nb, N_QUERY, N_KEY, 16))
        dm_aux_list = []
        for k in range(B):
            dm_aux_list.append(dict(
                plm0_d=_fold_row(plm0_5d, k, B),
                pm_d=_fold_row(pm_tr_5d, k, B),
                mb_d=_fold_row(mb_B, k, B),
            ))
        ttnn.deallocate(plm0_5d)
    ttnn.deallocate(pm_tr_5d)
    return plm, mb_B, dm_aux_list


def prep_input_atom_encoder_raw(sd: dict, features: dict, aux: dict, precomputed=None) -> dict:
    """Pure-host prep for device pair-embed + atom_pair_completion (TT_BIO_OF3_DEV_APC=1).
    Avoids CPU ref_atom_embed pair linears (45 ms/f) and CPU 3-layer pair_mlp (112 ms/f)."""
    enc = _sub(sd, "input_embedder.atom_attn_enc")
    rafe = _sub(enc, "ref_atom_feature_embedder")
    atom_mask = aux["atom_mask"]
    n_atom, nb, NP = aux["n_atom"], aux["nb"], aux["NP"]
    if precomputed is None:
        singles, (dlm, vlm, inv_sq_dists) = ref_atom_inputs(features)
    else:
        singles, (dlm, vlm, inv_sq_dists) = precomputed
    names = ("linear_ref_pos", "linear_ref_charge", "linear_ref_mask",
             "linear_ref_element", "linear_ref_atom_chars")
    cl = sum(_lin(x, rafe, n) for x, n in zip(singles, names))
    cl_r = cl.relu()
    lm_a = torch.cat([cl_r @ enc["linear_l.weight"].t().float(),
                      cl_r @ enc["linear_m.weight"].t().float()], dim=-1)
    cl_l_a, cl_m_a, pair_mask = convert_single_rep_to_blocks(
        ql=lm_a, n_query=N_QUERY, n_key=N_KEY, atom_mask=atom_mask)
    c_p = enc["linear_l.weight"].shape[0]
    raw8 = torch.zeros(nb, N_QUERY, N_KEY, 8, dtype=torch.bfloat16)
    raw8[..., 0:3] = dlm.to(torch.bfloat16)
    raw8[..., 3:4] = inv_sq_dists.to(torch.bfloat16)
    raw8[..., 4:5] = vlm.to(torch.bfloat16)
    a_pad = torch.zeros(1, NP, 128)
    a_pad[0, :n_atom] = cl
    atom_mask_col = torch.zeros(1, NP, 1)
    atom_mask_col[0, :n_atom, 0] = atom_mask
    valid = (~aux["invalid_mask"]).float().reshape(1, nb, N_KEY, 1)
    mask_bias = (1e9 * (aux["mask_trunked"] - 1)).reshape(1, nb, 1, N_QUERY, N_KEY)
    kidx = aux["key_block_idxs"].reshape(1, nb * N_KEY).to(torch.int32)
    return dict(
        dev_apc=True,
        raw8=raw8,
        cl_l=cl_l_a[..., :c_p].to(torch.bfloat16).contiguous(),
        cl_m=cl_m_a[..., c_p:].to(torch.bfloat16).contiguous(),
        pm=pair_mask.unsqueeze(-1).to(torch.bfloat16).contiguous(),
        a_pad=a_pad, atom_mask_col=atom_mask_col,
        valid=valid, mask_bias=mask_bias, kidx=kidx)


def _exec_dev_apc_plm(dev, compute_kernel_config, sd: dict, preppeds: list, nb: int):
    w = _dev_apc_weights(dev, sd)
    if w is None:
        return None
    w_raw_d, mlp = w
    B = len(preppeds)
    from .tenstorrent import upload
    # Avoid 32x-64x host tile-padding on trailing dim=1 and broadcast dim=1 axes.
    raw_rm = ttnn.from_torch(
        torch.stack([p["raw8"] for p in preppeds], dim=0).reshape(B * nb * N_QUERY, N_KEY, 8).contiguous(),
        layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, dtype=ttnn.bfloat16)
    raw_B = ttnn.to_layout(raw_rm, ttnn.TILE_LAYOUT)
    ttnn.deallocate(raw_rm)
    pm_2d = ttnn.from_torch(
        torch.stack([p["pm"] for p in preppeds], dim=0).reshape(B * nb * N_QUERY, N_KEY).contiguous(),
        layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
    pm_B = ttnn.unsqueeze(pm_2d, -1)
    cl_l_3d = ttnn.from_torch(
        torch.stack([p["cl_l"] for p in preppeds], dim=0).reshape(B * nb, N_QUERY, 16).contiguous(),
        layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
    cl_l_B = ttnn.unsqueeze(cl_l_3d, 2)
    cl_m_3d = ttnn.from_torch(
        torch.stack([p["cl_m"] for p in preppeds], dim=0).reshape(B * nb, N_KEY, 16).contiguous(),
        layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
    cl_m_B = ttnn.unsqueeze(cl_m_3d, 1)
    M2_p0 = B * nb * N_QUERY * N_KEY
    raw_2d = ttnn.reshape(raw_B, (M2_p0, 8))
    p0 = ttnn.linear(raw_2d, w_raw_d, compute_kernel_config=compute_kernel_config)
    ttnn.deallocate(raw_B)
    cl_lm = ttnn.add(cl_l_B, cl_m_B)
    ttnn.deallocate(cl_l_B)
    ttnn.deallocate(cl_m_B)
    # 2D [B*nb*NQ*NK, C] avoids ttnn.linear 3D batched loop (187 ms -> 11 ms at B=6).
    M2 = B * nb * N_QUERY * N_KEY
    p0_2d = ttnn.reshape(p0, (M2, 16))
    cl_lm_2d = ttnn.reshape(cl_lm, (M2, 16))
    plm = ttnn.add(p0_2d, cl_lm_2d)
    ttnn.deallocate(p0)
    ttnn.deallocate(cl_lm)
    pm_2d_col = ttnn.reshape(pm_B, (M2, 1))
    _plm2 = ttnn.multiply(plm, pm_2d_col)
    ttnn.deallocate(plm)
    plm = _plm2
    h = ttnn.relu(plm)
    for i, (wt, bt) in enumerate(mlp):
        h2 = ttnn.linear(h, wt, bias=bt, activation="relu" if i < 2 else None,
                         compute_kernel_config=compute_kernel_config)
        ttnn.deallocate(h)
        h = h2
    plm = ttnn.add_(plm, h)
    ttnn.deallocate(h)
    _plm2 = ttnn.multiply(plm, pm_2d_col)
    ttnn.deallocate(plm)
    plm = _plm2
    ttnn.deallocate(pm_B)
    return ttnn.reshape(plm, (B, nb, N_QUERY, N_KEY, 16))


def exec_input_atom_encoder(dev, compute_kernel_config, sd: dict, prepped: dict,
                            aux: dict, at=None) -> torch.Tensor:
    """Device + final token-aggregation half of ``run_input_atom_encoder``."""
    enc = _sub(sd, "input_embedder.atom_attn_enc")
    atom_mask = aux["atom_mask"]
    n_atom, nb, NP = aux["n_atom"], aux["nb"], aux["NP"]
    at = at or input_atom_transformer(compute_kernel_config, sd)

    from .tenstorrent import upload

    def ft(x):
        return upload(x if x.dtype == torch.bfloat16 else x.float(), ttnn.bfloat16, dev)

    kidx_tt = ttnn.from_torch(prepped["kidx"], layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                              dtype=ttnn.uint32)
    a_d = ft(prepped["a_pad"])
    ql_d = at(a_d, ttnn.clone(a_d), ft(prepped["plm"].unsqueeze(0)),
              ttnn.unsqueeze(ft(prepped["atom_mask_col"].squeeze(-1)), -1),
              kidx_tt, ttnn.unsqueeze(ft(prepped["valid"].squeeze(-1)), -1),
              ft(prepped["mask_bias"]), n_atom, NP, nb, kidx_host=prepped["kidx"])
    if env_flag(DEVICE_REF_ATOM, False):
        # The aggregation head on the card. `linear_q.0.weight` is 0.74055 % of the model's
        # squared gradient norm on its own -- the single heaviest of the seventeen tensors
        # READABLE_MASS.json files as HOST_APPLIED -- and it is the last op of this leg, so
        # moving it moves the `ttnn.to_torch` with it: `ai` [n_token, 384] comes back instead
        # of `ql` [n_atom, 128], which is the smaller transfer on every real target.
        from .openfold3 import AtomEncoderTokenHead

        n_token = aux["atom_to_token_mean"].shape[0]
        head = AtomEncoderTokenHead(_sub(enc, "linear_q"), compute_kernel_config)
        amc_na = torch.zeros(1, n_atom, 1)
        amc_na[0, :, 0] = atom_mask
        ai_d = head(ql_d, ft(amc_na), ft(aux["atom_to_token_mean"].unsqueeze(0)))
        ai = ttnn.to_torch(ai_d).float().reshape(n_token, 384)
        ttnn.deallocate(ai_d)
        ttnn.deallocate(ql_d)
        return ai

    ql = ttnn.to_torch(ql_d).float().reshape(n_atom, 128)
    ttnn.deallocate(ql_d)

    lq_w = _sub(enc, "linear_q")["0.weight"]
    q = F.linear(ql * atom_mask[:, None], lq_w.float()).relu()
    ai = aux["atom_to_token_mean"] @ q
    return ai


def _fold_row(t, k: int, B: int):
    """Fold ``k``'s own copy of a ``[B, ...]`` device tensor. A full-range ttnn.slice is the
    input itself, so at B=1 freeing the source would free the row too: clone instead."""
    if B == 1:
        return ttnn.clone(t)
    shape = list(t.shape)
    return ttnn.slice(t, [k] + [0] * (len(shape) - 1), [k + 1] + shape[1:])


def exec_input_atom_encoder_many(dev, compute_kernel_config, sd: dict, preppeds: list,
                                 auxs: list, at=None, want_dm_aux: bool = False):
    """Batched ``exec_input_atom_encoder`` across B folds sharing ``(NP, nb)``.
    Runs one ``[B, NP, 128]`` ``input_atom_transformer`` forward + one host readback
    instead of B sequential calls + B syncs. Falls back per-fold if shapes differ."""
    B = len(preppeds)
    compact = bool(preppeds) and preppeds[0].get("compact_apc")
    if (B <= 1 and not compact) or env_flag(DEVICE_REF_ATOM, False):
        return [exec_input_atom_encoder(dev, compute_kernel_config, sd, p, a, at=at)
                for p, a in zip(preppeds, auxs)]
    NP, nb = auxs[0]["NP"], auxs[0]["nb"]
    if any(a["NP"] != NP or a["nb"] != nb for a in auxs[1:]):
        return [exec_input_atom_encoder(dev, compute_kernel_config, sd, p, a, at=at)
                for p, a in zip(preppeds, auxs)]
    enc = _sub(sd, "input_embedder.atom_attn_enc")
    at = at or input_atom_transformer(compute_kernel_config, sd)
    from .tenstorrent import upload

    def ft(x):
        return upload(x if x.dtype == torch.bfloat16 else x.float(), ttnn.bfloat16, dev)

    a_pad_B = ft(torch.cat([p["a_pad"] for p in preppeds], dim=0))
    amc_B = ttnn.unsqueeze(ft(torch.cat([p["atom_mask_col"].squeeze(-1) for p in preppeds], dim=0)), -1)
    valid_B = ttnn.unsqueeze(ft(torch.cat([p["valid"].squeeze(-1) for p in preppeds], dim=0)), -1)
    dm_aux_list = None
    if preppeds[0].get("compact_apc"):
        res_c = _exec_compact_dev_plm(dev, compute_kernel_config, sd, preppeds, nb, NP, valid_B,
                                      want_dm_aux=want_dm_aux)
        if res_c is None:
            raise RuntimeError("compact_apc weights unsupported (bias present)")
        plm_B, mb_B, dm_aux_list = res_c
    elif preppeds[0].get("dev_apc"):
        plm_B = _exec_dev_apc_plm(dev, compute_kernel_config, sd, preppeds, nb)
        mb_B = ft(torch.cat([p["mask_bias"] for p in preppeds], dim=0))
    else:
        plm_B = ft(torch.stack([p["plm"] for p in preppeds], dim=0))
        mb_B = ft(torch.cat([p["mask_bias"] for p in preppeds], dim=0))
    if B == 1:
        # The list form takes the batched superset build, whose full-range slice of the mask
        # bias is the bias itself: freeing that slice frees the input.
        kidx_host = preppeds[0]["kidx"]
        kidx = ttnn.from_torch(kidx_host, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, dtype=ttnn.uint32)
    else:
        kidx = kidx_host = [p["kidx"] for p in preppeds]
    s_pad_B = ttnn.clone(a_pad_B)
    ql_d = at(a_pad_B, s_pad_B, plm_B, amc_B, kidx, valid_B,
              mb_B, NP, NP, nb, kidx_host=kidx_host)
    n_tok0 = int(auxs[0]["atom_to_token_mean"].shape[0])
    use_dev_lq = (
        env_flag("TT_BIO_OF3_DEV_LQ", DEV_LQ)
        and all(int(a["atom_to_token_mean"].shape[0]) == n_tok0 for a in auxs[1:])
        and n_tok0 % 32 == 0 and NP % 32 == 0
    )
    if use_dev_lq:
        from . import sparse_bmm as _sbmm
        lq_key = (id(dev), "of3_ie_lq_w", int(_sub(enc, "linear_q")["0.weight"].data_ptr()))
        w_cache = globals().setdefault("_IE_LQ_W_CACHE", {})
        w_q_d = w_cache.get(lq_key)
        if w_q_d is None:
            w_q_d = ttnn.from_torch(
                _sub(enc, "linear_q")["0.weight"].t().contiguous(),
                layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
            w_cache[lq_key] = w_q_d
        ql_m = ttnn.multiply(ql_d, amc_B)
        ttnn.deallocate(ql_d)
        q_d = ttnn.linear(ql_m, w_q_d, activation="relu",
                          compute_kernel_config=compute_kernel_config)
        ttnn.deallocate(ql_m)
        mean_parts = []
        for aux in auxs:
            mk = aux["atom_to_token_mean"].float()
            na = int(aux["n_atom"])
            if NP > na:
                mk = F.pad(mk, (0, NP - na), value=0.0)
            mean_parts.append(mk)
        mean_st = torch.stack(mean_parts, dim=0)
        sp_buf, sp_ks = _sbmm.window_starts(mean_st)
        ai_d = None
        if sp_buf is not None:
            wc = _sbmm.pack_windows(mean_st, sp_buf, sp_ks)
            wc_d = ttnn.from_torch(wc, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            st_d = ttnn.from_torch(sp_buf, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            ai_d = _sbmm.sparse_bmm(wc_d, q_d, st_d, sp_ks, compute_kernel_config=compute_kernel_config)
            ttnn.deallocate(wc_d); ttnn.deallocate(st_d)
        if ai_d is None:
            m_d = ttnn.from_torch(mean_st, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            ai_d = ttnn.matmul(m_d, q_d, compute_kernel_config=compute_kernel_config)
            ttnn.deallocate(m_d)
        ttnn.deallocate(q_d)
        ai_B = ttnn.to_torch(ai_d).float().reshape(B, n_tok0, 384)
        ttnn.deallocate(ai_d)
        for t in (a_pad_B, s_pad_B, plm_B, amc_B, valid_B, mb_B):
            ttnn.deallocate(t)
        ais = [ai_B[k] for k in range(B)]
    else:
        ql_B = ttnn.to_torch(ql_d).float().reshape(B, NP, 128)
        for t in (ql_d, a_pad_B, s_pad_B, plm_B, amc_B, valid_B, mb_B):
            ttnn.deallocate(t)
        lq_w = _sub(enc, "linear_q")["0.weight"].float()
        if env_flag("TT_BIO_OF3_BATCH_LQ", False):
            am_pad = torch.zeros(B, NP, 1, dtype=ql_B.dtype)
            for k, aux in enumerate(auxs):
                na = aux["n_atom"]
                am_pad[k, :na, 0] = aux["atom_mask"]
            q_B = F.linear(ql_B * am_pad, lq_w).relu()
            ais = [aux["atom_to_token_mean"] @ q_B[k, :aux["n_atom"]] for k, aux in enumerate(auxs)]
        else:
            ais = []
            for k, aux in enumerate(auxs):
                n_atom = aux["n_atom"]
                q = F.linear(ql_B[k, :n_atom] * aux["atom_mask"][:, None], lq_w).relu()
                ais.append(aux["atom_to_token_mean"] @ q)
    if want_dm_aux:
        return ais, dm_aux_list
    return ais


def run_input_atom_encoder(dev, compute_kernel_config, sd: dict, features: dict,
                           aux: dict, at=None) -> torch.Tensor:
    """Input-embedder atom-encoder leg -> ``ai`` [n_token, 384]."""
    prepped = prep_input_atom_encoder(sd, features, aux)
    return exec_input_atom_encoder(dev, compute_kernel_config, sd, prepped, aux, at=at)
