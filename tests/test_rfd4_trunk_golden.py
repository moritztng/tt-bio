"""RFD4-Proteina trunk modules on the card against rfd4-ref's goldens: the RELEASED flow weights and the
inputs upstream itself fed each module (`state/rfd4/goldens/INDEX.json`, feature `unconditional_128`, seed 0,
CPU fp32, upstream 2db07bb4).

Weights: `flow_trunk.pt`, the `nn.` trunk tensors of `rfd4_proteina_flow-ema.ckpt` with the PEFT LoRA on
`to_qkv` / `to_out_node` merged exactly (W = base + (alpha / r) B A, alpha 64, r 32). Release dims: 14 blocks,
token 768, 12 heads, pair 384, cond 256.

Each golden is graded three ways:
* the float64 host reference (`rfd4_reference`) on the golden's input against the golden's output, which
  checks the transcription on trained weights;
* the card against the golden;
* the card against the same chain at bf16-mixed (bf16 weights, bf16 op boundaries, fp32 residual streams),
  the floor, which is what a bf16-mixed GPU computes.
The golden's 100 tokens are bucketed to 128 (padding masked); only real tokens are graded.

Run: RFD4_GOLDENS=~/rfd4-goldens TT_VISIBLE_DEVICES=<card> python3 -m pytest tests/test_rfd4_trunk_golden.py
"""
import os
from pathlib import Path

import pytest
import torch
import ttnn

from tt_bio import tenstorrent as T
from tt_bio.rfd4 import trunk as TR

import rfd4_reference as REF

ROOT = Path(os.environ.get("RFD4_GOLDENS", Path.home() / "rfd4-goldens"))
FEATURE = ROOT / "unconditional_128"
WEIGHTS = ROOT / "trunk-weights" / "flow_trunk.pt"
HEADS = 12
BUCKET = 32
BAR = 5e-2
FLOOR_FACTOR = 3.0
REF_BAR = 1e-4  # float64 transcription vs upstream's own fp32 run
#: The Blackhole levers that compute matmuls at LoFi on bfp8 activations. They were promoted on a design-quality grade
#: (n=64 and n=128 binder grades), not on parity with bf16 arithmetic, and a bf16 floor cannot model them: on the
#: released 14x6 trunk at p150a they alone move s from 6.7e-3 to 1.88e-2 and z from 1.46e-2 to 2.5e-2 (floors 3.0e-3
#: and 7.0e-3). The floor arm therefore runs without them; the served set is held to SERVED_BAR instead.
BH_LOSSY_LEVERS = ("tok_mmgate_lofi_b8", "pair_block_lofi", "pair_block_lofi_h2")
SERVED_BAR = 3.5e-2  # the served set against float64; measured on p150a: s 1.88e-2, z 2.5e-2 to 2.7e-2

pytestmark = pytest.mark.skipif(not (FEATURE.is_dir() and WEIGHTS.is_file()),
                                reason=f"rfd4-ref goldens / merged weights not under {ROOT}")

BLOCKS = [1, 13]
PAIR_UPDATES = [0, 4, 8, 12]


@pytest.fixture(scope="module")
def weights():
    return {k: v.double() for k, v in torch.load(WEIGHTS, map_location="cpu", weights_only=False)["weights"].items()}


def _golden(name):
    d = torch.load(FEATURE / name, map_location="cpu", weights_only=False)
    return [a.double() if a.is_floating_point() else a.double() for a in d["args"]], d["output"].double()


def _pad(t, n, dims):
    for d in dims:
        pad = [0, 0] * (t.dim() - 1 - d) + [0, n - t.shape[d]]
        t = torch.nn.functional.pad(t, pad)
    return t


def _bucket(n):
    return -(-n // BUCKET) * BUCKET


def _dev(t, dev, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t.to(torch.float32).contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _rel(a, b):
    return ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item()


def _pcc(a, b):
    return torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()


#: The token-side weights `tok_w8` stores as bfp8 (`rfd4.trunk._token_weights`).
TOK_W8 = ("swish_linear.0.weight", "linear_out.weight", "to_qkv.weight", "to_g.weight", "to_out_node.weight")


def _bfp8(w):
    """The value a bfp8 tile of `w` holds, laid out as the card stores it (transposed: a block runs along outputs)."""
    t = ttnn.from_torch(w.t().float().contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(t).double().t()


def _floor_weights(w, levers):
    """The floor's weights: bf16, and bfp8 where `levers` puts the card on bfp8 weights, so the floor runs the
    precision recipe the module runs and a graded weight-format lever is not read as an arithmetic error."""
    w8 = "tok_w8" in levers
    return {k: _bfp8(v) if w8 and k.endswith(TOK_W8) else REF.bf16(v) for k, v in w.items()}


def _sub(w, prefix):
    p = prefix + "."
    return {k[len(p):]: v for k, v in w.items() if k.startswith(p)}


def _grade(name, got, ref64, floor, golden, m):
    g, r, f, o = (t[m] for t in (got, ref64, floor, golden))
    ref_err, err, floor_err, vs_floor, pcc = _rel(r, o), _rel(g, o), _rel(f, o), _rel(g, f), _pcc(g, o)
    print(f"\n{name}: device {err:.3e} vs golden (pcc {pcc:.6f}), bf16-mixed floor {floor_err:.3e}, "
          f"device vs floor {vs_floor:.3e}, float64 ref vs golden {ref_err:.2e}")
    assert ref_err < REF_BAR, f"{name}: the float64 reference is {ref_err:.2e} from upstream's fp32 golden"
    assert err < BAR, f"{name} {err:.3e} over the {BAR} bar"
    assert err < FLOOR_FACTOR * max(floor_err, 1e-4), f"{name} {err:.3e} over {FLOOR_FACTOR}x its floor {floor_err:.3e}"
    return err


@pytest.mark.device
@pytest.mark.parametrize("layer", BLOCKS)
def test_golden_trunk_block(weights, layer):
    dev = T.get_device()
    (x, z, cond, mask), out = _golden(f"MultiheadAttnAndTransition__nn_transformer_layers_{layer}__call0.pt")
    wl = _sub(weights, f"transformer_layers.{layer}")
    wb = _floor_weights(wl, T._LEVERS)
    mask = mask.double()
    ref64 = REF.trunk_block(wl, x, z, cond, mask, HEADS)
    floor = REF.trunk_block(wb, x, z, cond, mask, HEADS, "", REF.bf16_mixed)
    n = _bucket(x.shape[1])
    xp, zp, cp, mp = _pad(x, n, [1]), _pad(z, n, [1, 2]), _pad(cond, n, [1]), _pad(mask, n, [1])
    mod = TR.TrunkBlock(T.WeightScope({k: v.float() for k, v in wl.items()}), TR.compute_kernel_config(), HEADS,
                        residual_dtype=ttnn.float32)
    tok, bias, _, _, res_tok, _ = TR.trunk_masks(mp, dev, residual_dtype=ttnn.float32)
    got = ttnn.to_torch(mod(_dev(xp, dev, ttnn.float32), _dev(zp, dev), _dev(cp, dev), tok, bias, res_tok)).double()
    m = mask.bool()
    _grade(f"golden block {layer}", got[:, :x.shape[1]], ref64, floor, out, m)


@pytest.mark.device
@pytest.mark.parametrize("layer", PAIR_UPDATES)
def test_golden_pair_update(weights, layer):
    dev = T.get_device()
    (x, z, mask), out = _golden(f"PairReprUpdate__nn_pair_update_layers_{layer}__call0.pt")
    p = f"pair_update_layers.{layer}"
    wl = {k: v for k, v in weights.items() if k.startswith(p + ".")}
    wb = _floor_weights(wl, T._LEVERS)
    mask = mask.double()
    ref64 = REF.pair_update(wl, p, x, z, mask)
    floor = REF.pair_update(wb, p, x, z, mask, REF.bf16_mixed)
    n = _bucket(x.shape[1])
    xp, zp, mp = _pad(x, n, [1]), _pad(z, n, [1, 2]), _pad(mask, n, [1])
    mod = TR.PairUpdate(T.WeightScope({k[len(p) + 1:]: v.float() for k, v in wl.items()}), TR.compute_kernel_config(),
                        residual_dtype=ttnn.float32)
    tok, _, pair, pair_c, _, res_pair_c = TR.trunk_masks(mp, dev, residual_dtype=ttnn.float32)
    got = ttnn.to_torch(mod(_dev(xp, dev), _dev(zp, dev, ttnn.float32), tok, pair, pair_c, res_pair_c)).double()
    k = x.shape[1]
    pm = (mask[:, :, None] * mask[:, None, :]).bool()
    _grade(f"golden pair update {layer}", got[:, :k, :k], ref64, floor, out, pm)


@pytest.mark.device
def test_golden_chain_blocks_1_to_12(weights):
    """Twelve released blocks and six pair updates (2, 4, .., 12) chained on the card, from block 1's golden
    input to block 13's: upstream's x and z entering block 13 are the outputs of exactly this chain within
    one pass, so this grades the stack on trained weights with the fp32 streams the release config keeps."""
    dev = T.get_device()
    (x, z, cond, mask), _ = _golden("MultiheadAttnAndTransition__nn_transformer_layers_1__call0.pt")
    (x13, z13, cond13, _), _ = _golden("MultiheadAttnAndTransition__nn_transformer_layers_13__call0.pt")
    assert torch.equal(cond, cond13), "blocks 1 and 13 read the same cond within a pass"
    mask = mask.double()
    k, n = x.shape[1], _bucket(x.shape[1])
    ckc = TR.compute_kernel_config()
    masks = TR.trunk_masks(_pad(mask, n, [1]), dev, residual_dtype=ttnn.float32)
    tok, bias, pair, pair_c, res_tok, res_pair_c = masks
    s = _dev(_pad(x, n, [1]), dev, ttnn.float32)
    zt = _dev(_pad(z, n, [1, 2]), dev, ttnn.float32)
    ct = _dev(_pad(cond, n, [1]), dev)
    wb = _floor_weights(weights, T._LEVERS)
    fs, fz = x, z
    for i in range(1, 13):
        blk = TR.TrunkBlock(T.WeightScope({kk: v.float() for kk, v in _sub(weights, f"transformer_layers.{i}").items()}),
                            ckc, HEADS, residual_dtype=ttnn.float32)
        zb = ttnn.typecast(zt, ttnn.bfloat16)
        s_new = blk(s, zb, ct, tok, bias, res_tok)
        ttnn.deallocate(zb)
        ttnn.deallocate(s)
        s = s_new
        fs = REF.trunk_block(_sub(wb, f"transformer_layers.{i}"), fs, fz, cond, mask, HEADS, "", REF.bf16_mixed)
        if i % 2 == 0:
            p = f"pair_update_layers.{i}"
            pu = TR.PairUpdate(T.WeightScope({kk[len(p) + 1:]: v.float() for kk, v in weights.items()
                                              if kk.startswith(p + ".")}), ckc, residual_dtype=ttnn.float32)
            z_new = pu(s, zt, tok, pair, pair_c, res_pair_c)
            ttnn.deallocate(zt)
            zt = z_new
            fz = REF.pair_update(wb, p, fs, fz, mask, REF.bf16_mixed)
    got_s = ttnn.to_torch(s).double()[:, :k]
    got_z = ttnn.to_torch(zt).double()[:, :k, :k]
    m, pm = mask.bool(), (mask[:, :, None] * mask[:, None, :]).bool()
    for name, g, f, o, mm in (("s", got_s, fs, x13, m), ("z", got_z, fz, z13, pm)):
        err, ferr, vf, pcc = _rel(g[mm], o[mm]), _rel(f[mm], o[mm]), _rel(g[mm], f[mm]), _pcc(g[mm], o[mm])
        print(f"\ngolden chain 1..12 {name}: device {err:.3e} vs golden (pcc {pcc:.6f}), bf16-mixed floor "
              f"{ferr:.3e}, device vs floor {vf:.3e}")
        assert err < BAR, f"chain {name} {err:.3e} over the {BAR} bar"
        assert err < FLOOR_FACTOR * max(ferr, 1e-4), f"chain {name} {err:.3e} over {FLOOR_FACTOR}x floor {ferr:.3e}"


@pytest.mark.device
def test_released_trunk_14x6_recycles(weights, monkeypatch):
    """The released trunk, all 14 blocks and 7 pair updates with its trained recycle projections, run 6 times
    (the first band of thinking_medium) on the card, against the float64 reference on the host. The goldens
    hold one pass, so this one grades against float64 directly. Inputs are golden-scale: block 1's golden
    input stands in for s_init / z_init and its cond is read every cycle (upstream recomputes cond per cycle
    with the remaining-pass count; that changes the values, not the arithmetic graded here).

    Two runs: the served lever set against `SERVED_BAR`, then, on Blackhole without `BH_LOSSY_LEVERS`, against the
    3x bf16-mixed floor."""
    dev = T.get_device()
    (x, z, cond, mask), _ = _golden("MultiheadAttnAndTransition__nn_transformer_layers_1__call0.pt")
    mask = mask.double()
    cycles = 6
    k, n = x.shape[1], _bucket(x.shape[1])
    ref_s, ref_z = REF.trunk(weights, x, z, [cond] * cycles, mask, 14, n_heads=HEADS)
    m, pm = mask.bool(), (mask[:, :, None] * mask[:, None, :]).bool()

    def run():
        mod = TR.Trunk(T.WeightScope({kk: v.float() for kk, v in weights.items()}), TR.compute_kernel_config(), 14,
                       HEADS, residual_dtype=ttnn.float32)
        masks = TR.trunk_masks(_pad(mask, n, [1]), dev, residual_dtype=ttnn.float32)
        ct = _dev(_pad(cond, n, [1]), dev)
        s, zt = mod(_dev(_pad(x, n, [1]), dev, ttnn.float32), _dev(_pad(z, n, [1, 2]), dev, ttnn.float32),
                    [ct] * cycles, masks)
        return mod, masks, (ttnn.to_torch(s).double()[:, :k], ttnn.to_torch(zt).double()[:, :k, :k])

    _, _, served = run()
    for name, g, r, mm in (("s", served[0], ref_s, m), ("z", served[1], ref_z, pm)):
        err, pcc = _rel(g[mm], r[mm]), _pcc(g[mm], r[mm])
        print(f"\nreleased trunk 14x6 served {name}: device {err:.3e} vs float64 (pcc {pcc:.6f})")
        assert err < SERVED_BAR, f"14x6 served {name} {err:.3e} over the {SERVED_BAR} bar"

    if not T.is_wormhole():
        monkeypatch.setenv("TT_BIO_LEVERS", ",".join(f"-{name}" for name in BH_LOSSY_LEVERS))
    mod, masks, got = run()
    wb = _floor_weights(weights, mod._levers)
    # The floor runs the recipe the card runs: bfp8 weights where a lever stores them so, and a bfp8 pair stream
    # where the module's own `pair_dtype` says this (padded) call keeps z in bfloat8_b.
    fl_rnd = REF.with_bfp8_z(REF.bf16_mixed) if mod.pair_dtype(masks) == ttnn.bfloat8_b else REF.bf16_mixed
    fl_s, fl_z = REF.trunk(wb, x, z, [cond] * cycles, mask, 14, n_heads=HEADS, rnd=fl_rnd)
    for name, g, f, r, mm in (("s", got[0], fl_s, ref_s, m), ("z", got[1], fl_z, ref_z, pm)):
        err, ferr, vf, pcc = _rel(g[mm], r[mm]), _rel(f[mm], r[mm]), _rel(g[mm], f[mm]), _pcc(g[mm], r[mm])
        print(f"\nreleased trunk 14x6 {name}: device {err:.3e} vs float64 (pcc {pcc:.6f}), bf16-mixed floor "
              f"{ferr:.3e}, device vs floor {vf:.3e}")
        assert err < BAR, f"14x6 {name} {err:.3e} over the {BAR} bar"
        assert err < FLOOR_FACTOR * max(ferr, 1e-4), f"14x6 {name} {err:.3e} over {FLOOR_FACTOR}x floor {ferr:.3e}"
