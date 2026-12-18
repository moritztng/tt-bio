#!/usr/bin/env python3
"""Per-zone cycle profile of q128_noq_bt8_tri AND total kernel_main wall on TRISC2 (PACK)."""
import shutil, sys, time, statistics as st
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, sdpa_generic as SG

def make_dir():
    dst = Path("/tmp/sdpa_zprobe_v2")
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(SG.qkv_fused_kernel_dir(), dst)
    shutil.copytree(SG._kdir() / "compute", dst / "compute", dirs_exist_ok=True)
    # Patch reader for NO_Q_SUBBLOCK_PUSH
    rd_path = dst / "dataflow/reader_interleaved.cpp"
    rd = rd_path.read_text()
    old = "constexpr bool use_q_subblock_push = (q_num_subblocks > 1);"
    rd = rd.replace(old, "#ifdef NO_Q_SUBBLOCK_PUSH\n    constexpr bool use_q_subblock_push = false;\n#else\n    constexpr bool use_q_subblock_push = (q_num_subblocks > 1);\n#endif", 1)
    rd_path.write_text(rd)

    # Patch compute_common.hpp to stamp wall clock on TRISC_PACK
    cc = dst / "compute/compute_common.hpp"
    src = cc.read_text()
    anchor = "ALWI void sdpa_reduce_copy_tile_to_dst_init_short"
    helper = """
#ifdef TRISC_PACK
static uint32_t g_zts[24];
static uint32_t g_zn = 0;
ALWI void _zstamp() {
    TTI_STALLWAIT(p_stall::STALL_SYNC, p_stall::PACK);
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    if (g_zn < 24) g_zts[g_zn++] = clk[0];
}
#define ZSTAMP() PACK(_zstamp())
#else
#define ZSTAMP()
#endif
"""
    src = src.replace(anchor, helper + anchor, 1)

    sc = dst / "compute/sdpa.cpp"
    ss = sc.read_text()
    ss = ss.replace("mm_init(cb_q_in, cb_k_in, cb_out);", "PACK(g_zn = 0); ZSTAMP(); mm_init(cb_q_in, cb_k_in, cb_out); ZSTAMP();", 1)
    sc.write_text(ss)

    for needle, after in [
        ("true /*transpose*/);", "\n            ZSTAMP();"),
        ("add_block_inplace(cb_qk_im, cb_mask_in, qk_chunk_tiles);", "\n                    ZSTAMP();"),
        ("alias_cur_max, alias_prev_max, processed_k_chunks > 0);", "\n            ZSTAMP();"),
        ("alias_cur_max, alias_cur_sum, Sk_chunk_t);", "\n            ZSTAMP();"),
        ("false /*transpose*/);", "\n            ZSTAMP();"),
        ("alias_mm2_prev_out, cb_exp_max_diff, alias_mm2_cur_out);\n            }", None),
        ("matmul_reduce<Sq_chunk_t>(cb_col_identity, alias_prev_sum);", "\n        ZSTAMP();"),
    ]:
        if after is None:
            assert src.count(needle) == 1, needle
            src = src.replace(needle, "alias_mm2_prev_out, cb_exp_max_diff, alias_mm2_cur_out);\n                ZSTAMP();\n            }", 1)
        else:
            assert src.count(needle) == 1, (needle, src.count(needle))
            src = src.replace(needle, needle + after, 1)

    rc_end = "recip_block_inplace(alias_prev_sum, Sq_chunk_t);"
    parts = src.rsplit(rc_end, 1)
    src = parts[0] + rc_end + "\n            ZSTAMP();" + parts[1]

    pb_end = "        } else {\n            cb_push_back(out_cb, num_tiles);\n        }"
    dump_code = """        } else {
            if (out_cb == tt::CBIndex::c_16) {
                ZSTAMP();
                PACK({
                    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(get_local_cb_interface(out_cb).fifo_wr_ptr << 4);
                    for (uint32_t z = 0; z < g_zn && z < 24; ++z) p[z] = g_zts[z];
                });
            }
            cb_push_back(out_cb, num_tiles);
        }"""
    assert src.count(pb_end) == 1
    src = src.replace(pb_end, dump_code, 1)
    cc.write_text(src)
    return dst

pdir = make_dir()
dev = ttnn.open_device(device_id=0)
try:
    g = torch.Generator().manual_seed(0)
    qkv = torch.zeros(1, 512, 3, 16, 64)
    qkv[..., :48] = torch.randn(1, 512, 3, 16, 48, generator=g)
    tq = ttnn.from_torch(qkv.reshape(1, 512, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    tz = ttnn.from_torch(torch.randn(1, 16, 512, 512, generator=g)*2, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    tqu = ttnn.unsqueeze(tq, 1)

    labels = [
        "mm_init",
        "k0:qk_mm", "k0:mask_add", "k0:reduce_max", "k0:sub_exp", "k0:pv_mm",
        "k1:qk_mm", "k1:mask_add", "k1:reduce_max", "k1:sub_exp", "k1:pv_mm",
        "k1:rescale", "fin:mm_red", "fin:recip", "fin:out_mul",
    ]
    for name, dex in [
        ("q128_base_tri", None),
        ("q128_noq_bt8_tri", {"NO_Q_SUBBLOCK_PUSH": "1", "READER_BARRIER_T": "8"}),
        ("q128_noq_bt8_amask", {"NO_Q_SUBBLOCK_PUSH": "1", "READER_BARRIER_T": "8", "ABLATE_MASK_READ": "1"}),
    ]:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 512, 1024]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        for _ in range(5):
            SG.sdpa(dev, tqu, tqu, tqu, tz, out, 128, 256, (11, 10), T._SDPA32_CKC, 48**-0.5, qkv_fused=16, kernel_dir=pdir, defines_extra=dex)
        ttnn.synchronize_device(dev)
        raw = ttnn.to_torch(out).view(torch.int16).reshape(512, 16, 64)
        rows = []
        for h in range(16):
            for q0 in range(0, 512, 128):
                blk = raw[q0:q0+3, h, :16].contiguous().view(torch.int32).reshape(-1).tolist()
                ts = [x & 0xffffffff for x in blk[:len(labels)+1]]
                rows.append([(ts[i+1]-ts[i]) & 0xffffffff for i in range(len(labels))] + [(ts[-1]-ts[0]) & 0xffffffff])
        print(f"\n=== {name} (64 cores, 1350 cyc/us) ===")
        tots = [r[-1] for r in rows]
        print(f"  total: min={min(tots)} med={int(st.median(tots))} ({st.median(tots)/1350:.2f}us) max={max(tots)} ({max(tots)/1350:.2f}us)")
        for i, n in enumerate(labels):
            vs = [r[i] for r in rows]
            m = st.median(vs)
            print(f"  {n:14s}: med={int(m):6d} ({m/1350:5.2f}us, {100*m/st.median(tots):4.1f}%)  min={min(vs):6d}  max={max(vs):6d}")
        ttnn.deallocate(out)
finally:
    ttnn.close_device(dev)
