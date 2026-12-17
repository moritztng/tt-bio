"""A private, per-process view of ttnn's kernel sources with a few headers patched.

ttnn compiles its device kernels at runtime from the headers it ships, and it looks for them under
``TT_METAL_RUNTIME_ROOT`` (with ``TT_METAL_HOME`` as the data root). Pointing both at a directory
that mirrors the installed package lets tt-bio change what a kernel function does without touching
``site-packages`` or rebuilding ``_ttnn.so``. Only the directories on the way to a patched file are
real; every sibling is a symlink back into the wheel, so the overlay is a few hundred inodes.

``bh_dram_read_split`` (Blackhole hosts, on at ``import tt_bio``): a DRAM read larger than 2 KiB is
issued as reads of at most 2 KiB. A large DRAM read alongside other cores' non-posted DRAM writes on
the same NoC can lose its read response on Blackhole and hang the chip; tt-metal works around it the
same way (tenstorrent/tt-metal#59622, issue #52270) and the ttnn wheels tt-bio runs on predate that.
Every Protenix-v2 hang diagnosed on p150a/p300c had its signature. Same bytes, so bit-identical.
``TT_BIO_BH_DRAM_READ_SPLIT=0`` turns it off; a ``TT_METAL_RUNTIME_ROOT`` the user set is respected.

``silu_f32`` (Protenix's ``silu_f32`` lever, see tenstorrent.silu_ckc): ``calculate_silu`` drops the
caller's ``APPROXIMATION_MODE`` (every sibling activation honours it) and on an fp32 dest runs the
accurate exp and a two-step reciprocal, 92 SFPU instructions a row on Wormhole. The patch threads the
flag through and, under approx mode only, runs ``calculate_silu_f32`` (kernels/silu_f32): 6e-6 of
float64 on the fp32 accumulator in 32 instructions. In the matmul without bias it also moves that
silu from the MATH thread to the PACK thread, so it overlaps the next subblock's matmul instead of
following it (what tenstorrent/tt-metal#43067 does upstream). Sites with ``math_approx_mode=False``
compute exactly as before. The same overlay gives metal's sigmoid the kernel's sigmoid half: a sigmoid asked
for in approx mode (``SIGMOID_F32``) on an fp32 dest runs ``calculate_silu_f32<.., SIGMOID>`` instead of the
three-segment LUT, at 6e-6 of float64. Nothing in tt-bio asked for the LUT, so every other sigmoid is unchanged.

``enable()`` must run before the first device open; a second call adds its names to the overlay
already enabled. Each overlay gets its own JIT cache: tt-metal keys a compiled kernel on its defines
and compile args, not on the headers it included, so a shared cache would serve stock binaries under
a patched root. A patch whose anchor text is missing (a ttnn version that changed the header, or
already carries the fix) raises rather than serving the unpatched kernel under a patched name.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import os
import re
import shutil
import time
from pathlib import Path

from .envflags import env_flag

ARCHES = ("wormhole_b0", "blackhole")
_SFPU = "tt_metal/hw/ckernels/{arch}/metal/llk_api/llk_sfpu"


def _patch_silu_llk(src: str) -> str:
    src, n = re.subn(
        r"calculate_silu<is_fp32_dest_acc_en, (8|ITERATIONS)>",
        r"calculate_silu<is_fp32_dest_acc_en, \1, APPROXIMATE>",
        src,
    )
    if n != 1:
        raise RuntimeError(f"silu_f32: llk_math_eltwise_unary_sfpu_silu.h anchor matched {n} times")
    return src


_SILU_F32 = Path(__file__).resolve().parent / "kernels" / "silu_f32" / "ckernel_sfpu_silu_f32.h"


def _patch_silu_f32(src: str) -> str:
    """Under math_approx_mode, silu runs calculate_silu_f32 (a few ulp of float32, 32 instructions a row)."""
    src, n0 = re.subn(r'(#include "ckernel_sfpu_sigmoid.h"\n)', r'\1#include "ckernel_sfpu_silu_f32.h"\n', src)
    src, n1 = re.subn(
        r"template <bool is_fp32_dest_acc_en, int ITERATIONS>\s*\ninline void calculate_silu\(\) \{\n",
        "template <bool is_fp32_dest_acc_en, int ITERATIONS, bool APPROXIMATION_MODE = false>\n"
        "inline void calculate_silu() {\n"
        "    if constexpr (APPROXIMATION_MODE) {\n"
        "        calculate_silu_f32<is_fp32_dest_acc_en, ITERATIONS>();\n"
        "        return;\n"
        "    }\n",
        src,
    )
    src, n2 = re.subn(
        r"(template <bool APPROXIMATION_MODE>\s*\ninline void silu_init\(\) \{\n)",
        r"\1    if constexpr (APPROXIMATION_MODE) {\n        silu_f32_init();\n        return;\n    }\n",
        src,
    )
    if (n0, n1, n2) != (1, 1, 1):
        raise RuntimeError(f"silu_f32: ckernel_sfpu_silu.h anchors matched {n0}, {n1}, {n2} times")
    return src


def _add_silu_f32(src: str | None) -> str:
    return _SILU_F32.read_text()


def _patch_sigmoid_f32(src: str) -> str:
    """Approx-mode sigmoid on an fp32 dest runs calculate_silu_f32's sigmoid (6e-6), not the LUT (~2e-2)."""
    src, n0 = re.subn(r'(#include "ckernel_sfpu_recip.h"\n)', r'\1#include "ckernel_sfpu_silu_f32.h"\n', src)
    src, n1 = re.subn(
        r"\} else \{\n(\s*)calculate_sigmoid_appx<ITERATIONS>\(\);\n",
        r"} else if constexpr (is_fp32_dest_acc_en) {\n\1calculate_silu_f32<true, ITERATIONS, true>();\n"
        r"    } else {\n\1calculate_sigmoid_appx<ITERATIONS>();\n",
        src,
    )
    src, n2 = re.subn(r"(\n(\s*)sigmoid_appx_init\(\);\n)", r"\1\2silu_f32_init();\n", src)
    if (n0, n1, n2) != (1, 1, 1):
        raise RuntimeError(f"silu_f32: ckernel_sfpu_sigmoid.h anchors matched {n0}, {n1}, {n2} times")
    return src


_GELU_F32 = Path(__file__).resolve().parent / "kernels" / "gelu_f32" / "ckernel_sfpu_gelu_f32.h"


def _patch_gelu_f32(src: str) -> str:
    """Approx-mode gelu runs calculate_gelu_f32 (3e-4 of float64) instead of metal's LUT (~2e-2)."""
    src, n0 = re.subn(r'(#include "ckernel_sfpu_exp.h"[^\n]*\n)', r'\1#include "ckernel_sfpu_gelu_f32.h"\n', src)
    src, n1 = re.subn(r"(\n\s*)_init_gelu_<APPROXIMATION_MODE>\(\);\n",
                      r"\1if constexpr (APPROXIMATION_MODE) {\1    gelu_f32_init();\1} else {"
                      r"\1    _init_gelu_<APPROXIMATION_MODE>();\1}\n", src)
    src, n2 = re.subn(r"_calculate_gelu_<APPROXIMATION_MODE, ITERATIONS>\(\);", "calculate_gelu_f32<ITERATIONS>();", src)
    if (n0, n1, n2) != (1, 1, 1):
        raise RuntimeError(f"gelu_f32: ckernel_sfpu_gelu.h anchors matched {n0}, {n1}, {n2} times")
    return src


def _add_gelu_f32(src: str | None) -> str:
    return _GELU_F32.read_text()


BMM = "ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp"
_BMM_DECL = r"""
// tt-bio silu_f32: a fused silu under math_approx_mode runs on the PACK thread, so the SFPU works on one dest half
// while the FPU fills the other (tenstorrent/tt-metal#43067 does the same for every activation). The pack thread
// cannot see APPROX, so MATH sends it through the thread mailbox once. Without bias only; everything else as shipped.
#if defined(SFPU_OP_INIT_ACTIVATION) && !defined(FUSE_BIAS)
#define TB_STR2(...) #__VA_ARGS__
#define TB_STR(...) TB_STR2(__VA_ARGS__)
constexpr bool tb_streq(const char* a, const char* b) { return *a == *b && (*a == 0 || tb_streq(a + 1, b + 1)); }
constexpr bool TB_SILU = tb_streq(TB_STR(SFPU_OP_FUNC_ACTIVATION), "silu_tile(i);");
#if defined(TRISC_MATH)
inline bool tb_silu_on_pack() {
    if constexpr (TB_SILU) {
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, APPROX);
    }
    return TB_SILU && APPROX;
}
#elif defined(TRISC_PACK)
#include "llk_math_eltwise_unary_sfpu_silu.h"
inline bool tb_silu_on_pack() {
    if constexpr (TB_SILU) {
        return ckernel::mailbox_read(ckernel::ThreadId::MathThreadId) != 0;
    }
    return false;
}
#else
inline bool tb_silu_on_pack() { return false; }
#endif
#endif
"""
_BMM_INIT = """#ifdef SFPU_OP_INIT_ACTIVATION
    SFPU_OP_INIT_ACTIVATION
#endif
"""
_BMM_INIT_NEW = """#ifdef SFPU_OP_INIT_ACTIVATION
#ifndef FUSE_BIAS
    const bool tb_pack_silu = tb_silu_on_pack();
    if (tb_pack_silu) {
        PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));
    } else
#endif
    {
        SFPU_OP_INIT_ACTIVATION
    }
#endif
"""
_BMM_LAST = """#if not defined FUSE_BIAS and defined SFPU_OP_INIT_ACTIVATION
                                for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
                                    SFPU_OP_FUNC_ACTIVATION
                                }
#endif
                                tile_regs_commit();
                                // Pack out to output buffer
                                mm_out_cb.reserve_back(out_subblock_num_tiles);
                                tile_regs_wait();
"""
_BMM_LAST_NEW = """#if not defined FUSE_BIAS and defined SFPU_OP_INIT_ACTIVATION
                                if (!tb_pack_silu) {
                                    for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
                                        SFPU_OP_FUNC_ACTIVATION
                                    }
                                }
#endif
                                tile_regs_commit();
                                // Pack out to output buffer
                                mm_out_cb.reserve_back(out_subblock_num_tiles);
#if not defined FUSE_BIAS and defined SFPU_OP_INIT_ACTIVATION
                                if (tb_pack_silu) {
                                    // tile_regs_wait() that also holds the SETC16 until MATH is done with this half
                                    PACK(TTI_SEMWAIT(
                                        p_stall::STALL_TDMA | p_stall::STALL_CFG,
                                        semaphore::t6_sem(semaphore::MATH_PACK),
                                        p_stall::STALL_ON_ZERO));
                                    PACK(TT_SETC16(
                                        DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
                                    for (uint32_t i = 0; i < out_subblock_num_tiles; i++) {
                                        PACK((llk_math_eltwise_unary_sfpu_silu<true, DST_ACCUM_MODE>(i)));
                                    }
                                    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                                } else
#endif
                                {
                                    tile_regs_wait();
                                }
"""
_BMM_INC = '#include "api/compute/eltwise_unary/sfpu_split_includes.h"\n'


def _patch_bmm_silu_pack(src: str) -> str:
    if "tb_silu_on_pack" in src or [src.count(a) for a in (_BMM_INC, _BMM_INIT, _BMM_LAST)] != [1, 1, 1]:
        raise RuntimeError("silu_f32: bmm_large_block_zm_fused_bias_activation.cpp anchors moved or already patched")
    return (src.replace(_BMM_INC, _BMM_INC + _BMM_DECL).replace(_BMM_INIT, _BMM_INIT_NEW)
            .replace(_BMM_LAST, _BMM_LAST_NEW))


DATAFLOW_API = "tt_metal/hw/inc/api/dataflow/dataflow_api.h"
_READ_ANCHOR = """    if constexpr (max_page_size <= NOC_MAX_BURST_SIZE) {
        noc_async_read_one_packet<false>(src_noc_addr, dst_local_l1_addr, size, noc, read_req_vc);"""
_READ_SPLIT = """#ifdef ARCH_BLACKHOLE
    // tt-bio: tt-metal#59622 workaround. A read from a DRAM bank larger than 2 KiB is issued as reads of at most
    // 2 KiB; a large DRAM read alongside other cores' non-posted DRAM writes can stall the NoC on Blackhole.
    constexpr uint32_t BH_DRAM_READ_MAX_PACKET_SIZE = 2048;
    if (size > BH_DRAM_READ_MAX_PACKET_SIZE) {
        const uint32_t src_xy = static_cast<uint32_t>(src_noc_addr >> NOC_ADDR_COORD_SHIFT);
        bool src_is_dram = false;
        for (uint32_t bank = 0; bank < NUM_DRAM_BANKS; ++bank) {
            src_is_dram |= src_xy == dram_bank_to_noc_xy[noc][bank];
        }
        if (src_is_dram) {
            while (size > BH_DRAM_READ_MAX_PACKET_SIZE) {
                noc_async_read_one_packet<false>(
                    src_noc_addr, dst_local_l1_addr, BH_DRAM_READ_MAX_PACKET_SIZE, noc, read_req_vc);
                src_noc_addr += BH_DRAM_READ_MAX_PACKET_SIZE;
                dst_local_l1_addr += BH_DRAM_READ_MAX_PACKET_SIZE;
                size -= BH_DRAM_READ_MAX_PACKET_SIZE;
            }
            noc_async_read_one_packet<false>(src_noc_addr, dst_local_l1_addr, size, noc, read_req_vc);
            return;
        }
    }
#endif
"""


def _patch_dram_read_split(src: str) -> str:
    if "BH_DRAM_READ_MAX_PACKET_SIZE" in src or src.count(_READ_ANCHOR) != 1:
        raise RuntimeError("bh_dram_read_split: dataflow_api.h anchor moved or already patched")
    return src.replace(_READ_ANCHOR, _READ_SPLIT + _READ_ANCHOR)


# Firmware idle loops (Blackhole). Between programs every Tensix RISC-V (BRISC, NCRISC, three TRISCs, ~130 cores)
# spins on an L1 mailbox: ``invalidate_l1_cache()`` (a ``fence`` on Blackhole) and a load, back to back. Wormhole
# pads each iteration with five nops ("avoid hammering L1"); Blackhole runs it bare. An attached idle p300c draws
# ~60 W against ~24 W closed, and under the 130 W board cap every idle watt is clock the fold cannot have. The patch
# pads each Blackhole wait iteration with FW_IDLE_NOPS nops: a few tens of ns more before a core sees its go
# signal, the same instructions once it runs, so outputs are unchanged by construction. Firmware is otherwise
# loaded precompiled, so an overlay that patches it also sets TT_METAL_DISABLE_PRECOMPILED_FW (see enable()).
FW_SRC = "tt_metal/hw/firmware/src/tt-1xx"
FW_IDLE_NOPS = 32
_WH_PAD = re.compile(r'#if defined\(ARCH_WORMHOLE\)\n(?:\s*//[^\n]*\n)*(\s*)asm volatile\("nop; nop; nop; nop; nop"\);\n#endif\n')
_FW_SPINS = {  # file -> (bare Blackhole spin anchors, WH-padded spins), counts checked so a moved loop raises
    "brisc.cc": (
        ["DISPATCH_ENABLE_FLAG_PRELOAD)) {\n            invalidate_l1_cache();\n"],
        1,
    ),
    "ncrisc.cc": (["while (*ncrisc_run != RUN_SYNC_MSG_GO) {\n            invalidate_l1_cache();\n"], 1),
    "trisc.cc": ([], 1),
}


def _fw_backoff(name: str, nops: int):
    pad = f'asm volatile(".rept {nops}\\n\\tnop\\n\\t.endr");'

    def patch(src: str) -> str:
        bare, n_wh = _FW_SPINS[name]
        src, n = _WH_PAD.subn(
            lambda m: f'#if defined(ARCH_WORMHOLE)\n{m.group(1)}asm volatile("nop; nop; nop; nop; nop");\n'
            f"#elif defined(ARCH_BLACKHOLE)\n{m.group(1)}{pad}\n#endif\n",
            src,
        )
        if n != n_wh:
            raise RuntimeError(f"fw_idle_backoff: {name} WH-padded spin matched {n} times, expected {n_wh}")
        for a in bare:
            if src.count(a) != 1:
                raise RuntimeError(f"fw_idle_backoff: {name} spin anchor matched {src.count(a)} times")
            indent = a.rsplit("\n", 2)[-2].split("invalidate")[0]
            src = src.replace(a, a + f"#if defined(ARCH_BLACKHOLE)\n{indent}{pad}\n#endif\n")
        return src

    return patch


def fw_idle_backoff(nops: int = FW_IDLE_NOPS) -> dict:
    return {f"{FW_SRC}/{name}": _fw_backoff(name, nops) for name in _FW_SPINS}


PATCHES = {
    "bh_dram_read_split": {DATAFLOW_API: _patch_dram_read_split},
    "silu_f32": {
        f"{_SFPU.format(arch=arch)}/{name}": fn
        for arch in ARCHES
        for name, fn in (
            ("ckernel_sfpu_silu.h", _patch_silu_f32),
            ("llk_math_eltwise_unary_sfpu_silu.h", _patch_silu_llk),
            ("ckernel_sfpu_silu_f32.h", _add_silu_f32),
            ("ckernel_sfpu_sigmoid.h", _patch_sigmoid_f32),
        )
    }
    | {BMM: _patch_bmm_silu_pack},
    "gelu_f32": {
        f"{_SFPU.format(arch=arch)}/{name}": fn
        for arch in ARCHES
        for name, fn in (("ckernel_sfpu_gelu.h", _patch_gelu_f32), ("ckernel_sfpu_gelu_f32.h", _add_gelu_f32))
    },
    "fw_idle_backoff": fw_idle_backoff(),
}


def runtime_root() -> Path | None:
    """The runtime root ttnn would pick itself (the directory holding ``tt_metal/``): the wheel's
    package dir or a source build's checkout. Found without importing ttnn."""
    spec = importlib.util.find_spec("ttnn")
    if spec is None or not spec.submodule_search_locations:
        return None
    pkg = Path(next(iter(spec.submodule_search_locations))).resolve()
    for root in (pkg, pkg.parent.parent):
        if (root / "tt_metal").is_dir():
            return root
    return None


def build(names, root: Path | None = None, cache: Path | None = None) -> Path:
    """Build (or reuse) the overlay of ``root`` with the named patches applied; return its path."""
    root = (root or Path(os.environ.get("TT_BIO_METAL_OVERLAY_STOCK") or runtime_root())).resolve()
    files: dict[str, str] = {}
    for name in sorted(names):
        for rel, fn in PATCHES[name].items():
            if rel in files:
                src = files[rel]
            else:
                src = (root / rel).read_text() if (root / rel).exists() else None
            files[rel] = fn(src)
    key = hashlib.sha256(str(root).encode())
    for rel in sorted(files):
        key.update(rel.encode() + files[rel].encode())
    cache = cache or Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "tt_bio" / "metal_overlay"
    out = cache / key.hexdigest()[:16]
    if _use(out):
        return out
    tmp = cache / f".{out.name}.{os.getpid()}"
    for rel, text in files.items():
        _mirror(root, tmp, Path(rel))
        (tmp / rel).write_text(text)
    (tmp / ".complete").write_text("\n".join(sorted(files)) + "\n")
    try:
        tmp.rename(out)
    except OSError:  # another process built the same overlay first
        if not (out / ".complete").exists():
            raise
        shutil.rmtree(tmp, ignore_errors=True)
    _prune(cache, keep=out)
    _use(out)
    return out


# Every venv path keys its own overlay, and each carries its own JIT cache (2-10 GB once a model has run). qb2 builds
# a venv per release candidate and kept every overlay: 53 of them, 67 GB, / at 18 GB free on 2026-10-24. A process
# holds a shared lock on the overlay it uses for its whole life; a new overlay prunes any other nobody started in
# PRUNE_IDLE_S and nobody holds. The JIT cache rebuilds on the next use. An overlay with no .lock was last used by code
# that neither holds the lock nor stamps .complete (a Galaxy engine still on an older release), so it is never pruned.
PRUNE_IDLE_S = 6 * 3600
_HELD: dict[Path, object] = {}


def _use(out: Path) -> bool:
    """Hold ``out`` against pruning for this process's life and stamp it used; False if it is not built."""
    if out not in _HELD:
        try:
            f = open(out / ".lock", "a")
        except OSError:
            return False
        fcntl.flock(f, fcntl.LOCK_SH)
        _HELD[out] = f
    try:
        os.utime(out / ".complete")
    except OSError:  # pruned before we took the lock: build it again
        _HELD.pop(out).close()
        return False
    return True


def _prune(cache: Path, keep: Path) -> None:
    now = time.time()
    for old in cache.iterdir():
        if old == keep or old.name.startswith(".") or not old.is_dir():
            continue
        try:
            if now - (old / ".complete").stat().st_mtime < PRUNE_IDLE_S:
                continue
            lockf = open(old / ".lock", "r")
        except OSError:
            continue
        with lockf:
            try:
                fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue  # a running process uses it
            shutil.rmtree(old, ignore_errors=True)


def _mirror(root: Path, dst: Path, rel: Path) -> None:
    """Make ``dst/rel``'s parents real directories whose other entries symlink into ``root``."""
    here_src, here_dst = root, dst
    for part in rel.parts[:-1]:
        here_dst.mkdir(parents=True, exist_ok=True)
        for entry in here_src.iterdir():
            link = here_dst / entry.name
            if entry.name != part and not link.exists() and not link.is_symlink():
                link.symlink_to(entry)
        here_src, here_dst = here_src / part, here_dst / part
        if here_dst.is_symlink():
            here_dst.unlink()
    here_dst.mkdir(parents=True, exist_ok=True)
    for entry in here_src.iterdir():
        link = here_dst / entry.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(entry)
    # The file itself must be a real file: writing through a link would edit the wheel.
    (here_dst / rel.name).unlink(missing_ok=True)


def enable(names) -> Path:
    """Point this process's kernel compiler (and its children) at an overlay with ``names`` applied,
    plus whatever an earlier call enabled."""
    have = os.environ.get("TT_BIO_METAL_OVERLAY")
    want = sorted(set(names) | set(have.split(",") if have else ()))
    if have == ",".join(want):
        out = Path(os.environ["TT_METAL_RUNTIME_ROOT"])
        _use(out)
        return out
    if have is None:
        stock = runtime_root()
        if stock is None:
            raise RuntimeError("metal overlay: no ttnn runtime root found")
        os.environ["TT_BIO_METAL_OVERLAY_STOCK"] = str(stock)
        os.environ["TT_BIO_METAL_OVERLAY_CACHE"] = os.environ.get("TT_METAL_CACHE", "")
    out = build(want)
    os.environ["TT_METAL_RUNTIME_ROOT"] = str(out)
    if "TT_METAL_HOME" in os.environ:
        os.environ["TT_METAL_HOME"] = str(out)
    base = os.environ["TT_BIO_METAL_OVERLAY_CACHE"]
    os.environ["TT_METAL_CACHE"] = str(Path(base) / out.name if base else out / "jit")
    os.environ["TT_BIO_METAL_OVERLAY"] = ",".join(want)
    if any(rel.startswith(FW_SRC) for name in want for rel in PATCHES[name]):
        os.environ["TT_METAL_DISABLE_PRECOMPILED_FW"] = "1"  # else the wheel's prebuilt firmware ignores the patch
    return out


# Blackhole Ethernet dispatch needs a ttnn whose idle-ERISC firmware region holds the dispatch kernels. Stock 0.68.0
# reserves 24 KB for firmware and kernel together and the prefetch kernel overflows it; a ttnn built with
# scripts/ttnn_bh_eth reserves 40 KB. The loader enforces the kernel's limit from the linker script the wheel ships,
# so that is the capability (the host library is built from the same header in the same wheel).
BH_KERNEL_LD = Path("runtime/hw/toolchain/blackhole/kernel_ierisc.ld")
_TEXT_LIMIT_KB = re.compile(r"LONG\(ADDR\(\.text\)\) LONG\(ADDR\(\.text\)\)\s*LONG\(\((\d+) \* 1024\)")


def bh_eth_dispatch_supported(root: Path | None = None) -> bool:
    """True when the ttnn tt-bio runs can dispatch on Blackhole Ethernet cores."""
    root = root or Path(os.environ.get("TT_METAL_RUNTIME_ROOT") or runtime_root() or "")
    try:
        m = _TEXT_LIMIT_KB.search((root / BH_KERNEL_LD).read_text())
    except OSError:
        return False
    return m is not None and int(m.group(1)) >= 40


def blackhole_host() -> bool:
    for dev in Path("/sys/class/tenstorrent").glob("tenstorrent!*"):
        try:
            if (dev / "device" / "device").read_text().strip().lower() == "0xb140":
                return True
        except OSError:
            continue
    return False


def ensure_bh_dram_read_split() -> Path | None:
    """``bh_dram_read_split`` on a Blackhole host. Returns the overlay, or None when not applied."""
    if not env_flag("TT_BIO_BH_DRAM_READ_SPLIT", True):
        return None
    if "TT_METAL_RUNTIME_ROOT" in os.environ and "TT_BIO_METAL_OVERLAY" not in os.environ:
        return None
    if not blackhole_host():
        return None
    try:
        return enable(("bh_dram_read_split",))
    except (OSError, RuntimeError):
        return None
