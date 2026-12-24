"""T1's masked gather (kernels/trimul_in_t1/gather.hpp GM) on the host: the kernel source compiled against a stub of
the dataflow API, with L1 and DRAM as plain memory. For bf16 and bfp8 outputs at every item size, and for a mask that
zeroes whole face rows, one with its edge inside a face, a random one and all ones, the masked gather must write the
unmasked gather's bytes with the mask's zeros in them and nothing else. Card-free; the device half is
tests/test_trimul_t1_fgmask_hw.py.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

KERNEL = Path(__file__).resolve().parents[1] / "tt_bio" / "kernels" / "trimul_in_t1"

STUB = r"""#pragma once
#include <cstdint>
#define tt_l1_ptr
void cb_reserve_back(uint32_t, uint32_t); uint32_t get_write_ptr(uint32_t); uint32_t get_read_ptr(uint32_t);
void cb_wait_front(uint32_t, uint32_t); void cb_pop_front(uint32_t, uint32_t);
uint64_t get_noc_addr(uint32_t);
void noc_async_read_one_packet_set_state(uint64_t, uint32_t);
void noc_async_read_one_packet_with_state(uint32_t, uint32_t);
void noc_async_read_barrier(); void noc_async_writes_flushed(); void noc_async_write_barrier();
void noc_async_write(uint32_t, uint64_t, uint32_t);
void noc_async_write_one_packet(uint32_t, uint64_t, uint32_t);
void noc_async_write_one_packet_with_trid(uint32_t, uint64_t, uint32_t, uint32_t);
void noc_async_write_set_trid(uint32_t);
void noc_async_write_flushed_with_trid(uint32_t);
void noc_async_write_barrier_with_trid(uint32_t);
#ifdef T1_GATH_WR
#define DM_DEDICATED_NOC 0
constexpr uint8_t noc_mode = DM_DEDICATED_NOC;
constexpr uint32_t noc_index = 0;
constexpr uint32_t write_cmd_buf = 0, write_reg_cmd_buf = 1;
extern uint32_t noc_nonposted_writes_num_issued[2], noc_nonposted_writes_acked[2];
template <bool posted = false, bool one_packet = false>
void ncrisc_noc_write_set_state(uint32_t, uint32_t, uint64_t, uint32_t);
template <bool posted = false>
void noc_async_write_one_packet_set_state(uint64_t, uint32_t);
void ncrisc_noc_set_transaction_id(uint32_t, uint32_t, uint32_t);
template <uint8_t mode = 0, bool posted = false, bool upd = true, bool one_packet = false>
void ncrisc_noc_write_with_state(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t = 0);
#endif
"""

SIM = r"""// Host simulation of t1_gather::Gather: the masked gather (GM) against the unmasked gather with the mask's zeros.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include "gather.hpp"
static const uint32_t L1 = 0x10000000u, SRC = L1, STAGE = L1 + 0x100000, HOLD = L1 + 0x200000, MK = L1 + 0x300000;
static uint8_t dram[64 * 2048];
static uint32_t rd_size;
void cb_reserve_back(uint32_t, uint32_t) {}
uint32_t get_write_ptr(uint32_t cb) { return cb == 1 ? STAGE : HOLD; }
uint32_t get_read_ptr(uint32_t) { return SRC; }
void cb_wait_front(uint32_t, uint32_t) {}
void cb_pop_front(uint32_t, uint32_t) {}
uint64_t get_noc_addr(uint32_t) { return 0; }
void noc_async_read_one_packet_set_state(uint64_t, uint32_t n) { rd_size = n; }
void noc_async_read_one_packet_with_state(uint32_t s, uint32_t d) { memcpy((void*)(uintptr_t)d, (void*)(uintptr_t)s, rd_size); }
void noc_async_read_barrier() {}
void noc_async_writes_flushed() {}
void noc_async_write_barrier() {}
void noc_async_write(uint32_t s, uint64_t d, uint32_t n) { memcpy(dram + d, (void*)(uintptr_t)s, n); }
void noc_async_write_one_packet(uint32_t s, uint64_t d, uint32_t n) { memcpy(dram + d, (void*)(uintptr_t)s, n); }
void noc_async_write_one_packet_with_trid(uint32_t s, uint64_t d, uint32_t n, uint32_t) { memcpy(dram + d, (void*)(uintptr_t)s, n); }
static uint32_t cur_wr_trid = 0;
void noc_async_write_set_trid(uint32_t tr) { cur_wr_trid = tr; }
void noc_async_write_flushed_with_trid(uint32_t) {}
void noc_async_write_barrier_with_trid(uint32_t) {}
#ifdef T1_GATH_WR
uint32_t noc_nonposted_writes_num_issued[2] = {}, noc_nonposted_writes_acked[2] = {};
static uint32_t wr_state_len[2] = {}, wr_trid[2] = {};
static uint64_t wr_state_dst = 0;
template <bool posted, bool one_packet>
void ncrisc_noc_write_set_state(uint32_t, uint32_t cb, uint64_t, uint32_t len) { wr_state_len[cb] = len; }
template <bool posted>
void noc_async_write_one_packet_set_state(uint64_t dst, uint32_t len) { wr_state_dst = dst; wr_state_len[0] = len; }
void ncrisc_noc_set_transaction_id(uint32_t, uint32_t cb, uint32_t tr) { wr_trid[cb] = tr; if (cb == 0) cur_wr_trid = tr; }
template <uint8_t mode, bool posted, bool upd, bool one_packet>
void ncrisc_noc_write_with_state(uint32_t, uint32_t cb, uint32_t s, uint32_t d, uint32_t len) {
    if (d >= STAGE && d < HOLD) {
        if (wr_trid[cb] != 1) abort();
        memcpy((void*)(uintptr_t)d, (void*)(uintptr_t)s, one_packet ? wr_state_len[cb] : len);
    } else {
        if (wr_trid[cb] != 0) abort();
        memcpy(dram + d, (void*)(uintptr_t)s, one_packet ? wr_state_len[cb] : len);
    }
}
#endif
template <uint32_t SB> struct Acc { uint64_t get_noc_addr(uint32_t page, uint32_t off = 0) const { return (uint64_t)page * SB + off; } };

template <uint32_t NB, uint32_t IL, bool B8, bool GM, uint32_t WPAIR = 0> void run(uint8_t* out) {
    constexpr uint32_t SB = B8 ? 1088 : 2048;
    memset(dram, 0, sizeof dram);
    memset((void*)(uintptr_t)STAGE, 0xAB, 0x100000);
    t1_gather::Gather<NB, IL, 0, B8, GM, WPAIR, 2> g;
    g.init(1, 2);
    Acc<SB> a;
    for (uint32_t h = 0; h < 32 / IL; ++h) {
        for (uint32_t slot = 0; slot < (WPAIR ? 2u : 1u); ++slot) {
            // compute's IL tiles of item h: fresh pseudo-random bytes, never zero
            uint8_t* s = (uint8_t*)(uintptr_t)SRC;
            srand(100 + h + slot * 1000);
            for (uint32_t i = 0; i < IL * SB; ++i) s[i] = 1 + rand() % 255;
            if constexpr (GM) g.mask(MK, h * IL);
            g.tile(0, a, slot * 32, h * IL, 1, slot, true);
        }
    }
    memcpy(out, dram, sizeof dram);
}

template <bool GM> int check_wpair(const char* name) {
    static uint8_t ref[sizeof dram], wp1[sizeof dram], wp2[sizeof dram];
    memset(ref, 0, sizeof dram);
    memset((void*)(uintptr_t)STAGE, 0xAB, 0x100000);
    {
        t1_gather::Gather<4, 8, 0, true, GM, 0, 2> g;
        g.init(1, 2);
        Acc<1088> a;
        for (uint32_t h = 0; h < 4; ++h) {
            for (uint32_t slot = 0; slot < 2; ++slot) {
                uint8_t* s = (uint8_t*)(uintptr_t)SRC;
                srand(100 + h + slot * 1000);
                for (uint32_t i = 0; i < 8 * 1088; ++i) s[i] = 1 + rand() % 255;
                if constexpr (GM) g.mask(MK, h * 8);
                g.tile(0, a, slot * 32, h * 8, 1, slot, true);
            }
        }
    }
    memcpy(ref, dram, sizeof dram);
    run<4, 8, true, GM, 1>(wp1);
    run<4, 8, true, GM, 2>(wp2);
    if (cur_wr_trid != 0) abort();
    const bool e1 = memcmp(ref, wp1, sizeof dram) == 0;
    const bool e2 = memcmp(ref, wp2, sizeof dram) == 0;
    printf("%-28s wp1=%d wp2=%d\n", name, e1, e2);
    return (!e1) + (!e2);
}

template <uint32_t NB, uint32_t IL, bool B8> int check(const char* name) {
    static uint8_t plain[sizeof dram], masked[sizeof dram];
    run<NB, IL, B8, false>(plain);
    run<NB, IL, B8, true>(masked);
    const uint16_t* m = (const uint16_t*)(uintptr_t)MK;
    uint32_t zeroed = 0, bad = 0, nonzero = 0;
    for (uint32_t c = 0; c < 32; ++c)
        for (uint32_t r = 0; r < 32; ++r)
            for (uint32_t y = 0; y < 32; ++y) {
                const uint32_t f = (r >> 4) * 2 + (y >> 4);
                const bool keep = m[f * 256 + (r & 15) * 16 + (y & 15)] != 0;
                if (B8) {
                    const uint32_t o = c * 1088 + 64 + f * 256 + (r & 15) * 16 + (y & 15);
                    bad += masked[o] != (keep ? plain[o] : 0); zeroed += !keep; nonzero += plain[o] != 0;
                    plain[o] = masked[o];
                } else {
                    const uint32_t o = c * 2048 + f * 512 + (r & 15) * 32 + (y & 15) * 2;
                    uint16_t p, q; memcpy(&p, plain + o, 2); memcpy(&q, masked + o, 2);
                    bad += q != (keep ? p : 0); zeroed += !keep; nonzero += p != 0;
                    memcpy(plain + o, masked + o, 2);
                }
            }
    // everything else (bfp8 exponent bytes, tiles beyond the 32 channels) is the unmasked gather's
    const bool rest = memcmp(plain, masked, sizeof dram) == 0;
    printf("%-28s zeroed %6u of 32768, wrong %u, plain nonzero %u, other bytes equal %d\n", name, zeroed, bad, nonzero, rest);
    return bad || !rest || nonzero != 32768;
}

int main() {
    void* p = mmap((void*)(uintptr_t)L1, 0x400000, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    if (p == MAP_FAILED) return 2;
    uint16_t* m = (uint16_t*)(uintptr_t)MK;
    int fail = 0;
    for (int kind = 0; kind < 4; ++kind) {
        // element (r, y) of the bf16 mask tile: face (r / 16) * 2 + y / 16, 16 x 16 values a face
        for (uint32_t r = 0; r < 32; ++r)
            for (uint32_t y = 0; y < 32; ++y) {
                bool keep = kind == 0 ? (r < 16 && y < 16)                 // pad 16: whole face rows
                          : kind == 1 ? (r < 11 && y < 11)                 // pad 21: edge inside a face
                          : kind == 2 ? (rand() % 10 >= 3) : true;         // random; all ones
                m[((r >> 4) * 2 + (y >> 4)) * 256 + (r & 15) * 16 + (y & 15)] = keep ? 0x3F80 : 0;
            }
        printf("mask kind %d\n", kind);
        fail += check<8, 32, false>("bf16 NB 8 IL 32");
        fail += check<4, 16, false>("bf16 NB 4 IL 16");
        fail += check<2, 8, false>("bf16 NB 2 IL 8");
        fail += check<16, 4, false>("bf16 NB 16 IL 4");
        fail += check<8, 32, true>("bfp8 NB 8 IL 32");
        fail += check<2, 32, true>("bfp8 NB 2 IL 32");
        fail += check<4, 16, true>("bfp8 NB 4 IL 16");
        fail += check<2, 16, true>("bfp8 NB 2 IL 16");
        fail += check<4, 8, true>("bfp8 NB 4 IL 8");
        fail += check_wpair<false>("bfp8 IL 8 wpair plain");
        fail += check_wpair<true>("bfp8 IL 8 wpair masked");
    }
    static uint8_t nb2[sizeof dram], nb4[sizeof dram];
    run<2, 16, true, false>(nb2);
    run<4, 16, true, false>(nb4);
    const bool eq16 = memcmp(nb2, nb4, sizeof dram) == 0;
    printf("%-28s bytes equal %d\n", "bfp8 IL 16 NB 2 vs NB 4", eq16);
    fail += !eq16;
    run<2, 32, true, false>(nb2);
    run<4, 32, true, false>(nb4);
    const bool eq32 = memcmp(nb2, nb4, sizeof dram) == 0;
    printf("%-28s bytes equal %d\n", "bfp8 IL 32 NB 2 vs NB 4", eq32);
    fail += !eq32;
    printf(fail ? "FAIL %d\n" : "PASS\n", fail);
    return fail != 0;
}
"""


@pytest.mark.parametrize("extra_defs", [
    [],
    ["-DT1_WPAIR_OP=1"],
    ["-DT1_WPAIR_OP=2"],
    ["-DT1_WPAIR_OP=1", "-DT1_GOUT_FL=2"],
    ["-DT1_PAIR4=1", "-DT1_WPAIR_OP=1", "-DT1_GOUT_FL=2"],
    ["-DT1_PAIR4=1", "-DT1_GOUT_FL=4"],
    ["-DT1_PAIR4=1", "-DT1_WPAIR_OP=2"],
    ["-DT1_GATH_WR=1"],
    ["-DT1_GATH_WR=2"],
    ["-DT1_GATH_WR=2", "-DT1_PAIR4=1"],
    ["-DT1_WPAIR_TRID=1"],
    ["-DT1_GATH_WR=1", "-DT1_PAIR4=1", "-DT1_GOUT_FL=1"],
    ["-DT1_GATH_WR=1", "-DT1_PAIR4=1", "-DT1_GOUT_FL=4"],
    ["-DT1_GATH_WR=2", "-DT1_PAIR4=1", "-DT1_WPAIR_TRID=1", "-DT1_GOUT_FL=5"],
    ["-DT1_GATH_WR=2", "-DT1_PAIR4=1", "-DT1_WPAIR_TRID=1", "-DT1_WPAIR_OP=1", "-DT1_GOUT_FL=5"],
    ["-DT1_GATH_WR=3", "-DT1_PAIR4=1"],
    ["-DT1_GATH_WR=3", "-DT1_PAIR4=1", "-DT1_WPAIR4_TILE=1"],
    ["-DT1_GATH_WR=3", "-DT1_PAIR4=1", "-DT1_WPAIR4_TILE=2"],
    ["-DT1_GATH_WR=2", "-DT1_PAIR4=1", "-DT1_WPAIR4_TILE=1", "-DT1_WPAIR_TRID=1", "-DT1_WPAIR_OP=1", "-DT1_GOUT_FL=5"],
    ["-DT1_GATH_WR=2", "-DT1_PAIR4=1", "-DT1_WPAIR4_TILE=8", "-DT1_WPAIR_TRID=1", "-DT1_WPAIR_OP=1", "-DT1_GOUT_FL=5"],
    ["-DT1_PAIR4=1", "-DT1_WPAIR4_TILE=1"],
    ["-DT1_PAIR4=1", "-DT1_WPAIR4_TILE=2"],
    ["-DT1_PAIR4=1", "-DT1_WPAIR4_TILE=2", "-DT1_WPAIR_OP=2"],
])
@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a host g++")
def test_masked_gather_is_the_plain_gather_with_the_masks_zeros(tmp_path, extra_defs):
    (tmp_path / "api" / "dataflow").mkdir(parents=True)
    (tmp_path / "api" / "dataflow" / "dataflow_api.h").write_text(STUB)
    (tmp_path / "sim.cpp").write_text(SIM)
    subprocess.run(["g++", "-std=c++20", "-O1", "-w", *extra_defs, f"-I{tmp_path}", f"-I{KERNEL}", "sim.cpp", "-o", "sim"],
                   cwd=tmp_path, check=True)
    r = subprocess.run([str(tmp_path / "sim")], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip().endswith("PASS"), r.stdout[-2000:]
