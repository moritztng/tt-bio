// CPU test of the actual writer, with the packet API replaced by an address checker.
// Build with an empty api/dataflow/dataflow_api.h on the include path.
#include <cassert>
#include <cstdint>
#include <cstdio>

#define tt_l1_ptr
#define T1_DIRECT_L1
constexpr uint32_t rows = 4;
uint32_t bank, unit, packets, pops;
bool flushed;
bool visited[512 * 512 * 32 / 16];

void cb_reserve_back(uint32_t, uint32_t) { assert(false); }
uint32_t get_write_ptr(uint32_t) { assert(false); return 0; }
void cb_wait_front(uint32_t cb, uint32_t n) { assert(cb == 2 && n == rows); flushed = false; }
uint32_t get_read_ptr(uint32_t) { return 0x30000; }
void noc_async_writes_flushed() { flushed = true; }
void cb_pop_front(uint32_t cb, uint32_t n) { assert(flushed && cb == 2 && n == rows); ++pops; }

struct Banks {
    uint64_t get_noc_addr(uint32_t page) const {
        return (uint64_t(page % 120) << 32) + 0x60000 + (page / 120) * 2048;
    }
};

template <bool>
void noc_async_write_one_packet_set_state(uint64_t address, uint32_t size) {
    assert(size == 32);
    bank = address >> 32;
}

template <bool>
void noc_async_write_one_packet_with_state(uint32_t src, uint32_t dst) {
    // Decode the source as four faces. The channel selects the destination
    // page. The input tile number selects the destination row within the unit.
    uint32_t index = (src - 0x30000) / 32;
    uint32_t face = (index / 16) % 4;
    uint32_t c = (face / 2) * 16 + index % 16;
    uint32_t x = unit / 16 * rows + index / 64;
    uint32_t page = c * 256 + (x / 32) * 16 + unit % 16;
    uint32_t row = ((x / 16) % 2 * 2 + face % 2) * 16 + x % 16;
    assert(index < rows * 64 && src % 32 == 0);
    assert(((uint64_t(bank) << 32) | dst) == Banks{}.get_noc_addr(page) + row * 32);
    assert(!visited[page * 64 + row]);
    visited[page * 64 + row] = true;
    ++packets;
}

#include "../../tt_bio/kernels/trimul_in_t1/gather.hpp"

int main() {
    t1_gather::Gather<2, rows, 0, false> writer;
    writer.init(24);
    for (unit = 0; unit < 512 * 16 / rows; ++unit) {
        const auto x = unit / 16 * rows;
        writer.tile(2, Banks{}, x / 32 * 16 + unit % 16, x % 32, 256);
    }
    assert(pops == unit && packets == 512 * 512 * 32 / 16);
    std::printf("%u packets checked\n", packets);
}
