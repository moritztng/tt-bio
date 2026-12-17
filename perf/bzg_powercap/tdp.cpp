// Read or set the Blackhole firmware TDP limit of one PCIe device at runtime (SMC message 0x22), and read the
// telemetry that says whether the new limit is safe and what now bounds AICLK.
// The setting lives in firmware RAM: no SPI write, and any chip reset restores the board default.
// The firmware refuses limits above chip_limits.max_tdp_limit (200 W in the fw 19.11 GALAXY table);
// tt-umd reads the limit back and throws on a refusal. `telem` only reads, so it is safe next to a running job.
//   tdp <pci_dev> get | set <watts> | restore | telem
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "tt-umd/firmware/firmware_info_provider.hpp"
#include "tt-umd/firmware/firmware_utils.hpp"
#include "tt-umd/tt_device/tt_device.hpp"

using namespace tt::umd;

template <typename T>
static std::string str(const std::optional<T>& v) {
    return v ? std::to_string(*v) : "n/a";
}

int main(int argc, char** argv) {
    const std::string cmd = argc > 2 ? argv[2] : "";
    if (!(cmd == "get" || cmd == "restore" || cmd == "telem" || (cmd == "set" && argc == 4))) {
        std::fprintf(stderr, "usage: %s <pci_dev> get | set <watts> | restore | telem\n", argv[0]);
        return 2;
    }
    const int dev = std::atoi(argv[1]);
    std::unique_ptr<TTDevice> d = TTDevice::create(dev);
    d->init_device();
    if (cmd == "set") {
        set_tdp_limit(d.get(), static_cast<uint32_t>(std::stoul(argv[3])));
    } else if (cmd == "restore") {
        restore_default_tdp_limit(d.get());
    }
    FirmwareInfoProvider* fw = d->get_firmware_info_provider();
    if (cmd != "telem") {
        std::printf(
            "dev %d fw %s tdp_limit %s W\n",
            dev,
            fw->get_firmware_version().to_string().c_str(),
            str(fw->get_tdp_limit()).c_str());
        return 0;
    }
    // One line: limit, vcore power, ASIC and hottest GDDR temperature, clock, and the max arbiter setting the ceiling.
    std::optional<double> gddr;
    if (const auto g = fw->get_aggregated_dram_telemetry()) {
        for (const auto& [m, t] : g->modules) {
            gddr = std::max(gddr.value_or(-1e9), std::max(t.dram_temperature_top, t.dram_temperature_bottom));
        }
    }
    std::string arb = "n/a", ceil = "n/a";
    if (const auto a = fw->get_aiclk_arbitration()) {
        ceil = std::to_string(a->max_freq_mhz);
        if (a->max_arbiter) {
            arb = std::to_string(static_cast<int>(*a->max_arbiter));
        }
    }
    const auto asic = fw->get_asic_temperature();
    std::printf(
        "dev %d tdp_limit %s tdp_w %s aiclk %s ceil %s max_arb %s asic_c %.1f gddr_c %.1f trips %s\n",
        dev,
        str(fw->get_tdp_limit()).c_str(),
        str(fw->get_tdp()).c_str(),
        str(fw->get_aiclk()).c_str(),
        ceil.c_str(),
        arb.c_str(),
        asic.value_or(-1),
        gddr.value_or(-1),
        str(fw->get_therm_trip_count()).c_str());
    return 0;
}
