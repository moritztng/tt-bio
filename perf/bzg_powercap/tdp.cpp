// Read or set the Blackhole firmware TDP limit of one PCIe device at runtime (SMC message 0x22).
// The setting lives in firmware RAM: no SPI write, and any chip reset restores the board default.
// The firmware refuses limits above chip_limits.max_tdp_limit (200 W in the fw 19.11 GALAXY table);
// tt-umd reads the limit back and throws on a refusal.
//   tdp <pci_dev> get | set <watts> | restore
#include <cstdio>
#include <cstdlib>
#include <string>

#include "tt-umd/firmware/firmware_info_provider.hpp"
#include "tt-umd/firmware/firmware_utils.hpp"
#include "tt-umd/tt_device/tt_device.hpp"

using namespace tt::umd;

int main(int argc, char** argv) {
    const std::string cmd = argc > 2 ? argv[2] : "";
    if (!(cmd == "get" || cmd == "restore" || (cmd == "set" && argc == 4))) {
        std::fprintf(stderr, "usage: %s <pci_dev> get | set <watts> | restore\n", argv[0]);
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
    const std::optional<uint32_t> limit = fw->get_tdp_limit();
    std::printf(
        "dev %d fw %s tdp_limit %s W\n",
        dev,
        fw->get_firmware_version().to_string().c_str(),
        limit ? std::to_string(*limit).c_str() : "n/a");
    return 0;
}
