#!/usr/bin/env bash
# bxf-of3: print one honest power/clock label for a .33 chip given its UMD id. Sourced by lanes.
#
# Law 1219A says a leg reads its own chip's cap rather than assuming the campaign's, and an hour
# of this row's lanes logged "unread" because I looked for tdp_limit in sysfs, where it is not.
# It is firmware RAM, read by the `tdp` binary, and `tdp` takes /dev/tenstorrent NODE numbers
# while lanes carry UMD ids.
#
# The map is MEASURED and published in state/bxf/GALAXY-CHIPS.md (bxf-orchestrator 09:0xZ):
#   UMD 0-15  -> node = UMD
#   UMD 16-23 -> node = UMD + 8      (nodes 24-31)
#   UMD 24-31 -> node = UMD - 8      (nodes 16-23)
# UMD enumerates by PCI bus ascending; the kernel puts the 81-88 boards last. RE-TAKE IT AFTER ANY
# REBOOT: node numbering is probe order, not a hardware constant, so this prints the node's PCI
# address alongside, which is the part that does not move.
of3_node_for_umd() {  # <umd> -> node
  local u=$1
  if   [ "$u" -lt 16 ]; then echo "$u"
  elif [ "$u" -lt 24 ]; then echo $((u + 8))
  else                       echo $((u - 8))
  fi
}

of3_chip_label() {  # <umd> -> "node=N pci=.. tdp=.. W aiclk=.. MHz"
  local u=$1 n pci clk cap
  n=$(of3_node_for_umd "$u")
  pci=$(basename "$(readlink -f "/sys/class/tenstorrent/tenstorrent!$n/device" 2>/dev/null)" 2>/dev/null)
  clk=$(cat "/sys/class/tenstorrent/tenstorrent!$n/tt_aiclk" 2>/dev/null)
  # Take the keeper's own lock: this read must never land inside a concurrent `tt-smi -r`.
  cap=$(flock -w 10 /tmp/bzg-reset.lock timeout 30 \
          /home/ttuser/bzg/bzg-powercap-160w/tdpbuild/build/tdp "$n" telem 2>/dev/null \
        | sed -nE 's/.*tdp_limit ([0-9]+).*/\1/p' | tail -1)
  echo "node=$n pci=${pci:-?} tdp=${cap:-UNREAD} W aiclk=${clk:-?} MHz"
}
