# DiffDock-L release-gate leg

`gate_pb2_blackhole.json` is the `diffdock-pb2` card run behind the two DiffDock-L rows in
`docs/implementation-parity.md`: one Blackhole chip, 2026-11-30, 433 s for 8 docks.
`gate_pb2_blackhole.aiclk` is the chip clock sampled every 5 s during it (time, MHz, box load):
1350 MHz on 71 of 88 samples. The leg is a pass/fail accuracy check, no timing is taken from it.

`scripts/release_gate.py::run_diffdock_pose` writes its poses to `gate_parity/` here, which is
not committed.
