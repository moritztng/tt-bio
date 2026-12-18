# Build a probe copy of tt_bio whose _atom_kvw measures the linear's static CB footprint (deliberate clash).
import sys, pathlib
src = pathlib.Path(sys.argv[1]).read_text()
anchor = "        kvw_mc = (ttnn.L1_MEMORY_CONFIG\n                  if lever(\"dit_act_l1\")"
assert src.count(anchor) == 1
src = src.replace(anchor, "        if os.environ.get(\"KVW_PROBE\"):\n            _kvw_probe(self, s, kvw_w, kvw_b, B, F, D, H, dh, dev)\n" + anchor)
src += r'''

def _kvw_probe(self, s, kvw_w, kvw_b, B, F, D, H, dh, dev):
    import sys
    seen = globals().setdefault("_KVW_PROBE_SEEN", set())
    if (B, F, s.dtype) in seen:
        return
    seen.add((B, F, s.dtype))
    nbytes = _padded_bytes((B, F, 3 * H * dh), 2)
    per_core = _matmul_cb_budget()
    cores = COMPUTE_GRID_MAIN[0] * COMPUTE_GRID_MAIN[1]
    admit = _l1_fits(nbytes, 2.5, _PAIR_L1_CONSUMER_RESERVE)
    x = ttnn.zeros((B, F, D), dtype=s.dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    yo = ttnn.zeros((B, F, 3 * H * dh), dtype=_dtype(), layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    fill, msg = [], ""
    tiles = 130 * 512
    while tiles >= 1:
        try:
            fill.append(ttnn.zeros((1, 1, 32, 32 * tiles), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                   device=dev, memory_config=ttnn.L1_MEMORY_CONFIG))
        except Exception:                                                     # noqa: BLE001
            tiles //= 2
    try:
        y = ttnn.linear(x, kvw_w, bias=kvw_b, compute_kernel_config=self.compute_kernel_config,
                        core_grid=CORE_GRID_MAIN, dtype=_dtype(), memory_config=ttnn.L1_MEMORY_CONFIG,
                        optional_output_tensor=yo)
        msg = "NO CLASH"
    except Exception as e:                                                    # noqa: BLE001
        m = re.search(r"allocated at (\d+) and static circular buffer region ends at (\d+)", str(e))
        msg = f"lowest_l1={m.group(1)} cb_end={m.group(2)}" if m else ("ERR " + str(e)[:200].replace("\n", " "))
    for t in fill:
        ttnn.deallocate(t)
    ttnn.deallocate(x)
    ttnn.deallocate(yo)
    print(f"KVW_PROBE L1 B={B} F={F} D={D} N={3*H*dh} M_t={-(-B*F//32)} nbytes={nbytes} per_core={per_core} "
          f"cores={cores} grid={COMPUTE_GRID_MAIN} admit640={admit} fills={len(fill)} {msg}", file=sys.stderr, flush=True)
'''
pathlib.Path(sys.argv[2]).write_text(src)
