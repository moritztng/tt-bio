"""opendde-v2-wc-skel: card-free capture of the kernel descriptors a bench builds. Runs the bench on a mock Blackhole
(no /dev/tenstorrent open, no JIT) with ttnn.KernelDescriptor wrapped to log source, defines, compile-time args and the
compute config. usage: cap.py OUT.jsonl script.py args..."""
import json, os, runpy, sys
os.environ["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = os.path.expanduser("~/conf/opendde-v2/wc-skel/mock/bh0.yaml")
os.environ["TT_METAL_SLOW_DISPATCH_MODE"] = "1"
os.environ["TT_VISIBLE_DEVICES"] = "0"   # the mock cluster has one chip; no lease, no device node
out, script = sys.argv[1], sys.argv[2]
sys.argv = sys.argv[2:]
import tt_bio  # noqa: F401  (overlay redirect before ttnn)
import ttnn
LOG = open(out, "a")
_real = ttnn.KernelDescriptor
class _P:
    def __call__(self, *a, **k):
        cfg = k.get("config")
        rec = dict(src=str(k.get("kernel_source")), cta=[int(x) for x in (k.get("compile_time_args") or [])],
                   defines=[list(d) for d in (k.get("defines") or [])], cfg=type(cfg).__name__)
        for at in ("math_fidelity", "math_approx_mode", "fp32_dest_acc_en", "dst_full_sync_en", "bfp8_pack_precise",
                   "unpack_to_dest_mode"):
            try: rec[at] = str(getattr(cfg, at))
            except Exception: pass
        LOG.write(json.dumps(rec) + "\n"); LOG.flush()
        return _real(*a, **k)
    def __getattr__(self, n): return getattr(_real, n)
ttnn.KernelDescriptor = _P()
import tt_bio.tenstorrent as _T
_T._device = ttnn.open_device(device_id=0)   # the mock chip, opened here so get_device() takes no card lease
runpy.run_path(script, run_name="__main__")
