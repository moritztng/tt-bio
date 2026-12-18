import json
import sys

for path in sys.argv[1:]:
    d = json.load(open(path))
    print("=" * 100)
    print("%s  samples=%s mps=%s fast=%s card=%s" % (
        path.split("/")[-1], d["samples"], d.get("max_parallel_samples"), d["fast"], d["card"]))
    b = d["bare_warm"]
    print("  bare warm fold %.3fs (wall %.3fs, main_cpu %.3fs, host_frac %.3f) aiclk %s" % (
        b["fold_s"], b["wall_s"], b["main_cpu_s"], b["host_frac_main"],
        b.get("aiclk")))
    tot = sum(s["total_s"] for s in d["stages"])
    print("  stage split (sum %.2fs):" % tot)
    for s in d["stages"]:
        print("    %-22s %8.3fs %5.1f%%  main_cpu=%7.3fs (%4.0f%% of stage)  n=%d" % (
            s["stage"], s["total_s"], 100 * s["total_s"] / tot, s["main_cpu_s"],
            100 * s["main_cpu_s"] / max(s["total_s"], 1e-9), s["calls"]))
    print("  family host vs drain:")
    for f in d["family_host_drain"]:
        print("    %-22s charged=%8.3fs host=%8.3fs drain=%8.3fs host%%=%5.1f n=%d" % (
            f["family"], f["charged_s"], f["host_s"], f["drain_s"], 100 * f["host_share"], f["calls"]))
    print("  families (whole-call timing):")
    for f in d["families"][:8]:
        print("    %-22s %8.3fs n=%-6d %8.3f ms/call" % (
            f["family"], f["total_s"], f["calls"], f["ms_per_call"]))
    sam = [r for r in d["subops"] if r["family"].startswith("sampler")]
    print("  top sampler subops (%d charged):" % len(sam))
    for r in sam[:15]:
        print("    %-34s %8.3fs host=%7.3fs drain=%7.3fs n=%-6d %7.3f ms/call" % (
            r["subop"], r["total_s"], r["host_s"], r["drain_s"], r["calls"], r["ms_per_call"]))
    print("  top 10 subops overall:")
    for r in d["subops"][:10]:
        print("    %-14s %-30s %8.3fs host=%7.3fs drain=%7.3fs n=%-6d" % (
            r["family"], r["subop"], r["total_s"], r["host_s"], r["drain_s"], r["calls"]))
