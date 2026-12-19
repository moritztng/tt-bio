"""Price OF3's msa_feat upload: float32 host tilize (main today) vs bf16 row-major + device tilize."""
import sys, time, torch
from tt_bio import tenstorrent as T
import ttnn
D, N = int(sys.argv[1]), int(sys.argv[2])
g = torch.Generator().manual_seed(0)
oh = torch.nn.functional.one_hot(torch.randint(0, 32, (D, N), generator=g), 32).float()
hd = (torch.rand(D, N, generator=g) < 0.1).float()
dv = torch.atan(torch.rand(D, N, generator=g) * 3) * (2 / torch.pi) * hd
f32 = torch.cat([oh, hd[..., None], dv[..., None]], -1).unsqueeze(0).contiguous()
dev = T.get_device()
def run(tag, fn, reps=3):
    ts = []
    for _ in range(reps):
        ttnn.synchronize_device(dev); t0 = time.perf_counter()
        x = fn(); ttnn.synchronize_device(dev); ts.append(time.perf_counter() - t0)
        out = ttnn.to_torch(x); ttnn.deallocate(x)
    print(f"{tag}: " + " ".join(f"{t:.3f}" for t in ts) + " s", flush=True)
    return out
a = run("f32 host tilize (main)", lambda: T._msa_feat_up(f32))
b = run("host .to(bf16) + device tilize", lambda: T._msa_feat_up(f32.to(torch.bfloat16)))
t0 = time.perf_counter(); f32.to(torch.bfloat16); print(f"  of which host cast: {time.perf_counter()-t0:.3f} s")
print("shape", tuple(a.shape), "bit-identical:", torch.equal(a.view(torch.int16), b.view(torch.int16)),
      "max|diff|", (a.float() - b.float()).abs().max().item())
print("host bf16 == device-read bf16 of f32 path:", torch.equal(a[..., :34].float(), f32.to(torch.bfloat16).float()))
