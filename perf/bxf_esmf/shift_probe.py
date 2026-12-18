import torch, ttnn
from tt_bio.tenstorrent import upload, get_device
dev = get_device()
x = torch.tensor([[0x12345678, -0x12345678, 0x7fffffff, -1, 0x80000000 - 2**32, 5, 0x00010001, 0x40000000]] * 32 + [[0] * 8] * 0, dtype=torch.int32)
x = torch.nn.functional.pad(x, (0, 24))
xt = upload(x.reshape(1, 1, 32, 32), dtype=ttnn.int32, device=dev)
for s in (1, 16, 31, 32, 33, 34, 48):
    y = ttnn.to_torch(ttnn.bitwise_and(ttnn.bitwise_right_shift(xt, s), 1)).reshape(32, 32)[0, :8].tolist()
    ref_mod = [((v & 0xffffffff) >> (s & 31)) & 1 for v in x[0, :8].tolist()]
    print(s, y, "mod32:", ref_mod, flush=True)
