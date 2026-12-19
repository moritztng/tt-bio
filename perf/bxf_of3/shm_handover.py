"""Can a child process hand OpenFold3's host inputs back for free?

The in-process prefetch loses (the featurizer's Python fights ttnn dispatch for the GIL) and the
pickle form loses too (a served target's host inputs are 0.75-1.6 GB, ~2.25 s out and ~2.2 s in).
A child process has its own GIL, so the only question left is the handover, and torch can pass a
tensor's STORAGE by file descriptor instead of copying its bytes through a pipe.

This measures the handover alone, with no card: child featurizes, moves every tensor to shared
memory, sends; parent receives and compares against its own in-line featurization, tensor by
tensor, for bit-identity. Prints the three numbers the lever lives or dies on: child featurize,
share_memory_ cost, parent receive.

  python perf/bxf_of3/shm_handover.py --tree $WT --inputs 9TH6_512 [--fast]
"""
import argparse, dataclasses, json, os, sys, time
from pathlib import Path


def _tensors(obj, seen=None, path="", out=None):
    """Every torch tensor reachable through dicts/lists/dataclass-ish objects, with its path."""
    import torch
    seen = set() if seen is None else seen
    out = [] if out is None else out
    if id(obj) in seen:
        return out
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        out.append((path, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _tensors(v, seen, f"{path}.{k}", out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _tensors(v, seen, f"{path}[{i}]", out)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            _tensors(getattr(obj, f.name), seen, f"{path}.{f.name}", out)
    return out


def _child(tree, cfg, path, q):
    sys.path.insert(0, str(tree))
    import torch
    import torch.multiprocessing as mp
    # file_system, not the default fd passing: an fd handover makes the RECEIVER connect back to
    # the sender's resource-sharer thread, which a featurizing child cannot be relied on to serve
    # (EOFError in answer_challenge). This strategy names a /dev/shm segment instead, so the bytes
    # still never go through a pipe and the receiver needs nothing from the sender.
    mp.set_sharing_strategy("file_system")
    torch.set_grad_enabled(False)
    from tt_bio import esmfold2 as _E
    _E.set_progress(lambda *x, **k: None)
    from tt_bio.worker import openfold3_host_inputs
    t0 = time.perf_counter()
    host = openfold3_host_inputs(Path(path), cfg, quiet=True)
    t_feat = time.perf_counter() - t0
    t0 = time.perf_counter()
    n = 0
    for _, t in _tensors(host, path="host"):
        if not t.is_shared():
            t.share_memory_()
            n += 1
    t_share = time.perf_counter() - t0
    q.put({"host": host, "t_feat": t_feat, "t_share": t_share, "n_shared": n})
    q.put("SENT")                      # the parent acks, so the child outlives the fds it sent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    import torch
    import torch.multiprocessing as mp
    mp.set_sharing_strategy("file_system")
    torch.set_grad_enabled(False)
    from tt_bio import esmfold2 as _E
    from tt_bio.main import _resolve_sampling_steps
    from tt_bio.worker import openfold3_host_inputs, _ensure_local_artifacts
    _E.set_progress(lambda *x, **k: None)
    import tempfile
    work = Path(tempfile.mkdtemp(prefix="of3-shm-"))
    cfg = dict(model="openfold3", fast=a.fast, output_format="cif", recycling_steps=None,
               sampling_steps=_resolve_sampling_steps(None, "openfold3"), diffusion_samples=1, seed=101,
               trace=False, msa_dir=str(a.data / "msa"), msa_cache_only=True, struct_dir=str(work / "out"),
               use_msa_server=True, msa_db_path=None, use_envdb=False, msa_endpoint=None,
               single_sequence=False, msa_server_url="https://api.colabfold.com",
               msa_pairing_strategy="greedy", msa_server_username=None, msa_server_password=None,
               api_key_value=None, max_msa_seqs=8192, write_pae=False, write_pde=False,
               write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    ctx = mp.get_context("spawn")
    rows = []
    for name in a.inputs.split(","):
        p = a.data / "inputs" / f"{name}.yaml"
        q = ctx.Queue()
        pr = ctx.Process(target=_child, args=(str(tree), dict(cfg, job_id=name), str(p), q), daemon=True)
        t0 = time.perf_counter()
        pr.start()
        msg = q.get()                                   # blocks until the child has featurized
        t_recv_total = time.perf_counter() - t0
        t0 = time.perf_counter()
        got = msg["host"]
        tens = _tensors(got, path="host")
        touched = sum(int(t.reshape(-1)[0].item() != 12345.678) for _, t in tens if t.numel())
        t_touch = time.perf_counter() - t0
        q.get()                                          # the child's ack
        # The reference: this process featurizes the same input the way the serving path does.
        t0 = time.perf_counter()
        ref = openfold3_host_inputs(p, dict(cfg, job_id=name))
        t_inline = time.perf_counter() - t0
        rt = dict(_tensors(ref, path="host"))
        gt = dict(tens)
        same, diff, missing = 0, [], []
        for k, v in rt.items():
            if k not in gt:
                missing.append(k); continue
            o = gt[k]
            if v.shape == o.shape and v.dtype == o.dtype and torch.equal(v, o):
                same += 1
            else:
                diff.append(k)
        mb = sum(t.numel() * t.element_size() for _, t in tens) / 2**20
        pr.join(timeout=30)
        r = {"target": name, "fast": a.fast, "tensors": len(tens), "shared_mb": round(mb, 1),
             "child_featurize_s": round(msg["t_feat"], 3), "child_share_s": round(msg["t_share"], 3),
             "n_shared": msg["n_shared"],
             "parent_spawn_to_recv_s": round(t_recv_total, 3),
             "parent_touch_all_s": round(t_touch, 3), "touched": touched,
             "inline_featurize_s": round(t_inline, 3),
             "bit_identical": same, "differing": diff[:8], "missing": missing[:8]}
        rows.append(r)
        print(json.dumps(r), flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
