"""Shared pieces for bzg-variant-fidelity: the Boltz-2 B=8 cfcb_512 setup, an arm spec applied to main's served lever
set, a triangle-attention fidelity counter and the 20 Hz sysfs sampler (read-only telemetry).

Lifted from perf/bzg_kl_joules/common.py (bzg-kl-joules), with the lever toggle generalised: an arm is a spec
like `-triatt_lofi` or `-triatt_lofi+triatt_lofi_lx` applied to the set the model was built with, so the base
arm can be main AS SHIPPED (which already carries `triatt_lofi`)."""
from __future__ import annotations

import glob
import hashlib
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))
FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"


def digest(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.float().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


class Sampler:
    """20 Hz read of one chip's sysfs telemetry into memory: (t, aiclk, W, A, C, mV). Copied from bzg-power."""

    def __init__(self, node: int, hz: float = 20.0):
        d = f"/sys/class/tenstorrent/tenstorrent!{node}"
        h = glob.glob(f"{d}/device/hwmon/hwmon*")[0]
        self.paths = [f"{d}/tt_aiclk", f"{h}/power1_input", f"{h}/curr1_input", f"{h}/temp1_input", f"{h}/in0_input"]
        self.pmax = int(open(f"{h}/power1_max").read()) / 1e6
        self.period = 1.0 / hz
        self.rows: list[tuple] = []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def read(self):
        v = []
        for p in self.paths:
            with open(p) as f:
                v.append(int(f.read()))
        return (time.perf_counter(), v[0], v[1] / 1e6, v[2] / 1e3, v[3] / 1e3, v[4])

    def _run(self):
        nxt = time.perf_counter()
        while not self._stop.is_set():
            try:
                self.rows.append(self.read())
            except (OSError, ValueError):
                pass
            nxt += self.period
            dt = nxt - time.perf_counter()
            if dt > 0:
                self._stop.wait(dt)
            else:
                nxt = time.perf_counter()

    def start(self):
        self._th.start()
        return self

    def stop(self):
        self._stop.set()
        self._th.join()

    def window(self, t0, t1):
        return [r for r in self.rows if t0 <= r[0] < t1]


def summ(rows, pmax, t_s=None):
    if not rows:
        return {"n": 0}
    W = [r[2] for r in rows]
    A = [r[1] for r in rows]
    out = dict(n=len(rows), W_mean=round(statistics.fmean(W), 1), W_max=round(max(W), 1),
               frac_above_pmax=round(sum(w > pmax for w in W) / len(W), 3),
               aiclk_med=statistics.median(A), aiclk_min=min(A), aiclk_max=max(A),
               I_mean=round(statistics.fmean(r[3] for r in rows), 1), T_max=round(max(r[4] for r in rows), 1),
               V_mean=round(statistics.fmean(r[5] for r in rows), 1))
    if t_s is not None:
        out["J"] = round(out["W_mean"] * t_s, 2)
    return out


def node_of(chip: int) -> int:
    from tt_bio.runtime import umd_index_to_dev_node
    return umd_index_to_dev_node()[chip]


def fidelity_counter() -> dict:
    """Count the fidelity every triangle-attention SDPA call is launched with, by wrapping
    `tenstorrent.triatt_lofi_on` where both call sites (`triatt_sdpa_tail.sdpa_tail`, `triatt_sdpa._ckc`) read
    it, passing the caller's `ending` variant straight through (`triatt_lofi_sn` reads it). Returns {"LoFi": n, "HiFi2": n}, which is what proves a scoped arm is actually scoped."""
    import tt_bio.tenstorrent as T
    seen: dict[str, int] = {}
    orig = T.triatt_lofi_on

    def counted(ending=None):
        v = orig(ending)
        k = "LoFi" if v else "HiFi2"
        seen[k] = seen.get(k, 0) + 1
        return v

    # Both call sites do `from .tenstorrent import triatt_lofi_on` inside the function body, so they pick the
    # wrapper up on the next call; no other patch point is needed.
    T.triatt_lofi_on = counted
    return seen


def trimul_counter() -> dict:
    """Count the fidelity every triangle-multiplication in-projection is launched with, by wrapping
    `tenstorrent.trimul_gin_hifi2_on` at its single read point (both call sites in `TriangleMultiplication`
    pass their own `self.ending`). Returns {"HiFi2": n, "trunk": n}: `trimul_gin_hifi2_sn` is scoped when the
    two counts are 1:1 and the unscoped lever when `trunk` is 0."""
    import tt_bio.tenstorrent as T
    seen: dict[str, int] = {}
    orig = T.trimul_gin_hifi2_on

    def counted(ending=None):
        v = orig(ending)
        k = "HiFi2" if v else "trunk"
        seen[k] = seen.get(k, 0) + 1
        return v

    T.trimul_gin_hifi2_on = counted
    return seen


def sequence(n: int | None = None, shift: int = 0) -> str:
    seq = next(ln.split(":", 1)[1].strip() for ln in FIXTURE.read_text().splitlines()
               if ln.strip().startswith("sequence:"))
    k = shift % len(seq)
    seq = seq[k:] + seq[:k]
    if n is not None:
        seq = (seq * (n // len(seq) + 1))[:n]
    return seq


def load(tag: str, seqs: list[str]):
    """Load Boltz-2 the way the census/ABBA harnesses do (3 recycles, 200 steps, 1 sample, diffusion trace) and
    prepare one batch per sequence. Returns (state, model, batches)."""
    import torch
    torch.set_grad_enabled(False)
    from tt_bio.main import ensure_p300_mesh_descriptor, to_batch
    ensure_p300_mesh_descriptor()
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")
    work = Path(tempfile.mkdtemp(prefix=f"bzg-variant-fidelity-{tag}-"))
    paths = []
    for i, s in enumerate(seqs):
        p = work / f"v{i}.yaml"
        p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                     f"      sequence: {s}\n      msa: empty\n")
        paths.append(p)
    cfg = dict(model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
               diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
               use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
               msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run(f"bzg-variant-fidelity-{tag}", cfg)
    state.pfn = lambda *x, **k: None
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]
    return state, state.model, batches


def parse_spec(spec: str) -> tuple[frozenset, frozenset]:
    """`-triatt_lofi+triatt_lofi_lx` -> (levers to drop, levers to add). An empty spec is main as shipped."""
    drop, add, cur, sign = set(), set(), "", None
    for ch in spec.strip():
        if ch in "+-":
            if cur:
                (add if sign == "+" else drop).add(cur)
            cur, sign = "", ch
        else:
            cur += ch
    if cur:
        (add if sign == "+" else drop).add(cur)
    return frozenset(drop), frozenset(add)


def set_arm(model, spec: str, base: frozenset):
    """Apply an arm spec to the served set (`model._levers`, frozen at build). `triatt_lofi` and its scoped form
    `triatt_lofi_lx` are read per triangle-attention call (`tenstorrent.triatt_lofi_on`), never at build, so
    swapping the set is the whole switch."""
    drop, add = parse_spec(spec)
    model._levers = frozenset((set(base) - set(drop)) | set(add))
    return model._levers
