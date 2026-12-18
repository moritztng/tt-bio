"""Process-isolated host pipeline for Boltz-2 (featurisation + CIF write-out).

Why a separate process instead of a thread:
  `prepare_features` and `write_result` (`to_mmcif`) are pure-Python/CPU-tensor work
  that hold the GIL for ~0.3-0.55 s/fold. Running them on a background thread beside
  `Boltz2.predict_many` contends on the GIL with device dispatch, costing +0.10-0.13 s/fold
  at width-16 on Blackhole even with a 20 us switch interval (state/bzg/HOSTGIL.md).

How it works:
  - Uses ``multiprocessing.get_context("spawn")`` so it is safe to start before OR after
    opening Tenstorrent devices (no ``fork()`` of UMD file descriptors or threads) and
    imports no ``ttnn`` in the worker process.
  - Transfers input feature tensors zero-copy through a 2-slot ring of anonymous Linux
    ``memfd`` shared-memory arenas (no ``/dev/shm`` files, automatically reclaimed by the
    kernel even on ``SIGKILL``). Unpacking 16 x 77 tensors (~1.54 GB) via
    ``torch.frombuffer`` takes ~1.3 ms on the main thread.
  - Keeps ``input_struct`` and ``record`` inside the host worker process keyed by block id
    so they never cross IPC, and transfers only the compact prediction tensors required by
    ``write_result`` (< 1 MB for 16 standard CIF folds).
"""
from __future__ import annotations

import ctypes
import gc
import hashlib
import mmap
import multiprocessing as mp
import os
import threading
import time
from concurrent.futures import Future
from multiprocessing.reduction import recv_handle, send_handle
from pathlib import Path
from typing import Any

import torch

_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float64": torch.float64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}
_NAME_BY_DTYPE: dict[torch.dtype, str] = {v: k for k, v in _DTYPE_BY_NAME.items()}

_ALIGN = 64
_DEFAULT_SLOT_BYTES = 1800 * 1024 * 1024  # 1.8 GiB fits width-16 @ 512 tokens (~1.54 GB)
_SCALAR_KEYS = (
    "confidence_score",
    "ptm",
    "iptm",
    "ligand_iptm",
    "protein_iptm",
    "complex_plddt",
    "complex_iplddt",
    "complex_pde",
    "complex_ipde",
)


def _align(n: int) -> int:
    return (n + _ALIGN - 1) & ~(_ALIGN - 1)


def _create_memfd(name: str, size: int) -> int:
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.memfd_create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    libc.memfd_create.restype = ctypes.c_int
    fd = libc.memfd_create(name.encode("ascii"), 0)
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    try:
        os.ftruncate(fd, size)
    except BaseException:
        os.close(fd)
        raise
    return fd


class _ArenaSlot:
    """One reusable anonymous memfd arena mapped into both parent and worker."""

    def __init__(self, fd: int, size: int) -> None:
        self.fd = fd
        self.size = size
        self.mm = mmap.mmap(fd, size)

    def _close_mmap(self) -> None:
        if self.mm is not None:
            try:
                self.mm.close()
            except BufferError:
                gc.collect()
                self.mm.close()
            self.mm = None

    def grow(self, new_size: int) -> None:
        self._close_mmap()
        os.ftruncate(self.fd, new_size)
        self.size = new_size
        self.mm = mmap.mmap(self.fd, new_size)

    def remap(self, new_size: int) -> None:
        if new_size != self.size:
            self._close_mmap()
            self.size = new_size
            self.mm = mmap.mmap(self.fd, new_size)

    def close(self) -> None:
        self._close_mmap()
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


def _pack_batches_into_slot(slot: _ArenaSlot, batches: list[dict[str, Any]]) -> tuple[int, list[dict[str, Any]]]:
    """Pack a list of CPU batch dicts (excluding ``record``) into ``slot``.

    Returns ``(arena_size, manifests)`` where each manifest maps key ->
    ``("T", dtype_name, shape, offset, numel)`` or ``("V", python_value)``.
    """
    # Pass 1: compute total aligned bytes and make tensors contiguous once.
    prepped: list[list[tuple[str, Any]]] = []
    needed = 0
    for b in batches:
        items: list[tuple[str, Any]] = []
        for k, v in b.items():
            if k == "record":
                continue
            if isinstance(v, torch.Tensor):
                if v.device.type != "cpu":
                    v = v.cpu()
                if not v.is_contiguous():
                    v = v.contiguous()
                nbytes = v.numel() * v.element_size()
                if nbytes > 0:
                    needed = _align(needed) + nbytes
                items.append((k, v))
            else:
                items.append((k, ("V", v)))
        prepped.append(items)

    if needed > slot.size:
        new_size = _align(max(needed + 64 * 1024 * 1024, int(slot.size * 1.5)))
        slot.grow(new_size)

    # Pass 2: copy tensors contiguously into the memfd arena.
    off = 0
    manifests: list[dict[str, Any]] = []
    mm = slot.mm
    for items in prepped:
        mf: dict[str, Any] = {}
        for k, v in items:
            if isinstance(v, torch.Tensor):
                dname = _NAME_BY_DTYPE[v.dtype]
                shape = tuple(v.shape)
                numel = v.numel()
                if numel == 0:
                    mf[k] = ("E", dname, shape)
                else:
                    off = _align(off)
                    dst = torch.frombuffer(mm, dtype=v.dtype, count=numel, offset=off).view(shape)
                    dst.copy_(v)
                    mf[k] = ("T", dname, shape, off, numel)
                    off += numel * v.element_size()
            else:
                mf[k] = v
        manifests.append(mf)
    return slot.size, manifests


def _unpack_batches_from_slot(slot: _ArenaSlot, arena_size: int, manifests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Zero-copy reconstruct batch dicts viewing ``slot.mm`` via ``torch.frombuffer``."""
    slot.remap(arena_size)
    mm = slot.mm
    batches: list[dict[str, Any]] = []
    for mf in manifests:
        b: dict[str, Any] = {}
        for k, desc in mf.items():
            tag = desc[0]
            if tag == "T":
                _, dname, shape, off, numel = desc
                b[k] = torch.frombuffer(mm, dtype=_DTYPE_BY_NAME[dname], count=numel, offset=off).view(shape)
            elif tag == "E":
                _, dname, shape = desc
                b[k] = torch.empty(shape, dtype=_DTYPE_BY_NAME[dname])
            else:
                b[k] = desc[1]
        batches.append(b)
    return batches


def _compact_pred(pred: dict[str, Any], *, write_pae: bool, write_pde: bool, write_embeddings: bool) -> dict[str, Any]:
    """Extract only the host tensors ``write_result`` needs (< 60 KB/fold for standard CIF)."""
    if pred.get("exception"):
        return {"exception": True}
    out: dict[str, Any] = {
        "exception": False,
        "coords": pred["coords"].detach().cpu(),
        "masks": pred["masks"].detach().cpu().clone(),
    }
    if "plddt" in pred and pred["plddt"] is not None:
        out["plddt"] = pred["plddt"].detach().cpu()
    for k in _SCALAR_KEYS:
        if k in pred:
            v = pred[k]
            out[k] = v.detach().cpu() if isinstance(v, torch.Tensor) else v
    if "pair_chains_iptm" in pred:
        pci = pred["pair_chains_iptm"]
        out["pair_chains_iptm"] = {
            i: {j: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for j, v in row.items()}
            for i, row in pci.items()
        }
    if write_pae:
        if "pae" in pred:
            out["pae"] = pred["pae"].detach().cpu()
        if "pde" in pred:
            out["pde"] = pred["pde"].detach().cpu()
        if "pdistogram" in pred:
            out["pdistogram"] = pred["pdistogram"].detach().cpu()
        if "token_masks" in pred:
            out["token_masks"] = pred["token_masks"].detach().cpu().clone()
    if write_pde and "pde" in pred and "pde" not in out:
        out["pde"] = pred["pde"].detach().cpu()
        if "token_masks" in pred and "token_masks" not in out:
            out["token_masks"] = pred["token_masks"].detach().cpu().clone()
    if write_embeddings:
        if "s" in pred:
            out["s"] = pred["s"].detach().cpu()
        if "z" in pred:
            out["z"] = pred["z"].detach().cpu()
    return out


def _worker_main(
    conn,
    init_cfg: dict[str, Any],
    n_slots: int,
    slot_size: int,
    nice: int,
    torch_threads: int,
    sched_idle: bool = False,
) -> None:
    """Entry point for the spawned Boltz-2 host worker (CPU only, never imports ttnn)."""
    try:
        if sched_idle and hasattr(os, "SCHED_IDLE") and hasattr(os, "sched_setscheduler"):
            try:
                os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
            except OSError:
                if nice:
                    try:
                        os.nice(nice)
                    except OSError:
                        pass
        elif nice:
            try:
                os.nice(nice)
            except OSError:
                pass
        torch.set_grad_enabled(False)
        if torch_threads:
            torch.set_num_threads(torch_threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass

        from tt_bio.data.featurizer import Boltz2Featurizer
        from tt_bio.data.mol import load_canonicals
        from tt_bio.data.tokenize import Boltz2Tokenizer
        from tt_bio.main import prepare_features, to_batch, write_result

        mol_dir = Path(init_cfg["mol_dir"])
        msa_dir = Path(init_cfg["msa_dir"])
        slots: list[_ArenaSlot] = []
        try:
            for _ in range(n_slots):
                fd = recv_handle(conn)
                slots.append(_ArenaSlot(fd, slot_size))

            ccd = load_canonicals(mol_dir)
            tokenizer = Boltz2Tokenizer()
            featurizer = Boltz2Featurizer()
            cpu_dev = torch.device("cpu")
        except BaseException as exc:
            import traceback
            try:
                conn.send(("init_err", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))
            except OSError:
                pass
            return

        # Keep (record, input_struct) per block_id in worker RAM so they never cross IPC.
        meta_store: dict[int, list[tuple[Any, Any]]] = {}

        conn.send(("ready", os.getpid()))

        while True:
            try:
                msg = conn.recv()
            except EOFError:
                break
            cmd = msg[0]
            if cmd == "stop":
                break
            if cmd == "prep":
                _, req_id, block_id, slot_idx, path_strs, prep_kw = msg
                try:
                    t0 = time.perf_counter()
                    c0 = time.thread_time()
                    batches = []
                    meta = []
                    for ps in path_strs:
                        feats, st = prepare_features(
                            Path(ps),
                            ccd=ccd,
                            mol_dir=mol_dir,
                            msa_dir=msa_dir,
                            tokenizer=tokenizer,
                            featurizer=featurizer,
                            use_msa=prep_kw["use_msa"],
                            msa_url=prep_kw["msa_url"],
                            msa_strategy=prep_kw["msa_strategy"],
                            msa_user=prep_kw["msa_user"],
                            msa_pass=prep_kw["msa_pass"],
                            api_key=prep_kw["api_key"],
                            max_msa=prep_kw["max_msa"],
                            msa_db_path=prep_kw.get("msa_db_path"),
                            use_envdb=prep_kw.get("use_envdb", False),
                            method=prep_kw.get("method"),
                            single_sequence=prep_kw.get("single_sequence", False),
                            seed=prep_kw.get("seed", 0),
                        )
                        b = to_batch(feats, cpu_dev)
                        meta.append((b["record"], st))
                        batches.append(b)
                    arena_size, manifests = _pack_batches_into_slot(slots[slot_idx], batches)
                    meta_store[block_id] = meta
                    wall_s = time.perf_counter() - t0
                    cpu_s = time.thread_time() - c0
                    conn.send(("prep_ok", req_id, block_id, slot_idx, arena_size, manifests, wall_s, cpu_s))
                except BaseException as exc:
                    import traceback
                    conn.send(("err", req_id, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))
            elif cmd == "write":
                _, req_id, block_id, preds, sdir_str, write_kw, compute_digests = msg
                try:
                    t0 = time.perf_counter()
                    c0 = time.thread_time()
                    meta = meta_store.pop(block_id)
                    sdir = Path(sdir_str)
                    sdir.mkdir(parents=True, exist_ok=True)
                    metrics_list = []
                    plddts = []
                    fmt = write_kw["output_format"]
                    w_pae = write_kw["write_pae"]
                    w_pde = write_kw["write_pde"]
                    w_emb = write_kw["write_embeddings"]
                    cutoff = write_kw.get("contact_cutoff", 8.0)
                    for (rec_list, st), pred in zip(meta, preds):
                        mini_batch = {"record": rec_list}
                        if "token_masks" in pred:
                            mini_batch["token_pad_mask"] = pred["token_masks"]
                        m, _best = write_result(
                            pred, mini_batch, st, sdir, fmt, w_pae, w_pde, w_emb, cutoff
                        )
                        metrics_list.append(m)
                        plddts.append(round(float(m["plddt"]), 6) if m else 0.0)
                    digests = (
                        sorted(hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sdir.rglob(f"*.{fmt}"))
                        if compute_digests
                        else []
                    )
                    wall_s = time.perf_counter() - t0
                    cpu_s = time.thread_time() - c0
                    conn.send(("write_ok", req_id, digests, plddts, metrics_list, wall_s, cpu_s))
                except BaseException as exc:
                    import traceback
                    conn.send(("err", req_id, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))
            elif cmd == "drop":
                _, block_id = msg
                meta_store.pop(block_id, None)
    finally:
        for s in locals().get("slots", ()):
            s.close()
        conn.close()


class Boltz2HostProcess:
    """Spawned CPU-only host process for Boltz-2 featurisation and CIF write-out.

    Zero GIL contention with the device-driving process. Input batches move through a
    2-slot ``memfd`` ring buffer (zero-copy ``torch.frombuffer`` in parent); output
    predictions move back in compact form (< 60 KB/fold for standard CIFs).
    """

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        n_slots: int = 2,
        slot_bytes: int = _DEFAULT_SLOT_BYTES,
        nice: int = 10,
        torch_threads: int = 1,
        sched_idle: bool = False,
    ) -> None:
        self._cfg = dict(cfg)
        self._n_slots = n_slots
        self._lock = threading.Lock()
        self._req_seq = 0
        self._block_seq = 0
        self._pending: dict[int, tuple[str, Future]] = {}
        self._free_slots: list[int] = list(range(n_slots))
        self._slot_cond = threading.Condition(self._lock)
        self._closed = False

        ctx = mp.get_context("spawn")
        self._parent_conn, child_conn = ctx.Pipe(duplex=True)

        self._slots: list[_ArenaSlot] = []
        for i in range(n_slots):
            fd = _create_memfd(f"ttbio_host_{os.getpid()}_{i}", slot_bytes)
            self._slots.append(_ArenaSlot(fd, slot_bytes))

        init_cfg = {
            "mol_dir": str(cfg["mol_dir"]),
            "msa_dir": str(cfg["msa_dir"]),
        }
        # Ensure spawned child imports tt_bio from the exact same tree as the parent
        # and stays strictly single/low-thread with passive OMP (never competes for
        # both hyperthreads of the chip's core pair).
        repo_root = str(Path(__file__).resolve().parents[1])
        old_pypath = os.environ.get("PYTHONPATH")
        n_omp = str(max(1, int(torch_threads or 1)))
        child_env = {
            "PYTHONPATH": f"{repo_root}:{old_pypath}" if old_pypath else repo_root,
            "OMP_NUM_THREADS": n_omp,
            "MKL_NUM_THREADS": n_omp,
            "OPENBLAS_NUM_THREADS": n_omp,
            "OMP_WAIT_POLICY": "PASSIVE",
            "GOMP_SPINCOUNT": "0",
            "KMP_BLOCKTIME": "0",
            "NUMPY_MADVISE_HUGEPAGE": "0",
        }
        saved_env = {k: os.environ.get(k) for k in child_env}
        os.environ.update(child_env)
        try:
            self._proc = ctx.Process(
                target=_worker_main,
                args=(child_conn, init_cfg, n_slots, slot_bytes, nice, torch_threads, sched_idle),
                name="tt-bio-hostproc",
                daemon=True,
            )
            self._proc.start()
        finally:
            for k, old_v in saved_env.items():
                if old_v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_v
        child_conn.close()

        try:
            for s in self._slots:
                send_handle(self._parent_conn, s.fd, self._proc.pid)

            if not self._parent_conn.poll(60.0):
                raise RuntimeError("Boltz2HostProcess timed out waiting for worker ready")
            ready = self._parent_conn.recv()
            if not (isinstance(ready, tuple) and ready[0] == "ready"):
                raise RuntimeError(f"Boltz2HostProcess failed to start: {ready!r}")
            self.worker_pid: int = int(ready[1])
        except BaseException:
            self._closed = True
            if self._proc.is_alive():
                self._proc.terminate()
            self._proc.join(timeout=5.0)
            try:
                self._parent_conn.close()
            except OSError:
                pass
            for s in self._slots:
                s.close()
            self._slots.clear()
            raise

        # Lightweight reader thread ONLY sleeps on pipe poll/recv (zero CPU, zero GIL hold)
        # to resolve Futures asynchronously as responses arrive.
        self._reader = threading.Thread(target=self._read_loop, name="tt-bio-hostproc-rx", daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        while True:
            try:
                msg = self._parent_conn.recv()
            except (EOFError, OSError):
                with self._lock:
                    for _, (_, fut) in list(self._pending.items()):
                        if not fut.done():
                            fut.set_exception(EOFError("Boltz2HostProcess exited unexpectedly"))
                    self._pending.clear()
                return
            kind = msg[0]
            req_id = msg[1]
            with self._lock:
                entry = self._pending.pop(req_id, None)
            if entry is None:
                continue
            _, fut = entry
            if kind == "err":
                fut.set_exception(RuntimeError(msg[2]))
            elif kind == "prep_ok":
                _, _, block_id, slot_idx, arena_size, manifests, wall_s, cpu_s = msg
                fut.set_result((block_id, slot_idx, arena_size, manifests, wall_s, cpu_s))
            elif kind == "write_ok":
                _, _, digests, plddts, metrics_list, wall_s, cpu_s = msg
                fut.set_result((digests, plddts, metrics_list, wall_s, cpu_s))

    def submit_prep(self, paths: list[Path], cfg: dict[str, Any] | None = None) -> Future:
        """Queue featurisation of ``paths`` in the host worker.

        Returns a Future resolving to ``(block_id, slot_idx, arena_size, manifests, wall_s, cpu_s)``.
        Call :meth:`unpack_prep` on the Future result to obtain zero-copy CPU batches and
        call :meth:`release_slot` once ``predict_many`` has finished reading them.
        """
        c = cfg if cfg is not None else self._cfg
        prep_kw = {
            "use_msa": c["use_msa_server"],
            "msa_url": c["msa_server_url"],
            "msa_strategy": c["msa_pairing_strategy"],
            "msa_user": c["msa_server_username"],
            "msa_pass": c["msa_server_password"],
            "api_key": c["api_key_value"],
            "max_msa": c["max_msa_seqs"],
            "msa_db_path": c.get("msa_db_path"),
            "use_envdb": c.get("use_envdb", False),
            "method": c.get("method"),
            "single_sequence": c.get("single_sequence", False),
            "seed": int(c.get("seed") or 0),
        }
        fut: Future = Future()
        with self._slot_cond:
            while not self._free_slots and not self._closed:
                self._slot_cond.wait()
            if self._closed:
                raise RuntimeError("Boltz2HostProcess is closed")
            slot_idx = self._free_slots.pop(0)
            self._req_seq += 1
            req_id = self._req_seq
            self._block_seq += 1
            block_id = self._block_seq
            self._pending[req_id] = ("prep", fut)
            self._parent_conn.send(("prep", req_id, block_id, slot_idx, [str(p) for p in paths], prep_kw))
        return fut

    def unpack_prep(self, prep_result: tuple) -> tuple[int, int, list[dict[str, Any]], float, float]:
        """Zero-copy reconstruct CPU batches from a completed :meth:`submit_prep` result."""
        block_id, slot_idx, arena_size, manifests, wall_s, cpu_s = prep_result
        batches = _unpack_batches_from_slot(self._slots[slot_idx], arena_size, manifests)
        return block_id, slot_idx, batches, wall_s, cpu_s

    def release_slot(self, slot_idx: int) -> None:
        """Return ``slot_idx`` to the ring after ``batches`` views are no longer referenced."""
        with self._slot_cond:
            self._free_slots.append(slot_idx)
            self._slot_cond.notify()

    def submit_write(
        self,
        block_id: int,
        preds: list[dict[str, Any]],
        sdir: Path,
        cfg: dict[str, Any] | None = None,
        *,
        compute_digests: bool = True,
    ) -> Future:
        """Send compact prediction outputs to the host worker for ``write_result`` + CIF dump."""
        c = cfg if cfg is not None else self._cfg
        write_kw = {
            "output_format": c["output_format"],
            "write_pae": bool(c["write_pae"]),
            "write_pde": bool(c["write_pde"]),
            "write_embeddings": bool(c["write_embeddings"]),
            "contact_cutoff": c.get("contact_cutoff", 8.0),
        }
        compact = [
            _compact_pred(
                p,
                write_pae=write_kw["write_pae"],
                write_pde=write_kw["write_pde"],
                write_embeddings=write_kw["write_embeddings"],
            )
            for p in preds
        ]
        fut: Future = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError("Boltz2HostProcess is closed")
            self._req_seq += 1
            req_id = self._req_seq
            self._pending[req_id] = ("write", fut)
            self._parent_conn.send(("write", req_id, block_id, compact, str(sdir), write_kw, compute_digests))
        return fut

    def drop_block(self, block_id: int) -> None:
        """Discard stored host metadata for a prepared block that will not be written."""
        with self._lock:
            if not self._closed:
                self._parent_conn.send(("drop", block_id))

    def __enter__(self) -> Boltz2HostProcess:
        return self

    def __exit__(self, *_exc) -> None:
        self.shutdown(wait=True)

    def shutdown(self, wait: bool = True) -> None:
        with self._slot_cond:
            if self._closed:
                return
            self._closed = True
            self._slot_cond.notify_all()
            try:
                self._parent_conn.send(("stop",))
            except OSError:
                pass
        if wait:
            self._proc.join(timeout=15.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=5.0)
            self._reader.join(timeout=5.0)
        try:
            self._parent_conn.close()
        except OSError:
            pass
        for s in self._slots:
            s.close()
        self._slots.clear()
