"""Optimizer steps on RFD4-Proteina's real trunk (release weights, 14 layers + 7 pair updates), one chip.

Per step, as upstream's recipe runs it: `k` noise candidates through the production trunk grad-off at recycle depth
`d` (one batched inference call), then the winner's LAST pass re-run taped on the production methods
by the production `Trunk.__call__` under the tape, earlier passes no_grad as upstream's `recycle_grad: last`. Not yet bridged: the host glue (conditioning, init_repr, pair builder) and heads; their inputs
are seeded tensors and the loss seed lands on s (`<s, C>/numel`). Prints one JSON line per step.

  --save-at k / --resume PATH: checkpoint after step k / continue from it in a fresh process (bit-identical check)
  --freeze SUB: the G2 fail arm. The first trained upstream leaf whose name contains SUB stops requiring grad
     before the build, so its fold uploads as a constant: one parameter detached from the graph, as a load-path
     `.detach()` bug would. (Cutting the token stream at a layer detaches nothing: the pair biases and z carry
     every earlier layer forward.)
  --batch P1,P2,..: the real step, step i on batch P[i % len], each a batch upstream itself trained on (`perf/r4t/loss_parity_reference.py` dumps:
     every feature, x_1/x_t/t, k candidates, depth, upstream winners and losses). Host glue (conditioning,
     initial representations, pair builder) and heads run with grad on the host and join the tape through
     `train.bridge.Bridge`; the loss is `train.rfd4_objective.rfd4_loss`. The candidates' winner is chosen
     from our own heads, as upstream does, and printed beside upstream's.
  --exempt FILE: G2 exemptions, one `name<TAB>upstream's reason` a line
  --dp-cards C0,C1,..: data parallel, one rank per card (processes), gradients summed by the launcher's
     collective (`train.launcher.ProcessAxis`); --shard steps a ZeRO-1 slice per rank. Rank r's example at
     step i is index i*world + r, so a world-w step consumes w distinct examples; each rank's JSON lines go
     to OUT/rank<r>.log and its checkpoints under OUT/rank<r>/. Master digests must agree across ranks.

Moved here from `perf/r4t_step/trunk_step.py` (r4t D56), which is now a thin caller; `main(argv)`
takes the same flags and prints the same JSON lines.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
import resource
import threading
import time

from tt_bio.envflags import env_flag

#: Parameters whose upstream gradient is identically zero on standard protein/binder batches
#: that omit optional auxiliary labels (secondary structure, formal charge/motif tokens,
#: insertion targets, or masked-sequence targets). Selected by ``--exempt default`` (used by
#: Tier 0 and ``train_rfd4()``); trunk weights and custom ``cond.*`` parameters are never exempt.
UPSTREAM_EXEMPT = {
    "glue.init_repr_factory.feat_creators.7.ss_embedding.weight":
        "upstream Embedding(4, 16, padding_idx=0) and every unconditional token is NONE "
        "(index 0): upstream gradient is an exact zero (r4t-accuracy D29)",
    "glue.init_repr_factory.feat_creators.16.embedding.weight":
        "optional token-feature embedding (formal charge / motif flag): zero gradient when "
        "batches omit non-zero entries in feature creator 16",
    "glue.init_repr_factory.feat_creators.17.embedding.weight":
        "optional token-feature embedding: zero gradient when batches omit non-zero entries "
        "in feature creator 17",
    "glue.insertion_q_proj.weight":
        "insertion-prediction head: zero gradient when batches have no insertion loss term",
    "glue.insertion_k_proj.weight":
        "insertion-prediction head: zero gradient when batches have no insertion loss term",
    "glue.sequence_readout.0.weight":
        "sequence-prediction head: zero gradient when batches have no masked-sequence loss term",
    "glue.sequence_readout.1.weight":
        "sequence-prediction head: zero gradient when batches have no masked-sequence loss term",
}


def _checkpoint_due(step: int, total_steps: int, save_every: int, save_at: int) -> tuple[bool, bool]:
    """Return ``(should_save, force)`` for the periodic checkpointer at 1-based ``step``.

    When ``--save-every`` is set, save on every multiple and on the final step (matching
    ``tt-bio train --checkpoint-every``'s contract), skipping if ``--save-at`` already wrote it.
    """
    if not save_every or (save_at and step == save_at):
        return False, False
    last = step == total_steps
    return (last or step % save_every == 0), last


def _load_depths(depths_csv: str, depths_from: str) -> list[int]:
    """Parse an explicit per-step recycle-depth schedule from ``--depths`` or ``--depths-from``."""
    if depths_csv:
        return [max(1, int(x.strip())) for x in depths_csv.split(",") if x.strip()]
    if not depths_from:
        return []
    out: list[int] = []
    with open(os.path.expanduser(depths_from)) as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("{"):
                rec = json.loads(line)
                val = rec.get("n_recycle", rec.get("depth"))
                if val is None:
                    raise ValueError(f"{depths_from}: JSON line missing n_recycle/depth: {line[:80]}")
                out.append(max(1, int(val)))
            else:
                for tok in line.replace(",", " ").split():
                    out.append(max(1, int(tok)))
    if not out:
        raise ValueError(f"{depths_from}: no depths parsed")
    return out


def _slice_stacked_dict(stacked: dict, s0: int, s1: int, total_b: int, *, first_item: dict | None = None) -> dict:
    """Slice ``[s0:s1]`` along dim 0 of every batch-aligned tensor in ``stacked`` (zero-copy views)."""
    import torch

    out = {}
    for k, v in stacked.items():
        if torch.is_tensor(v) and v.ndim >= 1 and int(v.shape[0]) == total_b:
            out[k] = v[s0:s1]
        elif isinstance(v, dict):
            sub_first = first_item.get(k) if isinstance(first_item, dict) else None
            out[k] = _slice_stacked_dict(v, s0, s1, total_b, first_item=sub_first)
        elif first_item is not None and k in first_item:
            out[k] = first_item[k]
        else:
            out[k] = v
    return out


def _freeze_steady_gc(
    *,
    gen0: int = 2000,
    gen1: int = 25,
    gen2: int = 25,
) -> int:
    """Collect garbage once, freeze immortal startup objects out of Gen-2 scans, and tune thresholds.

    Returns the number of frozen objects (0 if ``gc.freeze`` is unavailable).
    """
    import gc

    gc.collect()
    if hasattr(gc, "freeze"):
        gc.freeze()
    gc.set_threshold(int(gen0), int(gen1), int(gen2))
    return int(gc.get_freeze_count()) if hasattr(gc, "get_freeze_count") else 0


def _single_pass_stack_rank_batches(
    batch_list: list[dict],
    world: int,
    mbs: int,
    *,
    keys=None,
) -> tuple[list[dict], dict]:
    """Stack ``world * mbs`` single-example dicts once and return zero-copy per-rank views.

    Replaces ``world`` separate ``stack_batches(mbs)`` calls plus a second ``stack_batches(world)``
    with a single ``torch.cat`` pass over all ``world * mbs`` examples.
    """
    from .mesh_dp import stack_batches

    total_b = world * mbs
    if len(batch_list) != total_b:
        raise ValueError(f"expected {total_b} batches, got {len(batch_list)}")
    stacked_all = stack_batches(batch_list, keys=keys)
    # Determine actual leading batch dimension (each item may have batch >= 1).
    k_per_item = int(batch_list[0]["padding_mask"].shape[0])
    total_rows = total_b * k_per_item
    k_rank = mbs * k_per_item
    rank_bts = [
        _slice_stacked_dict(
            stacked_all, r * k_rank, (r + 1) * k_rank, total_rows,
            first_item=batch_list[r * mbs],
        )
        for r in range(world)
    ]
    return rank_bts, stacked_all


class _KeyTrackingDict(dict):
    """Thin dict proxy that records every top-level key read by static feature builders."""

    def __init__(self, base: dict):
        super().__init__(base)
        self.accessed: set[str] = set()

    def __getitem__(self, key):
        self.accessed.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.accessed.add(key)
        return super().get(key, default)

    def __contains__(self, key):
        self.accessed.add(key)
        return super().__contains__(key)


from .spmd_trace import _FullPairSnapshot  # noqa: F401 (re-exported for callers/tests)


class _ShmOverflow(Exception):
    pass


def _torch_dtype_by_name(name: str):
    import torch

    return getattr(torch, name.split(".")[-1])


def _pack_tensors_to_shm(obj, shm_buf, state: list[int]):
    """Copy every ``torch.Tensor`` and ``numpy.ndarray`` in ``obj`` into 64B-aligned slices of ``shm_buf``."""
    import numpy as _np
    import torch

    if torch.is_tensor(obj):
        tc = obj.detach().contiguous()
        shape = tuple(int(d) for d in tc.shape)
        dt_str = str(tc.dtype)
        nbytes = tc.numel() * tc.element_size()
        if nbytes == 0:
            return ("_SHM_E_", shape, dt_str)
        off = (state[0] + 63) & ~63
        if off + nbytes > len(shm_buf):
            raise _ShmOverflow(f"need {off + nbytes} > {len(shm_buf)}")
        dst = torch.frombuffer(shm_buf, dtype=torch.uint8, count=nbytes, offset=off)
        dst.copy_(tc.view(torch.uint8).reshape(-1))
        state[0] = off + nbytes
        return ("_SHM_T_", off, nbytes, shape, dt_str)
    if isinstance(obj, _np.ndarray):
        ac = _np.ascontiguousarray(obj)
        shape = tuple(int(d) for d in ac.shape)
        dt_str = ac.dtype.str
        nbytes = int(ac.nbytes)
        if nbytes == 0:
            return ("_SHM_NE_", shape, dt_str)
        off = (state[0] + 63) & ~63
        if off + nbytes > len(shm_buf):
            raise _ShmOverflow(f"need {off + nbytes} > {len(shm_buf)}")
        shm_buf[off : off + nbytes] = memoryview(ac).cast("B")
        state[0] = off + nbytes
        return ("_SHM_N_", off, nbytes, shape, dt_str)
    if isinstance(obj, dict):
        return {k: _pack_tensors_to_shm(v, shm_buf, state) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_pack_tensors_to_shm(v, shm_buf, state) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_pack_tensors_to_shm(v, shm_buf, state) for v in obj)
    return obj


def _unpack_tensors_from_shm(desc, shm_buf):
    """Reconstruct zero-copy ``torch.Tensor`` / ``numpy.ndarray`` views from ``shm_buf`` descriptors."""
    import numpy as _np
    import torch

    if isinstance(desc, tuple) and desc:
        tag = desc[0]
        if tag == "_SHM_T_":
            _, off, nbytes, shape, dt_str = desc
            dt = _torch_dtype_by_name(dt_str)
            return torch.frombuffer(shm_buf, dtype=torch.uint8, count=nbytes, offset=off).view(dt).view(shape)
        if tag == "_SHM_E_":
            _, shape, dt_str = desc
            return torch.empty(shape, dtype=_torch_dtype_by_name(dt_str))
        if tag == "_SHM_N_":
            _, off, nbytes, shape, dt_str = desc
            cnt = 1
            for d in shape:
                cnt *= int(d)
            return _np.frombuffer(shm_buf, dtype=_np.dtype(dt_str), count=cnt, offset=off).reshape(shape)
        if tag == "_SHM_NE_":
            _, shape, dt_str = desc
            return _np.empty(shape, dtype=_np.dtype(dt_str))
        return tuple(_unpack_tensors_from_shm(v, shm_buf) for v in desc)
    if isinstance(desc, dict):
        return {k: _unpack_tensors_from_shm(v, shm_buf) for k, v in desc.items()}
    if isinstance(desc, list):
        return [_unpack_tensors_from_shm(v, shm_buf) for v in desc]
    return desc


def _reconstruct_static_encs_from_pair_stacked(pair_stacked: dict, enc_meta: list[tuple[int, int, bool]]):
    """Rebuild zero-copy per-rank ``EncodedPair`` views directly from ``pair_stacked``."""
    from .rfd4_pair import EncodedPair

    dedup_all = bool(pair_stacked.get("dedup_all", False))
    oh_list = pair_stacked["onehot"]
    sc_t = pair_stacked.get("scalar")
    bins_t = pair_stacked["bins"]
    out = []
    for r, (k, n, rd) in enumerate(enc_meta):
        nn2 = n * n
        k_c = 1 if (dedup_all and k > 1) else k
        b_c_r = 1 if rd else k
        out.append(
            EncodedPair(
                k=k,
                n=n,
                bins_step=bins_t[r].reshape(k, nn2),
                idx_onehot=[(kind, st[r].reshape(k_c, nn2)[:b_c_r]) for kind, st in oh_list],
                idx_scalar=(sc_t[r].reshape(k_c, nn2)[:b_c_r] if sc_t is not None else None),
                dedup=rd,
                gamma=None,
                beta=None,
                fallback_const=None,
            )
        )
    return out


def _static_pool_worker_main(init_bytes: bytes, req_conn, res_conn) -> None:
    """Zero-GIL OS worker process for static-pool SPMD batch stacking + feature prefetch.

    Runs in its own OS process with its own Python GIL (immune to ``ttnn.to_torch`` and
    ``ttnn.synchronize_device`` GIL locks), writing output tensors directly into a
    pre-allocated 3-slot POSIX ``SharedMemory`` ring (zero IPC copy, zero FD churn).
    """
    import pickle as _pickle
    import sys as _sys
    import time as _time
    from concurrent.futures import ThreadPoolExecutor as _TPE
    from multiprocessing import shared_memory as _shm

    shms = []
    inner = None
    try:
        meta = _pickle.loads(init_bytes)
        for p in meta["sys_path"]:
            if p not in _sys.path:
                _sys.path.append(p)
        import torch
        from tt_bio.train.spmd_rfd4 import select_rank_batches

        cfg = _pickle.loads(meta["payload_bytes"])
        if torch.get_num_threads() > 4:
            torch.set_num_threads(4)
        if cfg.get("torch_rng_state") is not None:
            torch.set_rng_state(cfg["torch_rng_state"])

        cf_snap = cfg["cf_snap"]
        ir_snap = cfg["ir_snap"]
        cf_pad_in: int = cfg["cf_pad_in"]
        ir_pad_in: int = cfg["ir_pad_in"]
        rp_snap = cfg["rp_snap"]
        cond_reg = cfg["cond_reg"]
        pool_slim: list[dict] = cfg["pool_slim"]
        world: int = cfg["world"]
        mbs: int = cfg["mbs"]
        host_world: int = cfg["host_world"]
        host_rank: int = cfg["host_rank"]
        shard_offset: int = int(cfg.get("shard_offset", 0))
        epoch_start_step: int = int(cfg.get("epoch_start_step", 0))
        win_keys: set[str] | None = cfg["win_keys"]
        n_workers: int = max(1, int(cfg.get("n_workers", 4)))
        shm_names: list[str] = cfg["shm_names"]

        shms = [_shm.SharedMemory(name=nm, create=False) for nm in shm_names]
        # Parent owns and unlinks the ring segments; unregister in child to avoid spurious
        # resource_tracker warnings on shutdown (Python < 3.13 lacks track=False).
        try:
            from multiprocessing import resource_tracker as _rt
            for s in shms:
                _rt.unregister(s._name, "shared_memory")
        except Exception:
            pass
        inner = _TPE(max_workers=n_workers)
        res_conn.send_bytes(_pickle.dumps(("ok", None), protocol=_pickle.HIGHEST_PROTOCOL))
    except Exception as exc:
        for s in shms:
            try:
                s.close()
            except Exception:
                pass
        try:
            res_conn.send_bytes(_pickle.dumps(("init_err", repr(exc)), protocol=_pickle.HIGHEST_PROTOCOL))
        except Exception:
            pass
        return

    def _compute_step(step_idx: int) -> dict:
        t0 = _time.perf_counter()
        _slot = shard_offset + (step_idx - epoch_start_step) * host_world + host_rank
        if mbs == 1:
            b_idx, rank_bts, stacked_all = select_rank_batches(
                pool_slim, _slot, world, stack=True,
            )
            k_local = int(rank_bts[0]["padding_mask"].shape[0])
        else:
            b_idx, _, _ = select_rank_batches(
                pool_slim, _slot, world * mbs, stack=False,
            )
            rank_bts, stacked_all = _single_pass_stack_rank_batches(
                [pool_slim[i] for i in b_idx], world, mbs,
            )
            k_local = int(rank_bts[0]["padding_mask"].shape[0])

        n_tok = int(stacked_all["padding_mask"].shape[1])
        mask_cand = stacked_all["padding_mask"]

        with torch.no_grad():
            cf_static_2d = cf_snap.try_build_static_2d(stacked_all, pad_to=cf_pad_in)
            cf_static = None if cf_static_2d is not None else cf_snap.build_static_template(stacked_all, pad_to=cf_pad_in)
            ir_static = torch.zeros((world * k_local, n_tok, ir_pad_in), dtype=torch.float32)
            ir_snap.build_static_template_into(stacked_all, ir_static)

            static_encs = None
            pair_stacked = None
            pair_cond_feats = None
            if rp_snap is not None:
                batched_enc = rp_snap.encode_static_batch(rank_bts, stacked=stacked_all)
                if batched_enc is not None:
                    static_encs, pair_stacked = batched_enc
                else:
                    static_encs = (
                        list(inner.map(rp_snap.encode_static, rank_bts))
                        if world > 1 else [rp_snap.encode_static(rank_bts[0])]
                    )
                    if all(e is not None for e in static_encs):
                        e0 = static_encs[0]
                        nn2 = e0.n * e0.n
                        dedup_all = all(e.dedup for e in static_encs)
                        b_c = 1 if dedup_all else e0.k
                        if not any(e.fallback_const is not None for e in static_encs):
                            def _exp(t, e_dedup: bool):
                                if (not dedup_all) and e_dedup:
                                    return t.expand(e0.k, *t.shape[1:]).contiguous()
                                return t

                            oh_stacked = [
                                (
                                    kind,
                                    torch.cat(
                                        [_exp(e.idx_onehot[pos][1], e.dedup).reshape(1, b_c * nn2) for e in static_encs],
                                        dim=0,
                                    ).contiguous(),
                                )
                                for pos, (kind, _) in enumerate(e0.idx_onehot)
                            ]
                            sc_stacked = None
                            if rp_snap.misc_w > 0:
                                sc_stacked = torch.cat(
                                    [_exp(e.idx_scalar, e.dedup).reshape(1, b_c * nn2) for e in static_encs],
                                    dim=0,
                                ).contiguous()
                            bins_stacked = torch.cat(
                                [e.bins_step.reshape(1, e0.k * nn2) for e in static_encs], dim=0,
                            ).contiguous()
                            pair_stacked = {
                                "dedup_all": dedup_all,
                                "onehot": oh_stacked,
                                "scalar": sc_stacked,
                                "bins": bins_stacked,
                            }
                            if rp_snap._can_pair_embed and ((e0.k * nn2) % 32 == 0):
                                pair_stacked["packed_u32_full"] = rp_snap._pack_u32_from_pair_stacked(
                                    pair_stacked, static_encs,
                                )
                            if e0.k == 1:
                                idx_list = [t for _, t in oh_stacked]
                                if sc_stacked is not None:
                                    idx_list.append(sc_stacked)
                                idx_list.append(bins_stacked)
                                pair_stacked["idx_all"] = torch.stack(idx_list, dim=1).contiguous()
                pcf_all = rp_snap.extract_pair_cond_feats(stacked_all)
                if pcf_all is not None:
                    pair_cond_feats = [pcf_all[r * k_local:(r + 1) * k_local].contiguous() for r in range(world)]
                else:
                    pair_cond_feats = [None] * world

            cond_extracted = None
            cond_extracted_dedup = None
            if cond_reg is not None:
                cond_extracted = {}
                cond_extracted_dedup = {}
                for ch in cond_reg._channels.values():
                    raw = ch._extract(stacked_all).detach()
                    if k_local > 1 and int(raw.shape[0]) == world * k_local:
                        vr = raw.reshape(world, k_local, *raw.shape[1:])
                        if torch.equal(vr, vr[:, :1].expand_as(vr)):
                            cond_extracted[ch.spec.name] = vr[:, 0].contiguous()
                            cond_extracted_dedup[ch.spec.name] = True
                            continue
                    cond_extracted[ch.spec.name] = raw.contiguous()
                    cond_extracted_dedup[ch.spec.name] = False

        if win_keys is not None:
            stacked_bw = {k: stacked_all[k] for k in win_keys if k in stacked_all}
        else:
            stacked_bw = stacked_all

        # Use lightweight static_encs_meta when pair_stacked holds all underlying buffers.
        enc_meta = None
        encs_fallback = None
        if static_encs is not None:
            if pair_stacked is not None and not any(e.fallback_const is not None for e in static_encs):
                enc_meta = [(int(e.k), int(e.n), bool(e.dedup)) for e in static_encs]
            else:
                encs_fallback = static_encs

        return {
            "step_idx": step_idx,
            "b_idx": list(b_idx),
            "k_local": k_local,
            "cf_static": cf_static,
            "cf_static_2d": cf_static_2d,
            "ir_static": ir_static,
            "pair_stacked": pair_stacked,
            "enc_meta": enc_meta,
            "encs_fallback": encs_fallback,
            "pair_cond_feats": pair_cond_feats,
            "cond_extracted": cond_extracted,
            "cond_extracted_dedup": cond_extracted_dedup,
            "stacked_bw": stacked_bw,
            "mask_cand": mask_cand,
            "bg_s": round(_time.perf_counter() - t0, 5),
        }

    try:
        while True:
            try:
                raw_msg = req_conn.recv_bytes()
            except EOFError:
                break
            cmd = _pickle.loads(raw_msg)
            if cmd[0] == "stop":
                break
            if cmd[0] == "reconfig":
                _, new_rank, new_world, new_off, new_ep_step = cmd
                host_rank = int(new_rank)
                host_world = max(1, int(new_world))
                shard_offset = int(new_off)
                epoch_start_step = int(new_ep_step)
                res_conn.send_bytes(_pickle.dumps(("reconfig_ok",), protocol=_pickle.HIGHEST_PROTOCOL))
                continue
            if cmd[0] == "step":
                _, step_idx, slot_idx = cmd
                res = _compute_step(step_idx)
                try:
                    state = [0]
                    desc = _pack_tensors_to_shm(res, shms[slot_idx].buf, state)
                    res_conn.send_bytes(
                        _pickle.dumps(("shm", step_idx, slot_idx, desc), protocol=_pickle.HIGHEST_PROTOCOL)
                    )
                except _ShmOverflow:
                    res_conn.send_bytes(
                        _pickle.dumps(("raw", step_idx, res), protocol=_pickle.HIGHEST_PROTOCOL)
                    )
    except Exception as exc:
        try:
            res_conn.send_bytes(_pickle.dumps(("err", repr(exc)), protocol=_pickle.HIGHEST_PROTOCOL))
        except Exception:
            pass
    finally:
        if inner is not None:
            inner.shutdown(wait=False)
        for s in shms:
            try:
                s.close()
            except Exception:
                pass


def _static_pool_subprocess_entry(req_fd: int, res_fd: int) -> None:
    """Subprocess entry point invoked via ``subprocess.Popen`` (never re-imports ``__main__``)."""
    from multiprocessing.connection import Connection as _Conn

    req_conn = _Conn(int(req_fd), writable=False)
    res_conn = _Conn(int(res_fd), readable=False)
    try:
        init_bytes = req_conn.recv_bytes()
        _static_pool_worker_main(init_bytes, req_conn, res_conn)
    finally:
        try:
            req_conn.close()
        except Exception:
            pass
        try:
            res_conn.close()
        except Exception:
            pass


class _StaticPoolProcessPrefetcher:
    """Zero-GIL OS subprocess prefetcher with a 3-slot POSIX ``SharedMemory`` ring buffer.

    Eliminates ``select_mb_s``, ``submit_next_pref_s``, and ``pref_get_s`` GIL starvation on the
    static-pool SPMD path while computing every step freshly from ``batch_pool`` (zero cross-step
    caching) and keeping ``0`` FD churn across arbitrary step counts.
    """

    def __init__(
        self,
        *,
        factory_split,
        res_pair,
        cond_reg,
        batch_pool: list[dict],
        world: int,
        mbs: int,
        host_world: int,
        host_rank: int,
        win_keys: set[str] | None,
        n_slots: int = 3,
        n_workers: int = 4,
    ):
        import atexit as _atexit
        import multiprocessing as _mp
        import pickle as _pickle
        import sys as _sys
        from multiprocessing import shared_memory as _shm
        from .spmd_trace import _StaticOneFactorySnapshot

        self._proc = None
        self._req_w = None
        self._res_r = None
        self._shms: list = []
        self._n_slots = max(2, int(n_slots))
        self._pending: dict[int, int] = {}
        self._ready: dict[int, tuple] = {}
        self._closed = False
        self._last_views: list = []
        self.world = int(world)
        self.mbs = int(mbs)

        factory_split.ensure_probed(batch_pool[0])
        cf_full_in = int(factory_split.glue.cond_factory.linear_out.weight.shape[1])
        ir_full_in = int(factory_split.glue.init_repr_factory.linear_out.weight.shape[1])
        cf_pad_in = ((cf_full_in + 31) // 32) * 32
        ir_pad_in = ((ir_full_in + 31) // 32) * 32

        cf_snap = _StaticOneFactorySnapshot(factory_split.cf)
        ir_snap = _StaticOneFactorySnapshot(factory_split.ir)
        rp_snap = _FullPairSnapshot(res_pair) if res_pair is not None else None

        # Discover exact set of keys touched by static feature builders + pair + cond + win_keys.
        # Fork torch RNG so probing never perturbs the deterministic training RNG stream.
        import torch as _torch
        with _torch.random.fork_rng(devices=[]):
            needed_keys = _discover_static_needed_keys(
                batch_pool[0], cf_snap, ir_snap, rp_snap, cond_reg, win_keys,
            )
        if needed_keys is not None:
            pool_slim = [{k: v for k, v in b.items() if k in needed_keys} for b in batch_pool]
        else:
            pool_slim = list(batch_pool)

        # Conservative per-slot SHM sizing from actual problem geometry (64 MiB floor, 2x headroom).
        n_tok = int(batch_pool[0]["padding_mask"].shape[1])
        k_per_item = int(batch_pool[0]["padding_mask"].shape[0])
        tot_b = world * mbs * k_per_item
        est_bytes = (
            tot_b * n_tok * ir_pad_in * 4
            + tot_b * n_tok * cf_pad_in * 4
            + tot_b * n_tok * n_tok * 4 * 8
            + tot_b * n_tok * 64
        )
        slot_bytes = max(64 << 20, int(est_bytes * 2))

        try:
            self._shms = [_shm.SharedMemory(create=True, size=slot_bytes) for _ in range(self._n_slots)]
            payload = {
                "cf_snap": cf_snap,
                "ir_snap": ir_snap,
                "cf_pad_in": cf_pad_in,
                "ir_pad_in": ir_pad_in,
                "rp_snap": rp_snap,
                "cond_reg": cond_reg,
                "pool_slim": pool_slim,
                "world": int(world),
                "mbs": int(mbs),
                "host_world": int(host_world),
                "host_rank": int(host_rank),
                "win_keys": set(win_keys) if win_keys is not None else None,
                "n_workers": int(n_workers),
                "shm_names": [s.name for s in self._shms],
                "torch_rng_state": _torch.get_rng_state(),
            }
            payload_bytes = _pickle.dumps(payload, protocol=_pickle.HIGHEST_PROTOCOL)
            init_bytes = _pickle.dumps(
                {"sys_path": list(_sys.path), "payload_bytes": payload_bytes},
                protocol=_pickle.HIGHEST_PROTOCOL,
            )
            import subprocess as _sp
            from multiprocessing.connection import Connection as _Conn

            req_r_fd, req_w_fd = os.pipe()
            res_r_fd, res_w_fd = os.pipe()
            _entry = (
                "import sys; "
                "from tt_bio.train.rfd4_run import _static_pool_subprocess_entry; "
                "_static_pool_subprocess_entry(int(sys.argv[1]), int(sys.argv[2]))"
            )
            _env = dict(os.environ)
            # Ensure tt_bio is importable even when running from a source checkout via sys.path.
            _pp = _env.get("PYTHONPATH", "")
            _extra_pp = os.pathsep.join(p for p in _sys.path if p)
            if _extra_pp:
                _env["PYTHONPATH"] = f"{_extra_pp}{os.pathsep}{_pp}" if _pp else _extra_pp
            proc = _sp.Popen(
                [_sys.executable, "-c", _entry, str(req_r_fd), str(res_w_fd)],
                pass_fds=(req_r_fd, res_w_fd),
                close_fds=True,
                env=_env,
            )
            os.close(req_r_fd)
            os.close(res_w_fd)
            req_w = _Conn(req_w_fd, readable=False)
            res_r = _Conn(res_r_fd, writable=False)
            req_w.send_bytes(init_bytes)
            status = _pickle.loads(res_r.recv_bytes())
            if status[0] != "ok":
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()
                req_w.close()
                res_r.close()
                raise RuntimeError(f"worker init failed: {status[1]}")
            self._proc = proc
            self._req_w = req_w
            self._res_r = res_r
            _atexit.register(self.close)
        except Exception:
            self.close()
            raise

    def submit(self, step_idx: int) -> None:
        import pickle as _pickle

        if self._closed or step_idx in self._pending or step_idx in self._ready:
            return
        slot_idx = step_idx % self._n_slots
        self._pending[step_idx] = slot_idx
        self._req_w.send_bytes(_pickle.dumps(("step", int(step_idx), int(slot_idx)), protocol=_pickle.HIGHEST_PROTOCOL))

    def get(self, step_idx: int):
        import pickle as _pickle
        from .spmd_trace import PrefetchedStep

        if step_idx not in self._pending and step_idx not in self._ready:
            self.submit(step_idx)
        while step_idx not in self._ready:
            msg = _pickle.loads(self._res_r.recv_bytes())
            kind = msg[0]
            if kind == "err":
                raise RuntimeError(f"_StaticPoolProcessPrefetcher worker error: {msg[1]}")
            if kind == "shm":
                _, s_idx, slot_idx, desc = msg
                self._pending.pop(s_idx, None)
                self._ready[s_idx] = ("shm", slot_idx, desc)
            elif kind == "raw":
                _, s_idx, res = msg
                self._pending.pop(s_idx, None)
                self._ready[s_idx] = ("raw", -1, res)
            else:
                raise RuntimeError(f"unexpected worker message: {kind}")

        tag, slot_idx, payload = self._ready.pop(step_idx)
        if tag == "shm":
            res = _unpack_tensors_from_shm(payload, self._shms[slot_idx].buf)
        else:
            res = payload

        pair_stacked = res["pair_stacked"]
        if res["enc_meta"] is not None and pair_stacked is not None:
            static_encs = _reconstruct_static_encs_from_pair_stacked(pair_stacked, res["enc_meta"])
        else:
            static_encs = res["encs_fallback"]

        pref = PrefetchedStep(
            step_idx=int(res["step_idx"]),
            cf_static=res["cf_static"],
            ir_static=res["ir_static"],
            static_encs=static_encs,
            pair_cond_feats=res["pair_cond_feats"],
            cand_meta=None,
            cf_static_2d=res["cf_static_2d"],
            pair_stacked=pair_stacked,
            cond_extracted=res["cond_extracted"],
            cond_extracted_dedup=res["cond_extracted_dedup"],
            stacked_bt=res["stacked_bw"],
            bg_s=float(res["bg_s"]),
        )
        return pref, res["stacked_bw"], res["mask_cand"], res["b_idx"], int(res["k_local"])

    def reconfigure(
        self,
        host_rank: int,
        host_world: int,
        shard_offset: int,
        epoch_start_step: int,
    ) -> None:
        """Drain stale prefetched steps and update host sharding after elastic ``ring_shrink``."""
        import pickle as _pickle

        if self._closed:
            return
        while self._pending:
            msg = _pickle.loads(self._res_r.recv_bytes())
            if msg[0] == "err":
                raise RuntimeError(f"_StaticPoolProcessPrefetcher worker error: {msg[1]}")
            if msg[0] in ("shm", "raw"):
                self._pending.pop(msg[1], None)
        self._ready.clear()
        self._req_w.send_bytes(
            _pickle.dumps(
                ("reconfig", int(host_rank), int(host_world), int(shard_offset), int(epoch_start_step)),
                protocol=_pickle.HIGHEST_PROTOCOL,
            )
        )
        ack = _pickle.loads(self._res_r.recv_bytes())
        if ack[0] != "reconfig_ok":
            raise RuntimeError(f"_StaticPoolProcessPrefetcher reconfig failed: {ack}")

    def close(self) -> None:
        import gc as _gc
        import pickle as _pickle

        if self._closed:
            return
        self._closed = True
        self._ready.clear()
        self._pending.clear()
        self._last_views.clear()
        if self._req_w is not None:
            try:
                self._req_w.send_bytes(_pickle.dumps(("stop",), protocol=_pickle.HIGHEST_PROTOCOL))
            except Exception:
                pass
            try:
                self._req_w.close()
            except Exception:
                pass
            self._req_w = None
        if self._res_r is not None:
            try:
                self._res_r.close()
            except Exception:
                pass
            self._res_r = None
        if self._proc is not None:
            try:
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
            self._proc = None
        if self._shms:
            _gc.collect()
            for s in self._shms:
                try:
                    s.close()
                except Exception:
                    pass
                try:
                    s.unlink()
                except Exception:
                    pass
            self._shms = []


class _CpuAEPrepProxy:
    """Pure-CPU mirror of ``FrozenAEEncoder.prepare_encode`` for the zero-GIL live prefetch worker."""

    supports_batch = True

    def __init__(self, cfg: dict):
        self.emb = cfg["emb"]
        self.n_feat = int(cfg["n_feat"])
        self.f_pad = int(cfg["f_pad"])
        self.bf16_io = bool(cfg["bf16_io"])
        self.fast_dev = bool(cfg["fast_dev"])
        self.mesh_world = int(cfg["mesh_world"])
        self._encoder = self

    def prepare_encode(self, batch: dict, *, validate: bool = False):
        import torch
        from tt_bio.rfd4 import ae_fold as AF
        from tt_bio.rfd4.autoencoder import TILE, bucketed_width

        attend, emit = AF.ae_masks(batch)
        if not self.fast_dev:
            feats = AF.encoder_features(batch, self.emb)
            return ((feats, attend), emit, False)
        B, N = int(attend.shape[0]), int(attend.shape[1])
        F = int(self.n_feat)
        w = self.mesh_world
        B_pad = B if w <= 1 or (B % w == 0) else ((B + w - 1) // w) * w
        Np = bucketed_width(N, TILE)
        io_dt = torch.bfloat16 if self.bf16_io else torch.float32
        feats_pad = torch.empty((B_pad, Np, self.f_pad), dtype=io_dt)
        AF.encoder_features_into(batch, self.emb, feats_pad[:B, :N, :F])
        if self.f_pad > F:
            feats_pad[:B, :N, F:] = 0
        if Np > N:
            feats_pad[:B, N:, :] = 0
        if B_pad > B:
            feats_pad[B:, :, :] = 0
        att = torch.zeros(B_pad, Np, dtype=torch.bool)
        att[:B, :N] = attend
        att_f = att.float().unsqueeze(-1).contiguous()
        key_valid = att | (~att.any(-1, keepdim=True))
        bias_row = torch.where(
            key_valid,
            torch.zeros((), dtype=torch.bfloat16),
            torch.full((), AF.NEG_INF, dtype=torch.bfloat16),
        )
        bias_h = bias_row[:, None, None, :].expand(B_pad, 1, TILE, Np).contiguous()
        kmean_h = (att / att.sum(-1, keepdim=True).clamp_min(1)).float()[:, None, :].contiguous()
        return ((feats_pad, att_f, bias_h, kmean_h, B, B_pad, N, Np), emit, True)


def _live_pool_worker_main(init_bytes: bytes, req_conn, res_conn) -> None:
    """Zero-GIL OS worker process for live DataLoader + feature prefetch (both ``live`` and ``partial_ae``).

    Eliminates the 7x Python GIL starvation caused by ``ttnn`` C++ bindings holding the parent GIL
    during ``replay_win_pair_bwd_fold`` + optimizer + D2H. Runs ``DataLoader``, ``adapt_batch`` /
    ``prepare_many``, ``_single_pass_stack_rank_batches``, and static/pair feature builders in its
    own OS process and writes tensors zero-copy into a POSIX ``SharedMemory`` ring buffer.
    """
    import os as _os
    import pickle as _pickle
    import sys as _sys
    import time as _time
    from concurrent.futures import ThreadPoolExecutor as _TPE
    from multiprocessing import shared_memory as _shm

    shms = []
    inner = None
    dl_reader = None
    try:
        meta = _pickle.loads(init_bytes)
        for p in meta["sys_path"]:
            if p not in _sys.path:
                _sys.path.append(p)
        import queue as _queue
        import threading as _threading
        import torch
        from tt_bio.train.rfd4_data import RFD4BatchBridge, load_dataloader_factory

        cfg = _pickle.loads(meta["payload_bytes"])
        _max_thr = int(_os.environ.get("TT_BIO_PF_WORKER_THREADS", "4") or 4)
        if _max_thr > 0 and torch.get_num_threads() > _max_thr:
            torch.set_num_threads(_max_thr)
        if cfg.get("torch_rng_state") is not None:
            torch.set_rng_state(cfg["torch_rng_state"])

        cf_snap = cfg["cf_snap"]
        ir_snap = cfg["ir_snap"]
        cf_pad_in: int = cfg["cf_pad_in"]
        ir_pad_in: int = cfg["ir_pad_in"]
        rp_snap = cfg["rp_snap"]
        cond_reg = cfg["cond_reg"]
        world: int = cfg["world"]
        mbs: int = cfg["mbs"]
        serial_accum: int = cfg["serial_accum"]
        host_world: int = cfg["host_world"]
        host_rank: int = cfg["host_rank"]
        shard_offset: int = int(cfg.get("shard_offset", 0))
        epoch_start_step: int = int(cfg.get("epoch_start_step", 0))
        win_keys: set[str] | None = cfg["win_keys"]
        n_workers: int = max(1, int(cfg.get("n_workers", 4)))
        shm_names: list[str] = cfg["shm_names"]
        mode: str = cfg["mode"]
        ae_proxy = _CpuAEPrepProxy(cfg["ae_prep_cfg"]) if cfg.get("ae_prep_cfg") is not None else None

        dl = load_dataloader_factory(cfg["data_loader_spec"])

        class _FifoDataLoaderPrefetch:
            """Background FIFO reader thread draining DataLoader IPC while CPU prep runs."""
            _END = object()

            def __init__(self, base_dl, maxsize: int = 16):
                self._dl = base_dl
                self._maxsize = max(2, int(maxsize))
                self._stop = _threading.Event()
                self._cache_guard = getattr(base_dl, "_cache_guard", None)

            def __iter__(self):
                q: _queue.Queue = _queue.Queue(maxsize=self._maxsize)
                stop = self._stop
                base_dl = self._dl
                end_tok = self._END

                def _prod():
                    try:
                        for item in base_dl:
                            while not stop.is_set():
                                try:
                                    q.put(item, timeout=0.25)
                                    break
                                except _queue.Full:
                                    continue
                            if stop.is_set():
                                return
                    except BaseException as exc:
                        try:
                            q.put(("__ERR__", exc), timeout=1.0)
                        except _queue.Full:
                            pass
                        return
                    if not stop.is_set():
                        try:
                            q.put(end_tok, timeout=1.0)
                        except _queue.Full:
                            pass

                t = _threading.Thread(target=_prod, name="live-dl-reader", daemon=True)
                t.start()
                while True:
                    item = q.get()
                    if item is end_tok:
                        return
                    if isinstance(item, tuple) and len(item) == 2 and item[0] == "__ERR__":
                        raise item[1]
                    yield item

            def close(self):
                self._stop.set()
                if self._cache_guard is not None:
                    try:
                        self._cache_guard.stop()
                    except Exception:
                        pass

        _dl_q_depth = int(_os.environ.get("TT_BIO_LIVE_DL_QUEUE_DEPTH", "16") or 16)
        dl_reader = _FifoDataLoaderPrefetch(dl, maxsize=_dl_q_depth) if _dl_q_depth > 0 else dl
        bridge = RFD4BatchBridge(
            dl_reader,
            ae_encoder=ae_proxy,
            exploration_k=int(cfg["exploration_k"]),
            seed=int(cfg["seed"]),
            latent_dim=int(cfg["latent_dim"]),
            sample_ae_noise=bool(cfg["sample_ae_noise"]),
            cycle=bool(cfg["cycle"]),
            depth_override=int(cfg["depth_override"]),
        )
        resume_start = int(cfg.get("resume_start", 0))
        if resume_start > 0:
            if cfg.get("resume_no_skip_data", False):
                bridge._step_counter = resume_start
            else:
                bridge.advance_to(resume_start, world=world)

        shms = [_shm.SharedMemory(name=nm, create=False) for nm in shm_names]
        try:
            from multiprocessing import resource_tracker as _rt
            for s in shms:
                _rt.unregister(s._name, "shared_memory")
        except Exception:
            pass
        inner = _TPE(max_workers=n_workers)
        res_conn.send_bytes(_pickle.dumps(("ok", None), protocol=_pickle.HIGHEST_PROTOCOL))
    except Exception as exc:
        for s in shms:
            try:
                s.close()
            except Exception:
                pass
        try:
            res_conn.send_bytes(_pickle.dumps(("init_err", repr(exc)), protocol=_pickle.HIGHEST_PROTOCOL))
        except Exception:
            pass
        return

    def _build_pref(step_idx: int, rank_bts, stacked_all):
        k_local = int(rank_bts[0]["padding_mask"].shape[0])
        n_tok = int(stacked_all["padding_mask"].shape[1])
        mask_cand = stacked_all["padding_mask"]
        with torch.no_grad():
            cf_static_2d = cf_snap.try_build_static_2d(stacked_all, pad_to=cf_pad_in)
            cf_static = None if cf_static_2d is not None else cf_snap.build_static_template(stacked_all, pad_to=cf_pad_in)
            ir_static = torch.zeros((world * k_local, n_tok, ir_pad_in), dtype=torch.float32)
            ir_snap.build_static_template_into(stacked_all, ir_static)

            static_encs = None
            pair_stacked = None
            pair_cond_feats = None
            if rp_snap is not None:
                batched_enc = rp_snap.encode_static_batch(rank_bts, stacked=stacked_all)
                if batched_enc is not None:
                    static_encs, pair_stacked = batched_enc
                else:
                    static_encs = (
                        list(inner.map(rp_snap.encode_static, rank_bts))
                        if world > 1 else [rp_snap.encode_static(rank_bts[0])]
                    )
                    if all(e is not None for e in static_encs):
                        e0 = static_encs[0]
                        nn2 = e0.n * e0.n
                        dedup_all = all(e.dedup for e in static_encs)
                        b_c = 1 if dedup_all else e0.k
                        if not any(e.fallback_const is not None for e in static_encs):
                            def _exp(t, e_dedup: bool):
                                if (not dedup_all) and e_dedup:
                                    return t.expand(e0.k, *t.shape[1:]).contiguous()
                                return t

                            oh_stacked = [
                                (
                                    kind,
                                    torch.cat(
                                        [_exp(e.idx_onehot[pos][1], e.dedup).reshape(1, b_c * nn2) for e in static_encs],
                                        dim=0,
                                    ).contiguous(),
                                )
                                for pos, (kind, _) in enumerate(e0.idx_onehot)
                            ]
                            sc_stacked = None
                            if rp_snap.misc_w > 0:
                                sc_stacked = torch.cat(
                                    [_exp(e.idx_scalar, e.dedup).reshape(1, b_c * nn2) for e in static_encs],
                                    dim=0,
                                ).contiguous()
                            bins_stacked = torch.cat(
                                [e.bins_step.reshape(1, e0.k * nn2) for e in static_encs], dim=0,
                            ).contiguous()
                            pair_stacked = {
                                "dedup_all": dedup_all,
                                "onehot": oh_stacked,
                                "scalar": sc_stacked,
                                "bins": bins_stacked,
                            }
                            if rp_snap._can_pair_embed and ((e0.k * nn2) % 32 == 0):
                                pair_stacked["packed_u32_full"] = rp_snap._pack_u32_from_pair_stacked(
                                    pair_stacked, static_encs,
                                )
                            if e0.k == 1:
                                idx_list = [t for _, t in oh_stacked]
                                if sc_stacked is not None:
                                    idx_list.append(sc_stacked)
                                idx_list.append(bins_stacked)
                                pair_stacked["idx_all"] = torch.stack(idx_list, dim=1).contiguous()
                pcf_all = rp_snap.extract_pair_cond_feats(stacked_all)
                if pcf_all is not None:
                    pair_cond_feats = [pcf_all[r * k_local:(r + 1) * k_local].contiguous() for r in range(world)]
                else:
                    pair_cond_feats = [None] * world

            cond_extracted = None
            cond_extracted_dedup = None
            if cond_reg is not None:
                cond_extracted = {}
                cond_extracted_dedup = {}
                for ch in cond_reg._channels.values():
                    raw = ch._extract(stacked_all).detach()
                    if k_local > 1 and int(raw.shape[0]) == world * k_local:
                        vr = raw.reshape(world, k_local, *raw.shape[1:])
                        if torch.equal(vr, vr[:, :1].expand_as(vr)):
                            cond_extracted[ch.spec.name] = vr[:, 0].contiguous()
                            cond_extracted_dedup[ch.spec.name] = True
                            continue
                    cond_extracted[ch.spec.name] = raw.contiguous()
                    cond_extracted_dedup[ch.spec.name] = False

        if win_keys is not None:
            stacked_bw = {k: stacked_all[k] for k in win_keys if k in stacked_all}
        else:
            stacked_bw = stacked_all

        enc_meta = None
        encs_fallback = None
        if static_encs is not None:
            if pair_stacked is not None and not any(e.fallback_const is not None for e in static_encs):
                enc_meta = [(int(e.k), int(e.n), bool(e.dedup)) for e in static_encs]
            else:
                encs_fallback = static_encs

        return {
            "k_local": k_local,
            "cf_static": cf_static,
            "cf_static_2d": cf_static_2d,
            "ir_static": ir_static,
            "pair_stacked": pair_stacked,
            "enc_meta": enc_meta,
            "encs_fallback": encs_fallback,
            "pair_cond_feats": pair_cond_feats,
            "cond_extracted": cond_extracted,
            "cond_extracted_dedup": cond_extracted_dedup,
            "stacked_bw": stacked_bw,
            "mask_cand": mask_cand,
        }

    def _compute_step(step_idx: int) -> dict:
        t0 = _time.perf_counter()
        opt_step = step_idx // serial_accum
        n_ex_step = world * mbs
        _slot = shard_offset + (step_idx - epoch_start_step) * host_world + host_rank
        raws = [
            bridge.next_raw(
                step=opt_step,
                example_idx=_slot * n_ex_step + idx,
            )
            for idx in range(n_ex_step)
        ]
        t1 = _time.perf_counter()
        if mode == "partial_ae":
            prepped = bridge.prepare_many(raws, partial_corrupt=True)
            t2 = _time.perf_counter()
            raw_items = [e["result"] for e in prepped["entries"]]
            if mbs > 1:
                rank_bts, stacked_all = _single_pass_stack_rank_batches(
                    [it[1] for it in raw_items], world, mbs,
                )
                item_meta = [
                    (raw_items[r * mbs][0], raw_items[r * mbs][2], raw_items[r * mbs][3], raw_items[r * mbs][4])
                    for r in range(world)
                ]
            else:
                from .mesh_dp import stack_batches
                rank_bts = [it[1] for it in raw_items]
                stacked_all = stack_batches(rank_bts)
                item_meta = [(it[0], it[2], it[3], it[4]) for it in raw_items]
            t3 = _time.perf_counter()
            out = _build_pref(step_idx, rank_bts, stacked_all)
            t4 = _time.perf_counter()
            batched_ae = prepped.get("batched_ae")
            if batched_ae is not None and batched_ae.get("ll_stacked") is not None:
                prepped_out = {
                    "entries": [],
                    "batched_ae": batched_ae,
                    "partial_corrupt": True,
                    "_bg_timings": (t1 - t0, t2 - t1, t3 - t2, t4 - t3),
                }
            else:
                prepped_out = dict(prepped)
                prepped_out["_bg_timings"] = (t1 - t0, t2 - t1, t3 - t2, t4 - t3)
            if "_pm_sub" in prepped:
                prepped_out["_pm_sub"] = prepped["_pm_sub"]
            out["prepped"] = prepped_out
        else:
            if n_ex_step > 1:
                adapted = list(
                    inner.map(
                        lambda item: bridge.adapt_batch(
                            item[1], step=item[2], example_idx=item[3], name=item[0],
                        ),
                        raws,
                    )
                )
            else:
                ex_name, raw, c_step, c_idx = raws[0]
                adapted = [bridge.adapt_batch(raw, step=c_step, example_idx=c_idx, name=ex_name)]
            t2 = _time.perf_counter()
            if mbs > 1:
                rank_bts, stacked_all = _single_pass_stack_rank_batches(
                    [it[1] for it in adapted], world, mbs,
                )
                item_meta = [
                    (adapted[r * mbs][0], adapted[r * mbs][2], adapted[r * mbs][3], adapted[r * mbs][4])
                    for r in range(world)
                ]
            else:
                from .mesh_dp import stack_batches
                rank_bts = [it[1] for it in adapted]
                stacked_all = stack_batches(rank_bts)
                item_meta = [(it[0], it[2], it[3], it[4]) for it in adapted]
            t3 = _time.perf_counter()
            out = _build_pref(step_idx, rank_bts, stacked_all)
            t4 = _time.perf_counter()
            out["prepped"] = None
        if _os.environ.get("TT_BIO_PF_DEBUG"):
            print(
                f"[PF_LIVE_PROC] step={step_idx} mode={mode} raw={(t1-t0)*1e3:.1f}ms "
                f"prep={(t2-t1)*1e3:.1f}ms stack={(t3-t2)*1e3:.1f}ms compute={(t4-t3)*1e3:.1f}ms "
                f"total={(t4-t0)*1e3:.1f}ms",
                flush=True,
            )
        out["step_idx"] = step_idx
        out["item_meta"] = item_meta
        out["bg_s"] = round(t4 - t0, 5)
        return out

    try:
        while True:
            try:
                raw_msg = req_conn.recv_bytes()
            except EOFError:
                break
            cmd = _pickle.loads(raw_msg)
            if cmd[0] == "stop":
                break
            if cmd[0] == "reconfig":
                _, new_rank, new_world, new_off, new_ep_step = cmd
                host_rank = int(new_rank)
                host_world = max(1, int(new_world))
                shard_offset = int(new_off)
                epoch_start_step = int(new_ep_step)
                res_conn.send_bytes(_pickle.dumps(("reconfig_ok",), protocol=_pickle.HIGHEST_PROTOCOL))
                continue
            if cmd[0] == "step":
                _, step_idx, slot_idx = cmd
                res = _compute_step(step_idx)
                try:
                    state = [0]
                    desc = _pack_tensors_to_shm(res, shms[slot_idx].buf, state)
                    if _os.environ.get("TT_BIO_PF_DEBUG"):
                        print(
                            f"[PF_LIVE_PROC] step={step_idx} shm={state[0]/(1<<20):.1f}MiB/"
                            f"{len(shms[slot_idx].buf)/(1<<20):.1f}MiB",
                            flush=True,
                        )
                    res_conn.send_bytes(
                        _pickle.dumps(("shm", step_idx, slot_idx, desc), protocol=_pickle.HIGHEST_PROTOCOL)
                    )
                except _ShmOverflow:
                    import sys as _sys_ov
                    print(
                        f"[PF_LIVE_PROC] WARNING: _ShmOverflow step={step_idx} "
                        f"(slot={len(shms[slot_idx].buf)/(1<<20):.1f}MiB) — falling back to pipe",
                        file=_sys_ov.stderr,
                        flush=True,
                    )
                    res_conn.send_bytes(
                        _pickle.dumps(("raw", step_idx, res), protocol=_pickle.HIGHEST_PROTOCOL)
                    )
    except Exception as exc:
        try:
            res_conn.send_bytes(_pickle.dumps(("err", repr(exc)), protocol=_pickle.HIGHEST_PROTOCOL))
        except Exception:
            pass
    finally:
        if dl_reader is not None and hasattr(dl_reader, "close"):
            try:
                dl_reader.close()
            except Exception:
                pass
        if inner is not None:
            inner.shutdown(wait=False)
        for s in shms:
            try:
                s.close()
            except Exception:
                pass


def _live_pool_subprocess_entry(req_fd: int, res_fd: int) -> None:
    """Subprocess entry point for ``_LiveProcessPrefetcher`` (never re-imports ``__main__``)."""
    from multiprocessing.connection import Connection as _Conn

    req_conn = _Conn(int(req_fd), writable=False)
    res_conn = _Conn(int(res_fd), readable=False)
    try:
        init_bytes = req_conn.recv_bytes()
        _live_pool_worker_main(init_bytes, req_conn, res_conn)
    finally:
        try:
            req_conn.close()
        except Exception:
            pass
        try:
            res_conn.close()
        except Exception:
            pass


class _LiveProcessPrefetcher:
    """Zero-GIL OS subprocess prefetcher for live DataLoader + feature prep (``live`` & ``partial_ae``)."""

    def __init__(
        self,
        *,
        factory_split,
        res_pair,
        cond_reg,
        sample_bt: dict,
        data_loader_spec: str,
        world: int,
        mbs: int,
        serial_accum: int,
        host_world: int,
        host_rank: int,
        win_keys: set[str] | None,
        seed: int,
        exploration_k: int,
        latent_dim: int,
        sample_ae_noise: bool,
        cycle: bool,
        depth_override: int,
        resume_start: int = 0,
        resume_no_skip_data: bool = False,
        mode: str = "live",
        ae_prep_cfg: dict | None = None,
        prefetch_depth: int = 2,
        n_workers: int = 4,
        shard_offset: int = 0,
        epoch_start_step: int = 0,
    ):
        import atexit as _atexit
        import pickle as _pickle
        import subprocess as _sp
        import sys as _sys
        from multiprocessing import shared_memory as _shm
        from multiprocessing.connection import Connection as _Conn
        import torch as _torch
        from .spmd_trace import _StaticOneFactorySnapshot

        self._proc = None
        self._req_w = None
        self._res_r = None
        self._shms: list = []
        _max_pf_depth = max(1, int(os.environ.get("TT_BIO_LIVE_PF_MAX_DEPTH", "4") or 4))
        self.prefetch_depth = max(1, min(int(prefetch_depth), _max_pf_depth))
        self._n_slots = self.prefetch_depth + 2
        self._pending: dict[int, int] = {}
        self._ready: dict[int, tuple] = {}
        self._closed = False
        self.world = int(world)
        self.mbs = int(mbs)
        self.mode = str(mode)

        factory_split.ensure_probed(sample_bt)
        cf_full_in = int(factory_split.glue.cond_factory.linear_out.weight.shape[1])
        ir_full_in = int(factory_split.glue.init_repr_factory.linear_out.weight.shape[1])
        cf_pad_in = ((cf_full_in + 31) // 32) * 32
        ir_pad_in = ((ir_full_in + 31) // 32) * 32

        cf_snap = _StaticOneFactorySnapshot(factory_split.cf)
        ir_snap = _StaticOneFactorySnapshot(factory_split.ir)
        rp_snap = _FullPairSnapshot(res_pair) if res_pair is not None else None

        n_tok = int(sample_bt["padding_mask"].shape[1])
        k_per_item = int(sample_bt["padding_mask"].shape[0])
        tot_b = world * mbs * k_per_item
        est_bytes = (
            tot_b * n_tok * ir_pad_in * 4
            + tot_b * n_tok * cf_pad_in * 4
            + tot_b * n_tok * n_tok * 4 * 6
            + tot_b * n_tok * (8192 if mode == "partial_ae" else 2048)
        )
        slot_bytes = max(64 << 20, int(est_bytes * 1.5))

        try:
            self._shms = [_shm.SharedMemory(create=True, size=slot_bytes) for _ in range(self._n_slots)]
            payload = {
                "cf_snap": cf_snap,
                "ir_snap": ir_snap,
                "cf_pad_in": cf_pad_in,
                "ir_pad_in": ir_pad_in,
                "rp_snap": rp_snap,
                "cond_reg": cond_reg,
                "data_loader_spec": str(data_loader_spec),
                "world": int(world),
                "mbs": int(mbs),
                "serial_accum": int(serial_accum),
                "host_world": int(host_world),
                "host_rank": int(host_rank),
                "shard_offset": int(shard_offset),
                "epoch_start_step": int(epoch_start_step),
                "win_keys": set(win_keys) if win_keys is not None else None,
                "seed": int(seed),
                "exploration_k": int(exploration_k),
                "latent_dim": int(latent_dim),
                "sample_ae_noise": bool(sample_ae_noise),
                "cycle": bool(cycle),
                "depth_override": int(depth_override),
                "resume_start": int(resume_start),
                "resume_no_skip_data": bool(resume_no_skip_data),
                "mode": str(mode),
                "ae_prep_cfg": ae_prep_cfg,
                "n_workers": int(n_workers),
                "shm_names": [s.name for s in self._shms],
                "torch_rng_state": _torch.get_rng_state(),
            }
            payload_bytes = _pickle.dumps(payload, protocol=_pickle.HIGHEST_PROTOCOL)
            init_bytes = _pickle.dumps(
                {"sys_path": list(_sys.path), "payload_bytes": payload_bytes},
                protocol=_pickle.HIGHEST_PROTOCOL,
            )
            req_r_fd, req_w_fd = os.pipe()
            res_r_fd, res_w_fd = os.pipe()
            _entry = (
                "import sys; "
                "from tt_bio.train.rfd4_run import _live_pool_subprocess_entry; "
                "_live_pool_subprocess_entry(int(sys.argv[1]), int(sys.argv[2]))"
            )
            _env = dict(os.environ)
            _pp = _env.get("PYTHONPATH", "")
            _extra_pp = os.pathsep.join(p for p in _sys.path if p)
            if _extra_pp:
                _env["PYTHONPATH"] = f"{_extra_pp}{os.pathsep}{_pp}" if _pp else _extra_pp
            proc = _sp.Popen(
                [_sys.executable, "-c", _entry, str(req_r_fd), str(res_w_fd)],
                pass_fds=(req_r_fd, res_w_fd),
                close_fds=True,
                env=_env,
            )
            os.close(req_r_fd)
            os.close(res_w_fd)
            req_w = _Conn(req_w_fd, readable=False)
            res_r = _Conn(res_r_fd, writable=False)
            req_w.send_bytes(init_bytes)
            status = _pickle.loads(res_r.recv_bytes())
            if status[0] != "ok":
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()
                req_w.close()
                res_r.close()
                raise RuntimeError(f"live worker init failed: {status[1]}")
            self._proc = proc
            self._req_w = req_w
            self._res_r = res_r
            _atexit.register(self.close)
        except Exception:
            self.close()
            raise

    def submit(self, step_idx: int) -> None:
        import pickle as _pickle

        if self._closed or step_idx in self._pending or step_idx in self._ready:
            return
        # Never alias active slot on parent thread (keep at least 1 free slot + 1 active slot).
        if (len(self._pending) + len(self._ready)) >= (self._n_slots - 1):
            return
        slot_idx = step_idx % self._n_slots
        self._pending[step_idx] = slot_idx
        self._req_w.send_bytes(_pickle.dumps(("step", int(step_idx), int(slot_idx)), protocol=_pickle.HIGHEST_PROTOCOL))

    def get(self, step_idx: int):
        import pickle as _pickle
        from .spmd_trace import PrefetchedStep

        if step_idx not in self._pending and step_idx not in self._ready:
            self.submit(step_idx)
        while step_idx not in self._ready:
            msg = _pickle.loads(self._res_r.recv_bytes())
            kind = msg[0]
            if kind == "err":
                raise RuntimeError(f"_LiveProcessPrefetcher worker error: {msg[1]}")
            if kind == "shm":
                _, s_idx, slot_idx, desc = msg
                self._pending.pop(s_idx, None)
                self._ready[s_idx] = ("shm", slot_idx, desc)
            elif kind == "raw":
                _, s_idx, res = msg
                self._pending.pop(s_idx, None)
                self._ready[s_idx] = ("raw", -1, res)
            else:
                raise RuntimeError(f"unexpected live worker message: {kind}")

        tag, slot_idx, payload = self._ready.pop(step_idx)
        res = _unpack_tensors_from_shm(payload, self._shms[slot_idx].buf) if tag == "shm" else payload

        pair_stacked = res["pair_stacked"]
        if res["enc_meta"] is not None and pair_stacked is not None:
            static_encs = _reconstruct_static_encs_from_pair_stacked(pair_stacked, res["enc_meta"])
        else:
            static_encs = res["encs_fallback"]

        pref = PrefetchedStep(
            step_idx=int(res["step_idx"]),
            cf_static=res["cf_static"],
            ir_static=res["ir_static"],
            static_encs=static_encs,
            pair_cond_feats=res["pair_cond_feats"],
            cand_meta=None,
            cf_static_2d=res["cf_static_2d"],
            pair_stacked=pair_stacked,
            cond_extracted=res["cond_extracted"],
            cond_extracted_dedup=res["cond_extracted_dedup"],
            stacked_bt=res["stacked_bw"],
            bg_s=float(res["bg_s"]),
        )
        return pref, res["stacked_bw"], res["mask_cand"], res["item_meta"], int(res["k_local"]), res["prepped"]

    def reconfigure(
        self,
        host_rank: int,
        host_world: int,
        shard_offset: int,
        epoch_start_step: int,
    ) -> None:
        """Drain stale prefetched steps and update host sharding after elastic ``ring_shrink``."""
        import pickle as _pickle

        if self._closed:
            return
        while self._pending:
            msg = _pickle.loads(self._res_r.recv_bytes())
            if msg[0] == "err":
                raise RuntimeError(f"_LiveProcessPrefetcher worker error: {msg[1]}")
            if msg[0] in ("shm", "raw"):
                self._pending.pop(msg[1], None)
        self._ready.clear()
        self._req_w.send_bytes(
            _pickle.dumps(
                ("reconfig", int(host_rank), int(host_world), int(shard_offset), int(epoch_start_step)),
                protocol=_pickle.HIGHEST_PROTOCOL,
            )
        )
        ack = _pickle.loads(self._res_r.recv_bytes())
        if ack[0] != "reconfig_ok":
            raise RuntimeError(f"_LiveProcessPrefetcher reconfig failed: {ack}")

    def close(self) -> None:
        import gc as _gc
        import pickle as _pickle

        if self._closed:
            return
        self._closed = True
        self._ready.clear()
        self._pending.clear()
        if self._req_w is not None:
            try:
                self._req_w.send_bytes(_pickle.dumps(("stop",), protocol=_pickle.HIGHEST_PROTOCOL))
            except Exception:
                pass
            try:
                self._req_w.close()
            except Exception:
                pass
            self._req_w = None
        if self._res_r is not None:
            try:
                self._res_r.close()
            except Exception:
                pass
            self._res_r = None
        if self._proc is not None:
            try:
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=1.0)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
            self._proc = None
        if self._shms:
            _gc.collect()
            for s in self._shms:
                try:
                    s.close()
                except Exception:
                    pass
                try:
                    s.unlink()
                except Exception:
                    pass
            self._shms = []


def _discover_static_needed_keys(
    sample_bt: dict,
    cf_snap,
    ir_snap,
    rp_snap,
    cond_reg,
    win_keys: set[str] | None,
) -> set[str] | None:
    """Record every top-level key read by static feature builders on ``sample_bt``."""
    import torch

    try:
        proxy = _KeyTrackingDict(sample_bt)
        with torch.no_grad():
            cf_snap.try_build_static_2d(proxy)
            cf_snap.build_static_template(proxy)
            ir_snap.build_static_template(proxy)
            if rp_snap is not None:
                rp_snap.encode_static(proxy)
                rp_snap.extract_pair_cond_feats(proxy)
            if cond_reg is not None:
                for ch in cond_reg._channels.values():
                    ch._extract(proxy)
        keys = set(proxy.accessed)
        keys.update((
            "padding_mask",
            "x_t",
            "bond_mask",
            "bond_order",
            "is_aromatic",
            "token_bond_path_length",
            "canonical_polymer_ordering",
            "na_ss_pair",
            "na_ss_pair_mask",
            "molecule_iid",
            "molecule_entity_id",
            "condition_index-group_1_token",
        ))
        if win_keys is not None:
            keys.update(win_keys)
        return keys
    except Exception:
        return None


class _TracedGradAccum:
    """Persistent fp32 gradient accumulator using ``MeshTrace`` for ``serial_accum > 1``.

    Pre-allocates persistent fp32 buffers once after ``spmd_tracer._hole_ready`` and captures
    two ``run_in_place_trace`` graphs (``acc_mb0`` copy + ``acc_add`` in-place ``ttnn.add``)
    keyed on exact static buffer addresses and dynamic tensor signatures. Preserves 100%
    bit-exact fp32 gradient sums and ``0 B`` steady-state DRAM drift.
    """

    def __init__(self, tracer):
        self.tracer = tracer
        self.bufs: dict[str, object] = {}
        self.active_keys: list[str] = []

    def ready(self, dg_m: dict, free_skip_m: set) -> bool:
        return bool(
            self.tracer is not None
            and self.tracer.enabled
            and self.tracer._hole_ready
            and len(free_skip_m) > 0
            and len(dg_m) > 0
        )

    def _ensure_buf(self, key: str, sample):
        import ttnn

        cur = self.bufs.get(key)
        if (
            cur is not None
            and cur.is_allocated()
            and tuple(int(d) for d in cur.shape) == tuple(int(d) for d in sample.shape)
            and cur.dtype == sample.dtype
        ):
            return cur
        if cur is not None and cur.is_allocated():
            try:
                ttnn.deallocate(cur)
            except Exception:
                pass
        buf = ttnn.zeros_like(sample)
        self.bufs[key] = buf
        return buf

    def accumulate(self, m_idx: int, dg_m: dict, free_skip_m: set) -> None:
        import ttnn

        all_keys = sorted(k for k, v in dg_m.items() if v is not None)
        static_keys = [k for k in all_keys if k in free_skip_m]
        dyn_keys = [k for k in all_keys if k not in free_skip_m]
        for k in all_keys:
            self._ensure_buf(k, dg_m[k])

        dyn_inputs = [dg_m[k] for k in dyn_keys]
        static_pairs = [(dg_m[k], self.bufs[k]) for k in static_keys]
        dyn_dsts = [self.bufs[k] for k in dyn_keys]

        addr_sig = tuple((k, int(dg_m[k].buffer_address())) for k in static_keys)
        dst_sig = tuple((k, int(self.bufs[k].buffer_address())) for k in all_keys)
        dyn_sig = tuple((k, tuple(int(d) for d in dg_m[k].shape), str(dg_m[k].dtype)) for k in dyn_keys)
        trace_key = (addr_sig, dst_sig, dyn_sig)

        if m_idx == 0:
            self.active_keys = list(all_keys)

            def _body_mb0(slots):
                for src, dst in static_pairs:
                    ttnn.copy(src, dst)
                for src, dst in zip(slots, dyn_dsts):
                    ttnn.copy(src, dst)

            handled = False
            if static_keys:
                handled = self.tracer.run_in_place_trace(
                    "acc_mb0",
                    trace_key,
                    dyn_inputs,
                    _body_mb0,
                    warm_key=("acc_mb0",),
                    share_slots_key=dyn_sig,
                )
            if not handled:
                _body_mb0(dyn_inputs)
        else:
            prev_active = set(self.active_keys)
            same_active = (len(all_keys) == len(prev_active) and all(k in prev_active for k in all_keys))
            if same_active and static_keys:
                def _body_add(slots):
                    for src, dst in static_pairs:
                        ttnn.add(dst, src, output_tensor=dst)
                    for src, dst in zip(slots, dyn_dsts):
                        ttnn.add(dst, src, output_tensor=dst)

                handled = self.tracer.run_in_place_trace(
                    "acc_add",
                    trace_key,
                    dyn_inputs,
                    _body_add,
                    warm_key=("acc_add",),
                    share_slots_key=dyn_sig,
                )
                if not handled:
                    _body_add(dyn_inputs)
            else:
                for k in all_keys:
                    src = dg_m[k]
                    dst = self.bufs[k]
                    if k in prev_active:
                        ttnn.add(dst, src, output_tensor=dst)
                    else:
                        ttnn.copy(src, dst)
                        self.active_keys.append(k)
                        prev_active.add(k)

        for t in dyn_inputs:
            if t is not None and t.is_allocated():
                ttnn.deallocate(t)

    def finish_step(self) -> tuple[dict, set]:
        active = {k: self.bufs[k] for k in self.active_keys}
        return active, set(active.keys())

    def deallocate(self) -> None:
        import ttnn

        for t in self.bufs.values():
            if t is not None and t.is_allocated():
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass
        self.bufs.clear()
        self.active_keys = []


def _dealloc_unique(tensors) -> None:
    """Deallocate each distinct allocated ttnn.Tensor in ``tensors`` once."""
    import ttnn

    seen: set[int] = set()
    for t in tensors:
        if t is None:
            continue
        tid = id(t)
        if tid in seen:
            continue
        seen.add(tid)
        if t.is_allocated():
            ttnn.deallocate(t)


def _device_trunk_masks(mask_cpu, dev, dtype, residual_dtype=None, elide=None):
    """Build the 6-tuple of trunk device masks on card from a tiny ``[b, n]`` mask upload.

    Bit-exact (0.0 max abs diff) with :func:`tt_bio.rfd4.trunk.trunk_masks`, while avoiding
    building and uploading ``[b, n, n]`` pair masks on host CPU (~60 ms & ~16 MB/step saved).
    """
    import torch
    import ttnn
    from tt_bio.rfd4 import trunk as TR

    m = mask_cpu.to(torch.float32)
    all_one = bool((m == 1).all())
    if (TR.ELIDE_FULL_MASKS if elide is None else elide) and all_one:
        return None, None, None, None, None, None
    b, n = int(m.shape[0]), int(m.shape[1])

    def _up(t):
        return ttnn.from_torch(
            t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT,
            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    tok = _up(m[..., None])                        # [b, n, 1]
    m_row = _up(m[:, None, :])                     # [b, 1, n]
    pair_3d = ttnn.multiply(tok, m_row)            # [b, n, n]
    ttnn.deallocate(m_row)
    pair_1nn = ttnn.reshape(pair_3d, (b, 1, n, n))
    inv = ttnn.subtract(pair_1nn, 1.0)
    if pair_1nn is not pair_3d and pair_1nn.is_allocated():
        try:
            if pair_1nn.buffer_address() != pair_3d.buffer_address():
                ttnn.deallocate(pair_1nn)
        except Exception:
            pass
    attn_bias = ttnn.multiply(inv, -TR.NEG_INF)    # [b, 1, n, n]: 0 where valid, NEG_INF where masked
    ttnn.deallocate(inv)
    if bool(m.all()):
        ttnn.deallocate(pair_3d)
        pair_out = None
    else:
        pair_out = pair_3d
    m_col4 = _up(m[:, :, None, None])              # [b, n, 1, 1]
    m_row4 = _up(m[:, None, :, None])              # [b, 1, n, 1]
    pair_c = ttnn.multiply(m_col4, m_row4)         # [b, n, n, 1]
    ttnn.deallocate(m_col4)
    ttnn.deallocate(m_row4)
    res = residual_dtype or dtype
    if res == dtype:
        res_tok, res_pair_c = tok, pair_c
    else:
        res_tok, res_pair_c = ttnn.typecast(tok, res), ttnn.typecast(pair_c, res)
    return (tok, attn_bias, pair_out, pair_c, res_tok, res_pair_c)


def _device_transition_f32(x_dev, w_sw_f32, w_out_f32, mask_dev, ckc, cg):
    """Grad-off SwiGLU Transition on device in fp32 (matches upstream ``Transition.forward``)."""
    import ttnn
    from .device_optim import _split2_bf16

    def _mm2(a_f32, b_f32):
        # 2-part split-bf16 exact fp32 matmul (BH single-pass fp32 matmul truncates inputs).
        a_hi, a_lo = _split2_bf16(a_f32)
        b_hi, b_lo = _split2_bf16(b_f32)
        y = ttnn.matmul(a_hi, b_hi, transpose_b=True, dtype=ttnn.float32,
                        compute_kernel_config=ckc, core_grid=cg)
        p1 = ttnn.matmul(a_hi, b_lo, transpose_b=True, dtype=ttnn.float32,
                         compute_kernel_config=ckc, core_grid=cg)
        p2 = ttnn.matmul(a_lo, b_hi, transpose_b=True, dtype=ttnn.float32,
                         compute_kernel_config=ckc, core_grid=cg)
        ttnn.deallocate(a_hi)
        ttnn.deallocate(a_lo)
        ttnn.deallocate(b_hi)
        ttnn.deallocate(b_lo)
        y1 = ttnn.add(y, p1)
        ttnn.deallocate(y)
        ttnn.deallocate(p1)
        y2 = ttnn.add(y1, p2)
        ttnn.deallocate(y1)
        ttnn.deallocate(p2)
        return y2

    sh = [int(d) for d in x_dev.shape]
    h = _mm2(x_dev, w_sw_f32)
    d_inner = int(h.shape[-1]) // 2
    a = ttnn.slice(h, [0] * len(sh), sh[:-1] + [d_inner])
    g = ttnn.slice(h, [0] * (len(sh) - 1) + [d_inner], sh[:-1] + [2 * d_inner])
    ttnn.deallocate(h)
    # Exact SiLU: BH ttnn.silu LUT (~2e-3) is amplified ~13x by transition_c_2.
    sig = ttnn.sigmoid(g, mode=ttnn.SigmoidMode.Accurate)
    sg = ttnn.multiply(g, sig)
    ttnn.deallocate(g)
    ttnn.deallocate(sig)
    ag = ttnn.multiply(a, sg)
    ttnn.deallocate(a)
    ttnn.deallocate(sg)
    out = _mm2(ag, w_out_f32)
    ttnn.deallocate(ag)
    if mask_dev is not None:
        out2 = ttnn.multiply(out, mask_dev)
        ttnn.deallocate(out)
        out = out2
    return out


def _device_cand_conds(glue, bt, depth: int, master: dict, mk, dev, out_dtype):
    """Build grad-off candidate conditioning ``[depth]`` of ``[K, N, dim_cond]`` on device.

    Hoists the recycle-invariant ``cond_factory`` creators once across cycles, then runs
    ``transition_c_1`` + ``transition_c_2`` either on ``[K, 1, dim]`` host (0.0 bit-exact when all
    conditioning features are 2D per-example) or batched ``[U, K, N, dim]`` in fp32 on device.
    """
    import torch
    import ttnn

    cf = glue.cond_factory
    mask = bt["padding_mask"]
    K, n = int(mask.shape[0]), int(mask.shape[1])
    if getattr(cf, "ret_zero", False):
        return [
            ttnn.from_torch(
                glue.conditioning(bt, None if cyc == 0 else (depth - cyc - 1 if glue.condition_on_recycle_remaining else None))
                .detach().contiguous(),
                dtype=out_dtype, layout=ttnn.TILE_LAYOUT, device=dev,
            )
            for cyc in range(depth)
        ]

    # Precompute recycle-invariant features once across all `depth` cycles.
    inv_feats = []
    rec_idx = None
    for idx, fc in enumerate(cf.feat_creators):
        if type(fc).__name__ == "RecycleRemainingBatchFeat":
            rec_idx = idx
            inv_feats.append(None)
        else:
            inv_feats.append(fc(bt))

    rems: list[int | None] = [None]
    for cyc in range(1, depth):
        rems.append(depth - cyc - 1 if glue.condition_on_recycle_remaining else None)
    # Deduplicate identical `rem` values (e.g. recycle_remaining saturates at dim - 1).
    uniq_rems: list[int | None] = []
    cyc_to_u: list[int] = []
    rec_dim = cf.feat_creators[rec_idx].get_dim() if rec_idx is not None else 1
    seen_key: dict[int | None, int] = {}
    for r in rems:
        key = None if (r is None or rec_idx is None) else min(r, rec_dim - 1)
        if key not in seen_key:
            seen_key[key] = len(uniq_rems)
            uniq_rems.append(r)
        cyc_to_u.append(seen_key[key])

    # Check whether every 3D feature is constant across valid tokens per example (e.g. FoldEmbeddingSeqFeat).
    m_bool = mask > 0.5
    first_idx = m_bool.to(torch.int64).argmax(dim=-1)
    k_idx = torch.arange(K, device=mask.device)
    inv_2d = []
    row_const = True
    for f in inv_feats:
        if f is None or f.ndim == 2:
            inv_2d.append(f)
        elif f.ndim == 3:
            f0 = f[k_idx, first_idx]
            if bool(((f == f0.unsqueeze(1)) | (~m_bool.unsqueeze(-1))).all()):
                inv_2d.append(f0)
            else:
                row_const = False
                break
        else:
            row_const = False
            break
    if (row_const and isinstance(cf.ln_out, torch.nn.Identity)
            and not glue.transition_c_1.use_layer_norm
            and not glue.transition_c_2.use_layer_norm):
        # Every feature is constant across valid tokens per example: evaluate transitions on [K, 1, d]
        # in exact host fp32 (~0.5 ms, bit-identical to glue.conditioning), then tile-broadcast on card.
        ones_m = mask.any(dim=-1, keepdim=True).to(mask.dtype)  # [K, 1]
        u_devs = []
        tok_m = mk[0]
        for r in uniq_rems:
            parts = []
            for idx, f in enumerate(inv_2d):
                if idx == rec_idx:
                    f = cf.feat_creators[idx]({**bt, "recycle_remaining": r})
                parts.append(f)
            f2 = torch.cat(parts, dim=-1) * ones_m              # [K, D_in]
            c2 = cf.linear_out(f2).unsqueeze(1)                 # [K, 1, dim_cond]
            c2 = glue.transition_c_2(glue.transition_c_1(c2, ones_m), ones_m)
            if n % 32 == 0:
                c_t = ttnn.from_torch(
                    c2.expand(K, 32, -1).to(torch.float32).contiguous(),
                    dtype=out_dtype, layout=ttnn.TILE_LAYOUT,
                    device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                c_rep = ttnn.repeat(c_t, (1, n // 32, 1)) if n > 32 else c_t
                if c_rep is not c_t:
                    ttnn.deallocate(c_t)
                if tok_m is not None:
                    c_full = ttnn.multiply(c_rep, tok_m)
                    ttnn.deallocate(c_rep)
                else:
                    c_full = c_rep
            else:
                c_host = (c2.expand(K, n, -1) * mask.unsqueeze(-1)).to(torch.float32).contiguous()
                c_full = ttnn.from_torch(
                    c_host, dtype=out_dtype, layout=ttnn.TILE_LAYOUT,
                    device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            u_devs.append(c_full)
        return [u_devs[ui] for ui in cyc_to_u]

    # General 3D feature path: batched fp32 transition_c_1 + transition_c_2 on device.
    k_sw1 = "glue.transition_c_1.swish_linear.0.weight"
    k_lo1 = "glue.transition_c_1.linear_out.weight"
    k_sw2 = "glue.transition_c_2.swish_linear.0.weight"
    k_lo2 = "glue.transition_c_2.linear_out.weight"
    can_dev = (
        not glue.transition_c_1.use_layer_norm
        and not glue.transition_c_2.use_layer_norm
        and glue.transition_c_1.swish_linear[0].bias is None
        and glue.transition_c_1.linear_out.bias is None
        and glue.transition_c_2.swish_linear[0].bias is None
        and glue.transition_c_2.linear_out.bias is None
        and all(k in master for k in (k_sw1, k_lo1, k_sw2, k_lo2))
    )
    raw_u = []
    for r in uniq_rems:
        parts = []
        for idx, f in enumerate(inv_feats):
            if idx == rec_idx:
                f = cf.feat_creators[idx]({**bt, "recycle_remaining": r})
            if f.ndim == 2:
                f = f.reshape(K, 1, -1).expand(K, n, -1)
            parts.append(f)
        feats = cf.apply_padding_mask(torch.cat(parts, dim=-1), mask)
        proj = cf.linear_out(feats)
        c_raw = cf.apply_padding_mask(cf.ln_out(proj).to(proj.dtype), mask)
        raw_u.append(c_raw)
    if not can_dev:
        u_devs = [
            ttnn.from_torch(
                glue.transition_c_2(glue.transition_c_1(c, mask), mask).contiguous(),
                dtype=out_dtype, layout=ttnn.TILE_LAYOUT, device=dev,
            )
            for c in raw_u
        ]
        return [u_devs[ui] for ui in cyc_to_u]

    U = len(raw_u)
    x_stack = torch.cat(raw_u, dim=0).to(torch.float32).contiguous()  # [U*K, N, 256]
    x_dev = ttnn.from_torch(
        x_stack, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    g = dev.compute_with_storage_grid_size()
    cg = ttnn.CoreGrid(y=g.y, x=g.x)
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    m3_owned = False
    if mk[4] is not None:
        m_base = mk[4] if mk[4].dtype == ttnn.float32 else ttnn.typecast(mk[4], ttnn.float32)
        m_base_owned = (m_base is not mk[4])
        if U > 1:
            m3 = ttnn.repeat(m_base, (U, 1, 1))
            if m_base_owned:
                ttnn.deallocate(m_base)
            m3_owned = True
        else:
            m3 = m_base
            m3_owned = m_base_owned
    else:
        m3 = None
    y1 = _device_transition_f32(x_dev, master[k_sw1], master[k_lo1], m3, ckc, cg)
    ttnn.deallocate(x_dev)
    y2 = _device_transition_f32(y1, master[k_sw2], master[k_lo2], m3, ckc, cg)
    ttnn.deallocate(y1)
    if m3_owned:
        ttnn.deallocate(m3)
    if out_dtype != ttnn.float32:
        y_out = ttnn.typecast(y2, out_dtype)
        ttnn.deallocate(y2)
    else:
        y_out = y2
    d_c = int(y_out.shape[-1])
    if U == 1:
        u_devs = [y_out]
    else:
        u_devs = [ttnn.slice(y_out, [ui * K, 0, 0], [(ui + 1) * K, n, d_c]) for ui in range(U)]
        ttnn.deallocate(y_out)
    return [u_devs[ui] for ui in cyc_to_u]


def _device_cand_init_repr(glue, bt, master: dict, mk, dev):
    """Build grad-off candidate ``s0`` (``[K, N, token_dim]`` fp32) on device via ``opt.master``."""
    import torch
    import ttnn

    irf = glue.init_repr_factory
    w_key = "glue.init_repr_factory.linear_out.weight"
    if (getattr(irf, "ret_zero", False)
            or not isinstance(irf.ln_out, torch.nn.Identity)
            or irf.linear_out.bias is not None
            or w_key not in master):
        s0 = irf(bt) * bt["padding_mask"][..., None]
        return ttnn.from_torch(
            s0.detach().to(torch.float32).contiguous(),
            dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    mask = bt["padding_mask"]
    K, n = int(mask.shape[0]), int(mask.shape[1])
    parts = []
    for fc in irf.feat_creators:
        f = fc(bt)
        if f.ndim == 2:
            f = f.reshape(K, 1, -1).expand(K, n, -1)
        parts.append(f)
    feats = torch.cat(parts, dim=-1).to(torch.float32).contiguous()
    f_dev = ttnn.from_torch(
        feats, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    if mk[4] is not None:
        m4 = mk[4] if mk[4].dtype == ttnn.float32 else ttnn.typecast(mk[4], ttnn.float32)
        fm = ttnn.multiply(f_dev, m4)
        if m4 is not mk[4]:
            ttnn.deallocate(m4)
        ttnn.deallocate(f_dev)
        f_dev = fm
    g = dev.compute_with_storage_grid_size()
    cg = ttnn.CoreGrid(y=g.y, x=g.x)
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    s0_dev = ttnn.matmul(f_dev, master[w_key], transpose_b=True, compute_kernel_config=ckc, core_grid=cg)
    ttnn.deallocate(f_dev)
    return s0_dev


def _parse_grad_checkpoint(val: str | int | bool | None) -> bool | int | str | None:
    """Parse ``--grad-checkpoint`` into ``Trunk.grad_checkpoint`` (None/bool/'pair'/int >= 0)."""
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, int):
        if val < 0:
            raise SystemExit(f"--grad-checkpoint integer must be >= 0 (got {val})")
        return val
    s = str(val).strip().lower()
    if s == "auto":
        return None
    if s == "on":
        return True
    if s == "off":
        return False
    if s == "pair":
        return "pair"
    if s.startswith("pair:"):
        try:
            k = int(s.split(":", 1)[1])
        except ValueError as exc:
            raise SystemExit(
                f"--grad-checkpoint 'pair:K' requires non-negative integer K (got {val!r})"
            ) from exc
        if k < 0:
            raise SystemExit(f"--grad-checkpoint 'pair:K' integer must be >= 0 (got {k})")
        return f"pair:{k}"
    try:
        k = int(s)
    except ValueError as exc:
        raise SystemExit(
            f"--grad-checkpoint must be 'auto', 'on', 'off', 'pair', or a non-negative integer (got {val!r})"
        ) from exc
    if k < 0:
        raise SystemExit(f"--grad-checkpoint integer must be >= 0 (got {k})")
    return k


def main(argv=None, on_step=None, conditioning=None, dataloader=None, ae_encoder=None,
         init_state=None, init_config=None):
    """``on_step(row)`` is called with each step's row, the same dict that is printed. Tier 0
    (`rfd4_tier0`) hands it the status writer; a bare run hands nothing and only prints."""
    ap = argparse.ArgumentParser(prog="trunk_step")
    ap.add_argument("--n", type=int, default=256, help="token length; taken from --batch or --data-loader when given")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--depths", default="",
                    help="comma-separated per-step recycle depths (overrides batch metadata depth)")
    ap.add_argument("--depths-from", default="",
                    help="path to JSONL (n_recycle/depth per line, e.g. final-mat-nocg/steps.jsonl) or integer list")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--additional-steps", type=int, default=0,
                    help="when > 0 with --resume, run this many additional steps beyond the resumed step")
    ap.add_argument("--save-at", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--resume-no-skip-data", action="store_true",
                    help="when resuming a live DataLoader from a high step count, advance step counter without draining prior examples")
    ap.add_argument("--init-ckpt", default="",
                    help="optional initial checkpoint (.pt/.ckpt with state_dict + config) overriding DEFAULT_WEIGHTS")
    ap.add_argument("--ae-ckpt", default="",
                    help="optional separate autoencoder checkpoint path when --init-ckpt omits ae.* weights")
    ap.add_argument("--freeze", default="")
    ap.add_argument("--batch", default="")
    ap.add_argument("--data-loader", default="",
                    help="live PyTorch DataLoader / iterable factory as 'module:factory' (no .npz pre-dump required)")
    ap.add_argument("--ae-backend", choices=("auto", "device", "torch", "none"), default="auto",
                    help="backend for frozen RFD4 autoencoder encode() on raw structure batches (default: auto)")
    ap.add_argument("--exempt", default="")
    ap.add_argument("--cond-spec", default="",
                    help="optional custom conditioning registry factory (module:callable)")
    ap.add_argument("--lr", type=float, default=1e-4, help="peak learning rate (default: 1e-4)")
    ap.add_argument("--lr-schedule", choices=("constant", "cosine", "linear"), default="constant",
                    help="learning-rate schedule (default: constant)")
    ap.add_argument("--warmup-steps", type=int, default=0,
                    help="linear LR warmup steps for both optimizers (default: 0)")
    ap.add_argument("--adam-warmup-steps", type=int, default=-1,
                    help="independent linear LR warmup steps for Adam (-1 uses --warmup-steps)")
    ap.add_argument("--muon-warmup-steps", type=int, default=-1,
                    help="independent linear LR warmup steps for Muon (-1 uses --warmup-steps)")
    ap.add_argument("--muon-exclude-extra", default="",
                    help="comma-separated extra regex patterns excluded from Muon (routed to Adam)")
    ap.add_argument("--signed-volume-weight", type=float, default=2.5,
                    help="weight on signed-volume chirality loss (default: 2.5; 0.0 disables)")
    ap.add_argument("--min-lr", type=float, default=0.0,
                    help="minimum learning rate for cosine/linear decay (default: 0.0)")
    ap.add_argument("--seed", type=int, default=0,
                    help="base seed for dynamic noise/time/recycle sampling (default: 0)")
    ap.add_argument("--metrics-jsonl", default="",
                    help="optional path to write structured per-step JSONL metrics")
    ap.add_argument("--out", default=os.path.expanduser("~/r4t/step/tck"))
    ap.add_argument("--curve-dump", default="", help="the G3 curve leg: a directory of plan-step "
                    "inputs from `curve_upstream.py --dump-dir` (plan.json beside them). Step i "
                    "trains on step<i>.npz at ITS drawn depth, in order, no cycling.")
    ap.add_argument("--save-every", type=int, default=0, help="checkpoint every N steps (newest "
                    "two kept), so a long leg resumes with --resume instead of starting over")
    ap.add_argument("--keep", type=int, default=0, help="with --save-every: keep the newest N "
                    "checkpoints by step, not by loss (a resume ring)")
    ap.add_argument("--pin-spike", type=float, default=0.0, help="pin, never prune, the "
                    "checkpoint a step started from when its loss exceeds F x the median of the "
                    "previous 100 (>= 20 seen), so the spike replays from it")
    ap.add_argument("--curve-out", default="", help="with --curve-dump: the CurveLog to append to, "
                    "the file grade_parity.py --ours reads")
    ap.add_argument("--dp-cards", default="")
    ap.add_argument("--shard", action="store_true")
    ap.add_argument("--dp-rank", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--dp-run", default="", help=argparse.SUPPRESS)
    ap.add_argument("--cand-pair", choices=("host", "card"), default="card",
                    help="where the grad-off K-candidate pass builds z_init: host (upstream's builder) or the serving "
                         "card path (rfd4.pair.PairOnCard: host constant + bins, card assembly).")
    ap.add_argument("--win-pair", choices=("host", "card"), default="card",
                    help="where the taped winner builds z_init and runs its backward: host (upstream's builder, torch "
                         "autograd, the pair and its gradient over PCIe) or the card (PairOnCard.taped; needs --cand-pair card)")
    ap.add_argument("--cand-levers", choices=("training", "serving", "inference", "serve", "serve_train"), default="serve",
                    help="lever set of the grad-off K-candidate pass: the training set, or that set plus the dropped levers that "
                         "switch at run time (pair_bf16z, dit_sigf32, tok_recycle_mm; r4t-perf K2). The pass only picks the "
                         "winner, so the gradient is unchanged whenever the winner is; inference also lets the fused kernels without a tape entry "
                         "serve that pass (ops.NOGRAD_IS_INFERENCE, r4t-perf K4); serve (r4t-perf K14) runs it under ag.suspended() "
                         "with the serving fused kernels; serve_train keeps training levers under ag.suspended()")
    ap.add_argument("--win-pre", choices=("tape", "suspend", "reuse"), default="suspend",
                    help="how win_trunk runs pre-final recycle cycles 0..depth-2 (r4t-bwd B1): tape (inside ag.tape() no_grad, "
                         "baseline), suspend (outside ag.tape() under ag.suspended() with serving fused kernels; passes D37 "
                         "loss parity on all 9 batches), or reuse (slice cand_trunk's penultimate (s_{d-1}[win], z_{d-1}[win]))")
    ap.add_argument("--win-pre-fast", choices=("off", "hifi2", "lofi"), default="hifi2",
                    help="inference-only untaped win_pre speedups (pair_bfp8z + bf16 attn + HiFi2/LoFi matmuls, "
                         "strictly outside autograd tape; forced 'off' under --arm fp32-exact)")
    ap.add_argument("--no-ae-noise", dest="ae_noise", action="store_false", default=True,
                    help="disable VAE reparameterization noise in RFD4BatchBridge (default: enabled to match upstream training)")
    ap.add_argument("--break-win-pre", action="store_true",
                    help="B1 broken arm: negate the pre-final cycle-0 state s_prev entering cycle d-1 (must FAIL loss parity)")
    ap.add_argument("--phase-timing", action="store_true",
                    help="record synced per-phase wall seconds (cand_trunk_s, win_trunk_s, tape_bwd_s, win_plus_bwd_s) in JSON")
    ap.add_argument("--lnbw-weights", choices=("on", "off"), default="on",
                    help="LayerNorm backward with trainable gamma/beta in one fused kernel (tt_bio.lnbw weights form, "
                         "r4t-perf L2) or the composed ttnn path")
    ap.add_argument("--grad-dump", default="", help="write every trained parameter's gradient of the first "
                    "step (host glue + upstream trunk leaves, after the fold VJPs) to PATH.npz with PATH.json "
                    "(winner, batch, loss, clock) and stop before the optimizer: the device side of "
                    "perf/r4t_tape/net_gradcheck.py")
    ap.add_argument("--arm", choices=("prod", "fp32-exact"), default="prod",
                    help="fp32-exact: the D49 control, float32 trunk with no levers and every contraction "
                         "under tt_bio.train.exact_fp32 (host float64, rounded once)")
    ap.add_argument("--break", dest="brk", action="store_true",
                    help="with --grad-dump: the gross broken arm, block 0's Q slice dropped from its fold VJP")
    ap.add_argument("--attn-fp32", choices=("on", "off"), default="on",
                    help="q/k/v projections, q/k norms and attention in float32 (load_trunk attn_fp32). On by default: "
                         "with it off (bf16 attention) the RFD4 curve spikes at step 823 and fails G3; off is the opt-out")
    ap.add_argument("--gate-bw", choices=("on", "off"), default="on",
                    help="backward of every o * sigmoid(g) gate as one kernel (tt_bio.gate_bw, r4t-perf G1) or the "
                         "seven-op composed path")
    ap.add_argument("--cover-steps", type=int, default=0,
                    help="steps the no-gradient guard intersects over (default: the guard's own minimum). A run cycling "
                         "logged batches sets it to the cycle length: a head no early batch drives is not dead")
    ap.add_argument("--pcie-meter", choices=("off", "on", "sites"), default="off",
                    help="count host<->device bytes and transfers per step phase (perf/r4t_perf/pcie_meter.py); "
                         "sites adds the top call sites by bytes")
    ap.add_argument("--optimizer", choices=("auto", "muon", "adamw"), default="auto",
                    help="update rule: muon (upstream Muon + Adam, rfd4_objective.update_rule), "
                         "adamw (plain AdamW at 1e-4), or auto (muon for --curve-dump, adamw otherwise)")
    ap.add_argument("--resident", action="store_true",
                    help="device-resident training (D89): DeviceOptimizer (Muon+Adam+clip+EMA), "
                         "DeviceFolds (on-card fold_bwd+refold), and DeviceHeads + on-card insertion loss")
    ap.add_argument("--ns-mode",
                    choices=("fp32", "fp32_hifi2", "fp32_lofi", "bf16_hifi2", "bf16_lofi",
                             "hyb_e1", "split2_fast", "split2", "split2_hifi4"),
                    default="fp32",
                    help="Newton-Schulz precision mode for DeviceOptimizer under --resident")
    from tt_bio.rfd4 import pair_precision as _PP
    ap.add_argument("--train-fidelity", choices=_PP.TRAIN_FIDELITY_CHOICES, default="hifi4",
                    help="MathFidelity for non-fp32 trunk forward and backward matmuls (keeps attn_fp32/LN/softmax at HiFi4)")
    ap.add_argument("--train-bfp8", choices=_PP.TRAIN_BFP8_CHOICES, default="none",
                    help="selective bfloat8_b weight/activation storage and TriMul BMM mode (fp32 masters/grads/opt states unchanged)")
    ap.add_argument("--trimul-bmm", choices=_PP.TRIMUL_BMM_CHOICES, default="auto",
                    help="fused C++ TriMul BMM contraction mode: auto (follows --train-bfp8), off, bf16, bfp8_hifi2, bfp8_dc_hifi2, bfp8_lofi, bfp8_hybrid")
    ap.add_argument("--ccl-num-links", type=int, default=2,
                    help="Ethernet links per axis for intra-Galaxy CCL collectives under --mesh (default: 2)")
    ap.add_argument("--ema-decay", type=float, default=0.999,
                    help="EMA decay for DeviceOptimizer under --resident (<0 disables EMA)")
    ap.add_argument("--mesh", default="",
                    help="SPMD MeshDevice data-parallel grid over Galaxy Ethernet fabric (e.g. 1x4, 2x4, 4x4, 8x4); "
                         "implies --resident")
    ap.add_argument("--full-mesh", default="8x4",
                    help="physical Galaxy mesh shape for --mesh submesh opening (default: 8x4)")
    ap.add_argument("--spmd-zero1", dest="spmd_zero1", action="store_true", default=True,
                    help="enable Axis-0 SPMD K-sharded Muon ZeRO-1 under --mesh when mesh rows > 1 (default: on)")
    ap.add_argument("--no-spmd-zero1", dest="spmd_zero1", action="store_false",
                    help="disable Axis-0 SPMD Muon ZeRO-1 under --mesh (run full 2D all-reduce + replicated Muon)")
    ap.add_argument("--spmd-trace", dest="spmd_trace", action="store_true", default=True,
                    help="enable fenced MeshTrace replay for static SPMD phases under --mesh (default: on)")
    ap.add_argument("--no-spmd-trace", dest="spmd_trace", action="store_false",
                    help="disable MeshTrace replay under --mesh (eager per-op dispatch A/B reference)")
    ap.add_argument("--spmd-dev-prep", dest="spmd_dev_prep", action="store_true", default=True,
                    help="offload candidate cond_factory/transition_c/init_repr matmuls onto MeshDevice (default: on)")
    ap.add_argument("--no-spmd-dev-prep", dest="spmd_dev_prep", action="store_false",
                    help="run candidate cond_factory/transition_c/init_repr on host CPU under --mesh")
    ap.add_argument("--prefetch-depth", type=int, default=8,
                    help="number of upcoming live SPMD steps buffered ahead in SPMDPrefetcher (default: 8)")
    ap.add_argument("--eth-dispatch", choices=("auto", "on", "off"), default="auto",
                    help="ETH dispatch cores under --mesh (auto=ETH on BH Galaxy for 12x10=120 Tensix cores)")
    ap.add_argument("--depth-override", type=int, default=0,
                    help="override per-step recycle depth to a fixed positive integer on real batches")
    ap.add_argument("--break-spmd-reduce", action="store_true",
                    help="G5 broken arm under --mesh: skip cross-rank CCL gradient reduction (must FAIL consensus/parity)")
    ap.add_argument("--consensus-every", type=int, default=0,
                    help="check bit-identical all-rank master consensus every N steps under --mesh (0 = final step only)")
    ap.add_argument("--dump-master-np", default="",
                    help="write final fp32 host master weights dict to PATH.npz for serial-sum vs SPMD parity checks")
    ap.add_argument("--serial-accum", type=int, default=1,
                    help="accumulate gradients over M consecutive batches on 1 chip or --mesh before stepping")
    ap.add_argument("--micro-bs", type=int, default=1,
                    help="number of K=1 examples packed per chip in each SPMD micro-step (default: 1)")
    ap.add_argument("--grad-checkpoint", default="auto",
                    help="per-group trunk activation checkpointing: auto (all groups when --micro-bs > 1), "
                         "on (all groups), off/0 (disabled), pair / pair:K (checkpoint first K bias groups "
                         "fully and only PairUpdate+biases in remaining groups, keeping TrunkBlocks live), "
                         "or integer K (checkpoint first K bias groups)")
    ap.add_argument("--trace-hole-mib", type=int, default=0,
                    help="SPMDMeshTracer fenced TraceScratch DRAM hole size in MiB/bank (0 = auto: "
                         "1728 for --micro-bs >= 4, 1600 otherwise)")
    ap.add_argument("--host-ring", default="",
                    help="multi-Galaxy TCP ring endpoints: 'host0:port0,host1:port1,...' (use with --host-rank)")
    ap.add_argument("--host-rank", type=int, default=-1,
                    help="this host's 0-based rank in --host-ring (0..H-1)")
    ap.add_argument("--ring-timeout", type=float, default=None,
                    help="per-chunk TCP ring I/O timeout in seconds (default: 45 with --elastic-ring, 300 otherwise)")
    ap.add_argument("--ring-bind", default="",
                    help="optional local bind address for --host-ring (e.g. 0.0.0.0:29500 or 0.0.0.0)")
    ap.add_argument("--ring-async", dest="ring_async", action="store_true", default=True,
                    help="overlap cross-host TCP ring all-reduce via AsyncRingReducer (default: on)")
    ap.add_argument("--no-ring-async", dest="ring_async", action="store_false",
                    help="run synchronous TcpRingAllReduce without background overlap (A/B reference)")
    ap.add_argument("--ring-dtype", choices=("fp32", "bf16"), default="fp32",
                    help="wire/PCIe dtype for sharded Muon cross-Galaxy ring sync (default: fp32; bf16 halves wire/PCIe volume with fp32 accumulation)")
    ap.add_argument("--ring-streams", type=int, default=16,
                    help="parallel TCP streams per hop for --host-ring (default: 16)")
    ap.add_argument("--elastic-ring", dest="elastic_ring", action="store_true", default=False,
                    help="enable zero-restart elastic cross-host ring shrink on peer drop-out or single-host NaN culprit")
    ap.add_argument("--no-elastic-ring", dest="elastic_ring", action="store_false",
                    help="disable elastic cross-host ring shrink (default)")
    ap.add_argument("--min-healthy-galaxies", type=int, default=1,
                    help="minimum surviving hosts required for --elastic-ring before aborting cleanly (default: 1)")
    ap.add_argument("--max-consecutive-nan-skips", type=int, default=3,
                    help="evict a single host reporting nan_local=True for this many consecutive steps under --elastic-ring (default: 3)")
    ap.add_argument("--elastic-ctrl-port-offset", type=int, default=100,
                    help="TCP port offset above ring port for --elastic-ring membership control listener (default: 100)")
    ap.add_argument("--elastic-handshake-timeout", type=float, default=15.0,
                    help="membership handshake timeout in seconds during --elastic-ring shrink (default: 15)")
    ap.add_argument("--elastic-probe-window", type=float, default=1.5,
                    help="peer liveness probe window in seconds during --elastic-ring shrink (default: 1.5)")
    a = ap.parse_args(argv)
    if a.ring_timeout is None:
        a.ring_timeout = 45.0 if a.elastic_ring else 300.0
    spmd_mesh_shape = None
    full_mesh_shape = None
    host_ring = None
    if a.host_ring:
        from tt_bio.train.xhost import (
            AsyncRingReducer,
            ElasticRingReducer,
            SubprocessRingReducer,
            TcpRingAllReduce,
            parse_host_ring,
        )
        ring_hosts = parse_host_ring(a.host_ring)
        if not (0 <= a.host_rank < len(ring_hosts)):
            raise SystemExit(f"--host-rank {a.host_rank} outside 0..{len(ring_hosts) - 1} for --host-ring")
        if a.elastic_ring:
            host_ring = ElasticRingReducer(
                a.host_rank,
                ring_hosts,
                timeout=a.ring_timeout,
                bind_addr=(a.ring_bind or None),
                streams=max(1, int(a.ring_streams)),
                use_subproc=bool(a.ring_async and env_flag("TT_BIO_XHOST_SUBPROC", True)),
                use_async=bool(a.ring_async),
                min_healthy_galaxies=max(1, int(a.min_healthy_galaxies)),
                max_consecutive_nan_skips=max(1, int(a.max_consecutive_nan_skips)),
                ctrl_port_offset=int(a.elastic_ctrl_port_offset),
                handshake_timeout=float(a.elastic_handshake_timeout),
                probe_window_s=float(a.elastic_probe_window),
            )
        elif a.ring_async and env_flag("TT_BIO_XHOST_SUBPROC", True):
            host_ring = SubprocessRingReducer(
                a.host_rank,
                ring_hosts,
                timeout=a.ring_timeout,
                bind_addr=(a.ring_bind or None),
                streams=max(1, int(a.ring_streams)),
            )
        else:
            _raw_ring = TcpRingAllReduce(
                a.host_rank, ring_hosts, timeout=a.ring_timeout,
                bind_addr=(a.ring_bind or None),
                streams=max(1, int(a.ring_streams)),
            )
            host_ring = AsyncRingReducer(_raw_ring) if a.ring_async else _raw_ring
    host_rank = host_ring.rank if host_ring is not None else 0
    host_world = host_ring.world if host_ring is not None else 1
    from tt_bio.train.xhost import ElasticShardTracker
    shard_tracker = ElasticShardTracker(host_rank=host_rank, host_world=host_world, start_step=0)
    if a.mesh:
        from tt_bio.train.spmd_rfd4 import parse_mesh_arg
        spmd_mesh_shape = parse_mesh_arg(a.mesh)
        full_mesh_shape = parse_mesh_arg(a.full_mesh)
        if a.dp_cards:
            raise SystemExit("--mesh cannot be combined with --dp-cards")
        if a.curve_dump:
            raise SystemExit("--mesh cannot be combined with --curve-dump")
        a.resident = True
    if a.serial_accum < 1:
        raise SystemExit("--serial-accum must be >= 1")
    if a.serial_accum > 1 and not a.resident:
        raise SystemExit("--serial-accum > 1 requires --resident")
    if a.micro_bs < 1:
        raise SystemExit("--micro-bs must be >= 1")
    _grad_ckpt = _parse_grad_checkpoint(a.grad_checkpoint)
    if a.micro_bs > 1:
        if spmd_mesh_shape is None:
            raise SystemExit("--micro-bs > 1 requires --mesh")
        if a.k != 1:
            raise SystemExit("--micro-bs > 1 requires --k 1")
    depths_seq = _load_depths(a.depths, a.depths_from)
    if a.arm == "fp32-exact":
        os.environ["TT_BIO_LEVERS"] = "none"   # Trunk builds on mode_levers(), which reads this, not lever_scope
        a.lnbw_weights = "off"   # the fused LN-backward kernel is a perf lever; the control arm verified by r4t-tape has none
        a.gate_bw = "off"        # likewise the fused gate backward (r4t-perf G1)
        a.cand_levers = "training"   # and the serving levers in the candidate pass (r4t-perf K2/K14)
        a.win_pair = "host"      # and the card pair-builder backward (r4t-perf P2)
        a.win_pre = "tape"       # exact control runs unmodified pre-final cycles
        a.win_pre_fast = "off"
        a.train_fidelity = "hifi4"
        a.train_bfp8 = "none"
        a.trimul_bmm = "off"
    if a.curve_dump and a.dp_cards:
        raise SystemExit("--curve-dump is a single-card leg: every rank would append to one CurveLog")
    if a.dp_cards and a.dp_rank < 0:
        return launch(a, argv)
    world = len(a.dp_cards.split(",")) if a.dp_cards else 1
    rank = max(a.dp_rank, 0)
    if a.curve_dump:
        from tt_bio.train.curve import CurveLog, read_dump_dir
        cdir = os.path.expanduser(a.curve_dump)
        cplan, cfiles = read_dump_dir(cdir)   # refuses a dump that is not this plan's
        if not a.curve_out:
            raise SystemExit("--curve-out is required with --curve-dump")
        a.batch = ",".join(str(f) for f in cfiles)
        a.steps = min(a.steps, len(cfiles)) if a.steps != 6 else len(cfiles)
    if a.batch and (a.data_loader or dataloader is not None):
        raise SystemExit("Pass either --batch (.npz) or --data-loader/dataloader, not both")
    if a.data_loader and dataloader is None:
        from tt_bio.train.rfd4_data import load_dataloader_factory
        dataloader = load_dataloader_factory(a.data_loader)
    live_bridge = None
    if dataloader is not None:
        from tt_bio.train.rfd4_data import RFD4BatchBridge
        live_bridge = RFD4BatchBridge(
            dataloader,
            ae_encoder=ae_encoder,
            exploration_k=a.k,
            seed=a.seed,
            sample_ae_noise=bool(a.ae_noise),
            depth_override=a.depth_override,
        )
        first_ex = live_bridge.peek_first()
        a.n = int(first_ex["padding_mask"].shape[1])
        if a.n % 32 != 0:
            raise SystemExit(f"RFD4 token length must be a multiple of 32, got {a.n} from live DataLoader")
    if a.batch:
        # A real batch fixes the token length. The trimul prewarm below fills the in-projection entry at
        # a.n; at any other width the winner uploads it inside its taped verb and those weights get no
        # gradient (a 64-token crop under the 256 default lost 56 in-projection grads).
        import numpy as _np
        lens = {int(_np.load(f)["in/padding_mask"].shape[1]) for f in a.batch.split(",")}
        if len(lens) != 1:
            raise SystemExit(f"--batch files disagree on token length: {sorted(lens)}")
        a.n = lens.pop()
    if a.pcie_meter != "off":
        import pcie_meter as PM   # perf/r4t_perf; the perf/r4t_step caller puts it on sys.path
        PM.install(sites=a.pcie_meter == "sites")
    else:
        PM = None
    mark = (lambda name: PM.phase(name)) if PM else (lambda name: None)
    import faulthandler
    import signal
    faulthandler.register(signal.SIGUSR1)   # kill -USR1 <pid> prints every thread stack to the log
    if spmd_mesh_shape is None:
        os.environ.setdefault("TT_VISIBLE_DEVICES", "0")
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    import ttnn
    from tt_bio import tenstorrent as T, autograd as ag
    from tt_bio import lnbw
    lnbw.WEIGHTS = a.lnbw_weights == "on"
    from tt_bio import gate_bw
    gate_bw.GATE_BW_FUSED = a.gate_bw == "on"
    from tt_bio.rfd4 import network as N, engine as E, trunk as TR
    from tt_bio.train.folds import Folds
    from tt_bio.train.checkpoint import Checkpointer, load_adapter
    from tt_bio.train.optim import AdamW
    from tt_bio.train.parity import GradientCoverage, zero_or_missing
    import contextlib
    from tt_bio.train import exact_fp32 as EX
    TD = ttnn.float32 if a.arm == "fp32-exact" else None
    arm = contextlib.ExitStack()
    if TD is not None:   # the trimul follows the override; contractions go exact on the host
        arm.enter_context(T.device_dtype_override(ttnn.float32))
        arm.enter_context(EX.exact_fp32())

    use_spmd_trace = bool(spmd_mesh_shape is not None and a.spmd_trace and not a.grad_dump and not a.brk)
    if spmd_mesh_shape is not None:
        from tt_bio.train.mesh_dp import mesh_world, open_galaxy_submesh
        eth_opt = None if a.eth_dispatch == "auto" else (a.eth_dispatch == "on")
        dev = arm.enter_context(
            open_galaxy_submesh(
                spmd_mesh_shape,
                full_shape=full_mesh_shape,
                eth_dispatch=eth_opt,
                trace="rfd4_spmd" if use_spmd_trace else None,
            )
        )
        world = mesh_world(dev)
        rank = 0
        card = 0
    else:
        dev = T.get_device()
        card = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])
    from tt_bio.train.provenance import open_nodes
    nodes = open_nodes()
    clk_nodes = list(nodes) if (spmd_mesh_shape is not None and nodes) else ([nodes[0]] if nodes else [card])
    clk, stop = [], threading.Event()

    def sample():
        paths = [f"/sys/class/tenstorrent/tenstorrent!{clk_node}/tt_aiclk" for clk_node in clk_nodes]
        while not stop.is_set():
            for path in paths:
                try:
                    clk.append(int(open(path).read().split()[0]))
                except Exception:
                    pass
            time.sleep(0.05)

    def used():
        v = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
        return int(v.total_bytes_allocated_per_bank) * int(v.num_banks)

    def put(t, dtype=ttnn.float32):
        return ttnn.from_torch(t.to(torch.float32).contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                               device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    if init_state is not None and init_config is not None:
        state, config = dict(init_state), dict(init_config)
    elif a.init_ckpt:
        ckpt_obj = torch.load(os.path.expanduser(a.init_ckpt), map_location="cpu", weights_only=False)
        if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj:
            state = dict(ckpt_obj["state_dict"])
            config = dict(ckpt_obj.get("config") or ckpt_obj.get("model_config") or {})
        else:
            state, config = N.load_checkpoint(os.path.expanduser(a.init_ckpt))
        if not config:
            _, config = N.load_checkpoint(E._resolve_weights(E.DEFAULT_WEIGHTS))
    else:
        state, config = N.load_checkpoint(E._resolve_weights(E.DEFAULT_WEIGHTS))
    cfg = config["nn"]
    if live_bridge is not None and live_bridge.ae_encoder is None and a.ae_backend != "none":
        from tt_bio.train.rfd4_data import FrozenAEEncoder
        eff_ae_backend = a.ae_backend
        ae_state = state
        if not any(k.startswith("ae.") for k in ae_state):
            if a.ae_ckpt:
                ae_obj = torch.load(os.path.expanduser(a.ae_ckpt), map_location="cpu", weights_only=False)
                raw_ae = ae_obj.get("state_dict", ae_obj) if isinstance(ae_obj, dict) else ae_obj
                ae_state = {
                    (k if k.startswith("ae.") else f"ae.{k}"): v for k, v in raw_ae.items()
                }
            else:
                ae_state, _ = N.load_checkpoint(E._resolve_weights(E.DEFAULT_WEIGHTS))
        live_bridge.ae_encoder = FrozenAEEncoder(ae_state, backend=eff_ae_backend)
    glue = N.FlowGlue(state, config)
    folds = Folds(state)
    card_pair = []   # r4t-perf P1 (--cand-pair card): the candidate pass builds its pair as serving does

    def pair_card():
        """This step's PairOnCard, or None. Under --resident, on_refold refreshes card_pair[0]
        after each step; otherwise build a fresh PairOnCard each step."""
        if a.cand_pair != "card":
            return None
        if a.resident and card_pair:
            return card_pair[0]
        from tt_bio.rfd4.pair import PairOnCard, PairSplit
        if card_pair:
            card_pair.pop().release()
        glue.pair_split = PairSplit(glue.pair_repr_builder)
        card_pair.append(PairOnCard(glue.pair_split, dev))
        return card_pair[0]
    _prec_policy = _PP.resolve_policy(a.train_fidelity, a.train_bfp8, a.trimul_bmm)
    _prev_prec_policy = _PP.install(_prec_policy)
    _PP.reset_stats()
    _prev_bw_fid = ag.set_matmul_bw_fidelity(_prec_policy.bwd_dx_fidelity)
    _trunk_prec_kw = dict(matmul_fidelity=_prec_policy.trunk_fidelity, bfp8_mode=_prec_policy.trunk_bfp8_mode)
    trunk = E.load_trunk(glue, state, cfg, training=True, dtype=TD, attn_fp32=a.attn_fp32 == "on", **_trunk_prec_kw)   # an unrecorded build for the lever set and dtypes; build() replaces it

    RB = {}

    # R4T_REBUILD_INLINE=1 (r4t-perf R1): a per-step rebuild skips the grad-off forward whose only job is to make
    # the lazy uploads happen under the recording. The recording stays open into the step's own forward instead,
    # and each lazy upload of a leaf-fed tensor is declared a parameter the moment it is made, before the taped
    # winner reads it. The first build and a resume build still run the forward: the unreached/orphan checks
    # after them need every weight to exist.
    inline = env_flag("R4T_REBUILD_INLINE", True)   # default ON since ca9fa7ac4: digest-identical to the lazy-forward rebuild (rb/I4.jsonl)
    pack = env_flag("R4T_DEVICE_PACK", False)   # r4t-perf R2: bfp8 weights packed on the card in the rebuild (Folds.recording device_pack)
    # The trimul in-projection is cached per chunk width on first use, and caches filled in the grad-off
    # candidate pass reach the taped winner as untracked constants (R1 first form: step-2 digest moved, every
    # linear_{a,b}_{p,g} grad dead). `train_in_proj` holds the two sources as registered device tensors and
    # cuts chunks per call, so nothing is cached. Implied by R4T_REBUILD_INLINE.
    in_proj = env_flag("R4T_TRAIN_IN_PROJ", False)   # train_in_proj rounds dW to bf16 (gcmp.txt); not implied

    def trimuls(root):
        seen, out, todo = set(), [], [root]
        while todo:
            o = todo.pop()
            if id(o) in seen:
                continue
            seen.add(id(o))
            if hasattr(o, "prewarm") and hasattr(o, "width_variants"):
                out.append(o)
            if isinstance(o, (list, tuple)):
                todo.extend(o)
            elif isinstance(o, dict):
                todo.extend(o.values())
            elif hasattr(o, "__dict__") and not isinstance(o, (torch.Tensor, ttnn.Tensor, type)):
                todo.extend(v for v in vars(o).values() if not isinstance(v, (torch.Tensor, ttnn.Tensor)))
        return out

    open_rec = []

    def walk_register():
        """Inline mode, between the grad-off candidates and the taped winner: register what the candidate pass
        cached (per-width uploads AND the device concats derived from them), as the stock rebuild's walk after
        its lazy forward does, before any taped read."""
        if open_rec:
            for _p, _o, _k, t in T.walk_device_weights(trunk):
                ag.parameter(t)

    def close_rec():
        while open_rec:
            open_rec.pop()()

    def build(lazy=True):
        """The serving trunk from the current upstream leaves, every upload recorded with its fold. Called
        again after each optimizer step: the device weights are derived, never stepped themselves."""
        nonlocal trunk
        _rb0 = time.time()
        if trunk is not None:
            for _p, _o, _k, t in T.walk_device_weights(trunk):
                ttnn.deallocate(getattr(t, "value", t))
            ag.release_pins()
            ag.forget_parameters()   # the old leaves point at freed handles; build() registers the new ones
        folds.sources.clear()
        folds.consts.clear()
        ttnn.synchronize_device(dev); _rb1 = time.time()
        close_rec()
        if lazy or not inline:
            with folds.recording(device_pack=pack) as sd:
                trunk = E.load_trunk(glue, sd, cfg, training=True, dtype=TD, attn_fp32=a.attn_fp32 == "on", **_trunk_prec_kw)
                if in_proj:
                    RB["trimuls"] = len([m.train_in_proj() for m in trimuls(trunk)])
                ttnn.synchronize_device(dev); _rb2 = time.time()
                one_example(0, False)   # lazy uploads (trimul in-projections at this chunk width), on the taped route
                ttnn.synchronize_device(dev); _rb3 = time.time()
        else:
            rec = folds.recording(device_pack=pack)
            sd = rec.__enter__()
            trunk = E.load_trunk(glue, sd, cfg, training=True, dtype=TD, attn_fp32=a.attn_fp32 == "on", **_trunk_prec_kw)
            if in_proj:
                RB["trimuls"] = len([m.train_in_proj() for m in trimuls(trunk)])
            # The trimul chunk width depends on the batch: the K-candidate pass fills its own width, and the
            # batch-1 winner would upload its in-projection INSIDE its taped verb, after the verb has resolved
            # its parents (R1 forms 1 and 3: 14 sources recorded, read, never on the tape). `prewarm` fills
            # exactly the entry `__call__` will use, so the winner width exists and is walked below.
            tmods = [m for m in trimuls(trunk) if hasattr(m, "prewarm")]
            RB["prewarmed"] = len([m.prewarm(a.n, 1) for m in tmods])
            if a.cand_levers != "serve":
                k_cand = cur["K"] if real else a.k
                if k_cand != 1:
                    [m.prewarm(a.n, k_cand) for m in tmods]
            ttnn.synchronize_device(dev); _rb2 = _rb3 = time.time()
            recorded = ttnn.from_torch

            def declare(x, *a_, **k_):
                t_ = recorded(x, *a_, **k_)
                if folds.sources.get(id(t_), (None,))[0] is t_:
                    ag.parameter(t_)
                return t_

            ttnn.from_torch = declare

            def _close():
                ttnn.from_torch = recorded
                rec.__exit__(None, None, None)

            open_rec.append(_close)
        for _p, _o, _k, t in T.walk_device_weights(trunk):
            ag.parameter(t)
        RB.update(free_s=round(_rb1 - _rb0, 4), load_s=round(_rb2 - _rb1, 4), lazy_fwd_s=round(_rb3 - _rb2, 4),
                  register_s=round(time.time() - _rb3, 4))

    levers = trunk._levers
    n, D, P, C_ = a.n, cfg["token_dim"], cfg["pair_repr_dim"], cfg["dim_cond"]
    cond_reg = conditioning
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(getattr(a, "seed", 0) or 0))
        if cond_reg is None and a.cond_spec:
            from tt_bio.train.conditioning import load_registry
            cond_reg = load_registry(a.cond_spec)
        if cond_reg is not None and len(cond_reg):
            cond_reg.resolve_dims(seq_dim=D, pair_dim=P, cond_dim=C_)
        else:
            cond_reg = None
    g = torch.Generator().manual_seed(3)
    cond = torch.randn(1, n, C_, generator=g)
    Cs = torch.randn(1, n, D, generator=g)
    numel = Cs.numel()
    seed_s = put(Cs / numel)
    masks1 = TR.trunk_masks(torch.ones(1, n), dev, dtype=trunk.dtype, residual_dtype=trunk.residual_dtype)
    masksk = TR.trunk_masks(torch.ones(a.k, n), dev, dtype=trunk.dtype, residual_dtype=trunk.residual_dtype)
    cond1 = put(cond, trunk.dtype)
    condk = put(cond.expand(a.k, -1, -1), trunk.dtype)
    zd = trunk.pair_dtype(masks1)

    def inputs(step):
        gs = torch.Generator().manual_seed(1000 + step)
        s0 = torch.randn(a.k, n, D, generator=gs)
        z0 = torch.randn(a.k, n, n, P, generator=gs) * 0.5
        return s0, z0

    def winner(s_init, z_init, conds=None, masks=None, *, prev=None):
        """The production `Trunk.__call__` at depth d: under a tape every cycle but the last runs no_grad
        (`ops.recycle_region`, upstream's `recycle_grad: last`), so only the last pass is differentiated."""
        conds = [cond1] * a.depth if conds is None else conds
        masks = masks1 if masks is None else masks
        return trunk(s_init, z_init, conds, masks, prev=prev)

    def one_example(step, taped):
        step_d = int(depths_seq[step % len(depths_seq)]) if depths_seq else (
            int(a.depth_override) if a.depth_override > 0 else a.depth
        )
        if spmd_mesh_shape is not None:
            from tt_bio.train.mesh_dp import put_sharded
            s_parts, z_parts = [], []
            for r in range(world):
                sr, zr = inputs(shard_tracker.slot(step) * world + r)
                s_parts.append(sr)
                z_parts.append(zr)
            s0_all = torch.cat(s_parts, dim=0)
            z0_all = torch.cat(z_parts, dim=0)
            with T.lever_scope(levers), ag.tape():
                with ag.no_grad():
                    sk, zk = trunk(put_sharded(s0_all, dev, dtype=ttnn.float32),
                                   put_sharded(z0_all, dev, dtype=zd),
                                   [condk] * step_d, masksk)
                for t in (sk, zk):
                    ttnn.deallocate(t.value if isinstance(t, ag.Tensor) else t)
                s_win = torch.cat([sr[0:1] for sr in s_parts], dim=0)
                z_win = torch.cat([zr[0:1] for zr in z_parts], dim=0)
                s_init = put_sharded(s_win, dev, dtype=ttnn.float32)
                z_init = put_sharded(z_win, dev, dtype=zd)
                if not taped:
                    with ag.no_grad():
                        return winner(s_init, z_init, [cond1] * step_d)
                return winner(s_init, z_init, [cond1] * step_d)
        s0, z0 = inputs(step)
        # Everything runs inside one tape so the walked (taped) weights meet taped verbs everywhere; the
        # k candidates are the sampler's batched inference call and stay grad-off.
        with T.lever_scope(levers), ag.tape():
            with ag.no_grad():
                sk, zk = trunk(put(s0), put(z0, zd), [condk] * step_d, masksk)
            win = 0   # the objective picks the winner from the heads' loss; heads are not bridged yet (see doc)
            for t in (sk, zk):
                ttnn.deallocate(t.value if isinstance(t, ag.Tensor) else t)
            s_init, z_init = put(s0[win:win + 1]), put(z0[win:win + 1], zd)
            if not taped:
                with ag.no_grad():
                    return winner(s_init, z_init, [cond1] * step_d)
            return winner(s_init, z_init, [cond1] * step_d)

    opt = None
    real = None
    batches = []
    if a.batch or live_bridge is not None:
        import numpy as np
        from tt_bio.train.rfd4_data import load_batch
        from tt_bio.train import rfd4_objective as RO
        loss_weights = {**RO.WEIGHTS, "signed_volume": float(a.signed_volume_weight)}
        from tt_bio.train.bridge import Bridge, host_params
        if a.batch:
            batches = [(os.path.basename(f),) + load_batch(f) for f in a.batch.split(",")]
        cur = {}

        def use(step, *, depth_step=None):
            ds = step if depth_step is None else depth_step
            if live_bridge is not None:
                nm, b, m, _rec, rl = live_bridge.next_example(step=ds, example_idx=step)
            else:
                nm, b, m, _rec, rl = batches[step if a.curve_dump else step % len(batches)]
            if depths_seq:
                d_use = int(depths_seq[ds % len(depths_seq)])
            elif a.depth_override > 0:
                d_use = int(a.depth_override)
            elif host_world > 1 and not a.curve_dump:
                d_use = max(1, int(batches[(ds * world * host_world) % len(batches)][2]["depth"]))
            else:
                d_use = max(1, int(m["depth"]))
            cur.update(name=nm, bt=b, meta=m, ref=rl, K=int(b["padding_mask"].shape[0]), depth=d_use)
        if live_bridge is not None:
            cur.update(name="init", bt=None, meta={"depth": live_bridge.recycle_depth(0), "winners": np.array([-1])},
                       ref={}, K=live_bridge.exploration_k, depth=live_bridge.recycle_depth(0))
        else:
            use(0)
        glue.requires_grad_(True)

        def take(d, i):
            if isinstance(d, dict):
                return {k: take(v, i) for k, v in d.items()}
            return d[i:i + 1] if torch.is_tensor(d) and d.dim() and d.shape[0] == cur["K"] else d

        def npy(d):
            return {k: npy(v) for k, v in d.items()} if isinstance(d, dict) else (
                d.detach().numpy() if torch.is_tensor(d) else d)

        def conds_for(b, depth_val=None):
            depth = cur["depth"] if depth_val is None else int(depth_val)
            cs = [glue.conditioning(b, None)]
            for cyc in range(1, depth):
                cs.append(glue.conditioning(b, depth - cyc - 1) if glue.condition_on_recycle_remaining else cs[0])
            return cs

        def flat(o):
            v = lambda m: next(iter(o[m].values()))
            out = {"v_bb_ca": v("bb_ca"), "v_local_latents": v("local_latents")}
            if "sequence" in o:
                out["sequence_logits"] = o["sequence"]["logits"]
            if "insertion" in o:
                out["insertion_logits"] = o["insertion"]["logits"]
            return out

        def tmask(b):
            if a.arm != "fp32-exact":
                return _device_trunk_masks(b["padding_mask"].float(), dev, dtype=trunk.dtype, residual_dtype=trunk.residual_dtype)
            return TR.trunk_masks(b["padding_mask"].float(), dev, dtype=trunk.dtype, residual_dtype=trunk.residual_dtype)

        @contextlib.contextmanager
        def cand_scope():
            """--cand-levers serving: the candidate pass adds the run-time levers training drops; pair_bf16z also
            carries the pair stream in bf16, a dtype the trunk and its pair updates read from attributes.
            --cand-levers serve (r4t-perf K14): also swaps `trunk._levers` (so `Trunk.__call__`'s `@under_lever_scope`
            does not overwrite the candidate lever set) and runs outside `ag.tape()` under `ag.suspended()`, unlocking
            the shipped serving fused kernels (`trimul_t1`, `pair_tail_cm`, `pair_relu`, `outer_residual`,
            `rms_pair_bias`, `rne_add`) on the grad-off candidate pass.
            --cand-levers serve_train: runs outside `ag.tape()` under `ag.suspended()` with `levers` (fp32 pair stream)."""
            if a.cand_levers in ("training", "serve_train"):
                yield
                return
            from tt_bio import ops as _ops
            nogi = _ops.NOGRAD_IS_INFERENCE
            _ops.NOGRAD_IS_INFERENCE = a.cand_levers == "inference" or nogi
            mods = [trunk] + list(trunk.pair_updates.values())
            saved = [(m, m.pair_residual_dtype if m is trunk else m.residual_dtype) for m in mods]
            saved_levers = trunk._levers
            cand_levs = levers | {"pair_bf16z", "dit_sigf32", "tok_recycle_mm"}
            trunk.pair_residual_dtype = ttnn.bfloat16
            for m in mods[1:]:
                m.residual_dtype = ttnn.bfloat16
            if a.cand_levers == "serve":
                trunk._levers = cand_levs
            try:
                if a.win_pre_fast != "off" and a.cand_levers == "serve":
                    with TR.untaped_fast_scope(trunk, fidelity=a.win_pre_fast):
                        yield
                else:
                    with T.lever_scope(cand_levs):
                        yield
            finally:
                trunk._levers = saved_levers
                for m, d in saved:
                    setattr(m, "pair_residual_dtype" if m is trunk else "residual_dtype", d)
                _ops.NOGRAD_IS_INFERENCE = nogi

        def _slice_win(t, win):
            sh = [int(d) for d in t.shape]
            if sh[0] == 1 and win == 0:
                return ttnn.clone(t)
            return ttnn.slice(t, [win] + [0] * (len(sh) - 1), [win + 1] + sh[1:])

        def real_example(taped):
            """Upstream's step on the dumped batch: k candidates grad-off through glue + trunk + heads, the
            winner by our own exploration loss, then the winner re-run with grad (host glue, taped trunk)."""
            bt, K = cur["bt"], cur["K"]
            mk = tmask(bt)
            use_res_pair = (res_pair is not None)
            use_dev_glue = (a.resident and a.arm != "fp32-exact" and opt is not None)
            pc = None if use_res_pair else pair_card()
            pair_cache = None
            phase = {}
            want_penult = a.win_pre == "reuse" and cur["depth"] > 1
            s0 = None
            z0 = None
            ck = None
            s0_in = None
            ck_in = None
            with torch.no_grad():
                if use_dev_glue:
                    ck_in = _device_cand_conds(glue, bt, cur["depth"], opt.master, mk, dev, trunk.dtype)
                    if use_res_pair:
                        enc_p = res_pair.encode_step(bt)
                        s0_in = _device_cand_init_repr(glue, bt, opt.master, mk, dev)
                    else:
                        s0, z0 = glue.initial_states(bt, pair_constant=glue.pair_split.constant(bt) if pc else None)
                else:
                    ck = conds_for(bt)
                    if use_res_pair:
                        enc_p = res_pair.encode_step(bt)
                        s0 = glue.init_repr_factory(bt) * bt["padding_mask"][..., None]
                    else:
                        s0, z0 = glue.initial_states(bt, pair_constant=glue.pair_split.constant(bt) if pc else None)
            win = None
            penult_k = (None, None)
            cand_outside = a.cand_levers in ("serve", "serve_train")
            if cond_reg is not None:
                with torch.no_grad():
                    if s0 is not None:
                        s0 = cond_reg.apply_sequence(s0, bt, mask=bt["padding_mask"])
                    elif s0_in is not None and cond_reg.has_target("seq"):
                        ds0 = cond_reg.delta_sequence(bt, seq_len=int(bt["padding_mask"].shape[1]), mask=bt["padding_mask"])
                        ds0_dev = put(ds0, s0_in.dtype)
                        s0_in_new = ttnn.add(s0_in, ds0_dev)
                        ttnn.deallocate(ds0_dev); ttnn.deallocate(s0_in)
                        s0_in = s0_in_new
                    if ck is not None:
                        ck = [cond_reg.apply_cond(c, bt, mask=bt["padding_mask"]) for c in ck]
                    elif ck_in is not None and cond_reg.has_target("cond"):
                        dc0 = cond_reg.delta_cond(bt, seq_len=int(bt["padding_mask"].shape[1]), mask=bt["padding_mask"])
                        dc0_dev = put(dc0, trunk.dtype)
                        _added_c: dict[int, object] = {}
                        ck_in_new = []
                        for _c in ck_in:
                            cid = id(_c)
                            if cid not in _added_c:
                                _added_c[cid] = ttnn.add(_c, dc0_dev)
                            ck_in_new.append(_added_c[cid])
                        _dealloc_unique(ck_in)
                        ttnn.deallocate(dc0_dev)
                        ck_in = ck_in_new
                    if z0 is not None and not pc and cond_reg.has_target("pair"):
                        z0 = cond_reg.apply_pair(z0, bt, mask=bt["padding_mask"])
            if s0_in is None:
                s0_in = put(s0)
            if ck_in is None:
                ck_in = [put(c, trunk.dtype) for c in ck]
            if cand_outside:
                if a.phase_timing:
                    ttnn.synchronize_device(dev)
                    _tc0 = time.time()
                with ag.suspended(), cand_scope():
                    if use_res_pair:
                        zk0, pair_cache = res_pair.candidates(enc_p, trunk.pair_dtype(mk))
                    else:
                        zk0 = pc(z0, 0) if pc else put(z0, trunk.pair_dtype(mk))
                    if cond_reg is not None and (use_res_pair or pc) and cond_reg.has_target("pair"):
                        with torch.no_grad():
                            dz0 = cond_reg.delta_pair(bt, mask=bt["padding_mask"])
                        dz0_dev = put(dz0, zk0.dtype)
                        zk0_new = ttnn.add(zk0, dz0_dev)
                        ttnn.deallocate(dz0_dev); ttnn.deallocate(zk0)
                        zk0 = zk0_new
                    if want_penult:
                        sk, zk, penult_k = trunk(s0_in, zk0, ck_in, mk, return_penultimate=True)
                    else:
                        sk, zk = trunk(s0_in, zk0, ck_in, mk)
                    if a.resident:
                        from tt_bio.train.rfd4_heads import device_candidate_scores
                        win = device_candidate_scores(glue, sk, bt, K, weights=loss_weights)
                    else:
                        sh = ttnn.to_torch(sk).float().reshape(s0.shape)
                for t in (sk, zk):
                    ttnn.deallocate(t)
                if a.phase_timing:
                    ttnn.synchronize_device(dev)
                    phase["cand_trunk_s"] = round(time.time() - _tc0, 5)
            else:
                if a.phase_timing:
                    ttnn.synchronize_device(dev)
                    _tc0 = time.time()
                with T.lever_scope(levers), ag.tape(), ag.no_grad(), cand_scope():
                    if use_res_pair:
                        zk0, pair_cache = res_pair.candidates(enc_p, trunk.pair_dtype(mk))
                    else:
                        zk0 = pc(z0, 0) if pc else put(z0, trunk.pair_dtype(mk))
                    if want_penult:
                        sk, zk, penult_k = trunk(s0_in, zk0, ck_in, mk, return_penultimate=True)
                    else:
                        sk, zk = trunk(s0_in, zk0, ck_in, mk)
                    if a.resident:
                        from tt_bio.train.rfd4_heads import device_candidate_scores
                        win = device_candidate_scores(glue, getattr(sk, "value", sk), bt, K, weights=loss_weights)
                    else:
                        sh = ttnn.to_torch(getattr(sk, "value", sk)).float().reshape(s0.shape)
                    for t in (sk, zk):
                        ttnn.deallocate(getattr(t, "value", t))
                penult_k = tuple(getattr(t, "value", t) if t is not None else None for t in penult_k)
                if a.phase_timing:
                    ttnn.synchronize_device(dev)
                    phase["cand_trunk_s"] = round(time.time() - _tc0, 5)
            _dealloc_unique([s0_in, *mk])
            keep_ck_for_pre = bool(taped and use_dev_glue and a.win_pre == "suspend" and cur["depth"] > 1)
            if not keep_ck_for_pre:
                _dealloc_unique(ck_in)
                ck_in = None
            if win is None:
                with torch.no_grad():
                    ok = {k: v.double().numpy() for k, v in flat(glue.heads(sh, bt)).items()}
                _t, bd, _s = RO.rfd4_loss({**npy(bt), "exploration_k": K}, ok, loss_weights)
                win = int(bd["winners"][0])
            bw = take(bt, win)
            br = Bridge(dev, trunk.dtype)
            m1 = tmask(bw)
            if not taped:
                for t in penult_k:
                    if t is not None:
                        ttnn.deallocate(t)
                if pair_cache is not None:
                    pair_cache.release()
                if ck_in is not None:
                    _dealloc_unique(ck_in)
                with T.lever_scope(levers), ag.tape(), torch.no_grad(), ag.no_grad():
                    walk_register()
                    s_i, z_i = glue.initial_states(bw)
                    return winner(put(s_i), put(z_i, trunk.pair_dtype(m1)),
                                  [put(c, trunk.dtype) for c in conds_for(bw)], m1)
            # When pre-final cycles are reused or run grad-off via ck_in, only the final taped cycle
            # needs host autograd conditioning (earlier cycles were detached and carried zero grad).
            if keep_ck_for_pre or (want_penult and penult_k[0] is not None):
                last_rem = 0 if (cur["depth"] > 1 and glue.condition_on_recycle_remaining) else None
                cs = [glue.conditioning(bw, last_rem)]
            else:
                cs = conds_for(bw)
            use_card_pair = bool(pc and a.win_pair == "card")
            z_in_pre = None
            if use_res_pair:
                s_i = glue.init_repr_factory(bw) * bw["padding_mask"][..., None]
                gamma_w, beta_w = res_pair.modulation(bw)
                with T.lever_scope(levers):
                    win_pair_dt = trunk.pair_dtype(m1)
                z_in_pre = res_pair.winner_taped(pair_cache, win, gamma_w, beta_w, br, win_pair_dt)
                z_i = None
                zw = None
            elif use_card_pair:
                from tt_bio.rfd4.pair import PairInputs
                from tt_bio.train.rfd4_pair import pair_taped
                s_i = glue.init_repr_factory(bw) * bw["padding_mask"][..., None]
                gamma, beta = glue.pair_split.modulation(bw)
                zw = PairInputs(z0.constant, z0.bins[win:win + 1], z0.scale[win:win + 1], gamma, beta)
                z_i = None
            else:
                s_i, z_i = glue.initial_states(bw)
                zw = None
            dz_win = None
            if cond_reg is not None:
                s_i = cond_reg.apply_sequence(s_i, bw, mask=bw["padding_mask"])
                cs = [cond_reg.apply_cond(c, bw, mask=bw["padding_mask"]) for c in cs]
                if cond_reg.has_target("pair"):
                    dz_win = cond_reg.delta_pair(bw, mask=bw["padding_mask"])
                    if z_i is not None:
                        z_i = z_i + dz_win.to(dtype=z_i.dtype, device=z_i.device)
            prev = None
            keep = ()
            if a.phase_timing:
                ttnn.synchronize_device(dev)
                _tw0 = time.time()
            if want_penult and penult_k[0] is not None:
                s_prev = _slice_win(penult_k[0], win)
                z_prev = _slice_win(penult_k[1], win)
                ttnn.deallocate(penult_k[0])
                ttnn.deallocate(penult_k[1])
                if a.break_win_pre:
                    bad = ttnn.multiply(s_prev, -1.0)
                    ttnn.deallocate(s_prev)
                    s_prev = bad
                prev = (s_prev, z_prev)
                keep = prev
            elif a.win_pre == "suspend" and cur["depth"] > 1:
                with ag.suspended(), cand_scope():
                    sp_in = put(s_i.detach())
                    if use_res_pair:
                        want_dt = trunk.pair_dtype(m1)
                        zp_in = z_in_pre.value if z_in_pre.value.dtype == want_dt else ttnn.typecast(z_in_pre.value, want_dt)
                        zp_owned = (zp_in is not z_in_pre.value)
                    elif use_card_pair:
                        zw_ng = PairInputs(z0.constant, z0.bins[win:win + 1], z0.scale[win:win + 1],
                                           gamma.detach(), beta.detach())
                        zp_in = pc(zw_ng, 0)
                        zp_owned = True
                    else:
                        zp_in = put(z_i.detach(), trunk.pair_dtype(m1))
                        zp_owned = True
                    if keep_ck_for_pre and ck_in is not None:
                        cp_in = [_slice_win(c, win) for c in ck_in[:-1]]
                        _keep_ids = {id(t) for t in cp_in}
                        _dealloc_unique([t for t in ck_in if id(t) not in _keep_ids])
                        ck_in = None
                    else:
                        cp_in = [put(c.detach(), trunk.dtype) for c in cs[:-1]]
                    s_prev, z_prev = trunk(sp_in, zp_in, cp_in, m1)
                    _dealloc_unique([sp_in, *cp_in])
                    if zp_owned:
                        ttnn.deallocate(zp_in)
                if a.break_win_pre:
                    bad = ttnn.multiply(s_prev, -1.0)
                    ttnn.deallocate(s_prev)
                    s_prev = bad
                prev = (s_prev, z_prev)
                keep = prev
            if ck_in is not None:
                _dealloc_unique(ck_in)
                ck_in = None
            with T.lever_scope(levers), ag.tape():
                walk_register()
                if use_res_pair:
                    z_in = z_in_pre
                    if dz_win is not None:
                        z_in = ag.add(z_in, br.up(dz_win, z_in.value.dtype))
                elif use_card_pair:
                    z_in = pair_taped(pc, zw, br, bw, trunk.pair_dtype(m1))
                    if dz_win is not None:
                        z_in = ag.add(z_in, br.up(dz_win, z_in.value.dtype))
                else:
                    z_in = br.up(z_i, trunk.pair_dtype(m1))
                c_arg = [br.up(cs[-1])] if prev is not None else [br.up(c) for c in cs]
                s, z = winner(br.up(s_i, ttnn.float32), z_in, c_arg, m1, prev=prev)
            if a.phase_timing:
                ttnn.synchronize_device(dev)
                phase["win_trunk_s"] = round(time.time() - _tw0, 5)
            return s, z, dict(br=br, bw=bw, win=win, shape=s_i.shape, keep=(*keep, *m1), phase=phase)

        def real_loss(s, ctx):
            """rfd4_loss on our heads; under --resident runs DeviceHeads + on-card insertion loss."""
            br, bw = ctx["br"], ctx["bw"]
            if a.resident:
                from tt_bio.train.rfd4_heads import device_winner_loss
                out = device_winner_loss(
                    glue, s if isinstance(s, ag.Tensor) else ag.Tensor(s, requires_grad=True),
                    bw, bridge=br, ref_terms=cur["ref"], win_idx=ctx["win"],
                    weights=loss_weights,
                )
                _dealloc_unique(ctx.get("keep", ()))
                return out
            sh = br.down(s if isinstance(s, ag.Tensor) else ag.Tensor(s, requires_grad=True)).reshape(ctx["shape"])
            o = flat(glue.heads(sh, bw))
            total, bd, seeds = RO.rfd4_loss({**npy(bw), "exploration_k": 1},
                                            {k: v.detach().double().numpy() for k, v in o.items()}, loss_weights)
            sur = sum((o[k] * torch.from_numpy(np.asarray(g)).to(o[k].dtype)).sum() for k, g in seeds.items())
            if a.phase_timing:
                _orig_bwd = ag.backward
                _tape_t = [0.0]

                def _timed_bwd(*ba, **bk):
                    ttnn.synchronize_device(dev)
                    _t0 = time.time()
                    try:
                        return _orig_bwd(*ba, **bk)
                    finally:
                        ttnn.synchronize_device(dev)
                        _tape_t[0] += time.time() - _t0

                ag.backward = _timed_bwd
                try:
                    br.backward(sur)
                finally:
                    ag.backward = _orig_bwd
                tb = round(_tape_t[0], 5)
                ctx["phase"]["tape_bwd_s"] = tb
                ctx["phase"]["win_plus_bwd_s"] = round(ctx["phase"].get("win_trunk_s", 0.0) + tb, 5)
            else:
                br.backward(sur)
            _dealloc_unique(ctx.get("keep", ()))
            terms = {k: v.get("value") for k, v in bd.items() if isinstance(v, dict)}
            ref = {k: float(cur["ref"][k][ctx["win"]]) for k in terms if k in cur["ref"]
                   and ctx["win"] < len(cur["ref"][k])}
            return total, terms, ref

        _spmd_pool = None

        def _get_spmd_pool():
            nonlocal _spmd_pool
            if _spmd_pool is None:
                from concurrent.futures import ThreadPoolExecutor
                _spmd_pool = ThreadPoolExecutor(max_workers=min(32, max(1, world)))
            return _spmd_pool

        def _trunk_masks_spmd(mask_2d: torch.Tensor):
            """Build exact sharded trunk masks on card from one [world*B, 1, n] upload (~0.5 ms)."""
            from tt_bio.train.device_optim import _safe_dealloc
            from tt_bio.train.mesh_dp import put_sharded
            m = mask_2d.to(torch.float32)
            if TR.ELIDE_FULL_MASKS and bool((m == 1).all()):
                return None, None, None, None, None, None
            b_local = int(m.shape[0]) // world
            n_tok = int(m.shape[1])
            dt = trunk.dtype
            # Single tiny [world*B, 1, n] upload (n % 32 == 0 -> card-tilized in parallel);
            # avoids serial host CPU tilizing of [world*B, n, 1, 1] (~99 ms/step on 8x4).
            tok_row = put_sharded(m[:, None, :], dev, dtype=dt, layout=ttnn.TILE_LAYOUT,
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG)
            tok = ttnn.transpose(tok_row, -2, -1)
            pair_3d = ttnn.multiply(tok, tok_row)
            ttnn.deallocate(tok_row)
            pair_c = ttnn.unsqueeze(pair_3d, -1)
            one_minus = ttnn.rsub(pair_3d, 1.0)
            neg = ttnn.multiply(one_minus, TR.NEG_INF)
            ttnn.deallocate(one_minus)
            attn = ttnn.reshape(neg, (b_local, 1, n_tok, n_tok))
            _safe_dealloc(neg, keep=attn)
            res = trunk.residual_dtype or dt
            if res == dt:
                res_tok, res_pair_c = tok, pair_c
            else:
                res_tok, res_pair_c = ttnn.typecast(tok, res), ttnn.typecast(pair_c, res)
            if bool(m.all()):
                _safe_dealloc(pair_3d, keep=pair_c)
                pair_3d = None
            return tok, attn, pair_3d, pair_c, res_tok, res_pair_c

        def real_example_spmd(step, *, depth_step=None, total_micro_steps=None):
            """SPMD data-parallel real step across all ``world`` chips of a MeshDevice."""
            d_step = step if depth_step is None else int(depth_step)
            n_total_micro = a.steps if total_micro_steps is None else int(total_micro_steps)
            from tt_bio.train.mesh_dp import (
                MeshBridge, can_project_pair_on_device, can_project_target_on_device,
                project_linear_conditioning_spmd, project_pair_conditioning_spmd,
                put_sharded, select_per_rank_candidate, stack_batches,
            )
            from tt_bio.train.rfd4_heads import device_candidate_scores_spmd
            from tt_bio.train.spmd_rfd4 import WINNER_SMALL_KEYS, gather_winner_batches, select_rank_batches
            from tt_bio.train.spmd_trace import can_offload_cond_init, cand_conds_and_s0_device

            if res_pair is None:
                raise RuntimeError("--mesh real-batch path requires ResidentPairBuilder (--cand-pair card --win-pair card)")
            use_dev_prep = bool(a.spmd_dev_prep and can_offload_cond_init(glue))
            use_dev_win = bool(dev_win_glue is not None)
            cond_only_keys = None
            if cond_reg is not None and all(ch.spec.extractor is None for ch in cond_reg._channels.values()):
                cond_only_keys = frozenset({"padding_mask", *cond_reg.names})
            _ae_encode_s = 0.0
            mbs = int(a.micro_bs)
            if live_bridge is not None:
                use_dev_ae = bool(
                    live_bridge.ae_encoder is not None
                    and getattr(live_bridge.ae_encoder, "backend", None) == "device"
                )

                can_bg_raw = (spmd_prefetcher is not None and use_dev_ae)
                use_partial_bg = bool(
                    can_bg_raw and a.k == 1 and env_flag("TT_BIO_PARTIAL_BG", True)
                )
                _raw_lock = getattr(live_bridge, "_raw_lock", None)
                if _raw_lock is None:
                    import threading
                    _raw_lock = threading.Lock()
                    live_bridge._raw_lock = _raw_lock

                def _fetch_raws_step(s_idx: int):
                    opt_step = s_idx // a.serial_accum
                    n_ex_step = world * mbs
                    _slot = shard_tracker.slot(s_idx)
                    with _raw_lock:
                        return [
                            live_bridge.next_raw(
                                step=opt_step, example_idx=_slot * n_ex_step + idx
                            )
                            for idx in range(n_ex_step)
                        ]

                def _prep_live_step_cpu(s_idx: int):
                    _t0 = time.time()
                    raws = _fetch_raws_step(s_idx)
                    _t1 = time.time()
                    if not use_partial_bg:
                        return live_bridge.prepare_many(raws)
                    prepped = live_bridge.prepare_many(raws, partial_corrupt=True)
                    _t2 = time.time()
                    raw_items = [e["result"] for e in prepped["entries"]]
                    st_all = None
                    if mbs > 1:
                        r_bts_g, st_all = _single_pass_stack_rank_batches(
                            [it[1] for it in raw_items], world, mbs,
                        )
                        r_items = [
                            (raw_items[r * mbs][0], r_bts_g[r], raw_items[r * mbs][2],
                             raw_items[r * mbs][3], raw_items[r * mbs][4])
                            for r in range(world)
                        ]
                    else:
                        r_items = raw_items
                    r_bts = [it[1] for it in r_items]
                    _t3 = time.time()
                    pref_bg = spmd_prefetcher._compute(
                        s_idx, r_bts, skip_cand_meta=(a.k == 1), use_inner=False, stacked_all=st_all,
                    )
                    _t4 = time.time()
                    prepped["_bg_timings"] = (_t1 - _t0, _t2 - _t1, _t3 - _t2, _t4 - _t3)
                    return prepped, r_items, r_bts, pref_bg

                def _fetch_live_step(s_idx: int, pool=None, *, return_stacked: bool = False):
                    raws = _fetch_raws_step(s_idx)
                    n_ex_step = len(raws)
                    if pool is not None and n_ex_step > 1:
                        adapted = list(
                            pool.map(
                                lambda item: live_bridge.adapt_batch(
                                    item[1], step=item[2], example_idx=item[3], name=item[0],
                                ),
                                raws,
                            )
                        )
                    else:
                        adapted = [
                            live_bridge.adapt_batch(
                                raw, step=c_step, example_idx=c_idx, name=ex_name,
                            )
                            for ex_name, raw, c_step, c_idx in raws
                        ]
                    if mbs == 1:
                        return (adapted, None) if return_stacked else adapted
                    r_bts_g, st_all = _single_pass_stack_rank_batches(
                        [it[1] for it in adapted], world, mbs,
                    )
                    items = [
                        (adapted[r * mbs][0], r_bts_g[r], adapted[r * mbs][2], adapted[r * mbs][3], adapted[r * mbs][4])
                        for r in range(world)
                    ]
                    return (items, st_all) if return_stacked else items

                can_bg_live = (spmd_prefetcher is not None and not use_dev_ae)
                _tpf0 = time.time()
                _pf_get_raw_s = 0.0
                _pf_finish_s = 0.0
                _pf_patch_s = 0.0
                _pf_patched = 0
                _live_mask_cand = None
                _used_live_proc = False
                prepped_step = None
                if live_proc_pf is not None and use_dev_prep and use_dev_win and a.k == 1:
                    _used_live_proc = True
                    def _pre_encode_ae_only(target_step: int):
                        _t_gr0 = time.time()
                        _pref, _st_bw, _mask_c, _imeta, _K, _prepped = live_proc_pf.get(target_step)
                        _gr_s = time.time() - _t_gr0
                        _dlp = max(1, int(getattr(live_proc_pf, "prefetch_depth", 2)))
                        for _sn in range(target_step + 1, min(target_step + 1 + _dlp, n_total_micro)):
                            live_proc_pf.submit(_sn)
                        _z_all = None
                        _ae_s = 0.0
                        if use_dev_ae and use_partial_bg and _prepped is not None:
                            _z_all, _ae_s = live_bridge.encode_device_ae_only(_prepped)
                        return (_pref, _st_bw, _mask_c, _imeta, _K, _prepped, _z_all, _ae_s, _gr_s)

                    def _finish_live_cpu(target_step: int, fetched):
                        _pref, _st_bw, _mask_c, _imeta, _K, _prepped, _z_all, _ae_s, _gr_s = fetched
                        _rbts = [
                            _slice_stacked_dict(_st_bw, r * _K, (r + 1) * _K, world * _K)
                            for r in range(world)
                        ]
                        _ritems = [
                            (m[0], _rbts[r], m[1], m[2], m[3])
                            for r, m in enumerate(_imeta)
                        ]
                        _fn_s = 0.0
                        _pt_s = 0.0
                        _ptd = 0
                        if use_dev_ae and use_partial_bg and _prepped is not None:
                            _t_fn0 = time.time()
                            _xt_ll, _ae_s = live_bridge.finish_many_inplace(
                                _prepped, _rbts, world=world, mbs=mbs,
                                pre_z_all=_z_all, pre_ae_encode_s=_ae_s,
                            )
                            _fn_s = time.time() - _t_fn0
                            _t_pt0 = time.time()
                            if (
                                _pref is not None
                                and _xt_ll is not None
                                and spmd_prefetcher.factory_split.ir.can_patch_local_latents()
                            ):
                                spmd_prefetcher.factory_split.ir.patch_local_latents_into(
                                    _pref.ir_static, _xt_ll, _mask_c,
                                )
                                _ptd = 1
                            elif spmd_prefetcher is not None:
                                _pref = spmd_prefetcher._compute(target_step, _rbts)
                            _pt_s = time.time() - _t_pt0
                        return (_pref, _st_bw, _mask_c, _imeta, _K, _rbts, _ritems, _prepped, _gr_s, _fn_s, _pt_s, _ptd, _ae_s)

                    _pre_encode_live_fn[0] = _pre_encode_ae_only
                    if _pre_encoded_live[0] is not None and _pre_encoded_live[0][0] == step:
                        _fetched = _pre_encoded_live[0][1]
                        _pre_encoded_live[0] = None
                    else:
                        _fetched = _pre_encode_ae_only(step)
                    (pref, _live_stacked_bw, _live_mask_cand, _live_item_meta, K,
                     rank_bts, rank_items, prepped_step, _pf_get_raw_s, _pf_finish_s, _pf_patch_s,
                     _pf_patched, _ae_encode_s) = _finish_live_cpu(step, _fetched)
                elif use_dev_ae:
                    if use_partial_bg:
                        def _pre_encode_ae_only_bg(target_step: int):
                            _t_gr0 = time.time()
                            _pstep, _ritems, _rbts, _pref = spmd_prefetcher.get_raw(
                                target_step, lambda s_idx=target_step: _prep_live_step_cpu(s_idx),
                            )
                            _gr_s = time.time() - _t_gr0
                            _z_all, _ae_s = live_bridge.encode_device_ae_only(_pstep)
                            return (_pstep, _ritems, _rbts, _pref, _gr_s, _z_all, _ae_s)

                        _pre_encode_live_fn[0] = _pre_encode_ae_only_bg
                        if _pre_encoded_live[0] is not None and _pre_encoded_live[0][0] == step:
                            prepped_step, rank_items, rank_bts, pref, _pf_get_raw_s, _z_all_bg, _ae_s_bg = _pre_encoded_live[0][1]
                            _pre_encoded_live[0] = None
                        else:
                            prepped_step, rank_items, rank_bts, pref, _pf_get_raw_s, _z_all_bg, _ae_s_bg = _pre_encode_ae_only_bg(step)
                        _t_fn = time.time()
                        xt_ll_all, _ae_encode_s = live_bridge.finish_many_inplace(
                            prepped_step, rank_bts, world=world, mbs=mbs,
                            pre_z_all=_z_all_bg, pre_ae_encode_s=_ae_s_bg,
                        )
                        _pf_finish_s = time.time() - _t_fn
                        _t_pt = time.time()
                        if (
                            pref is not None
                            and xt_ll_all is not None
                            and spmd_prefetcher.factory_split.ir.can_patch_local_latents()
                        ):
                            _m_all = torch.cat([b["padding_mask"] for b in rank_bts], dim=0)
                            spmd_prefetcher.factory_split.ir.patch_local_latents_into(
                                pref.ir_static, xt_ll_all, _m_all,
                            )
                            _pf_patched = 1
                        elif spmd_prefetcher is not None:
                            pref = spmd_prefetcher._compute(step, rank_bts)
                        _pf_patch_s = time.time() - _t_pt
                    else:
                        if can_bg_raw:
                            prepped_step = spmd_prefetcher.get_raw(
                                step, lambda s_idx=step: _prep_live_step_cpu(s_idx),
                            )
                        else:
                            prepped_step = _prep_live_step_cpu(step)
                        rank_items, _ae_encode_s = live_bridge.finish_many(prepped_step)
                        if mbs > 1:
                            r_bts_g, _ = _single_pass_stack_rank_batches(
                                [it[1] for it in rank_items], world, mbs,
                            )
                            rank_items = [
                                (rank_items[r * mbs][0], r_bts_g[r], rank_items[r * mbs][2],
                                 rank_items[r * mbs][3], rank_items[r * mbs][4])
                                for r in range(world)
                            ]
                        rank_bts = [it[1] for it in rank_items]
                        pref = spmd_prefetcher._compute(step, rank_bts) if spmd_prefetcher is not None else None
                elif can_bg_live:
                    rank_items, pref = spmd_prefetcher.get_live(
                        step,
                        lambda pool, s_idx=step: _fetch_live_step(s_idx, pool=pool, return_stacked=True),
                        raws_fn=lambda s_idx=step: _fetch_raws_step(s_idx),
                        world=world,
                        mbs=mbs,
                        skip_cand_meta=(a.k == 1),
                    )
                    rank_bts = [it[1] for it in rank_items]
                else:
                    rank_items = _fetch_live_step(step)
                    rank_bts = [it[1] for it in rank_items]
                    pref = None
                _prefetch_wait_s = round(time.time() - _tpf0, 5)
                cond_ext_cand = pref.cond_extracted if pref is not None else None
                cond_ext_dedup = (pref.cond_extracted_dedup or {}) if pref is not None else {}
                if use_dev_prep and (cond_reg is None or cond_ext_cand is not None):
                    stacked_bt = None
                elif use_dev_prep and cond_only_keys is not None:
                    stacked_bt = stack_batches(rank_bts, keys=cond_only_keys)
                else:
                    stacked_bt = stack_batches(rank_bts)
                _prefetch_submitted = [_used_live_proc]

                def _submit_next_prefetch():
                    if not _prefetch_submitted[0] and spmd_prefetcher is not None:
                        _prefetch_submitted[0] = True
                        depth = max(1, int(getattr(spmd_prefetcher, "prefetch_depth", 1)))
                        end_s = min(step + 1 + depth, n_total_micro)
                        if can_bg_raw:
                            for s_next in range(step + 1, end_s):
                                spmd_prefetcher.submit_raw(
                                    s_next, lambda s_idx=s_next: _prep_live_step_cpu(s_idx),
                                )
                        elif can_bg_live:
                            for s_next in range(step + 1, end_s):
                                spmd_prefetcher.submit_live(
                                    s_next,
                                    lambda pool, s_idx=s_next: _fetch_live_step(s_idx, pool=pool, return_stacked=True),
                                    raws_fn=lambda s_idx=s_next: _fetch_raws_step(s_idx),
                                    world=world,
                                    mbs=mbs,
                                    skip_cand_meta=(a.k == 1),
                                )
                # Defer _submit_next_prefetch() until win_pre / win_pair launches (pure-C++ device window)
                # so background CPU prep never competes for the Python GIL during fwd dispatch.
            else:
                _proc_mask_cand = None
                if proc_pf is not None and use_dev_prep and use_dev_win and a.k == 1:
                    pref, _proc_stacked_bw, _proc_mask_cand, _proc_b_idx, K = proc_pf.get(step)
                    if (step + 1) < n_total_micro:
                        proc_pf.submit(step + 1)
                    rank_bts = [
                        _slice_stacked_dict(_proc_stacked_bw, r * K, (r + 1) * K, world * K)
                        for r in range(world)
                    ]
                    if mbs == 1:
                        rank_items = [
                            (batches[i][0], rank_bts[r], batches[i][2], batches[i][3], batches[i][4])
                            for r, i in enumerate(_proc_b_idx)
                        ]
                    else:
                        rank_items = [
                            (batches[_proc_b_idx[r * mbs]][0], rank_bts[r], batches[_proc_b_idx[r * mbs]][2],
                             batches[_proc_b_idx[r * mbs]][3], batches[_proc_b_idx[r * mbs]][4])
                            for r in range(world)
                        ]
                    stacked_bt = None
                    cond_ext_cand = pref.cond_extracted
                    cond_ext_dedup = (pref.cond_extracted_dedup or {})
                    _submit_next_prefetch = lambda: None
                else:
                    batch_pool = [it[1] for it in batches]
                    has_pref_cond = (spmd_prefetcher is not None and cond_reg is not None)
                    need_full_stack = not use_dev_prep or (cond_reg is not None and cond_only_keys is None and not has_pref_cond)

                    def _select_rank_batches_mb(s_idx: int, *, need_stack: bool):
                        _slot = shard_tracker.slot(s_idx)
                        if mbs == 1:
                            b_idx, r_bts, st_bt = select_rank_batches(
                                batch_pool, _slot, world, stack=need_stack,
                            )
                            return [batches[i] for i in b_idx], r_bts, st_bt
                        b_idx, _, _ = select_rank_batches(
                            batch_pool, _slot, world * mbs, stack=False,
                        )
                        r_bts, st_all = _single_pass_stack_rank_batches(
                            [batch_pool[i] for i in b_idx], world, mbs,
                        )
                        r_items = [
                            (batches[b_idx[r * mbs]][0], r_bts[r], batches[b_idx[r * mbs]][2],
                             batches[b_idx[r * mbs]][3], batches[b_idx[r * mbs]][4])
                            for r in range(world)
                        ]
                        return r_items, r_bts, (st_all if need_stack else None)

                    _handoff = _static_mb_handoff[0]
                    if _handoff is not None and _handoff[0] == step and (not need_full_stack or _handoff[3] is not None):
                        _, rank_items, rank_bts, stacked_bt = _handoff
                        _static_mb_handoff[0] = None
                    else:
                        _static_mb_handoff[0] = None
                        rank_items, rank_bts, stacked_bt = _select_rank_batches_mb(step, need_stack=need_full_stack)
                    pref = spmd_prefetcher.get(step, rank_bts) if spmd_prefetcher is not None else None
                    cond_ext_cand = pref.cond_extracted if pref is not None else None
                    cond_ext_dedup = (pref.cond_extracted_dedup or {}) if pref is not None else {}
                    if stacked_bt is None and cond_reg is not None and cond_ext_cand is None:
                        if cond_only_keys is not None:
                            stacked_bt = stack_batches(rank_bts, keys=cond_only_keys)
                        else:
                            stacked_bt = stack_batches(rank_bts)
                    # Defer submitting step+1 prefetch until replay_win_pair_bwd_fold launches (~337 ms pure C++
                    # trace + ~170 ms opt/refold), preventing 4-thread GIL contention against cand_pair / cand_prep.
                    _prefetch_submitted = [False]

                    def _submit_next_prefetch():
                        if not _prefetch_submitted[0] and spmd_prefetcher is not None and (step + 1) < n_total_micro:
                            _prefetch_submitted[0] = True
                            next_items, next_rank_bts, next_stacked = _select_rank_batches_mb(
                                step + 1, need_stack=need_full_stack,
                            )
                            _static_mb_handoff[0] = (step + 1, next_items, next_rank_bts, next_stacked)
                            spmd_prefetcher.submit(step + 1, next_rank_bts)
            rank_names = [it[0] for it in rank_items]
            rank_metas = [it[2] for it in rank_items]
            rank_refs = [it[4] for it in rank_items]
            if rank_bts is not None:
                K = int(rank_bts[0]["padding_mask"].shape[0])
            if depths_seq:
                step_depth = int(depths_seq[d_step % len(depths_seq)])
            elif a.depth_override > 0:
                step_depth = int(a.depth_override)
            elif host_world > 1 and batches:
                step_depth = max(1, int(batches[(d_step * world * host_world) % len(batches)][2]["depth"]))
            else:
                step_depth = max(1, int(rank_metas[0]["depth"]))
            cur.update(
                name=rank_names[0],
                bt=(rank_bts[0] if rank_bts is not None else batches[_proc_b_idx[0]][1]),
                meta=rank_metas[0], ref=rank_refs[0], K=K, depth=step_depth,
            )

            mask_cand = (
                _live_mask_cand if (live_bridge is not None and _live_mask_cand is not None) else (
                    _proc_mask_cand if (live_bridge is None and _proc_mask_cand is not None) else (
                        torch.cat([b["padding_mask"] for b in rank_bts], dim=0)
                        if use_dev_prep else stacked_bt["padding_mask"]
                    )
                )
            )
            mk = _trunk_masks_spmd(mask_cand)
            phase = {}
            if a.phase_timing and live_bridge is not None:
                phase["prefetch_wait_s"] = _prefetch_wait_s
                phase["pf_get_raw_s"] = round(_pf_get_raw_s, 5)
                phase["pf_finish_s"] = round(_pf_finish_s, 5)
                phase["pf_patch_s"] = round(_pf_patch_s, 5)
                phase["pf_patched"] = _pf_patched
                if use_dev_ae and use_partial_bg and isinstance(prepped_step, dict) and "_bg_timings" in prepped_step:
                    _bnr, _bpm, _bst, _bcmp = prepped_step["_bg_timings"]
                    phase["bg_next_raw_s"] = round(_bnr, 5)
                    phase["bg_prep_many_s"] = round(_bpm, 5)
                    phase["bg_stack_s"] = round(_bst, 5)
                    phase["bg_compute_s"] = round(_bcmp, 5)
                    if "_pm_sub" in prepped_step:
                        _pl, _pc, _pa = prepped_step["_pm_sub"]
                        phase["bg_pm_loop_s"] = round(_pl, 5)
                        phase["bg_pm_cat_s"] = round(_pc, 5)
                        phase["bg_pm_ae_s"] = round(_pa, 5)
                if _ae_encode_s > 0.0:
                    phase["ae_encode_s"] = round(_ae_encode_s, 5)
                if pref is not None:
                    phase["prefetch_bg_s"] = pref.bg_s
            skip_cand_k1 = (a.k == 1)
            want_penult = (not skip_cand_k1) and (a.win_pre == "reuse" and step_depth > 1)
            pool = _get_spmd_pool()
            if a.phase_timing:
                _te0 = time.time()
            if use_dev_prep:
                with torch.no_grad():
                    if pref is not None and pref.static_encs is not None:
                        encs = pref.static_encs
                        if not skip_cand_k1:
                            if pref.pair_cond_feats is not None and all(x is not None for x in pref.pair_cond_feats):
                                pcf_all = torch.cat(pref.pair_cond_feats, dim=0)
                                g_all, b_all = res_pair.modulation_from_cond_feats(pcf_all, mask_cand)
                                for r_i, enc in enumerate(encs):
                                    enc.gamma = g_all[r_i * K:(r_i + 1) * K]
                                    enc.beta = b_all[r_i * K:(r_i + 1) * K]
                            else:
                                for r_i, enc in enumerate(encs):
                                    enc.gamma, enc.beta = res_pair.modulation(rank_bts[r_i])
                    else:
                        encs = list(pool.map(res_pair.encode_step, rank_bts))
                ck = None
                s0 = None
            else:
                with torch.no_grad():
                    ck = None if skip_cand_k1 else conds_for(stacked_bt, step_depth)
                    encs = list(pool.map(res_pair.encode_step, rank_bts))
                    s0 = None if skip_cand_k1 else (glue.init_repr_factory(stacked_bt) * stacked_bt["padding_mask"][..., None])
            if a.phase_timing:
                phase["enc_s"] = round(time.time() - _te0, 5)

            penult_k = (None, None)
            cand_outside = a.cand_levers in ("serve", "serve_train")
            cand_meta = pref.cand_meta if pref is not None else None
            if a.phase_timing:
                ttnn.synchronize_device(dev)
                _tc0 = time.time()
            cand_cond_cache = {"seq": None, "pair": None}

            def _cond_ext_full_for(target: str):
                if cond_ext_cand is None:
                    return None
                out = {}
                for ch in cond_reg.channels_for(target):
                    n_c = ch.spec.name
                    if n_c in cond_ext_cand:
                        t_c = cond_ext_cand[n_c]
                        if cond_ext_dedup.get(n_c, False):
                            t_c = t_c.repeat_interleave(K, dim=0)
                        out[n_c] = t_c
                return out

            def _apply_cond_cand_spmd(s0_t, zk0_t, ck_t):
                if cond_reg is None:
                    return s0_t, zk0_t, ck_t
                with torch.no_grad():
                    seq_l = int(mask_cand.shape[1])
                    cand_mask_all_ones = (mk[0] is None)
                    mask_k_const = (
                        cand_mask_all_ones
                        or K == 1
                        or bool(torch.equal(
                            mask_cand.reshape(world, K, seq_l),
                            mask_cand[::K].unsqueeze(1).expand(world, K, seq_l),
                        ))
                    )
                    mask_dedup = None if cand_mask_all_ones else mask_cand[::K]

                    if cond_reg.has_target("seq"):
                        seq_chs = cond_reg.channels_for("seq")
                        seq_all_dedup = (
                            cond_ext_cand is not None
                            and mask_k_const
                            and all(cond_ext_dedup.get(ch.spec.name, False) for ch in seq_chs)
                        )
                        if can_project_target_on_device(cond_reg, "seq"):
                            if seq_all_dedup and use_dev_win:
                                ds0_dev, seq_st = project_linear_conditioning_spmd(
                                    cond_reg, "seq", stacked_bt, mask_dedup, dev,
                                    out_dtype=s0_t.dtype, save_for_backward=True,
                                    extracted=cond_ext_cand,
                                )
                                cand_cond_cache["seq"] = (ds0_dev, seq_st)
                                s0_new = ttnn.add(s0_t, ds0_dev)
                                ttnn.deallocate(s0_t)
                                s0_t = s0_new
                            else:
                                ds0_dev, _ = project_linear_conditioning_spmd(
                                    cond_reg, "seq", stacked_bt,
                                    (mask_dedup if seq_all_dedup else mask_cand), dev,
                                    out_dtype=s0_t.dtype, save_for_backward=False,
                                    extracted=(cond_ext_cand if seq_all_dedup else _cond_ext_full_for("seq")),
                                )
                                s0_new = ttnn.add(s0_t, ds0_dev)
                                ttnn.deallocate(ds0_dev)
                                ttnn.deallocate(s0_t)
                                s0_t = s0_new
                        else:
                            ds0 = cond_reg.delta_sequence(
                                stacked_bt, seq_len=seq_l, mask=mask_cand, extracted=_cond_ext_full_for("seq"),
                            )
                            ds0_dev = put_sharded(ds0, dev, dtype=s0_t.dtype)
                            s0_new = ttnn.add(s0_t, ds0_dev)
                            ttnn.deallocate(ds0_dev)
                            ttnn.deallocate(s0_t)
                            s0_t = s0_new
                    if cond_reg.has_target("cond"):
                        cond_ext_c = _cond_ext_full_for("cond")
                        all_global_unmasked = (
                            all(ch.spec.kind == "global" for ch in cond_reg.channels_for("cond"))
                            and cand_mask_all_ones
                        )
                        if all_global_unmasked:
                            dc0 = cond_reg.delta_cond(stacked_bt, seq_len=None, mask=None, extracted=cond_ext_c)
                        else:
                            dc0 = cond_reg.delta_cond(stacked_bt, seq_len=seq_l, mask=mask_cand, extracted=cond_ext_c)
                        dc0_dev = put_sharded(dc0, dev, dtype=trunk.dtype)
                        ck_new = []
                        for _c in ck_t:
                            _cn = ttnn.add(_c, dc0_dev)
                            ttnn.deallocate(_c)
                            ck_new.append(_cn)
                        ttnn.deallocate(dc0_dev)
                        ck_t = ck_new
                    if cond_reg.has_target("pair"):
                        pair_chs = cond_reg.channels_for("pair")
                        pair_all_dedup = (
                            cond_ext_cand is not None
                            and mask_k_const
                            and all(cond_ext_dedup.get(ch.spec.name, False) for ch in pair_chs)
                        )
                        if can_project_pair_on_device(cond_reg):
                            if pair_all_dedup:
                                dz0_dev, pair_st = project_pair_conditioning_spmd(
                                    cond_reg, stacked_bt, mask_dedup, dev,
                                    out_dtype=zk0_t.dtype, save_for_backward=True,
                                    extracted=cond_ext_cand,
                                )
                                cand_cond_cache["pair"] = (dz0_dev, pair_st)
                                zk0_new = ttnn.add(zk0_t, dz0_dev)
                                ttnn.deallocate(zk0_t)
                                zk0_t = zk0_new
                            else:
                                dz0_dev, _ = project_pair_conditioning_spmd(
                                    cond_reg, stacked_bt, mask_cand, dev,
                                    out_dtype=zk0_t.dtype, save_for_backward=False,
                                    extracted=_cond_ext_full_for("pair"),
                                )
                                zk0_new = ttnn.add(zk0_t, dz0_dev)
                                ttnn.deallocate(dz0_dev)
                                ttnn.deallocate(zk0_t)
                                zk0_t = zk0_new
                        else:
                            dz0 = cond_reg.delta_pair(
                                stacked_bt, mask=mask_cand, extracted=_cond_ext_full_for("pair"),
                            )
                            dz0_dev = put_sharded(dz0, dev, dtype=zk0_t.dtype)
                            zk0_new = ttnn.add(zk0_t, dz0_dev)
                            ttnn.deallocate(dz0_dev)
                            ttnn.deallocate(zk0_t)
                            zk0_t = zk0_new
                return s0_t, zk0_t, ck_t

            _finish_host_glue_sync()
            pair_st = pref.pair_stacked if pref is not None else None
            use_fused_k1_pair = bool(
                skip_cand_k1
                and mbs == 1
                and pair_st is not None
                and spmd_opt is not None
                and not any(e.fallback_const is not None for e in encs)
            )
            if skip_cand_k1:
                # K == 1: single candidate per chip, winner is always index 0.
                # Skip the redundant untaped candidate trunk pass, candidate pair z norm/adaLN,
                # and candidate head scoring; build only pair_cache (+ pre-final conds if depth > 1).
                with ag.suspended(), cand_scope():
                    if use_fused_k1_pair:
                        pair_cache = None
                    else:
                        _, pair_cache = res_pair.candidates_spmd(
                            encs, trunk.pair_dtype(mk), pair_stacked=pair_st,
                            need_z=False, allow_dedup=(mbs == 1),
                        )
                    if a.phase_timing:
                        ttnn.synchronize_device(dev)
                        phase["cand_pair_s"] = round(time.time() - _tc0, 5)
                        _tp0 = time.time()
                    if use_dev_prep and step_depth > 1 and a.win_pre in ("suspend", "reuse"):
                        _, ck_tt = cand_conds_and_s0_device(
                            glue, rank_bts, mk[0], step_depth, trunk.dtype, dev,
                            pool=pool, dev_masters=opt.master,
                            prefetched=pref, factory_split=factory_split,
                            need_s0=False, skip_last_cond=True,
                            tracer=spmd_tracer,
                        )
                        if cond_reg is not None and cond_reg.has_target("cond"):
                            cond_ext_c = _cond_ext_full_for("cond")
                            all_global_unmasked = (
                                all(ch.spec.kind == "global" for ch in cond_reg.channels_for("cond"))
                                and (mk[0] is None)
                            )
                            if all_global_unmasked:
                                dc0 = cond_reg.delta_cond(stacked_bt, seq_len=None, mask=None, extracted=cond_ext_c)
                            else:
                                dc0 = cond_reg.delta_cond(stacked_bt, seq_len=int(mask_cand.shape[1]), mask=mask_cand, extracted=cond_ext_c)
                            dc0_dev = put_sharded(dc0, dev, dtype=trunk.dtype)
                            ck_new = []
                            for _c in ck_tt:
                                _cn = ttnn.add(_c, dc0_dev)
                                ttnn.deallocate(_c)
                                ck_new.append(_cn)
                            ttnn.deallocate(dc0_dev)
                            ck_tt = ck_new
                    else:
                        ck_tt = []
                    if a.phase_timing:
                        ttnn.synchronize_device(dev)
                        phase["cand_prep_s"] = round(time.time() - _tp0, 5)
                        phase["cand_run_s"] = 0.0
                        phase["cand_score_s"] = 0.0
                win_indices = [0] * world
            elif cand_outside:
                with ag.suspended(), cand_scope():
                    zk0, pair_cache = res_pair.candidates_spmd(encs, trunk.pair_dtype(mk), pair_stacked=pair_st)
                    if a.phase_timing:
                        ttnn.synchronize_device(dev)
                        phase["cand_pair_s"] = round(time.time() - _tc0, 5)
                        _tp0 = time.time()
                    if use_dev_prep:
                        s0_tt, ck_tt = cand_conds_and_s0_device(
                            glue, rank_bts, mk[0], step_depth, trunk.dtype, dev,
                            pool=pool, dev_masters=opt.master,
                            prefetched=pref, factory_split=factory_split,
                            tracer=spmd_tracer,
                        )
                    else:
                        s0_tt = put_sharded(s0, dev, dtype=ttnn.float32)
                        ck_tt = [put_sharded(c, dev, dtype=trunk.dtype) for c in ck]
                    s0_tt, zk0, ck_tt = _apply_cond_cand_spmd(s0_tt, zk0, ck_tt)
                    if a.phase_timing:
                        ttnn.synchronize_device(dev)
                        phase["cand_prep_s"] = round(time.time() - _tp0, 5)
                        _tk0 = time.time()
                    # Launch step+1 weight-free CPU prefetch right before candidate trunk dispatch:
                    # overlaps host work against the full pure-C++ device window
                    # (cand_run + win_trunk + win_bwd + opt + refold) with zero GIL contention
                    # against cand_pair / cand_prep.
                    _submit_next_prefetch()
                    if spmd_tracer is not None:
                        res_cand = spmd_tracer.run_untaped_trunk(
                            "cand", trunk, s0_tt, zk0, ck_tt, mk, return_penultimate=want_penult,
                        )
                    elif want_penult:
                        res_cand = trunk(s0_tt, zk0, ck_tt, mk, return_penultimate=True)
                    else:
                        res_cand = trunk(s0_tt, zk0, ck_tt, mk)
                    if want_penult:
                        sk, zk, penult_k = res_cand
                    else:
                        sk, zk = res_cand
                    if a.phase_timing:
                        ttnn.synchronize_device(dev)
                        phase["cand_run_s"] = round(time.time() - _tk0, 5)
                        _ts0 = time.time()
                    win_indices = device_candidate_scores_spmd(
                        glue, sk, rank_bts, K, pool=pool, cand_meta=cand_meta,
                    )
                    if a.phase_timing:
                        phase["cand_score_s"] = round(time.time() - _ts0, 5)
                for t in (sk, zk, s0_tt, zk0):
                    if t is not None and t.is_allocated():
                        ttnn.deallocate(t)
                _dealloc_unique(mk)
            else:
                with T.lever_scope(levers), ag.tape(), ag.no_grad(), cand_scope():
                    zk0, pair_cache = res_pair.candidates_spmd(encs, trunk.pair_dtype(mk), pair_stacked=pair_st)
                    if use_dev_prep:
                        s0_tt, ck_tt = cand_conds_and_s0_device(
                            glue, rank_bts, mk[0], step_depth, trunk.dtype, dev,
                            pool=pool, dev_masters=opt.master,
                            prefetched=pref, factory_split=factory_split,
                            tracer=spmd_tracer,
                        )
                    else:
                        s0_tt = put_sharded(s0, dev, dtype=ttnn.float32)
                        ck_tt = [put_sharded(c, dev, dtype=trunk.dtype) for c in ck]
                    s0_tt, zk0, ck_tt = _apply_cond_cand_spmd(s0_tt, zk0, ck_tt)
                    if want_penult:
                        sk, zk, penult_k = trunk(s0_tt, zk0, ck_tt, mk, return_penultimate=True)
                    else:
                        sk, zk = trunk(s0_tt, zk0, ck_tt, mk)
                    win_indices = device_candidate_scores_spmd(
                        glue, getattr(sk, "value", sk), rank_bts, K, pool=pool, cand_meta=cand_meta,
                    )
                    for t in (sk, zk, s0_tt, zk0):
                        tv = getattr(t, "value", t)
                        if tv is not None and tv.is_allocated():
                            ttnn.deallocate(tv)
                    _dealloc_unique(mk)
                penult_k = tuple(getattr(t, "value", t) if t is not None else None for t in penult_k)
            if a.phase_timing:
                ttnn.synchronize_device(dev)
                phase["cand_trunk_s"] = round(time.time() - _tc0, 5)

            if a.phase_timing:
                _twp0 = time.time()
            if use_dev_win and pref is not None:
                if cond_reg is None or cond_ext_cand is not None:
                    win_keys = WINNER_SMALL_KEYS
                elif cond_only_keys is not None:
                    win_keys = WINNER_SMALL_KEYS | cond_only_keys
                else:
                    win_keys = None
            else:
                win_keys = None
            if skip_cand_k1:
                rank_bws = rank_bts
                stacked_bw = (
                    pref.stacked_bt
                    if (pref is not None and pref.stacked_bt is not None)
                    else stack_batches(rank_bws, keys=win_keys)
                )
                br = MeshBridge(dev, trunk.dtype)
                m1 = mk
                slice_pre_conds = bool(
                    use_dev_prep
                    and (a.win_pre == "suspend" or a.win_pre == "reuse")
                    and step_depth > 1
                )
                cp_in_sliced = ck_tt if slice_pre_conds else None
                if not slice_pre_conds:
                    _dealloc_unique(ck_tt)
            else:
                rank_bws, stacked_bw = gather_winner_batches(rank_bts, win_indices, keys=win_keys)
                br = MeshBridge(dev, trunk.dtype)
                m1 = _trunk_masks_spmd(stacked_bw["padding_mask"])
                slice_pre_conds = bool(use_dev_prep and a.win_pre == "suspend" and step_depth > 1)
                if slice_pre_conds:
                    cp_in_sliced = [select_per_rank_candidate(c, win_indices, dev) for c in ck_tt[:-1]]
                    _dealloc_unique(ck_tt)
                else:
                    _dealloc_unique(ck_tt)
                    cp_in_sliced = None

            glue_saved = None
            if use_dev_win:
                win_rem = 0 if (step_depth > 1 and glue.condition_on_recycle_remaining) else None
                s_i_dev, c_last_dev, glue_saved = dev_win_glue.forward(
                    stacked_bw, (None if skip_cand_k1 else win_indices), K,
                    prefetched=pref, m1_tok=m1[0], recycle_remaining=win_rem,
                    trunk_dtype=trunk.dtype, dev_masters=opt.master,
                )
                s_i = None
                cs = None
            else:
                if cp_in_sliced is not None:
                    cs = [glue.conditioning(stacked_bw, 0 if glue.condition_on_recycle_remaining else None)]
                else:
                    cs = conds_for(stacked_bw, step_depth)
                s_i = glue.init_repr_factory(stacked_bw) * stacked_bw["padding_mask"][..., None]
                if cond_reg is not None:
                    s_i = cond_reg.apply_sequence(s_i, stacked_bw, mask=stacked_bw["padding_mask"])
                    cs = [cond_reg.apply_cond(c, stacked_bw, mask=stacked_bw["padding_mask"]) for c in cs]
                s_i_dev = None
                c_last_dev = None

            if (
                pref is not None
                and pref.pair_cond_feats is not None
                and all(x is not None for x in pref.pair_cond_feats)
            ):
                if skip_cand_k1:
                    w_pcf = torch.cat(pref.pair_cond_feats, dim=0)
                else:
                    w_pcf = torch.cat(
                        [pref.pair_cond_feats[r_i][int(w_r):int(w_r) + 1] for r_i, w_r in enumerate(win_indices)],
                        dim=0,
                    )
                gamma_w, beta_w = res_pair.modulation_from_cond_feats(w_pcf, stacked_bw["padding_mask"])
            else:
                gamma_w, beta_w = res_pair.modulation(stacked_bw)
            if a.phase_timing:
                ttnn.synchronize_device(dev)
                phase["win_prep_s"] = round(time.time() - _twp0, 5)
                _twz0 = time.time()
            with T.lever_scope(levers):
                win_pair_dt = trunk.pair_dtype(m1)
            dev_pair_grads = {} if (spmd_opt is not None) else None
            if use_fused_k1_pair:
                z_in_pre = res_pair.pair_k1_taped_spmd(
                    encs, pair_st, gamma_w, beta_w, br, win_pair_dt,
                    dev_pair_grads=dev_pair_grads, tracer=spmd_tracer,
                )
            else:
                z_in_pre = res_pair.winner_taped_spmd(
                    pair_cache, encs, (None if skip_cand_k1 else win_indices),
                    gamma_w, beta_w, br, win_pair_dt,
                    dev_pair_grads=dev_pair_grads,
                )
            if a.phase_timing:
                ttnn.synchronize_device(dev)
                phase["win_pair_s"] = round(time.time() - _twz0, 5)

            cond_br = None
            ds_win_br = None
            dc_win_br = None
            dz_win_br = None
            dz_win_dev = None
            seq_cond_state = None
            pair_cond_state = None
            dc_win_global_bcast = False
            cond_dealloc = []
            s_i_cond_val = s_i_dev
            z_in_cond_val = z_in_pre.value
            c_last_cond_val = c_last_dev
            if cond_reg is not None:
                cond_br = MeshBridge(dev, trunk.dtype)
                bw_mask = stacked_bw["padding_mask"]
                bw_seq_len = int(bw_mask.shape[1])
                cond_ext_win = None
                if cond_ext_cand is not None:
                    win_idx_t = None
                    cond_ext_win = {}
                    for name, t in cond_ext_cand.items():
                        if skip_cand_k1:
                            cond_ext_win[name] = (
                                t.repeat_interleave(mbs, dim=0)
                                if (mbs > 1 and cond_ext_dedup.get(name, False)) else t
                            )
                        elif cond_ext_dedup.get(name, False):
                            cond_ext_win[name] = t
                        else:
                            if win_idx_t is None:
                                win_idx_t = torch.tensor(
                                    [r * K + int(w) for r, w in enumerate(win_indices)],
                                    dtype=torch.long,
                                )
                            cond_ext_win[name] = t.index_select(0, win_idx_t)
                if use_dev_win and cond_reg.has_target("seq"):
                    cached_seq = cand_cond_cache["seq"]
                    if cached_seq is not None and cached_seq[0].dtype == ttnn.float32:
                        ds_win_dev, seq_cond_state = cached_seq
                        cand_cond_cache["seq"] = None
                        cond_dealloc.append(ds_win_dev)
                        s_i_cond_val = ttnn.add(s_i_dev, ds_win_dev)
                        cond_dealloc.append(s_i_cond_val)
                    elif can_project_target_on_device(cond_reg, "seq"):
                        ds_win_dev, seq_cond_state = project_linear_conditioning_spmd(
                            cond_reg, "seq", stacked_bw, bw_mask, dev,
                            out_dtype=ttnn.float32, save_for_backward=True,
                            extracted=cond_ext_win,
                        )
                        cond_dealloc.append(ds_win_dev)
                        s_i_cond_val = ttnn.add(s_i_dev, ds_win_dev)
                        cond_dealloc.append(s_i_cond_val)
                    else:
                        ds_win = cond_reg.delta_sequence(stacked_bw, seq_len=bw_seq_len, mask=bw_mask, extracted=cond_ext_win)
                        ds_win_br = cond_br.up(ds_win, ttnn.float32)
                        cond_dealloc.append(ds_win_br.value)
                        s_i_cond_val = ttnn.add(s_i_dev, ds_win_br.value)
                        cond_dealloc.append(s_i_cond_val)
                if use_dev_win and cond_reg.has_target("cond"):
                    dc_win_global_bcast = (
                        all(ch.spec.kind == "global" for ch in cond_reg.channels_for("cond"))
                        and (m1[0] is None)
                    )
                    if dc_win_global_bcast:
                        dc_win = cond_reg.delta_cond(stacked_bw, seq_len=None, mask=None, extracted=cond_ext_win)
                    else:
                        dc_win = cond_reg.delta_cond(stacked_bw, seq_len=bw_seq_len, mask=bw_mask, extracted=cond_ext_win)
                    dc_win_br = cond_br.up(dc_win, trunk.dtype)
                    cond_dealloc.append(dc_win_br.value)
                    c_last_cond_val = ttnn.add(c_last_dev, dc_win_br.value)
                    cond_dealloc.append(c_last_cond_val)
                if cond_reg.has_target("pair"):
                    cached_pair = cand_cond_cache["pair"]
                    if cached_pair is not None and cached_pair[0].dtype == z_in_pre.value.dtype:
                        dz_win_dev, pair_cond_state = cached_pair
                        cand_cond_cache["pair"] = None
                        cond_dealloc.append(dz_win_dev)
                        if spmd_tracer is not None or ((a.win_pre == "suspend" or (skip_cand_k1 and a.win_pre == "reuse")) and step_depth > 1):
                            z_in_cond_val = ttnn.add(z_in_pre.value, dz_win_dev)
                            cond_dealloc.append(z_in_cond_val)
                        if spmd_tracer is None:
                            dz_win_br = ag.Tensor(dz_win_dev, requires_grad=True)
                    elif can_project_pair_on_device(cond_reg):
                        dz_win_dev, pair_cond_state = project_pair_conditioning_spmd(
                            cond_reg, stacked_bw, bw_mask, dev,
                            out_dtype=z_in_pre.value.dtype, save_for_backward=True,
                            extracted=cond_ext_win,
                        )
                        cond_dealloc.append(dz_win_dev)
                        if spmd_tracer is not None or ((a.win_pre == "suspend" or (skip_cand_k1 and a.win_pre == "reuse")) and step_depth > 1):
                            z_in_cond_val = ttnn.add(z_in_pre.value, dz_win_dev)
                            cond_dealloc.append(z_in_cond_val)
                        if spmd_tracer is None:
                            dz_win_br = ag.Tensor(dz_win_dev, requires_grad=True)
                    else:
                        dz_win = cond_reg.delta_pair(stacked_bw, mask=bw_mask, extracted=cond_ext_win)
                        dz_win_br = cond_br.up(dz_win, z_in_pre.value.dtype)
                        cond_dealloc.append(dz_win_br.value)
                        if spmd_tracer is not None or ((a.win_pre == "suspend" or (skip_cand_k1 and a.win_pre == "reuse")) and step_depth > 1):
                            z_in_cond_val = ttnn.add(z_in_pre.value, dz_win_br.value)
                            cond_dealloc.append(z_in_cond_val)
                for _ck in ("seq", "pair"):
                    _left = cand_cond_cache[_ck]
                    if _left is not None:
                        _lt, _lst = _left
                        if _lt is not None and _lt.is_allocated():
                            ttnn.deallocate(_lt)
                        if _lst is not None:
                            _lst.deallocate()
                        cand_cond_cache[_ck] = None

            prev = None
            keep = ()
            if skip_cand_k1:
                # Overlap step+1 host prefetch with the full pure-C++ device window
                # (win_pre + win_trunk + heads + win_bwd + opt + refold).
                _submit_next_prefetch()
            if a.phase_timing:
                ttnn.synchronize_device(dev)
                _tw0 = time.time()
            if want_penult and penult_k[0] is not None:
                s_prev = select_per_rank_candidate(penult_k[0], win_indices, dev)
                z_prev = select_per_rank_candidate(penult_k[1], win_indices, dev)
                ttnn.deallocate(penult_k[0])
                ttnn.deallocate(penult_k[1])
                if a.break_win_pre:
                    bad = ttnn.multiply(s_prev, -1.0)
                    ttnn.deallocate(s_prev)
                    s_prev = bad
                prev = (s_prev, z_prev)
                keep = prev
            elif (a.win_pre == "suspend" or (skip_cand_k1 and a.win_pre == "reuse")) and step_depth > 1:
                with ag.suspended(), cand_scope():
                    sp_in = s_i_cond_val if use_dev_win else put_sharded(s_i.detach(), dev, dtype=ttnn.float32)
                    sp_in_owned = not use_dev_win
                    want_dt = trunk.pair_dtype(m1)
                    zp_in = (z_in_cond_val if z_in_cond_val.dtype == want_dt
                             else ttnn.typecast(z_in_cond_val, want_dt))
                    zp_owned = (zp_in is not z_in_cond_val)
                    cp_in = (
                        cp_in_sliced if cp_in_sliced is not None
                        else [put_sharded(c.detach(), dev, dtype=trunk.dtype) for c in cs[:-1]]
                    )
                    if spmd_tracer is not None:
                        s_prev, z_prev = spmd_tracer.run_untaped_trunk("win_pre", trunk, sp_in, zp_in, cp_in, m1)
                    else:
                        s_prev, z_prev = trunk(sp_in, zp_in, cp_in, m1)
                    for t in cp_in:
                        ttnn.deallocate(t)
                    if sp_in_owned:
                        ttnn.deallocate(sp_in)
                    if zp_owned:
                        ttnn.deallocate(zp_in)
                if a.break_win_pre:
                    bad = ttnn.multiply(s_prev, -1.0)
                    ttnn.deallocate(s_prev)
                    s_prev = bad
                prev = (s_prev, z_prev)
                keep = prev

            if use_dev_win:
                s_i_br = ag.Tensor(s_i_cond_val, requires_grad=True)
                c_br = [ag.Tensor(c_last_cond_val, requires_grad=True)]
                if ds_win_br is not None or seq_cond_state is not None:
                    cond_dealloc.append(s_i_dev)
                if dc_win_br is not None:
                    cond_dealloc.append(c_last_dev)
            else:
                s_i_br = br.up(s_i, ttnn.float32)
                c_br = [br.up(cs[-1])] if prev is not None else [br.up(c) for c in cs]
            s_val_tr = s_i_br.value
            z_val_tr = z_in_cond_val if (dz_win_br is not None or pair_cond_state is not None) else z_in_pre.value
            c_vals_tr = [cb.value for cb in c_br]
            win_key = (
                spmd_tracer.win_pair_key(s_val_tr, z_val_tr, c_vals_tr, m1, prev)
                if spmd_tracer is not None else None
            )
            win_extra = {}
            if spmd_tracer is not None and not spmd_tracer.has_win_pair(win_key):
                donor = spmd_tracer.find_win_pair_donor(win_key)
                if donor is not None:
                    spmd_tracer.capture_win_pair_direct(
                        win_key,
                        donor=donor,
                        levers=levers,
                        winner=winner,
                        dfolds=dfolds,
                        dev_masters=opt.master,
                        s_i_val=s_val_tr,
                        z_in_val=z_val_tr,
                        c_vals=c_vals_tr,
                        m1=m1,
                        prev=prev,
                    )
            if spmd_tracer is not None and spmd_tracer.has_win_pair(win_key):
                s = spmd_tracer.replay_win_pair_fwd(
                    win_key, s_val_tr, z_val_tr, c_vals_tr, m1, prev,
                )
                z = None
                win_extra = dict(
                    win_mode="replay", win_key=win_key, s_i_br=s_i_br, z_in_pre=z_in_pre,
                    c_br=c_br, m1=m1, prev=prev, glue_saved=glue_saved,
                    cond_br=cond_br, ds_win_br=ds_win_br, dc_win_br=dc_win_br, dz_win_br=dz_win_br,
                    seq_cond_state=seq_cond_state, pair_cond_state=pair_cond_state,
                    dc_win_global_bcast=dc_win_global_bcast, cond_dealloc=cond_dealloc,
                )
            elif spmd_tracer is not None and spmd_tracer.win_pair_should_capture(win_key):
                s_leaf = ag.Tensor(s_val_tr, requires_grad=True)
                z_leaf = ag.Tensor(z_val_tr, requires_grad=True)
                c_leaves = [ag.Tensor(cv, requires_grad=True) for cv in c_vals_tr]
                with T.lever_scope(levers), ag.tape():
                    s, z = winner(s_leaf, z_leaf, c_leaves, m1, prev=prev)
                win_extra = dict(
                    win_mode="capture", win_key=win_key, s_leaf=s_leaf, z_leaf=z_leaf,
                    c_leaves=c_leaves, s_i_br=s_i_br, z_in_pre=z_in_pre, c_br=c_br,
                    s_val_tr=s_val_tr, z_val_tr=z_val_tr, c_vals_tr=c_vals_tr,
                    m1=m1, prev=prev, z_out=z, glue_saved=glue_saved,
                    cond_br=cond_br, ds_win_br=ds_win_br, dc_win_br=dc_win_br, dz_win_br=dz_win_br,
                    seq_cond_state=seq_cond_state, pair_cond_state=pair_cond_state,
                    dc_win_global_bcast=dc_win_global_bcast, cond_dealloc=cond_dealloc,
                )
            else:
                if pair_cond_state is not None and dz_win_br is None and dz_win_dev is not None:
                    dz_win_br = ag.Tensor(dz_win_dev, requires_grad=True)
                with T.lever_scope(levers), ag.tape():
                    z_in_e = ag.add(z_in_pre, dz_win_br) if dz_win_br is not None else z_in_pre
                    s, z = winner(s_i_br, z_in_e, c_br, m1, prev=prev)
                win_extra = dict(
                    win_mode="eager", m1=m1, s_i_br=s_i_br, c_br=c_br, glue_saved=glue_saved,
                    cond_br=cond_br, ds_win_br=ds_win_br, dc_win_br=dc_win_br, dz_win_br=dz_win_br,
                    seq_cond_state=seq_cond_state, pair_cond_state=pair_cond_state,
                    dc_win_global_bcast=dc_win_global_bcast, cond_dealloc=cond_dealloc,
                )
            if a.phase_timing:
                ttnn.synchronize_device(dev)
                phase["win_trunk_s"] = round(time.time() - _tw0, 5)
            return s, z, dict(
                br=br, rank_bws=rank_bws, stacked_bw=stacked_bw, rank_names=rank_names,
                rank_metas=rank_metas, rank_refs=rank_refs, win_indices=win_indices,
                step_depth=step_depth, keep=keep, phase=phase,
                dev_pair_grads=dev_pair_grads,
                submit_next_prefetch=_submit_next_prefetch, **win_extra,
            )

        def real_loss_spmd(s, ctx):
            import gc as _gc
            from tt_bio.train.rfd4_heads import device_winner_loss_spmd

            if a.phase_timing:
                ttnn.synchronize_device(dev)
                _tb0 = time.time()
            win_mode = ctx.get("win_mode", "eager")
            glue_saved = ctx.get("glue_saved")

            def _merge_trunk_head_grads(trunk_g, head_g, skip_init, head_skip=()):
                merged = dict(trunk_g)
                skip_out = set(skip_init)
                for kh, gh in head_g.items():
                    if kh in merged:
                        sg = ttnn.add(merged[kh], gh)
                        if kh not in skip_out:
                            ttnn.deallocate(merged[kh])
                        if kh not in head_skip:
                            ttnn.deallocate(gh)
                        merged[kh] = sg
                        skip_out.discard(kh)
                    else:
                        merged[kh] = gh
                        if kh in head_skip:
                            skip_out.add(kh)
                return merged, skip_out

            from tt_bio.train.xhost import compute_elastic_grad_scale
            spmd_grad_scale = compute_elastic_grad_scale(world, a.micro_bs, a.serial_accum, host_world)
            if win_mode == "replay":
                head_grads_box: dict = {}
                head_skip_box: set = set()
                mean_total, per_rank_totals, per_rank_terms, per_rank_refs, ds_out = device_winner_loss_spmd(
                    glue, s, ctx["rank_bws"], bridge=ctx["br"], ref_terms_list=ctx["rank_refs"],
                    win_indices=ctx["win_indices"], stacked_bw=ctx["stacked_bw"], stop_at_s=True,
                    weights=loss_weights,
                    pool=_get_spmd_pool(),
                    head_tracer=spmd_tracer, dfolds=dfolds, dev_masters=opt.master,
                    head_grads_out=head_grads_box, head_skip_out=head_skip_box,
                    grad_scale=spmd_grad_scale,
                )
                if head_grads_box:
                    head_grads = head_grads_box
                else:
                    head_grads, _ = dfolds.tape_backward(opt.master)
                    ag.release_pins()
                d_s_i, d_z_in, d_c, trunk_grads, trunk_idle = spmd_tracer.replay_win_pair_bwd_fold(
                    ctx["win_key"], ds_out,
                )
                ctx["submit_next_prefetch"]()
                glue_grads = {}
                if glue_saved is not None and dev_win_glue is not None:
                    glue_grads = dev_win_glue.backward(d_s_i, d_c[0], glue_saved, opt.master)
                else:
                    ctx["s_i_br"].add_grad(ttnn.clone(d_s_i))
                    for cb, dcb in zip(ctx["c_br"], d_c):
                        cb.add_grad(ttnn.clone(dcb))
                # Pass persistent trace output d_z_in directly into ag.backward (read-only on roots;
                # detach .grad immediately after so tape exit never deallocates the trace slot).
                # Avoids a 402 MB (48 MiB/bank) contiguous ttnn.clone that can fragment-OOM under
                # multi-host xhost + d=9.
                ag.backward([ctx["z_in_pre"]], [d_z_in])
                ctx["z_in_pre"].grad = None
                if ctx.get("seq_cond_state") is not None:
                    ctx["seq_cond_state"].backward(d_s_i)
                elif ctx.get("ds_win_br") is not None:
                    ctx["ds_win_br"].add_grad(ttnn.clone(d_s_i))
                if ctx.get("dc_win_br") is not None:
                    if ctx.get("dc_win_global_bcast"):
                        if int(d_c[0].shape[0]) == 1:
                            ctx["dc_win_br"].add_grad(ag._sum_leading(d_c[0], [1, 1, d_c[0].shape[-1]]))
                        else:
                            ctx["dc_win_br"].add_grad(
                                ttnn.sum(
                                    d_c[0],
                                    dim=-2,
                                    keepdim=True,
                                    compute_kernel_config=ttnn.init_device_compute_kernel_config(
                                        dev.arch(),
                                        math_fidelity=ttnn.MathFidelity.HiFi4,
                                        math_approx_mode=False,
                                        fp32_dest_acc_en=True,
                                        packer_l1_acc=True,
                                    ),
                                )
                            )
                    else:
                        ctx["dc_win_br"].add_grad(ttnn.clone(d_c[0]))
                if ctx.get("pair_cond_state") is not None:
                    ctx["pair_cond_state"].backward(d_z_in)
                elif ctx.get("dz_win_br") is not None:
                    ctx["dz_win_br"].add_grad(ttnn.clone(d_z_in))
                ctx["br"].backward_ups()
                if ctx.get("cond_br") is not None:
                    ctx["cond_br"].backward_ups()
                merged_g, merged_skip = _merge_trunk_head_grads(
                    trunk_grads, head_grads, set(trunk_grads), head_skip=head_skip_box,
                )
                if glue_grads:
                    merged_g, merged_skip = _merge_trunk_head_grads(merged_g, glue_grads, merged_skip)
                if ctx.get("dev_pair_grads"):
                    merged_g, merged_skip = _merge_trunk_head_grads(merged_g, ctx["dev_pair_grads"], merged_skip)
                ctx["traced_dev_grads"] = merged_g
                ctx["traced_free_skip"] = merged_skip
                ctx["traced_idle"] = trunk_idle
                _dealloc_unique([
                    *ctx.get("keep", ()), *ctx.get("m1", ()),
                    *ctx.get("cond_dealloc", ()),
                    ctx["s_i_br"].value, ctx["z_in_pre"].value,
                    *[cb.value for cb in ctx["c_br"]],
                ])
            elif win_mode == "capture":
                mean_total, per_rank_totals, per_rank_terms, per_rank_refs, ds_out = device_winner_loss_spmd(
                    glue, s, ctx["rank_bws"], bridge=ctx["br"], ref_terms_list=ctx["rank_refs"],
                    win_indices=ctx["win_indices"], stacked_bw=ctx["stacked_bw"], stop_at_s=True,
                    weights=loss_weights,
                    pool=_get_spmd_pool(),
                    grad_scale=spmd_grad_scale,
                )
                head_grads, _ = dfolds.tape_backward(opt.master)
                s_out_ref = ttnn.clone(s.value)
                ag.backward([s], [ds_out])
                d_s_i = ctx["s_leaf"].grad
                ctx["s_leaf"].grad = None
                d_z_in = ctx["z_leaf"].grad
                ctx["z_leaf"].grad = None
                d_c = []
                for cl in ctx["c_leaves"]:
                    d_c.append(cl.grad)
                    cl.grad = None
                trunk_grads, trunk_idle = dfolds.tape_backward(opt.master)
                # Free eager trunk outputs & tape pins before fenced TraceScratch capture.
                _dealloc_unique([getattr(s, "value", s), getattr(ctx.get("z_out"), "value", ctx.get("z_out"))])
                ctx["z_out"] = None
                ag.release_pins()
                _gc.collect()
                if not spmd_tracer._hole_ready:
                    from .spmd_trace import (
                        compact_high_dram_dict as _compact_dram_dict,
                        compact_high_dram_tensor as _compact_dram_tensor,
                        dram_compact_threshold_bytes as _dram_compact_thr,
                    )
                    _thr = _dram_compact_thr(dev)
                    s_out_ref = _compact_dram_tensor(dev, s_out_ref, threshold=_thr)
                    ds_out = _compact_dram_tensor(dev, ds_out, threshold=_thr)
                    d_z_in = _compact_dram_tensor(dev, d_z_in, threshold=_thr)
                    d_s_i = _compact_dram_tensor(dev, d_s_i, threshold=_thr)
                    d_c = [_compact_dram_tensor(dev, _dc_i, threshold=_thr) for _dc_i in d_c]
                    _compact_dram_dict(dev, head_grads, threshold=_thr)
                    _compact_dram_dict(dev, trunk_grads, threshold=_thr)
                spmd_tracer.capture_win_pair(
                    ctx["win_key"],
                    levers=levers,
                    winner=winner,
                    dfolds=dfolds,
                    dev_masters=opt.master,
                    s_i_val=ctx["s_val_tr"],
                    z_in_val=ctx["z_val_tr"],
                    c_vals=ctx["c_vals_tr"],
                    m1=ctx["m1"],
                    prev=ctx["prev"],
                    s_out_ref=s_out_ref,
                    ds_out_ref=ds_out,
                    d_s_i_ref=d_s_i,
                    d_z_in_ref=d_z_in,
                    d_c_refs=d_c,
                    trunk_dev_grads_ref=trunk_grads,
                    idle_ref=trunk_idle,
                )
                ttnn.deallocate(s_out_ref)
                ttnn.deallocate(ds_out)
                ctx["submit_next_prefetch"]()
                if ctx.get("seq_cond_state") is not None:
                    ctx["seq_cond_state"].backward(d_s_i)
                elif ctx.get("ds_win_br") is not None:
                    ctx["ds_win_br"].add_grad(ttnn.clone(d_s_i))
                if ctx.get("dc_win_br") is not None:
                    if ctx.get("dc_win_global_bcast"):
                        if int(d_c[0].shape[0]) == 1:
                            ctx["dc_win_br"].add_grad(ag._sum_leading(d_c[0], [1, 1, d_c[0].shape[-1]]))
                        else:
                            ctx["dc_win_br"].add_grad(
                                ttnn.sum(
                                    d_c[0],
                                    dim=-2,
                                    keepdim=True,
                                    compute_kernel_config=ttnn.init_device_compute_kernel_config(
                                        dev.arch(),
                                        math_fidelity=ttnn.MathFidelity.HiFi4,
                                        math_approx_mode=False,
                                        fp32_dest_acc_en=True,
                                        packer_l1_acc=True,
                                    ),
                                )
                            )
                    else:
                        ctx["dc_win_br"].add_grad(ttnn.clone(d_c[0]))
                if ctx.get("pair_cond_state") is not None:
                    ctx["pair_cond_state"].backward(d_z_in)
                elif ctx.get("dz_win_br") is not None:
                    ctx["dz_win_br"].add_grad(ttnn.clone(d_z_in))
                glue_grads = {}
                if glue_saved is not None and dev_win_glue is not None:
                    glue_grads = dev_win_glue.backward(d_s_i, d_c[0], glue_saved, opt.master)
                    ttnn.deallocate(d_s_i)
                    for dcb in d_c:
                        ttnn.deallocate(dcb)
                else:
                    ctx["s_i_br"].add_grad(d_s_i)
                    for cb, dcb in zip(ctx["c_br"], d_c):
                        cb.add_grad(dcb)
                ag.backward([ctx["z_in_pre"]], [d_z_in])
                ttnn.deallocate(d_z_in)
                ctx["br"].backward_ups()
                if ctx.get("cond_br") is not None:
                    ctx["cond_br"].backward_ups()
                merged_g, merged_skip = _merge_trunk_head_grads(trunk_grads, head_grads, ())
                if glue_grads:
                    merged_g, merged_skip = _merge_trunk_head_grads(merged_g, glue_grads, merged_skip)
                if ctx.get("dev_pair_grads"):
                    merged_g, merged_skip = _merge_trunk_head_grads(merged_g, ctx["dev_pair_grads"], merged_skip)
                ctx["traced_dev_grads"] = merged_g
                ctx["traced_free_skip"] = merged_skip
                ctx["traced_idle"] = trunk_idle
                _dealloc_unique([
                    *ctx.get("keep", ()), *ctx.get("m1", ()),
                    *ctx.get("cond_dealloc", ()),
                    ctx["s_i_br"].value, ctx["z_in_pre"].value,
                    *[cb.value for cb in ctx["c_br"]],
                ])
            else:
                mean_total, per_rank_totals, per_rank_terms, per_rank_refs = device_winner_loss_spmd(
                    glue,
                    s if isinstance(s, ag.Tensor) else ag.Tensor(s, requires_grad=True),
                    ctx["rank_bws"],
                    bridge=ctx["br"],
                    ref_terms_list=ctx["rank_refs"],
                    win_indices=ctx["win_indices"],
                    stacked_bw=ctx["stacked_bw"],
                    weights=loss_weights,
                    pool=_get_spmd_pool(),
                    grad_scale=spmd_grad_scale,
                )
                if ctx.get("pair_cond_state") is not None and ctx.get("dz_win_br") is not None and ctx["dz_win_br"].grad is not None:
                    _dz_e = ctx["dz_win_br"].grad
                    ctx["dz_win_br"].grad = None
                    ctx["pair_cond_state"].backward(_dz_e)
                    ttnn.deallocate(_dz_e)
                if glue_saved is not None and dev_win_glue is not None:
                    d_s_i = ctx["s_i_br"].grad
                    ctx["s_i_br"].grad = None
                    d_c0 = ctx["c_br"][0].grad
                    ctx["c_br"][0].grad = None
                    if ctx.get("seq_cond_state") is not None:
                        ctx["seq_cond_state"].backward(d_s_i)
                    elif ctx.get("ds_win_br") is not None:
                        ctx["ds_win_br"].add_grad(ttnn.clone(d_s_i))
                    if ctx.get("dc_win_br") is not None:
                        if ctx.get("dc_win_global_bcast"):
                            if int(d_c0.shape[0]) == 1:
                                ctx["dc_win_br"].add_grad(ag._sum_leading(d_c0, [1, 1, d_c0.shape[-1]]))
                            else:
                                _sum_cfg = ttnn.init_device_compute_kernel_config(
                                    dev.arch(),
                                    math_fidelity=ttnn.MathFidelity.HiFi4,
                                    math_approx_mode=False,
                                    fp32_dest_acc_en=True,
                                    packer_l1_acc=True,
                                )
                                ctx["dc_win_br"].add_grad(
                                    ttnn.sum(d_c0, dim=-2, keepdim=True, compute_kernel_config=_sum_cfg)
                                )
                        else:
                            ctx["dc_win_br"].add_grad(ttnn.clone(d_c0))
                    if ctx.get("cond_br") is not None:
                        ctx["cond_br"].backward_ups()
                    ctx["extra_dev_grads"] = dev_win_glue.backward(d_s_i, d_c0, glue_saved, opt.master)
                    if ctx.get("dev_pair_grads"):
                        ctx["extra_dev_grads"].update(ctx["dev_pair_grads"])
                    _dealloc_unique([d_s_i, d_c0, ctx["s_i_br"].value, *[cb.value for cb in ctx["c_br"]]])
                elif ctx.get("cond_br") is not None:
                    ctx["cond_br"].backward_ups()
                    if ctx.get("dev_pair_grads"):
                        ctx["extra_dev_grads"] = dict(ctx["dev_pair_grads"])
                elif ctx.get("dev_pair_grads"):
                    ctx["extra_dev_grads"] = dict(ctx["dev_pair_grads"])
                _dealloc_unique([*ctx.get("keep", ()), *ctx.get("m1", ()), *ctx.get("cond_dealloc", ())])
                ctx["submit_next_prefetch"]()
            if a.phase_timing:
                ttnn.synchronize_device(dev)
                tb = round(time.time() - _tb0, 5)
                ctx["phase"]["tape_bwd_s"] = tb
                ctx["phase"]["win_plus_bwd_s"] = round(ctx["phase"].get("win_trunk_s", 0.0) + tb, 5)
            mean_terms: dict[str, float | None] = {}
            for _tk in per_rank_terms[0]:
                _vals = [rt[_tk] for rt in per_rank_terms if rt.get(_tk) is not None]
                mean_terms[_tk] = (float(sum(_vals) / len(_vals)) if _vals else None)
            return mean_total, mean_terms, per_rank_refs[0], per_rank_totals

        real = (real_example, real_loss)

    ag.install()
    dfolds = None
    dheads = None
    res_pair = None
    host_glue_params = {}
    _finish_host_glue_sync = lambda: False
    refold_hook = None
    refold_dev_hook = None
    spmd_opt = None
    spmd_tracer = None
    factory_split = None
    dev_win_glue = None
    spmd_prefetcher = None
    proc_pf = None
    live_proc_pf = None
    _pre_encoded_live: list = [None]
    _pre_encode_live_fn: list = [None]
    traced_grad_accum = None
    _static_mb_handoff = [None]
    if a.resident:
        from tt_bio.rfd4.heads import DeviceHeads
        from tt_bio.train.device_optim import DeviceOptimizer, rfd4_device_optimizer
        from tt_bio.train.folds import DeviceFolds, make_rfd4_refold_hook
        from tt_bio.train.spmd_trace import (
            DEVICE_GLUE_WEIGHTS, DeviceWinnerGlue, FactoryStaticSplit,
            SPMDPrefetcher, can_offload_cond_init,
        )

        # Free unrecorded dummy trunk from line 229 before building the single persistent trunk.
        if trunk is not None:
            for _p, _o, _k, t in T.walk_device_weights(trunk):
                ttnn.deallocate(getattr(t, "value", t))
            ag.release_pins()
            ag.forget_parameters()
        state_res = dict(state)
        if real:
            for gn, gp in glue.named_parameters():
                if gp.requires_grad:
                    state_res[f"glue.{gn}"] = gp.detach()
        dfolds = DeviceFolds(state_res, dev)
        with dfolds.recording(device_pack=pack) as sd:
            trunk = E.load_trunk(glue, sd, cfg, training=True, dtype=TD, attn_fp32=a.attn_fp32 == "on", **_trunk_prec_kw)
            trunk.grad_checkpoint = _grad_ckpt
            RB["prewarmed"] = len([m.prewarm(a.n, 1) for m in trimuls(trunk) if hasattr(m, "prewarm")])
            if real:
                dheads = DeviceHeads(glue, dev, state=sd)
                glue._device_heads = dheads
        dfolds.bind(trunk, *([dheads] if dheads is not None else []))
        for spec in dfolds.specs:
            ag.parameter(spec.handle)
        unreached = set(dfolds.unreached())
        folded_names = [nm for nm in dfolds.leaves if nm not in unreached]
        folded_set = set(folded_names)
        if real:
            host_glue_params = {
                f"glue.{gn}": gp for gn, gp in glue.named_parameters()
                if gp.requires_grad and f"glue.{gn}" not in folded_set
            }
        init_w = {nm: dfolds.leaves[nm].detach() for nm in folded_names}
        if cond_reg is not None:
            for nm, cp in cond_reg.named_parameters("cond."):
                host_glue_params[nm] = cp
        init_w.update({nm: p.detach() for nm, p in host_glue_params.items()})
        params = init_w
        if a.freeze:
            fz = next(nm for nm in sorted(params) if a.freeze in nm)
            if fz in dfolds.leaves:
                dfolds.leaves[fz].requires_grad_(False)
            if fz in host_glue_params:
                host_glue_params[fz].requires_grad_(False)
            print(json.dumps(dict(frozen=fz)), flush=True)
        # Under SPMD --spmd-dev-prep with suspend/reuse win_pre (1 taped conditioning tensor),
        # move the 6 dense winner glue projections onto device so their grads are sharded per-chip
        # (CCL-reduced across all chips) and never synced back to host CPU.
        use_dev_win_glue = bool(
            real and spmd_mesh_shape is not None and a.spmd_dev_prep
            and not a.freeze and a.win_pre in ("suspend", "reuse")
            and can_offload_cond_init(glue)
            and all(w in host_glue_params for w in DEVICE_GLUE_WEIGHTS)
        )
        if use_dev_win_glue:
            for w_nm in DEVICE_GLUE_WEIGHTS:
                host_glue_params.pop(w_nm, None)
        names = list(params)
        max_depth = (max(depths_seq) if depths_seq else
                     (a.depth_override if a.depth_override > 0 else
                      (max(int(b[2]["depth"]) for b in batches) if a.batch else
                       (max(live_bridge.recycle_depth(s) for s in range(max(1, a.steps)))
                        if live_bridge is not None else a.depth))))
        cyc = {nm: "depth-1 draws feed a zero state into the cycle projection; trains at depth >= 2"
               for nm in names if "cycle" in nm and max_depth < 2}
        ax = None
        if world > 1 and spmd_mesh_shape is None:
            from tt_bio.train.launcher import ProcessAxis
            ax = ProcessAxis(name="dp", device_ids=tuple(range(world)), dp_rank=rank, run=a.dp_run)
        ema_d = None if a.ema_decay < 0 else a.ema_decay
        from tt_bio.train.optim import make_lr_schedule
        from tt_bio.train.rfd4_objective import MUON_EXCLUDE as _MUON_EXCL_BASE
        adam_wu = a.warmup_steps if a.adam_warmup_steps < 0 else a.adam_warmup_steps
        muon_wu = a.warmup_steps if a.muon_warmup_steps < 0 else a.muon_warmup_steps
        lr_sched = (
            make_lr_schedule(a.lr, schedule=a.lr_schedule, warmup_steps=adam_wu,
                             total_steps=a.steps, min_lr=a.min_lr)
            if (a.lr_schedule != "constant" or adam_wu > 0) else None
        )
        muon_sched = (
            make_lr_schedule(a.lr, schedule=a.lr_schedule, warmup_steps=muon_wu,
                             total_steps=a.steps, min_lr=a.min_lr)
            if (a.lr_schedule != "constant" or muon_wu > 0 or adam_wu != muon_wu) else None
        )
        extra_excl = tuple(p.strip() for p in a.muon_exclude_extra.split(",") if p.strip())
        muon_excl = _MUON_EXCL_BASE + extra_excl if extra_excl else None
        if a.optimizer == "adamw":
            opt = DeviceOptimizer(init_w, dev, lr=a.lr, clip_norm=1.0, weight_decay=0.0,
                                  schedule=lr_sched, muon=None, ema_decay=ema_d, ns_mode=a.ns_mode)
        else:
            opt = rfd4_device_optimizer(init_w, dev, lr=a.lr, schedule=lr_sched,
                                        muon_schedule=muon_sched, muon_exclude=muon_excl,
                                        ema_decay=ema_d, ns_mode=a.ns_mode)
        spmd_opt = None
        if spmd_mesh_shape is not None:
            from tt_bio.train.spmd_rfd4 import SPMDZero1Step
            _pair_dev_grad_names = (
                {
                    "glue.pair_repr_builder.init_repr_factory.linear_out.weight",
                    "glue.pair_repr_builder.init_repr_factory.ln_out.weight",
                }
                if (real and a.cand_pair == "card" and a.win_pair == "card")
                else set()
            )
            spmd_opt = SPMDZero1Step(
                opt, init_w, dev,
                full_shape=full_mesh_shape,
                replicated_names=set(host_glue_params) - _pair_dev_grad_names,
                use_zero1_muon=a.spmd_zero1,
                num_links=max(1, int(a.ccl_num_links)),
            )
        if real and a.cand_pair == "card" and a.win_pair == "card":
            from tt_bio.train.rfd4_pair import ResidentPairBuilder
            res_pair = ResidentPairBuilder(glue.pair_repr_builder, dev)
        if real and spmd_mesh_shape is not None and a.spmd_dev_prep and can_offload_cond_init(glue):
            factory_split = FactoryStaticSplit(glue)
            if use_dev_win_glue:
                dev_win_glue = DeviceWinnerGlue(glue, factory_split, dev, tracer=spmd_tracer)
            spmd_prefetcher = SPMDPrefetcher(
                factory_split,
                res_pair=res_pair,
                cond_reg=cond_reg,
                prefetch_depth=max(1, int(a.prefetch_depth)),
                live_bridge=live_bridge,
            )
            # Cap PyTorch intra-op OpenMP threads cleanly so 4-thread per-rank encode_static,
            # 28 DataLoader workers, and 8-stream xhost TCP do not oversubscribe CPU cores.
            _max_torch_thr = int(os.environ.get("TT_BIO_TORCH_THREADS", "8") or 8)
            if _max_torch_thr > 0 and torch.get_num_threads() > _max_torch_thr:
                torch.set_num_threads(_max_torch_thr)
        refold_hook = make_rfd4_refold_hook(
            trunk, glue if real else None,
            host_glue_params=host_glue_params,
            pair_card_ref=(card_pair if (real and a.cand_pair == "card" and res_pair is None) else None),
            device=dev,
        )
        if use_spmd_trace:
            from tt_bio.train.spmd_trace import SPMDMeshTracer
            _hole_mib = int(getattr(a, "trace_hole_mib", 0) or 0)
            if _hole_mib <= 0:
                _hole_mib = 1850 if int(a.micro_bs) >= 4 else 1600
            spmd_tracer = SPMDMeshTracer(dev, enabled=True, hole_per_bank=_hole_mib << 20)
            if dev_win_glue is not None:
                dev_win_glue.tracer = spmd_tracer
            if a.serial_accum > 1 and spmd_opt is not None and env_flag("TT_BIO_TRACED_ACCUM", True):
                traced_grad_accum = _TracedGradAccum(spmd_tracer)
            refold_dev_hook = make_rfd4_refold_hook(
                trunk, glue if real else None,
                host_glue_params=None,
                pair_card_ref=None,
                device=dev,
                in_place=True,
                sync_host=False,
            )
        if (
            real
            and live_bridge is None
            and spmd_prefetcher is not None
            and res_pair is not None
            and dev_win_glue is not None
            and a.k == 1
            and batches
            and len(batches) <= 512
            and env_flag("TT_BIO_PROC_PREFETCH", True)
        ):
            try:
                from tt_bio.train.spmd_rfd4 import WINNER_SMALL_KEYS as _PROC_WIN_KEYS
                _win_k = set(_PROC_WIN_KEYS)
                # Include any keys read by dynamic (trainable) cf/ir creators so zero-copy
                # rank_bts views sliced from stacked_bw satisfy cand_conds_and_s0_device & dev_win_glue.
                factory_split.ensure_probed(batches[0][1])
                _dyn_proxy = _KeyTrackingDict(batches[0][1])
                with torch.no_grad(), torch.random.fork_rng(devices=[]):
                    factory_split.cf.eval_dynamic(_dyn_proxy, grad=False)
                    factory_split.ir.eval_dynamic(_dyn_proxy, grad=False)
                _win_k.update(_dyn_proxy.accessed)
                _win_k.add("padding_mask")
                if cond_reg is not None and all(ch.spec.extractor is None for ch in cond_reg._channels.values()):
                    _win_k.update(cond_reg.names)
                proc_pf = _StaticPoolProcessPrefetcher(
                    factory_split=factory_split,
                    res_pair=res_pair,
                    cond_reg=cond_reg,
                    batch_pool=[it[1] for it in batches],
                    world=world,
                    mbs=int(a.micro_bs),
                    host_world=host_world,
                    host_rank=host_rank,
                    win_keys=_win_k,
                )
                proc_pf.submit(0)
            except Exception as _pf_exc:
                import sys as _sys_w
                print(f"[rfd4_run] proc_pf disabled (fallback to in-process): {_pf_exc}", file=_sys_w.stderr, flush=True)
                proc_pf = None
        if live_bridge is not None and live_bridge.ae_encoder is not None:
            if spmd_tracer is not None and hasattr(live_bridge.ae_encoder, "attach_tracer"):
                live_bridge.ae_encoder.attach_tracer(spmd_tracer)
            if getattr(live_bridge.ae_encoder, "backend", None) == "device" and hasattr(live_bridge.ae_encoder, "_ensure_loaded"):
                # Preload frozen AE weights on device before SPMDMeshTracer allocates its DRAM hole
                # and before background prefetch calls prepare_encode().
                live_bridge.ae_encoder._ensure_loaded()

        _pending_hg_sync: list = []
        _pending_hg_ev = None

        def _enqueue_host_glue_sync() -> bool:
            nonlocal _pending_hg_sync, _pending_hg_ev
            if not host_glue_params:
                return False
            from tt_bio.train.mesh_dp import mesh_world, read_rep0
            mw = mesh_world(dev)
            with torch.no_grad():
                if mw > 1:
                    pending = []
                    for name, p in host_glue_params.items():
                        dm = opt.master.get(name)
                        if dm is None:
                            continue
                        s0 = ttnn.get_device_tensors(dm)[0]
                        pending.append((p, ttnn.from_device(s0, blocking=False)))
                    if pending:
                        _pending_hg_sync = pending
                        _pending_hg_ev = ttnn.record_event(dev) if hasattr(ttnn, "record_event") else None
                        return True
                else:
                    for name, p in host_glue_params.items():
                        dm = opt.master.get(name)
                        if dm is None:
                            continue
                        arr = read_rep0(dm).float().reshape(p.shape).to(p.dtype)
                        p.copy_(arr)
            return False

        def _finish_host_glue_sync() -> bool:
            nonlocal _pending_hg_sync, _pending_hg_ev
            if not _pending_hg_sync:
                return False
            if _pending_hg_ev is not None:
                ttnn.event_synchronize(_pending_hg_ev)
                _pending_hg_ev = None
            else:
                ttnn.synchronize_device(dev)
            with torch.no_grad():
                for p, h in _pending_hg_sync:
                    p.copy_(ttnn.to_torch(h).float().reshape(p.shape).to(p.dtype))
            _pending_hg_sync = []
            return True

        def _sync_host_glue_params() -> bool:
            _enqueue_host_glue_sync()
            return _finish_host_glue_sync()

        if real and a.cand_pair == "card" and res_pair is None:
            pair_card()
    else:
        build()
        unreached = set(folds.unreached())   # one autograd pass over every fold; never inside a per-leaf loop
        every = folds.params()
        params = {nm: p for nm, p in every.items() if nm not in unreached}
        if real:
            params.update(host_params(glue, "glue."))
        if cond_reg is not None:
            params.update(cond_reg.host_params("cond."))
        if a.freeze:
            fz = next(nm for nm in sorted(params) if a.freeze in nm)
            folds.leaves[fz].requires_grad_(False)
            build()
            print(json.dumps(dict(frozen=fz)), flush=True)
        names = list(params)
        max_depth = (max(depths_seq) if depths_seq else
                     (a.depth_override if a.depth_override > 0 else
                      (max(int(b[2]["depth"]) for b in batches) if a.batch else
                       (max(live_bridge.recycle_depth(s) for s in range(max(1, a.steps)))
                        if live_bridge is not None else a.depth))))
        cyc = {nm: "depth-1 draws feed a zero state into the cycle projection; trains at depth >= 2"
               for nm in names if "cycle" in nm and max_depth < 2}
        ax = None
        if world > 1:
            from tt_bio.train.launcher import ProcessAxis
            ax = ProcessAxis(name="dp", device_ids=tuple(range(world)), dp_rank=rank, run=a.dp_run)
        ema_d = None if a.ema_decay < 0 else a.ema_decay
        from tt_bio.train.optim import make_lr_schedule
        from tt_bio.train.rfd4_objective import MUON_EXCLUDE as _MUON_EXCL_BASE
        adam_wu = a.warmup_steps if a.adam_warmup_steps < 0 else a.adam_warmup_steps
        muon_wu = a.warmup_steps if a.muon_warmup_steps < 0 else a.muon_warmup_steps
        lr_sched = (
            make_lr_schedule(a.lr, schedule=a.lr_schedule, warmup_steps=adam_wu,
                             total_steps=a.steps, min_lr=a.min_lr)
            if (a.lr_schedule != "constant" or adam_wu > 0) else None
        )
        muon_sched = (
            make_lr_schedule(a.lr, schedule=a.lr_schedule, warmup_steps=muon_wu,
                             total_steps=a.steps, min_lr=a.min_lr)
            if (a.lr_schedule != "constant" or muon_wu > 0 or adam_wu != muon_wu) else None
        )
        extra_excl = tuple(p.strip() for p in a.muon_exclude_extra.split(",") if p.strip())
        muon_excl = _MUON_EXCL_BASE + extra_excl if extra_excl else None
        use_muon = a.optimizer == "muon" or (a.optimizer == "auto" and bool(a.curve_dump))
        if use_muon:
            # Upstream's step: Muon + Adam, per-group clip 1.0 (rfd4_objective.update_rule). Plain
            # AdamW read 11 % above upstream from step 7 on the first graded leg; that gap was the optimizer.
            from tt_bio.train.rfd4_objective import update_rule
            opt = update_rule(dict(params), lr=a.lr, schedule=lr_sched,
                              muon_schedule=muon_sched, muon_exclude=muon_excl,
                              data_parallel=ax, shard=a.shard, ema_decay=ema_d)
        else:
            opt = AdamW(dict(params), lr=a.lr, schedule=lr_sched, clip_norm=1.0, weight_decay=0.0,
                        data_parallel=ax, shard=a.shard, ema_decay=ema_d)
    ckpt_opt = spmd_opt if (a.resident and spmd_opt is not None) else opt
    start = 0
    if a.resume:
        start = int(load_adapter(a.resume, dict(params), dev, opt=ckpt_opt)["step"])
        if int(getattr(a, "additional_steps", 0) or 0) > 0:
            a.steps = start + int(a.additional_steps)
            if a.lr_schedule != "constant":
                import dataclasses as _dc
                from tt_bio.train.optim import make_lr_schedule as _mk_sched
                _adam_wu = a.warmup_steps if a.adam_warmup_steps < 0 else a.adam_warmup_steps
                _muon_wu = a.warmup_steps if a.muon_warmup_steps < 0 else a.muon_warmup_steps
                opt.schedule = _mk_sched(a.lr, schedule=a.lr_schedule, warmup_steps=_adam_wu,
                                         total_steps=a.steps, min_lr=a.min_lr)
                if getattr(opt, "muon", None) is not None and opt.muon.schedule is not None:
                    opt.muon = _dc.replace(
                        opt.muon,
                        schedule=_mk_sched(a.lr, schedule=a.lr_schedule, warmup_steps=_muon_wu,
                                           total_steps=a.steps, min_lr=a.min_lr),
                    )
        if live_bridge is not None and start > 0:
            if getattr(a, "resume_no_skip_data", False):
                live_bridge._step_counter = int(start)
            else:
                live_bridge.advance_to(start, world=world)
        if a.resident:
            dfolds.refold(opt.master, on_refold=refold_hook)
        else:
            build()
        if host_ring is not None:
            if a.resident:
                _res_md = spmd_opt.master_digest() if spmd_opt is not None else opt.master_digest()
            else:
                _res_md = hashlib.sha256(b"".join(opt.master[k].tobytes() for k in sorted(opt.master))).hexdigest()[:16]
            host_ring.check_equal(bytes.fromhex(_res_md))
            print(json.dumps(dict(resumed_consensus_ok=True, resume_step=start, resume_digest=_res_md,
                                  host_rank=host_rank, host_world=host_world)), flush=True)
        if a.steps <= start:
            print(json.dumps(dict(resume_noop=True, resume_step=start, target_steps=a.steps)), flush=True)
    if (
        real
        and live_bridge is not None
        and bool(a.data_loader)
        and spmd_prefetcher is not None
        and res_pair is not None
        and dev_win_glue is not None
        and a.k == 1
        and a.steps > start
        and env_flag("TT_BIO_LIVE_PROC_PREFETCH", True)
    ):
        _use_dev_ae_lp = bool(
            live_bridge.ae_encoder is not None
            and getattr(live_bridge.ae_encoder, "backend", None) == "device"
        )
        _use_partial_lp = bool(_use_dev_ae_lp and env_flag("TT_BIO_PARTIAL_BG", True))
        if (not _use_dev_ae_lp) or _use_partial_lp:
            try:
                from tt_bio.train.spmd_rfd4 import WINNER_SMALL_KEYS as _LP_WIN_KEYS
                _win_k = set(_LP_WIN_KEYS)
                _first_raw = live_bridge.peek_first()
                if _use_partial_lp:
                    _probe_bt = live_bridge.prepare_many([("probe", _first_raw, 0, 0)], partial_corrupt=True)["entries"][0]["result"][1]
                else:
                    _probe_bt = live_bridge.adapt_batch(_first_raw, step=0, example_idx=0)[1]
                factory_split.ensure_probed(_probe_bt)
                _dyn_proxy = _KeyTrackingDict(_probe_bt)
                with torch.no_grad(), torch.random.fork_rng(devices=[]):
                    factory_split.cf.eval_dynamic(_dyn_proxy, grad=False)
                    factory_split.ir.eval_dynamic(_dyn_proxy, grad=False)
                _win_k.update(_dyn_proxy.accessed)
                _win_k.add("padding_mask")
                if cond_reg is not None and all(ch.spec.extractor is None for ch in cond_reg._channels.values()):
                    _win_k.update(cond_reg.names)
                _ae_prep_cfg = None
                if _use_partial_lp:
                    _ae_inner = getattr(live_bridge.ae_encoder, "_encoder", None)
                    if _ae_inner is not None and hasattr(_ae_inner, "folded") and hasattr(_ae_inner, "dev"):
                        _enc = _ae_inner.dev["encoder"]
                        _ae_prep_cfg = {
                            "emb": {k: v.detach().cpu() for k, v in _ae_inner.folded["encoder"]["emb"].items()},
                            "n_feat": int(_enc.n_feat),
                            "f_pad": int(_enc.f_pad),
                            "bf16_io": bool(getattr(_enc, "_bf16_io", False)),
                            "fast_dev": bool(_enc._fast_dev),
                            "mesh_world": int(world),
                        }
                live_proc_pf = _LiveProcessPrefetcher(
                    factory_split=factory_split,
                    res_pair=res_pair,
                    cond_reg=cond_reg,
                    sample_bt=_probe_bt,
                    data_loader_spec=a.data_loader,
                    world=world,
                    mbs=int(a.micro_bs),
                    serial_accum=int(a.serial_accum),
                    host_world=host_world,
                    host_rank=host_rank,
                    win_keys=_win_k,
                    seed=a.seed,
                    exploration_k=a.k,
                    latent_dim=live_bridge.latent_dim,
                    sample_ae_noise=bool(a.ae_noise),
                    cycle=bool(live_bridge.cycle),
                    depth_override=a.depth_override,
                    resume_start=int(start),
                    resume_no_skip_data=bool(getattr(a, "resume_no_skip_data", False)),
                    mode=("partial_ae" if _use_partial_lp else "live"),
                    ae_prep_cfg=_ae_prep_cfg,
                    prefetch_depth=max(1, int(a.prefetch_depth)),
                    shard_offset=int(shard_tracker.shard_offset),
                    epoch_start_step=int(shard_tracker.epoch_start_step),
                )
                # Release parent's idle DataLoader iterator now that worker owns DataLoader streaming.
                live_bridge._iter = None
                live_bridge._raw_queue.clear()
                _first_ms = int(start) * int(a.serial_accum)
                _total_ms = int(a.steps) * int(a.serial_accum)
                for _s0 in range(_first_ms, min(_first_ms + live_proc_pf.prefetch_depth, _total_ms)):
                    live_proc_pf.submit(_s0)
            except Exception as _lpf_exc:
                import sys as _sys_w
                print(f"[rfd4_run] live_proc_pf disabled (fallback to in-process): {_lpf_exc}", file=_sys_w.stderr, flush=True)
                live_proc_pf = None
                if getattr(live_bridge.dataloader, "_is_probe_only", False) and a.data_loader:
                    live_bridge.dataloader = load_dataloader_factory(a.data_loader)
                    live_bridge._iter = None
                    live_bridge._raw_queue.clear()
    ck = Checkpointer(a.out, every=a.save_every or 10**9, keep=a.keep or (2 if a.save_every else 10))
    seen = []   # losses this process logged, for --pin-spike
    if a.exempt == "default":
        for nm, why in UPSTREAM_EXEMPT.items():
            if nm in params:
                cyc[nm] = why
    elif a.exempt:
        for ln in open(a.exempt):
            if ln.strip() and not ln.startswith("#"):
                nm, why = ln.rstrip("\n").split("\t", 1)
                cyc[nm] = why
    cov = GradientCoverage(names, exempt=cyc, where="r4t-step trunk: ",
                           **({"steps": a.cover_steps} if a.cover_steps else {}))
    threading.Thread(target=sample, daemon=True).start()
    clog = None
    if a.curve_dump:
        from tt_bio.train.rfd4_objective import UPDATE_RULE as RO_RULE
        clog = CurveLog(os.path.expanduser(a.curve_out), cplan, "ours",
                        meta={"sha": os.environ.get("TT_BIO_SHA", ""), "card": card,
                              "dump_dir": cdir, "dtype": str(trunk.dtype), **RO_RULE,
                              "levers": sorted(levers) if isinstance(levers, (set, list, tuple))
                              else str(levers), "device": "tenstorrent", "k": a.k, "n": a.n},
                        start=start)
    mlog = None
    if a.metrics_jsonl:
        from tt_bio.train.rfd4_data import MetricsLogger
        mlog = MetricsLogger(os.path.expanduser(a.metrics_jsonl))
    if env_flag("TT_BIO_GC_FREEZE", True):
        # Freeze immortal model/dataset/TTNN objects out of cyclic Gen-2 GC traversal so
        # steady-state GC pauses drop from ~1.0 s (every ~9 steps) to < 2 ms.
        _freeze_steady_gc()
    exit_code = 0
    _is_elastic_ring = False
    if host_ring is not None:
        from tt_bio.train.xhost import ElasticRingReducer as _ElasticRingReducer
        _is_elastic_ring = isinstance(host_ring, _ElasticRingReducer)
    force_post_shrink_consensus = False
    cumulative_examples = 0

    def _handle_elastic_shrink(step_idx_0based: int, reason: str, exclude_ids: tuple[str, ...] = ()):
        nonlocal host_rank, host_world, force_post_shrink_consensus
        from tt_bio.train.xhost import compute_elastic_examples

        old_hw = host_world
        ev = host_ring.shrink(
            step=step_idx_0based + 1,
            opt_step=int(opt.steps),
            reason=reason,
            exclude_ids=exclude_ids,
        )
        host_rank = host_ring.rank
        host_world = host_ring.world
        if spmd_opt is not None:
            spmd_opt.rescale_for_hosts(old_hw, host_world)
        _next_ms = (step_idx_0based + 1) * int(a.serial_accum)
        _total_ms = int(a.steps) * int(a.serial_accum)
        shard_tracker.on_shrink(_next_ms, host_rank, host_world)
        _pre_encoded_live[0] = None
        _static_mb_handoff[0] = None
        if spmd_prefetcher is not None:
            spmd_prefetcher.clear()
        if live_proc_pf is not None:
            live_proc_pf.reconfigure(
                host_rank, host_world, shard_tracker.shard_offset, shard_tracker.epoch_start_step,
            )
            for _s0 in range(_next_ms, min(_next_ms + live_proc_pf.prefetch_depth, _total_ms)):
                live_proc_pf.submit(_s0)
        if proc_pf is not None:
            proc_pf.reconfigure(
                host_rank, host_world, shard_tracker.shard_offset, shard_tracker.epoch_start_step,
            )
            for _s0 in range(_next_ms, min(_next_ms + proc_pf.prefetch_depth, _total_ms)):
                proc_pf.submit(_s0)
        force_post_shrink_consensus = True
        ev["examples_this_step"] = compute_elastic_examples(world, a.micro_bs, a.serial_accum, host_world)
        print(json.dumps(ev), flush=True)
        if mlog is not None:
            mlog.log_event(ev)
        return ev

    def _elastic_check_equal(payload: bytes, step_idx_0based: int) -> None:
        from tt_bio.train.xhost import RingPeerError, _classify_peer_error

        if host_ring is None or host_ring.world <= 1 or a.break_spmd_reduce:
            return
        try:
            host_ring.check_equal(payload)
        except RingPeerError as _pe:
            if not _is_elastic_ring:
                raise
            _handle_elastic_shrink(step_idx_0based, _classify_peer_error(_pe))
            if host_ring.world > 1:
                host_ring.check_equal(payload)

    try:
        for step in range(start, a.steps):
            # Only drain at step == start (or when phase-timing); subsequent steps already
            # finish with an end-of-step synchronize_device(dev), avoiding a redundant GIL-holding barrier.
            if step == start or a.phase_timing or not a.resident:
                ttnn.synchronize_device(dev)
            base = used()
            c0 = len(clk)
            t0 = time.time()
            mark("fwd")
            extra = {}
            ctx = None
            acc_dev_grads = None
            acc_free_skip = ()
            acc_idle = set()
            if a.serial_accum > 1 and a.resident and spmd_mesh_shape is None:
                # Exact 1-chip serial-sum reference over M consecutive batches for G5 parity grading.
                losses_acc = []
                terms_acc, ref_acc, wins_acc, names_acc = None, None, [], []
                for m_idx in range(a.serial_accum):
                    use(step * a.serial_accum + m_idx, depth_step=step)
                    s_m, z_m, ctx_m = real[0](True) if real else (*one_example(step * a.serial_accum + m_idx, True), None)
                    close_rec()
                    ttnn.synchronize_device(dev)
                    if m_idx == 0:
                        retained = used() - base
                    if real:
                        l_m, tm_m, rf_m = real[1](s_m, ctx_m)
                        losses_acc.append(float(l_m))
                        wins_acc.append(ctx_m["win"])
                        names_acc.append(cur["name"])
                        if m_idx == 0:
                            terms_acc, ref_acc = tm_m, rf_m
                    else:
                        st_m = s_m if isinstance(s_m, ag.Tensor) else ag.Tensor(s_m)
                        losses_acc.append(float((ttnn.to_torch(st_m.value).float().reshape(Cs.shape) * Cs).sum() / numel))
                        ag.backward([st_m], [seed_s])
                    ttnn.synchronize_device(dev)
                    dg_m, id_m = dfolds.tape_backward(opt.master)
                    ag.release_pins()
                    acc_idle.update(id_m)
                    if acc_dev_grads is None:
                        acc_dev_grads = dg_m
                    else:
                        for k_g, v_g in dg_m.items():
                            if k_g in acc_dev_grads and acc_dev_grads[k_g] is not None:
                                prev_g = acc_dev_grads[k_g]
                                acc_dev_grads[k_g] = ttnn.add(prev_g, v_g)
                                ttnn.deallocate(prev_g)
                                ttnn.deallocate(v_g)
                            else:
                                acc_dev_grads[k_g] = v_g
                    del s_m, z_m
                t1 = t2 = time.time()
                after_bwd = used()
                loss = float(sum(losses_acc) / len(losses_acc))
                s = z = st = None
                if real:
                    extra = dict(
                        serial_accum=a.serial_accum, batch=names_acc[0], batches=names_acc,
                        winner=wins_acc[0], winners=wins_acc, depth_upstream=cur["depth"],
                        depth_used=cur["depth"], terms=terms_acc, upstream_terms=ref_acc,
                    )
            elif a.serial_accum > 1 and a.resident and spmd_mesh_shape is not None:
                # Device-resident gradient accumulation on SPMD MeshDevice: run A micro-steps
                # accumulating fp32 gradients on device (and host_glue_params on CPU) before a
                # single intra-Galaxy CCL + cross-Galaxy host_ring + Muon/Adam/EMA step.
                from tt_bio.train.mesh_dp import read_sharded as _read_sharded_acc
                losses_acc = []
                per_rank_losses_acc = []
                terms_acc, ref_acc, meta0 = None, None, None
                wins_acc, names_acc = [], []
                phase_acc: dict[str, float] = {}
                fwd_acc_s = 0.0
                bwd_acc_s = 0.0
                extra_mem = 0
                acc_dev_grads = {}
                use_traced_accum_step = False
                total_micro = a.steps * a.serial_accum
                for m_idx in range(a.serial_accum):
                    m_step = step * a.serial_accum + m_idx
                    _tf0 = time.time()
                    if real:
                        s_m, z_m, ctx_m = real_example_spmd(
                            m_step, depth_step=step, total_micro_steps=total_micro,
                        )
                        close_rec()
                        if a.phase_timing:
                            ttnn.synchronize_device(dev)
                        _tf1 = time.time()
                        fwd_acc_s += _tf1 - _tf0
                        if m_idx == 0:
                            retained = used() - base
                        l_m, tm_m, rf_m, pr_l_m = real_loss_spmd(s_m, ctx_m)
                        if a.phase_timing:
                            ttnn.synchronize_device(dev)
                        extra_mem = max(extra_mem, used())
                        losses_acc.append(float(l_m))
                        per_rank_losses_acc.extend(round(x, 6) for x in pr_l_m)
                        wins_acc.append(ctx_m["win_indices"][0])
                        names_acc.append(ctx_m["rank_names"][0])
                        if m_idx == 0:
                            terms_acc, ref_acc, meta0 = tm_m, rf_m, ctx_m["rank_metas"][0]
                        if a.phase_timing and ctx_m.get("phase"):
                            for pk, pv in ctx_m["phase"].items():
                                if isinstance(pv, (int, float)):
                                    phase_acc[pk] = round(phase_acc.get(pk, 0.0) + float(pv), 5)
                        if "traced_dev_grads" in ctx_m:
                            dg_m = ctx_m.pop("traced_dev_grads")
                            free_skip_m = set(ctx_m.pop("traced_free_skip", ()))
                            id_m = ctx_m.pop("traced_idle", [])
                        else:
                            dg_m, id_m = dfolds.tape_backward(opt.master)
                            ag.release_pins()
                            free_skip_m = set()
                            extra_g = ctx_m.pop("extra_dev_grads", None)
                            if extra_g:
                                for kg, gg in extra_g.items():
                                    if kg in dg_m:
                                        sg = ttnn.add(dg_m[kg], gg)
                                        ttnn.deallocate(dg_m[kg])
                                        ttnn.deallocate(gg)
                                        dg_m[kg] = sg
                                    else:
                                        dg_m[kg] = gg
                        if a.phase_timing:
                            ttnn.synchronize_device(dev)
                        bwd_acc_s += time.time() - _tf1
                    else:
                        s_m, z_m = one_example(m_step, True)
                        close_rec()
                        ttnn.synchronize_device(dev)
                        _tf1 = time.time()
                        fwd_acc_s += _tf1 - _tf0
                        if m_idx == 0:
                            retained = used() - base
                        st_m = s_m if isinstance(s_m, ag.Tensor) else ag.Tensor(s_m)
                        s_all = _read_sharded_acc(st_m.value, dev).float().reshape(world, *Cs.shape)
                        losses_acc.append(float(((s_all * Cs.unsqueeze(0)).sum(dim=(1, 2, 3)) / numel).mean()))
                        ag.backward([st_m], [seed_s])
                        ttnn.synchronize_device(dev)
                        dg_m, id_m = dfolds.tape_backward(opt.master)
                        ag.release_pins()
                        free_skip_m = set()
                        ttnn.synchronize_device(dev)
                        bwd_acc_s += time.time() - _tf1
                    acc_idle = set(id_m) if m_idx == 0 else (acc_idle & set(id_m))
                    if m_idx == 0:
                        use_traced_accum_step = bool(
                            traced_grad_accum is not None and traced_grad_accum.ready(dg_m, free_skip_m)
                        )
                    if use_traced_accum_step:
                        traced_grad_accum.accumulate(m_idx, dg_m, free_skip_m)
                    else:
                        for k_g, v_g in dg_m.items():
                            if v_g is None:
                                continue
                            if k_g in acc_dev_grads and acc_dev_grads[k_g] is not None:
                                prev_g = acc_dev_grads[k_g]
                                acc_dev_grads[k_g] = ttnn.add(prev_g, v_g)
                                ttnn.deallocate(prev_g)
                                if k_g not in free_skip_m:
                                    ttnn.deallocate(v_g)
                            else:
                                # Clone trace-owned buffers so the next micro-step replay cannot overwrite them.
                                acc_dev_grads[k_g] = ttnn.clone(v_g) if k_g in free_skip_m else v_g
                    del s_m, z_m
                    if (
                        not use_traced_accum_step
                        and spmd_tracer is not None
                        and spmd_tracer.enabled
                        and not spmd_tracer._hole_ready
                        and acc_dev_grads
                    ):
                        from .spmd_trace import compact_high_dram_dict as _compact_dram_dict
                        _compact_dram_dict(dev, acc_dev_grads)
                if use_traced_accum_step:
                    acc_dev_grads, acc_free_skip = traced_grad_accum.finish_step()
                if a.phase_timing:
                    ttnn.synchronize_device(dev)
                t1 = t0 + fwd_acc_s
                t2 = t1 + bwd_acc_s
                after_bwd = used()
                loss = float(sum(losses_acc) / len(losses_acc))
                s = z = st = None
                if real:
                    _up_w0 = int(meta0["winners"][0]) if (meta0 and len(meta0.get("winners", ()))) else -1
                    extra = dict(
                        serial_accum=a.serial_accum, dev_after_heads_B=extra_mem,
                        batch=names_acc[0], batches=names_acc,
                        winner=wins_acc[0], winners=wins_acc,
                        upstream_winner=(None if _up_w0 < 0 else _up_w0),
                        depth_upstream=cur["depth"], depth_used=cur["depth"],
                        per_rank_losses=per_rank_losses_acc,
                        terms=terms_acc, upstream_terms=ref_acc,
                        **({"phase": phase_acc} if a.phase_timing else {}),
                    )
                else:
                    extra = dict(serial_accum=a.serial_accum)
            elif spmd_mesh_shape is not None and real:
                s, z, ctx = real_example_spmd(step)
                close_rec()
                if a.phase_timing:
                    ttnn.synchronize_device(dev)
                t1 = time.time()
                mark("heads_bwd")
                retained = used() - base
                loss, terms, ref, per_rank_losses = real_loss_spmd(s, ctx)
                if a.phase_timing:
                    ttnn.synchronize_device(dev)
                extra_mem = used()
                st = s
                _up_w0 = int(ctx["rank_metas"][0]["winners"][0]) if len(ctx["rank_metas"][0].get("winners", ())) else -1
                extra = dict(
                    dev_after_heads_B=extra_mem, batch=ctx["rank_names"][0],
                    winner=ctx["win_indices"][0], winners=ctx["win_indices"],
                    upstream_winner=(None if _up_w0 < 0 else _up_w0),
                    depth_upstream=ctx["step_depth"], depth_used=ctx["step_depth"],
                    per_rank_losses=[round(x, 6) for x in per_rank_losses],
                    terms=terms, upstream_terms=ref,
                    **({"phase": ctx["phase"]} if a.phase_timing else {}),
                )
            elif real:
                use(step * (world * host_world) + host_rank * world + rank, depth_step=step)
                s, z, ctx = real[0](True)
                close_rec()
                ttnn.synchronize_device(dev)
                t1 = time.time()
                mark("heads_bwd")
                retained = used() - base
                loss, terms, ref = real[1](s, ctx)
                ttnn.synchronize_device(dev)
                extra_mem = used()
                st = s
                _up_w = int(cur["meta"]["winners"][0]) if len(cur["meta"].get("winners", ())) else -1
                extra = dict(dev_after_heads_B=extra_mem, batch=cur["name"], winner=ctx["win"],
                             upstream_winner=(None if (a.curve_dump or _up_w < 0) else _up_w),
                             depth_upstream=cur["depth"], depth_used=cur["depth"],
                             terms=terms, upstream_terms=ref, **({"phase": ctx["phase"]} if a.phase_timing else {}))
            else:
                s, z = one_example(step if spmd_mesh_shape is not None else (step * (world * host_world) + host_rank * world + rank), True)
                close_rec()
                ttnn.synchronize_device(dev)
                t1 = time.time()
                mark("heads_bwd")
                retained = used() - base
                st = s if isinstance(s, ag.Tensor) else ag.Tensor(s)
                if spmd_mesh_shape is not None:
                    from tt_bio.train.mesh_dp import read_sharded
                    s_all = read_sharded(st.value, dev).float().reshape(world, *Cs.shape)
                    loss = float(((s_all * Cs.unsqueeze(0)).sum(dim=(1, 2, 3)) / numel).mean())
                else:
                    loss = float((ttnn.to_torch(st.value).float().reshape(Cs.shape) * Cs).sum() / numel)
                ag.backward([st], [seed_s])
            if acc_dev_grads is None:
                if not real:
                    ttnn.synchronize_device(dev)
                t2 = time.time()
                after_bwd = used()
            if a.grad_dump and a.brk:
                walked = {p: t for p, _o, _k, t in T.walk_device_weights(trunk)}
                cut = next(p for p in walked if p.endswith("q_w"))
                folds.sources.pop(id(walked[cut]))
                extra["dropped"] = cut
            if a.resident:
                mark("fold_bwd")
                free_skip = ()
                if acc_dev_grads is not None:
                    dev_grads, idle = acc_dev_grads, list(acc_idle)
                    free_skip = acc_free_skip
                elif isinstance(ctx, dict) and "traced_dev_grads" in ctx:
                    dev_grads = ctx.pop("traced_dev_grads")
                    free_skip = ctx.pop("traced_free_skip", ())
                    idle = ctx.pop("traced_idle", [])
                else:
                    dev_grads, idle = dfolds.tape_backward(opt.master)
                    ag.release_pins()
                    extra_g = ctx.pop("extra_dev_grads", None) if isinstance(ctx, dict) else None
                    if extra_g:
                        for kg, gg in extra_g.items():
                            if kg in dev_grads:
                                sg = ttnn.add(dev_grads[kg], gg)
                                ttnn.deallocate(dev_grads[kg])
                                ttnn.deallocate(gg)
                                dev_grads[kg] = sg
                            else:
                                dev_grads[kg] = gg

                from tt_bio.train.xhost import (
                    ElasticEvictedError,
                    RingPeerError,
                    _classify_peer_error,
                    compute_elastic_examples,
                    sync_step_commit,
                    sync_step_finite_vec,
                )

                def _discard_step_grads() -> None:
                    _fskip = set(free_skip) if free_skip else set()
                    for _gp in host_glue_params.values():
                        _gp.grad = None
                    for _nm, _g in list(dev_grads.items()):
                        if _g is not None and _g.is_allocated() and _nm not in _fskip:
                            ttnn.deallocate(_g)
                    dev_grads.clear()
                    ttnn.synchronize_device(dev)

                _terms_d = extra.get("terms") or {}
                _prl = extra.get("per_rank_losses") or ()
                _local_loss_ok = (
                    math.isfinite(float(loss))
                    and all(v is None or math.isfinite(float(v)) for v in _terms_d.values())
                    and all(v is not None and math.isfinite(float(v)) for v in _prl)
                )
                try:
                    if a.grad_dump:
                        _ring_loss_ok, _nan_ranks = True, []
                    else:
                        _ring_loss_ok, _nan_ranks = sync_step_finite_vec(
                            _local_loss_ok, host_ring, break_reduce=a.break_spmd_reduce,
                        )
                except RingPeerError as _pe:
                    _discard_step_grads()
                    del s, z, st
                    if not _is_elastic_ring:
                        raise
                    _handle_elastic_shrink(step, _classify_peer_error(_pe))
                    continue

                if _is_elastic_ring and not a.grad_dump and not a.break_spmd_reduce:
                    _culprit_id = host_ring.observe_nan_ranks(_nan_ranks)
                    if _culprit_id is not None:
                        _discard_step_grads()
                        del s, z, st
                        if _culprit_id == host_ring.self_id:
                            _evict_msg = {
                                "event": "elastic_evicted",
                                "step": step + 1,
                                "host_rank": host_ring.rank,
                                "reason": "nan_culprit",
                            }
                            print(json.dumps(_evict_msg), flush=True)
                            if mlog is not None:
                                mlog.log_event(_evict_msg)
                            raise ElasticEvictedError(
                                f"rank {host_ring.rank} evicted after {host_ring.max_consecutive_nan_skips} "
                                f"consecutive solo nan_local steps (step {step + 1})"
                            )
                        _handle_elastic_shrink(step, "nan_culprit", exclude_ids=(_culprit_id,))
                        continue

                xhost_sync_s = 0.0
                _elastic_aborted = False
                if not _ring_loss_ok:
                    _discard_step_grads()
                    t2b = time.time()
                elif spmd_opt is not None or host_ring is None or host_ring.world <= 1 or a.break_spmd_reduce:
                    # Upload only the tiny non-pair host-glue + cond.* grads (~1.87 M elems = 7.5 MB).
                    # Under --mesh, MeshBridge.backward_ups() already summed host-glue grads across
                    # all `world` chips, and SPMDZero1Step passes `replicated_names=host_glue_params`
                    # so intra-Galaxy CCL does not re-sum them before cross-Galaxy host_ring reduction.
                    cond_grad_norms = {} if cond_reg is not None else None
                    for gn, gp in host_glue_params.items():
                        if gp.grad is not None:
                            g_f32 = gp.grad.detach().to(torch.float32).contiguous()
                            if cond_grad_norms is not None and gn.startswith("cond."):
                                cond_grad_norms[gn] = round(float(g_f32.norm().item()), 6)
                            dev_grads[gn] = ttnn.from_torch(
                                g_f32,
                                dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                            )
                            gp.grad = None
                    if cond_grad_norms is not None:
                        extra["cond_grad_norms"] = cond_grad_norms
                    if a.phase_timing or spmd_opt is None:
                        ttnn.synchronize_device(dev)
                    t2b = time.time()
                else:
                    # 1-chip --resident + --host-ring: reduce host_glue_params (glue.* + cond.*)
                    # directly from CPU PyTorch grads and device trunk grads in deterministic key order,
                    # overlapping TCP ring reduction with PCIe D2H/H2D via AsyncRingReducer when enabled.
                    import numpy as _np
                    from tt_bio.train.xhost import AsyncRingReducer, reduce_named_arrays
                    ttnn.synchronize_device(dev)
                    t2b = time.time()
                    _xh_t0 = time.time()
                    try:
                        _hg_keys = sorted(host_glue_params)
                        _hg_arrs = {}
                        _hg_shapes = {}
                        for _gn in _hg_keys:
                            _gp = host_glue_params[_gn]
                            _hg_shapes[_gn] = tuple(int(d) for d in opt.shapes[_gn])
                            _hg_arrs[_gn] = (
                                _gp.grad.detach().to(torch.float32).contiguous().numpy()
                                if _gp.grad is not None else None
                            )
                            _gp.grad = None
                        _dev_keys = sorted(nm for nm in opt.shapes if nm not in host_glue_params)
                        if isinstance(host_ring, AsyncRingReducer):
                            _pending_xh = []
                            if _hg_keys:
                                _hg_flat = _np.concatenate([
                                    _np.zeros(int(math.prod(_hg_shapes[_gn])), dtype=_np.float32)
                                    if _hg_arrs[_gn] is None else _hg_arrs[_gn].ravel()
                                    for _gn in _hg_keys
                                ])
                                host_ring.submit("xh_host_glue", _hg_flat)
                            # Partition device trunk grads into 4 balanced buckets so D2H of bucket i+1
                            # overlaps TCP ring reduction of bucket i.
                            _dev_sizes = [int(math.prod(opt.shapes[_k])) for _k in _dev_keys]
                            _n_bk = max(1, min(4, len(_dev_keys)))
                            _target = max(1, (sum(_dev_sizes) + _n_bk - 1) // _n_bk)
                            _bk_groups = []
                            _cur_g, _cur_sz = [], 0
                            for _k, _sz in zip(_dev_keys, _dev_sizes):
                                if _cur_g and _cur_sz >= _target and len(_bk_groups) < _n_bk - 1:
                                    _bk_groups.append(_cur_g)
                                    _cur_g, _cur_sz = [], 0
                                _cur_g.append((_k, tuple(int(d) for d in opt.shapes[_k]), _sz))
                                _cur_sz += _sz
                            if _cur_g:
                                _bk_groups.append(_cur_g)
                            for _bi, _grp in enumerate(_bk_groups):
                                _parts = []
                                for _k, _shp, _sz in _grp:
                                    _g = dev_grads.get(_k)
                                    if _g is None:
                                        _parts.append(_np.zeros(_sz, dtype=_np.float32))
                                    else:
                                        _parts.append(ttnn.to_torch(_g).detach().to(torch.float32).contiguous().numpy().ravel())
                                _flat_i = _np.concatenate(_parts) if len(_parts) > 1 else _parts[0].copy()
                                _bk_name = f"xh_dev_{_bi}"
                                host_ring.submit(_bk_name, _flat_i)
                                _pending_xh.append((_bk_name, _grp))
                            if _hg_keys:
                                _hg_out = host_ring.wait("xh_host_glue")
                                _off = 0
                                for _gn in _hg_keys:
                                    _shp = _hg_shapes[_gn]
                                    _sz = int(math.prod(_shp))
                                    _sl = _hg_out[_off:_off + _sz].reshape(_shp).copy()
                                    _off += _sz
                                    if _np.any(_sl):
                                        dev_grads[_gn] = ttnn.from_torch(
                                            torch.from_numpy(_sl), dtype=ttnn.float32,
                                            layout=ttnn.TILE_LAYOUT, device=dev,
                                        )
                            for _bk_name, _grp in _pending_xh:
                                _flat_out = host_ring.wait(_bk_name)
                                _off = 0
                                for _k, _shp, _sz in _grp:
                                    _sl = _flat_out[_off:_off + _sz].reshape(_shp).copy()
                                    _off += _sz
                                    _old = dev_grads.pop(_k, None)
                                    if _old is not None:
                                        try:
                                            ttnn.deallocate(_old)
                                        except Exception:
                                            pass
                                    if _np.any(_sl):
                                        dev_grads[_k] = ttnn.from_torch(
                                            torch.from_numpy(_sl), dtype=ttnn.float32,
                                            layout=ttnn.TILE_LAYOUT, device=dev,
                                        )
                        else:
                            _all_keys = sorted(opt.shapes)
                            _all_shapes = {nm: tuple(int(d) for d in opt.shapes[nm]) for nm in _all_keys}
                            _all_arrs = {}
                            for _k in _all_keys:
                                if _k in _hg_arrs:
                                    _all_arrs[_k] = _hg_arrs[_k]
                                else:
                                    _g = dev_grads.get(_k)
                                    _all_arrs[_k] = (
                                        ttnn.to_torch(_g).detach().to(torch.float32).contiguous().numpy()
                                        if _g is not None else None
                                    )
                            _red = reduce_named_arrays(host_ring, _all_arrs, _all_shapes, keys=_all_keys, buckets=1)
                            for _k in _all_keys:
                                _old = dev_grads.pop(_k, None)
                                if _old is not None:
                                    try:
                                        ttnn.deallocate(_old)
                                    except Exception:
                                        pass
                                if _np.any(_red[_k]):
                                    dev_grads[_k] = ttnn.from_torch(
                                        torch.from_numpy(_red[_k]), dtype=ttnn.float32,
                                        layout=ttnn.TILE_LAYOUT, device=dev,
                                    )
                        if not sync_step_commit(True, host_ring, break_reduce=a.break_spmd_reduce):
                            _ring_loss_ok = False
                            _discard_step_grads()
                        ttnn.synchronize_device(dev)
                        xhost_sync_s = round(time.time() - _xh_t0, 5)
                    except RingPeerError as _pe:
                        _discard_step_grads()
                        del s, z, st
                        if not _is_elastic_ring:
                            raise
                        _handle_elastic_shrink(step, _classify_peer_error(_pe))
                        _elastic_aborted = True
                if _elastic_aborted:
                    continue
                if a.grad_dump:
                    import numpy as _np
                    sm = clk[c0:] or clk[-1:]
                    _gd = {}
                    for _nm in sorted(opt.shapes):
                        _g = dev_grads.get(_nm)
                        if _g is not None:
                            _t0 = ttnn.get_device_tensors(_g)[0] if spmd_mesh_shape is not None else _g
                            _gd[_nm] = ttnn.to_torch(_t0).detach().to(torch.float32).contiguous().numpy()
                        elif _nm in host_glue_params and host_glue_params[_nm].grad is not None:
                            _gd[_nm] = host_glue_params[_nm].grad.detach().to(torch.float32).contiguous().numpy()
                    _np.savez(a.grad_dump + ".npz", **_gd)
                    meta = dict(extra, loss=loss, arm=a.arm, attn_fp32=a.attn_fp32,
                                dtype=str(trunk.dtype), n=n, card=card, aiclk=[min(sm or [0]), max(sm or [0])],
                                pair_precision=_PP.stats_snapshot(),
                                no_grad=sorted(_nm for _nm in opt.shapes if _nm not in _gd),
                                sha=os.environ.get("TT_BIO_SHA", ""))
                    open(a.grad_dump + ".json", "w").write(json.dumps(meta, indent=1, default=str))
                    print(json.dumps(dict(grad_dump=a.grad_dump, n_grads=len(_gd), loss=loss, aiclk=meta["aiclk"],
                                          pair_precision=meta["pair_precision"])), flush=True)
                    return 0
                mark("opt")
                if not _ring_loss_ok:
                    _lr_skip = opt.lr if opt.schedule is None else float(opt.schedule(opt.steps))
                    opt.last_grad_norm = float("nan")
                    opt.last_grad_norm_muon = float("nan")
                    opt_info = {
                        "step": opt.steps,
                        "lr": _lr_skip,
                        "grad_norm": float("nan"),
                        "grad_norm_muon": float("nan"),
                        "dead_grads": set(),
                        "skipped_nan": True,
                    }
                elif spmd_opt is not None:
                    _next_mstep = (step + 1) * a.serial_accum
                    _on_xh_idle = None
                    if (
                        _pre_encode_live_fn[0] is not None
                        and _next_mstep < (a.steps * a.serial_accum)
                        and host_ring is not None and host_ring.world > 1
                        and spmd_tracer is not None and spmd_tracer.stats.get("ae_replay", 0) > 0
                        and env_flag("TT_BIO_XHOST_OVERLAP_AE", True)
                    ):
                        _fn_ov = _pre_encode_live_fn[0]
                        def _on_xh_idle(_ms=_next_mstep, _fn=_fn_ov):
                            _pre_encoded_live[0] = (_ms, _fn(_ms))
                    try:
                        opt_info = spmd_opt.step(
                            dev_grads, free_grads=True,
                            skip_reduce_for_broken_arm=a.break_spmd_reduce,
                            profile_sync=a.phase_timing,
                            in_place_masters=use_spmd_trace,
                            free_skip=free_skip,
                            tracer=spmd_tracer,
                            host_ring=host_ring,
                            ring_dtype=a.ring_dtype,
                            on_xhost_idle=_on_xh_idle,
                        )
                    except RingPeerError as _pe:
                        _discard_step_grads()
                        del s, z, st
                        if not _is_elastic_ring:
                            raise
                        _handle_elastic_shrink(step, _classify_peer_error(_pe))
                        continue
                    if "xhost_sync_s" in opt_info:
                        xhost_sync_s = float(opt_info["xhost_sync_s"])
                else:
                    opt_info = opt.step(dev_grads, free_grads=True)
                _skipped_nan = bool(opt_info.get("skipped_nan", False))
                dead = set(opt_info["dead_grads"]) | {nm for nm in names if nm not in opt.master}
                if ax:
                    order = sorted(names)
                    hits = ax.sum_scalars([float(nm not in dead) for nm in order])
                    dead = {nm for nm, h in zip(order, hits) if h == 0.0}
                if a.phase_timing or spmd_tracer is None or _skipped_nan:
                    ttnn.synchronize_device(dev)
                t2c = time.time()
                mark("rebuild")
                _do_post_shrink_cons = bool(force_post_shrink_consensus and not _skipped_nan)
                _want_cons_next = (
                    spmd_mesh_shape is not None
                    and (
                        _do_post_shrink_cons
                        or (step + 1 == a.steps)
                        or (a.consensus_every > 0 and (step + 1) % a.consensus_every == 0)
                    )
                )
                _want_save_now = bool(
                    (a.save_at and step + 1 == a.save_at)
                    or _checkpoint_due(step + 1, a.steps, a.save_every, a.save_at)[0]
                )
                _need_end_sync = bool(
                    a.phase_timing or _want_cons_next or _do_post_shrink_cons or _want_save_now or (step + 1 == a.steps)
                )
                if not _skipped_nan:
                    if spmd_tracer is not None:
                        # Enqueue non-blocking D2H of tiny host-glue embeddings + MeshEvent BEFORE
                        # launching non-blocking traced refold so neither opt_body+AG nor refold
                        # stalls the host; _finish_host_glue_sync() completes via event_synchronize
                        # on step t+1 right after prefetch_wait + DeviceAE (~0 ms wait).
                        _enqueue_host_glue_sync()
                        spmd_tracer.run_refold(dfolds, opt.master, refold_dev_hook)
                    else:
                        dfolds.refold(opt.master, on_refold=refold_hook)
                if _need_end_sync or spmd_tracer is None or _skipped_nan:
                    ttnn.synchronize_device(dev)
                    if _want_save_now or cond_reg is not None or _do_post_shrink_cons or (step + 1 == a.steps):
                        _finish_host_glue_sync()
                t3 = time.time()
                del s, z, st
                pcie_snap = PM.take() if PM else None
                mark("digest")
                want_cons = (
                    spmd_mesh_shape is not None
                    and (
                        _do_post_shrink_cons
                        or (step + 1 == a.steps)
                        or (a.consensus_every > 0 and (step + 1) % a.consensus_every == 0)
                    )
                )
                cons_ok = None
                cons_n = 0
                cons_err = ""
                opt_dig = None
                if want_cons:
                    from tt_bio.train.spmd_rfd4 import master_consensus_digest
                    try:
                        md, cons_n = master_consensus_digest(opt.master, dev)
                        cons_ok = True
                    except AssertionError as exc:
                        cons_ok = False
                        cons_err = str(exc)
                        md = "DIVERGED"
                elif (
                    _do_post_shrink_cons
                    or step + 1 == a.steps
                    or (host_ring is not None and (
                        (a.save_at and step + 1 == a.save_at)
                        or _checkpoint_due(step + 1, a.steps, a.save_every, a.save_at)[0]
                    ))
                ):
                    md = (spmd_opt.master_digest() if spmd_opt is not None else opt.master_digest())
                else:
                    md = "resident"
                if _do_post_shrink_cons:
                    if spmd_opt is not None:
                        opt_dig = spmd_opt.optimizer_consensus_digest()
                    else:
                        opt_dig = opt.master_digest()
                    if host_ring is not None and md not in ("resident", "DIVERGED"):
                        _elastic_check_equal(bytes.fromhex(md) + bytes.fromhex(opt_dig), step)
                    force_post_shrink_consensus = False
                sm = clk[c0:] or clk[-1:]
                gnorm = math.hypot(opt.last_grad_norm, getattr(opt, "last_grad_norm_muon", 0.0))
                n_elems = int(sum(int(math.prod(shp)) for shp in opt.shapes.values()))
                spmd_fields = {}
                if spmd_mesh_shape is not None:
                    spmd_fields = dict(
                        mesh=f"{spmd_mesh_shape[0]}x{spmd_mesh_shape[1]}",
                        micro_bs=int(a.micro_bs),
                        spmd_zero1=bool(spmd_opt.use_zero1_muon),
                        spmd_trace=bool(use_spmd_trace),
                        spmd_dev_prep=bool(a.spmd_dev_prep),
                        eth_dispatch=a.eth_dispatch,
                        break_spmd_reduce=bool(a.break_spmd_reduce),
                        grad_norm_adam=float(opt.last_grad_norm),
                        grad_norm_muon=float(getattr(opt, "last_grad_norm_muon", 0.0)),
                    )
                    if spmd_tracer is not None:
                        spmd_fields["trace_stats"] = dict(spmd_tracer.stats)
                        if spmd_tracer.refusal_reasons:
                            spmd_fields["trace_refusals"] = list(spmd_tracer.refusal_reasons)
                    if "sync_s" in opt_info:
                        spmd_fields["sync_s"] = opt_info["sync_s"]
                    if "opt_phase" in opt_info:
                        spmd_fields["opt_phase"] = opt_info["opt_phase"]
                    if cons_ok is not None:
                        spmd_fields["consensus_ok"] = bool(cons_ok)
                        spmd_fields["consensus_checked"] = int(cons_n)
                        if cons_err:
                            spmd_fields["consensus_err"] = cons_err
                else:
                    spmd_fields = dict(
                        grad_norm_adam=float(opt.last_grad_norm),
                        grad_norm_muon=float(getattr(opt, "last_grad_norm_muon", 0.0)),
                    )
                step_d_log = (cur["depth"] if real else
                              (int(depths_seq[step % len(depths_seq)]) if depths_seq else
                               (int(a.depth_override) if a.depth_override > 0 else a.depth)))
                if _skipped_nan:
                    spmd_fields["skipped_nan"] = True
                    spmd_fields["nan_local"] = not _local_loss_ok
                if _do_post_shrink_cons:
                    spmd_fields["post_shrink_consensus_ok"] = bool(cons_ok is not False)
                    if opt_dig is not None:
                        spmd_fields["optimizer_digest"] = opt_dig
                _examples_step = 0 if _skipped_nan else compute_elastic_examples(
                    world, a.micro_bs, a.serial_accum, host_world,
                )
                cumulative_examples += _examples_step
                spmd_fields["examples_this_step"] = int(_examples_step)
                spmd_fields["cumulative_examples"] = int(cumulative_examples)
                spmd_fields["global_examples_per_s"] = round(
                    float(_examples_step) / max(float(t3 - t0), 1e-9), 3,
                )
                if cond_reg is not None:
                    _cd = hashlib.sha256(b"".join(
                        p.detach().cpu().float().numpy().tobytes()
                        for _nm, p in sorted(cond_reg.named_parameters("cond."))
                    )).hexdigest()[:16]
                    spmd_fields["cond_digest"] = _cd
                    if host_ring is not None and not a.break_spmd_reduce:
                        _elastic_check_equal(bytes.fromhex(_cd), step)
                if host_ring is not None:
                    spmd_fields["host_rank"] = host_ring.rank
                    spmd_fields["host_world"] = host_ring.world
                    spmd_fields["xhost_sync_s"] = xhost_sync_s
                    spmd_fields["ring_async"] = bool(a.ring_async)
                    if "xhost_phase" in opt_info:
                        spmd_fields["xhost_phase"] = opt_info["xhost_phase"]
                    if md not in ("resident", "DIVERGED"):
                        _elastic_check_equal(bytes.fromhex(md), step)
                row = dict(step=step + 1, rank=rank, world=world, resident=True, ns_mode=a.ns_mode,
                           loss=loss, lr=opt_info["lr"], grad_norm=gnorm,
                           ema_n_averaged=(opt.ema.n_averaged if getattr(opt, "ema", None) is not None else None),
                           fwd_s=round(t1 - t0, 4), bwd_s=round(t2 - t1, 4),
                           fold_bwd_s=round(t2b - t2, 4), opt_s=round(t2c - t2b, 4),
                           rebuild_s=round(t3 - t2c, 4), rebuild_split=dict(RB), idle_dev_w=len(idle),
                           step_s=round(t3 - t0, 4), retained_B=retained,
                           dead=len(dead), dead_names=sorted(dead)[:20],
                           dev_base_B=base, dev_after_bwd_B=after_bwd,
                           params=len(params), n_elems=n_elems,
                           master_digest=md, aiclk=[min(sm or [0]), max(sm or [0])],
                           aiclk_med=sorted(sm)[len(sm) // 2] if sm else 0,
                           k=a.k, depth=step_d_log, n=n,
                           lnbw_reach=dict(lnbw.REACH), gate_bw=list(gate_bw.STATS),
                           mmvjp=dict(ag.MMVJP_STATS), dw_2d=dict(ag._mm_layout.DW_2D_REACH),
                           split_k=dict(ag.SPLIT_K_STATS), sum_leading=dict(ag.SUM_LEADING_STATS),
                           widen_reach=dict(ag._rne_add.WIDEN_REACH),
                           pair_precision=_PP.stats_snapshot(),
                           kernels={k: list(v) for k, v in __import__("tt_bio.taped_ttnn", fromlist=["x"]).KERNEL_STATS.items()},
                           **spmd_fields, **extra, **({"pcie": pcie_snap} if pcie_snap is not None else {}),
                           host_maxrss_GiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3))
            else:
                mark("fold_bwd")
                idle = folds.tape_backward()   # device-weight gradients through each fold's VJP into the upstream leaves
                grads = {nm: (None if p.grad is None else p.grad.float().numpy()) for nm, p in params.items()}
                ag.release_pins()   # the backward is done; build() released them too, one rebuild later
                dead = zero_or_missing(grads)
                if ax:
                    # G2 judges the gradient the optimizer steps on, the rank sum: a leaf that only another
                    # rank's example reaches (a feature embedding its batch lacks) is alive. Dead = dead on every rank.
                    order = sorted(grads)
                    hits = ax.sum_scalars([float(nm not in dead) for nm in order])
                    dead = {nm for nm, h in zip(order, hits) if h == 0.0}
                if os.environ.get("R4T_DUMP_G") and step == start:
                    import numpy as _np
                    _np.savez(os.environ["R4T_DUMP_G"], **{nm.replace(".", "__"): g for nm, g in grads.items()
                                                            if g is not None and "pair_update_layers" in nm})
                if a.grad_dump:
                    import numpy as _np
                    sm = clk[c0:] or clk[-1:]
                    _np.savez(a.grad_dump + ".npz", **{nm: g for nm, g in grads.items() if g is not None})
                    meta = dict(extra, loss=loss, arm=a.arm, attn_fp32=a.attn_fp32, levers=sorted(levers) if not isinstance(levers, str) else levers,
                                dtype=str(trunk.dtype), n=n, card=card, aiclk=[min(sm or [0]), max(sm or [0])],
                                exact={"%s/%s" % k: v for k, v in sorted(EX.EXACT_STATS.items())},
                                no_grad=sorted(nm for nm, g in grads.items() if g is None), sha=os.environ.get("TT_BIO_SHA", ""))
                    open(a.grad_dump + ".json", "w").write(json.dumps(meta, indent=1, default=str))
                    print(json.dumps(dict(grad_dump=a.grad_dump, n_grads=len(grads), loss=loss, aiclk=meta["aiclk"],
                                          exact=meta["exact"])), flush=True)
                    return 0
                xhost_sync_s = 0.0
                if host_ring is not None and host_ring.world > 1 and not a.break_spmd_reduce:
                    from tt_bio.train.xhost import reduce_named_arrays
                    _xh_t0 = time.time()
                    _nr_keys = sorted(opt.master)
                    _nr_shapes = {nm: tuple(int(d) for d in opt.master[nm].shape) for nm in _nr_keys}
                    _nr_red = reduce_named_arrays(
                        host_ring, grads, _nr_shapes, keys=_nr_keys,
                        buckets=(4 if a.ring_async else 1),
                    )
                    for _nm, _arr in _nr_red.items():
                        grads[_nm] = _arr
                        if not ax:
                            _p = params[_nm]
                            if hasattr(_p, "write"):
                                _p.grad = _arr
                            elif hasattr(_p, "grad"):
                                _p.grad = torch.from_numpy(_arr.copy()).to(_p.dtype)
                    dead = zero_or_missing(grads)
                    xhost_sync_s = round(time.time() - _xh_t0, 5)
                t2b = time.time()
                mark("opt")
                opt.step(replicas={nm: [g] for nm, g in grads.items() if g is not None}) if ax else opt.step()
                for p in params.values():
                    p.grad = None
                t2c = time.time()
                mark("rebuild")
                build(lazy=False)
                ttnn.synchronize_device(dev)
                t3 = time.time()
                mark("digest")
                del s, z, st
                md = hashlib.sha256(b"".join(opt.master[k].tobytes() for k in sorted(opt.master))).hexdigest()[:16]
                if cond_reg is not None:
                    _cd_nr = hashlib.sha256(b"".join(
                        p.detach().cpu().float().numpy().tobytes()
                        for _nm, p in sorted(cond_reg.named_parameters("cond."))
                    )).hexdigest()[:16]
                    extra["cond_digest"] = _cd_nr
                    if host_ring is not None and not a.break_spmd_reduce:
                        host_ring.check_equal(bytes.fromhex(_cd_nr))
                if host_ring is not None:
                    extra["host_rank"] = host_ring.rank
                    extra["host_world"] = host_ring.world
                    extra["xhost_sync_s"] = xhost_sync_s
                    extra["ring_async"] = bool(a.ring_async)
                    host_ring.check_equal(bytes.fromhex(md))
                sm = clk[c0:] or clk[-1:]
                gnorm = math.hypot(opt.last_grad_norm, getattr(opt, "last_grad_norm_muon", 0.0))
                step_d_log = (cur["depth"] if real else
                              (int(depths_seq[step % len(depths_seq)]) if depths_seq else
                               (int(a.depth_override) if a.depth_override > 0 else a.depth)))
                row = dict(step=step + 1, rank=rank, world=world, loss=loss, lr=opt.last_lr, grad_norm=gnorm,
                           ema_n_averaged=(opt.ema.n_averaged if getattr(opt, "ema", None) is not None else None),
                           fwd_s=round(t1 - t0, 4), bwd_s=round(t2 - t1, 4),
                           fold_bwd_s=round(t2b - t2, 4), opt_s=round(t2c - t2b, 4), rebuild_s=round(t3 - t2c, 4), rebuild_split=dict(RB), idle_dev_w=len(idle), step_s=round(t3 - t0, 4), retained_B=retained,
                           dead=len(dead), dead_names=sorted(dead)[:20], dev_base_B=base, dev_after_bwd_B=after_bwd, params=len(params), n_elems=int(sum(v.size for v in opt.master.values())),
                           master_digest=md, aiclk=[min(sm or [0]), max(sm or [0])], aiclk_med=sorted(sm)[len(sm) // 2] if sm else 0,
                           k=a.k, depth=step_d_log, n=n, lnbw_reach=dict(lnbw.REACH), gate_bw=list(gate_bw.STATS), mmvjp=dict(ag.MMVJP_STATS), dw_2d=dict(ag._mm_layout.DW_2D_REACH), split_k=dict(ag.SPLIT_K_STATS), sum_leading=dict(ag.SUM_LEADING_STATS), widen_reach=dict(ag._rne_add.WIDEN_REACH), kernels={k: list(v) for k, v in __import__("tt_bio.taped_ttnn", fromlist=["x"]).KERNEL_STATS.items()}, **extra,
                           **({"pcie": PM.take()} if PM else {}), host_maxrss_GiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3))
            print(json.dumps(row), flush=True)
            if mlog is not None:
                mlog.log(row)
            if on_step is not None:
                on_step({**row, "s": row["step_s"]})
            if a.resident and spmd_mesh_shape is not None and cons_ok is False:
                exit_code = 2
                if not a.break_spmd_reduce:
                    raise RuntimeError(f"SPMD master consensus mismatch at step {step + 1}: {cons_err}")
                break
            if a.save_at and step + 1 == a.save_at:   # before the guard, so a refusal still leaves the resume test its input
                if host_ring is None or host_ring.rank == 0:
                    print(json.dumps(dict(saved=str(ck.save(step + 1, ckpt_opt, metrics={"loss": loss}, force=True)))), flush=True)
                if host_ring is not None and md not in ("resident", "DIVERGED"):
                    _elastic_check_equal(bytes.fromhex(md), step)
            if a.pin_spike:
                ref = sorted(seen[-100:])[len(seen[-100:]) // 2] if len(seen) >= 20 else None
                if ref is not None and loss > a.pin_spike * ref:
                    if host_ring is None or host_ring.rank == 0:
                        print(json.dumps(dict(spike=step, loss=loss, median100=ref, example=cur["name"] if real else None,
                                              pinned=str(ck.pin(step)))), flush=True)
                seen.append(loss)
            due_save, force_save = _checkpoint_due(step + 1, a.steps, a.save_every, a.save_at)
            if due_save:   # --keep: a ring by step, so no metric to rank by
                if host_ring is None or host_ring.rank == 0:
                    print(json.dumps(dict(saved=str(ck.save(step + 1, ckpt_opt, metrics=None if a.keep else {"loss": loss},
                                                            force=force_save)))), flush=True)
                if host_ring is not None and md not in ("resident", "DIVERGED"):
                    _elastic_check_equal(bytes.fromhex(md), step)
            if clog is not None:
                clog.record(step, loss, terms=extra.get("terms"), n_recycle=cur["depth"],
                            seconds=round(t3 - t0, 2), dead=len(dead), example=cur["name"],
                            aiclk_med=sorted(sm)[len(sm) // 2] if sm else 0, master_digest=md)
            # G2 rides along, as on the upstream side: a depth-1 step trains neither cycle projection
            # (state/r4t/rows/accuracy.md), so counting it would refuse ~1 healthy run in 150.
            if not a.resume and not a.break_spmd_reduce and (not real or cur["depth"] >= 2):
                cov.observe(dead)
        if a.dump_master_np:
            import numpy as _np
            hm = (spmd_opt.host_master() if (a.resident and spmd_opt is not None)
                  else (opt.host_master() if a.resident else {k: v for k, v in opt.master.items()}))
            os.makedirs(os.path.dirname(os.path.abspath(a.dump_master_np)), exist_ok=True)
            _np.savez(a.dump_master_np, **hm)
    finally:
        _PP.install(_prev_prec_policy)
        ag.set_matmul_bw_fidelity(_prev_bw_fid)
        stop.set()
        if mlog is not None:
            mlog.close()
        if clog is not None:
            clog.close()
        if host_ring is not None:
            try:
                host_ring.close()
            except Exception:
                pass
        if spmd_mesh_shape is not None:
            try:
                cur.clear()
            except Exception:
                pass
            if locals().get("live_proc_pf") is not None:
                try:
                    live_proc_pf.close()
                except Exception:
                    pass
            if locals().get("proc_pf") is not None:
                try:
                    proc_pf.close()
                except Exception:
                    pass
            if locals().get("spmd_prefetcher") is not None:
                try:
                    spmd_prefetcher.close()
                except Exception:
                    pass
            if locals().get("traced_grad_accum") is not None:
                try:
                    traced_grad_accum.deallocate()
                except Exception:
                    pass
            if locals().get("dev_win_glue") is not None:
                try:
                    dev_win_glue.release()
                except Exception:
                    pass
            if spmd_tracer is not None:
                try:
                    spmd_tracer.release()
                except Exception:
                    pass
            for obj in (locals().get("spmd_opt"), locals().get("opt"), locals().get("res_pair")):
                if obj is not None and hasattr(obj, "deallocate"):
                    try:
                        obj.deallocate()
                    except Exception:
                        pass
            arm.close()
        else:
            arm.close()
    return exit_code


def launch(a, argv=None):
    """One process per card, each pinned to its own card and lease, re-running the same entry point; waits for all."""
    import subprocess
    import sys
    from pathlib import Path
    cards = a.dp_cards.split(",")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run = Path("/dev/shm") / f"r4t-trunk-dp-{os.getpid()}"
    run.mkdir()
    holder = os.environ.get("TT_BIO_LEASE_HOLDER", "worker:r4t-scale")
    skip = {"--dp-cards", "--out", "--dp-rank", "--dp-run"}
    fwd, it = [], iter(sys.argv[1:] if argv is None else argv)
    for t in it:   # forward every flag but the launcher's own
        if t.split("=")[0] in skip:
            if "=" not in t:
                next(it, None)
            continue
        fwd.append(t)
    entry = [os.path.abspath(sys.argv[0])] if sys.argv[0].endswith(".py") else ["-m", __name__]
    procs = []
    for r, c in enumerate(cards):
        env = dict(os.environ, TT_VISIBLE_DEVICES=c, TT_BIO_LEASE_CARDS=c, TT_BIO_LEASE_HOLDER=holder)
        cmd = [sys.executable, *entry, *fwd, "--dp-cards", a.dp_cards, "--dp-rank", str(r),
               "--dp-run", str(run), "--out", str(out / f"rank{r}")]
        procs.append(subprocess.Popen(cmd, env=env, stdout=open(out / f"rank{r}.log", "w"), stderr=subprocess.STDOUT))
    rcs = [p.wait() for p in procs]
    subprocess.run(["rm", "-rf", str(run)])
    print(json.dumps(dict(world=len(cards), cards=cards, rcs=rcs)), flush=True)
    return 0 if not any(rcs) else 1


def train_rfd4(
    *,
    dataloader=None,
    batch_files=None,
    out_dir: str | os.PathLike = "runs/rfd4",
    steps: int = 10,
    lr: float = 1e-4,
    lr_schedule: str = "constant",
    warmup_steps: int = 0,
    min_lr: float = 0.0,
    ema_decay: float | None = 0.999,
    seed: int = 0,
    exploration_k: int = 4,
    depth_override: int = 0,
    optimizer: str = "muon",
    resident: bool = True,
    mesh: str | None = None,
    serial_accum: int = 1,
    micro_bs: int = 1,
    grad_checkpoint: str | int | None = None,
    conditioning=None,
    ae_encoder=None,
    ae_backend: str = "auto",
    metrics_jsonl: str | os.PathLike | None = None,
    save_every: int = 0,
    save_at: int = 0,
    resume: str | os.PathLike | None = None,
    exempt: str = "default",
    on_step=None,
    extra_args: list[str] | None = None,
) -> dict:
    """Universal Python entry point for RFD4 flow-matching training.

    Accepts any standard PyTorch ``DataLoader`` (or iterable of batch dicts) via ``dataloader=``
    or pre-dumped ``.npz`` batch paths via ``batch_files=``. Runs the frozen RFD4 autoencoder
    ``encode()`` on-the-fly for raw structure batches (or consumes precomputed ``local_latents``),
    samples noise/time/recycle depth dynamically from ``seed``, tracks EMA weights, and optionally
    writes structured JSONL metrics.
    """
    if dataloader is None and not batch_files:
        raise ValueError("train_rfd4() requires either dataloader=... or batch_files=...")
    if dataloader is not None and batch_files:
        raise ValueError("train_rfd4() accepts either dataloader=... or batch_files=..., not both")

    argv = [
        "--out", str(out_dir),
        "--steps", str(int(steps)),
        "--lr", str(float(lr)),
        "--lr-schedule", str(lr_schedule),
        "--warmup-steps", str(int(warmup_steps)),
        "--min-lr", str(float(min_lr)),
        "--ema-decay", str(-1.0 if ema_decay is None else float(ema_decay)),
        "--seed", str(int(seed)),
        "--k", str(int(exploration_k)),
        "--optimizer", str(optimizer),
        "--ae-backend", str(ae_backend),
    ]
    if exempt:
        argv += ["--exempt", str(exempt)]
    if batch_files:
        argv += ["--batch", ",".join(str(p) for p in batch_files)]
    if resident:
        argv.append("--resident")
    if mesh:
        argv += ["--mesh", str(mesh)]
    if serial_accum and int(serial_accum) > 1:
        argv += ["--serial-accum", str(int(serial_accum))]
    if micro_bs and int(micro_bs) > 1:
        argv += ["--micro-bs", str(int(micro_bs))]
    if grad_checkpoint is not None:
        argv += ["--grad-checkpoint", str(grad_checkpoint)]
    if depth_override:
        argv += ["--depth-override", str(int(depth_override))]
    if metrics_jsonl:
        argv += ["--metrics-jsonl", str(metrics_jsonl)]
    if save_every:
        argv += ["--save-every", str(int(save_every))]
    if save_at:
        argv += ["--save-at", str(int(save_at))]
    if resume:
        argv += ["--resume", str(resume)]
    if extra_args:
        argv.extend(str(x) for x in extra_args)

    rows: list[dict] = []

    def _collect(row: dict) -> None:
        rows.append(dict(row))
        if on_step is not None:
            on_step(row)

    rc = main(argv, on_step=_collect, conditioning=conditioning, dataloader=dataloader, ae_encoder=ae_encoder)
    return {
        "exit_code": int(rc),
        "steps": rows,
        "last": rows[-1] if rows else None,
        "out_dir": str(out_dir),
    }


if __name__ == "__main__":
    raise SystemExit(main())
