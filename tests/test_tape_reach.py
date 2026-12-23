"""The two silent ways the tape can fail to be installed, pinned as tests.

`tt_bio.autograd.tape()` works by rebinding the module-global name `ttnn` in every tt_bio
module that holds one. Both of its failure modes are silent, which is why they are tests
rather than comments:

1. A module that writes `import ttnn` INSIDE a function binds the real module into function
   scope at call time. `_swap` never sees it, the module's ttnn calls run untaped, and they
   receive raw handles rather than raising -- so the tape's "an op it cannot follow is loud"
   guarantee does not reach that file at all. `openfold3_confidence` and
   `openfold3_host_prep` were in that state and 16 call sites ran untaped.
2. `_Ttnn.__getattr__` asks whether an attribute is a nested namespace. It used to ask with
   `isinstance(attr, type(ttnn))`, reading `ttnn` off its own module global, so a second
   proxy rebinding it made every `ttnn.experimental.*` verb come back raw.

The first test is a census, not a ban: a function-local import is fine in a module that does
no device work under a tape, and several exist for profiling and for deferring the import
cost. What is not fine is a NEW one appearing unnoticed in a module the tape must reach, so
the set is pinned and a change has to be argued for here.
"""
import ast
import pathlib
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent / "tt_bio"

# Function-local `import ttnn`, by path under tt_bio/, as of the OF3 tape census. Each is
# host-side or diagnostic: `main`/`worker` defer the import cost off the CLI path, `protenix`,
# `esmfold2_runtime`, `opendde` and `token_axis` sync or move host tensors outside any tape,
# and `mm_generic` reads the wheel's own install path. Adding an entry means asserting the
# same of a new one. Keyed by path, not file name, because `train/openfold3.py` is allowed and
# the inference `openfold3.py` is not.
ALLOWED = {
    "esmfold2_runtime.py", "main.py", "mm_generic.py", "opendde.py", "protenix.py",
    "token_axis.py", "worker.py",
    # `cellgemma/runner.py` is the CLI/worker entry point for `tt-bio perturb`, not device work
    # under a tape, and imports ttnn lazily so the module imports without the wheel.
    "cellgemma/runner.py",
    # `train/` reaches ttnn from outside any forward: `tensors.py` is the host-transfer pair
    # and says in its own docstring that the import is deferred so the module imports without
    # the wheel, and `mesh.py` all-reduces GRADIENTS between chips, after the backward has
    # closed. Neither is a call site a tape has to follow.
    "train/tensors.py", "train/mesh.py",
    # `lineage.recording` patches the real `ttnn.from_torch` while the model is BUILT, to trace
    # which weights each device tensor came from; the shim would be the wrong thing to patch.
    "train/lineage.py",
    # `duotraj.free_device_bytes` reads the card's DRAM view before any trajectory starts, to
    # refuse an interleave that will not fit. A memory query, not device work under a tape.
    "duotraj.py",
    # `account_state.free` only deallocates tensors a holder is dropping between accounts. It
    # produces nothing a tape could follow, and the serving host imports the module to call
    # `drop_all` where the wheel may be absent.
    "account_state.py",
    # The OpenFold3 training forward builds its inputs with the raw `from_torch` and wraps each
    # one in `ag.Tensor` itself, so they enter the tape as constants. A module-scope import
    # would hand it the shim and change what the gradient-parity result was measured on.
    "train/openfold3.py",
    # `train/bridge.py` is the same boundary for RFD4's host glue: `up` uploads with the raw
    # `from_torch` and wraps the handle in `ag.Tensor` itself, `down` reads a trunk output's raw
    # `.value` back to torch, and `backward` uploads the host cotangents for `ag.backward` and
    # brings the leaf gradients home. Through the shim the uploads would be taped twice.
    # `train/folds.py` patches the real `ttnn.from_torch` while the model is built (as `lineage.py`
    # does) and moves gradients only after the tape replay has finished (as `mesh.py` does).
    "train/bridge.py", "train/folds.py", "train/device_optim.py",
    # `train/rfd4_run.py` is the RFD4 step driver, moved verbatim from perf/r4t_step/trunk_step.py
    # (D56) and pinned by an A/A on master digests. Its own uploads under a tape are the
    # trunk's inputs and seeds, which it wraps itself; the network's taped work runs in the
    # trunk's modules, and the host glue crosses through `train/bridge.py`.
    "train/rfd4_run.py",
    # `train/ccl.py` all-reduces gradients on device after the backward has closed (same as
    # `train/mesh.py`), `train/mesh_dp.py` shards/reads batches and wraps leaves at the
    # host-mesh boundary (same as `train/bridge.py`), and `train/spmd_rfd4.py` runs the post-
    # backward SPMD ZeRO-1 Muon optimizer sandwich. All three defer `import ttnn` so CPU
    # callers and unit tests import them without loading the wheel.
    "train/ccl.py", "train/mesh_dp.py", "train/spmd_rfd4.py", "train/spmd_trace.py",
    # `af2_structure.Card` uploads its leaves with the raw `from_torch` and tapes its own VJPs
    # (`sqrt`, `reciprocal` on `.value`, then `autograd._tape`), so the shim would tape them
    # twice. It defers the import for the same `pin_card()` reason as `bindcraft2.py`, which
    # imports it.
    "af2_structure.py",
    # RFD4 is inference only and nothing tapes it. The engine defers the import so the package
    # imports without the wheel, and reads only `ttnn.float32` from it. `pair.py` holds the
    # host-side `PairSplit` that `network.py` imports beside the card's `PairOnCard`, and
    # `network.py` defers the import in `_card_heads` / `release` for the same reason.
    # `rfd4_pair_init.py` defers the import so card-free callers and unit tests can import
    # `edges_sq_thresholds` and `fits_l1` without loading the wheel.
    # `bres_t2_fuse.py` is likewise inference-only (in `TRAIN_DROPS`, guarded by `not ops.taping()`
    # at its call site in `tenstorrent.py`) and defers the import so card-free tests import cleanly.
    "rfd4/engine.py", "rfd4/pair.py", "rfd4/network.py", "rfd4_pair_init.py", "bres_t2_fuse.py",
    # DiffDock-L is inference only and nothing tapes it either. `device.py`, `capture.py` and
    # `edge_tile.py` (whose plan the CPU tests build) defer the import so `tt-bio dock` and the
    # CPU reference path import without the wheel. `device_loop.py` is the resident rollout:
    # its host halves (crop, column concat, pose update) are graded by card-free tests that
    # import the module with no wheel installed.
    "diffdock/device.py", "diffdock/capture.py", "diffdock/edge_tile.py",
    "diffdock/device_loop.py",
    # A kernel-source patcher, not a model path.
    "kernels/trimul_tail/patch_trimul_tail.py",
    # `bindcraft2.py` defers the import because `pin_card()` has to set TT_VISIBLE_DEVICES
    # BEFORE ttnn is first imported, and it raises if ttnn is already loaded. A module-scope
    # import would put ttnn in sys.modules the moment a user writes `from tt_bio import
    # bindcraft2`, so `predictor(card=N)` could never be honoured. What it reaches ttnn for is
    # the host boundary either side of the tape: `from_torch` to upload leaves and cotangents,
    # `to_torch` to bring results and gradients back, and `synchronize_device`. The taped work
    # itself is `tt_bio/af2.py`'s device Evoformer blocks, which import ttnn at module scope.
    "bindcraft2.py",
    # Training driver CLI: defers `import ttnn` so CPU-only callers can import `DEVICE_PARAM_KEYS`
    # without loading ttnn; all taped device work lives in `tt_bio/rfd4/autoencoder.py` (module scope).
    "train/rfd4_ae_run.py",
    # Fused optimizer kernels run outside any autograd tape; defers `import ttnn` so CPU tests import cleanly.
    "rfd4/opt_fused.py",
}


def _local_ttnn_imports(path):
    tree = ast.parse(path.read_text(), str(path))
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Import) and any(a.name == "ttnn" for a in sub.names):
                out.append(sub.lineno)
    return out


def test_no_new_function_local_ttnn_import():
    found = {}
    for path in sorted(ROOT.rglob("*.py")):
        if "_vendor" in path.parts:
            continue
        lines = _local_ttnn_imports(path)
        if lines:
            found[path.relative_to(ROOT).as_posix()] = lines
    unexpected = {k: v for k, v in found.items() if k not in ALLOWED}
    assert not unexpected, (
        f"function-local `import ttnn` in {unexpected}: `tape()` rebinds the MODULE global, "
        f"so these call sites run untaped and receive raw handles without raising. Move the "
        f"import to module scope, or add the module to ALLOWED with the reason it does no "
        f"device work under a tape.")


def test_proxy_namespace_test_survives_a_rebound_global():
    """`_Ttnn` must find nested namespaces without reading its own module global."""
    ttnn = pytest.importorskip("ttnn")
    from tt_bio import taped_ttnn as tp

    prev = tp.ttnn
    try:
        tp.ttnn = object()          # what a second proxy installing itself looks like
        shim = tp._Ttnn(ttnn)
        assert isinstance(shim.experimental, tp._Ttnn), (
            "ttnn.experimental came back as something other than a proxy namespace, so every "
            "experimental verb under it would run untaped")
    finally:
        tp.ttnn = prev


def test_module_type_is_what_the_proxy_asks_for():
    from tt_bio import taped_ttnn as tp
    src = pathlib.Path(tp.__file__).read_text()
    assert "isinstance(attr, types.ModuleType)" in src
    assert "isinstance(attr, type(ttnn))" not in src
    assert isinstance(types.ModuleType, type)
