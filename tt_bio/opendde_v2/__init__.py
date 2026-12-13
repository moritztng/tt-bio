"""OpenDDE v2 on Tenstorrent: the OpenDDE engine (`tt_bio.opendde`) at the checkpoint's own widths,
plus the one module the wider graph adds, a distance-constraint pair embedder. The matching
input featurizer is `tt_bio.opendde_v2.constraint`; YAML/JSON I/O is `tt_bio.opendde_v2.io`.

Everything shared with OpenDDE runs through `tt_bio.opendde.OpenDDE` unchanged: widths and head
counts come off the weights (`opendde_config`). Only what is new lives here.
"""
from .constraint import N_DISTANCE_CONSTRAINT_CHANNELS

_ENGINE = ("OpenDDE", "load_opendde_checkpoint", "opendde_config", "route_opendde_weights")


def __getattr__(name):
    """The engine names, imported on first use: the featurizer (`.constraint`, `.io`) stays importable
    without ttnn, so its tests run card-free."""
    if name in _ENGINE:
        from .. import opendde
        return getattr(opendde, name)
    raise AttributeError(name)


class ConstraintEmbedder:
    """Distance constraints -> an additive pair term: one bias-free Linear(5 -> c_z).

    Upstream adds its output to z_init before the first recycle and returns None when the job
    carries no constraint, so an unconstrained fold is untouched. It runs once per fold on an
    (N, N, 5) input, so it stays on the host in fp32."""

    def __init__(self, constraint_state_dict):
        w = constraint_state_dict["distance_z_embedder.weight"]
        assert w.shape[1] == N_DISTANCE_CONSTRAINT_CHANNELS, f"distance_z_embedder takes 5 channels, got {tuple(w.shape)}"
        self.weight = w.float()
        self.c_z = int(w.shape[0])

    def __call__(self, distance):
        """distance: (..., N, N, 5) canonical constraint feature, or None. Returns (..., N, N, c_z) fp32 or None."""
        if distance is None:
            return None
        assert distance.shape[-1] == N_DISTANCE_CONSTRAINT_CHANNELS, f"distance feature must end in 5 channels, got {tuple(distance.shape)}"
        return distance.float() @ self.weight.T


def load_opendde_v2_checkpoint(path):
    """An OpenDDE v2 checkpoint as a flat state_dict. There is no public download yet: `path` is required."""
    if path is None:
        raise ValueError("OpenDDE v2 has no public checkpoint yet; pass the path to a local copy")
    from ..opendde import load_opendde_checkpoint
    return load_opendde_checkpoint(path)


__all__ = ["ConstraintEmbedder", "N_DISTANCE_CONSTRAINT_CHANNELS", "OpenDDE", "load_opendde_v2_checkpoint",
           "opendde_config", "route_opendde_weights"]
