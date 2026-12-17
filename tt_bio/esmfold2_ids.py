"""Which model ids are ESMFold2, and which released id each variant behaves like.

ESMFold2.1 (2026-11-30) is ESMFold2 with a retrained confidence head and nothing else. That is
measured, not taken from the model card: at the pinned revisions every tensor outside
``confidence_head.*`` is byte-identical, and the configs differ only in a field every tt-bio
entry point sets explicitly (``scripts/hub_shard_tensor_diff.py``, ``tt_bio/esmfold2_variant.py``).

So every per-model rule that holds for ``esmfold2`` holds for ``esmfold2.1``: the same size
ceilings, the same token bucketing, the same distogram grid, the same flags, the same recycling
and sampling defaults. Rather than copy each of those rows and leave four places to update the
next time a checkpoint lands, the tables derive their variant rows from the released ones here.
A variant that one day needs its own row is then a visible exception rather than a silent copy
that stopped matching.

This module imports nothing, so any table can use it without a cycle.
"""

from __future__ import annotations

__all__ = ["RELEASED", "VARIANT_BASE", "FAMILY", "NO_MSA_ENCODER",
           "WITH_MSA_ENCODER", "with_variants"]

#: The checkpoints Biohub released first, and which tt-bio has always had.
RELEASED: tuple[str, ...] = ("esmfold2", "esmfold2-fast")

#: Each later variant, and the released id it behaves exactly like.
VARIANT_BASE: dict[str, str] = {"esmfold2.1": "esmfold2", "esmfold2.1-fast": "esmfold2-fast"}

#: Every ESMFold2 model id, released first.
FAMILY: tuple[str, ...] = (*RELEASED, *VARIANT_BASE)


def with_variants(table: dict) -> dict:
    """``table`` plus a row for each variant, copied from the id it behaves like.

    A variant whose base is not in ``table`` gets no row: a table that only covers ``esmfold2``
    should not grow an ``esmfold2.1-fast`` entry out of nowhere. A variant already present is
    left alone, so a table can state its own exception and this will not overwrite it.
    """
    return {**{variant: table[base] for variant, base in VARIANT_BASE.items() if base in table},
            **table}


#: The ids whose checkpoint has no MSA encoder, and the id to use instead to fold with the MSA.
NO_MSA_ENCODER: tuple[str, ...] = tuple(m for m in FAMILY if m.endswith("-fast"))
WITH_MSA_ENCODER: dict[str, str] = {m: m[: -len("-fast")] for m in NO_MSA_ENCODER}
