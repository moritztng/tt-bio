#!/usr/bin/env python3
"""Mean-pooled ESM-2 embeddings for a FASTA, on a Tenstorrent card or on the host CPU.

The pooling is the common Hugging Face recipe: the encoder's last hidden state (after the
final layer norm), the <cls> and <eos> rows dropped, the mean over residues, float32.
The CPU path is that recipe verbatim (EsmModel, float32, eager attention, highest matmul
precision), so it doubles as the reference the card is compared against.

Outputs in --out, keyed by the first word of each FASTA header:
    pooled.npz     one [1280] vector per sequence
    pooled.csv     the same, one row per sequence
    residues.npz   one [L, 1280] matrix per sequence
    timings.csv    warm forward times (one warm-up, then --repeats timed calls)
    run.json       checkpoint, revision, weights sha256, device, versions

For an offline run, stage the checkpoint into --cache-dir first (hub layout) and set
HF_HUB_OFFLINE=1; nothing here reaches the network then.

    python scripts/esm2_embed.py panel.fasta --out esm2_tt --cache-dir weights/
    python scripts/esm2_embed.py panel.fasta --out esm2_cpu --cache-dir weights/ --device cpu
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

ESM2_650M = "facebook/esm2_t33_650M_UR50D"


def read_fasta(path: Path) -> dict[str, str]:
    records, key = {}, None
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            key = line[1:].split()[0]
            if key in records:
                raise ValueError(f"duplicate FASTA id {key!r}")
            records[key] = ""
        elif line.strip():
            if key is None:
                raise ValueError(f"{path}: sequence before the first header")
            records[key] += line.strip()
    return records


def cpu_encoder(model: str, revision: str | None, cache_dir: str | None):
    from transformers import EsmForMaskedLM

    torch.set_float32_matmul_precision("highest")
    esm = EsmForMaskedLM.from_pretrained(model, revision=revision, cache_dir=cache_dir,
                                         dtype=torch.float32, attn_implementation="eager").esm.eval()

    def encode(input_ids: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return esm(input_ids=input_ids, attention_mask=torch.ones_like(input_ids)).last_hidden_state

    return encode


def tt_encoder(model: str, cache_dir: str | None):
    from tt_bio.saprot import load_esm2

    esm = load_esm2(model, cache_dir)

    def encode(input_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return esm(input_ids, want_logits=False)[1].float()

    return encode


def weights_sha256(model: str, revision: str | None, cache_dir: str | None) -> str | None:
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(model, "model.safetensors", cache_dir=cache_dir, revision=revision)
    if not isinstance(path, str):
        return None
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("fasta", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=("tt", "cpu"), default="tt")
    ap.add_argument("--model", default=ESM2_650M, help="any ESM-2 checkpoint on the hub (default: %(default)s)")
    ap.add_argument("--cache-dir", default=None, help="hub cache holding the staged checkpoint")
    ap.add_argument("--repeats", type=int, default=5, help="timed forwards per sequence after one warm-up")
    args = ap.parse_args()

    import transformers
    from transformers import AutoTokenizer

    from tt_bio.weights import hf_revision

    revision = hf_revision(args.model)
    tok = AutoTokenizer.from_pretrained(args.model, revision=revision, cache_dir=args.cache_dir)
    encode = (cpu_encoder(args.model, revision, args.cache_dir) if args.device == "cpu"
              else tt_encoder(args.model, args.cache_dir))

    panel = read_fasta(args.fasta)
    pooled, residues, timings = {}, {}, []
    for key, seq in panel.items():
        ids = tok(seq, return_tensors="pt")["input_ids"]
        if tok.convert_ids_to_tokens(ids[0, 1:-1].tolist()) != list(seq):
            raise ValueError(f"{key}: tokenization does not map 1:1 onto the sequence")
        encode(ids)  # warm-up at this length
        ms = []
        for _ in range(args.repeats):
            t0 = perf_counter()
            hidden = encode(ids)
            ms.append(1000 * (perf_counter() - t0))
        matrix = hidden[0, 1:-1].float().cpu().numpy()  # drop <cls> and <eos>
        if matrix.shape[0] != len(seq) or not np.isfinite(matrix).all():
            raise ValueError(f"{key}: bad embedding, shape {matrix.shape}")
        residues[key], pooled[key] = matrix, matrix.mean(axis=0)
        timings.append([key, len(seq), median(ms), *ms])
        print(f"{key:<16} {len(seq):5} aa  {median(ms):9.2f} ms", flush=True)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "pooled.npz", **pooled)
    np.savez(out / "residues.npz", **residues)
    width = len(next(iter(pooled.values())))
    with (out / "pooled.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", *[f"dim_{i}" for i in range(width)]])
        w.writerows([k, *(f"{x:.9g}" for x in v)] for k, v in pooled.items())
    with (out / "timings.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "length_aa", "median_ms", *[f"rep_{n}_ms" for n in range(1, args.repeats + 1)]])
        w.writerows(timings)
    (out / "run.json").write_text(json.dumps(dict(
        model=args.model, revision=revision,
        weights_sha256=weights_sha256(args.model, revision, args.cache_dir),
        device="tenstorrent" if args.device == "tt" else f"cpu ({platform.processor() or platform.machine()})",
        torch=torch.__version__, transformers=transformers.__version__,
        sequences=len(pooled), pooling="mean over residues, <cls>/<eos> excluded, last hidden state",
        warm_panel_ms=sum(t[2] for t in timings)), indent=2) + "\n")
    print(f"wrote {len(pooled)} embeddings to {out}")


if __name__ == "__main__":
    main()
