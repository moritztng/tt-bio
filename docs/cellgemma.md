# CellGemma (`tt-bio perturb`)

`tt-bio perturb` predicts single-cell transcriptional perturbation responses with
[CellGemma](https://huggingface.co/google/cellgemma-e4b) (`google/cellgemma-e4b`) on Tenstorrent
hardware or PyTorch. It takes a control cell state and a perturbation (small molecule, CRISPR gene
knockdown, cytokine stimulation, or clinical treatment text) and outputs ranked differentially
expressed genes, optionally reconstructed into full expression vectors with one of the 13 pretrained
`ExpressionDecoder` checkpoints.

## Quick start

```bash
# Small-molecule perturbation on a bundled control cell
tt-bio perturb --drug-name trametinib \
  --smiles "CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC(=CC=C4)NC(=O)C)C5CC5" \
  --concentration "0.5 uM" --control-dataset tahoe --output-dir out/

# Single or combinatorial CRISPR gene knockdown
tt-bio perturb --gene-knockdown TP53 --gene-knockdown MDM2 --control-dataset k562 --output-dir out/

# Cytokine stimulation from a local expression file (.json, .csv, or .h5ad)
tt-bio perturb --cytokine IFNG --cell-input cell.h5ad --decoder tahoe --output-dir out/

# Batch virtual screening from a JSON or CSV manifest
tt-bio perturb --batch screen.csv --control-dataset tahoe --batch-size 4 --output-dir out/
```

When `--output-dir` is set, results are written to `<output-dir>/perturb_results.json` (full
predictions and decoded expression vectors) and `<output-dir>/perturb_summary.csv` (ranked DEG
counts and top genes per perturbation).

## CLI options

| Flag | Default | Description |
|---|---|---|
| `--model` | `cellgemma` | Virtual-cell perturbation model. |
| `--drug-name` | `None` | Small-molecule drug name. |
| `--smiles` | `None` | Small-molecule SMILES string. |
| `--concentration` | `None` | Small-molecule concentration with units (for example `'0.5 uM'`). |
| `--gene-knockdown` | `()` | Gene symbol for single or combinatorial CRISPR knockdown (repeatable). |
| `--cytokine` | `()` | Cytokine gene symbol for single or combinatorial stimulation (repeatable). |
| `--treatment` | `None` | Clinical or patient tumor treatment text. |
| `--control-dataset` | `None` | Bundled control dataset from `controls_sample.json` (for example `tahoe`, `k562`). |
| `--cell-idx` | `0` | Control cell index within `--control-dataset`. |
| `--cell-input` | `None` | Cell expression file (`.json`, `.csv`, or `.h5ad`). |
| `--decoder` | `None` | Pretrained `ExpressionDecoder` dataset name (one of 13; defaults to `--control-dataset`). |
| `--no-decoder` | off | Output raw ranked `+GENE`/`-GENE` residuals without `ExpressionDecoder`. |
| `--batch` | `None` | Batch virtual-screening manifest (`.json` or `.csv`). |
| `--temperature` | `0.7` | Sampling temperature (`0` for greedy). |
| `--max-new-tokens` | `8192` | Maximum generated tokens. |
| `--seed` | `None` | Random seed for deterministic sampling. |
| `--batch-size` | `1` | Batch size (auto-shrinks on OOM). |
| `--output-dir` | `None` | Directory to write `perturb_results.json` and `perturb_summary.csv`. |
| `--model-dir` | `None` | Local `google/cellgemma-e4b` checkpoint directory. |
| `--backend` | `ttnn` | Execution backend (`ttnn` or `torch`). |

## Performance

On a 32-chip Blackhole Galaxy (32x p150a, TP=1 data-parallel, live AICLK 1281-1350 MHz), CellGemma runs at **12.58 simulations/s** (0.393 simulations/s per chip), **5.18x** simulations per hardware dollar compared to a DGX B200 running vLLM with prefix caching and FP8 KV cache (**6.42x** vs cold-prompt BF16).

Code: Apache-2.0.
