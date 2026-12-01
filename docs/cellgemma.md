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
tt-bio perturb --drug-name trametinib --concentration "0.5 uM" --control-dataset tahoe --output-dir out/

# Single or combinatorial CRISPR gene knockdown
tt-bio perturb --gene-knockdown TP53 --gene-knockdown MDM2 --control-dataset k562 --output-dir out/

# Cytokine stimulation from a local expression file (.json, .csv, or .h5ad)
tt-bio perturb --cytokine IFNG --cell-input cell.h5ad --decoder tahoe --output-dir out/

# Batch virtual screening from a JSON or CSV manifest
tt-bio perturb --batch screen.csv --control-dataset tahoe --batch-size 4 --output-dir out/
```

Results are written to `<output-dir>/perturb_results.json` when `--output-dir` is set.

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
| `--output-dir` | `None` | Directory to write `perturb_results.json`. |
| `--model-dir` | `None` | Local `google/cellgemma-e4b` checkpoint directory. |
| `--backend` | `ttnn` | Execution backend (`ttnn` or `torch`). |

Code: Apache-2.0.
