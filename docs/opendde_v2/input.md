# OpenDDE v2 input (conf-only)

`tt-bio predict <input> --model opendde-v2` (alias `opendde-v2`) rides the OpenDDE worker path with OpenDDE v2's checkpoint
(`--checkpoint` or `$TT_BIO_OPENDDE_V2`; reference conformers from `ccd_table.npz` beside it or
`$TT_BIO_OPENDDE_V2_CONFORMERS`). It reads the tt-bio YAML below, or upstream's JSON job list unchanged
(staged to YAML plus a sidecar that carries the JSON's alignments and template hits).

`examples/opendde_v2_all_features.yaml` reaches every feature in one job.

| Feature | YAML | Upstream JSON |
|---|---|---|
| protein, copies | `protein: {id: [A, B], sequence: ...}` | `proteinChain` + `count` |
| unknown residue | `X` in a protein, `N` in RNA/DNA: backbone atoms only, identity hidden from MSA/templates | same |
| modified residue | `modifications: [{position: 5, ccd: PTR}]` | `modifications` (`ptmType: CCD_PTR`) |
| RNA / DNA | `rna:` / `dna:` | `rnaSequence` / `dnaSequence` |
| ligand: CCD, SMILES, file | `ligand: {ccd: ATP}` / `{smiles: ...}` / `{file: x.sdf}` (relative to the input) | `CCD_`, SMILES, `FILE_` |
| glycan / multi-CCD | `ligand: {ccd: [NAG, NAG]}` + `constraints: - bond:` | `CCD_NAG_NAG` + `covalent_bonds` |
| ion | `ligand: {ccd: MG}` | `ion` |
| covalent bond | `constraints: - bond: {atom1: [A, 14, ND2], atom2: [G, 1, C1]}` | `covalent_bonds` |
| MSA | `msa: path.a3m` / `empty`, or the search | `pairedMsaPath` / `unpairedMsaPath` / `precomputed_msa_dir` (sidecar) |
| RNA MSA | `msa:` on an `rna:` chain | `unpairedMsaPath` with `--use_rna_msa` |
| templates | `templates:` block | `templatesPath` with `--use_template` (needs kalign, mmCIFs + release dates under `$MOL_ROOT_DIR`) |
| distance constraint | top-level `distance_constraint:` (upstream's field unchanged) | `distance_constraint` |
| guided sampling | top-level `constraint:` with `--use_tfg_guidance` | `constraint` |

`distance_constraint` has `pair` (`left`/`right` selector lists, `min_distance`/`max_distance`) and
`site` (`source`/`site`, `max_distance`); a selector is `{entity: <1-based sequences entry>, copy:
<1-based>, positions: [...]}`. It becomes the `[N_token, N_token, 5]` tensor OpenDDE v2's constraint
embedder reads (pair present, pair min/32, pair max/32, site present, site max/32). Any model other
than opendde-v2 refuses an input that carries it.

Parity: every key OpenDDE v2's model reads is exact against upstream's featurizer on 11 cases
(`perf/opendde_v2/io_parity.py`; state/opendde-v2/parity/io.json).
