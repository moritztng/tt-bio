# OpenDDE v2

`tt-bio predict --model opendde-v2` runs [OpenDDE v2]({upstream_url}) from {author} on Tenstorrent
Wormhole and Blackhole. It is the OpenDDE network widened to 512 single and pair channels (1.02 B
parameters against 0.66 B for `opendde`) and runs on the same engine, so everything `opendde` takes
works here too: protein, DNA and RNA chains, ligands by CCD code, SMILES or file, ions, modified
residues, covalent bonds, MSAs, templates and the `constraint:` block for guided sampling
([docs/constraint-guidance.md](constraint-guidance.md)).

## Distance constraints

v2 adds one input. A `distance_constraint` names residues or atoms and the distance you expect between
them, and the model adds it to the pair representation before the first recycle. A job without one
folds exactly as it would without the input.

```yaml
distance_constraint:
  pair:
    - left:
        - entity: 1
          copy: 1
          positions: [3]
      right:
        - entity: 1
          copy: 2
          positions: [3]
      max_distance: 12.0
  site:
    - source:
        - entity: 4
      site:
        - entity: 1
          copy: 1
          positions: [5, 6]
      max_distance: 8.0
```

See [docs/opendde_v2/input.md](opendde_v2/input.md) for the full input schema (YAML and upstream JSON)
and [examples/opendde_v2_all_features.yaml](../examples/opendde_v2_all_features.yaml) for a complete
example.

## Weights

The checkpoint is by {author}. {weights_sentence}

{numbers_section}Code: {code_licence}. Credit and licence terms are in [NOTICE](../NOTICE).
