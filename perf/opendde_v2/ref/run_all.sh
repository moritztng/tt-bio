#!/bin/bash
# Golden capture driver (row opendde-v2-ref). CONFIDENTIAL. Sequential, resumable: a job whose e2e .pt exists is skipped.
cd "$HOME/conf/opendde-v2/ref"
export OPENDDE_ROOT_DIR=$PWD/root
FEATS="msa distance_constraint msa_free dna rna ligand_ccd ligand_smiles ligand_file ion modified_residue covalent_bond rna_msa constraints template"
cap() {  # feature seed ckpt extra...
  local f=$1 s=$2 c=$3; shift 3
  local tag=$f; [ "$c" = rc ] || tag="$f@$c"
  [ -f "goldens/$tag/e2e_seed$s.pt" ] && { echo "$(date -u +%FT%TZ) skip $tag s$s"; return; }
  echo "$(date -u +%FT%TZ) start $tag s$s $*"
  nice -n 19 venv/bin/python -I harness/capture.py --feature "$f" --seed "$s" --ckpt "$c" "$@" > "logs/$tag.s$s.log" 2>&1
  echo "$(date -u +%FT%TZ) end $tag s$s rc=$? $(grep -o "modules fired, [0-9]* s" "logs/$tag.s$s.log")"
}
for f in $FEATS; do cap $f 0 rc --f64; cap $f 1 rc --no-modules; done
cap msa 0 rc --no-modules  # no-op guard
cap msa 0 co --f64; cap msa 1 co --no-modules
venv/bin/python -I harness/index.py
echo "$(date -u +%FT%TZ) ALL_DONE"
