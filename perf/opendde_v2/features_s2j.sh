#!/bin/bash
# structure_to_json parity (row opendde-v2-features): upstream `opendde json` vs tt-bio `json` (mol1_json.convert) on the
# same files, three option sets, with upstream's CCD (ttccd/) and tt-bio's shipped one (tt/). Runs on qb2 at nice 19,
# cores 12-15. Needs ./in (cif), ./tree (tt_bio of the sha under test). Graded by tests/test_opendde_v2_features.py
# (OPENDDE_V2_S2J=<this dir>).
set -u; cd ~/conf/opendde-v2/work/features/s2j; K=~/conf/opendde-v2
UCOMP=$K/ref/root/common/components.cif
export OPENDDE_ROOT_DIR=$K/ref/root
TTPY=$K/ttbio-venv/bin/python
# a .pdb input: 2lwu.cif rewritten as PDB by biotite
$TTPY -I -c 'import biotite.structure.io.pdbx as x, biotite.structure.io.pdb as p, sys
s=x.get_structure(x.CIFFile.read("in/2lwu.cif"), model=1); f=p.PDBFile(); f.set_structure(s); f.write("in_pdb/2lwu_p.pdb")' 2>/dev/null || true
for opts in "" "--assembly_id 1" "--include_discont_poly_poly_bonds"; do
  tag=$(echo "x$opts" | tr -dc 'a-z0-9_'); rm -rf up/$tag tt/$tag ttccd/$tag; mkdir -p up/$tag tt/$tag ttccd/$tag
  for f in in/*.cif in_pdb/*.pdb; do [ -f "$f" ] || continue
    timeout 600 taskset -c 12-15 nice -n 19 $K/ref/venv/bin/opendde json -i $f -o up/$tag $opts > up/$tag/$(basename $f).log 2>&1 || echo "UP-FAIL $tag $f"
  done
  for comp in "$UCOMP:ttccd" "$HOME/.boltz/mol1/common/components.cif:tt"; do c=${comp%:*} d=${comp##*:}
    for f in in/*.cif in_pdb/*.pdb; do [ -f "$f" ] || continue
      PYTHONPATH=$PWD/tree timeout 600 taskset -c 12-15 nice -n 19 $TTPY -c "
import sys; from pathlib import Path; from tt_bio import mol1_json
kw=dict(altloc='first', assembly_id=None, include_discont_poly_poly_bonds=False)
o='$opts'.split()
if '--assembly_id' in o: kw['assembly_id']=o[1]
if '--include_discont_poly_poly_bonds' in o: kw['include_discont_poly_poly_bonds']=True
mol1_json.convert(Path('$f'), Path('$d/$tag'), Path('$c'), **kw)" > $d/$tag/$(basename $f).log 2>&1 || echo "TT-FAIL $d $tag $f"
    done
  done
done
$TTPY -I - <<'PY'
import json, glob, os
for tag in sorted(os.listdir("up")):
    for u in sorted(glob.glob(f"up/{tag}/*.json")):
        n = os.path.basename(u)
        for d in ("ttccd", "tt"):
            t = f"{d}/{tag}/{n}"
            if not os.path.exists(t): print(f"{tag} {n} {d}: MISSING"); continue
            a, b = json.load(open(u)), json.load(open(t))
            print(f"{tag} {n} {d}: {'IDENTICAL' if a == b else 'DIFF'}")
PY
