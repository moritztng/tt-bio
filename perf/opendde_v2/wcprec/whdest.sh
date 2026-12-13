#!/bin/bash
# D-wc-36: WH answer for the trimul group. HiFi2 with fp32 dest hangs Wormhole, so the candidates are the bf16-dest
# modes (fidelity suffix b in prec_emu.py). Block 24 golden, today's map as base, the trimul group (T1 a/b proj,
# gates incl. g_out, bmm_res einsum; tail linear_z stays HiFi3 fp32) switched as one set. ~1 GB, pc is fine.
cd ~/conf/opendde-v2/wcprec
cp /home/moritz/.coworker/wt/opendde-v2-wc-precision/perf/opendde_v2/wcprec/prec_emu.py .
REST='tri_mul_.*linear_z$=bf16:bf16:HiFi3;transition=bfp8:bf16:HiFi2;.=bf16:bf16:HiFi3'
T1='tri_mul_.*linear_([ab]_[pg]|g)$'
run() {  # name t1_fid einsum_fid
  OMP_NUM_THREADS=4 nice -n 10 ./venv/bin/python -I prec_emu.py --golden goldens/PairformerBlock__pairformer_stack_blocks_24__call0.pt \
    --base "$T1=bfp8:bf16:$2;@einsum\$=bf16:bf16:$3;$REST" --groups 'none=^$' --arms f64:f64:HiFi4 --out out/whdest_$1.json > out/whdest_$1.log 2>&1
  echo "$1 rc=$? $(grep '^today' out/whdest_$1.log)"
}
run today HiFi3 HiFi3
run tmh2 HiFi2 HiFi2
for f in HiFi4b HiFi3b HiFi2b; do run all_$f $f $f; done
run t1only_HiFi2b HiFi2b HiFi3
run einsonly_HiFi2b HiFi3 HiFi2b
run einsonly_HiFi3b HiFi3 HiFi3b
