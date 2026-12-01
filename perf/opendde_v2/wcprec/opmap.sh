#!/bin/bash
# Per-op fidelity map inside the pair stack (orchestrator D-wc-11 item 3): PairformerBlock 24 golden, today's map as
# --base, each op group switched alone. ~1 GB RSS at 116 tokens, so pc is fine; nice'd, 4 threads.
cd ~/conf/opendde-v2/wcprec
cp /home/moritz/.coworker/wt/opendde-v2-wc-precision/perf/opendde_v2/wcprec/prec_emu.py .
BASE='tri_mul_.*linear_([ab]_[pg]|g)$=bfp8:bf16:HiFi3;tri_mul_.*linear_z$=bf16:bf16:HiFi3;@einsum$=bf16:bf16:HiFi3;transition=bfp8:bf16:HiFi2;.=bf16:bf16:HiFi3'
GRP='tm_proj=tri_mul_\w+\.linear_[ab]_p$;tm_gate=tri_mul_\w+\.linear_([ab]_g|g)$;tm_out=tri_mul_\w+\.linear_z$;tm_einsum=@einsum$;ta_qkvg=tri_att_\w+\.(linear|mha\.linear_[qkvg])$;ta_out=tri_att_\w+\.mha\.linear_o$;pt=pair_transition\.;pair_all=(tri_|pair_transition)'
ARMS='f64:f64:HiFi4,bf16:bf16:HiFi3,bf16:bf16:HiFi2,bfp8:bf16:HiFi3,bfp8:bf16:HiFi2,bfp8:bfp8:HiFi2,bfp8:bf16:LoFi,bfp8:bfp8:LoFi'
OMP_NUM_THREADS=4 nice -n 10 ./venv/bin/python -I prec_emu.py --golden goldens/PairformerBlock__pairformer_stack_blocks_24__call0.pt \
  --base "$BASE" --groups "$GRP" --arms "$ARMS" --out out/opmap_block24.json > out/opmap_block24.log 2>&1
echo "OPMAPDONE rc=$?" >> out/opmap_block24.log
