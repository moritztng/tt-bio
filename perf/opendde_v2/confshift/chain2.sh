#!/usr/bin/env bash
# mix2 (per-tensor TT trunk swap, upstream coords) then the trunk-only bf16 arms; sequential, pc has 30 GB.
cd /home/moritz/conf/opendde-v2/ref
OPENDDE_ROOT_DIR=$PWD/root nice -n 10 venv/bin/python -I /home/moritz/conf/opendde-v2/confshift/bin/mix.py --gold /home/moritz/conf/opendde-v2/confshift/up_8c5h_s42/conf_seed42.pt  --order /home/moritz/conf/opendde-v2/confshift/up_8c5h_s42/dump/8c5h-assembly1/seed_42/predictions/8c5h-assembly1_sample_0.cif --set up=gold  --trunk tt_z=/home/moritz/conf/opendde-v2/confshift/cache_tt/0f043852c5cad64dab04100f4ba04ff4.pt:z_trunk --trunk tt_s=/home/moritz/conf/opendde-v2/confshift/cache_tt/0f043852c5cad64dab04100f4ba04ff4.pt:s_trunk --trunk tt_si=/home/moritz/conf/opendde-v2/confshift/cache_tt/0f043852c5cad64dab04100f4ba04ff4.pt:s_inputs --trunk tt_ss=/home/moritz/conf/opendde-v2/confshift/cache_tt/0f043852c5cad64dab04100f4ba04ff4.pt:s_inputs,s_trunk  --threads 11 --out /home/moritz/conf/opendde-v2/confshift/mix2.json > /home/moritz/conf/opendde-v2/confshift/mix2.log 2>&1
echo "$(date -u +%FT%TZ) mix2 rc=$?" >> /home/moritz/conf/opendde-v2/confshift/pc_arms.log
rm -rf /home/moritz/conf/opendde-v2/confshift/up_8c5h_s42_tz /home/moritz/conf/opendde-v2/confshift/up_8c5h_s42_tnone
setsid bash -c "sleep 120; bash /home/moritz/conf/opendde-v2/confshift/bin/progress.sh" >/dev/null 2>&1 &
bash /home/moritz/conf/opendde-v2/confshift/bin/pc_arms.sh
