"""One line per bzg_scale32 cell: tabulate.py [out_dir]"""
import sys
import json,glob,os,statistics as st
for f in sorted(glob.glob((sys.argv[1] if len(sys.argv) > 1 else '/home/ttuser/bzg/bzg-scale32/out') + '/c*.json'), key=os.path.getmtime):
    o=json.load(open(f)); s=o.get('summary')
    if not s: print(f, o.get('error')); continue
    pc=s['per_chip']
    ck=[b['aiclk_median'] for w in o['workers'].values() for b in w['blocks']]
    la=[b['loadavg'][0] for w in o['workers'].values() for b in w['blocks']]
    warm=[w['warmup'][-1]['wall_s'] for w in o['workers'].values()]
    pl=sorted({p for w in o['workers'].values() for b in w['blocks'] for p in b['plddt']})
    t_go=o["t_go"]; te=min(max(b["t1"] for b in w["blocks"]) for w in o["workers"].values()); bl=[b for w in o["workers"].values() for b in w["blocks"]]
    s["folds_per_hour_all_chips_steady"]=round(3600*sum(b["folds"]*max(0,min(b["t1"],te)-max(b["t0"],t_go))/(b["t1"]-b["t0"]) for b in bl)/(te-t_go),1)
    print(os.path.basename(f)[:-5], 'N=%d'%s['n_chips'], 'thr=%s'%o['threads'],
      's/fold/chip mean %.3f max %.3f'%(s['s_per_fold_chip_mean'], s['s_per_fold_chip_max']),
      'per-chip', [v['s_per_fold'] for v in pc.values()],
      'f/h steady %s tail %s'%(s['folds_per_hour_all_chips_steady'], s['folds_per_hour_incl_tail']),
      'mainCPU/fold %.2f procCPU/fold %.2f'%(s['main_cpu_per_fold'], s['proc_cpu_per_fold']),
      'aiclk min/med %s/%s'%(min(ck), st.median(ck)), 'load %.0f-%.0f'%(min(la),max(la)),
      'warm1 %s'%warm, 'plddt', pl, 'rcs', s['rcs_ok'])
