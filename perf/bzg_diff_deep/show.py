import json,glob,os
for f in sorted(glob.glob('/home/ttuser/bzg/bzg-diff-deep/out/b*_c*.json')):
    d=json.load(open(f)); fo=d.get('fold',{}); r=d.get('replay',{})
    B=d['B']
    print(f"{os.path.basename(f):12s} B={B:2d} replay={r.get('ms_per_step')} ms/step ({r.get('ms_per_step',0)/B:.3f}/fold) warm={d['warm_s']} ({d['warm_s']/B:.4f} s/fold) foldwall={fo.get('wall_s')} s/fold={fo.get('s_per_fold')} diff_s={fo.get('diffusion_s')} ({(fo.get('diffusion_s') or 0)/B:.4f}/fold) step={fo.get('step_ms_med')} between={fo.get('between_ms_med')} bubble={d.get('bubble_ms_per_step')} aiclk med/min={fo.get('clk_aiclk_med')}/{fo.get('clk_aiclk_min')} n={fo.get('clk_n')}")
