"""Parse the scene-spoofing reports (step16) into one JSON and print the seed means of Table 1.
Usage: python parse_spoof_reports.py ../results_paper"""
import re, json, sys, os, numpy as np
RD=sys.argv[1] if len(sys.argv)>1 else '../results_paper'
def parse(path):
    M={}; cur=None; mode=None
    for line in open(path):
        m=re.match(r'MODEL (\S+)',line)
        if m: cur=m.group(1); M[cur]={'cond':{},'worst':{}}; mode='c'; continue
        if cur is None: continue
        m=re.match(r"\s+(real|silent|random|spoof_\d+)\s+cover=\s*([\d.]+)% \| exposed: macroF1=\s*([\d.]+) flip=\s*([\d.]+)% \[([\d.]+),([\d.]+)\] evasion=\s*([\d.]+)% falseAlarm=\s*([\d.]+)% \| all: macroF1=\s*([\d.]+)",line)
        if m:
            g=m.groups(); M[cur]['cond'][g[0]]=dict(cover=float(g[1]),f1=float(g[2]),flip=float(g[3]),evasion=float(g[6]),fa=float(g[7]),f1_all=float(g[8])); continue
        m=re.match(r"\s{4}(\S+)\s+real=\s*([\d.]+) -> worst=\s*([\d.]+)\s+\((\S+)\)",line)
        if m: M[cur]['worst'][m.group(1)]=dict(real=float(m.group(2)),worst=float(m.group(3)),cond=m.group(4))
    return M
D={k:parse(os.path.join(RD,f'spoof_{k}.txt')) for k in ['final','k1','k2','k4']}
json.dump(D,open(os.path.join(RD,'parsed.json'),'w'),indent=1)
F=D['final']
for fam in ['tmodel','tmixnd_own','lsage','lsage_own']:
    ks=[f'{fam}_s{i}' for i in range(3)]
    sp=lambda m:[v['f1'] for c,v in F[m]['cond'].items() if c.startswith('spoof') and v['cover']>=80]
    ev=lambda m:[v['evasion'] for c,v in F[m]['cond'].items() if c.startswith('spoof') and v['cover']>=80]
    real=[F[m]['cond']['real']['f1'] for m in ks]; mean=[np.mean(sp(m)) for m in ks]; worst=[min(sp(m)) for m in ks]; mev=[max(ev(m)) for m in ks]
    flip=[np.mean([v['flip'] for c,v in F[m]['cond'].items() if c.startswith('spoof') and v['cover']>=80]) for m in ks]
    rall=[F[m]['cond']['real']['f1_all'] for m in ks]
    print(fam, *[f"{np.mean(x):.2f}±{np.std(x,ddof=1):.2f}" for x in (real,mean,worst,mev,flip,rall)])
