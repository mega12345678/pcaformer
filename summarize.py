#!/usr/bin/env python3
"""Aggregate only completed and validated PCAFormer runs, with explicit seed coverage."""
import argparse
import csv
from pathlib import Path
import statistics
from reproduce import ROOT, PROTOCOL, DATASETS, MODELS, result_from_log, read_json, digest, CORE

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'results')
    a=p.parse_args()
    base=a.output.resolve()/'training'
    summary=[]
    for table,protocol in PROTOCOL.items():
        for dataset in DATASETS:
            for model in MODELS:
                rows=[]
                for seed in range(1,31):
                    dest=base/f'table{table}'/dataset/model/f'seed{seed:02}'
                    if not (dest/'complete.json').exists():continue
                    if read_json(dest/'complete.json')['source_sha256']!=digest(CORE):
                        raise RuntimeError(f'Source mismatch: {dest}')
                    rows.append(result_from_log(dest,(table,dataset,model,seed),False))
                if not rows: continue
                out={'table':table,'protocol':protocol,'dataset':dataset,'variant':model,'n':len(rows),'complete':len(rows)==30}
                for name in ('OA','AA','Kappa','F1','IoU','time','time_epoch','vram_train_mb'):
                    vals=[float(r[name]) for r in rows]
                    out[name+'_mean']=statistics.mean(vals)
                    out[name+'_sd']=statistics.stdev(vals) if len(vals)>1 else ''
                counts={int(r['params']) for r in rows}
                if len(counts)!=1:raise RuntimeError('Inconsistent parameter counts')
                out['params']=counts.pop()
                summary.append(out)
    if not summary: raise SystemExit('No completed training results found.')
    path=base/'summary.csv'
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print(path, '| groups:',len(summary),'| complete:',sum(r['complete'] for r in summary))
if __name__=='__main__':main()
