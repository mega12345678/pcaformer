#!/usr/bin/env python3
"""Image-only PCAFormer benchmark launcher; no comparator model code."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import fcntl

ROOT = Path(__file__).resolve().parent
PROTOCOL = {'5': 'random30', '6': 'randomfull', '7': 'disjoint'}
DATASETS = ('ksc', 'hanchuan', 'salinas')
MODELS = ('full', 'lite')
CORE = ROOT / 'pcaformer/historical.py'
DIRS = {'ksc': 'ksc', 'hanchuan': 'whuhi/WHU-Hi-HanChuan', 'salinas': 'salinas'}

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text())

def matrix(args):
    return [(t, d, m, seed)
            for t in (PROTOCOL if args.table == 'all' else [args.table])
            for d in (DATASETS if args.dataset == 'all' else [args.dataset])
            for m in (('full',) if args.preflight else MODELS if args.model == 'all' else [args.model])
            for seed in range(args.seed_start, args.seed_end + 1)]

def worker_args(job, data_root, dest, preflight=False):
    t,d,m,seed = job
    cap = 50 if t == '7' and d == 'ksc' else 150 if d == 'ksc' else 100
    cmd = [sys.executable, '-u', str(CORE), '--dataset', d, '--data_dir', str(data_root/DIRS[d]),
           '--seed', str(seed), '--protocol', 'main' if t == '5' else 'supplement',
           '--split_mode', 'disjoint' if t == '7' else 'random',
           '--bands', '30' if t=='5' else 'all', '--no-caption',
           '--patch_size','9','--train_per_class',str(cap),'--epochs','200','--batch_size','64',
           '--eval_batch','256','--tta','1','--lr','0.0005','--warmup','5','--clip','0',
           '--no_mixup','--uniform_wd','--weight_decay','0.0005','--label_smoothing','0.1',
           '--ablation','full' if m=='full' else 'no_gate+no_fusion',
           '--log_file',str(dest/'metrics.txt')]
    if t == '5':
        cmd += ['--pca_k','15','--g_full','6','--g_pca','3']
    if preflight:
        cmd += ['--split_only']
    else:
        cmd += ['--ckpt_dir',str(dest/'checkpoints')]
    return cmd

def verify_data(data_root, jobs):
    manifest = read_json(ROOT/'reference/data_hashes.json')
    selected = {job[1] for job in jobs}
    failures = []
    for rel, info in manifest.items():
        if not any(rel.startswith(DIRS[d]+'/') for d in selected):
            continue
        f = data_root/rel
        if not f.is_file():
            failures.append(f'Missing {f}')
        elif f.stat().st_size != info['bytes'] or digest(f) != info['sha256']:
            failures.append(f'Dataset byte mismatch: {f}')
        else:
            print('DATA PASS', rel, flush=True)
    if failures:
        raise SystemExit('\n'.join(failures)+'\nCopy the original archived .mat files into the documented folders.')

def result_from_log(dest, job, preflight):
    t,d,m,seed = job
    actual = (dest/'metrics.txt').read_text().splitlines()
    expected = read_json(ROOT/'reference/split_hashes.json')[f'{PROTOCOL[t]}/{d}/{seed}']
    hashes = [dict(x.split('=',1) for x in l.split()[1:]) for l in actual if l.startswith('SPLIT_HASH ')]
    if len(hashes)!=1 or hashes[0]['seed']!=str(seed) or [hashes[0]['train'],hashes[0]['test']]!=expected:
        raise RuntimeError('Missing or inconsistent split record')
    if preflight:
        return {'table': t,'dataset': d,'seed':seed,'status':'split_verified'}
    results = [dict(x.split('=',1) for x in l.split()[1:]) for l in actual if l.startswith('RESULT ')]
    if len(results)!=1 or results[0]['seed']!=str(seed):
        raise RuntimeError('Expected exactly one result record')
    r = results[0]
    if not all(math.isfinite(float(r[k])) for k in ('OA','AA','Kappa','time','params')):
        raise RuntimeError('Nonfinite metric')
    if not (0 <= float(r['OA']) <= 100 and 0 <= float(r['AA']) <= 100 and -1 <= float(r['Kappa']) <= 1):
        raise RuntimeError('Metric outside expected scale')
    if t == '5':
        exp = (253583 if d=='ksc' else 253826) if m=='full' else (113165 if d=='ksc' else 113408)
        if int(r['params']) != exp:
            raise RuntimeError(f'Parameter mismatch: expected {exp}, got {r["params"]}')
    cms = [l for l in actual if l.startswith('CONFMAT ')]
    if len(cms)!=1:
        raise RuntimeError('Missing confusion matrix')
    cm = [int(x) for x in cms[0].split(' cm=')[1].split(',')]
    n = 13 if d=='ksc' else 16
    if len(cm)!=n*n or min(cm)<0 or sum(cm)!=int(hashes[0]['n_test']):
        raise RuntimeError('Confusion matrix shape/count mismatch')
    if abs(100*sum(cm[i*n+i] for i in range(n))/sum(cm)-float(r['OA'])) > 0.000051:
        raise RuntimeError('Confusion matrix OA mismatch')
    return {'table':t,'protocol':PROTOCOL[t],'dataset':d,'variant':m,
            **{k: r[k] for k in ('seed','OA','AA','Kappa','F1','IoU','params','time','time_epoch','vram_train_mb')}}

def write_atomic(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    tmp.replace(path)

def run(args, jobs):
    data_root = args.data_root.resolve()
    verify_data(data_root,jobs)
    prov = read_json(ROOT/'reference/source_provenance.json')
    if digest(CORE)!=prov['released_source_sha256']:
        raise SystemExit('Released training source checksum mismatch')
    # Before expensive work, check the required runtime.
    if not args.preflight:
        check = subprocess.run([sys.executable,'-c',
            'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; from mamba_ssm import Mamba; import causal_conv1d; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'])
        if check.returncode:
            raise SystemExit('CUDA/Mamba environment check failed; see README.')
    else:
        check=subprocess.run([sys.executable,'-c','import torch, numpy, scipy, sklearn, pandas'])
        if check.returncode:
            raise SystemExit('Install prerequisites before CPU preflight.')
    out = args.output.resolve()/('preflight' if args.preflight else 'training')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another launcher is running in this output directory.')
        records=[]; durations=[]
        for i, job in enumerate(jobs,1):
            t,d,m,seed=job
            dest=out/f'table{t}'/d/m/f'seed{seed:02}'
            marker=dest/'complete.json'
            if marker.is_file():
                old=read_json(marker)
                if old['source_sha256']!=digest(CORE):
                    raise SystemExit(f'Existing result has different source: {dest}')
                result=result_from_log(dest,job,args.preflight)
                records.append(result)
                print(f'[{i}/{len(jobs)}] SKIP completed {t}/{d}/{m}/{seed}',flush=True)
                continue
            if dest.exists():
                abandoned=dest.with_name(dest.name+f'.incomplete-{time.time_ns()}')
                dest.rename(abandoned)
            dest.mkdir(parents=True)
            cmd=worker_args(job,data_root,dest,args.preflight)
            write_atomic(dest/'command.json',{'argv':cmd,'source_sha256':digest(CORE)})
            print(f'[{i}/{len(jobs)}] START {t}/{d}/{m}/seed{seed}',flush=True)
            start=time.monotonic()
            env=dict(os.environ,PYTHONUNBUFFERED='1')
            if args.preflight:
                env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            with (dest/'console.log').open('w') as log:
                with subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as p:
                    for line in p.stdout:
                        print(line,end='',flush=True); log.write(line); log.flush()
                    if p.wait()!=0:
                        raise SystemExit(f'Run failed. See {dest/"console.log"}. Completed seeds preserved.')
            result=result_from_log(dest,job,args.preflight)
            elapsed=time.monotonic()-start; durations.append(elapsed)
            records.append(result)
            write_atomic(marker,{'source_sha256':digest(CORE),'elapsed_seconds':elapsed,'result':result})
            eta=sum(durations)/len(durations)*(len(jobs)-i)
            print(f'[{i}/{len(jobs)}] PASS in {elapsed:.1f}s | approximate remaining {eta/3600:.2f}h',flush=True)
        if records:
            summary=out/'last_selection.csv'
            tmp=summary.with_suffix('.tmp')
            with tmp.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
            tmp.replace(summary)
        print('Completed selected jobs:',len(records),'|',out,flush=True)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--table',choices=['5','6','7','all'],default='all')
    p.add_argument('--dataset',choices=[*DATASETS,'all'],default='all')
    p.add_argument('--model',choices=[*MODELS,'all'],default='all')
    p.add_argument('--seed-start',type=int,default=1)
    p.add_argument('--seed-end',type=int,default=30)
    p.add_argument('--data-root',type=Path,default=ROOT/'data')
    p.add_argument('--output',type=Path,default=ROOT/'results')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--plan',action='store_true')
    group.add_argument('--preflight',action='store_true',help='verify splits on CPU; one model-independent split per seed')
    a=p.parse_args(argv)
    if not 1<=a.seed_start<=a.seed_end<=30:
        p.error('seed range must be within 1..30')
    jobs=matrix(a)
    if a.plan:
        for t,d,m,seed in jobs: print(f'Table {t} {PROTOCOL[t]} {d} {m} seed={seed}')
        print(f'{len(jobs)} planned jobs; no training performed.')
        return
    run(a,jobs)

if __name__=='__main__':
    main()
