import sys
import unittest
from pathlib import Path
import argparse
import tempfile
import json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import reproduce as r

class LauncherTests(unittest.TestCase):
    def test_matrix(self):
        a=argparse.Namespace(table='all',dataset='all',model='all',seed_start=1,seed_end=30,preflight=False)
        self.assertEqual(len(set(r.matrix(a))),540)
        a.preflight=True
        self.assertEqual(len(set(r.matrix(a))),270)
    def test_commands(self):
        for t in r.PROTOCOL:
            for d in r.DATASETS:
                for m in r.MODELS:
                    cmd=r.worker_args((t,d,m,1),ROOT/'data',ROOT/'tmp')
                    self.assertIn('--no-caption',cmd)
                    self.assertEqual(cmd[cmd.index('--bands')+1], '30' if t=='5' else 'all')
                    self.assertEqual(cmd[cmd.index('--ablation')+1], 'full' if m=='full' else 'no_gate+no_fusion')
                    self.assertEqual(cmd[cmd.index('--train_per_class')+1], '50' if t=='7' and d=='ksc' else '150' if d=='ksc' else '100')
    def test_hash_manifest(self):
        splits=r.read_json(ROOT/'reference/split_hashes.json')
        self.assertEqual(len(splits),270)
        for p in r.PROTOCOL.values():
            for d in r.DATASETS:
                for seed in range(1,31):
                    self.assertEqual(len(splits[f'{p}/{d}/{seed}']),2)
        self.assertEqual(r.digest(r.CORE),r.read_json(ROOT/'reference/source_provenance.json')['released_source_sha256'])
    def test_synthetic_result(self):
        h=r.read_json(ROOT/'reference/split_hashes.json')['random30/ksc/1']
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp); cm=[0]*169
            for i in range(13):cm[i*13+i]=10
            (dest/'metrics.txt').write_text(f'SPLIT_HASH seed=1 train={h[0]} test={h[1]} n_train=13 n_test=130\n'
                +'CONFMAT seed=1 model=pcaformer cm='+','.join(map(str,cm))+'\n'
                +'RESULT seed=1 OA=100 AA=100 Kappa=1 F1=100 IoU=100 params=253583 time=20 time_epoch=0.1 vram_train_mb=10\n')
            self.assertEqual(r.result_from_log(dest,('5','ksc','full',1),False)['OA'],'100')
            (dest/'metrics.txt').write_text('bad')
            with self.assertRaises(RuntimeError):
                r.result_from_log(dest,('5','ksc','full',1),False)
if __name__=='__main__':unittest.main()
