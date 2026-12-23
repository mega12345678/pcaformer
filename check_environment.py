#!/usr/bin/env python3
"""Verify the CUDA dependency stack and model forward/backward without dataset training."""
import sys
import argparse
from importlib.metadata import version

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cpu',action='store_true',help='test shapes with the reference component; not historical CUDA validation')
    a=p.parse_args()
    import torch
    if not a.cpu:
        if not torch.cuda.is_available():
            raise SystemExit('CUDA unavailable')
        from mamba_ssm import Mamba
        import causal_conv1d
        print('CUDA:', torch.cuda.get_device_name(0))
    print('Python:',sys.version.split()[0], 'Torch:',torch.__version__,'CUDA runtime:',torch.version.cuda)
    for n,v in {'numpy':'2.1.3','scipy':'1.17.1','scikit-learn':'1.8.0','mamba-ssm':'2.2.4','causal-conv1d':'1.5.0.post8'}.items():
        if a.cpu and n in ('mamba-ssm','causal-conv1d'): continue
        actual=version(n).split('+')[0]
        print(n,actual, 'MATCH' if actual==v else f'WARNING expected {v}')
    if sys.version_info[:2]!=(3,12) or torch.__version__.split('+')[0]!='2.5.1' or torch.version.cuda!='12.1':
        print('WARNING: differs from archived Python/PyTorch/CUDA environment')
    sys.argv=[sys.argv[0],'--no-caption','--mamba_impl','ref' if a.cpu else 'auto']
    from pcaformer.historical import PCAFormer
    device='cpu' if a.cpu else 'cuda'
    for classes,bands,g in [(13,30,5),(16,30,5),(13,176,5),(16,274,5),(16,204,6)]:
        for variant in ('full','no_gate+no_fusion'):
            model=PCAFormer(classes,bands,fullband_pca_groups=g,ablation=variant).to(device)
            x=torch.randn(2,bands,9,9,device=device,requires_grad=True)
            y=model(x)
            assert y.shape==(2,classes) and torch.isfinite(y).all()
            y.square().mean().backward()
            assert torch.isfinite(x.grad).all()
            count=sum(p.numel() for p in model.parameters())
            if bands==30:
                expected=(253583 if classes==13 else 253826) if variant=='full' else (113165 if classes==13 else 113408)
                assert count==expected,(count,expected)
            print('PASS',classes,bands,variant,count,flush=True)
            del model,x,y
    print('Model forward/backward PASS (no dataset training)')
if __name__=='__main__':
    main()
