#!/usr/bin/env python
# coding: utf-8
"""
pcaformer.py - PCAFormer for hyperspectral image classification (single file: model, splits, training, evaluation).

PCAFormer is a caption-assisted dual-stream transformer with a PCA-initialized, trainable 1x1 projection:
  spectral squeeze-and-excitation gate over the bands
    stream 1: all B bands                      (FGEM groups G = 6 at 30 bands)
    stream 2: PCA-initialized 1x1 projection   (B -> B' = 15 channels at 30 bands, G = 3), trained together with the network
  per stream: pre-conv + pixel attention -> FGEM (Fourier group-mixing) + linear bypass, blended by sigmoid(gate) (gate starts at 0)
              -> rotary position embedding (RoPE) -> one Mamba layer -> LayerNorm      (81 tokens of width d = 80 per stream)
  [CLS] + 81 + 81 (+ one caption token) -> 3-layer pre-norm transformer (4 heads, FFN 128) -> [CLS] -> linear classifier
  About 259 K parameters at 30 bands (259,266 on Salinas / WHU-Hi-HanChuan and 259,023 on KSC, with the caption token).

DATA ARE NOT INCLUDED. Download the scenes from their official pages and respect their terms of use:
  KSC, Salinas      https://ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes   (no licence or citation text on the page)
  WHU-Hi-HanChuan   https://rsidea.whu.edu.cn/e-resource_WHUHi_sharing.htm   (academic use only; cite Y. Zhong et al., Remote Sensing of
                    Environment, vol. 250, art. 112012, 2020)
The caption csv files (columns "Description" and "Class name", one row per labelled pixel) are not included either.

TWO PROTOCOLS (--protocol), both with the same network and the same recipe:
  main        random split, 30 evenly spaced bands, caption token ON   (the caption is derived from the ground-truth class of the pixel:
              a caption-assisted UPPER BOUND, not an HSI-only result; the run also reports the shuffled-caption control OA_shuf)
  supplement  disjoint split (tiles + exclusion gap), all bands, caption token OFF (HSI only; train and test patches share no pixel)
  Every part can be overridden: --split_mode, --bands, --caption / --no-caption.

SPLITS
  random    per class min(train_per_class, floor(n_c / 2)) training pixels drawn at random, all other labelled pixels are test pixels.
            With 9x9 patches the train and test patches OVERLAP (a test patch can contain training pixels): the script prints how many.
  disjoint  the scene is cut into tile x tile blocks (10 for KSC, 32 for HanChuan and Salinas); about half of the tiles are train tiles
            (a greedy assignment that gives every class about half of its pixels to the train tiles, redrawn up to --split_tries times);
            every labelled pixel in a test tile is a test pixel; the training pixels (same per-class target as above) are drawn at random
            from the train-tile pixels whose Chebyshev distance to EVERY test pixel is > gap (gap = patch_size - 1 = 8), so no training
            patch shares a pixel with a test patch (checked by an assertion). The split is redrawn for every seed.
  Both depend on the seed only. Default training pixels per class: KSC 150, HanChuan 100, Salinas 100 (protocol decision, not tuned).

RECIPE (do not change if you want to reproduce the paper): 9x9 patches, train-only min/max normalisation, AdamW (lr 3e-4, weight decay 5e-4,
  no weight decay on the PCA projection), 10 warm-up epochs then cosine, 200 epochs, batch 64, label smoothing 0.1, gradient clipping 0.5,
  spectral mixup (alpha ~ U(0, 0.2)), dihedral augmentation, final-epoch weights, NO validation set. Test-time: raw single pass (headline)
  and 8-fold dihedral TTA + logit adjustment (secondary).

MAMBA. If mamba_ssm is installed and a GPU is present, mamba_ssm.Mamba is used. Otherwise a pure-PyTorch implementation of the same layer
  (same equations, same parameters) is used; it is slower. --mamba_impl ref forces the pure-PyTorch layer. The line "Mamba implementation"
  in the log says which one ran. Results can differ slightly between the two because of float round-off.

USAGE (full paths work; if a data file is not found a folder / file dialog opens)
  python pcaformer.py --dataset salinas --data_dir /path/to/salinas --protocol main --seed 1
  python pcaformer.py --dataset ksc --data_dir /path/to/ksc --protocol main --seed_start 1 --seed_end 30
  python pcaformer.py --dataset hanchuan --data_dir /path/to/hanchuan --protocol supplement --seed_start 1 --seed_end 30 --ckpt_dir ckpt
  python pcaformer.py --dataset salinas --protocol main --split_only            # build the split of the seed, print the counts, stop
  python pcaformer.py --selftest                                                # parameter counts and a forward pass, no data needed
  If a long run is stopped, run the same line again: finished seeds are read from --ckpt_dir. The log (RESULT / CONFMAT lines) is appended
  to --log_file, a per-seed csv is written next to it and a mean +- std table over the seeds is printed at the end.

REQUIREMENTS: python >= 3.9, torch, numpy, scipy, scikit-learn, pandas (h5py only for MATLAB v7.3 files; mamba_ssm optional; tkinter optional).
"""
import argparse
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy.io
import scipy.ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, jaccard_score,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader, Dataset

# ============================================================================
# 1. dataset registry
# ============================================================================
DATASETS = {
    'ksc': dict(
        title='KSC',
        class_names=['Scrub', 'Willow swamp', 'CP hammock', 'CP/Oak hammock', 'Slash pine', 'Oak/Broadleaf hammock', 'Hardwood swamp',
                     'Graminoid marsh', 'Spartina marsh', 'Cattail marsh', 'Salt marsh', 'Mud flats', 'Water'],
        ref_counts=[761, 243, 256, 252, 161, 229, 105, 431, 520, 404, 419, 503, 927],                     # 5,211 labelled pixels
        csv_names=['scrub', 'willow swamp', 'cabbage palm hammock', 'cabbage oak palm hammock', 'slash pine', 'oak broadleaf hammock',
                   'hardwood swamp', 'graminoid marsh', 'spartina marsh', 'cattail marsh', 'salt marsh', 'mud flats', 'water'],
        csv_aliases=[['willow'], ['cp hammock', 'cabbage palm'], ['cabbage palm oak hammock', 'cp oak hammock', 'cabbage palm oak', 'cabbage oak hammock'],
                     ['slash pines'], ['oak broad leaf hammock', 'broadleaf oak hammock', 'oak broadleaf'], ['hardwood'], ['graminoid'], ['spartina'],
                     ['cattail'], ['salt'], ['mud flat', 'mudflats', 'mud'], []],
        hsi_files=['KSC_data.mat', 'KSC.mat', 'ksc_data.mat', 'ksc.mat'], gt_files=['KSC_gt.mat', 'ksc_gt.mat'],
        hsi_keys=['data', 'KSC', 'ksc'], gt_keys=['gt', 'KSC_gt', 'ksc_gt'],
        caption_files=['ksc.csv', 'KSC.csv', 'ksc_captions.csv', 'KSC_captions.csv', 'ksc_data.csv', 'KSC_data.csv'],
        train_per_class=150, tile=10, fullband_pca_groups=5),
    'hanchuan': dict(
        title='WHU-Hi-HanChuan',
        class_names=['Strawberry', 'Cowpea', 'Soybean', 'Sorghum', 'Water spinach', 'Watermelon', 'Greens', 'Trees', 'Grass', 'Red roof',
                     'Gray roof', 'Plastic', 'Bare soil', 'Road', 'Bright object', 'Water'],
        ref_counts=[44735, 22753, 10287, 5353, 1200, 4533, 5903, 17978, 9469, 10516, 16911, 3679, 9116, 18560, 1136, 75401],   # 257,530
        csv_names=None,                                                                                     # = lower-cased class names
        csv_aliases=[[], [], [], [], ['waterspinach'], [], ['green'], ['tree'], [], [], ['grey roof'], [], [], [], ['bright objects'], []],
        hsi_files=['WHU_Hi_HanChuan.mat', 'HanChuan.mat', 'hanchuan.mat'], gt_files=['WHU_Hi_HanChuan_gt.mat', 'HanChuan_gt.mat', 'hanchuan_gt.mat'],
        hsi_keys=['WHU_Hi_HanChuan', 'whu_hi_hanchuan', 'HanChuan', 'hanchuan', 'data'],
        gt_keys=['WHU_Hi_HanChuan_gt', 'whu_hi_hanchuan_gt', 'HanChuan_gt', 'hanchuan_gt', 'gt', 'GT'],
        caption_files=['hanchuan.csv', 'HanChuan.csv', 'hanchuan_captions.csv', 'HanChuan_captions.csv', 'WHU_Hi_HanChuan.csv'],
        train_per_class=100, tile=32, fullband_pca_groups=5),
    'salinas': dict(
        title='Salinas',
        class_names=['Broccoli w. 1', 'Broccoli w. 2', 'Fallow', 'Fallow rough plow', 'Fallow smooth', 'Stubble', 'Celery', 'Grapes untrained',
                     'Soil vineyard', 'Corn senesced', 'Lettuce 4wk', 'Lettuce 5wk', 'Lettuce 6wk', 'Lettuce 7wk', 'Vineyard untrained',
                     'Vineyard trellis'],
        ref_counts=[2009, 3726, 1976, 1394, 2678, 3959, 3579, 11271, 6203, 3278, 1068, 1927, 916, 1070, 7268, 1807],        # 54,129
        csv_names=None,
        csv_aliases=[['broccoli w 1', 'broccoli green weeds 1', 'brocoli green weeds 1'], ['broccoli w 2', 'broccoli green weeds 2', 'brocoli green weeds 2'],
                     [], ['fallow rough plough'], [], [], [], ['grapes'], ['soil vineyard develop', 'soil vinyard develop'],
                     ['corn senesced green weeds'], ['lettuce romaine 4wk', 'lettuce 4 wk'], ['lettuce romaine 5wk', 'lettuce 5 wk'],
                     ['lettuce romaine 6wk', 'lettuce 6 wk'], ['lettuce romaine 7wk', 'lettuce 7 wk'], ['vinyard untrained'],
                     ['vineyard vertical trellis', 'vinyard vertical trellis']],
        hsi_files=['salinas_corrected.mat', 'Salinas_corrected.mat', 'Salinas.mat', 'salinas.mat'], gt_files=['salinas_gt.mat', 'Salinas_gt.mat'],
        hsi_keys=['salinas_corrected', 'Salinas_corrected', 'salinas', 'data'], gt_keys=['salinas_gt', 'Salinas_gt', 'gt', 'GT'],
        caption_files=['salinas.csv', 'Salinas.csv', 'salinas_captions.csv', 'Salinas_captions.csv', 'salinas_corrected.csv', 'Salinas_corrected.csv'],
        train_per_class=100, tile=32, fullband_pca_groups=6),
}
# parameter counts of the released runs (RoPE active, caption dimension 64), used by --selftest; None = no reference value
EXPECTED_PARAMS = {('salinas', 30, True): 259266, ('hanchuan', 30, True): 259266, ('ksc', 30, True): 259023,
                   ('salinas', 'all', False): 438766, ('ksc', 'all', False): 397990, ('hanchuan', 'all', False): 591009}
# legacy build of the HanChuan supplement (--legacy_hanchuan): the same network without the RoPE frequencies (591,009 - 40)
LEGACY_PARAMS = {('hanchuan', 'all', False): 590969}
FULL_BANDS = {'ksc': 176, 'hanchuan': 274, 'salinas': 204}

# ============================================================================
# 2. command line
# ============================================================================
parser = argparse.ArgumentParser(description='PCAFormer (V6): main protocol (random split, 30 bands, caption) and supplementary protocol '
                                             '(disjoint split, all bands, no caption).', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--dataset', choices=sorted(DATASETS), default=None, help='scene (required unless --selftest)')
parser.add_argument('--protocol', choices=['main', 'supplement'], default='main',
                    help='main = random split + 30 bands + caption; supplement = disjoint split + all bands + no caption')
parser.add_argument('--split_mode', choices=['random', 'disjoint'], default=None, help='override the split of the protocol')
parser.add_argument('--bands', type=str, default=None, help="number of evenly spaced bands (np.linspace(0, B_all-1, B).round()) or 'all'; default 30 (main) / all (supplement)")
parser.add_argument('--caption', action=argparse.BooleanOptionalAction, default=None, help='caption token on / off; default on (main) / off (supplement)')
parser.add_argument('--seed', type=int, default=1, help='single seed (used when --seed_start / --seed_end are not given)')
parser.add_argument('--seed_start', type=int, default=None)
parser.add_argument('--seed_end', type=int, default=None, help='last seed, inclusive (the paper uses 1 to 30)')
parser.add_argument('--data_dir', type=str, default=None, help='folder with the .mat files of the scene (a folder dialog opens if they are not found)')
parser.add_argument('--caption_csv', type=str, default=None, help='caption csv (columns "Description", "Class name"); searched next to the data if omitted')
parser.add_argument('--cap_dim', type=int, default=64, help='dimension of the TF-IDF -> SVD caption vector')
parser.add_argument('--train_per_class', type=int, default=None, help='training pixels per class, capped at floor(n/2); default KSC 150, HanChuan 100, Salinas 100')
parser.add_argument('--patch_size', type=int, default=9)
parser.add_argument('--tile', type=int, default=None, help='disjoint split: tile side in pixels; default KSC 10, HanChuan / Salinas 32')
parser.add_argument('--gap', type=int, default=None, help='disjoint split: exclusion gap, default patch_size - 1 = 8 (train and test centres >= 9 apart)')
parser.add_argument('--tile_assign', choices=['balanced', 'random'], default='balanced')
parser.add_argument('--train_tile_frac', type=float, default=0.5, help='disjoint split: share of the tiles that are train tiles')
parser.add_argument('--min_test_per_class', type=int, default=30, help='disjoint split: every class must keep at least this many test pixels')
parser.add_argument('--split_tries', type=int, default=2000, help='disjoint split: maximum number of tile assignments tried per seed')
parser.add_argument('--epochs', type=int, default=200)
parser.add_argument('--batch_size', type=int, default=64)
parser.add_argument('--lr', type=float, default=3e-4)
parser.add_argument('--warmup', type=int, default=10, help='warm-up epochs')
parser.add_argument('--weight_decay', type=float, default=5e-4)
parser.add_argument('--label_smoothing', type=float, default=0.1)
parser.add_argument('--clip', type=float, default=0.5, help='gradient-norm clipping (0 = off)')
parser.add_argument('--no_mixup', action='store_true', help='switch the spectral mixup off')
parser.add_argument('--no_rope', action='store_true', help='switch the rotary position embedding off (identity; no RoPE parameters)')
parser.add_argument('--legacy_hanchuan', action='store_true',
                    help='recipe of the build that produced the HanChuan supplement row of the submitted paper: RoPE off, lr 5e-4, 5 warm-up epochs, '
                         'no gradient clipping, no spectral mixup (590,969 parameters at full band). Overrides --lr, --warmup, --clip, --no_rope, --no_mixup')
parser.add_argument('--tta', type=int, default=8, help='dihedral test-time augmentation views (1 = off)')
parser.add_argument('--eval_batch', type=int, default=256, help='batch size of the evaluation passes (does not change training)')
parser.add_argument('--pca_k', type=int, default=None, help="sensitivity sweep: number of PCA channels B' of stream 2 (default 15 at 30 bands, else 30)")
parser.add_argument('--g_full', type=int, default=None, help='sensitivity sweep: FGEM groups of stream 1 (default 6 at 30 bands; 6 for any other explicit --bands)')
parser.add_argument('--g_pca', type=int, default=None, help='sensitivity sweep: FGEM groups of stream 2 (default 3 at 30 bands; 3 for any other explicit --bands)')
parser.add_argument('--mamba_impl', choices=['auto', 'ref'], default='auto', help="'auto' = mamba_ssm on a GPU if installed, else pure PyTorch; 'ref' = always pure PyTorch")
parser.add_argument('--ckpt_dir', type=str, default='', help='save every trained network here and reload it when the same seed is run again')
parser.add_argument('--log_file', type=str, default=None, help='RESULT / CONFMAT lines are appended here (default: pcaformer_results/<dataset>_<protocol>.txt)')
parser.add_argument('--confmat', action='store_true', help='print the test confusion matrix of every seed')
parser.add_argument('--split_only', action='store_true', help='build the split of the first seed, print counts and the overlap check, then stop')
parser.add_argument('--ablation', choices=['full','no_gate+no_fusion'], default='full')
parser.add_argument('--uniform_wd', action='store_true', help='apply the same weight decay to all trainable parameters')
parser.add_argument('--selftest', action='store_true', help='build the model for every dataset / protocol, compare the parameter counts and run a forward pass; no data needed')
args = parser.parse_args()
if args.legacy_hanchuan:
    args.lr, args.warmup, args.clip, args.no_rope, args.no_mixup = 5e-4, 5, 0.0, True, True

PROTOCOL_DEFAULTS = {'main': dict(split_mode='random', bands='30', caption=True),
                     'supplement': dict(split_mode='disjoint', bands='all', caption=False)}


def _bands_arg(s):
    s = str(s).strip().lower()
    return 0 if s in ('all', '0', 'none', '') else int(s)


# ============================================================================
# 3. helpers
# ============================================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _pick_dialog(kind, title, filetypes=None):
    """folder / file dialog as the last resort; returns '' when no display or tkinter is available"""
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)
        out = filedialog.askdirectory(title=title) if kind == 'dir' else filedialog.askopenfilename(title=title, filetypes=filetypes or [])
        root.destroy()
        return out or ''
    except Exception as e:
        print('file dialog unavailable:', e)
        return ''


def _find_name(d, names):
    """case-insensitive file lookup in folder d (so KSC.mat and ksc.mat are the same on Linux)"""
    if not d or not Path(d).is_dir():
        return None
    have = {p.name.lower(): p.name for p in Path(d).iterdir() if p.is_file()}
    for n in names:
        if n.lower() in have:
            return have[n.lower()]
    return None


def resolve_data_dir(ds, data_dir):
    here = Path(__file__).resolve().parent
    name = args.dataset
    candidates = [data_dir, str(here), str(here / 'data' / name), str(here / 'data'), str(Path.cwd()), str(Path.cwd() / 'data' / name),
                  str(Path.home() / 'data' / name)]
    ok = lambda d: _find_name(d, ds['hsi_files']) and _find_name(d, ds['gt_files'])
    for c in candidates:
        if c and ok(c):
            return str(Path(c).resolve())
    
    raise FileNotFoundError('Could not find {} and {}. Give the folder with --data_dir. Tried: {}'.format(
        ds['hsi_files'], ds['gt_files'], [c for c in candidates if c]))


def load_array(path, keys, ndim):
    try:
        m = scipy.io.loadmat(path)
    except NotImplementedError:                              # MATLAB v7.3 (HDF5) file
        try:
            import h5py
        except ImportError:
            raise SystemExit('{} is a MATLAB v7.3 file: pip install h5py'.format(path))
        with h5py.File(path, 'r') as f:
            m = {k: np.array(f[k]).T for k in f.keys() if isinstance(f[k], h5py.Dataset)}
    for k in keys:
        if k in m:
            return np.asarray(m[k])
    cands = [(k, np.asarray(v)) for k, v in m.items() if not k.startswith('__') and isinstance(v, np.ndarray) and v.ndim == ndim]
    if not cands:
        raise KeyError('no {}-D array in {}'.format(ndim, path))
    k, a = max(cands, key=lambda kv: kv[1].size)
    print("  (using key '{}' from {})".format(k, Path(path).name))
    return a


# ============================================================================
# 4. captions (HyperCap-style csv: the k-th labelled pixel of a class in raster order gets the k-th caption of that class)
# ============================================================================
def _norm_name(x):
    return re.sub(r'[^a-z0-9]+', ' ', str(x).lower()).strip()


def resolve_caption_csv(ds, data_dir, given):
    here = Path(__file__).resolve().parent
    cands = [given]
    for base in [data_dir, str(here), str(here / 'data'), str(here / 'data' / args.dataset), str(Path.cwd())]:
        for n in ds['caption_files']:
            cands.append(str(Path(base) / n))
    for c in cands:
        if c and Path(c).is_file():
            return str(Path(c).resolve())
    picked = _pick_dialog('file', 'Select the {} caption csv (columns Description, Class name)'.format(ds['title']), [('CSV', '*.csv')])
    if picked and Path(picked).is_file():
        return str(Path(picked).resolve())
    raise FileNotFoundError('Could not find the {} caption csv. Give it with --caption_csv (or run with --no-caption). Tried: {}'.format(
        ds['title'], [c for c in cands if c]))


def build_caption_grid(csv_path, gt, ds):
    """(H, W) object array with the caption of every labelled pixel (class names matched loosely, then by pixel count)"""
    names = ds['class_names']
    C = len(names)
    csv_names = ds['csv_names'] or [n.lower() for n in names]
    df = pd.read_csv(csv_path)
    for col in ('Description', 'Class name'):
        if col not in df.columns:
            raise KeyError('caption csv {} has no column "{}" (columns: {})'.format(csv_path, col, list(df.columns)))
    n_blank = int(df['Description'].isna().sum())
    df['Description'] = df['Description'].fillna('')
    df['cls'] = df['Class name'].map(_norm_name)
    csv_counts = df['cls'].value_counts().to_dict()
    gt_counts = [int((gt == c + 1).sum()) for c in range(C)]
    chosen, used = {}, set()
    for c in range(C):                                            # 1) by name
        alts = [_norm_name(csv_names[c]), _norm_name(names[c])] + [_norm_name(a) for a in ds['csv_aliases'][c]]
        hit = [n for n in dict.fromkeys(alts) if n in csv_counts and n not in used]
        if hit:
            chosen[c] = hit[0]
            used.add(hit[0])
    for c in range(C):                                            # 2) by pixel count among the csv classes not used yet
        if c in chosen:
            continue
        cand = [n for n, k in csv_counts.items() if n not in used and k == gt_counts[c]]
        if len(cand) != 1:
            raise ValueError('class {} ({}, {} pixels): no caption class named like it and {} unused csv classes with exactly that many rows. '
                             'Class names in the csv: {}'.format(c + 1, names[c], gt_counts[c], len(cand), csv_counts))
        chosen[c] = cand[0]
        used.add(cand[0])
        print('NOTE: class {} ({}) matched to csv class "{}" by its pixel count ({})'.format(c + 1, names[c], cand[0], gt_counts[c]))
    grid = np.empty(gt.shape, dtype=object)
    for c in range(C):
        caps = df.loc[df['cls'] == chosen[c], 'Description'].tolist()
        xy = np.argwhere(gt == c + 1)                              # row-major = raster order
        if len(caps) != len(xy):
            raise ValueError('class {} ({}): {} pixels in the ground truth but {} captions in the csv'.format(c + 1, names[c], len(xy), len(caps)))
        for (i, j), t in zip(xy, caps):
            grid[i, j] = t
    extra = {k: v for k, v in csv_counts.items() if k not in used}
    if extra:
        print('WARNING: caption csv rows with class names that match no class were ignored: {}'.format(extra))
    print('captions: {} | rows {:,} | blank captions {} | paired to pixels in raster order | all {} classes matched'.format(csv_path, len(df), n_blank, C))
    return grid


class CaptionEncoder:
    """TF-IDF -> SVD -> L2 norm, fitted on the TRAIN captions only (no test text is seen, no model download)."""
    def __init__(self, dim):
        self.dim = dim

    def fit(self, texts):
        self.vec = TfidfVectorizer(sublinear_tf=True, min_df=2)
        X = self.vec.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=min(self.dim, X.shape[1] - 1), random_state=0).fit(X)
        self.out_dim = self.svd.n_components
        return self

    def transform(self, texts):
        Z = self.svd.transform(self.vec.transform(texts)).astype(np.float32)
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)


# ============================================================================
# 5. splits (one split per seed), normalisation, patches
# ============================================================================
def make_split_random(gt, num_classes, train_per_class, seed):
    rng = np.random.default_rng(seed)
    tr_xy, tr_y, te_xy, te_y = [], [], [], []
    for c in range(1, num_classes + 1):
        xy = np.argwhere(gt == c)
        perm = rng.permutation(len(xy))
        n_tr = max(1, min(train_per_class, len(xy) // 2))
        tr, te = xy[perm[:n_tr]], xy[perm[n_tr:]]
        tr_xy.append(tr); tr_y.append(np.full(len(tr), c))
        te_xy.append(te); te_y.append(np.full(len(te), c))
    return np.concatenate(tr_xy), np.concatenate(tr_y), np.concatenate(te_xy), np.concatenate(te_y), {}


def make_split_disjoint(gt, num_classes, class_names, train_per_class, patch_size, seed, opt):
    """Tile split + exclusion gap (leakage-free for patch-based networks).
    1) cut the scene into tile x tile blocks; a share (train_tile_frac) of the blocks are TRAIN tiles, the rest TEST tiles ('balanced' =
       randomised greedy assignment that gives every class about that share of its pixels to the train tiles; 'random' = plain random draw);
    2) the TEST pixels are the labelled pixels in the test tiles;
    3) a train pixel is SAFE when its Chebyshev distance to every labelled test pixel is > gap, so no train patch shares a pixel with a test
       patch. The training pixels (target per class = min(train_per_class, floor(n/2))) are drawn at random from the SAFE labelled pixels of
       the train tiles. If a class has fewer than 10 safe pixels, the farthest unsafe ones fill it up to 10 and every test pixel within gap
       pixels of such a pixel is dropped; with enough safe pixels no test pixel is lost to the gap;
    4) the tile assignment is redrawn (up to split_tries times) until every class reaches its training target and keeps at least
       min_test_per_class test pixels; the best attempt is used otherwise (deterministic for a given seed)."""
    H, W = gt.shape
    T = int(opt.tile)
    gap = int(opt.gap) if opt.gap is not None else patch_size - 1
    C = num_classes
    nty, ntx = -(-H // T), -(-W // T)
    n_tiles = nty * ntx
    tile_id = (np.arange(H) // T)[:, None] * ntx + (np.arange(W) // T)[None, :]
    n_train_tiles = min(n_tiles - 1, max(1, int(round(opt.train_tile_frac * n_tiles))))
    rng = np.random.default_rng(seed)
    labelled = gt > 0
    n_lab = np.bincount(gt[labelled], minlength=C + 1)[1:]
    tgt = np.minimum(train_per_class, np.maximum(1, n_lab // 2))
    min_te = max(1, opt.min_test_per_class)
    M = np.zeros((n_tiles, C))                                                  # labelled pixels per tile and class
    lab_xy = np.argwhere(labelled)
    np.add.at(M, (tile_id[lab_xy[:, 0], lab_xy[:, 1]], gt[lab_xy[:, 0], lab_xy[:, 1]] - 1), 1.0)
    tiles_with = np.flatnonzero(M.sum(1) > 0)

    def assign_tiles():
        if opt.tile_assign == 'random':
            is_tr = np.zeros(n_tiles, dtype=bool)
            is_tr[rng.permutation(n_tiles)[:n_train_tiles]] = True
            return is_tr
        is_tr = rng.random(n_tiles) < opt.train_tile_frac                         # empty tiles: random
        want_tr = opt.train_tile_frac * n_lab
        want_te = (1.0 - opt.train_tile_frac) * n_lab
        got_tr, got_te = np.zeros(C), np.zeros(C)
        for t in rng.permutation(tiles_with):
            need_tr = float(np.sum(M[t] * (want_tr - got_tr) / n_lab))
            need_te = float(np.sum(M[t] * (want_te - got_te) / n_lab))
            go_tr = (need_tr - need_te + rng.normal(0.0, 0.15 * max(M[t].sum(), 1.0) / max(n_lab.mean(), 1.0))) > 0
            is_tr[t] = go_tr
            (got_tr if go_tr else got_te).__iadd__(M[t])
        return is_tr

    best = None
    for attempt in range(1, max(1, opt.split_tries) + 1):
        is_train_tile = assign_tiles()
        in_train = is_train_tile[tile_id]
        train_lab, test_lab = labelled & in_train, labelled & ~in_train
        avail_tr = np.bincount(gt[train_lab], minlength=C + 1)[1:]
        avail_te = np.bincount(gt[test_lab], minlength=C + 1)[1:]
        if avail_te.min() < 1 or avail_tr.min() < 1:
            continue
        dist = scipy.ndimage.distance_transform_cdt(~test_lab, metric='chessboard')
        tr_idx, n_safe = [], np.zeros(C, dtype=int)
        train_mask = np.zeros((H, W), dtype=np.uint8)
        for c in range(1, C + 1):
            cand = np.argwhere((gt == c) & in_train)
            d = dist[cand[:, 0], cand[:, 1]]
            safe = cand[d > gap]
            n_safe[c - 1] = len(safe)
            if len(safe) >= tgt[c - 1]:
                sel = safe[rng.permutation(len(safe))[:int(tgt[c - 1])]]
            else:
                sel = safe
                need = max(0, min(10, len(cand)) - len(safe))                     # fill up to 10 with the farthest unsafe pixels
                if need > 0:
                    uns = np.flatnonzero(d <= gap)
                    uns = uns[np.lexsort((rng.random(len(uns)), -d[uns]))][:need]
                    sel = np.concatenate([safe, cand[uns]])
            tr_idx.append(sel)
            train_mask[sel[:, 0], sel[:, 1]] = 1
        forbidden = scipy.ndimage.maximum_filter(train_mask, size=2 * gap + 1) > 0
        test_mask = test_lab & ~forbidden
        n_te = np.bincount(gt[test_mask], minlength=C + 1)[1:]
        n_tr_c = np.array([len(s) for s in tr_idx])
        score = float(np.min(np.minimum(n_tr_c / tgt, n_te / min_te)))
        if best is None or score > best[0]:
            best = (score, attempt, (tr_idx, test_mask, avail_tr, avail_te, n_te, is_train_tile, n_safe, n_tr_c))
        if score >= 1.0:
            break
    if best is None:
        print('WARNING disjoint split failed for tile={} after {} tries. Retrying with tile={} and a random tile assignment'.format(T, opt.split_tries, max(5, T // 2)))
        opt.tile = max(5, T // 2)
        opt.tile_assign = 'random'
        return make_split_disjoint(gt, num_classes, class_names, train_per_class, patch_size, seed + 1, opt)
    score, used_attempt, pack = best
    tr_idx, test_mask, avail_tr, avail_te, n_te, is_train_tile, n_safe, n_tr_c = pack
    if score < 1.0:
        print('WARNING disjoint split (seed {}): best of {} tile assignments leaves a class under target (score {:.2f}); '
              'consider a smaller --tile or --min_test_per_class'.format(seed, opt.split_tries, score))
    if min(len(s) for s in tr_idx) < 10 or n_te.min() < 1:
        bad = [class_names[i] for i in range(C) if len(tr_idx[i]) < 10 or n_te[i] < 1]
        raise RuntimeError('disjoint split: class(es) {} end with < 10 train pixels or no test pixel at tile {}; use a smaller --tile '
                           '(or --tile_assign random / another --train_tile_frac)'.format(bad, T))
    te_all = np.argwhere(test_mask)
    te_y = gt[te_all[:, 0], te_all[:, 1]]
    tr_xy = np.concatenate(tr_idx)
    tr_y = np.concatenate([np.full(len(s), c) for c, s in enumerate(tr_idx, start=1)])
    info = dict(tile=T, gap=gap, n_tiles=n_tiles, n_train_tiles=int(is_train_tile.sum()), attempt=used_attempt, labelled=n_lab,
                avail_tr=avail_tr, avail_te=avail_te, n_te=n_te, n_safe=n_safe, n_tr=n_tr_c, tgt=tgt)
    return tr_xy, tr_y, te_all, te_y, info


def check_split(tr_xy, te_xy):
    kt = set(map(tuple, tr_xy.tolist())); ke = set(map(tuple, te_xy.tolist()))
    assert len(kt) == len(tr_xy) and len(ke) == len(te_xy), 'duplicate coordinates in a split'
    assert not (kt & ke), 'train/test overlap'


def split_overlap_report(tr_xy, te_xy, patch_size):
    """test pixels whose 9x9 patch shares a pixel with a train patch (Chebyshev centre distance <= patch_size - 1), and those whose
    patch even contains a train pixel (distance <= patch_size // 2)"""
    d, _ = cKDTree(tr_xy).query(te_xy, p=np.inf)
    n = len(te_xy)
    ov, inside = int(np.sum(d <= patch_size - 1)), int(np.sum(d <= patch_size // 2))
    print('patch-overlap check ({0}x{0} patches): min train-test centre distance = {1:.0f} px | test patches sharing pixels with a train patch: '
          '{2:,} of {3:,} ({4:.1f}%) | test patches that contain a train pixel: {5:,} ({6:.1f}%)'.format(
              patch_size, d.min(), ov, n, 100.0 * ov / n, inside, 100.0 * inside / n))
    return ov


def fit_normaliser(raw, xy):
    px = raw[xy[:, 0], xy[:, 1], :]
    px = np.where(np.isfinite(px), px, np.nan)
    return (np.nanmin(px, axis=0).astype(np.float32), np.nanmax(px, axis=0).astype(np.float32), np.nanmedian(px, axis=0).astype(np.float32))


def apply_normaliser(raw, lo, hi, med):
    out = np.where(np.isfinite(raw), raw, med[None, None, :])
    out = (out - lo[None, None, :]) / (hi - lo + 1e-8)[None, None, :]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def build_cube(raw, tr_xy, patch_size):
    """train-only min/max normalisation, reflect padding, (bands, H + 2r, W + 2r) tensor"""
    hsi = apply_normaliser(raw, *fit_normaliser(raw, tr_xy))
    r = patch_size // 2
    hsi = np.pad(hsi, ((r, r), (r, r), (0, 0)), mode='reflect')
    return torch.from_numpy(np.ascontiguousarray(hsi.transpose(2, 0, 1)))


def get_pca_components(raw, tr_xy, n_components):
    """PCA loadings fitted on the (train-only normalised) training pixels; they only INITIALISE the 1x1 projection of stream 2"""
    lo, hi, med = fit_normaliser(raw, tr_xy)
    px = raw[tr_xy[:, 0], tr_xy[:, 1], :]
    px = np.where(np.isfinite(px), px, med[None, :])
    px = np.clip((px - lo[None, :]) / (hi - lo + 1e-8)[None, :], 0.0, 1.0).astype(np.float32)
    pca = PCA(n_components=n_components, random_state=0).fit(px)
    return pca.components_.astype(np.float32), pca.explained_variance_ratio_


class PatchDataset(Dataset):
    def __init__(self, hsi_pad, xy, y, patch_size, augment=False, cap=None):
        self.hsi = hsi_pad
        self.cap = torch.from_numpy(np.asarray(cap, dtype=np.float32)) if cap is not None else None
        self.xy = np.asarray(xy, dtype=np.int64)
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64) - 1)
        self.s, self.augment = patch_size, augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, k):
        i, j = self.xy[k]
        s = self.s
        h = self.hsi[:, i:i + s, j:j + s]
        if self.augment:                                           # random dihedral transform of the patch
            k4 = int(torch.randint(0, 4, (1,)))
            if k4:
                h = torch.rot90(h, k4, (1, 2))
            if torch.rand(1) < 0.5:
                h = torch.flip(h, (2,))
            if torch.rand(1) < 0.5:
                h = torch.flip(h, (1,))
        c = self.cap[k] if self.cap is not None else torch.zeros(1)
        return h.contiguous(), c, self.y[k]


# ============================================================================
# 6. the network
# ============================================================================
class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__(); self.norm = nn.LayerNorm(dim); self.fn = fn

    def forward(self, x):
        return self.fn(self.norm(x))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads, dim_head, dropout):
        super().__init__()
        inner = dim_head * heads
        self.heads, self.scale = heads, dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = [t.reshape(b, n, self.heads, -1).transpose(1, 2) for t in self.to_qkv(x).chunk(3, dim=-1)]     # (b, h, n, d)
        att = self.attn_drop(((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1))
        return self.to_out((att @ v).transpose(1, 2).reshape(b, n, -1))


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([PreNorm(dim, Attention(dim, heads, dim_head, dropout)),
                                                    PreNorm(dim, FeedForward(dim, mlp_dim, dropout))]) for _ in range(depth)])

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


class SpectralChannelGate(nn.Module):
    """spectral squeeze-and-excitation: global average pool of every band over the patch, bottleneck MLP, sigmoid weight per band"""
    def __init__(self, bands, reduction=16):
        super().__init__()
        hid = max(4, bands // reduction)
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1), nn.Linear(bands, hid), nn.GELU(), nn.Linear(hid, bands), nn.Sigmoid())

    def forward(self, x):
        return x * self.gate(x).unsqueeze(-1).unsqueeze(-1)


class PCAProjection(nn.Module):
    """trainable 1x1 projection B -> B' (no bias) + BatchNorm + GELU; the weights start at the PCA loadings of the training pixels"""
    def __init__(self, in_bands, pca_bands, init_components=None):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(in_bands, pca_bands, kernel_size=1, bias=False), nn.BatchNorm2d(pca_bands), nn.GELU())
        if init_components is not None:
            comp = np.asarray(init_components, dtype=np.float32)
            assert comp.shape == (pca_bands, in_bands), 'init_components shape mismatch'
            with torch.no_grad():
                self.proj[0].weight.copy_(torch.from_numpy(comp).unsqueeze(-1).unsqueeze(-1))

    def forward(self, x):
        return self.proj(x)


class RotaryEmbedding(nn.Module):
    """'lang'-style rotary position embedding (theta = 10000, not learned). rotate_queries_or_keys(t) rotates the first `dim` channels of the
    last axis of t (..., seq_len, channels) and passes the others through; the network uses RotaryEmbedding(dim = d // 2), i.e. half of the
    80 channels. The 20 frequencies are kept as a frozen parameter (requires_grad = False), as in the code the paper results come from, so the
    parameter count includes them (2 x 20 = 40)."""
    def __init__(self, dim, theta=10000):
        super().__init__()
        assert dim % 2 == 0, 'RotaryEmbedding: dim must be even'
        self.freqs = nn.Parameter(1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim)), requires_grad=False)

    @staticmethod
    def _rotate_half(x):
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def rotate_queries_or_keys(self, t):
        pos = torch.arange(t.shape[-2], device=t.device, dtype=self.freqs.dtype)
        freqs = torch.repeat_interleave(torch.einsum('n,f->nf', pos, self.freqs), 2, dim=-1).to(t.dtype)
        rot_dim = freqs.shape[-1]
        t_rot, t_pass = t[..., :rot_dim], t[..., rot_dim:]
        return torch.cat([t_rot * freqs.cos() + self._rotate_half(t_rot) * freqs.sin(), t_pass], dim=-1)


class MambaRef(nn.Module):
    """Pure-PyTorch Mamba (v1) mixer, same equations and parameters as mamba_ssm.Mamba (selective scan, sequential). The sequences here are
    short (81 tokens), so the loop over time is cheap. Used when mamba_ssm is not installed or no GPU is present."""
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_inner, self.d_state, self.d_conv = expand * d_model, d_state, d_conv
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)).repeat(self.d_inner, 1))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u):                                          # u: (B, L, d_model)
        if self.training and torch.is_grad_enabled():              # recompute in backward: the unrolled scan would otherwise keep a lot of memory
            return torch.utils.checkpoint.checkpoint(self._forward, u, use_reentrant=False)
        return self._forward(u)

    def _forward(self, u):
        B, L, _ = u.shape
        x, z = self.in_proj(u).chunk(2, dim=-1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :L])        # (B, d_inner, L)
        dt, Bm, Cm = torch.split(self.x_proj(x.transpose(1, 2)), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt))                       # (B, L, d_inner)
        A = -torch.exp(self.A_log.float())                         # (d_inner, d_state)
        h = x.new_zeros(B, self.d_inner, self.d_state)
        ys = []
        for t in range(L):
            d_t = delta[:, t].unsqueeze(-1)
            h = torch.exp(d_t * A) * h + d_t * Bm[:, t].unsqueeze(1) * x[:, :, t].unsqueeze(-1)
            ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1) + self.D * x[:, :, t])
        y = torch.stack(ys, dim=1) * F.silu(z)
        return self.out_proj(y)


_MAMBA = {'cls': None, 'name': ''}


def make_mamba(d_model):
    if _MAMBA['cls'] is None:
        cls, name = MambaRef, 'pure-PyTorch Mamba (same equations as mamba_ssm; slower)'
        if args.mamba_impl == 'auto' and torch.cuda.is_available():
            try:
                from mamba_ssm import Mamba as _M
                cls, name = _M, 'mamba_ssm.Mamba (CUDA)'
            except Exception as e:
                raise RuntimeError('CUDA Mamba extension required for benchmark training') from e
        _MAMBA['cls'], _MAMBA['name'] = cls, name
        print('Mamba implementation:', name, flush=True)
    return _MAMBA['cls'](d_model=d_model, d_state=16, d_conv=4, expand=2)


class PA(nn.Module):
    """pixel attention: depth-wise 3x3 conv -> sigmoid -> multiplicative gate"""
    def __init__(self, dim):
        super().__init__()
        self.pa_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return x * self.sigmoid(self.pa_conv(x))


class PreConv(nn.Module):
    """1x1 conv + grouped 3x3 conv (BatchNorm, GELU, dropout) with a residual connection"""
    def __init__(self, in_chans, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_chans, in_chans, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_chans)
        g = 4
        if in_chans % g != 0:
            for gg in [3, 2, 1]:
                if in_chans % gg == 0:
                    g = gg
                    break
        self.conv2 = nn.Conv2d(in_chans, in_chans, kernel_size=3, padding=1, groups=g, bias=False)
        self.bn2 = nn.BatchNorm2d(in_chans)
        self.act = nn.GELU()
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        residual = x
        x = self.drop(self.act(self.bn1(self.conv1(x))))
        x = self.act(self.bn2(self.conv2(x)))
        return x + residual


class FGEM(nn.Module):
    """Fourier group-mixing: 2-D FFT of the patch, grouped complex linear mixing of the channels, soft-shrinkage, inverse FFT, 1x1 conv to
    the token width; returns (B, 81, d) tokens"""
    def __init__(self, in_chans, embed_dim, n_groups=8, sparsity_threshold=0.05, dropout=0.1):
        super().__init__()
        if in_chans % n_groups != 0:
            for gg in [6, 5, 4, 3, 2, 1]:
                if in_chans % gg == 0:
                    n_groups = gg
                    break
        assert in_chans % n_groups == 0, '{} % {} != 0'.format(in_chans, n_groups)
        self.n_groups, self.hidden_size, self.sparsity_threshold = n_groups, in_chans, sparsity_threshold
        self.block_size = in_chans // n_groups
        self.scale = 0.02
        self.w1 = nn.Parameter(self.scale * torch.randn(2, n_groups, self.block_size, self.block_size))
        self.b1 = nn.Parameter(self.scale * torch.randn(2, n_groups, self.block_size))
        self.act = nn.GELU()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=1)
        self.batch_norm = nn.BatchNorm2d(embed_dim)
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x):
        dtype = x.dtype
        x = x.clamp(-50, 50)
        x_f = torch.fft.rfft2(x.float(), dim=(2, 3), norm='ortho')
        origin = x_f
        B = x.shape[0]
        x_f = x_f.reshape(B, self.n_groups, self.block_size, x_f.shape[2], x_f.shape[3])
        o_r1 = torch.einsum('bkihw,kio->bkohw', x_f.real, self.w1[0])
        o_r2 = torch.einsum('bkihw,kio->bkohw', x_f.imag, self.w1[1])
        o_real = self.act(o_r1 - o_r2 + self.b1[0, :, :, None, None]) + x_f.real
        o_i1 = torch.einsum('bkihw,kio->bkohw', x_f.imag, self.w1[0])
        o_i2 = torch.einsum('bkihw,kio->bkohw', x_f.real, self.w1[1])
        o_imag = self.act(o_i1 + o_i2 + self.b1[1, :, :, None, None]) + x_f.imag
        x_c = F.softshrink(torch.stack([o_real, o_imag], dim=-1), lambd=self.sparsity_threshold)
        x_c = torch.view_as_complex(x_c)
        x_c = x_c.reshape(B, self.hidden_size, x_c.shape[3], x_c.shape[4]) + origin
        x = torch.fft.irfft2(x_c, s=(x.shape[2], x.shape[3]), dim=(2, 3), norm='ortho')
        x = torch.nan_to_num(x, nan=0.0, posinf=1e3, neginf=-1e3).type(dtype)
        x = self.drop(self.act(self.batch_norm(self.proj(x))))
        return x.flatten(2).transpose(1, 2)


class NoRope(nn.Module):
    """identity in place of RotaryEmbedding (no parameters); used by --no_rope / --legacy_hanchuan"""
    def rotate_queries_or_keys(self, t):
        return t


class PCAFormer(nn.Module):
    """PCAFormer. hsi_bands = number of input bands B (30 in the main protocol).
    B = 30:   B' = 15 PCA channels, FGEM groups 6 (stream 1) and 3 (stream 2).
    B != 30:  B' = 30, groups 12 if B % 12 == 0 else 8 (stream 1) and fullband_pca_groups (stream 2; KSC and HanChuan 5, Salinas 6); stream 1 is padded by
              replication up to a multiple of its group count (HanChuan: 274 -> 280).
    pca_k / g_full / g_pca override B' and the groups (sensitivity sweep). rope=False replaces RoPE by the identity (legacy build). cap_dim > 0 adds one caption token at the end of the sequence."""
    def __init__(self, num_classes, hsi_bands, pca_init_components=None, cap_dim=0, fullband_pca_groups=6, pca_k=None, g_full=None, g_pca=None, rope=True, ablation="full"):
        super().__init__()
        self.cap_dim = cap_dim
        if hsi_bands == 30:
            pca_bands, n_groups_full, n_groups_pca = 15, 6, 3
        else:
            pca_bands, n_groups_full, n_groups_pca = 30, (12 if hsi_bands % 12 == 0 else 8), fullband_pca_groups
        if pca_k:
            pca_bands = pca_k
        if g_full:
            n_groups_full = g_full
        if g_pca:
            n_groups_pca = g_pca
        dim, mlp_dim, depth_fusion = 80, 128, 3
        self.pca_bands, self.n_groups_full, self.n_groups_pca = pca_bands, n_groups_full, n_groups_pca
        new_bands_full = math.ceil(hsi_bands / n_groups_full) * n_groups_full
        self.pad_full = nn.ReplicationPad3d((0, 0, 0, 0, 0, new_bands_full - hsi_bands)) if new_bands_full != hsi_bands else nn.Identity()
        new_bands_pca = math.ceil(pca_bands / n_groups_pca) * n_groups_pca
        self.pad_pca = nn.ReplicationPad3d((0, 0, 0, 0, 0, new_bands_pca - pca_bands)) if new_bands_pca != pca_bands else nn.Identity()
        self.spectral_gate = SpectralChannelGate(hsi_bands)
        self.pca_project = PCAProjection(hsi_bands, pca_bands, pca_init_components)
        in_ch1 = new_bands_full                                    # ---- stream 1: all bands
        self.pre1, self.pa1 = PreConv(in_ch1, dropout=0.1), PA(in_ch1)
        self.fgem1 = FGEM(in_ch1, dim, n_groups=n_groups_full, sparsity_threshold=0.05, dropout=0.1)
        self.bypass1 = nn.Linear(in_ch1, dim)
        self.gate1 = nn.Parameter(torch.zeros(1))
        self.rope1 = RotaryEmbedding(dim=dim // 2) if rope else NoRope()
        self.norm1 = nn.LayerNorm(dim)
        self.mamba_stack1 = nn.ModuleList([make_mamba(dim)])
        in_ch2 = new_bands_pca                                     # ---- stream 2: PCA-initialized projection
        self.pre3, self.pa3 = PreConv(in_ch2, dropout=0.1), PA(in_ch2)
        self.fgem3 = FGEM(in_ch2, dim, n_groups=n_groups_pca, sparsity_threshold=0.05, dropout=0.1)
        self.bypass3 = nn.Linear(in_ch2, dim)
        self.gate3 = nn.Parameter(torch.zeros(1))
        self.rope3 = RotaryEmbedding(dim=dim // 2) if rope else NoRope()
        self.norm3 = nn.LayerNorm(dim)
        self.mamba_stack3 = nn.ModuleList([make_mamba(dim)])
        self.drop = nn.Dropout(0.1)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.trf = Transformer(dim, depth_fusion, 4, dim // 4, mlp_dim, 0.1)
        self.mlp_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))
        if cap_dim > 0:                                            # caption token: Linear-GELU-LayerNorm + a learnable position
            self.cap_proj = nn.Sequential(nn.Linear(cap_dim, dim), nn.GELU(), nn.LayerNorm(dim))
            self.cap_pos = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        self.ablation = ablation
        if ablation == 'frozen_pca':
            self.pca_project.proj[0].weight.requires_grad_(False)
        if 'no_gate' in ablation.split('+'): self.spectral_gate = nn.Identity()
        if ablation == 'no_preconv': self.pre1 = self.pre3 = nn.Identity()
        if ablation == 'no_pixel_attention': self.pa1 = self.pa3 = nn.Identity()
        if ablation == 'no_mamba': self.mamba_stack1 = nn.ModuleList(); self.mamba_stack3 = nn.ModuleList()
        if ablation == 'no_fgem':
            self.fgem1 = self.fgem3 = None
            self.gate1 = self.gate3 = None
        if ablation == 'no_bypass':
            self.bypass1 = self.bypass3 = None
            self.gate1 = self.gate3 = None
        if ablation in ('stream1', 'stream2'):
            removed = '3' if ablation == 'stream1' else '1'
            for name in ('pad','pre','pa','fgem','bypass','gate','rope','norm','mamba_stack'):
                setattr(self, name + ('_pca' if removed == '3' else '_full') if name == 'pad' else name + removed, None)
            if ablation == 'stream1': self.pca_project = None
        if 'no_fusion' in ablation.split('+'):
            self.trf = nn.Identity()
            self.cls_token = None

    def _stream(self, x, pad, pre, pa, fgem, bypass, gate, rope, mamba_stack, norm):
        x = pad(x.unsqueeze(1)).squeeze(1) if not isinstance(pad, nn.Identity) else x
        x = pa(pre(x))
        if fgem is None:
            t = bypass(x.flatten(2).transpose(1, 2))
        elif bypass is None:
            t = fgem(x)
        else:
            bp = bypass(x.flatten(2).transpose(1, 2))
            t = (1 - torch.sigmoid(gate)) * fgem(x) + torch.sigmoid(gate) * bp
        t = rope.rotate_queries_or_keys(t)
        for m in mamba_stack:
            t = m(t)
        return norm(t)

    def forward(self, x_full, cap=None):
        x_in = self.spectral_gate(x_full)
        B = x_full.shape[0]
        parts = [] if self.cls_token is None else [self.cls_token.expand(B, -1, -1)]
        if self.ablation != 'stream2':
            parts.append(self._stream(x_in, self.pad_full, self.pre1, self.pa1, self.fgem1, self.bypass1, self.gate1, self.rope1, self.mamba_stack1, self.norm1))
        if self.ablation != 'stream1':
            parts.append(self._stream(self.pca_project(x_in), self.pad_pca, self.pre3, self.pa3, self.fgem3, self.bypass3, self.gate3, self.rope3, self.mamba_stack3, self.norm3))
        if self.cap_dim > 0:                                       # one caption token at the end; [CLS] reads it by attention
            if cap is None or cap.dim() != 2 or cap.shape[1] != self.cap_dim:
                cap = torch.zeros(B, self.cap_dim, device=x_full.device, dtype=x_full.dtype)       # no caption available (e.g. full-scene map)
            parts.append(self.cap_proj(cap).unsqueeze(1) + self.cap_pos)
        tokens = self.trf(self.drop(torch.cat(parts, dim=1)))
        return self.mlp_head(tokens.mean(dim=1) if self.cls_token is None else tokens[:, 0, :])


# ============================================================================
# 7. training and evaluation
# ============================================================================
def make_loader(cfg, cube, xy, y, augment, shuffle, cap=None):
    return DataLoader(PatchDataset(cube, xy, y, cfg.patch_size, augment=augment, cap=cap), batch_size=cfg.batch_size, shuffle=shuffle, num_workers=0)


def make_optimizer(cfg, model):
    """AdamW; the PCA projection (conv + BatchNorm) gets no weight decay; frozen parameters (RoPE frequencies) are left out"""
    if args.uniform_wd:
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
    pca_params = [p for p in model.pca_project.parameters() if p.requires_grad] if model.pca_project is not None else []
    ids = {id(p) for p in pca_params}
    rest = [p for p in model.parameters() if id(p) not in ids and p.requires_grad]
    groups = [{'params': rest, 'weight_decay': cfg.weight_decay, 'lr': cfg.lr},
              {'params': pca_params, 'weight_decay': 0.0, 'lr': cfg.lr}]
    return torch.optim.AdamW(groups, lr=cfg.lr)


def _dihedral(x, k):
    r = k % 4
    if r:
        x = torch.rot90(x, r, (2, 3))
    if k >= 4:
        x = torch.flip(x, (3,))
    return x


@torch.no_grad()
def predict(model, cfg, cube, xy, y, device, K, cap=None):
    """(plain softmax probabilities, TTA softmax probabilities averaged over K dihedral views, 0-indexed labels)"""
    model.eval()
    ecfg = SimpleNamespace(**vars(cfg))
    ecfg.batch_size = max(1, args.eval_batch)
    loader = make_loader(ecfg, cube, xy, y, False, False, cap=cap)
    plain, total, Ys = [], [], []
    for h, cc, yy in loader:
        h, cc = h.to(device), cc.to(device)
        acc = None
        for k in range(K):
            hk = _dihedral(h, k) if K > 1 else h
            p = torch.softmax(model(hk, cc).float(), dim=1)
            if k == 0:
                plain.append(p.cpu())
            acc = p if acc is None else acc + p
        total.append((acc / K).cpu())
        Ys.append(yy)
    return torch.cat(plain).numpy(), torch.cat(total).numpy(), torch.cat(Ys).numpy()


def train_model(cfg, build, cube, tr_xy, tr_y, device, seed, tr_cap=None):
    set_seed(seed)
    on_gpu = device.type == 'cuda'
    if on_gpu:
        torch.cuda.init()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    model = build().to(device)
    loader = make_loader(cfg, cube, tr_xy, tr_y, cfg.augment, True, cap=tr_cap)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = make_optimizer(cfg, model)
    n_ep = cfg.epochs
    warm = min(cfg.warmup_epochs, max(1, n_ep // 10))

    def lr_at(ep):
        if ep < warm:
            return (ep + 1) / warm
        p = (ep - warm) / max(1, n_ep - warm)
        return 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_at)
    epoch_times = []
    t0 = time.perf_counter()
    for epoch in range(n_ep):
        t_ep = time.perf_counter()
        model.train()
        s_loss = s_n = s_ok = 0
        for h, cc, y in loader:
            h, cc, y = h.to(device), cc.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            if not cfg.no_mixup:
                alpha = torch.rand(h.shape[0], 1, 1, 1, device=h.device) * 0.2              # spectral mixup (simplified linear mixing)
                h = (1 - alpha) * h + alpha * h[torch.randperm(h.shape[0], device=h.device)]
            out = model(h, cc)
            loss = criterion(out, y)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            if cfg.clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.clip)
            optimizer.step()
            s_loss += loss.item() * y.size(0); s_n += y.size(0); s_ok += (out.argmax(1) == y).sum().item()
        scheduler.step()
        if on_gpu:
            torch.cuda.synchronize(device)
        epoch_times.append(time.perf_counter() - t_ep)
        if (epoch + 1) % 10 == 0 or epoch == n_ep - 1:
            print('  Epoch: {:03d} train_loss: {:.4f}, train_OA: {:.2f}'.format(epoch + 1, s_loss / s_n, 100 * s_ok / s_n), flush=True)
    info = dict(time_epoch=float(np.mean(epoch_times[1:] if len(epoch_times) > 1 else epoch_times)),
                vram_train_mb=torch.cuda.max_memory_allocated(device) / 2 ** 20 if on_gpu else float('nan'))
    return model, time.perf_counter() - t0, info


def output_metric(y_true, y_pred, n_classes):
    labels = np.arange(n_classes)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    with np.errstate(divide='ignore', invalid='ignore'):
        CA = np.where(cm.sum(1) > 0, cm.diagonal() / np.maximum(cm.sum(1), 1), np.nan)
    return dict(OA=accuracy_score(y_true, y_pred) * 100, AA=np.nanmean(CA) * 100, Kappa=cohen_kappa_score(y_true, y_pred),
                F1=f1_score(y_true, y_pred, average='weighted', labels=labels, zero_division=0) * 100,
                IoU=jaccard_score(y_true, y_pred, average='weighted', labels=labels, zero_division=0) * 100, CA=CA * 100)


def print_eval_index(name, class_names, seed, tta_k, ytr, ptr, yte, pte):
    """Evaluation Index table: precision, recall and F1 per class for the training and the testing set (+ macro and weighted averages)"""
    n_classes = len(class_names)
    labels = np.arange(n_classes)
    a = precision_recall_fscore_support(ytr, ptr, labels=labels, zero_division=0)[:3]
    b = precision_recall_fscore_support(yte, pte, labels=labels, zero_division=0)[:3]
    rows = [['{} {}'.format(c + 1, class_names[c])] + [round(100 * a[i][c], 2) for i in range(3)] + [round(100 * b[i][c], 2) for i in range(3)]
            for c in range(n_classes)]
    for nm, avg in (('Macro avg', 'macro'), ('Weighted avg', 'weighted')):
        x = precision_recall_fscore_support(ytr, ptr, labels=labels, average=avg, zero_division=0)[:3]
        y = precision_recall_fscore_support(yte, pte, labels=labels, average=avg, zero_division=0)[:3]
        rows.append([nm] + [round(100 * v, 2) for v in (*x, *y)])
    cols = pd.MultiIndex.from_tuples([('', 'Class'), ('Training set', 'Precision'), ('Training set', 'Recall'), ('Training set', 'F1'),
                                      ('Testing set', 'Precision'), ('Testing set', 'Recall'), ('Testing set', 'F1')])
    print('Evaluation Index [{}] (seed {}; test = TTA x{} + logit adjustment, train = plain argmax)'.format(name, seed, tta_k))
    print(pd.DataFrame(rows, columns=cols).to_string(index=False))
    print('weighted-F1 gap train - test: {:+.2f}'.format(rows[-1][3] - rows[-1][6]))


def count_params(model):
    return sum(p.numel() for p in model.parameters()), sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================================
# 8. self-test (no data needed)
# ============================================================================
def run_selftest():
    set_seed(0)
    make_mamba(80)                                                 # selects (and reports) the Mamba implementation before the table
    print('PCAFormer self-test: parameter counts (RoPE frequencies included, caption dimension 64) and one forward pass')
    print('{:<10s} {:<22s} {:>3s} {:>9s} {:>12s} {:>12s}  {}'.format('dataset', 'setting', 'B', 'tokens', 'parameters', 'reference', 'status'))
    all_ok = True
    for name, ds in DATASETS.items():
        C = len(ds['class_names'])
        for bands, cap in ((30, True), ('all', False)):
            B = 30 if bands == 30 else FULL_BANDS[name]
            comps = np.linalg.qr(np.random.randn(B, 30 if B != 30 else 15))[0].T.astype(np.float32)          # orthonormal rows, like PCA loadings
            model = PCAFormer(C, B, pca_init_components=comps, cap_dim=64 if cap else 0, fullband_pca_groups=ds['fullband_pca_groups'])
            total, trainable = count_params(model)
            dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')          # mamba_ssm needs the GPU
            model.to(dev).eval()
            with torch.no_grad():
                out = model(torch.rand(2, B, 9, 9, device=dev), torch.rand(2, 64, device=dev) if cap else None)
            assert out.shape == (2, C) and torch.isfinite(out).all()
            ref = EXPECTED_PARAMS.get((name, bands, cap))
            status = 'no reference' if ref is None else ('OK' if ref == total else 'MISMATCH')
            all_ok &= status != 'MISMATCH'
            print('{:<10s} {:<22s} {:>3d} {:>9d} {:>12,d} {:>12s}  {}'.format(
                name, '30 bands + caption' if cap else 'all bands, no caption', B, 1 + 81 + 81 + (1 if cap else 0), total,
                '{:,d}'.format(ref) if ref else '-', status))
    print('RoPE frozen parameters: {} (2 streams x 20 frequencies, requires_grad = False; included in the totals above)'.format(
        sum(p.numel() for n, p in model.named_parameters() if 'rope' in n)))
    # legacy build (--legacy_hanchuan): the same network without RoPE
    for (name, bands, cap), ref in LEGACY_PARAMS.items():
        ds = DATASETS[name]
        B = FULL_BANDS[name]
        comps = np.linalg.qr(np.random.randn(B, 30))[0].T.astype(np.float32)
        model = PCAFormer(len(ds['class_names']), B, pca_init_components=comps, cap_dim=0, fullband_pca_groups=ds['fullband_pca_groups'], rope=False)
        total, _ = count_params(model)
        dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        model.to(dev).eval()
        with torch.no_grad():
            out = model(torch.rand(2, B, 9, 9, device=dev), None)
        assert out.shape == (2, len(ds['class_names'])) and torch.isfinite(out).all()
        status = 'OK' if ref == total else 'MISMATCH'
        all_ok &= status == 'OK'
        print('legacy build (--legacy_hanchuan, no RoPE): {} all bands, no caption: {:,d} parameters, reference {:,d}  {}'.format(name, total, ref, status))
    print('self-test', 'passed' if all_ok else 'FAILED')
    return 0 if all_ok else 1


# ============================================================================
# 9. main
# ============================================================================
def summarize_runs(rows, class_names, with_caption):
    metrics = ['OA', 'AA', 'Kappa', 'F1', 'IoU', 'OA_tta_adj', 'AA_tta_adj', 'Kappa_tta_adj', 'train_OA'] + (['OA_shuf'] if with_caption else [])
    print('\n' + '=' * 100)
    print('SUMMARY over {} seed(s): mean +- std (ddof = 1) | OA, AA, F1, IoU, train_OA in %'.format(len(rows)))
    print('=' * 100)
    print('{:<16s} {:>10s} {:>8s} {:>9s} {:>9s}'.format('metric', 'mean', 'std', 'min', 'max'))
    for m in metrics:
        v = np.array([r[m] for r in rows], dtype=float)
        sd = np.nanstd(v, ddof=1) if np.sum(~np.isnan(v)) > 1 else float('nan')
        print('{:<16s} {:>10.4f} {:>8.4f} {:>9.4f} {:>9.4f}'.format(m, np.nanmean(v), sd, np.nanmin(v), np.nanmax(v)))
    ca = np.array([r['CA'] for r in rows], dtype=float)
    print('\nper-class test accuracy (raw), mean +- std over seeds:')
    for c, n in enumerate(class_names):
        sd = np.nanstd(ca[:, c], ddof=1) if len(rows) > 1 else float('nan')
        print('  {:>2d} {:<24s} {:>7.2f} +- {:.2f}'.format(c + 1, n, np.nanmean(ca[:, c]), sd))


def main():
    if args.selftest:
        sys.exit(run_selftest())
    if not args.split_only and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for benchmark training; use reproduce.py --preflight for CPU split verification')
    if args.caption is not False or args.legacy_hanchuan or args.no_rope:
        parser.error('This release is image-only with active RoPE')
    if not args.dataset:
        parser.error('--dataset is required (ksc, hanchuan or salinas), or use --selftest')
    ds = DATASETS[args.dataset]
    names = ds['class_names']
    C = len(names)
    pd_ = PROTOCOL_DEFAULTS[args.protocol]
    split_mode = args.split_mode or pd_['split_mode']
    nb_target = _bands_arg(args.bands if args.bands is not None else pd_['bands'])
    use_caption = pd_['caption'] if args.caption is None else args.caption
    train_per_class = args.train_per_class or ds['train_per_class']
    split_opt = SimpleNamespace(tile=args.tile or ds['tile'], gap=args.gap, tile_assign=args.tile_assign, train_tile_frac=args.train_tile_frac,
                                min_test_per_class=args.min_test_per_class, split_tries=args.split_tries)
    cfg = SimpleNamespace(num_classes=C, patch_size=args.patch_size, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                          warmup_epochs=args.warmup, weight_decay=args.weight_decay, label_smoothing=args.label_smoothing, clip=args.clip, no_mixup=args.no_mixup,
                          augment=True, logit_tau=0.0, tta_k=args.tta, cap_dim=args.cap_dim,
                          device='cuda:0' if torch.cuda.is_available() else 'cpu')
    device = torch.device(cfg.device)
    if args.seed_start is not None or args.seed_end is not None:
        s0 = args.seed_start if args.seed_start is not None else args.seed
        seeds = list(range(s0, (args.seed_end if args.seed_end is not None else s0) + 1))
    else:
        seeds = [args.seed]
    tag = '{}_{}'.format(args.dataset, args.protocol if (args.split_mode is None and args.bands is None and args.caption is None) else
                         '{}_{}_{}'.format(split_mode, nb_target or 'all', 'cap' if use_caption else 'nocap'))
    log_file = args.log_file or os.path.join('pcaformer_results', tag + '.txt')
    if os.path.dirname(log_file):
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
    model_name = 'pcaformer' + ('_cap' if use_caption else '')

    def log_line(line):
        print(line, flush=True)
        try:
            with open(log_file, 'a') as f:
                f.write(line + '\n')
        except Exception:
            pass

    print('=' * 100)
    print('PCAFormer | {} | split {} | {} bands | caption {} | seeds {} | device {} | torch {}'.format(
        ds['title'], split_mode, nb_target or 'all', 'ON (caption-assisted upper bound)' if use_caption else 'off (HSI only)', seeds, cfg.device, torch.__version__))
    print('train_per_class<={} (capped at n/2) | epochs {} batch {} lr {} warm-up {} wd {} clip {} label smoothing {} | patch {} | TTA x{}'.format(
        train_per_class, cfg.epochs, cfg.batch_size, cfg.lr, cfg.warmup_epochs, cfg.weight_decay, cfg.clip, cfg.label_smoothing, cfg.patch_size, cfg.tta_k))
    print('RoPE {} | spectral mixup {} | gradient clipping {}'.format('OFF' if args.no_rope else 'on', 'OFF' if args.no_mixup else 'on', cfg.clip if cfg.clip > 0 else 'OFF'))
    if args.legacy_hanchuan:
        print('LEGACY HANCHUAN BUILD (--legacy_hanchuan): the recipe of the run behind the HanChuan supplement row of the submitted paper; '
              'it differs from the recipe of the other rows (see README, Reproducibility note)')
        if args.dataset != 'hanchuan' or args.protocol != 'supplement':
            print('WARNING: --legacy_hanchuan was made for --dataset hanchuan --protocol supplement')
    print('ablation:', args.ablation, '| uniform weight decay:', args.uniform_wd)
    print('log file:', os.path.abspath(log_file))
    print('=' * 100)

    # ---- data
    data_dir = resolve_data_dir(ds, args.data_dir)
    hsi_name, gt_name = _find_name(data_dir, ds['hsi_files']), _find_name(data_dir, ds['gt_files'])
    raw = load_array(str(Path(data_dir) / hsi_name), ds['hsi_keys'], 3).astype(np.float32)
    gt = load_array(str(Path(data_dir) / gt_name), ds['gt_keys'], 2).astype(np.int16)
    if raw.shape[1:] == gt.shape:                                  # bands-first cube (bands, H, W)
        raw = np.ascontiguousarray(raw.transpose(1, 2, 0))
        print('  cube was stored bands-first; transposed to (H, W, bands)')
    assert raw.shape[:2] == gt.shape, 'raster sizes disagree'
    assert 0 <= gt.min() and gt.max() <= C, 'the ground truth has labels outside 0..{}'.format(C)
    n_all = raw.shape[2]
    if nb_target and nb_target != n_all:
        sel = np.linspace(0, n_all - 1, nb_target).round().astype(int)
        assert len(set(sel.tolist())) == nb_target
        print('{}-BAND INPUT: cube cut from {} to {} evenly spaced bands, indices {}'.format(nb_target, n_all, nb_target, sel.tolist()))
        raw = np.ascontiguousarray(raw[:, :, sel])
    if n_all != FULL_BANDS[args.dataset]:
        raise RuntimeError('Unexpected original spectral band count')
    n_bands = raw.shape[2]
    print('data dir: {} | HSI {} | GT {} | labelled {:,}'.format(data_dir, raw.shape, gt.shape, int((gt > 0).sum())))
    for c in range(C):
        n = int((gt == c + 1).sum())
        if n != ds['ref_counts'][c]:
            print('WARNING: class {} ({}) has {} labelled pixels, the published count is {}'.format(c + 1, names[c], n, ds['ref_counts'][c]))
    sweep_groups = (n_bands != 30 and nb_target not in (0, FULL_BANDS[args.dataset]))          # explicit --bands B != 30: sweep convention G = 6 / 3
    g_full = args.g_full or (6 if sweep_groups else None)
    g_pca = args.g_pca or (3 if sweep_groups else None)
    pca_k = args.pca_k or (15 if n_bands == 30 else 30)
    cap_grid = None
    if use_caption:
        cap_grid = build_caption_grid(resolve_caption_csv(ds, data_dir, args.caption_csv), gt, ds)

    results = []
    for seed in seeds:
        set_seed(seed)
        print('\n' + '=' * 100 + '\n========== SEED {} / {} ==========\n'.format(seed, seeds[-1]) + '=' * 100)
        try:
            with open(log_file, 'a') as f:
                if seed == seeds[0]:
                    f.write('# {} seeds {} split {} bands {} caption {} tile {} gap {} at {}\n'.format(
                        ds['title'], seeds, split_mode, nb_target or 'all', use_caption, split_opt.tile, split_opt.gap, time.strftime('%Y-%m-%d %H:%M:%S')))
        except Exception:
            pass
        if split_mode == 'disjoint':
            tr_xy, tr_y, te_xy, te_y, info = make_split_disjoint(gt, C, names, train_per_class, cfg.patch_size, seed, split_opt)
        else:
            tr_xy, tr_y, te_xy, te_y, info = make_split_random(gt, C, train_per_class, seed)
        check_split(tr_xy, te_xy)
        tr_counts = np.bincount(tr_y, minlength=C + 1)[1:]
        te_counts = np.bincount(te_y, minlength=C + 1)[1:]
        print('split_mode={} | seed {}: train {:,} | test {:,}'.format(split_mode, seed, len(tr_y), len(te_y)))
        ov = split_overlap_report(tr_xy, te_xy, cfg.patch_size)
        if split_mode == 'disjoint':
            assert ov == 0, 'the disjoint split still has overlapping patches'
            print('disjoint split: tile {0}x{0} px, gap {1} px, {2} of {3} tiles are train tiles (tile assignment accepted at try {4})'.format(
                info['tile'], info['gap'], info['n_train_tiles'], info['n_tiles'], info['attempt']))
            print('per-class labelled      : {}'.format(info['labelled'].tolist()))
            print('per-class train target  : {}'.format(info['tgt'].tolist()))
            print('per-class in train tiles: {}'.format(info['avail_tr'].tolist()))
            print('per-class safe train candidates (distance > gap to every test pixel): {}'.format(info['n_safe'].tolist()))
            print('per-class in test tiles : {}'.format(info['avail_te'].tolist()))
            print('per-class test after gap: {}  (lost to the gap: {})'.format(info['n_te'].tolist(), (info['avail_te'] - info['n_te']).tolist()))
        print('per-class train: {}'.format(tr_counts.tolist()))
        print('per-class test : {}'.format(te_counts.tolist()))
        import hashlib
        def split_hash(x):
            x = np.asarray(x, dtype='<i8'); x = x[np.lexsort((x[:,1],x[:,0]))]
            return hashlib.sha256(x.tobytes()).hexdigest()
        log_line('SPLIT_HASH seed={} train={} test={} n_train={} n_test={}'.format(seed, split_hash(tr_xy), split_hash(te_xy), len(tr_xy), len(te_xy)))
        import json
        archive = json.loads((Path(__file__).resolve().parent.parent / 'reference' / 'split_hashes.json').read_text())
        key = ('disjoint' if split_mode == 'disjoint' else 'random30' if n_bands == 30 else 'randomfull') + '/' + args.dataset + '/' + str(seed)
        if [split_hash(tr_xy), split_hash(te_xy)] != archive[key]:
            raise RuntimeError('Historical split mismatch: ' + key)
        if args.split_only:
            print('\nsplit-only run finished (no training)')
            return

        LOGIT_ADJ = cfg.logit_tau * (np.log(te_counts / te_counts.sum() + 1e-12) - np.log(tr_counts / tr_counts.sum() + 1e-12))
        cube = build_cube(raw, tr_xy, cfg.patch_size)
        tr_cap = te_cap = te_cap_shuf = None
        cap_dim = 0
        if use_caption:
            tr_txt = cap_grid[tr_xy[:, 0], tr_xy[:, 1]].tolist()
            te_txt = cap_grid[te_xy[:, 0], te_xy[:, 1]].tolist()
            enc = CaptionEncoder(cfg.cap_dim).fit(tr_txt)
            tr_cap, te_cap = enc.transform(tr_txt), enc.transform(te_txt)
            te_cap_shuf = te_cap[np.random.RandomState(10_000 + seed).permutation(len(te_cap))]      # control: captions swapped between test pixels
            cap_dim = enc.out_dim
            print('caption vectors: {} dims (TF-IDF -> SVD fitted on {:,} train captions)'.format(cap_dim, len(tr_txt)))

        def build():
            comps, _ = get_pca_components(raw, tr_xy, 15 if n_bands == 30 and not args.pca_k else pca_k)
            return PCAFormer(C, n_bands, pca_init_components=None if args.ablation == "random_pca" else comps, cap_dim=cap_dim, fullband_pca_groups=ds['fullband_pca_groups'],
                             pca_k=args.pca_k, g_full=g_full, g_pca=g_pca, rope=not args.no_rope, ablation=args.ablation)

        print('\n' + '=' * 100 + '\nMODEL {} ({}, {}) | seed {}\n'.format(model_name, ds['title'], 'CAPTION-ASSISTED' if use_caption else 'HSI only', seed) + '=' * 100)
        ckpt = None
        if args.ckpt_dir:
            os.makedirs(args.ckpt_dir, exist_ok=True)
            stag = '{}_b{}_{}{}{}'.format(split_mode, nb_target or 'all', 'cap' if use_caption else 'nocap', '_legacy' if args.legacy_hanchuan else ('_norope' if args.no_rope else '') + ('_nomix' if args.no_mixup else ''),
                                        '_k{}_gf{}_gp{}'.format(args.pca_k, args.g_full, args.g_pca) if (args.pca_k or args.g_full or args.g_pca) else '')
            if split_mode == 'disjoint':
                stag += '_t{}_g{}_f{}'.format(split_opt.tile, split_opt.gap if split_opt.gap is not None else cfg.patch_size - 1, split_opt.train_tile_frac)
            stag += '_{}_lr{}_warm{}_clip{}_wd{}_uniform{}_train{}_batch{}_patch{}_smooth{}_mamba{}'.format(args.ablation, cfg.lr, cfg.warmup_epochs, cfg.clip, cfg.weight_decay, args.uniform_wd, train_per_class, cfg.batch_size, cfg.patch_size, cfg.label_smoothing, args.mamba_impl)
            ckpt = os.path.join(args.ckpt_dir, 'seed{}_{}_{}_ep{}.pt'.format(seed, args.dataset, stag, cfg.epochs))
        model = None
        if ckpt and os.path.exists(ckpt):
            try:
                blob = torch.load(ckpt, map_location='cpu', weights_only=True)
                set_seed(seed)
                model = build()
                model.load_state_dict(blob['state'])
                model.to(device)
                runtime, tinfo = float(blob['runtime']), dict(blob['tinfo'])
                print('>>> Loaded the trained network from {} (training time {:.1f} s is the ORIGINAL training time) - training skipped.'.format(ckpt, runtime))
            except Exception as e:
                print('checkpoint {} not usable ({}: {}); retraining.'.format(ckpt, type(e).__name__, e))
                model = None
        if model is None:
            model, runtime, tinfo = train_model(cfg, build, cube, tr_xy, tr_y, device, seed, tr_cap=tr_cap)
            if ckpt:
                torch.save({'state': model.state_dict(), 'runtime': runtime, 'tinfo': tinfo}, ckpt + '.tmp')
                os.replace(ckpt + '.tmp', ckpt)
                print('>>> Saved the trained network to', ckpt)
        total_params, trainable = count_params(model)
        print('Total parameters: {:,} | Trainable: {:,} (the {:,} frozen ones are the RoPE frequencies)'.format(total_params, trainable, total_params - trainable))
        print('>>> Training finished! Total running time: {:.2f} s | avg per epoch (epochs 2..n): {:.2f} s | peak GPU memory in training: {:.1f} MB'.format(
            runtime, tinfo['time_epoch'], tinfo['vram_train_mb']))

        plain, tta, y0 = predict(model, cfg, cube, te_xy, te_y, device, cfg.tta_k, cap=te_cap)
        ptr, _, ytr0 = predict(model, cfg, cube, tr_xy, tr_y, device, 1, cap=tr_cap)
        oa_shuf = aa_shuf = float('nan')
        if use_caption:                                            # control: same network, captions shuffled across the test pixels
            plain_s, _, _ = predict(model, cfg, cube, te_xy, te_y, device, 1, cap=te_cap_shuf)
            sh = output_metric(y0, plain_s.argmax(1), C)
            oa_shuf, aa_shuf = sh['OA'], sh['AA']
        raw_m = output_metric(y0, plain.argmax(1), C)
        adj_pred = (np.log(tta + 1e-12) + LOGIT_ADJ[None, :]).argmax(1)
        adj_m = output_metric(y0, adj_pred, C)
        train_oa = 100 * float((ptr.argmax(1) == ytr0).mean())

        print('=================================== Results ===================================')
        print('[raw, final epoch, no TTA]   OA: {:.2f} | AA: {:.2f} | Kappa: {:.4f} | F1: {:.2f} | IoU: {:.2f}   <- headline numbers'.format(
            raw_m['OA'], raw_m['AA'], raw_m['Kappa'], raw_m['F1'], raw_m['IoU']))
        print('[TTA x{} + logit adjustment]  OA: {:.2f} | AA: {:.2f} | Kappa: {:.4f}   (the adjustment uses the test class frequencies)'.format(
            cfg.tta_k, adj_m['OA'], adj_m['AA'], adj_m['Kappa']))
        if use_caption:
            print('[control: test captions SHUFFLED across pixels]  OA: {:.2f} | AA: {:.2f}   (drop vs raw OA: {:+.2f})'.format(oa_shuf, aa_shuf, oa_shuf - raw_m['OA']))
        print('train_OA: {:.2f}'.format(train_oa))
        print('CA (raw): ', np.round(raw_m['CA'], 2))
        print_eval_index(model_name, names, seed, cfg.tta_k, ytr0, ptr.argmax(1), y0, adj_pred)
        cm = confusion_matrix(y0, plain.argmax(1), labels=np.arange(C))
        if args.confmat:
            print('Test confusion matrix (raw; rows = true, cols = predicted; classes numbered 1-{})'.format(C))
            print(pd.DataFrame(cm, index=['{} {}'.format(i + 1, n) for i, n in enumerate(names)], columns=['C{}'.format(i + 1) for i in range(C)]).to_string())
        log_line('CONFMAT seed={} model={} cm={}'.format(seed, model_name, ','.join(str(int(v)) for v in cm.ravel())))
        log_line('RESULT seed={} model={} split_seed={} OA={:.4f} AA={:.4f} Kappa={:.6f} F1={:.4f} IoU={:.4f} OA_tta_adj={:.4f} AA_tta_adj={:.4f} '
                 'Kappa_tta_adj={:.6f} train_OA={:.4f} time={:.1f} params={} OA_shuf={:.4f} AA_shuf={:.4f} time_epoch={:.4f} infer_s=nan '
                 'throughput=nan vram_train_mb={:.1f} vram_infer_mb=nan best_epoch=nan val_OA=nan pca_version=-'.format(
                     seed, model_name, seed, raw_m['OA'], raw_m['AA'], raw_m['Kappa'], raw_m['F1'], raw_m['IoU'], adj_m['OA'], adj_m['AA'],
                     adj_m['Kappa'], train_oa, runtime, total_params, oa_shuf, aa_shuf, tinfo['time_epoch'], tinfo['vram_train_mb']))
        results.append(dict(seed=seed, OA=raw_m['OA'], AA=raw_m['AA'], Kappa=raw_m['Kappa'], F1=raw_m['F1'], IoU=raw_m['IoU'],
                            OA_tta_adj=adj_m['OA'], AA_tta_adj=adj_m['AA'], Kappa_tta_adj=adj_m['Kappa'], train_OA=train_oa,
                            OA_shuf=oa_shuf, AA_shuf=aa_shuf, params=total_params, time=runtime, CA=raw_m['CA']))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print('\nseed {} finished'.format(seed))

    csv_path = os.path.splitext(log_file)[0] + '.csv'
    try:
        pd.DataFrame([{k: v for k, v in r.items() if k != 'CA'} for r in results]).to_csv(csv_path, index=False)
        print('\nper-seed metrics written to', os.path.abspath(csv_path))
    except Exception as e:
        print('could not write the csv:', e)
    summarize_runs(results, names, use_caption)
    print('\nAll seeds finished: {}'.format(seeds))


if __name__ == '__main__':
    main()
