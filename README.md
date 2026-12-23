# PCAFormer

Research code for **PCAFormer: Complementary Compact and Unreduced Spectral–Spatial Representations for Efficient Hyperspectral Land-Cover Classification**.

This release contains only the proposed PCAFormer-Full and PCAFormer-Lite (image-only). It excludes comparator networks, caption experiments, ablation experiments, checkpoints, raw data, and unrelated profiling experiments. The Mamba dependency is a component of PCAFormer, not a benchmark comparator.

## Scope

| Table | Protocol | Datasets |
|---|---|---|
| 5 | 30 equally spaced bands, random split | KSC, WHU-Hi-HanChuan, Salinas |
| 6 | All bands, random split | KSC, WHU-Hi-HanChuan, Salinas |
| 7 | All bands, buffered spatially disjoint within-scene split | KSC, WHU-Hi-HanChuan, Salinas |

Tables 5–7 refer to protocol labels; Full is the proposed method's row in those tables. Lite is evaluated on the same protocols and its comparison appears in Table 8. No attempt is made to regenerate the comparator rows. By default each variant is run for seeds 1–30 for each scene and protocol (540 total). Training: 200 epochs, batch 64, 9×9 patches, one test view, AdamW with lr/weight decay 5e-4, 5 warm-up epochs, label smoothing 0.1, no mixup, no clipping, no validation, final epoch. PCA is initialized using train pixels only. Lite removes the spectral gate and fusion transformer/CLS readout (mean pooling instead); stream-internal bypass mixing remains.

## Environment

Linux/WSL, Python 3.12, NVIDIA GPU recommended (the archived environment used RTX 3090 and PyTorch 2.5.1 CUDA 12.1). Use an existing compatible environment if you have one. For a new environment, the archived dependency specifications are in `requirements.txt`. Example setup (bash or fish):

```sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python check_environment.py
```

The wheel URLs and hashes were recovered from the archival dependency file, but not all transitive versions were pinned and a fresh installation has not been tested. The GPU smoke test verifies model shape, 30-band parameter counts, and finite forward/backward values; it does not train on datasets. Training uses the historical backend defaults; the paper's TF32-off profiling protocol is not reproduced here.

## Data

Obtain the original hyperspectral scenes from their original sources (KSC and Salinas: UPV/EHU hyperspectral remote sensing scenes; HanChuan: WHU-Hi dataset). Copy the same MATLAB files used in the study into this layout. No captions or separate PCA preprocessing are needed.

```text
data/
  ksc/
    KSC_data.mat
    KSC_gt.mat
  whuhi/WHU-Hi-HanChuan/
    WHU_Hi_HanChuan.mat
    WHU_Hi_HanChuan_gt.mat
  salinas/
    salinas_corrected.mat
    salinas_gt.mat
```

The dataset file bytes must match `reference/data_hashes.json`; the launcher stops if they differ. This deliberately does not accept differently packaged copies as verified historical inputs. Use `--data-root /path/to/data` to point to an existing data directory (not its parent). The split SHA-256 values for all 270 scene/protocol/seed combinations are in `reference/split_hashes.json`. The training worker checks the actual coordinate hashes before fitting the model. Random splits may overlap in patch footprints; disjoint splits are within-scene, not independent geographic transfer.

## Run

From the directory containing `reproduce.py`:

```sh
python reproduce.py --table all --dataset all --model all --plan
python reproduce.py --table all --dataset all --preflight
```

The first command lists work without dependencies or datasets. The second performs CPU split-only verification (270 jobs, no fitting; disjoint split generation can take time). Then perform a single real seed check:

```sh
python reproduce.py --table 5 --dataset ksc --model full --seed-start 1 --seed-end 1
```

Full runs for the three benchmark tables:

```sh
python reproduce.py --table all --dataset all --model full
```

Lite on the same three protocols:

```sh
python reproduce.py --table all --dataset all --model lite
```

Both sequentially, unattended:

```sh
python reproduce.py --table all --dataset all --model all
```

Each seed writes its command, console log, metrics, confusion matrix, and trained checkpoint beneath `results/training/tableN/scene/variant/seedNN/`. A successful validated run is marked completed. Repeating a command skips verified completed runs; interrupted seeds restart, and their old files are renamed with an incomplete suffix. A failed seed stops execution. Total seed time and approximate ETA are shown (the estimate assumes the remaining seeds have similar durations). A file lock prevents duplicate launches in the same mode/output path. Do not launch multiple concurrent training commands against the same GPU.

```sh
python summarize.py
```

The summary contains actual seed coverage, means and sample standard deviations. Kappa in fresh results is a coefficient, not percent. Partial groups are labeled incomplete. The archived `reference/paper_oa.csv` is a reference, not newly computed data. `reference/random30_archived_metrics.json` retains the recovered random30 per-seed metrics; its Kappa columns use percent.

## Reproduction status

The released source is a small adaptation of the recovered standalone historical PCAFormer implementation, with the recorded combined Lite conditions, dataset/split verification, and the unified launcher. Original and new source digests are in `reference/source_provenance.json`. The numerical results in the paper were not recomputed for this release.

Historically, a separate 90-run Lite random30 checkpoint replay was reported; that is not a verification of this new package. The full-band historical benchmark used scene-specific multi-model runners. Those runners are deliberately not included; their selected split algorithm and recipe are represented by the standalone code, rather than claiming exact original process identity. Target-machine execution was subsequently reported successful for all 18 seed-1 configurations, with 140 completed runs in total. Four complete 30-seed groups (KSC/HanChuan, random30, both variants) matched historical mean OA within 0.005 pp. One notable seed-level difference remains (KSC disjoint Full, −2.1567 pp); six full-band Lite seed-1 historical values were unavailable. See [VERIFICATION.md](VERIFICATION.md) and the CSVs in `verification/`. Exact numerical replication of all configurations and fresh-install validation remain unestablished. The package supports rerunning the proposed-model rows; it does not promise identical scores. Runtime may differ because the standalone loop does not reproduce every benchmark runner's monitoring step.

No license has been assigned by this packaging step. Authors should choose the release license before public distribution.
