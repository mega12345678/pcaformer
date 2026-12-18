# PCAFormer

**Dual-Stream Spectral Representation Learning with a PCA-Initialized Projection for Hyperspectral Image Classification**

Mega Saputra, Ying-Nong Chen, Ilham Jamaluddin, and Hsuan Ren.

**Private repository starter — manuscript under preparation for Remote Sensing.** Planned URL: https://github.com/mega12345678/pcaformer. This is an evidence and documentation release candidate, not yet a complete executable model distribution. No acceptance, publication or public availability is claimed.

## What is included

- Original experimental records A–H (path/hardware identifiers redacted as needed), statistical CSV tables, model configuration/provenance records, and the 81 final 280 W inference measurements.
- Two portable synthetic caption generators for HanChuan and Salinas, with phrase banks and exact regeneration audit (seed 0).
- Experiment command index, source inventory with original and redacted hashes, dataset acquisition instructions, observed environment, and an independent CPU-only result audit.
- Historical run orchestration and summary scripts; these do not include the core model implementation.

## What is not included

Mixed model code (including PCAFormer, comparison implementations, FAHM-derived FGEM/RoPE, and source-bound generated launchers), raw HSI data, input caption CSVs, split NPZs, pixel-caption mappings, trained checkpoints and the nonportable original environment export are intentionally withheld pending permissions/availability. Do not infer that `run_r2.py` is a runnable standalone training implementation. Exact private originals remain with the authors. The authors should provide approved resources on request subject to third-party terms. The separately delivered local-only bundle must not be added to GitHub before clearance.

## Verify the evidence (no GPU, raw HSI or model weights required)

```bash
sha256sum -c SHA256SUMS.txt
python tools/audit_results.py
```

`tools/audit_results.py` checks every main A–H log for unique seeds 1–30, the archived caption-only and final timing counts, and writes no files. Counts include reused reference runs. Earlier partial KSC ablations are retained separately from the main Salinas C analysis; the eight missing frozen-PCA seeds are not filled or used in the main analysis. `analysis_tables/` contains prior statistical exports, with `Reviewer4_MatchedPower_*` the final inference evidence; previous timing files are historical only.

## Main protocol

Full available bands (176 KSC, 274 WHU-Hi-HanChuan, 204 Salinas); 9×9 patches; spatially disjoint train/test samples, 30 matched seeds; no text at test time. See [experimental protocols](docs/EXPERIMENT_PROTOCOLS.md) and [environment](docs/ENVIRONMENT.md). Earlier random-split results are secondary and can have train/test patch overlap.

## Caption diagnostics

KSC captions originate from [HyperCap](https://github.com/arya-domain/HyperCap) ([paper](https://arxiv.org/abs/2505.12217)). HanChuan and Salinas use Claude-assisted, HyperCap-inspired template generators, not a trained image captioner. Descriptions are conditioned on ground-truth classes, including at test time, and are diagnostic only. The main evaluation is image-only. See [caption provenance](docs/CAPTION_PROVENANCE.md).

With Python and NumPy installed, recreate the synthetic captions locally (outputs ignored by Git):

```bash
python caption_generation/make_hanchuan_captions.py --seed 0 --out hanchuan.csv
python caption_generation/make_salinas_captions.py --seed 0 --out salinas.csv
sha256sum hanchuan.csv salinas.csv
```

Compare against the original CSV hashes in `caption_generation/CAPTION_REPRODUCTION_AUDIT.json`. Do not publish the generated CSVs before confirming applicable rights. KSC must be acquired from its original source, subject to terms.

## Training and inference reconstruction

See `docs/command_index.json` for historical relative-path command templates. The full training code and exact split inputs are not part of this starter. Do not run archived commands directly over evidence files. In a separate local working copy, restore approved exact source, datasets and split inputs and follow the archived flags. The original FAHM commit and file hashes are recorded in `FAHM_SOURCE.json`; upstream acquisition does not grant permission to redistribute derived code. Final inference replay additionally requires the seed-1 checkpoint binaries (not present in the archived package). Do not describe retrained checkpoints as identical to originals.

## License and access

The MIT License provided in the LICENSE file applies only to original PCAFormer software components for which the authors or their institutions hold the necessary licensing rights.

Third-party software components remain subject to their respective original licenses and copyright notices. The MIT License does not supersede or replace any applicable third-party licensing terms.

Components requiring additional redistribution permission will be released only after the necessary permissions have been obtained. Third-party datasets and captioning resources remain subject to their respective usage and redistribution policies.

See [third-party review](docs/THIRD_PARTY_REVIEW.md) and [release checklist](docs/RELEASE_CHECKLIST.md) for further information.

The repository is intended to remain private during manuscript review. The approved source code and associated reproducibility resources will be made publicly available upon publication, subject to applicable third-party licensing and data redistribution requirements.
