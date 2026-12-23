# GH3–GH4 local checks

- Python syntax compilation: passed.
- Launcher unit tests: 4 passed (matrix, commands, split/source manifest, synthetic result validation including rejection).
- Dry-run enumeration: 540 unique training jobs; 270 unique CPU preflight jobs by design.
- Missing dataset input: fail-fast verified.
- Recovered split generator comparison: 18 exact ordered-array comparisons passed on a synthetic fixture against the random and disjoint functions of the three recovered full-band scene runners (3 scenes × 3 seeds × 2 protocols).
- Random30 / randomfull reference coordinate hashes agree for all 90 corresponding seeds.
- Archive contains no comparator model implementation or original combined runners.
- Not run locally: full-scene data loading, actual dataset split generation, dependency install, PyTorch model forward/backward, GPU training, numerical reproduction. The workspace lacks the datasets and PyTorch.
- Historical training linkage limitations remain; see README.


## GH5 target-machine execution and GH6 result comparison

User-provided target-machine summaries dated 2026-12-23 document all 18 combinations of two variants, three datasets and three protocols at seed 1. The completed-group inventory covers 140 unique successful runs by the launcher's aggregation: four complete 30-seed groups (KSC and HanChuan, both variants, 30-band random), seven Salinas Full random30 runs and one run in each of the other 13 groups. These are not 540 newly completed runs.

Files:
- `verification/seed1_metrics.csv`: the user's 18 selected records.
- `verification/completed_groups.csv`: the user's aggregate results; incomplete groups are explicitly flagged.
- `verification/seed1_oa_comparison.csv`: same-seed OA comparison, 12 available historical references and six unavailable Full-band Lite references. No substitution of 30-seed averages for seed-1 references.
- `verification/complete_group_comparison.csv`: matched 30-seed group mean OA, AA and Kappa (all on percent scale for this comparison).
- `reference/fullband_full_archived_oa.csv`: recovered historical Full-only OA and split hashes from MR_B2B. Its six 30-seed means agree with the manuscript's rounded Full entries.

All 18 selected configurations were reported complete by the launcher. The uploaded CSVs do not contain the per-run logs or checkpoint bytes, so their individual split hashes were not independently rechecked from this upload. The launcher itself validates the archived split hashes and confusion-matrix counts before marking runs complete.

The four completed 30-seed groups have maximum absolute mean OA difference 0.004773 pp, maximum mean AA difference 0.004357 pp and maximum mean Kappa difference 0.005530 pp (Kappa scaled by 100). For the 12 available same-seed OA comparisons, 11 differ by at most 0.2763 pp. The largest difference is KSC disjoint Full, archived 80.0616% versus rerun 77.9049% (−2.1567 pp). Its cause was not established. The six full-band Lite historical seed-1 OA values were not available in the recovered archives reviewed here. No exact numerical equivalence, complete reproduction of the manuscript's benchmark tables, or independent fresh-install guarantee is claimed.

This is an executable research-code release, not a bitwise replay of the original training processes. The manuscript results are retained unchanged. Original historical linkage limitations remain. No new experiments were run during GH6.
