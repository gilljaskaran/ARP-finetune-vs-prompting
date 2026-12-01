# Phase 2b summary: tuned fine-tuning, 3 seeds (finished Dec 1, 2026)

Learning rates were chosen on validation Macro-F1 only (`lr_sweep.csv`, `../notes/best_lr.json`).
Each final configuration was trained on the full training set with seeds 42, 13 and 7.

## Test accuracy and Macro-F1 (%, full test set, mean ± SD)

| Dataset | DistilBERT acc. | DistilBERT Macro-F1 | RoBERTa acc. | RoBERTa Macro-F1 |
| --- | --- | --- | --- | --- |
| Banking77 | 92.41 ± 0.24 | 92.41 ± 0.27 | 92.99 ± 0.54 | 92.98 ± 0.54 |
| AG News | 94.70 ± 0.36 | 94.71 ± 0.36 | 95.13 ± 0.03 | 95.13 ± 0.03 |
| IMDB | 93.04 ± 0.03 | 93.04 ± 0.03 | 95.50 ± 0.16 | 95.50 ± 0.16 |

## Inference cost (GPU-seconds per 1,000 predictions, 2,000-example subset, T4)

| Dataset | DistilBERT batch 64 | DistilBERT batch 1 | RoBERTa batch 64 | RoBERTa batch 1 |
| --- | --- | --- | --- | --- |
| Banking77 | 0.34 | 9.3 | 0.61 | 18.7 |
| AG News | 0.87 | 9.0 | 1.54 | 16.5 |
| IMDB | 4.72 | 9.8 | 9.01 | 18.0 |

## Notes

- The training times of the RoBERTa seed 7 runs are inflated: Google Drive filled up during those runs,
  which caused two runtime crashes and a restart from a checkpoint. Their accuracy is unaffected, but the
  cost analysis uses the seed 42 and 13 training times.
- `results.csv` holds every logged row up to the crash (15 of 18 runs). The last 3 runs (RoBERTa seed 7)
  were logged to a local copy after the crash and are included in `02b_tuned_18runs.csv`, which has all 18 runs.
