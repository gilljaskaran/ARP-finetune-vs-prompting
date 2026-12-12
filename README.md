# Fine-Tuning vs Prompting: A Cost-Accuracy Study for Text Classification

Applied Research Project (MAI300), Master of Artificial Intelligence Design & Development, Seneca Polytechnic
Jaskaran Singh · Supervisor: Dr. Farnaz Derakhshan

## What this project does

I compare two ways of building a text classifier:

- **Fine-tuning** a small model (DistilBERT, RoBERTa) on labelled data
- **Prompting** an open large language model (LLM), Llama 3.1 8B Instruct in 4-bit precision, with zero-shot, few-shot and chain-of-thought prompts

on three datasets of different difficulty: IMDB (2 classes), AG News (4) and Banking77 (77). Every method is scored on accuracy, Macro-F1 **and** cost (GPU-seconds per 1,000 predictions, all on the same NVIDIA T4 GPU). The goal is a practical rule for when to fine-tune and when to prompt, tested on a held-out fourth task (TREC).

## Repository structure

```
notebooks/   Colab notebooks, one per phase
results/     results.csv (every evaluation appends one row), learning-rate search, final summaries
notes/       setup note, dataset summary, EDA plot, chosen learning rates, evaluation subset indices
figures/     report figures and the script that draws them (make_figures.py)
docs/        Term 1 final report and milestone reports (PDF and Word)
```

Data splits live on Google Drive (`MyDrive/ARP-finetune-vs-prompting/data`), not in the repository.

## Notebooks

| Notebook | Phase | Status |
| --- | --- | --- |
| `01_setup_data_sanity.ipynb` | Phase 1: environment, data splits, EDA, results logger, sanity runs of both branches | Done (Sep 30) |
| `02_finetuning.ipynb` | Phase 2: first DistilBERT and RoBERTa baselines with default learning rates, plus small-data runs | Done (Oct 9) |
| `02b_tuning_seeds.ipynb` | Phase 2: learning-rate search on validation data, then the best setting with 3 seeds | Done (Dec 1) |
| `03_prompting.ipynb` | Phase 3: Llama 3.1 8B zero-shot, few-shot (similar examples), chain-of-thought | Prompt check done (Dec 11); main runs next term |

## Results so far: fine-tuning (full test set, mean ± standard deviation over seeds 42, 13, 7)

| Dataset | DistilBERT accuracy | RoBERTa accuracy |
| --- | --- | --- |
| Banking77 | 92.41 ± 0.24 | 92.99 ± 0.54 |
| AG News | 94.70 ± 0.36 | 95.13 ± 0.03 |
| IMDB | 93.04 ± 0.03 | 95.50 ± 0.16 |

Cost (GPU-seconds per 1,000 predictions on the 2,000-example evaluation subset, batch of 64 / one at a time):

| Dataset | DistilBERT | RoBERTa |
| --- | --- | --- |
| Banking77 | 0.34 / 9.3 | 0.61 / 18.7 |
| AG News | 0.87 / 9.0 | 1.54 / 16.5 |
| IMDB | 4.72 / 9.8 | 9.01 / 18.0 |

Full per-run numbers: `results/02b_tuned_18runs.csv`. Details in `results/summary_02b.md`.

## Prompting check (validation data, 40 examples per dataset)

Before any test-set runs, each prompting method was checked on 40 validation examples per dataset. All 360 answers matched a valid label. These are early signals only (about ±10 to 15 points with 40 examples).

| Dataset | Zero-shot | Few-shot | Chain-of-thought |
| --- | --- | --- | --- |
| Banking77 | 32.5% · 464 s | 92.5% · 824 s | 40.0% · 2,207 s |
| AG News | 80.0% · 172 s | 100.0% · 875 s | 92.5% · 1,412 s |
| IMDB | 95.0% · 361 s | 95.0% · 1,147 s | 97.5% · 2,882 s |

Accuracy · GPU-seconds per 1,000 predictions. Raw numbers: `results/prompt_dev.csv`.

## Reports

| Report | Files |
| --- | --- |
| Term 1 final report (Dec 11, 2026) | `docs/ARP_Final_Report_Jaskaran_Singh.pdf` / `.docx` |
| Combined Milestones 1, 2 and 3 (Dec 11, 2026) | `docs/Milestones_1-3_Jaskaran_Singh.pdf` / `.docx` |
| Milestones 1 and 2 (Nov 24, 2026) | `docs/Milestones_1-2_Jaskaran_Singh.pdf` |

## Next term (ARP2)

1. Run zero-shot, few-shot and chain-of-thought prompting on the 2,000-example test subsets (`03_prompting.ipynb`, sections 9-10)
2. One-at-a-time latency runs and full cost / break-even tables
3. Decision rule from number of classes, labelled-data size and serving mode, tested on TREC
4. Confidence intervals, McNemar's tests, error analysis and the final thesis

## How to run

1. Open the notebook in Google Colab and set the runtime to **T4 GPU** (keep it on T4 so cost numbers stay comparable).
2. Add a Hugging Face token as a Colab secret named `HF_TOKEN` (needed for Llama in notebook 03).
3. Run all cells. Finished runs are skipped on a rerun, and an interrupted run resumes from its last checkpoint.

## Reproducibility

- Seed 42 for splits and the evaluation subset; final fine-tuning runs use seeds 42, 13 and 7
- Official test sets untouched; a stratified 10% validation set carved from each training set
- All tuning (learning rate, prompt wording) uses validation data only
- Fine-tuning and prompting are scored on the same fixed 2,000-example test subset (`notes/llm_eval_subset_*.json`)
- Library versions and GPU are recorded in `notes/setup_note.md`
