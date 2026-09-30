# Fine-Tuning vs Prompting: A Cost-Accuracy Study for Text Classification

Applied Research Project (MAI300), Master of Artificial Intelligence Design & Development, Seneca Polytechnic
Jaskaran Singh · Supervisor: Dr. Farnaz Derakhshan

Comparing fine-tuned small models (DistilBERT, RoBERTa) with zero-shot, few-shot and chain-of-thought prompting
of an open large language model on IMDB, AG News and Banking77, on accuracy and cost (GPU-seconds per 1,000 predictions).

- `notebooks/01_setup_data_sanity.ipynb`: environment, data splits, EDA, results logger, sanity runs of both branches
- `notes/`: setup note, dataset summary and EDA plot
- `results/results.csv`: one row per evaluation
