# Setup note — generated 2026-09-30

## Environment
- Python 3.13.15 on Linux-6.6.122+-x86_64-with-glibc2.39
- GPU: Tesla T4
- torch 2.11.0+cu128, transformers 5.17.0, datasets 5.0.1,
  bitsandbytes 0.50.2, scikit-learn 1.9.1
- Random seed: 42 (Python, NumPy, PyTorch, Hugging Face)

## Data
- IMDB (stanfordnlp/imdb), AG News (fancyzhx/ag_news), Banking77 (PolyAI/banking77)
- Official test sets kept untouched; a stratified 10% validation set carved from each official train set (seed 42)
- Preprocessing: none beyond each model's tokenizer and truncation
- Splits saved to Drive: /content/drive/MyDrive/ARP-finetune-vs-prompting/data

## Dataset summary
```
  dataset      split      n  n_classes  avg_words  p95_words  smallest_class  largest_class  imbalance_ratio
     imdb      train  22500          2      234.4        601           11250          11250             1.00
     imdb validation   2500          2      228.4        563            1250           1250             1.00
     imdb       test  25000          2      228.5        582           12500          12500             1.00
  ag_news      train 108000          4       37.9         53           27000          27000             1.00
  ag_news validation  12000          4       37.7         52            3000           3000             1.00
  ag_news       test   7600          4       37.7         52            1900           1900             1.00
banking77      train   9002         77       11.9         29              32            168             5.25
banking77 validation   1001         77       12.2         30               3             19             6.33
banking77       test   3080         77       11.0         24              40             40             1.00
```

## Cost measurement
- GPU-seconds = wall-clock time with torch.cuda.synchronize() before and after
- sec_per_1k_preds = inference GPU-seconds / number of test examples x 1000
