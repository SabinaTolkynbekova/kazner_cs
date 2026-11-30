# End-to-end pipeline

```mermaid
flowchart TD
    A[Raw KazNERD files<br/>CoNLL IOB2, GitHub] -->|Cell 1: read_conll| B[Sentences: words + tag IDs<br/>train / validation / test]
    B -->|Cells 3–4| S[Statistics, class imbalance,<br/>duplicate / leakage check]
    B -->|Cell 5–6: XLM-R SentencePiece| C[Subword token IDs + attention mask<br/>labels on first subword, -100 elsewhere]
    C -->|DataCollator: dynamic padding| D[Batches]
    D -->|Cell 7| E[XLM-R encoder, 12 layers<br/>→ linear head 768→51]
    E --> F[Logits → cross-entropy loss<br/>ignore -100]
    F -->|AdamW, warmup + linear decay| E
    B -->|Cell 10| BL[Most-frequent-tag baseline]
    E -->|Cells 11–27| H[LR × batch experiments<br/>learning curve, validation only]
    H -->|best config| G[Cell 28: final training on full train<br/>best epoch by validation F1]
    G -->|single evaluation| T[Test metrics, Cell 29<br/>P / R / F1 / macro-F1, per type]
    BL --> T
    G --> EA[Cells 32–33: error analysis<br/>confusion matrix, examples]
    G --> CS[Cell 34: code-switching stress test]
    G --> M[models/final_seed42<br/>+ model card]
    M --> I[kazner_infer.py]
    I --> P[predict.py CLI]
    I --> W[app/app.py Gradio demo]
    I --> N[Cell 35 notebook demo]
```

## Where each step is defined

| Step | Location |
|---|---|
| Data download and parsing, label list | `01_baseline.ipynb` Cell 1 (`read_conll`, `LABELS`) |
| Dataset statistics, class distribution | Cell 3 → `results/split_stats.csv`, `results/entity_distribution.csv` |
| Leakage / duplicate check | Cell 4 → `results/leakage_check.csv` |
| Tokenizer, IDs, attention mask, padding demo | Cell 5 |
| Label alignment, truncation check (`MAX_LENGTH = 256`) | Cell 6 (`tokenize_and_align_labels`) |
| Model and architecture summary | Cell 7 → `results/architecture.json` |
| Metrics (seqeval, entity level) | Cell 8 (`tag_metrics`, `compute_metrics`) |
| Sanity check and baseline | Cells 9–10 → `results/sanity_check_untrained_head.json`, `results/baseline/` |
| Training configuration and experiment loop | Cell 11 (`train_one_seed`, `run_experiment`) |
| Hyperparameter experiments | Cells 12–19 → `results/hparams_v2/` |
| Learning curve | Cells 20–27 → `results/learning_curve_v2/` |
| Final training, checkpoint selection, test evaluation | Cell 28 → `results/final/final_config.json`, `final_seed*.json`, `models/final_seed42/` |
| Results tables, per-type scores, leakage-free test | Cell 29 → `results/final/` |
| Training curves | Cell 30 → `results/final/training_curves.png` |
| Efficiency (time, memory, latency) | Cell 31 → `results/final/efficiency.json` |
| Error analysis, confusion matrix, examples | Cells 32–33 → `results/error_analysis/` |
| Code-switching stress test | Cell 34 → `results/code_switching/` |
| Inference code | `kazner_infer.py` (used by Cell 35, `predict.py`, `app/app.py`) |
| Summary and model card | Cell 36 → `results/RESULTS.md`, `models/final_seed42/README.md` |

## Inference path (deployment)

Raw text → `split_words` (regex: words with inner hyphens / apostrophes, punctuation separate, same as KazNERD)
→ XLM-R tokenizer (`is_split_into_words=True`, truncation at 256) → forward pass → softmax over 51 tags
→ tag and probability of the first subword of every word → `group_entities` (IOB2 spans, confidence = mean word
probability) → JSON / table / highlighted text.

## Checkpoint loading

```python
from transformers import AutoModelForTokenClassification, AutoTokenizer
model = AutoModelForTokenClassification.from_pretrained("models/final_seed42")
tokenizer = AutoTokenizer.from_pretrained("models/final_seed42")
```
The folder contains `config.json` (with `id2label`), `model.safetensors`, the tokenizer files and `README.md`
(model card generated from the measured results). The reported model is trained with seed 42 only (time budget); run-to-run variation is measured in the
hyperparameter study (3 seeds per configuration).
