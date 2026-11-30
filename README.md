# KazNER-CS: Named Entity Recognition for Kazakh

Fine-tuning `xlm-roberta-base` for named entity recognition on the Kazakh KazNERD corpus, with a controlled study of
learning rate and batch size, a learning curve, a most-frequent-tag baseline, a single held-out test evaluation,
error analysis, a Kazakh–Russian code-switching stress test and a web demo.

**Live demo:** [huggingface.co/spaces/Sabi01/kazner-cs](https://huggingface.co/spaces/Sabi01/kazner-cs) ·
**Model:** [huggingface.co/Sabi01/kazner-cs-model](https://huggingface.co/Sabi01/kazner-cs-model) ·
**Test F1:** 0.961 (baseline 0.493)

## Task

| | |
|---|---|
| Problem | Extract named entities (people, places, organisations, dates, amounts, …) from Kazakh text — a low-resource, agglutinative language that is often mixed with Russian |
| Input | A Kazakh sentence (split into words) |
| Output | One IOB2 tag per word: 25 entity types → 51 tags (`B-PERSON`, `I-PERSON`, …, `O`) |
| Users | Developers of Kazakh search, information-extraction and analytics systems |
| Success criteria | Entity-level exact-match F1 (seqeval) on the official test split, clearly above a non-neural baseline; per-type F1 reported; robustness to code-switching measured |

## Repository structure

```
01_baseline.ipynb        Main notebook: data → tokenization → baselines → experiments → final model → evaluation → error analysis → demo
kazner_infer.py          Inference code shared by the notebook demo, the CLI and the web app
predict.py               Command-line inference
app/                     Gradio web demo (ready for a Hugging Face Space)
docs/                    Technical documentation (start: docs/TECHNICAL_DOCUMENTATION.md), pipeline, dataset card, deployment, Q&A
tools/build_notebook.py  Script that generates the notebook (single source of truth for its cells)
run_on_server.sh         Runs the whole notebook headless on a Linux GPU server
requirements.txt         Dependencies (exact versions of each run are saved to results/env.json)
results/                 All metrics, tables and plots produced by the notebook (JSON / CSV / PNG / RESULTS.md)
```

## Setup and reproduction

**GPU server (recommended):**
```bash
bash run_on_server.sh        # creates .venv, installs dependencies (PyTorch build matched to the NVIDIA driver),
                             # checks free GPU memory and runs the notebook in the background
tail -f run.log              # progress; executed notebook with outputs: 01_baseline_executed.ipynb
```
Re-running the script continues an interrupted run: finished experiments are skipped and the final training resumes
from its last checkpoint. No Hugging Face token is needed.

**Manual:** `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`, then open
`01_baseline.ipynb` in Jupyter and run all cells. On Colab the notebook stores results on Google Drive automatically.

**Compute budget** (`KAZNER_PROFILE`): `full` (default on a server) — 3 seeds for every experiment, two configurations on
the learning curve, final model with 3 seeds; `colab` — reduced budget for a T4.

## Data

[KazNERD](https://github.com/IS2AI/KazNERD) (Yeshpanov, Khassanov, Varol; LREC 2022), CC BY 4.0: 112,702 sentences of
Kazakh news / TV text, 25 entity types, manually annotated in IOB2. Official split: 90,228 / 11,167 / 11,307 sentences
(train / validation / test). The notebook downloads the official files from GitHub (Cell 1) and checks the split sizes.
Details: [docs/dataset_card.md](docs/dataset_card.md).

## Method

Pipeline: raw text → word segmentation → XLM-R SentencePiece tokenization (IDs, attention mask) → encoder forward pass
→ linear head, softmax over 51 tags → cross-entropy loss → AdamW updates → seqeval evaluation → inference
(`kazner_infer.py`).

- **Preprocessing:** the corpus is already word-tokenized and labeled; no lower-casing, stemming or stop-word removal
  (casing and suffixes are informative). Exact and near-duplicate sentences across splits are measured (Cell 4).
- **Tokenization:** XLM-R SentencePiece (250K subwords), max 256 subwords, dynamic padding, attention masks; the label
  of each word is put on its first subword, other subwords get −100 and are ignored.
- **Model:** `xlm-roberta-base` (12 layers, hidden 768, ~278M parameters) + linear head 768 → 51, cross-entropy loss,
  all parameters fine-tuned.
- **Training:** AdamW, weight decay 0.01, linear warmup (10%) + linear decay, fp16, early stopping on validation F1,
  best epoch restored. Learning rate and batch size selected by 7 configurations × 3 seeds on 1,000 sentences and a
  learning curve (1K / 5K / 20K); the final model is trained on the full train set.
- **Checkpoint selection:** validation F1 after every epoch, best epoch restored (`load_best_model_at_end`); the test
  set is never used for selection. Hardware: NVIDIA RTX 4080 SUPER, PyTorch + Hugging Face Transformers.
- **Evaluation:** entity-level exact-match precision, recall, micro-/macro-/weighted-F1 and strict-IOB2 F1 (seqeval);
  the test set is used once, after all selection. Baseline: most-frequent tag per word.

Pipeline diagram and where each step lives in the code: [docs/pipeline.md](docs/pipeline.md).

## Results

**Headline results** (KazNERD test split, 11,307 sentences, entity-level exact match, seqeval):

| Model | Token acc. | Precision | Recall | F1 | Macro-F1 | Test n |
|---|---|---|---|---|---|---|
| Most-frequent-tag baseline | 0.911 | 0.421 | 0.594 | 0.493 | 0.400 | 13,508 entities |
| **XLM-R base, fine-tuned (this project)** | **0.991** | **0.957** | **0.965** | **0.961** | **0.862** | 13,508 entities |
| XLM-R large, KazNERD paper (reported, not re-run; not like-for-like) | — | — | — | 0.972 | — | — |

Token accuracy is dominated by the `O` tag (≈80% of words), so entity-level F1 is the main metric.

- Test F1 on the 10,976 test sentences with no near-duplicate in train: 0.960.
- Recall: entities seen in train 0.981, new word forms of seen entities 0.928, unseen entities 0.901.
- Code-switching stress test: F1 0.961 → 0.946 with 15% Russian words.
- Latency: 2.0 ms per sentence on GPU (RTX 4080 SUPER), 10.5 ms on CPU; final training 16 min.
- Final model: lr 5e-5, batch 16, 1 seed, 3 epochs, 277.5M parameters. Because of time on a shared GPU the run switched
  to the `colab` profile for the final model; run-to-run variation was measured in the hyperparameter study
  (std ≤ 0.008 F1 for the best configurations).

All numbers are produced by the notebook and collected in **[results/RESULTS.md](results/RESULTS.md)** (Cell 36). Files produced by a full run:

| File | Content |
|---|---|
| `results/final/results_table.csv` | Baseline vs fine-tuned model on validation and test (mean ± std over seeds) |
| `results/final/test_per_entity.csv`, `.png` | Per-type precision / recall / F1, model vs baseline |
| `results/final/leakage_free_test.csv` | Test F1 on sentences with no near-duplicate in train |
| `results/final/training_curves.png` | Training / validation loss and validation F1 of the final model |
| `results/final/efficiency.json` | Parameters, training time, GPU, peak memory, latency, throughput |
| `results/hparams_v2/summary.csv`, `hparam_comparison.png` | Learning rate × batch size experiments |
| `results/learning_curve_v2/learning_curve.csv`, `.png` | Learning curve |
| `results/error_analysis/` | Error categories, type confusions, confusion matrix, recall for seen / unseen entities |
| `results/code_switching/` | Code-switching stress test |

## Inference

```bash
python predict.py "Президент Қасым-Жомарт Тоқаев Астанада сөйледі."
python predict.py --show-tokens --model models/final_seed42 "Алматыда weather жақсы бүгін"
python predict.py --file sentences.txt --json > predictions.jsonl
```
Python: `from kazner_infer import KazNER; KazNER("Sabi01/kazner-cs-model").predict("...")`.
The trained checkpoint (`models/final_seed42/`: config, weights, tokenizer, model card) is not stored in git because of
its size (~1.1 GB). It is published on the Hugging Face Hub as
[Sabi01/kazner-cs-model](https://huggingface.co/Sabi01/kazner-cs-model), so `--model Sabi01/kazner-cs-model` works
without the local folder.

## Demo

**Live demo:** [huggingface.co/spaces/Sabi01/kazner-cs](https://huggingface.co/spaces/Sabi01/kazner-cs)
(Gradio on ZeroGPU; loads `Sabi01/kazner-cs-model` via the Space variable `MODEL_ID`). It gives the same tags,
probabilities and subword tokens as the notebook demo (Cell 35).

Run locally:

```bash
pip install -r app/requirements.txt
python app/app.py            # http://127.0.0.1:7860
```
Shows recognized entities with confidence, per-word tags and subword tokens. Deployment to a Hugging Face Space:
[docs/deployment.md](docs/deployment.md).

## Limitations and ethics

- One domain (news / TV); quality on social media and informal text is expected to be lower.
- Code-switching is evaluated with a synthetic, label-preserving stress test only; a manually annotated code-switched
  test set is future work.
- Rare entity types have very few training examples and low F1; per-type results should be checked before use.
- The seen / unseen analysis uses a stem heuristic rather than a morphological analyzer.
- Ethics: the corpus consists of public news text with names of public figures; the model can extract personal names
  from any text, so applying it to private data requires a legal basis and data-protection safeguards. Errors on
  minority entity types and on code-switched text can lead to uneven performance for different user groups.

## Citation

Yeshpanov R., Khassanov Y., Varol H. A. *KazNERD: Kazakh Named Entity Recognition Dataset.* LREC 2022.
https://aclanthology.org/2022.lrec-1.44
