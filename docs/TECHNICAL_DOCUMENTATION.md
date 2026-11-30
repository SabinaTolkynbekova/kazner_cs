# KazNER-CS — Technical documentation

This page is the entry point to the technical documentation. It follows the checklist of the defense guidelines
(§5B) and links to the detailed documents in this folder.

| Guideline item | Where |
|---|---|
| Pipeline / architecture diagram with data flow | §1 below, full version in [pipeline.md](pipeline.md) |
| Dataset card: label definitions, split details | §2 below, full version in [dataset_card.md](dataset_card.md) |
| Model, tokenizer and preprocessing configs | §3 |
| Train / eval instructions | §4 |
| Dependency versions, reproducibility settings | §5 |
| API / app documentation | §6, [deployment.md](deployment.md) |
| Checkpoint loading, large files, external model dependencies | §7 |
| Experiment and checkpoint records | §8 |

## 1. Pipeline

```mermaid
flowchart LR
    A[Raw text / KazNERD IOB2 files] --> B[Word segmentation]
    B --> C[XLM-R SentencePiece<br/>token IDs + attention mask]
    C --> D[XLM-R base encoder<br/>12 layers, hidden 768]
    D --> E[Linear head 768→51<br/>softmax over IOB2 tags]
    E -->|training| F[Cross-entropy, -100 ignored<br/>AdamW update]
    F --> D
    E -->|evaluation| G[seqeval entity-level P/R/F1]
    E -->|inference| H[First-subword tag per word<br/>→ IOB2 spans + confidence]
```

Raw text → cleaning/normalization (none: casing and suffixes carry information) → tokenization → model input →
forward pass → prediction / loss → training and parameter updates → evaluation → inference output.
Cell-by-cell map of where each step is implemented: [pipeline.md](pipeline.md).

## 2. Dataset

- **KazNERD** (Yeshpanov, Khassanov, Varol; LREC 2022), CC BY 4.0, Kazakh news and TV text, manually annotated.
- 112,702 sentences, 25 entity types, IOB2 → 51 tags (`O` + `B-`/`I-` for each type).
- Official split, used unchanged: train 90,228 / validation 11,167 / test 11,307 sentences.
- Words tagged `O`: ≈80 %. Classes are strongly imbalanced (CARDINAL 23,551 vs NON_HUMAN 6 entities in train).
- Leakage check: 331 test sentences (2.93 %) have a near-duplicate in train (lower-case, digits → 0, punctuation
  removed). Test F1 without them: 0.960 (`results/leakage_check.csv`, `results/final/leakage_free_test.csv`).
- Label definitions and per-split counts: [dataset_card.md](dataset_card.md).

## 3. Configuration

### Model (`results/architecture.json`)

| Setting | Value |
|---|---|
| Pretrained checkpoint | `xlm-roberta-base` |
| Encoder | 12 layers, hidden size 768, 12 attention heads, dropout 0.1 |
| Vocabulary | 250,002 SentencePiece subwords |
| Head | `Linear(768 → 51)` (39,219 parameters), newly initialized |
| Parameters | 277,492,275, all trainable (no freezing) |
| Loss | Token-level cross-entropy over 51 tags; positions labelled −100 ignored |

### Tokenizer and preprocessing

| Setting | Value |
|---|---|
| Tokenizer | XLM-R SentencePiece, `is_split_into_words=True` |
| Normalization | None (no lower-casing, stemming or stop-word removal) |
| Max length | 256 subwords; measured max 139, mean 22.5 → no sentence truncated |
| Padding | Dynamic, per batch (`DataCollatorForTokenClassification`); attention mask 1 = token, 0 = padding |
| Label alignment | Word label on the first subword; other subwords and `<s>`, `</s>` get −100 |
| Inference segmentation | Regex `\w+(?:[-'’]\w+)*\|[^\w\s]` (words with inner hyphens, punctuation separate, as in KazNERD) |

### Training (`results/final/final_config.json`)

| Setting | Value |
|---|---|
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | 5e-5, linear warmup over 10 % of steps, then linear decay |
| Batch size | 16 (evaluation 64) |
| Epochs | 3 (early stopping, patience 1 on validation F1) |
| Precision | fp16 mixed precision |
| Seed | 42 |
| Checkpoint selection | Best validation F1 over epochs (`load_best_model_at_end`) |
| Hyperparameter search | 7 configurations (learning rate × batch size) × 3 seeds on 1,000 sentences; learning curve on 1K / 5K / 20K |

## 4. Training and evaluation

**GPU server**
```bash
bash run_on_server.sh          # venv, PyTorch matched to the driver, GPU check, notebook in the background
tail -f run.log                # progress
```
Output: `01_baseline_executed.ipynb` (all cell outputs), `results/` (metrics and plots), `models/final_seed42/`.
Re-running continues an interrupted run: finished experiments are read from `results/` and the final training resumes
from its last checkpoint (`checkpoints_final/seed42`).

**Manual / Colab**: `pip install -r requirements.txt`, open `01_baseline.ipynb`, run all cells. Budget is set by
`KAZNER_PROFILE` (`full` or `colab`, Cell 0).

**Evaluation**: metrics are defined in Cell 8 (`tag_metrics`: seqeval precision, recall, micro-/macro-/weighted-F1,
strict-IOB2 F1, token accuracy). Selection uses validation only; the test split is evaluated once, in Cell 28–29.
Baseline (most-frequent tag per word) is evaluated on the same split in Cell 10.

## 5. Environment and reproducibility

Exact versions of the reported run (`results/env.json`):

| Component | Version |
|---|---|
| Python | 3.12.3 |
| PyTorch | 2.6.0+cu124 (CUDA 12.4) |
| Transformers | 5.24.1 |
| Datasets | 5.2.0 |
| seqeval | 1.2.2 |
| Accelerate | 1.16.0 |
| NumPy / pandas / scikit-learn | 2.5.5 / 3.1.1 / 1.9.1 |
| GPU | NVIDIA GeForce RTX 4080 SUPER |

- `requirements.txt` lists minimum versions; `app/requirements.txt` lists the demo's dependencies.
- Seeds: `set_seed(seed)` and `data_seed=seed` for every run; seeds 42, 43, 44 in the hyperparameter study, 42 for the
  final model. Run-to-run std of validation F1 for the best configurations: ≤ 0.008.
- Data: downloaded from the authors' GitHub at a fixed path; split sizes are checked in Cell 1.
- The notebook is generated from `tools/build_notebook.py`, the single source of the cell code.

## 6. Application and API

**Python API** (`kazner_infer.py`)
```python
from kazner_infer import KazNER
ner = KazNER("Sabi01/kazner-cs-model")          # or a local folder, e.g. "models/final_seed42"
result = ner.predict("Президент Қасым-Жомарт Тоқаев Астанада сөйледі.")
```
`predict` returns a dict with `words`, `labels`, `scores` (probability of each word's tag), `entities`
(`text`, `type`, `start`, `end`, `confidence` = mean word probability), `subword_tokens`, `input_ids`,
`attention_mask` and `word_ids`.

**CLI** (`predict.py`): `python predict.py "text"`, `--file sentences.txt`, `--json`, `--show-tokens`,
`--model <path or hub id>`, `--device cpu|cuda`.

**Web demo** (`app/app.py`, Gradio): text box → highlighted entities, table of entities with confidence, per-word tags
and probabilities, subword tokens. Environment variables: `MODEL_ID` (hub id or path), `HOST`, `PORT`.
Deployed at [huggingface.co/spaces/Sabi01/kazner-cs](https://huggingface.co/spaces/Sabi01/kazner-cs)
(ZeroGPU, `MODEL_ID=Sabi01/kazner-cs-model`, `HOST=0.0.0.0`). The deployed app returns the same tags, probabilities
and subword tokens as the notebook demo (Cell 35). Deployment steps: [deployment.md](deployment.md).

## 7. Checkpoint and large files

- The trained model (1.1 GB) is not stored in git (`.gitignore`: `models/`, `checkpoints*/`, `data/`); GitHub does not
  accept files over 100 MB.
- Published on the Hugging Face Hub: [Sabi01/kazner-cs-model](https://huggingface.co/Sabi01/kazner-cs-model):
  `config.json` (with `id2label`), `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `README.md`
  (model card), `training_args.bin`.
- Loading:
```python
from transformers import AutoModelForTokenClassification, AutoTokenizer
model = AutoModelForTokenClassification.from_pretrained("Sabi01/kazner-cs-model")
tokenizer = AutoTokenizer.from_pretrained("Sabi01/kazner-cs-model")
```
- External dependency: the pretrained `xlm-roberta-base` weights, downloaded from the Hugging Face Hub during training.
- No tokens or credentials are stored in the repository.

## 8. Experiment and checkpoint records

| Record | Content |
|---|---|
| `results/final/final_seed42.json` | Config, epochs run, best validation F1 (0.960), selected checkpoint (step 16,920), training time |
| `results/final/test_predictions_seed42.jsonl` | Gold and predicted tags for every test sentence |
| `results/final/results_table.csv`, `test_per_entity.csv` | Test metrics, overall and per type, model vs baseline |
| `results/final/efficiency.json` | Parameters, hardware, training time, peak memory (5.6 GB), latency (2.0 ms GPU / 10.5 ms CPU), throughput, number of runs |
| `results/hparams_v2/`, `results/learning_curve_v2/` | Every hyperparameter and learning-curve run, per seed |
| `results/error_analysis/`, `results/code_switching/` | Error analysis and code-switching stress test |
| `results/RESULTS.md` | Summary of all reported numbers |
