"""Builds 01_baseline.ipynb (the main KazNER-CS notebook). Run: python tools/build_notebook.py"""
import json
import os
import uuid

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "01_baseline.ipynb")
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "id": uuid.uuid4().hex[:12], "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "id": uuid.uuid4().hex[:12], "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n")})


# =====================================================================================
md(r"""
# KazNER-CS: Named Entity Recognition for Kazakh

**Problem.** Kazakh is a low-resource, agglutinative language: one entity appears in many surface forms (`Алматы`, `Алматыда`, `Алматыдан`, ...), and real Kazakh text is often mixed with Russian (code-switching). Search, news monitoring, document analytics and question answering in Kazakh all need reliable entity extraction.

**Task.** Sequence labeling. *Input:* a Kazakh sentence split into words. *Output:* one IOB2 tag per word over 25 entity types (51 tags), e.g. `Президент/B-POSITION Қасым-Жомарт/B-PERSON Тоқаев/I-PERSON`. *Intended users:* developers of Kazakh NLP applications (search, information extraction, analytics).

**Success criteria.** Entity-level exact-match F1 (seqeval) on the held-out KazNERD test set; clearly above a non-neural baseline on the same split; per-type F1 reported so weak rare classes are visible; robustness to Kazakh–Russian code-switching measured (Module 2).

**Approach.** Fine-tune the multilingual transformer `xlm-roberta-base` (pretrained on 100 languages including Kazakh and Russian) with a token-classification head.

| Section | Cells |
|---|---|
| Setup, data, statistics, leakage check | 0–4 |
| Tokenization, model, metrics | 5–8 |
| Baselines: untrained head (sanity check), most-frequent-tag baseline | 9–10 |
| Learning rate × batch size experiments (7 configs × 3 seeds) | 11–19 |
| Learning curve (1K / 5K / 20K examples) | 20–27 |
| Final model: full train, test evaluation, loss curves, efficiency | 28–31 |
| Error analysis and qualitative examples | 32–33 |
| Module 2: Kazakh–Russian code-switching stress test | 34 |
| Live demo and export (model card, results summary) | 35–36 |

**Reproducibility.** Fixed seeds; every result is written to `results/` (JSON/CSV/PNG); library versions go to `results/env.json`. Finished experiments are skipped when the notebook is re-run, so an interrupted run continues where it stopped. Run on a GPU server with `bash run_on_server.sh`.
""")

# ------------------------------------------------------------------------------ Cell 0
code(r'''
# Cell 0 — Environment, configuration and reproducibility
# Run first. No Hugging Face token is needed (data comes from GitHub, the model is public).
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one GPU, so "batch size 16" is exactly 16

%pip install -q seqeval==1.2.2

import json
import platform
import sys
from importlib.metadata import version

import torch

SEED = 42
IN_COLAB = "google.colab" in sys.modules

# ---- Where results are stored
if IN_COLAB:  # on Colab, results go to Google Drive so a disconnect does not lose them
    from google.colab import drive
    drive.mount("/content/drive")
    PROJECT_DIR = "/content/drive/MyDrive/KazNER-CS"
    CKPT_DIR = "/content/checkpoints"
else:
    PROJECT_DIR = os.getcwd()
    CKPT_DIR = os.path.join(PROJECT_DIR, "checkpoints")
os.makedirs(PROJECT_DIR, exist_ok=True)
os.chdir(PROJECT_DIR)
os.makedirs("results", exist_ok=True)

# ---- Compute budget
# "full"  (default on a GPU server): 3 seeds everywhere, 2 configs on the learning curve, up to 5 epochs on the full train set
# "colab" (default on Colab T4): learning curve for the best config with 2 seeds, final model with 1 seed, up to 3 epochs
PROFILES = {
    "full": {"hp_seeds": [42, 43, 44], "curve_configs": 2, "curve_seeds": [42, 43, 44],
             "final_seeds": [42, 43, 44], "final_epochs": 5},
    "colab": {"hp_seeds": [42, 43, 44], "curve_configs": 1, "curve_seeds": [42, 43],
              "final_seeds": [42], "final_epochs": 3},
}
COMPUTE_PROFILE = os.environ.get("KAZNER_PROFILE", "colab" if IN_COLAB else "full")
BUDGET = PROFILES[COMPUTE_PROFILE]


def safe_version(lib):
    try:
        return version(lib)
    except Exception:
        return "not installed"


env = {
    "python": platform.python_version(),
    "platform": platform.platform(),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    **{lib: safe_version(lib) for lib in ["transformers", "datasets", "seqeval", "accelerate",
                                          "huggingface_hub", "numpy", "pandas", "scikit-learn"]},
    "seed": SEED,
    "compute_profile": COMPUTE_PROFILE,
    "budget": BUDGET,
}
with open("results/env.json", "w") as f:
    json.dump(env, f, indent=2)
print(f"Project folder: {PROJECT_DIR}")
print(json.dumps(env, indent=2))
if not torch.cuda.is_available():
    print("WARNING: no GPU visible — training cells will be very slow.")
''')

# ------------------------------------------------------------------------------ Cell 1
code(r'''
# Cell 1 — Load KazNERD
# Official files from the authors' GitHub repository (license CC BY 4.0). Same splits as issai/KazNERD on the HF Hub.
import os
import urllib.request

from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value

KAZNERD_URL = "https://raw.githubusercontent.com/IS2AI/KazNERD/main/KazNERD/IOB2_{}.txt"
DATA_DIR = "data/kaznerd"
os.makedirs(DATA_DIR, exist_ok=True)

# Label order as in the authors' loader: O, then B-/I- for the 25 types in alphabetical order
ENTITY_TYPES = ["ADAGE", "ART", "CARDINAL", "CONTACT", "DATE", "DISEASE", "EVENT", "FACILITY",
                "GPE", "LANGUAGE", "LAW", "LOCATION", "MISCELLANEOUS", "MONEY", "NON_HUMAN",
                "NORP", "ORDINAL", "ORGANISATION", "PERCENTAGE", "PERSON", "POSITION",
                "PRODUCT", "PROJECT", "QUANTITY", "TIME"]
LABELS = ["O"] + [f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I")]
features = Features({"id": Value("string"),
                     "tokens": Sequence(Value("string")),
                     "ner_tags": Sequence(ClassLabel(names=LABELS))})


def read_conll(path):
    """CoNLL-2002 format: one "word tag" pair per line, blank line between sentences."""
    sentences, tokens, tags = [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if tokens:
                    sentences.append((tokens, tags))
                    tokens, tags = [], []
                continue
            word, tag = line.rsplit(maxsplit=1)
            tokens.append(word)
            tags.append(tag)
    if tokens:
        sentences.append((tokens, tags))
    return sentences


splits = {}
for split, file_split in [("train", "train"), ("validation", "valid"), ("test", "test")]:
    path = f"{DATA_DIR}/IOB2_{file_split}.txt"
    if not os.path.exists(path):
        urllib.request.urlretrieve(KAZNERD_URL.format(file_split), path)
    sents = read_conll(path)
    splits[split] = Dataset.from_dict({
        "id": [str(i) for i in range(len(sents))],
        "tokens": [toks for toks, _ in sents],
        "ner_tags": [[LABELS.index(t) for t in tags] for _, tags in sents],
    }, features=features)

ds = DatasetDict(splits)
print(ds)
expected = {"train": 90228, "validation": 11167, "test": 11307}
for split in ds:
    print(f"{split:>10}: {len(ds[split]):,} sentences")
    assert len(ds[split]) == expected[split], f"{split}: expected {expected[split]:,} sentences"
''')

# ------------------------------------------------------------------------------ Cell 2
code(r'''
# Cell 2 — Label scheme (IOB2, 25 entity types → 51 tags)
label_names = ds["train"].features["ner_tags"].feature.names
num_labels = len(label_names)
id2label = {i: label for i, label in enumerate(label_names)}
label2id = {label: i for i, label in enumerate(label_names)}
print(f"{num_labels} tags: O + B-/I- for {len(ENTITY_TYPES)} entity types")
print(", ".join(ENTITY_TYPES))

example = ds["train"][0]
print("\nExample (train[0]):")
for token, tag in zip(example["tokens"], example["ner_tags"]):
    print(f"  {token:20s} -> {tag:2d} = {label_names[tag]}")
''')

md(r"""
**IOB2 scheme.** `B-X` marks the first word of an entity of type X, `I-X` a following word of the same entity, `O` a word outside any entity. Raw tags are integer IDs (e.g. `21 = B-LAW`); the mapping is needed to read the data and to compute per-type metrics.
""")

# ------------------------------------------------------------------------------ Cell 3
code(r'''
# Cell 3 — Dataset statistics: sizes, sentence lengths, entity distribution, class imbalance
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

rows, entity_rows = [], []
for split in ds:
    lengths = [len(t) for t in ds[split]["tokens"]]
    tag_counts = Counter(tag for tags in ds[split]["ner_tags"] for tag in tags)
    n_tokens = sum(lengths)
    ent_counts = Counter({label_names[t][2:]: n for t, n in tag_counts.items() if label_names[t].startswith("B-")})
    rows.append({"split": split, "sentences": len(lengths), "tokens": n_tokens,
                 "mean_len": np.mean(lengths), "max_len": max(lengths),
                 "entities": sum(ent_counts.values()), "share_O_tokens": tag_counts[0] / n_tokens})
    for entity, n in ent_counts.items():
        entity_rows.append({"split": split, "entity": entity, "count": n})

split_stats = pd.DataFrame(rows).set_index("split")
split_stats.to_csv("results/split_stats.csv")
display(split_stats.round(3))

stats = (pd.DataFrame(entity_rows).pivot(index="entity", columns="split", values="count")
         .fillna(0).astype(int).sort_values("train", ascending=False))
stats["train_share"] = stats["train"] / stats["train"].sum()
stats.to_csv("results/entity_distribution.csv")
display(stats)
print(f"Imbalance: most frequent type ({stats.index[0]}) has {stats['train'].iloc[0]:,} train entities, "
      f"rarest ({stats.index[-1]}) has {stats['train'].iloc[-1]:,} "
      f"(ratio {stats['train'].iloc[0] / max(stats['train'].iloc[-1], 1):,.0f}×).")

fig, axes = plt.subplots(1, 2, figsize=(17, 7.5), gridspec_kw={"width_ratios": [2, 1]})
bars = axes[0].barh(stats.index[::-1], stats["train"].to_numpy()[::-1], color="#4F46E5", alpha=0.85)
axes[0].set_xscale("log")
axes[0].set_xlabel("Entities in train (log scale)")
axes[0].set_title("Entity types in KazNERD (train)", fontweight="bold")
for bar, count in zip(bars, stats["train"].to_numpy()[::-1]):
    axes[0].text(bar.get_width() * 1.05, bar.get_y() + bar.get_height() / 2, f"{count:,}", va="center", fontsize=8)
axes[1].hist([len(t) for t in ds["train"]["tokens"]], bins=50, color="#4F46E5", alpha=0.85)
axes[1].set_xlabel("Sentence length (words)")
axes[1].set_ylabel("Sentences")
axes[1].set_title("Sentence length (train)", fontweight="bold")
plt.tight_layout()
plt.savefig("results/dataset_statistics.png", dpi=150, bbox_inches="tight")
plt.show()
''')

md(r"""
**Dataset.** KazNERD (Yeshpanov et al., LREC 2022): Kazakh news/TV text annotated manually with 25 entity types in IOB2, released under CC BY 4.0. We keep the official train / validation / test split (≈ 80 / 10 / 10 %) so results are comparable with the paper. The class distribution is very imbalanced (a few hundred or fewer examples for rare types), which is why we report macro-F1 and per-type F1, not only micro-F1.

**Preprocessing.** The corpus is already word-tokenized (punctuation separated) and labeled, so no cleaning, lower-casing, stop-word removal or stemming is applied: casing and suffixes carry entity information in Kazakh, and the subword tokenizer handles morphology. Text normalization is used only for the leakage check below.
""")

# ------------------------------------------------------------------------------ Cell 4
code(r'''
# Cell 4 — Leakage check: exact and near-duplicate sentences across splits
import re
from collections import Counter

def normalize(tokens):
    """Near-duplicate key: lower-case, digits → 0, punctuation removed, whitespace collapsed."""
    text = " ".join(tokens).lower()
    text = re.sub(r"\d", "0", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())

exact = {s: [tuple(t) for t in ds[s]["tokens"]] for s in ds}
near = {s: [normalize(t) for t in ds[s]["tokens"]] for s in ds}
exact_sets = {s: set(v) for s, v in exact.items()}
near_sets = {s: set(v) for s, v in near.items()}

leak_rows = []
for a, b in [("validation", "train"), ("test", "train"), ("test", "validation")]:
    n = len(exact[a])
    n_exact = sum(x in exact_sets[b] for x in exact[a])
    n_near = sum(x in near_sets[b] for x in near[a])
    leak_rows.append({"split": a, "vs": b, "sentences": n,
                      "exact_duplicates": n_exact, "exact_%": 100 * n_exact / n,
                      "near_duplicates": n_near, "near_%": 100 * n_near / n})
for s in ds:
    c = Counter(exact[s])
    leak_rows.append({"split": s, "vs": "itself", "sentences": len(exact[s]),
                      "exact_duplicates": sum(v - 1 for v in c.values() if v > 1),
                      "exact_%": 100 * sum(v - 1 for v in c.values() if v > 1) / len(exact[s]),
                      "near_duplicates": None, "near_%": None})
leakage = pd.DataFrame(leak_rows)
leakage.to_csv("results/leakage_check.csv", index=False)
display(leakage.round(2))

# Test sentences without a (near-)duplicate in train: used later for a leakage-free test score
TEST_CLEAN_IDS = [i for i, x in enumerate(near["test"]) if x not in near_sets["train"]]
print(f"Test sentences with no near-duplicate in train: {len(TEST_CLEAN_IDS):,} of {len(near['test']):,}")
''')

md(r"""
**Leakage prevention.** The official split is used as is; the test set is used only once, after model and hyperparameter selection (Cell 28). Duplicates are measured above: short formulaic sentences (e.g. dates, headlines) can repeat across splits in news corpora. Because some overlap exists, Cell 29 also reports the test score on the subset of test sentences that have **no near-duplicate in train**, which shows whether the headline number is inflated by memorization.
""")

# ------------------------------------------------------------------------------ Cell 5
code(r'''
# Cell 5 — Tokenization: SentencePiece subwords, token IDs, attention mask, padding, truncation
from transformers import AutoTokenizer

model_checkpoint = "xlm-roberta-base"
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
print(f"Tokenizer: {type(tokenizer).__name__}, vocabulary size {tokenizer.vocab_size:,}, "
      f"special tokens: {tokenizer.cls_token} (start), {tokenizer.sep_token} (end), {tokenizer.pad_token} (pad, id {tokenizer.pad_token_id})")

example = ds["train"][0]
enc = tokenizer(example["tokens"], is_split_into_words=True)
print("\nWords:      ", example["tokens"])
print("Subwords:   ", tokenizer.convert_ids_to_tokens(enc["input_ids"]))
print("Token IDs:  ", enc["input_ids"])
print("Word IDs:   ", enc.word_ids())
print("Attn mask:  ", enc["attention_mask"])

print("\nAgglutination — one stem, several case forms:")
for word in ["Алматы", "Алматыда", "Алматыдан", "Еуразиялық", "экономикалық"]:
    print(f"  {word:15s} → {tokenizer.tokenize(word)}")

batch = tokenizer([["Алматы", "қаласы", "."], ["Президент", "Қасым-Жомарт", "Тоқаев", "Астанада", "сөйледі", "."]],
                  is_split_into_words=True, padding=True)
print("\nPadding a batch of two sentences to the same length:")
for ids, mask in zip(batch["input_ids"], batch["attention_mask"]):
    print("  ", tokenizer.convert_ids_to_tokens(ids), "\n   mask:", mask)
''')

md(r"""
**Input representation.** XLM-R uses a SentencePiece unigram tokenizer (250K-subword vocabulary shared by 100 languages). Each word is split into subwords (`▁` marks a word start); subwords map to integer **token IDs**; `<s>` and `</s>` are added at the ends. In a batch, shorter sequences are **padded** with `<pad>` and the **attention mask** (1 = real token, 0 = padding) tells the model to ignore padding. Sequences longer than `MAX_LENGTH` subwords are **truncated**. **Word IDs** map each subword back to its word, which is needed to align word-level labels.
""")

# ------------------------------------------------------------------------------ Cell 6
code(r'''
# Cell 6 — Label alignment and dataset tokenization
MAX_LENGTH = 256  # maximum subwords per sentence


def tokenize_and_align_labels(examples):
    # No padding here: DataCollatorForTokenClassification pads dynamically to the longest sequence in each batch.
    tokenized_inputs = tokenizer(examples["tokens"], truncation=True, is_split_into_words=True,
                                 max_length=MAX_LENGTH)
    all_labels = []
    for i, labels in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)               # special tokens: ignored by the loss
            elif word_idx != previous_word_idx:
                label_ids.append(labels[word_idx])   # first subword of a word: the word's label
            else:
                label_ids.append(-100)               # other subwords of the same word: ignored
            previous_word_idx = word_idx
        all_labels.append(label_ids)
    tokenized_inputs["labels"] = all_labels
    return tokenized_inputs


tokenized_ds = ds.map(tokenize_and_align_labels, batched=True)
print(tokenized_ds)


def n_subwords(batch):
    return {"n_sub": [len(x) for x in tokenizer(batch["tokens"], is_split_into_words=True)["input_ids"]]}


trunc_rows = []
for split in ds:
    lengths = ds[split].map(n_subwords, batched=True, remove_columns=ds[split].column_names)["n_sub"]
    n_trunc = sum(n > MAX_LENGTH for n in lengths)
    trunc_rows.append({"split": split, "mean_subwords": float(np.mean(lengths)), "p99_subwords": float(np.percentile(lengths, 99)),
                       "max_subwords": max(lengths), "truncated": n_trunc, "truncated_%": 100 * n_trunc / len(lengths)})
display(pd.DataFrame(trunc_rows).round(3))
''')

md(r"""
**Label alignment.** The model predicts one label per subword, but gold labels are per word. The first subword of each word receives the word's label; the remaining subwords and the special tokens receive `-100` and are ignored by the loss and by evaluation. Evaluation is therefore at the **word level**, as in the original dataset. With `MAX_LENGTH = 256` practically no sentence is truncated (table above).
""")

# ------------------------------------------------------------------------------ Cell 7
code(r'''
# Cell 7 — Model: XLM-RoBERTa encoder + linear token-classification head
from transformers import AutoModelForTokenClassification

model = AutoModelForTokenClassification.from_pretrained(
    model_checkpoint, num_labels=num_labels, id2label=id2label, label2id=label2id)
cfg = model.config
n_total = sum(p.numel() for p in model.parameters())
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_head = sum(p.numel() for p in model.classifier.parameters())
architecture = {
    "model": model_checkpoint,
    "layers": cfg.num_hidden_layers, "hidden_size": cfg.hidden_size, "attention_heads": cfg.num_attention_heads,
    "vocab_size": cfg.vocab_size, "max_position_embeddings": cfg.max_position_embeddings,
    "dropout": cfg.hidden_dropout_prob,
    "classifier": f"Linear({cfg.hidden_size} → {num_labels})",
    "total_parameters": n_total, "trainable_parameters": n_trainable, "head_parameters": n_head,
    "loss": "cross-entropy over 51 tags, positions with label -100 ignored",
}
with open("results/architecture.json", "w") as f:
    json.dump(architecture, f, indent=2)
for k, v in architecture.items():
    print(f"{k:>24}: {v:,}" if isinstance(v, int) else f"{k:>24}: {v}")
''')

md(r"""
**Architecture.** Subword IDs → embeddings (token + position) → 12 Transformer encoder layers (multi-head self-attention + feed-forward, hidden size 768) → contextual vector for every subword → dropout → **linear layer 768 → 51** → softmax over tags. Training minimizes token-level **cross-entropy** (positions with label −100 ignored). All parameters are fine-tuned (no freezing); only the classification head is newly initialized, everything else comes from multilingual pretraining.

**Why this model.** A pretrained multilingual encoder has already seen Kazakh and Russian text, so it transfers lexical and morphological knowledge to a low-resource language and to code-switched input; subword tokenization handles agglutinative suffixes and out-of-vocabulary words. Simpler alternatives are measured explicitly: a most-frequent-tag baseline (Cell 10).
""")

# ------------------------------------------------------------------------------ Cell 8
code(r'''
# Cell 8 — Evaluation metrics (seqeval, entity level, exact match)
import numpy as np
from seqeval.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from seqeval.scheme import IOB2


def align_predictions(predictions, label_ids):
    """Logits (or argmax IDs) → lists of tag strings, only at first subwords of words (label != -100)."""
    predictions = np.asarray(predictions)
    if predictions.ndim == 3:
        predictions = np.argmax(predictions, axis=-1)
    y_true, y_pred = [], []
    for pred_row, label_row in zip(predictions, label_ids):
        t, p = [], []
        for p_id, l_id in zip(pred_row, label_row):
            if l_id != -100:
                t.append(label_names[l_id])
                p.append(label_names[p_id])
        y_true.append(t)
        y_pred.append(p)
    return y_true, y_pred


def tag_metrics(y_true, y_pred):
    return {
        "precision": precision_score(y_true, y_pred, zero_division=0),        # micro-average over entities
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),  # every type weighted equally
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_strict": f1_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0),
        "token_accuracy": accuracy_score(y_true, y_pred),                     # word-level, dominated by "O"
    }


def compute_metrics(eval_preds):
    predictions, labels = eval_preds
    return tag_metrics(*align_predictions(predictions, labels))


def logits_to_ids(logits, labels):
    """Keep only the argmax so the evaluation loop does not store N × length × 51 logits."""
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


print("Metrics: entity-level precision / recall / F1 (micro), macro-F1, weighted-F1, strict-IOB2 F1, token accuracy")
''')

md(r"""
**Metrics.** NER is scored at the **entity level with exact match** (seqeval, as in the KazNERD paper): a predicted entity counts as correct only if both its type and its boundaries equal a gold entity.
- **Precision** = correct predicted entities / all predicted entities (how many predictions are right).
- **Recall** = correct predicted entities / all gold entities (how many entities are found).
- **F1** = harmonic mean of precision and recall. **Micro**-F1 pools all entities (dominated by frequent types: CARDINAL, DATE, GPE, PERSON); **macro**-F1 averages per-type F1 so rare types count equally; **weighted**-F1 weights per-type F1 by support.
- **Strict F1** additionally rejects ill-formed IOB2 sequences (an `I-` without a `B-`).
- **Token accuracy** is reported for completeness only: ~85% of words are `O`, so it is high even for a weak model and is not the headline metric.

What these metrics do **not** measure: partial-boundary credit, calibration of confidence scores, performance on other domains (social media, code-switched text — see Module 2) and annotation errors in the gold data.
""")

# ------------------------------------------------------------------------------ Cell 9
code(r'''
# Cell 9 — Sanity check: model before fine-tuning (random classification head), validation set
from transformers import DataCollatorForTokenClassification, Trainer, TrainingArguments

data_collator = DataCollatorForTokenClassification(tokenizer)
SANITY_PATH = "results/sanity_check_untrained_head.json"
if os.path.exists(SANITY_PATH):
    with open(SANITY_PATH) as f:
        print(f"Already computed ({SANITY_PATH}), skipping:\n{f.read()}")
else:
    eval_args = TrainingArguments(output_dir=f"{CKPT_DIR}/sanity", per_device_eval_batch_size=64,
                                  fp16=torch.cuda.is_available(), report_to="none")
    sanity_trainer = Trainer(model=model, args=eval_args, data_collator=data_collator,
                             compute_metrics=compute_metrics, preprocess_logits_for_metrics=logits_to_ids)
    results = sanity_trainer.evaluate(tokenized_ds["validation"])
    sanity = {"experiment": "untrained_head_sanity_check", "split": "validation",
              "sentences": len(tokenized_ds["validation"]),
              **{k.replace("eval_", ""): v for k, v in results.items()}}
    with open(SANITY_PATH, "w") as f:
        json.dump(sanity, f, indent=2)
    print(json.dumps(sanity, indent=2))
    del sanity_trainer
''')

md(r"""
**Sanity check, not zero-shot.** The classification head is randomly initialized, so before fine-tuning the model's F1 must be ≈ 0. This verifies the evaluation pipeline (alignment, metric code) and that scores are not inflated. A real zero-shot setting would be cross-lingual transfer (train on another language, test on Kazakh) — listed as future work.
""")

# ------------------------------------------------------------------------------ Cell 10
code(r'''
# Cell 10 — Baseline: most-frequent tag per word (memorization of the training set)
from collections import Counter, defaultdict

word_tag_counts = defaultdict(Counter)
for tokens, tags in zip(ds["train"]["tokens"], ds["train"]["ner_tags"]):
    for w, t in zip(tokens, tags):
        word_tag_counts[w][t] += 1
lower_tag_counts = defaultdict(Counter)
for w, c in word_tag_counts.items():
    lower_tag_counts[w.lower()].update(c)
mft_exact = {w: label_names[c.most_common(1)[0][0]] for w, c in word_tag_counts.items()}
mft_lower = {w: label_names[c.most_common(1)[0][0]] for w, c in lower_tag_counts.items()}


def mft_predict(tokens):
    """Exact word seen in train → its most frequent tag; else lower-cased word; else O."""
    return [mft_exact.get(w) or mft_lower.get(w.lower(), "O") for w in tokens]


os.makedirs("results/baseline", exist_ok=True)
BASELINE_PRED = {}
baseline_results = {}
for split in ["validation", "test"]:
    y_true = [[label_names[t] for t in tags] for tags in ds[split]["ner_tags"]]
    y_pred = [mft_predict(tokens) for tokens in ds[split]["tokens"]]
    BASELINE_PRED[split] = y_pred
    baseline_results[split] = tag_metrics(y_true, y_pred)
    if split == "test":
        baseline_results["test_per_entity"] = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
with open("results/baseline/most_frequent_tag.json", "w") as f:
    json.dump(baseline_results, f, indent=2, default=float)
display(pd.DataFrame({s: baseline_results[s] for s in ["validation", "test"]}).T.round(4))
print(f"Vocabulary memorized from train: {len(mft_exact):,} words")
''')

md(r"""
**Baseline.** Every word gets the tag it had most often in the training data (unknown words → `O`). It captures pure memorization of entity words without context — e.g. it cannot tell a surname from the same word used as a common noun, and it fails on unseen word forms. It runs on the same test split with the same metric code, so the comparison in Cell 29 is fair. The KazNERD paper also reports CRF and BiLSTM-CNN-CRF baselines; those numbers are cited in the report, not re-measured here.
""")

# ------------------------------------------------------------------------------ Hyperparameters
md(r"""
## Hyperparameter experiments: learning rate × batch size

How do **learning rate** and **batch size** affect fine-tuning in the low-data regime?

**Setup (identical for all runs):**
- Train: 1,000 random training sentences (shuffled with seed 42) — the same subset for every run. Eval: 1,000 random validation sentences. **The test set is not used.**
- AdamW (weight decay 0.01), linear warmup over 10% of steps then linear decay, fp16 on GPU.
- Up to 10 epochs with early stopping (stop when validation F1 has not improved for 2 epochs).
- Each configuration is trained with **3 seeds** (42, 43, 44): tables show mean ± std. Each run starts from a fresh `xlm-roberta-base`.
- Reported metric: best validation F1 over epochs. The best epoch is chosen on the same validation subset, so these numbers are slightly optimistic — equally for all configurations; unbiased numbers come only from the test set (Cell 29).

| # | Learning rate | Batch size | What we test |
|---|---|---|---|
| 1 | 2e-5 | 16 | Default config |
| 2 | 1e-5 | 16 | Lower learning rate |
| 3 | 5e-5 | 16 | Higher learning rate |
| 4 | 1e-4 | 16 | Very high learning rate |
| 5 | 2e-5 | 8 | Smaller batch |
| 6 | 2e-5 | 32 | Larger batch |
| 7 | 5e-5 | 32 | Larger batch + higher LR |

With a fixed number of epochs a smaller batch means **more optimizer steps** (1000/8 = 125 steps per epoch vs 1000/32 ≈ 32), so Cell 19 also plots F1 against optimizer steps.
""")

# ------------------------------------------------------------------------------ Cell 11
code(r'''
# Cell 11 — Experiment framework (fresh model per run, early stopping, several seeds, results to JSON)
import gc
import math
import time

from transformers import TrainerCallback, set_seed

TRAIN_SIZE = 1000
EVAL_SIZE = 1000
MAX_EPOCHS = 10
PATIENCE = 2
WARMUP_FRACTION = 0.1
SEEDS = BUDGET["hp_seeds"]
HP_DIR = "results/hparams_v2"
RERUN = False  # False: finished experiments (JSON files) are not recomputed when the notebook is re-run

train_subset = tokenized_ds["train"].shuffle(seed=SEED).select(range(TRAIN_SIZE))
eval_subset = tokenized_ds["validation"].shuffle(seed=SEED).select(range(EVAL_SIZE))
os.makedirs(HP_DIR, exist_ok=True)


class EarlyStopOnMetric(TrainerCallback):
    """Stops training when the metric has not improved for `patience` evaluations (no checkpoints needed)."""

    def __init__(self, metric="eval_f1", patience=2):
        self.metric, self.patience = metric, patience
        self.best, self.bad_evals = -float("inf"), 0

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        value = (metrics or {}).get(self.metric)
        if value is None:
            return
        if value > self.best:
            self.best, self.bad_evals = value, 0
        else:
            self.bad_evals += 1
            if self.bad_evals >= self.patience:
                control.should_training_stop = True


def warmup_steps_for(n_examples, batch_size, epochs, fraction=WARMUP_FRACTION):
    return int(fraction * math.ceil(n_examples / batch_size) * epochs)


def train_one_seed(name, learning_rate, batch_size, seed, train_dataset, max_epochs):
    set_seed(seed)
    run_model = AutoModelForTokenClassification.from_pretrained(
        model_checkpoint, num_labels=num_labels, id2label=id2label, label2id=label2id)
    args = TrainingArguments(
        output_dir=f"{CKPT_DIR}/{name}/seed{seed}",
        eval_strategy="epoch",
        save_strategy="no",
        learning_rate=learning_rate,
        lr_scheduler_type="linear",
        warmup_steps=warmup_steps_for(len(train_dataset), batch_size, max_epochs),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=64,
        num_train_epochs=max_epochs,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        report_to="none",
        seed=seed,
        data_seed=seed,
    )
    trainer = Trainer(model=run_model, args=args, train_dataset=train_dataset, eval_dataset=eval_subset,
                      data_collator=data_collator, compute_metrics=compute_metrics,
                      preprocess_logits_for_metrics=logits_to_ids,
                      callbacks=[EarlyStopOnMetric("eval_f1", PATIENCE)])
    start = time.time()
    train_output = trainer.train()
    elapsed = time.time() - start

    logs = trainer.state.log_history
    evals = [log for log in logs if "eval_f1" in log]
    best = max(evals, key=lambda log: log["eval_f1"])
    run = {
        "seed": seed,
        "steps": trainer.state.global_step,
        "epochs_run": len(evals),
        "train_loss": train_output.training_loss,
        "train_loss_curve": [[log["step"], log["loss"]] for log in logs if "loss" in log],
        "f1_per_epoch": [e["eval_f1"] for e in evals],
        "step_per_epoch": [e["step"] for e in evals],
        "eval_loss_per_epoch": [e["eval_loss"] for e in evals],
        "best_epoch": evals.index(best) + 1,
        "best_f1": best["eval_f1"],
        "best_precision": best["eval_precision"],
        "best_recall": best["eval_recall"],
        "best_macro_f1": best["eval_macro_f1"],
        "best_f1_strict": best["eval_f1_strict"],
        "final_f1": evals[-1]["eval_f1"],
        "train_time_min": round(elapsed / 60, 2),
    }
    del run_model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return run


def run_experiment(name, learning_rate, batch_size, train_dataset=None,
                   seeds=None, max_epochs=MAX_EPOCHS, out_dir=HP_DIR):
    """Trains one configuration with several seeds; saves per-seed runs and mean ± std to JSON."""
    train_dataset = train_subset if train_dataset is None else train_dataset
    seeds = SEEDS if seeds is None else seeds
    out_path = f"{out_dir}/{name}.json"
    if os.path.exists(out_path) and not RERUN:
        with open(out_path) as f:
            result = json.load(f)
        print(f"=== {name}: already in {out_path} — skipping. "
              f"Best F1 = {result['best_f1_mean']:.4f} ± {result['best_f1_std']:.4f}")
        return result
    print(f"=== {name}: lr={learning_rate}, batch_size={batch_size}, train={len(train_dataset)}, seeds={seeds} ===")
    runs = []
    for seed in seeds:
        run = train_one_seed(name, learning_rate, batch_size, seed, train_dataset, max_epochs)
        runs.append(run)
        print(f"  seed {seed}: best F1 = {run['best_f1']:.4f} (epoch {run['best_epoch']} of {run['epochs_run']}), "
              f"steps = {run['steps']}, {run['train_time_min']} min")
    result = {"name": name, "learning_rate": learning_rate, "batch_size": batch_size,
              "train_size": len(train_dataset), "eval_size": len(eval_subset), "max_epochs": max_epochs,
              "patience": PATIENCE, "warmup_fraction": WARMUP_FRACTION, "seeds": list(seeds), "runs": runs}
    for key in ["best_f1", "best_precision", "best_recall", "best_macro_f1", "best_f1_strict",
                "final_f1", "steps", "epochs_run", "train_time_min"]:
        values = np.array([r[key] for r in runs], dtype=float)
        result[f"{key}_mean"] = float(values.mean())
        result[f"{key}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Best F1: {result['best_f1_mean']:.4f} ± {result['best_f1_std']:.4f} | "
          f"P = {result['best_precision_mean']:.4f}, R = {result['best_recall_mean']:.4f}, "
          f"macro-F1 = {result['best_macro_f1_mean']:.4f} → {out_path}")
    return result


print(f"Device: {env['gpu'] or 'CPU'} | train subset {len(train_subset)}, eval subset {len(eval_subset)}, seeds {SEEDS}")
''')

for n, (name, lr, bs, title) in enumerate([
        ("exp1_baseline", "2e-5", 16, "default config (lr=2e-5, batch=16)"),
        ("exp2_lr1e-5", "1e-5", 16, "lower learning rate (lr=1e-5, batch=16)"),
        ("exp3_lr5e-5", "5e-5", 16, "higher learning rate (lr=5e-5, batch=16)"),
        ("exp4_lr1e-4", "1e-4", 16, "very high learning rate (lr=1e-4, batch=16)"),
        ("exp5_bs8", "2e-5", 8, "smaller batch (lr=2e-5, batch=8)"),
        ("exp6_bs32", "2e-5", 32, "larger batch (lr=2e-5, batch=32)"),
        ("exp7_bs32_lr5e-5", "5e-5", 32, "larger batch + higher learning rate (lr=5e-5, batch=32)")], start=1):
    code(f'# Cell {11 + n} — Experiment {n}: {title}\nexp{n} = run_experiment("{name}", learning_rate={lr}, batch_size={bs})')

# ------------------------------------------------------------------------------ Cell 19
code(r'''
# Cell 19 — Comparison of all configurations (mean ± std over seeds) and training curves
import glob

rows = []
for path in sorted(glob.glob(f"{HP_DIR}/exp*.json")):
    with open(path) as f:
        rows.append(json.load(f))
assert rows, f"No results in {HP_DIR} — run Cells 12–18 first"

cols = ["name", "learning_rate", "batch_size", "best_f1_mean", "best_f1_std", "best_precision_mean",
        "best_recall_mean", "best_macro_f1_mean", "best_f1_strict_mean", "epochs_run_mean", "steps_mean",
        "train_time_min_mean"]
df = pd.DataFrame(rows)[cols].sort_values("best_f1_mean", ascending=False).reset_index(drop=True)
df.to_csv(f"{HP_DIR}/summary.csv", index=False)
display(df.round(4))

fig, axes = plt.subplots(1, 3, figsize=(21, 5.5))
colors = plt.cm.tab10.colors
for i, r in enumerate(rows):
    lab = f"lr={r['learning_rate']:.0e}, bs={r['batch_size']}"
    for j, run in enumerate(r["runs"]):
        axes[0].plot(run["step_per_epoch"], run["f1_per_epoch"], "o-", color=colors[i % 10], alpha=0.6,
                     markersize=3, linewidth=1.2, label=lab if j == 0 else None)
        axes[1].plot(run["step_per_epoch"], run["eval_loss_per_epoch"], "o-", color=colors[i % 10], alpha=0.6,
                     markersize=3, linewidth=1.2, label=lab if j == 0 else None)
axes[0].set(xlabel="Optimizer steps", ylabel="Validation F1", title="Validation F1 vs steps (all seeds)")
axes[1].set(xlabel="Optimizer steps", ylabel="Validation loss", title="Validation loss vs steps (all seeds)")
for ax in axes[:2]:
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
labels = [f"lr={lr:.0e}, bs={bs}" for lr, bs in zip(df["learning_rate"], df["batch_size"])]
means, stds = df["best_f1_mean"].to_numpy(), df["best_f1_std"].to_numpy()
bars = axes[2].barh(labels[::-1], means[::-1], xerr=stds[::-1], capsize=4, color="#4F46E5", alpha=0.85)
for bar, m, s in zip(bars, means[::-1], stds[::-1]):
    axes[2].text(1.02, bar.get_y() + bar.get_height() / 2, f"{m:.3f} ± {s:.3f}", va="center", fontsize=10)
axes[2].set_xlim(0, 1.25)
axes[2].set_xticks(np.arange(0, 1.01, 0.2))
axes[2].set(xlabel=f"Best validation F1 (mean ± std, {len(SEEDS)} seeds)", title="Best F1 by configuration")
axes[2].grid(True, axis="x", alpha=0.3)
for ax in axes:
    ax.title.set_fontweight("bold")
plt.tight_layout()
plt.savefig(f"{HP_DIR}/hparam_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

best_cfg = df.iloc[0]
print(f"Best configuration on 1,000 examples: lr={best_cfg['learning_rate']}, batch={int(best_cfg['batch_size'])}, "
      f"validation F1 = {best_cfg['best_f1_mean']:.4f} ± {best_cfg['best_f1_std']:.4f}")
''')

md(r"""
### Hyperparameter conclusions

**Pilot run v1 (history).** An earlier pilot used a flawed protocol — exactly 3 epochs, no warmup, one seed — and the model was under-trained, so the comparison mostly measured the number of optimizer steps:

| Learning rate | Batch size | Steps | Validation F1 (pilot) |
|---|---|---|---|
| 1e-4 | 16 | 189 | 0.562 |
| 2e-5 | 8 | 375 | 0.511 |
| 5e-5 | 16 | 189 | 0.485 |
| 5e-5 | 32 | 96 | 0.412 |
| 2e-5 | 16 | 189 | 0.291 |
| 1e-5 | 16 | 189 | 0.038 |
| 2e-5 | 32 | 96 | 0.005 |

F1 was still rising at the last epoch in almost every run (under-fitting). This motivated the corrected protocol above: warmup, training to convergence with early stopping, 3 seeds.

**Current protocol (v2).** Numbers are in the table of Cell 19 and in `results/RESULTS.md` (Cell 36). Questions answered there: does the advantage of a high learning rate survive when every configuration converges? Do the mean ± std intervals of the best configurations overlap (if so, the difference is not significant)? On the F1-vs-steps plot, do configurations differ in final quality or only in convergence speed?
""")

# ------------------------------------------------------------------------------ Learning curve
md(r"""
## Learning curve: F1 vs training-set size

The best configurations from Cell 19 (selected automatically in Cell 20) are trained on 1K / 5K / 20K sentences with the same protocol. Subsets are nested (the first N sentences of one shuffled order), the validation subset is the same 1,000 sentences, so the points are comparable. The 1K point is re-run rather than reused so that every point is produced identically.
""")

code(r'''
# Cell 20 — Learning curve: configuration selection and helper
summary_path = f"{HP_DIR}/summary.csv"
top = pd.read_csv(summary_path).sort_values("best_f1_mean", ascending=False).head(BUDGET["curve_configs"])
CURVE_CONFIGS = [(float(r.learning_rate), int(r.batch_size)) for r in top.itertuples()]
CURVE_SEEDS = BUDGET["curve_seeds"]
CURVE_DIR = "results/learning_curve_v2"
os.makedirs(CURVE_DIR, exist_ok=True)
shuffled_train = tokenized_ds["train"].shuffle(seed=SEED)  # same order as the 1,000-sentence subset


def run_on_size(size, k):
    """Trains configuration CURVE_CONFIGS[k] on the first `size` sentences of the shuffled train set."""
    if k >= len(CURVE_CONFIGS):
        print(f"Configuration {'AB'[k]} is not run in profile '{COMPUTE_PROFILE}' — skipping")
        return None
    learning_rate, batch_size = CURVE_CONFIGS[k]
    name = f"curve_n{size}_lr{learning_rate:.0e}_bs{batch_size}"
    return run_experiment(name, learning_rate, batch_size, seeds=CURVE_SEEDS,
                          train_dataset=shuffled_train.select(range(size)), out_dir=CURVE_DIR)


print("Learning-curve configurations (lr, batch):", CURVE_CONFIGS, "| seeds:", CURVE_SEEDS)
''')

for n, (size, k) in enumerate([(1000, 0), (1000, 1), (5000, 0), (5000, 1), (20000, 0), (20000, 1)], start=21):
    code(f"# Cell {n} — {size:,} sentences, configuration {'AB'[k]}\n"
         f"curve_{'ab'[k]}_{size // 1000}k = run_on_size({size}, {k})")

code(r'''
# Cell 27 — F1 vs training-set size
curve_rows = []
for path in glob.glob(f"{CURVE_DIR}/curve_*.json"):
    with open(path) as f:
        curve_rows.append(json.load(f))
assert curve_rows, f"No results in {CURVE_DIR} — run Cells 21–26 first"

curve_df = pd.DataFrame(curve_rows)[["train_size", "learning_rate", "batch_size", "best_f1_mean", "best_f1_std",
                                     "best_macro_f1_mean", "best_macro_f1_std", "steps_mean", "train_time_min_mean"]]
curve_df = curve_df.sort_values(["learning_rate", "batch_size", "train_size"]).reset_index(drop=True)
curve_df.to_csv(f"{CURVE_DIR}/learning_curve.csv", index=False)
display(curve_df.round(4))

fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
for (lr, bs), group in curve_df.groupby(["learning_rate", "batch_size"]):
    for ax, col in [(axes[0], "best_f1"), (axes[1], "best_macro_f1")]:
        ax.errorbar(group["train_size"], group[f"{col}_mean"], yerr=group[f"{col}_std"], fmt="o-",
                    linewidth=2, markersize=7, capsize=4, label=f"lr={lr:.0e}, bs={bs}")
        for x, y in zip(group["train_size"], group[f"{col}_mean"]):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
for ax, title in [(axes[0], "Micro-F1"), (axes[1], "Macro-F1 (rare types weigh equally)")]:
    ax.set_xscale("log")
    ax.set_xticks([1000, 5000, 20000])
    ax.set_xticklabels(["1K", "5K", "20K"])
    ax.set(xlabel="Training sentences", ylabel="Best validation score (mean ± std)", ylim=(0, 1))
    ax.set_title(f"Learning curve — {title}", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{CURVE_DIR}/learning_curve.png", dpi=150, bbox_inches="tight")
plt.show()
''')

# ------------------------------------------------------------------------------ Final model
md(r"""
## Final model: full training set → single test evaluation

- **Configuration:** the best configuration at the largest learning-curve point (20K sentences), selected automatically.
- **Training:** full train set (90,228 sentences); evaluation on the full validation set after every epoch; up to 5 epochs, early stopping with patience 1. **Checkpoint-selection rule:** the epoch with the highest validation F1 is restored at the end.
- **Test set used once, here.** No hyperparameter or checkpoint decision looks at test.
- 3 seeds → mean ± std. The seed-42 model and its test predictions are saved for error analysis and the demo.
- Checkpoints are written after every epoch; if the run is interrupted, re-running the notebook resumes from the last checkpoint.
""")

code(r'''
# Cell 28 — Final training on the full train set and test evaluation (resumable)
import shutil

from transformers import EarlyStoppingCallback
from transformers.trainer_utils import get_last_checkpoint

curve = pd.read_csv(f"{CURVE_DIR}/learning_curve.csv")
curve = curve[curve["train_size"] == curve["train_size"].max()].sort_values("best_f1_mean", ascending=False)
FINAL_LR, FINAL_BS = float(curve.iloc[0]["learning_rate"]), int(curve.iloc[0]["batch_size"])
FINAL_EPOCHS = BUDGET["final_epochs"]
FINAL_SEEDS = BUDGET["final_seeds"]
FINAL_DIR = "results/final"
MODEL_DIR = f"models/final_seed{FINAL_SEEDS[0]}"
os.makedirs(FINAL_DIR, exist_ok=True)
final_config = {"learning_rate": FINAL_LR, "batch_size": FINAL_BS, "max_epochs": FINAL_EPOCHS,
                "early_stopping_patience": 1, "warmup_fraction": WARMUP_FRACTION, "weight_decay": 0.01,
                "optimizer": "AdamW", "scheduler": "linear", "fp16": torch.cuda.is_available(),
                "max_length": MAX_LENGTH, "seeds": FINAL_SEEDS, "selection": "best validation F1 (epoch)",
                "selected_from": f"learning curve, n={int(curve.iloc[0]['train_size'])}"}
with open(f"{FINAL_DIR}/final_config.json", "w") as f:
    json.dump(final_config, f, indent=2)
print("Final configuration:", json.dumps(final_config, indent=2))

full_train, full_val, test_ds = tokenized_ds["train"], tokenized_ds["validation"], tokenized_ds["test"]

for seed in FINAL_SEEDS:
    done = os.path.exists(f"{FINAL_DIR}/final_seed{seed}.json") and (
        seed != FINAL_SEEDS[0] or os.path.exists(f"{FINAL_DIR}/test_predictions_seed{seed}.jsonl"))
    if done and not RERUN:
        print(f"Seed {seed}: results already in {FINAL_DIR} — skipping")
        continue
    ckpt_dir = f"{PROJECT_DIR}/checkpoints_final/seed{seed}"
    last_ckpt = get_last_checkpoint(ckpt_dir) if os.path.isdir(ckpt_dir) else None
    print(f"\n=== Final model, seed {seed} ===", f"resuming from {last_ckpt}" if last_ckpt else "training from scratch")

    set_seed(seed)
    final_model = AutoModelForTokenClassification.from_pretrained(
        model_checkpoint, num_labels=num_labels, id2label=id2label, label2id=label2id)
    args = TrainingArguments(
        output_dir=ckpt_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        learning_rate=FINAL_LR,
        lr_scheduler_type="linear",
        warmup_steps=warmup_steps_for(len(full_train), FINAL_BS, FINAL_EPOCHS),
        per_device_train_batch_size=FINAL_BS,
        per_device_eval_batch_size=64,
        num_train_epochs=FINAL_EPOCHS,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        logging_steps=100,
        report_to="none",
        seed=seed,
        data_seed=seed,
    )
    trainer = Trainer(model=final_model, args=args, train_dataset=full_train, eval_dataset=full_val,
                      data_collator=data_collator, compute_metrics=compute_metrics,
                      preprocess_logits_for_metrics=logits_to_ids,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    train_output = trainer.train(resume_from_checkpoint=last_ckpt)
    wall_time = time.time() - start

    val_metrics = trainer.evaluate(full_val, metric_key_prefix="val")
    test_output = trainer.predict(test_ds, metric_key_prefix="test")
    y_true, y_pred = align_predictions(test_output.predictions, test_output.label_ids)
    run = {
        "seed": seed, **final_config,
        "epochs_run": sum(1 for log in trainer.state.log_history if "eval_f1" in log),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_val_f1": trainer.state.best_metric,
        "resumed_from": last_ckpt,
        "train_runtime_min": round(train_output.metrics.get("train_runtime", wall_time) / 60, 2),
        "gpu": env["gpu"],
        "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
        "num_parameters": trainer.model.num_parameters(),
        "val": val_metrics,
        "test": test_output.metrics,
        "test_per_entity": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
        "log_history": trainer.state.log_history,
    }
    with open(f"{FINAL_DIR}/final_seed{seed}.json", "w") as f:
        json.dump(run, f, indent=2, default=float)
    print(f"Validation F1 = {val_metrics['val_f1']:.4f} | Test: P = {test_output.metrics['test_precision']:.4f}, "
          f"R = {test_output.metrics['test_recall']:.4f}, F1 = {test_output.metrics['test_f1']:.4f}, "
          f"macro-F1 = {test_output.metrics['test_macro_f1']:.4f}")

    if seed == FINAL_SEEDS[0]:
        trainer.save_model(MODEL_DIR)
        tokenizer.save_pretrained(MODEL_DIR)
        with open(f"{FINAL_DIR}/test_predictions_seed{seed}.jsonl", "w", encoding="utf-8") as f:
            for i, (gold, pred) in enumerate(zip(y_true, y_pred)):
                f.write(json.dumps({"id": i, "tokens": ds["test"][i]["tokens"][:len(gold)], "gold": gold, "pred": pred},
                                   ensure_ascii=False) + "\n")
        print(f"Saved model → {MODEL_DIR}/, predictions → {FINAL_DIR}/test_predictions_seed{seed}.jsonl")

    del final_model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    shutil.rmtree(ckpt_dir, ignore_errors=True)  # results saved; intermediate checkpoints are no longer needed
print(f"\nDone: {FINAL_DIR}/final_seed*.json")
''')

code(r'''
# Cell 29 — Results: baseline vs fine-tuned model on the same test split (+ validation, per type, leakage-free subset)
final_runs = []
for path in sorted(glob.glob(f"{FINAL_DIR}/final_seed*.json")):
    with open(path) as f:
        final_runs.append(json.load(f))
assert final_runs, "No final results — run Cell 28 first"
with open("results/baseline/most_frequent_tag.json") as f:
    baseline_results = json.load(f)

metric_keys = ["token_accuracy", "precision", "recall", "f1", "macro_f1", "f1_strict"]
n_test_entities = sum(1 for tags in ds["test"]["ner_tags"] for t in tags if label_names[t].startswith("B-"))


def mean_std(split, key):
    vals = [r[split][f"{split}_{key}"] for r in final_runs]
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


table = []
for split, sentences in [("validation", len(ds["validation"])), ("test", len(ds["test"]))]:
    table.append({"model": "Most-frequent-tag baseline", "split": split, "sentences": sentences,
                  **{k: f"{baseline_results[split][k]:.4f}" for k in metric_keys}})
    short = "val" if split == "validation" else "test"
    row = {"model": f"XLM-R base fine-tuned ({len(final_runs)} seed{'s' if len(final_runs) > 1 else ''})",
           "split": split, "sentences": sentences}
    for k in metric_keys:
        m, s = mean_std(short, k)
        row[k] = f"{m:.4f} ± {s:.4f}" if len(final_runs) > 1 else f"{m:.4f}"
    table.append(row)
results_table = pd.DataFrame(table)
results_table.to_csv(f"{FINAL_DIR}/results_table.csv", index=False)
print(f"Test set: {len(ds['test']):,} sentences, {n_test_entities:,} gold entities")
display(results_table)

per_seed = pd.DataFrame([{"seed": r["seed"], "epochs_run": r["epochs_run"], "best_val_f1": r["best_val_f1"],
                          **{f"test_{k}": r["test"][f"test_{k}"] for k in metric_keys}} for r in final_runs])
per_seed.to_csv(f"{FINAL_DIR}/per_seed.csv", index=False)
display(per_seed.round(4))

# Leakage-free subset: test sentences with no near-duplicate in train
preds42 = [json.loads(line) for line in open(f"{FINAL_DIR}/test_predictions_seed{FINAL_SEEDS[0]}.jsonl", encoding="utf-8")]
gold_all = [[label_names[t] for t in tags] for tags in ds["test"]["ner_tags"]]
clean = set(TEST_CLEAN_IDS)
subset_rows = []
for name, subset in [("all test sentences", range(len(gold_all))), ("no near-duplicate in train", sorted(clean))]:
    subset = list(subset)
    m_model = tag_metrics([preds42[i]["gold"] for i in subset], [preds42[i]["pred"] for i in subset])
    m_base = tag_metrics([gold_all[i] for i in subset], [BASELINE_PRED["test"][i] for i in subset])
    subset_rows.append({"subset": name, "sentences": len(subset), "model_f1 (seed 42)": m_model["f1"],
                        "baseline_f1": m_base["f1"]})
subset_df = pd.DataFrame(subset_rows)
subset_df.to_csv(f"{FINAL_DIR}/leakage_free_test.csv", index=False)
display(subset_df.round(4))

# Per-type F1: model (mean over seeds) vs baseline
skip = {"micro avg", "macro avg", "weighted avg"}
types = [e for e in final_runs[0]["test_per_entity"] if e not in skip]
per_type = pd.DataFrame([{
    "entity": e,
    "support": int(final_runs[0]["test_per_entity"][e]["support"]),
    "model_precision": np.mean([r["test_per_entity"][e]["precision"] for r in final_runs]),
    "model_recall": np.mean([r["test_per_entity"][e]["recall"] for r in final_runs]),
    "model_f1": np.mean([r["test_per_entity"][e]["f1-score"] for r in final_runs]),
    "model_f1_std": np.std([r["test_per_entity"][e]["f1-score"] for r in final_runs], ddof=1) if len(final_runs) > 1 else 0.0,
    "baseline_f1": baseline_results["test_per_entity"].get(e, {}).get("f1-score", 0.0),
} for e in types]).sort_values("model_f1").reset_index(drop=True)
per_type.to_csv(f"{FINAL_DIR}/test_per_entity.csv", index=False)
display(per_type.round(4))

fig, ax = plt.subplots(figsize=(11, 10))
y = np.arange(len(per_type))
ax.barh(y + 0.2, per_type["model_f1"], height=0.4, xerr=per_type["model_f1_std"], capsize=2,
        color="#4F46E5", label="XLM-R fine-tuned")
ax.barh(y - 0.2, per_type["baseline_f1"], height=0.4, color="#F59E0B", label="Most-frequent-tag baseline")
ax.set_yticks(y)
ax.set_yticklabels([f"{e} (n={n:,})" for e, n in zip(per_type["entity"], per_type["support"])])
ax.set(xlim=(0, 1), xlabel="Test F1 per entity type")
ax.set_title("Test F1 by entity type (weakest at the bottom)", fontweight="bold")
ax.legend(loc="lower right")
ax.grid(True, axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(f"{FINAL_DIR}/test_per_entity.png", dpi=150, bbox_inches="tight")
plt.show()
''')

code(r'''
# Cell 30 — Training curves of the final model: training loss, validation loss and validation F1
fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
for i, r in enumerate(final_runs):
    logs = r["log_history"]
    train = [(l["step"], l["loss"]) for l in logs if "loss" in l and "eval_loss" not in l]
    evals = [l for l in logs if "eval_loss" in l and "eval_f1" in l]
    c = plt.cm.tab10.colors[i % 10]
    axes[0].plot(*zip(*train), color=c, alpha=0.5, linewidth=1, label=f"train loss, seed {r['seed']}")
    axes[0].plot([e["step"] for e in evals], [e["eval_loss"] for e in evals], "o--", color=c, linewidth=2,
                 label=f"validation loss, seed {r['seed']}")
    axes[1].plot([e["step"] for e in evals], [e["eval_f1"] for e in evals], "o-", color=c, label=f"micro-F1, seed {r['seed']}")
    axes[1].plot([e["step"] for e in evals], [e["eval_macro_f1"] for e in evals], "s:", color=c, label=f"macro-F1, seed {r['seed']}")
    if r.get("best_checkpoint"):
        best_step = int(str(r["best_checkpoint"]).rstrip("/").split("checkpoint-")[-1])
        axes[1].axvline(best_step, color=c, alpha=0.3, linestyle="--")
axes[0].set(xlabel="Optimizer steps", ylabel="Cross-entropy loss", title="Training vs validation loss")
axes[1].set(xlabel="Optimizer steps", ylabel="Validation score", title="Validation metrics (dashed line = selected checkpoint)")
for ax in axes:
    ax.title.set_fontweight("bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{FINAL_DIR}/training_curves.png", dpi=150, bbox_inches="tight")
plt.show()

for r in final_runs:
    evals = [l for l in r["log_history"] if "eval_f1" in l]
    print(f"seed {r['seed']}: " + " | ".join(f"epoch {int(round(e['epoch']))}: val loss {e['eval_loss']:.4f}, F1 {e['eval_f1']:.4f}" for e in evals))
''')

md(r"""
**Reading the curves.** Training loss falling while validation loss rises would indicate **over-fitting**; both still falling at the last epoch would indicate **under-fitting**. Early stopping on validation F1 and restoring the best epoch guard against over-fitting; the learning curve (Cell 27) shows how much more data would still help. Class imbalance is visible in the gap between micro- and macro-F1.
""")

code(r'''
# Cell 31 — Efficiency: parameters, training time, hardware, memory, inference latency and throughput
from kazner_infer import KazNER

infer = KazNER(MODEL_DIR, device="cuda" if torch.cuda.is_available() else "cpu", max_length=MAX_LENGTH)
sample = [ds["test"][i]["tokens"] for i in range(200)]


def latency_ms(engine, sentences):
    times = []
    for tokens in sentences:
        if engine.device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        engine.predict(tokens)
        if engine.device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times)), float(np.percentile(times, 95))


for tokens in sample[:10]:  # warm-up
    infer.predict(tokens)
lat_med, lat_p95 = latency_ms(infer, sample)
cpu_engine = KazNER(MODEL_DIR, device="cpu", max_length=MAX_LENGTH)
cpu_med, cpu_p95 = latency_ms(cpu_engine, sample[:50])
del cpu_engine

efficiency = {
    "parameters_total": architecture["total_parameters"],
    "model_size_mb_fp32": architecture["total_parameters"] * 4 / 1e6,
    "hardware": env["gpu"] or "CPU",
    "framework": f"PyTorch {env['torch']}, Transformers {env['transformers']}",
    "train_runtime_min_per_seed": [r["train_runtime_min"] for r in final_runs],
    "epochs_run_per_seed": [r["epochs_run"] for r in final_runs],
    "peak_gpu_memory_gb_per_seed": [r["peak_gpu_memory_gb"] for r in final_runs],
    "batch_size": FINAL_BS, "max_length": MAX_LENGTH,
    "test_throughput_sentences_per_s": [r["test"].get("test_samples_per_second") for r in final_runs],
    "latency_ms_batch1_median": lat_med, "latency_ms_batch1_p95": lat_p95, "latency_device": infer.device,
    "cpu_latency_ms_batch1_median": cpu_med, "cpu_latency_ms_batch1_p95": cpu_p95,
    "hparam_runs": len(glob.glob(f"{HP_DIR}/exp*.json")) * len(SEEDS),
    "learning_curve_runs": len(glob.glob(f"{CURVE_DIR}/curve_*.json")) * len(CURVE_SEEDS),
    "final_runs": len(final_runs),
}
with open(f"{FINAL_DIR}/efficiency.json", "w") as f:
    json.dump(efficiency, f, indent=2, default=float)
for k, v in efficiency.items():
    print(f"{k:>34}: {v}")
''')

# ------------------------------------------------------------------------------ Error analysis
md(r"""
## Error analysis (test set, seed-42 model)

Every gold entity without an exact match is assigned one category: **wrong type** (boundaries right, type wrong), **boundary** (type right, boundaries wrong), **boundary + type**, or **missed**. Predicted entities that overlap no gold entity are **spurious** (false positives). We also measure recall for entities **seen** in train, **new word forms** of seen entities (same stems, different endings — e.g. `Алматыда` vs `Алматы`; heuristic: equal first 5 characters of every word) and **unseen** entities, and by entity length. The confusion matrix matches each gold entity to an overlapping prediction (so the diagonal includes boundary errors with the right type) and shows which gold types are predicted as which types; MISSED = no overlapping prediction, SPURIOUS = prediction overlapping no gold entity.
""")

code(r'''
# Cell 32 — Error analysis: error types, confusion matrix, seen/unseen entities, entity length
from seqeval.metrics.sequence_labeling import get_entities

EA_DIR = "results/error_analysis"
os.makedirs(EA_DIR, exist_ok=True)
sents = preds42
STEM_CHARS = 5


def surface(tokens, start, end):
    return " ".join(tokens[start:end + 1])


def stem_key(text):
    return " ".join(w.lower()[:STEM_CHARS] for w in text.split())


train_surfaces, train_stems = set(), set()
for tokens, tags in zip(ds["train"]["tokens"], ds["train"]["ner_tags"]):
    for _, s, e in get_entities([label_names[t] for t in tags]):
        text = surface(tokens, s, e)
        train_surfaces.add(text.lower())
        train_stems.add(stem_key(text))


def novelty(text):
    if text.lower() in train_surfaces:
        return "seen"
    return "new word form" if stem_key(text) in train_stems else "unseen"


def overlaps(a, b):
    return a[1] <= b[2] and b[1] <= a[2]


gold_rows, errors, pairs = [], [], []
for sent in sents:
    toks = sent["tokens"]
    gold, pred = set(get_entities(sent["gold"])), set(get_entities(sent["pred"]))
    for g in gold:
        text = surface(toks, g[1], g[2])
        if g in pred:
            category, p = "correct", g
        else:
            same_span = [p for p in pred if p[1:] == g[1:]]
            over = [p for p in pred if overlaps(p, g)]
            if same_span:
                category, p = "wrong type", same_span[0]
            elif any(p[0] == g[0] for p in over):
                category, p = "boundary", next(p for p in over if p[0] == g[0])
            elif over:
                category, p = "boundary + type", over[0]
            else:
                category, p = "missed", None
        pairs.append((g[0], p[0] if p else "MISSED"))
        row = {"sent_id": sent["id"], "gold_type": g[0], "gold_text": text, "length": g[2] - g[1] + 1,
               "novelty": novelty(text), "category": category, "pred_type": p[0] if p else None,
               "pred_text": surface(toks, p[1], p[2]) if p else None, "sentence": " ".join(toks)}
        gold_rows.append(row)
        if category != "correct":
            errors.append(row)
    for p in pred:
        if not any(overlaps(p, g) for g in gold):
            pairs.append(("SPURIOUS", p[0]))
            errors.append({"sent_id": sent["id"], "gold_type": None, "gold_text": None, "length": p[2] - p[1] + 1,
                           "novelty": None, "category": "spurious", "pred_type": p[0],
                           "pred_text": surface(toks, p[1], p[2]), "sentence": " ".join(toks)})

gold_df, err_df = pd.DataFrame(gold_rows), pd.DataFrame(errors)
err_df.to_csv(f"{EA_DIR}/errors.csv", index=False)

order = ["wrong type", "boundary", "boundary + type", "missed", "spurious"]
cat_counts = err_df["category"].value_counts().reindex(order, fill_value=0)
cat_table = pd.DataFrame({"count": cat_counts, "share_of_errors": cat_counts / cat_counts.sum()})
cat_table.to_csv(f"{EA_DIR}/error_types.csv")
print(f"Gold entities: {len(gold_df):,}; exactly recognized: {(gold_df['category'] == 'correct').mean():.2%}; errors: {len(err_df):,}")
display(cat_table.round(4))

confusions = (err_df[err_df["category"] == "wrong type"].groupby(["gold_type", "pred_type"]).size()
              .sort_values(ascending=False).rename("count").reset_index())
confusions.to_csv(f"{EA_DIR}/type_confusions.csv", index=False)
print("Top-10 type confusions (gold → predicted):")
display(confusions.head(10))


def recall_table(column):
    return gold_df.groupby(column).agg(n=("category", "size"), recall=("category", lambda c: (c == "correct").mean()))


novelty_table = recall_table("novelty").reindex(["seen", "new word form", "unseen"]).dropna()
gold_df["length_bin"] = gold_df["length"].clip(upper=4).map({1: "1", 2: "2", 3: "3", 4: "4+"})
length_table = recall_table("length_bin")
novelty_table.to_csv(f"{EA_DIR}/recall_by_novelty.csv")
length_table.to_csv(f"{EA_DIR}/recall_by_length.csv")
display(novelty_table.round(4))
display(length_table.round(4))

# Confusion matrix over entity types (rows: gold, columns: predicted), normalized by row
types_sorted = list(stats.index)
rows_lab, cols_lab = types_sorted + ["SPURIOUS"], types_sorted + ["MISSED"]
cm = pd.DataFrame(0, index=rows_lab, columns=cols_lab)
for g, p in pairs:
    if g in cm.index and p in cm.columns:
        cm.loc[g, p] += 1
cm.to_csv(f"{EA_DIR}/confusion_matrix_counts.csv")
cm_norm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
fig, ax = plt.subplots(figsize=(14, 12))
im = ax.imshow(cm_norm.to_numpy(), cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(cols_lab)))
ax.set_xticklabels(cols_lab, rotation=90, fontsize=8)
ax.set_yticks(range(len(rows_lab)))
ax.set_yticklabels(rows_lab, fontsize=8)
for i in range(len(rows_lab)):
    for j in range(len(cols_lab)):
        v = cm_norm.iat[i, j]
        if v >= 0.01 and i != len(rows_lab) - 1:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if v > 0.5 else "black")
ax.set(xlabel="Predicted type (MISSED = no overlapping prediction)", ylabel="Gold type (SPURIOUS row = prediction without gold)")
ax.set_title("Entity-type confusion matrix (test, overlap-matched spans, row-normalized)", fontweight="bold")
fig.colorbar(im, fraction=0.03)
plt.tight_layout()
plt.savefig(f"{EA_DIR}/confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
axes[0].bar(cat_table.index, cat_table["count"], color="#4F46E5", alpha=0.85)
axes[0].set_title("Error types", fontweight="bold")
axes[0].tick_params(axis="x", rotation=25)
for ax, tbl, title in [(axes[1], novelty_table, "Recall by entity novelty"), (axes[2], length_table, "Recall by entity length (words)")]:
    bars = ax.bar(tbl.index, tbl["recall"], color="#4F46E5", alpha=0.85)
    for bar, r, n in zip(bars, tbl["recall"], tbl["n"]):
        ax.text(bar.get_x() + bar.get_width() / 2, r + 0.02, f"{r:.3f}\nn={int(n):,}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_title(title, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(f"{EA_DIR}/error_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
''')

code(r'''
# Cell 33 — Qualitative examples: correctly and incorrectly tagged test sentences
def show(sent):
    spans_g = [(t, " ".join(sent["tokens"][s:e + 1])) for t, s, e in get_entities(sent["gold"])]
    spans_p = [(t, " ".join(sent["tokens"][s:e + 1])) for t, s, e in get_entities(sent["pred"])]
    print("  sentence: ", " ".join(sent["tokens"]))
    print("  gold:     ", spans_g)
    print("  predicted:", spans_p)


rng = np.random.default_rng(SEED)
with_entities = [s for s in sents if get_entities(s["gold"]) and 6 <= len(s["tokens"]) <= 25]
correct = [s for s in with_entities if s["gold"] == s["pred"] and len(get_entities(s["gold"])) >= 2]
wrong = [s for s in with_entities if s["gold"] != s["pred"]]
print(f"Fully correct sentences (with entities): {len([s for s in with_entities if s['gold'] == s['pred']]):,} of {len(with_entities):,}")
print("\n=== Correct examples ===")
for i in rng.choice(len(correct), size=min(5, len(correct)), replace=False):
    show(correct[i])
    print()
print("=== Incorrect examples ===")
for i in rng.choice(len(wrong), size=min(8, len(wrong)), replace=False):
    show(wrong[i])
    print()
''')

md(r"""
### Error-analysis conclusions

The automatically generated summary (Cell 36, `results/RESULTS.md`) lists the dominant error category, the most frequent type confusions, and recall for seen vs new-word-form vs unseen entities. Key questions for the report: are errors mostly boundaries, types or misses? Are the confused type pairs genuinely ambiguous in the annotation guidelines (e.g. GPE vs LOCATION, ORGANISATION vs FACILITY)? How much lower is recall on new word forms and unseen entities — the direct measure of how well the model generalizes over Kazakh morphology?
""")

# ------------------------------------------------------------------------------ Module 2
md(r"""
## Module 2: Kazakh–Russian code-switching stress test

Real Kazakh text frequently mixes in Russian words. KazNERD contains clean news language, and no annotated code-switched NER corpus is available, so we build a **synthetic, label-preserving stress test** from the test set:
- **Lexical switching:** common Kazakh function words / adverbs outside entities are replaced by their Russian equivalents from a small hand-written dictionary (e.g. `және → и`, `бірақ → но`, `бүгін → сегодня`).
- **Insertion:** Russian discourse fillers (`ну`, `короче`, `вообще`, ...) are inserted between words, never inside an entity.
- Entity words are never changed, so the gold labels remain valid.

Three levels (clean / light / heavy) are evaluated with the fine-tuned model and the baseline. **Limitation:** this probes robustness to Russian context words only; natural code-switching also includes Russian content words and Russian-language entities, which would require a manually annotated test set (future work). The qualitative part runs the model on real code-switched sentences collected for this project.
""")

code(r'''
# Cell 34 — Module 2: synthetic code-switching stress test (test set) + real code-switched examples
from datasets import Dataset

KK_RU = {"және": "и", "бірақ": "но", "алайда": "однако", "немесе": "или", "үшін": "для", "туралы": "о",
         "бойынша": "по", "арқылы": "через", "кейін": "после", "дейін": "до", "бүгін": "сегодня",
         "кеше": "вчера", "ертең": "завтра", "қазір": "сейчас", "өте": "очень", "сондай-ақ": "также",
         "тағы": "ещё", "барлық": "все", "жаңа": "новый", "үлкен": "большой", "көп": "много",
         "бар": "есть", "жоқ": "нет", "керек": "нужно", "мүмкін": "возможно", "яғни": "то есть",
         "себебі": "потому что", "бұл": "это", "басқа": "другой"}
RU_FILLERS = ["ну", "короче", "вообще", "кстати", "типа", "просто"]
LEVELS = {"clean": (0.0, 0.0), "light": (0.5, 0.05), "heavy": (1.0, 0.15)}  # (substitution rate, insertion rate)
CS_DIR = "results/code_switching"
os.makedirs(CS_DIR, exist_ok=True)


def code_switch(tokens, tags, sub_rate, ins_rate, rng):
    out_t, out_g, n_ru = [], [], 0
    for w, t in zip(tokens, tags):
        if t == 0 and w.lower() in KK_RU and rng.random() < sub_rate:
            ru = KK_RU[w.lower()].split()
            if w[0].isupper():
                ru[0] = ru[0].capitalize()
            out_t += ru
            out_g += [0] * len(ru)
            n_ru += len(ru)
        else:
            out_t.append(w)
            out_g.append(t)
    final_t, final_g = [], []
    for i, (w, t) in enumerate(zip(out_t, out_g)):
        if i > 0 and not label_names[t].startswith("I-") and rng.random() < ins_rate:  # never inside an entity
            final_t.append(rng.choice(RU_FILLERS))
            final_g.append(0)
            n_ru += 1
        final_t.append(w)
        final_g.append(t)
    return final_t, final_g, n_ru


cs_model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR)
cs_trainer = Trainer(model=cs_model, args=TrainingArguments(output_dir=f"{CKPT_DIR}/cs", per_device_eval_batch_size=64,
                                                            fp16=torch.cuda.is_available(), report_to="none"),
                     data_collator=data_collator, compute_metrics=compute_metrics,
                     preprocess_logits_for_metrics=logits_to_ids)
cs_rows = []
for level, (sub_rate, ins_rate) in LEVELS.items():
    rng = np.random.default_rng(SEED)
    new_tokens, new_tags, n_ru, n_words = [], [], 0, 0
    for tokens, tags in zip(ds["test"]["tokens"], ds["test"]["ner_tags"]):
        t, g, k = code_switch(tokens, tags, sub_rate, ins_rate, rng)
        new_tokens.append(t)
        new_tags.append(g)
        n_ru += k
        n_words += len(t)
    cs_ds = Dataset.from_dict({"tokens": new_tokens, "ner_tags": new_tags}).map(tokenize_and_align_labels, batched=True)
    out = cs_trainer.predict(cs_ds, metric_key_prefix="cs")
    base = tag_metrics([[label_names[x] for x in g] for g in new_tags], [mft_predict(t) for t in new_tokens])
    cs_rows.append({"level": level, "substitution_rate": sub_rate, "insertion_rate": ins_rate,
                    "russian_words_%": 100 * n_ru / n_words,
                    "model_f1": out.metrics["cs_f1"], "model_macro_f1": out.metrics["cs_macro_f1"],
                    "baseline_f1": base["f1"]})
    if level == "heavy":
        print("Example (heavy):", " ".join(new_tokens[1]))
cs_df = pd.DataFrame(cs_rows)
cs_df["model_f1_drop"] = cs_df["model_f1"].iloc[0] - cs_df["model_f1"]
cs_df["baseline_f1_drop"] = cs_df["baseline_f1"].iloc[0] - cs_df["baseline_f1"]
cs_df.to_csv(f"{CS_DIR}/stress_test.csv", index=False)
display(cs_df.round(4))

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(cs_df["russian_words_%"], cs_df["model_f1"], "o-", linewidth=2, label="XLM-R fine-tuned")
ax.plot(cs_df["russian_words_%"], cs_df["baseline_f1"], "s--", linewidth=2, label="Most-frequent-tag baseline")
for x, y, lev in zip(cs_df["russian_words_%"], cs_df["model_f1"], cs_df["level"]):
    ax.annotate(lev, (x, y), textcoords="offset points", xytext=(0, 8), ha="center")
ax.set(xlabel="Russian words in test sentences (%)", ylabel="Test F1", ylim=(0, 1))
ax.set_title("Robustness to synthetic Kazakh–Russian code-switching", fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{CS_DIR}/stress_test.png", dpi=150, bbox_inches="tight")
plt.show()

# Real code-switched sentences collected for the project (qualitative; no gold labels)
REAL_CS = ["Мен вчера на работе очень устал болдым", "Бүгін meeting бар, забыла совсем",
           "Жақсы проект получился, молодец!", "Deadline завтра, үлгермеймін деп қорқамын",
           "Алматыда weather жақсы бүгін", "Отчёт дайын, отправляю сейчас",
           "Ұйықтағым келеді, не могу сосредоточиться", "Кофе ішейік, давай встретимся в 3"]
with open(f"{CS_DIR}/real_examples.jsonl", "w", encoding="utf-8") as f:
    for text in REAL_CS:
        r = infer.predict(text)
        print(f"{text}\n   → {[(e['text'], e['type'], round(e['confidence'], 3)) for e in r['entities']]}")
        f.write(json.dumps({"text": text, "entities": r["entities"]}, ensure_ascii=False) + "\n")
del cs_model, cs_trainer
''')

# ------------------------------------------------------------------------------ Demo + export
md(r"""
## Live demo

The same inference code (`kazner_infer.py`) is used here, in the command-line tool (`predict.py`) and in the web app (`app/app.py`). Replace `TEXT` with any sentence, e.g. one provided by the instructor. The output shows every step: word segmentation → subword tokens → token IDs and attention mask → predicted tag and confidence per word → grouped entities.
""")

code(r'''
# Cell 35 — Live demo: tokenization, prediction and confidence for any input text
TEXT = "Президент Қасым-Жомарт Тоқаев өз Жолдауында бейбіт шерулер ұйымдастыруға рұқсат беруді тапсырды."


def demo(text):
    r = infer.predict(text)
    print("Input:          ", text)
    print("Words:          ", r["words"])
    print("Subword tokens: ", r["subword_tokens"])
    print("Token IDs:      ", r["input_ids"])
    print("Attention mask: ", r["attention_mask"])
    print("\nWord-level predictions:")
    for w, lab, sc in zip(r["words"], r["labels"], r["scores"]):
        print(f"  {w:22s} {lab:18s} {sc:.3f}")
    print("\nEntities:")
    for e in r["entities"]:
        print(f"  {e['text']:35s} {e['type']:15s} confidence {e['confidence']:.3f}")
    return r


_ = demo(TEXT)
''')

code(r'''
# Cell 36 — Export: results summary (results/RESULTS.md) and model card (models/final_seed42/README.md)
with open(f"{FINAL_DIR}/efficiency.json") as f:
    eff = json.load(f)
hp = pd.read_csv(f"{HP_DIR}/summary.csv")
cv = pd.read_csv(f"{CURVE_DIR}/learning_curve.csv")


def fmt(split, key):
    m, s = mean_std(split, key)
    return f"{m:.4f} ± {s:.4f}" if len(final_runs) > 1 else f"{m:.4f}"


def md_table(frame, index=False):
    """Markdown table: integers without decimals, learning rate in scientific notation, other floats with 4 decimals."""
    out = frame.copy()
    for c in out.columns:
        col = out[c]
        if c == "learning_rate":
            out[c] = col.map(lambda v: f"{v:.0e}")
        elif pd.api.types.is_float_dtype(col):
            whole = col.dropna().apply(lambda v: float(v).is_integer()).all()
            out[c] = col.map(lambda v: "" if pd.isna(v) else (f"{v:.0f}" if whole else f"{v:.4f}"))
    return out.to_markdown(index=index)


worst = per_type.head(5)
best_hp = hp.iloc[0]
lines = [
    "# KazNER-CS — results summary (generated by Cell 36)",
    "",
    f"Environment: {env['gpu'] or 'CPU'}, PyTorch {env['torch']}, Transformers {env['transformers']}; profile `{COMPUTE_PROFILE}`.",
    "",
    f"## Test set (KazNERD official test split, {len(ds['test']):,} sentences, "
    f"{n_test_entities:,} entities; entity-level exact match, seqeval)",
    "",
    results_table.to_markdown(index=False),
    "",
    "## Leakage-free test subset (no near-duplicate in train)",
    "",
    md_table(subset_df),
    "",
    "## Hyperparameter experiments (1,000 train sentences, validation subset, mean ± std over seeds)",
    "",
    md_table(hp[["learning_rate", "batch_size", "best_f1_mean", "best_f1_std", "best_macro_f1_mean", "steps_mean"]]),
    "",
    f"Best: lr = {best_hp['learning_rate']}, batch = {int(best_hp['batch_size'])}, F1 = {best_hp['best_f1_mean']:.4f} ± {best_hp['best_f1_std']:.4f}.",
    "",
    "## Learning curve (validation subset)",
    "",
    md_table(cv[["train_size", "learning_rate", "batch_size", "best_f1_mean", "best_f1_std", "best_macro_f1_mean"]]),
    "",
    f"## Final model: lr = {FINAL_LR}, batch = {FINAL_BS}, seeds {FINAL_SEEDS}",
    "",
    f"- Test micro-F1 {fmt('test', 'f1')}, macro-F1 {fmt('test', 'macro_f1')}, precision {fmt('test', 'precision')}, recall {fmt('test', 'recall')}.",
    f"- Validation micro-F1 {fmt('val', 'f1')}.",
    f"- Baseline (most-frequent tag) test F1 {baseline_results['test']['f1']:.4f}, macro-F1 {baseline_results['test']['macro_f1']:.4f}.",
    f"- Weakest types (test F1): " + ", ".join(f"{e} {f:.3f} (n={n})" for e, f, n in zip(worst['entity'], worst['model_f1'], worst['support'])) + ".",
    "",
    "## Error analysis (seed 42)",
    "",
    md_table(cat_table, index=True),
    "",
    "Top type confusions:",
    "",
    md_table(confusions.head(10)),
    "",
    "Recall by entity novelty:",
    "",
    md_table(novelty_table, index=True),
    "",
    "## Module 2: code-switching stress test",
    "",
    md_table(cs_df),
    "",
    "## Efficiency",
    "",
    "\n".join(f"- {k}: {v}" for k, v in eff.items()),
]
with open("results/RESULTS.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

card = f"""---
language: [kk]
license: cc-by-4.0
library_name: transformers
pipeline_tag: token-classification
base_model: xlm-roberta-base
datasets: [issai/KazNERD]
tags: [ner, kazakh, xlm-roberta, token-classification]
---

# KazNER-CS: Kazakh NER (XLM-RoBERTa base fine-tuned on KazNERD)

Token-classification model that tags Kazakh text with 25 entity types (IOB2, 51 tags).

## Results (KazNERD test split, entity-level exact match, seqeval)

| Metric | Value |
|---|---|
| Micro-F1 | {fmt('test', 'f1')} |
| Precision | {fmt('test', 'precision')} |
| Recall | {fmt('test', 'recall')} |
| Macro-F1 | {fmt('test', 'macro_f1')} |
| Most-frequent-tag baseline F1 | {baseline_results['test']['f1']:.4f} |

Mean ± std over seeds {FINAL_SEEDS}; this checkpoint is seed {FINAL_SEEDS[0]} (test F1 {final_runs[0]['test']['test_f1']:.4f}).

## Training

xlm-roberta-base, AdamW, lr {FINAL_LR}, batch {FINAL_BS}, linear warmup 10% + linear decay, weight decay 0.01,
up to {FINAL_EPOCHS} epochs with early stopping on validation F1, max length {MAX_LENGTH} subwords, fp16, {env['gpu'] or 'CPU'}.
Labels are assigned to the first subword of each word.

## Usage

```python
from transformers import pipeline
ner = pipeline("token-classification", model="<this-model-id>", aggregation_strategy="first")
ner("Президент Қасым-Жомарт Тоқаев Астанада сөйледі.")
```

## Limitations

Trained on news/TV text: lower quality on social media and code-switched Kazakh–Russian text (see the stress test in the project
repository); rare entity types (e.g. NON_HUMAN, ADAGE, CONTACT) have few training examples and lower F1.

## Data and license

KazNERD (Yeshpanov, Khassanov, Varol; LREC 2022), CC BY 4.0. Base model xlm-roberta-base (MIT).
"""
with open(f"{MODEL_DIR}/README.md", "w", encoding="utf-8") as f:
    f.write(card)
print(open("results/RESULTS.md", encoding="utf-8").read())
print(f"\nModel card → {MODEL_DIR}/README.md")
''')

md(r"""
## Conclusion

The numbers for the conclusion are collected automatically in `results/RESULTS.md`. Summary of what this notebook establishes: (1) how learning rate and batch size affect fine-tuning when every configuration is trained to convergence, with seed variance; (2) how quality scales with data (learning curve); (3) the final test score of fine-tuned XLM-R compared with a memorization baseline on the same split, with a leakage-free variant; (4) where the model fails — error categories, type confusions, rare types, unseen word forms; (5) how robust it is to Russian words in Kazakh text.

**Limitations.** Single dataset and domain (news); synthetic code-switching only; the seen/unseen split uses a stem heuristic, not a morphological analyzer; KazNERD paper baselines are cited, not re-run.

**Next steps.** A manually annotated code-switched test set and code-switching data augmentation; morphology-aware augmentation (generating case forms of entities); `xlm-roberta-large` and Kazakh-specific encoders; cross-lingual transfer from Russian NER.
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f"Wrote {OUT}: {len(cells)} cells")
