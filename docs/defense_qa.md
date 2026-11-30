# Defense preparation: questions and answers

Short answers to the instructor's example questions, specific to this project. Numbers are not repeated here — take
them from `results/RESULTS.md` after the run so every figure you say is a measured one.

**1. What is the task; how are inputs and targets represented?**
Named entity recognition as sequence labeling. Input: a Kazakh sentence as a list of words. Target: one IOB2 tag per
word from 51 tags (O + B-/I- for 25 types). In the model, words become subword token IDs; the word's tag ID is placed
on its first subword and the other subwords get −100 (ignored).

**2. How was the dataset collected, labeled, cleaned and split?**
KazNERD: Kazakh news/TV text, manually annotated by the ISSAI team following written guidelines, CC BY 4.0. It is
already tokenized and clean, so we only read the files. We keep the official 80/10/10 split (90,228 / 11,167 / 11,307
sentences) so results are comparable with the paper.

**3. How did you prevent leakage between train / validation / test?**
The test set is used once, after choosing hyperparameters and the checkpoint on validation only. We measured exact
and near-duplicate sentences across splits (Cell 4) and additionally report test F1 only on test sentences with no
near-duplicate in train (Cell 29). If that score is close to the full-test score, memorized duplicates do not inflate
the result.

**4. What does your tokenizer do? Token IDs, padding, truncation, attention masks.**
XLM-R SentencePiece unigram tokenizer, 250K subwords shared across 100 languages. It splits words into subwords
(`▁` marks a word start), maps them to integer IDs and adds `<s>`/`</s>`. Batches are padded dynamically to the longest
sequence with `<pad>`; the attention mask is 1 for real tokens and 0 for padding so attention ignores padding.
Sequences longer than 256 subwords are truncated; the longest KazNERD sentence has 71 words, and Cell 6 reports how many sentences (if any) are affected. Word IDs map subwords back
to words for label alignment.

**5. Explain the architecture and its main components.**
Embeddings (token + position) → 12 Transformer encoder layers (multi-head self-attention, feed-forward, residual
connections, layer norm; hidden size 768, 12 heads) → contextual vector per subword → dropout → linear layer 768 → 51
→ softmax. About 278M parameters, all fine-tuned; only the classification head is newly initialized.

**6. Why this architecture instead of a simpler baseline?**
NER needs context: the same word can be a surname or a common noun, and a type depends on neighbours. A pretrained
multilingual encoder brings knowledge of Kazakh and Russian from pretraining and handles unseen word forms through
subwords — important for an agglutinative low-resource language. We measured the simpler alternative: the
most-frequent-tag baseline on the same test split (Cell 29), and the KazNERD paper reports CRF and BiLSTM-CNN-CRF.

**7. Which loss and optimizer, and why?**
Token-level cross-entropy over the 51 tags (positions with −100 ignored) — the standard loss for multi-class
classification of each token. AdamW (Adam with decoupled weight decay 0.01), linear warmup over 10% of steps then
linear decay — the standard, stable recipe for fine-tuning transformers; warmup prevents large destructive updates at
the start, which matters especially for high learning rates.

**8. What do the learning curves show? How do you spot over/under-fitting?**
Training curves (Cell 30): training loss and validation loss vs steps, validation F1 per epoch. Over-fitting: training
loss keeps falling while validation loss rises / validation F1 drops. Under-fitting: both still improving at the end.
The pilot run was under-fitted (F1 still rising at epoch 3), so we added warmup, more epochs with early stopping and
restore the best epoch. The data learning curve (Cell 27) shows how F1 grows with 1K → 5K → 20K sentences.

**9. Precision vs recall vs F1?**
Precision: share of predicted entities that are correct. Recall: share of gold entities that were found. F1: harmonic
mean, high only when both are high. Entity level, exact match: an entity counts only if type and both boundaries match.

**10. Why macro / micro / weighted F1? What does the confusion matrix reveal?**
Micro-F1 pools all entities, so frequent types (CARDINAL, DATE, GPE, PERSON) dominate — it is the headline metric and
the one used in the paper. Macro-F1 averages per-type F1, so rare types weigh equally and weak classes become visible.
Weighted-F1 weights per-type F1 by support. The confusion matrix (Cell 32) shows which gold types are predicted as which
other types, and how many entities are missed or spurious — e.g. confusions between semantically close types such as
GPE vs LOCATION or ORGANISATION vs FACILITY.

**11. Which checkpoint was selected, and how was the test set kept out of selection?**
Hyperparameters: best mean validation F1 on 1,000 sentences, then the best configuration at the 20K point of the
learning curve. Checkpoint: the epoch with the highest validation F1 (`load_best_model_at_end`, early stopping with
patience 1). The test set is evaluated only after that, once per seed. Recorded in `results/final/final_config.json`
and `final_seed*.json` (`best_checkpoint`, `best_val_f1`).

**12. Training time, hardware, inference latency?**
`results/final/efficiency.json`: GPU (RTX 4080 SUPER), training minutes per seed, peak GPU memory, test throughput,
median and p95 latency per sentence on GPU and on CPU, parameter count, number of runs.

**13. Show where the training config, evaluation code and checkpoint are defined.**
Training loop and arguments: Cell 11 (`train_one_seed`) and Cell 28 (final model). Metrics: Cell 8 (`tag_metrics`,
`compute_metrics`). Final configuration: `results/final/final_config.json`. Checkpoint: `models/final_seed42/`. Inference:
`kazner_infer.py`. Map of everything: `docs/pipeline.md`.

**14. Give a model failure and how you would investigate it.**
Take a real example from Cell 33 or `results/error_analysis/errors.csv` (e.g. a boundary error on a long ORGANISATION
name or a wrong type between GPE and LOCATION). Investigation: check the annotation guidelines for whether the gold
label is consistent; look at how often the entity string or its stem appears in train (seen / new form / unseen);
inspect per-word probabilities in the demo (low confidence = uncertainty); check similar training examples; then fix
via more data for that type, augmentation (case forms), or a larger model.

**15. What do your metrics not measure?**
Partial matches (a nearly correct boundary scores zero), calibration of confidence, performance outside news text,
natural code-switching (our stress test is synthetic), and errors in the gold annotation.

**16. What is Module 2 / code-switching?**
Kazakh speakers often mix in Russian. With no annotated code-switched NER corpus, we built a label-preserving stress
test: Kazakh function words outside entities are replaced by Russian equivalents and Russian fillers are inserted
(never inside an entity), at light and heavy levels, and compared the F1 drop of the model and the baseline (Cell 34).
Limitation: real code-switching also has Russian content words and entities — future work is a manually annotated set.

**17. Why is token accuracy so high?**
About 80% of words are `O` (Cell 3), so predicting `O` almost everywhere already gives high token accuracy. That is why the
headline metric is entity-level F1.

**18. Why 3 seeds?**
With small training sets, results vary with initialization of the head and data order. Reporting mean ± std shows
whether a difference between configurations is larger than this run-to-run variation.
