---
title: KazNER-CS
emoji: 🏷️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
license: mit
---

# KazNER-CS — Kazakh named entity recognition demo

XLM-RoBERTa base fine-tuned on KazNERD (25 entity types, IOB2 tagging). Enter a Kazakh sentence to see the recognized
entities, their confidence, the per-word tags and the subword tokens produced by the XLM-R tokenizer.

Model: the `model/` folder in this Space (or the Hub model set in the `MODEL_ID` variable).
Code and experiments: see the project repository.

Data: KazNERD (Yeshpanov, Khassanov, Varol; LREC 2022), CC BY 4.0.
