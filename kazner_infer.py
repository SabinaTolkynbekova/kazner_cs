"""Inference utilities for KazNER-CS.

One implementation shared by the notebook demo (Cell 35), the command-line tool (predict.py)
and the web demo (app/app.py), so the deployed code path is the one that was tested.

Pipeline: raw text -> word segmentation (regex, punctuation split off as in KazNERD)
-> XLM-R SentencePiece subword tokenization -> forward pass -> softmax over 51 IOB2 labels
-> label of the first subword of each word -> IOB2 spans grouped into entities.
"""
import re

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

# Words (letters/digits, with inner hyphens or apostrophes, e.g. "Қасым-Жомарт") or single punctuation marks.
WORD_RE = re.compile(r"\w+(?:[-'’]\w+)*|[^\w\s]", re.UNICODE)


def split_words(text):
    """Segment raw text into word tokens the same way KazNERD is tokenized (punctuation is separate)."""
    return WORD_RE.findall(text)


def group_entities(words, labels, scores):
    """Group word-level IOB2 labels into entity spans (an I- tag without a matching B- starts a new entity)."""
    spans, cur = [], None
    for i, (word, label, score) in enumerate(zip(words, labels, scores)):
        continues = label.startswith("I-") and cur is not None and cur["type"] == label[2:]
        if continues:
            cur["end"] = i
            cur["words"].append(word)
            cur["scores"].append(score)
            continue
        if cur is not None:
            spans.append(cur)
            cur = None
        if label != "O":
            cur = {"type": label[2:], "start": i, "end": i, "words": [word], "scores": [score]}
    if cur is not None:
        spans.append(cur)
    return [{"text": " ".join(s["words"]), "type": s["type"], "start": s["start"], "end": s["end"],
             "confidence": sum(s["scores"]) / len(s["scores"])} for s in spans]


class KazNER:
    """Loads a fine-tuned token-classification model (local folder or Hugging Face Hub id) and tags text."""

    def __init__(self, model_path, device=None, max_length=256):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForTokenClassification.from_pretrained(model_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.max_length = max_length

    @torch.no_grad()
    def predict(self, text_or_words):
        words = split_words(text_or_words) if isinstance(text_or_words, str) else list(text_or_words)
        empty = {"words": [], "labels": [], "scores": [], "entities": [], "subword_tokens": [],
                 "input_ids": [], "attention_mask": [], "word_ids": []}
        if not words:
            return empty
        enc = self.tokenizer(words, is_split_into_words=True, truncation=True,
                             max_length=self.max_length, return_tensors="pt")
        word_ids = enc.word_ids(0)
        logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits[0]
        probs = logits.float().softmax(dim=-1).cpu()

        labels, scores, seen = [], [], set()
        for position, word_id in enumerate(word_ids):
            if word_id is None or word_id in seen:  # special tokens and non-first subwords
                continue
            seen.add(word_id)
            score, label_id = probs[position].max(dim=-1)
            labels.append(self.id2label[int(label_id)])
            scores.append(float(score))

        kept = words[:len(labels)]  # words beyond max_length are cut by truncation
        return {
            "words": kept,
            "labels": labels,
            "scores": scores,
            "entities": group_entities(kept, labels, scores),
            "subword_tokens": self.tokenizer.convert_ids_to_tokens(enc["input_ids"][0]),
            "input_ids": enc["input_ids"][0].tolist(),
            "attention_mask": enc["attention_mask"][0].tolist(),
            "word_ids": word_ids,
        }
