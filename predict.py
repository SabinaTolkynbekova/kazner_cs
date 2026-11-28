"""Command-line inference for KazNER-CS.

Examples:
    python predict.py "Президент Қасым-Жомарт Тоқаев Астанада сөйледі."
    python predict.py --file sentences.txt --json > predictions.jsonl
    python predict.py --model models/final_seed42 --show-tokens "Алматыда weather жақсы бүгін"
"""
import argparse
import json
import sys

from kazner_infer import KazNER


def main():
    parser = argparse.ArgumentParser(description="Kazakh named entity recognition (XLM-R fine-tuned on KazNERD)")
    parser.add_argument("text", nargs="?", help="Sentence to tag (omit to use --file or stdin)")
    parser.add_argument("--file", help="Text file with one sentence per line")
    parser.add_argument("--model", default="models/final_seed42", help="Local model folder or Hugging Face Hub id")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--json", action="store_true", help="Print one JSON object per sentence")
    parser.add_argument("--show-tokens", action="store_true", help="Also print subword tokens and per-word tags")
    args = parser.parse_args()

    if args.text:
        sentences = [args.text]
    elif args.file:
        with open(args.file, encoding="utf-8") as f:
            sentences = [line.strip() for line in f if line.strip()]
    else:
        sentences = [line.strip() for line in sys.stdin if line.strip()]

    ner = KazNER(args.model, device=args.device)
    for sentence in sentences:
        result = ner.predict(sentence)
        if args.json:
            print(json.dumps({"text": sentence, "entities": result["entities"]}, ensure_ascii=False))
            continue
        print(sentence)
        if args.show_tokens:
            print("  subwords:", " ".join(result["subword_tokens"]))
            for word, label, score in zip(result["words"], result["labels"], result["scores"]):
                print(f"    {word:22s} {label:18s} {score:.3f}")
        for e in result["entities"] or []:
            print(f"  {e['text']:35s} {e['type']:15s} {e['confidence']:.3f}")
        if not result["entities"]:
            print("  (no entities)")


if __name__ == "__main__":
    main()
