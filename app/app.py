"""KazNER-CS web demo (Gradio). Runs locally or as a Hugging Face Space.

Local:   python app/app.py                      (uses models/final_seed42)
Space:   upload app.py, kazner_infer.py, requirements.txt, README.md and the model folder as `model/`,
         or set the Space variable MODEL_ID to a Hugging Face Hub model id.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))  # repository root, where kazner_infer.py lives

# ZeroGPU (free Hugging Face tier): a real GPU is attached only inside functions decorated with @spaces.GPU.
# Locally (no `spaces` package) the decorator does nothing and the app runs on CPU or a local GPU.
try:
    import spaces  # must be imported before torch initialises CUDA
    GPU = spaces.GPU
except ImportError:
    def GPU(fn):
        return fn

import gradio as gr  # noqa: E402

from kazner_infer import KazNER  # noqa: E402


def resolve_model_path():
    if os.environ.get("MODEL_ID"):
        return os.environ["MODEL_ID"]
    for candidate in [os.path.join(HERE, "model"), os.path.join(os.path.dirname(HERE), "models", "final_seed42")]:
        if os.path.isdir(candidate):
            return candidate
    raise FileNotFoundError("No model found: set MODEL_ID or put the trained model in app/model or models/final_seed42")


MODEL_PATH = resolve_model_path()
ner = KazNER(MODEL_PATH)

EXAMPLES = [
    "Президент Қасым-Жомарт Тоқаев өз Жолдауында бейбіт шерулер ұйымдастыруға рұқсат беруді тапсырды.",
    "Қазақстандық аниматор Қанат Нұртазин шеберлігімен әлемді мойындатқан.",
    "« Сондай-ақ мұғалімдерді күштеп газет-журналдарға жаздыруға тыйым салынады » , — деді Сенаттың вице-спикері Бектас Бекназаров.",
    "Тап осы жерде, сол кездегі 46-ншы балалар үйінде Әлия Молдағұлова тәрбиеленген.",
    "Алматыда weather жақсы бүгін",
    "Бүгін meeting бар, забыла совсем",
]


@GPU
def analyze(text):
    result = ner.predict(text or "")
    words, spans = result["words"], {e["start"]: e for e in result["entities"]}
    highlighted, i = [], 0
    while i < len(words):
        if i > 0:
            highlighted.append((" ", None))
        if i in spans:
            e = spans[i]
            highlighted.append((e["text"], e["type"]))
            i = e["end"] + 1
        else:
            highlighted.append((words[i], None))
            i += 1
    table = [[e["text"], e["type"], round(e["confidence"], 3)] for e in result["entities"]]
    tags = [[w, lab, round(s, 3)] for w, lab, s in zip(words, result["labels"], result["scores"])]
    tokens = " ".join(result["subword_tokens"])
    return highlighted, table, tags, tokens


with gr.Blocks(title="KazNER-CS — Kazakh NER") as demo:
    gr.Markdown(
        "# KazNER-CS: named entity recognition for Kazakh\n"
        "XLM-RoBERTa base fine-tuned on KazNERD (25 entity types, IOB2). "
        "Type a Kazakh (or Kazakh–Russian) sentence and press **Recognize**.")
    text = gr.Textbox(lines=3, label="Input text", placeholder="Kazakh sentence…")
    button = gr.Button("Recognize", variant="primary")
    highlighted = gr.HighlightedText(label="Entities", combine_adjacent=False)
    entities = gr.Dataframe(headers=["Entity", "Type", "Confidence"], label="Entities with confidence")
    with gr.Accordion("Model internals: per-word tags and subword tokens", open=False):
        word_tags = gr.Dataframe(headers=["Word", "Predicted tag", "Probability"], label="Per-word predictions")
        subwords = gr.Textbox(label="XLM-R SentencePiece subword tokens")
    gr.Examples(EXAMPLES, inputs=text)
    button.click(analyze, inputs=text, outputs=[highlighted, entities, word_tags, subwords])
    text.submit(analyze, inputs=text, outputs=[highlighted, entities, word_tags, subwords])

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HOST", os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")), server_port=int(os.environ.get("PORT", 7860)))
