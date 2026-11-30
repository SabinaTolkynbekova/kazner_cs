# Deployment

**Deployed:** model [Sabi01/kazner-cs-model](https://huggingface.co/Sabi01/kazner-cs-model) ·
demo [Sabi01/kazner-cs](https://huggingface.co/spaces/Sabi01/kazner-cs) (Gradio, ZeroGPU, Space variables
`MODEL_ID=Sabi01/kazner-cs-model`, `HOST=0.0.0.0`).

## 1. Local

```bash
pip install -r app/requirements.txt
python app/app.py                      # web demo on http://127.0.0.1:7860
python predict.py "Алматыда жаңа мектеп ашылды."
```
The app looks for the model in `app/model/`, then `models/final_seed42/`, or uses the `MODEL_ID` environment variable
(a local path or a Hugging Face Hub id). On a remote server use `HOST=0.0.0.0 python app/app.py` and open port 7860,
or forward it over SSH: `ssh -L 7860:127.0.0.1:7860 user@server`.

## 2. Publish the model on the Hugging Face Hub (web interface, no token needed)

1. Create a free account on huggingface.co → **New model** (e.g. `kazner-cs-xlmr-base`), license CC BY 4.0.
2. **Files → Add file → Upload files**: upload everything inside `models/final_seed42/`
   (`config.json`, `model.safetensors`, tokenizer files, `README.md` — the model card with the measured results).
3. The model can then be loaded anywhere with `KazNER("<username>/kazner-cs-xlmr-base")`.

## 3. Web demo as a Hugging Face Space

1. huggingface.co → **New Space** → SDK **Gradio**, hardware **ZeroGPU** (free tier; CPU basic needs PRO).
   `app.py` decorates inference with `@spaces.GPU`; `app/requirements.txt` pins `torch>=2.8` (ZeroGPU requirement).
2. Upload the files of `app/` (`app.py`, `requirements.txt`, `README.md`) and `kazner_infer.py` from the repository
   root into the Space root.
3. Model: a Space holds at most 1 GB, so the 1.1 GB checkpoint is published as a model repository (step 2) and the
   Space loads it through the variable **MODEL_ID** = `Sabi01/kazner-cs-model` (Settings → Variables and secrets).
   Upload from the server: `hf auth login`, then `hf upload Sabi01/kazner-cs-model models/final_seed42 . --repo-type model`.
4. The Space builds and starts automatically; CPU latency per sentence is reported in
   `results/final/efficiency.json` (`cpu_latency_ms_batch1_median`).

## 4. Git repository

```bash
git init
git add .gitignore README.md requirements.txt run_on_server.sh tools/ 01_baseline.ipynb
git commit -m "Notebook: data loading, tokenization, baselines, experiments, final training"
git add kazner_infer.py predict.py app/
git commit -m "Inference module, CLI and Gradio demo"
git add docs/
git commit -m "Documentation: pipeline, dataset card, deployment, defense Q&A"
git add results/ 01_baseline_executed.ipynb
git commit -m "Results of the full run on RTX 4080 SUPER"
git branch -M main
git remote add origin https://github.com/<username>/kazner-cs.git
git push -u origin main
```
`models/`, `checkpoints*/`, `data/kaznerd/` and `.venv/` are excluded by `.gitignore` (large or regenerable).
No credentials or tokens are used anywhere in the project.
