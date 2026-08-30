# Multimodal Search Engine

Image <-> text search over the [Food101](https://huggingface.co/datasets/food101) dataset, built on a
fine-tuned CLIP model, a FAISS vector index, and a Streamlit UI.

- **Model**: CLIP (`openai/clip-vit-base-patch32`), fine-tuned on Food101 image/class-prompt pairs
  (e.g. `"a photo of sushi, a type of food."`) using a symmetric contrastive (InfoNCE) loss.
  By default only the projection layers + temperature are trained, which is fast on CPU.
- **Vector DB**: FAISS (`IndexFlatIP` over L2-normalized embeddings = cosine similarity).
- **UI**: Streamlit app with text-to-image search and image-to-image/text (zero-shot classification) search.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Pipeline

Run these from the repo root, in order:

```bash
# 1. Materialize a subsample of Food101 to disk (downloads the dataset via Hugging Face `datasets`)
python -m mmse.data --split train --n-per-class 30 --out data/processed
python -m mmse.data --split validation --n-per-class 20 --out data/processed

# 2. Fine-tune CLIP (projection-only, CPU-friendly default; ~minutes on CPU for the defaults above)
python -m mmse.train --manifest data/processed/manifest_train.jsonl

# 3. Build the FAISS index over the held-out (validation-split) images using the fine-tuned model
python -m mmse.build_index --manifest data/processed/manifest_index.jsonl --model models/clip-food101-finetuned

# 4. Launch the app
streamlit run app/streamlit_app.py
```

### Fast path (skip fine-tuning)

You can build the index directly from the pretrained base model and get a working
zero-shot demo:

```bash
python -m mmse.build_index --manifest data/processed/manifest_index.jsonl --model openai/clip-vit-base-patch32
```

### Scaling up (GPU available)

- Increase `--n-per-class` in step 1 (up to the full ~750 train / ~250 validation images per class).
- Pass `--train-mode full` to `mmse.train` to fine-tune the entire model instead of just the
  projection layers, and lower `--lr` (e.g. `5e-6`) accordingly.

## Verifying the pipeline

```bash
python scripts/smoke_test.py
```

This runs a tiny end-to-end pass (a handful of images, a few training steps, a small index,
and a self-similarity search check) to confirm every stage works before committing to the
full dataset / longer training run.

## Project layout

```
src/mmse/
  data.py         # Food101 loading, prompt templating, subsampling to manifest files
  model.py        # shared CLIP loading + embedding helpers
  train.py        # fine-tuning CLI
  build_index.py  # FAISS index-building CLI
  search.py       # SearchEngine (text/image search + zero-shot classification)
app/streamlit_app.py
scripts/smoke_test.py
```
