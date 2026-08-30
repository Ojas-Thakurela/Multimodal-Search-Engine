"""SearchEngine: load a fine-tuned/base CLIP model + FAISS index and query it."""

import argparse
import json

import faiss
import numpy as np
from PIL import Image

from mmse.data import build_prompts, load_class_names
from mmse.model import encode_images, encode_texts, get_device, load_clip


class SearchEngine:
    def __init__(self, model, processor, device, index, items, model_name):
        self.model = model
        self.processor = processor
        self.device = device
        self.index = index
        self.items = items
        self.model_name = model_name

        assert index.ntotal == len(items), (
            f"FAISS index has {index.ntotal} vectors but metadata has {len(items)} items"
        )

        self.class_names = load_class_names()
        self.class_prompts = build_prompts(self.class_names)
        self.class_prompt_embeds = encode_texts(
            self.model, self.processor, self.class_prompts, self.device
        )

    @classmethod
    def from_paths(cls, model_name_or_path, index_path, meta_path, device=None):
        device = get_device(device)
        model, processor = load_clip(model_name_or_path, device)
        index = faiss.read_index(str(index_path))
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return cls(model, processor, device, index, meta["items"], meta.get("model"))

    def _format_results(self, scores, indices):
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            item = self.items[idx]
            results.append({"path": item["path"], "label": item["label"], "score": float(score)})
        return results

    def search_by_text(self, query: str, k: int = 12):
        query_embed = encode_texts(self.model, self.processor, [query], self.device)
        scores, indices = self.index.search(query_embed, k)
        return self._format_results(scores, indices)

    def search_by_image(self, image: Image.Image, k: int = 12):
        query_embed = encode_images(self.model, self.processor, [image], self.device)
        scores, indices = self.index.search(query_embed, k)
        return self._format_results(scores, indices)

    def zero_shot_classify(self, image: Image.Image, top_k: int = 5):
        image_embed = encode_images(self.model, self.processor, [image], self.device)
        logit_scale = self.model.logit_scale.exp().item()
        logits = logit_scale * (image_embed @ self.class_prompt_embeds.T)[0]
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        top_idx = np.argsort(-probs)[:top_k]
        return [(self.class_names[i], float(probs[i])) for i in top_idx]


def main():
    parser = argparse.ArgumentParser(description="Ad-hoc text search against a Food101 index.")
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--model", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--index", type=str, default="index/food101.index")
    parser.add_argument("--meta", type=str, default="index/food101_meta.json")
    args = parser.parse_args()

    engine = SearchEngine.from_paths(args.model, args.index, args.meta)
    results = engine.search_by_text(args.query, args.k)
    for r in results:
        print(f"{r['score']:.4f}  {r['label']:20s}  {r['path']}")


if __name__ == "__main__":
    main()
