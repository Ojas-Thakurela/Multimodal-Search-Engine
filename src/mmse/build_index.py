"""Build a FAISS flat inner-product index over Food101 image embeddings."""

import argparse
import json
from pathlib import Path

import faiss
from PIL import Image

from mmse.data import load_manifest
from mmse.model import encode_images, get_device, load_clip


def build_index(manifest_path, model_name, device, batch_size):
    rows = load_manifest(manifest_path)
    images = [Image.open(row["path"]).convert("RGB") for row in rows]

    model, processor = load_clip(model_name, device)
    embeddings = encode_images(model, processor, images, device, batch_size=batch_size)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    items = [
        {"path": row["path"], "label": row["label"], "label_id": row["label_id"]}
        for row in rows
    ]
    meta = {"model": model_name, "dim": dim, "count": len(items), "items": items}
    return index, meta


def main():
    parser = argparse.ArgumentParser(description="Build a FAISS index over Food101 images.")
    parser.add_argument("--manifest", type=str, default="data/processed/manifest_index.jsonl")
    parser.add_argument("--model", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--output-index", type=str, default="index/food101.index")
    parser.add_argument("--output-meta", type=str, default="index/food101_meta.json")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = get_device(args.device)
    index, meta = build_index(args.manifest, args.model, device, args.batch_size)

    output_index = Path(args.output_index)
    output_meta = Path(args.output_meta)
    output_index.parent.mkdir(parents=True, exist_ok=True)
    output_meta.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(output_index))
    with open(output_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Indexed {meta['count']} images (dim={meta['dim']}) -> {output_index}")


if __name__ == "__main__":
    main()
