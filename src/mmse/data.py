"""Food101 loading, prompt templating, and subsampling to a manifest file."""

import argparse
import json
import random
from pathlib import Path

from torch.utils.data import Dataset

PROMPT_TEMPLATE = "a photo of {}, a type of food."

# The bare "food101" repo id no longer resolves with recent `datasets`/`huggingface_hub`
# versions; the dataset now lives under the `ethz` namespace on the Hub.
HF_DATASET_ID = "ethz/food101"

_CLASS_NAMES_CACHE = None


def load_class_names() -> list[str]:
    """Return the 101 Food101 class names (e.g. 'apple_pie')."""
    global _CLASS_NAMES_CACHE
    if _CLASS_NAMES_CACHE is None:
        from datasets import load_dataset_builder

        builder = load_dataset_builder(HF_DATASET_ID)
        _CLASS_NAMES_CACHE = builder.info.features["label"].names
    return _CLASS_NAMES_CACHE


def class_name_to_prompt(class_name: str) -> str:
    return PROMPT_TEMPLATE.format(class_name.replace("_", " "))


def build_prompts(class_names: list[str]) -> list[str]:
    """Single source of truth for prompt text, used by training and zero-shot classification."""
    return [class_name_to_prompt(name) for name in class_names]


def subsample_and_materialize(
    split: str, n_per_class: int, out_dir: Path, seed: int = 42
) -> list[dict]:
    """Load `split` of Food101, take up to `n_per_class` images per class, save each
    as a JPEG under out_dir/images/<class_name>/<i>.jpg, and write a manifest.jsonl.
    Returns the manifest as a list of dicts.
    """
    from datasets import load_dataset

    class_names = load_class_names()
    ds = load_dataset(HF_DATASET_ID, split=split)

    rng = random.Random(seed)
    indices_by_label: dict[int, list[int]] = {}
    for i, label in enumerate(ds["label"]):
        indices_by_label.setdefault(label, []).append(i)

    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for label_id, indices in indices_by_label.items():
        class_name = class_names[label_id]
        rng.shuffle(indices)
        chosen = indices[:n_per_class]
        class_dir = images_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for j, idx in enumerate(chosen):
            example = ds[idx]
            image = example["image"].convert("RGB")
            path = class_dir / f"{split}_{j}.jpg"
            image.save(path, format="JPEG")
            manifest.append(
                {
                    "path": str(path),
                    "label": class_name,
                    "label_id": label_id,
                    "caption": class_name_to_prompt(class_name),
                }
            )

    manifest_path = out_dir / f"manifest_{'train' if split == 'train' else 'index'}.jsonl"
    # Note: the `ethz/food101` Hub dataset only exposes 'train' and 'validation' splits
    # (no 'test' split) — 'validation' is used as the held-out search gallery.
    with open(manifest_path, "w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row) + "\n")

    return manifest


def load_manifest(manifest_path: str | Path) -> list[dict]:
    rows = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class FoodCaptionDataset(Dataset):
    """Reads a manifest.jsonl and lazily loads (PIL.Image, caption, label_id) triples."""

    def __init__(self, manifest_path: str | Path):
        from PIL import Image

        self._Image = Image
        self.rows = load_manifest(manifest_path)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        image = self._Image.open(row["path"]).convert("RGB")
        return image, row["caption"], row["label_id"]


def _collate(batch):
    images, captions, label_ids = zip(*batch)
    return list(images), list(captions), list(label_ids)


def main():
    parser = argparse.ArgumentParser(description="Subsample Food101 and materialize to disk.")
    parser.add_argument("--split", choices=["train", "validation"], required=True)
    parser.add_argument("--n-per-class", type=int, default=30)
    parser.add_argument("--out", type=str, default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out)
    manifest = subsample_and_materialize(args.split, args.n_per_class, out_dir, args.seed)
    print(f"Wrote {len(manifest)} images from split='{args.split}' to {out_dir}")


if __name__ == "__main__":
    main()
