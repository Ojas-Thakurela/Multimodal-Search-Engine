"""Shared CLIP loading + embedding helpers.

train.py, build_index.py, and search.py all import this module so that
embeddings are always produced identically regardless of caller.
"""

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor


def get_device(requested: str | None = None) -> str:
    if requested:
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_clip(model_name_or_path: str, device: str) -> tuple[CLIPModel, CLIPProcessor]:
    """Load a CLIP model + processor from either a hub id or a local checkpoint dir
    (a local dir produced by `save_pretrained` looks identical to a hub repo)."""
    model = CLIPModel.from_pretrained(model_name_or_path)
    processor = CLIPProcessor.from_pretrained(model_name_or_path)
    model.to(device)
    model.eval()
    return model, processor


def _extract_features(outputs) -> torch.Tensor:
    """`CLIPModel.get_image_features`/`get_text_features` return a plain tensor on
    some transformers versions and a `BaseModelOutputWithPooling` (with the
    projected embedding in `.pooler_output`) on others — normalize both here."""
    if torch.is_tensor(outputs):
        return outputs
    return outputs.pooler_output


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.clip(norms, a_min=1e-12, a_max=None)
    return x / norms


@torch.no_grad()
def encode_images(model, processor, images, device: str, batch_size: int = 32) -> np.ndarray:
    all_embeds = []
    for i in range(0, len(images), batch_size):
        batch = images[i : i + batch_size]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        feats = _extract_features(model.get_image_features(**inputs))
        all_embeds.append(feats.detach().cpu().numpy().astype(np.float32))
    embeds = np.concatenate(all_embeds, axis=0)
    return l2_normalize(embeds)


@torch.no_grad()
def encode_texts(model, processor, texts, device: str, batch_size: int = 64) -> np.ndarray:
    all_embeds = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        inputs = processor(
            text=batch, return_tensors="pt", padding=True, truncation=True
        ).to(device)
        feats = _extract_features(model.get_text_features(**inputs))
        all_embeds.append(feats.detach().cpu().numpy().astype(np.float32))
    embeds = np.concatenate(all_embeds, axis=0)
    return l2_normalize(embeds)
