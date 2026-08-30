"""Tiny end-to-end pipeline check: a handful of images, one training step,
a small FAISS index, and a self-similarity search sanity check.

No GPU required. Run from the repo root after `pip install -e .`:
    python scripts/smoke_test.py
"""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRATCH = ROOT / "scratch_smoke_test"


def run(cmd):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True)

    py = sys.executable

    # 1. Materialize a tiny dataset (train + index/validation slices).
    run([py, "-m", "mmse.data", "--split", "train", "--n-per-class", "2", "--out", str(SCRATCH)])
    run([py, "-m", "mmse.data", "--split", "validation", "--n-per-class", "2", "--out", str(SCRATCH)])

    train_manifest = SCRATCH / "manifest_train.jsonl"
    index_manifest = SCRATCH / "manifest_index.jsonl"
    assert train_manifest.exists() and index_manifest.exists()

    n_lines = sum(1 for _ in open(train_manifest, encoding="utf-8"))
    assert n_lines == 2 * 101, f"expected 202 train rows, got {n_lines}"
    print(f"OK: {n_lines} train rows materialized")

    # 2. Tiny training run.
    output_dir = SCRATCH / "model"
    run(
        [
            py,
            "-m",
            "mmse.train",
            "--manifest",
            str(train_manifest),
            "--output-dir",
            str(output_dir),
            "--epochs",
            "1",
            "--max-steps",
            "5",
            "--batch-size",
            "8",
            "--log-every",
            "1",
        ]
    )
    assert (output_dir / "model.safetensors").exists() or (output_dir / "pytorch_model.bin").exists()
    assert (output_dir / "training_log.json").exists()
    print("OK: training smoke test completed and checkpoint saved")

    # 3. Build a tiny index.
    index_path = SCRATCH / "food101.index"
    meta_path = SCRATCH / "food101_meta.json"
    run(
        [
            py,
            "-m",
            "mmse.build_index",
            "--manifest",
            str(index_manifest),
            "--model",
            str(output_dir),
            "--output-index",
            str(index_path),
            "--output-meta",
            str(meta_path),
        ]
    )
    assert index_path.exists() and meta_path.exists()
    print("OK: tiny index built")

    # 4. Self-similarity + text search sanity check.
    sys.path.insert(0, str(ROOT / "src"))
    from mmse.search import SearchEngine
    from PIL import Image
    import json

    engine = SearchEngine.from_paths(str(output_dir), str(index_path), str(meta_path))
    items = json.loads(meta_path.read_text(encoding="utf-8"))["items"]
    probe = items[0]
    probe_image = Image.open(probe["path"]).convert("RGB")
    results = engine.search_by_image(probe_image, k=1)
    assert results[0]["path"] == probe["path"], "self-similarity check failed"
    assert results[0]["score"] > 0.99, f"expected ~1.0 self-similarity, got {results[0]['score']}"
    print("OK: self-similarity check passed")

    text_results = engine.search_by_text("food", k=3)
    assert len(text_results) == 3
    print("OK: text search returned results")

    print("\nAll smoke tests passed.")
    shutil.rmtree(SCRATCH)


if __name__ == "__main__":
    main()
