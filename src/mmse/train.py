"""Fine-tune CLIP on Food101 (image, class-prompt) pairs with a symmetric
contrastive (InfoNCE) loss, using HF's built-in `return_loss=True` path.

Default mode freezes both encoder backbones and trains only the projection
layers + logit_scale, which is CPU-feasible; pass --train-mode full to
unfreeze everything (recommended only with a GPU and a much smaller LR).
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from mmse.data import FoodCaptionDataset, _collate
from mmse.model import get_device, load_clip


def set_trainable(model, mode: str):
    if mode == "projection":
        for param in model.parameters():
            param.requires_grad_(False)
        for param in model.visual_projection.parameters():
            param.requires_grad_(True)
        for param in model.text_projection.parameters():
            param.requires_grad_(True)
        model.logit_scale.requires_grad_(True)
    elif mode == "full":
        for param in model.parameters():
            param.requires_grad_(True)
    else:
        raise ValueError(f"Unknown train mode: {mode}")


def train(args):
    device = get_device(args.device)
    model, processor = load_clip(args.base_model, device)
    set_trainable(model, args.train_mode)

    dataset = FoodCaptionDataset(args.manifest)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=_collate,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    total_steps = len(loader) * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    scheduler = None
    if args.warmup_steps > 0:
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=total_steps
        )

    max_logit_scale = math.log(100.0)

    log = {"steps": []}
    step = 0
    running_loss = 0.0
    running_count = 0

    model.train()
    for epoch in range(args.epochs):
        epoch_losses = []
        for images, captions, _label_ids in loader:
            inputs = processor(
                text=captions,
                images=images,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(device)

            outputs = model(**inputs, return_loss=True)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            with torch.no_grad():
                model.logit_scale.clamp_(0, max_logit_scale)

            loss_val = loss.item()
            epoch_losses.append(loss_val)
            running_loss += loss_val
            running_count += 1
            step += 1

            if step % args.log_every == 0:
                avg = running_loss / running_count
                print(f"epoch {epoch} step {step} loss {avg:.4f}")
                log["steps"].append({"step": step, "epoch": epoch, "loss": avg})
                running_loss = 0.0
                running_count = 0

            if args.max_steps is not None and step >= args.max_steps:
                break

        epoch_avg = sum(epoch_losses) / max(len(epoch_losses), 1)
        print(f"== epoch {epoch} avg loss {epoch_avg:.4f} ==")
        log.setdefault("epochs", []).append({"epoch": epoch, "avg_loss": epoch_avg})

        if args.max_steps is not None and step >= args.max_steps:
            break

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    with open(output_dir / "training_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    print(f"Saved fine-tuned model to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune CLIP on Food101.")
    parser.add_argument("--manifest", type=str, default="data/processed/manifest_train.jsonl")
    parser.add_argument("--base-model", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--output-dir", type=str, default="models/clip-food101-finetuned")
    parser.add_argument("--train-mode", choices=["projection", "full"], default="projection")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="1e-4 default for projection mode; use ~5e-6 for --train-mode full",
    )
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    train(args)


if __name__ == "__main__":
    main()
