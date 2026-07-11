"""Train the no-defense cross-modal DAPH model used to initialize SIFS."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from sifs.config import load_config
from sifs.daph import DAPHOriginalObjective
from sifs.metrics import evaluate_cross_modal
from sifs.runtime import create_loaders, create_model
from sifs.trainer import move_text_batch
from sifs.utils import atomic_torch_save, resolve_device, set_reproducible_seed, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mirflickr25k.yaml")
    parser.add_argument("--bit", type=int, choices=(16, 32, 64))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device")
    parser.add_argument("--data-root")
    parser.add_argument("--manifest")
    parser.add_argument("--output-dir", default="./checkpoints/daph")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.bit:
        config.model.bit = args.bit
    if args.epochs:
        config.training.epochs = args.epochs
    if args.device:
        config.training.device = args.device
    if args.data_root:
        config.data.root = args.data_root
    if args.manifest:
        config.data.manifest = args.manifest
    config.validate()

    set_reproducible_seed(config.training.seed)
    device = resolve_device(config.training.device)
    loaders = create_loaders(config)
    model = create_model(config, text_dimension=loaders.text_dimension, initialize_backbones=True).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    daph = config.daph
    objective = DAPHOriginalObjective(
        len(loaders.train_dataset),
        config.model.bit,
        alpha=daph.alpha,
        gamma=daph.gamma,
        independence_weight=daph.independence_weight,
        balance_weight=daph.balance_weight,
    ).to(device)
    output_dir = Path(args.output_dir).expanduser().resolve() / f"{config.model.bit}bit"
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_map = float("-inf")

    for epoch in range(config.training.epochs):
        model.train()
        total = 0.0
        batches = 0
        for batch in loaders.train:
            images = batch["image"].to(device, non_blocking=True).float()
            text = move_text_batch(batch, device)
            labels = batch["label"].to(device, non_blocking=True).float()
            indices = batch["anchor_index"].to(device).long()
            image_hash, text_hash = model(images, text)
            values = objective(image_hash, text_hash, labels, indices)
            optimizer.zero_grad(set_to_none=True)
            values.total.backward()
            optimizer.step()
            total += float(values.total.detach())
            batches += 1
        objective.update_binary_codes()
        record = {
            "epoch": epoch + 1,
            "training_loss": total / max(batches, 1),
        }
        retrieval = None
        if (epoch + 1) % config.training.evaluate_every == 0:
            retrieval = evaluate_cross_modal(
                model, loaders.query, loaders.database, device, config.training.map_at
            )
            record["retrieval"] = retrieval
        history.append(record)
        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "daph_objective": objective.state_dict(),
            "config": config.to_dict(),
        }
        atomic_torch_save(checkpoint, output_dir / "latest.pt")
        if retrieval is not None and retrieval["mean_map"] > best_map:
            best_map = retrieval["mean_map"]
            atomic_torch_save(checkpoint, output_dir / "best.pt")
        write_json(history, output_dir / "history.json")
        message = (
            f"epoch {epoch + 1:03d}/{config.training.epochs:03d} "
            f"loss={record['training_loss']:.6f}"
        )
        if retrieval is not None:
            message += (
                f" I->T={retrieval['image_to_text_map']:.4f}"
                f" T->I={retrieval['text_to_image_map']:.4f}"
            )
        print(message)


if __name__ == "__main__":
    main()
