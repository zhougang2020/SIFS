"""Run post-hoc SIFS robust adaptation from a pretrained DAPH checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from sifs.config import load_config
from sifs.metrics import evaluate_cross_modal
from sifs.runtime import create_loaders, create_model, load_checkpoint_if_configured
from sifs.trainer import SIFSTrainer
from sifs.utils import atomic_torch_save, resolve_device, set_reproducible_seed, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mirflickr25k.yaml")
    parser.add_argument("--checkpoint", help="Pretrained no-defense DAPH checkpoint")
    parser.add_argument("--resume", help="Resume a SIFS training checkpoint")
    parser.add_argument("--bit", type=int, choices=(16, 32, 64))
    parser.add_argument("--device")
    parser.add_argument("--data-root")
    parser.add_argument("--manifest", help="JSONL manifest filename or absolute path")
    parser.add_argument("--output-dir")
    parser.add_argument("--force-anchors", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.checkpoint:
        config.model.checkpoint = args.checkpoint
    if args.bit:
        config.model.bit = args.bit
    if args.device:
        config.training.device = args.device
    if args.data_root:
        config.data.root = args.data_root
    if args.manifest:
        config.data.manifest = args.manifest
    if args.output_dir:
        config.training.output_dir = args.output_dir
    config.training.output_dir = config.training.output_dir.format(bit=config.model.bit)
    config.validate()

    set_reproducible_seed(config.training.seed)
    device = resolve_device(config.training.device)
    loaders = create_loaders(config, sifs_adaptation=True)
    model = create_model(config, text_dimension=loaders.text_dimension, initialize_backbones=False)
    base_checkpoint = load_checkpoint_if_configured(model, config)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    trainer = SIFSTrainer(
        model,
        optimizer,
        config,
        sample_count=len(loaders.train_dataset),
        device=device,
        use_daph_objective=True,
    )
    output_dir = Path(config.training.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.prepare_anchor_bank(
        loaders.anchors,
        output_dir / "anchor_bank.pt",
        force=args.force_anchors,
    )
    daph_state = (
        base_checkpoint.get("daph_objective")
        if isinstance(base_checkpoint, dict)
        else None
    )
    trainer.initialize_daph_objective(loaders.anchors, daph_state)

    start_epoch = 0
    history = []
    best_map = float("-inf")
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=False)
        start_epoch = trainer.load_training_state(resume, loaders.train.generator)
        history = resume.get("history")
        best_map = resume.get("best_metric")
        if not isinstance(history, list) or best_map is None:
            raise ValueError(
                "Resume checkpoint is missing embedded history or best_metric."
            )
        if history and int(history[-1].get("epoch", -1)) != start_epoch:
            raise ValueError("Resume checkpoint history does not end at its saved epoch.")
        best_map = float(best_map)

    history_path = output_dir / "history.json"
    for epoch in range(start_epoch, config.training.epochs):
        training = trainer.train_epoch(loaders.train, epoch)
        record = {"epoch": epoch + 1, "training": training}
        print(
            f"epoch {epoch + 1:03d}/{config.training.epochs:03d} "
            f"loss={training['total']:.6f}"
        )
        if (epoch + 1) % config.training.evaluate_every == 0:
            retrieval = evaluate_cross_modal(
                trainer.model,
                loaders.query,
                loaders.database,
                device,
                config.training.map_at,
            )
            record["retrieval"] = retrieval
            print(
                f"  I->T mAP={retrieval['image_to_text_map']:.4f}  "
                f"T->I mAP={retrieval['text_to_image_map']:.4f}"
            )
            if retrieval["mean_map"] > best_map:
                best_map = retrieval["mean_map"]
        history.append(record)
        if record.get("retrieval", {}).get("mean_map") == best_map:
            atomic_torch_save(
                trainer.checkpoint_payload(
                    epoch,
                    loaders.train.generator,
                    history=history,
                    best_metric=best_map,
                ),
                output_dir / "best.pt",
            )
        atomic_torch_save(
            trainer.checkpoint_payload(
                epoch,
                loaders.train.generator,
                history=history,
                best_metric=best_map,
            ),
            output_dir / "latest.pt",
        )
        write_json(history, history_path)


if __name__ == "__main__":
    main()
