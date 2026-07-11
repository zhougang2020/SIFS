"""Evaluate clean cross-modal retrieval mAP for a DAPH or adapted SIFS model."""

from __future__ import annotations

import argparse
import json

from sifs.config import load_config
from sifs.metrics import evaluate_cross_modal
from sifs.models import load_model_checkpoint
from sifs.runtime import create_loaders, create_model
from sifs.utils import resolve_device, set_reproducible_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mirflickr25k.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--bit", type=int, choices=(16, 32, 64))
    parser.add_argument("--device")
    parser.add_argument("--data-root")
    parser.add_argument("--manifest")
    parser.add_argument("--map-at", type=int)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.bit:
        config.model.bit = args.bit
    if args.device:
        config.training.device = args.device
    if args.data_root:
        config.data.root = args.data_root
    if args.manifest:
        config.data.manifest = args.manifest
    if args.map_at:
        config.training.map_at = args.map_at
    config.validate()
    set_reproducible_seed(config.training.seed)
    device = resolve_device(config.training.device)
    loaders = create_loaders(config)
    model = create_model(config, text_dimension=loaders.text_dimension, initialize_backbones=False)
    load_model_checkpoint(
        model,
        args.checkpoint,
        strict=config.model.checkpoint_strict,
        map_location="cpu",
    )
    model.to(device)
    result = evaluate_cross_modal(
        model, loaders.query, loaders.database, device, config.training.map_at
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

