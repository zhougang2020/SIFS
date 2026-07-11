"""Validate a SIFS JSONL manifest and report its retrieval splits."""

from __future__ import annotations

import argparse
from pathlib import Path

from sifs.data import SIFSDataset, load_arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="Path to manifest.jsonl")
    parser.add_argument("--query-size", type=int)
    parser.add_argument("--train-size", type=int)
    args = parser.parse_args()

    manifest = Path(args.manifest).expanduser().resolve()
    bundle = load_arrays(
        "jsonl_manifest",
        manifest.parent,
        file_name=manifest.name,
    )
    split_kwargs = {}
    if bundle.manifest_splits is None:
        if args.query_size is None or args.train_size is None:
            parser.error("--query-size and --train-size are required when split is omitted")
        split_kwargs = {"query_size": args.query_size, "train_size": args.train_size}
    train = SIFSDataset(bundle, "train", **split_kwargs)
    query = SIFSDataset(bundle, "query", **split_kwargs)
    database = SIFSDataset(bundle, "database", **split_kwargs)
    print(f"manifest: {manifest}")
    print(f"samples: {bundle.num_samples}")
    print(f"labels: {bundle.labels.shape[1]}")
    print(f"train/query/database: {len(train)}/{len(query)}/{len(database)}")


if __name__ == "__main__":
    main()

