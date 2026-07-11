"""PyTorch dataset views over validated, shared cross-modal arrays."""

from __future__ import annotations

import operator
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate

from .io import DataBundle


@dataclass(frozen=True)
class SplitIndices:
    """Global sample indices for the three retrieval partitions."""

    train: np.ndarray
    query: np.ndarray
    database: np.ndarray

    def for_split(self, split: str) -> np.ndarray:
        try:
            return {"train": self.train, "query": self.query, "database": self.database}[
                split
            ]
        except KeyError as exc:
            raise ValueError(
                f"Unknown split {split!r}; expected 'train', 'query', or 'database'."
            ) from exc


def make_split_indices(
    num_samples: int,
    *,
    query_size: int,
    train_size: int,
) -> SplitIndices:
    """Create the deterministic split used by the reference implementation.

    The query set is the final ``query_size`` samples.  The retrieval database
    contains every preceding sample, and train is the first ``train_size``
    members of that database.  Consequently, train is a subset of database and
    query is disjoint from both.
    """

    for name, value in (
        ("num_samples", num_samples),
        ("query_size", query_size),
        ("train_size", train_size),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value}.")

    database_size = int(num_samples) - int(query_size)
    if database_size <= 0:
        raise ValueError(
            f"query_size ({query_size}) must be smaller than num_samples ({num_samples})."
        )
    if train_size > database_size:
        raise ValueError(
            f"train_size ({train_size}) exceeds database size ({database_size})."
        )

    database = np.arange(database_size, dtype=np.int64)
    train = database[: int(train_size)]
    query = np.arange(database_size, int(num_samples), dtype=np.int64)
    for indices in (train, query, database):
        indices.setflags(write=False)
    return SplitIndices(train=train, query=query, database=database)


class SIFSDataset(Dataset[dict[str, object]]):
    """An index-only view over a :class:`~sifs.data.io.DataBundle`.

    No modality array is subsetted or copied during construction.  Raw images
    are converted lazily from NCHW byte/[0,255] storage to ``float32`` in
    ``[0, 1]``.  ``train_transform`` is used only for train; ``eval_transform``
    is shared by query and database.  Transforms receive a CHW tensor.

    ``anchor_index`` is the sample's local position in this split, suitable for
    indexing a cache built by iterating the same split.  ``global_index`` is its
    row in the original arrays.
    """

    def __init__(
        self,
        bundle: DataBundle,
        split: str,
        *,
        query_size: int | None = None,
        train_size: int | None = None,
        split_indices: SplitIndices | None = None,
        train_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
        eval_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        if split not in {"train", "query", "database"}:
            raise ValueError(
                f"Unknown split {split!r}; expected 'train', 'query', or 'database'."
            )

        if split_indices is None:
            if bundle.manifest_splits is not None:
                if query_size is not None or train_size is not None:
                    raise ValueError(
                        "query_size/train_size cannot override explicit JSONL splits."
                    )
                split_indices = _indices_from_manifest(bundle.manifest_splits)
            else:
                resolved_query_size = query_size or bundle.spec.query_size
                resolved_train_size = train_size or bundle.spec.train_size
                if resolved_query_size is None or resolved_train_size is None:
                    raise ValueError(
                        "query_size and train_size are required when the dataset spec "
                        "or JSONL manifest does not define splits."
                    )
                split_indices = make_split_indices(
                    bundle.num_samples,
                    query_size=resolved_query_size,
                    train_size=resolved_train_size,
                )
        else:
            _validate_supplied_indices(split_indices, bundle.num_samples)

        self.bundle = bundle
        self.split = split
        self.indices = split_indices.for_split(split)
        self.transform = train_transform if split == "train" else eval_transform

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, index: int) -> dict[str, object]:
        anchor_index = operator.index(index)
        if anchor_index < 0:
            anchor_index += len(self)
        if anchor_index < 0 or anchor_index >= len(self):
            raise IndexError(f"Dataset index {index} is out of range for length {len(self)}.")

        global_index = int(self.indices[anchor_index])
        image = self._get_image(global_index)
        if self.transform is not None:
            image = self.transform(image)
            if not isinstance(image, torch.Tensor):
                raise TypeError(
                    f"Image transform must return torch.Tensor, got {type(image).__name__}."
                )

        if self.bundle.has_raw_text:
            text: str | torch.Tensor = self.bundle.text[global_index]
        else:
            text = torch.as_tensor(self.bundle.text[global_index], dtype=torch.float32)
        label = torch.as_tensor(self.bundle.labels[global_index], dtype=torch.float32)
        return {
            "anchor_index": torch.tensor(anchor_index, dtype=torch.long),
            "global_index": torch.tensor(global_index, dtype=torch.long),
            "image": image,
            "text": text,
            "label": label,
        }

    def _get_image(self, global_index: int) -> torch.Tensor:
        if self.bundle.is_manifest:
            try:
                from PIL import Image
            except ImportError as exc:
                raise ImportError(
                    "Pillow is required to load images referenced by a JSONL manifest."
                ) from exc
            image_path = self.bundle.images[global_index]
            with Image.open(image_path) as image_file:
                image_array = np.asarray(image_file.convert("RGB"), dtype=np.uint8).copy()
            return torch.from_numpy(image_array).permute(2, 0, 1).float().div(255.0)

        array = self.bundle.images[global_index]
        tensor = torch.as_tensor(np.ascontiguousarray(array))
        if self.bundle.is_raw_image:
            # Conversion creates per-sample storage, protecting the shared source
            # array from transforms that modify their argument in place.
            tensor = tensor.to(dtype=torch.float32)
            if self.bundle.image_scale != 1.0:
                tensor = tensor / self.bundle.image_scale
            else:
                tensor = tensor.clone()
        else:
            tensor = tensor.to(dtype=torch.float32)
        return tensor


class BertCollator:
    """Tokenize raw manifest text and collate a complete SIFS batch.

    Passing a tokenizer object is useful for offline evaluation.  Passing a
    model name performs a lazy ``AutoTokenizer.from_pretrained`` call only when
    the first batch is collated.
    """

    def __init__(
        self,
        tokenizer: str | Any = "bert-base-uncased",
        *,
        max_length: int = 128,
        padding: bool | str = True,
        truncation: bool = True,
        local_files_only: bool = False,
    ) -> None:
        if max_length <= 0:
            raise ValueError("max_length must be positive.")
        self._tokenizer_source = tokenizer
        self._tokenizer: Any | None = None if isinstance(tokenizer, str) else tokenizer
        self.max_length = int(max_length)
        self.padding = padding
        self.truncation = truncation
        self.local_files_only = local_files_only

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    "transformers is required when BertCollator receives a tokenizer "
                    "model name. Install the project dependencies or pass a tokenizer "
                    "object explicitly."
                ) from exc
            self._tokenizer = AutoTokenizer.from_pretrained(
                self._tokenizer_source,
                use_fast=True,
                local_files_only=self.local_files_only,
            )
        return self._tokenizer

    def __call__(self, batch: list[dict[str, object]]) -> dict[str, object]:
        if not batch:
            raise ValueError("Cannot collate an empty batch.")
        texts = [item["text"] for item in batch]
        if not all(isinstance(value, str) for value in texts):
            raise TypeError(
                "BertCollator requires raw text strings from a JSONL manifest; "
                "legacy MATLAB/NPZ bag-of-words tensors are not valid BERT input."
            )

        encoded = self.tokenizer(
            texts,
            padding=self.padding,
            truncation=self.truncation,
            max_length=self.max_length,
            return_tensors="pt",
            return_token_type_ids=True,
        )
        if "input_ids" not in encoded or "attention_mask" not in encoded:
            raise ValueError("Tokenizer output requires input_ids and attention_mask.")
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        if not isinstance(input_ids, torch.Tensor) or not isinstance(
            attention_mask, torch.Tensor
        ):
            raise TypeError("Tokenizer outputs must be PyTorch tensors.")
        token_type_ids = encoded.get("token_type_ids")
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        if not isinstance(token_type_ids, torch.Tensor):
            raise TypeError("token_type_ids must be a PyTorch tensor when provided.")

        return {
            "anchor_index": default_collate([item["anchor_index"] for item in batch]),
            "global_index": default_collate([item["global_index"] for item in batch]),
            "image": default_collate([item["image"] for item in batch]),
            "text": texts,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "label": default_collate([item["label"] for item in batch]),
        }


def _indices_from_manifest(split_values: tuple[str, ...]) -> SplitIndices:
    values = np.asarray(split_values)
    train = np.flatnonzero(values == "train").astype(np.int64, copy=False)
    query = np.flatnonzero(values == "query").astype(np.int64, copy=False)
    # Retrieval databases contain training records plus optional records marked
    # database-only. This preserves the standard train-subset-of-database rule.
    database = np.flatnonzero(values != "query").astype(np.int64, copy=False)
    for indices in (train, query, database):
        indices.setflags(write=False)
    splits = SplitIndices(train=train, query=query, database=database)
    _validate_supplied_indices(splits, len(split_values))
    return splits


def _validate_supplied_indices(splits: SplitIndices, num_samples: int) -> None:
    for name in ("train", "query", "database"):
        values = splits.for_split(name)
        if not isinstance(values, np.ndarray) or values.ndim != 1:
            raise TypeError(f"Split {name!r} indices must be a one-dimensional ndarray.")
        if not np.issubdtype(values.dtype, np.integer):
            raise TypeError(f"Split {name!r} indices must use an integer dtype.")
        if values.size and (int(values.min()) < 0 or int(values.max()) >= num_samples):
            raise ValueError(
                f"Split {name!r} contains indices outside [0, {num_samples})."
            )

    if np.intersect1d(splits.query, splits.database).size:
        raise ValueError("Query and database indices must be disjoint.")
    if not np.isin(splits.train, splits.database).all():
        raise ValueError("Every train index must also belong to database.")
