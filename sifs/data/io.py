"""Strict loading and validation for cross-modal retrieval datasets."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import scipy.io

from .registry import DatasetSpec, get_dataset_spec


class DataValidationError(ValueError):
    """Raised when a dataset file exists but violates the data contract."""


@dataclass(frozen=True)
class DataBundle:
    """Validated arrays in a common sample-first representation.

    Raw images use ``(N, C, H, W)``.  Feature matrices, text, and labels use
    ``(N, D)``.  ``image_scale`` is 255 for byte-range raw images and 1 for
    already normalised raw images or feature matrices.
    """

    spec: DatasetSpec
    images: np.ndarray | tuple[Path, ...]
    text: np.ndarray | tuple[str, ...]
    labels: np.ndarray
    image_scale: float
    source_files: tuple[Path, ...]
    manifest_splits: tuple[str, ...] | None = None

    @property
    def num_samples(self) -> int:
        return int(self.labels.shape[0])

    @property
    def is_raw_image(self) -> bool:
        return self.is_manifest or self.images.ndim == 4

    @property
    def is_manifest(self) -> bool:
        return isinstance(self.images, tuple)

    @property
    def has_raw_text(self) -> bool:
        return isinstance(self.text, tuple)


def resolve_data_root(data_root: str | os.PathLike[str] | None = None) -> Path:
    """Resolve a configurable data root without creating it.

    Resolution order is the explicit argument, ``SIFS_DATA_ROOT``, then the
    repository-local ``data`` directory relative to the current process.
    """

    value = data_root if data_root is not None else os.environ.get("SIFS_DATA_ROOT", "data")
    return Path(value).expanduser().resolve()


def load_arrays(
    dataset: str,
    data_root: str | os.PathLike[str] | None = None,
    *,
    file_name: str | os.PathLike[str] | None = None,
    validate_expected: bool = True,
) -> DataBundle:
    """Load and validate all modalities for ``dataset``.

    ``file_name`` overrides the manifest/archive name for JSONL and
    ``generic_npz``-style specs.
    For MATLAB v7.3/HDF5 files, h5py exposes dimensions in storage order; the
    loader reverses those axes before jointly inferring sample and channel axes.
    """

    spec = get_dataset_spec(dataset)
    root = resolve_data_root(data_root)

    if spec.layout == "jsonl":
        directory = _resolve_dataset_directory(root, spec, file_name=file_name)
        manifest_name = (
            Path(file_name) if file_name is not None else Path(spec.manifest_file or "")
        )
        manifest_path = (
            manifest_name if manifest_name.is_absolute() else directory / manifest_name
        )
        _require_file(manifest_path)
        image_paths, raw_text, labels, manifest_splits = _load_jsonl_manifest(
            manifest_path
        )
        if validate_expected:
            _validate_expected_manifest(labels, spec)
        return DataBundle(
            spec=spec,
            images=image_paths,
            text=raw_text,
            labels=labels,
            image_scale=255.0,
            source_files=(manifest_path.resolve(),),
            manifest_splits=manifest_splits,
        )
    if spec.layout == "npz":
        directory = _resolve_dataset_directory(root, spec, file_name=file_name)
        archive_name = Path(file_name) if file_name is not None else Path(spec.archive_file or "")
        archive_path = archive_name if archive_name.is_absolute() else directory / archive_name
        _require_file(archive_path)
        images, text, labels = _load_npz(archive_path, spec)
        source_files = (archive_path,)
    else:
        if file_name is not None:
            raise TypeError("file_name is only valid for npz dataset specifications.")
        directory = _resolve_dataset_directory(root, spec)
        assert spec.image_file and spec.text_file and spec.label_file
        image_path = directory / spec.image_file
        text_path = directory / spec.text_file
        label_path = directory / spec.label_file
        for path in (image_path, text_path, label_path):
            _require_file(path)
        images = _load_mat_variable(image_path, spec.image_key)
        text = _load_mat_variable(text_path, spec.text_key)
        labels = _load_mat_variable(label_path, spec.label_key)
        source_files = (image_path, text_path, label_path)

    images, text, labels = _orient_modalities(images, text, labels, spec)
    image_scale = _validate_arrays(
        images,
        text,
        labels,
        spec,
        validate_expected=validate_expected,
    )

    # Model-facing non-image modalities always use a stable floating dtype.
    text = text.astype(np.float32, copy=False)
    labels = labels.astype(np.float32, copy=False)
    return DataBundle(
        spec=spec,
        images=images,
        text=text,
        labels=labels,
        image_scale=image_scale,
        source_files=tuple(path.resolve() for path in source_files),
        manifest_splits=None,
    )


def _resolve_dataset_directory(
    root: Path,
    spec: DatasetSpec,
    *,
    file_name: str | os.PathLike[str] | None = None,
) -> Path:
    """Accept either a common data root or the dataset directory itself."""

    if file_name is not None:
        candidate_name = Path(file_name)
        if candidate_name.is_absolute():
            return candidate_name.parent
        if (root / candidate_name).is_file():
            return root

    required = spec.required_files
    if required and all((root / name).is_file() for name in required):
        return root
    return root / spec.subdirectory if spec.subdirectory else root


def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Required dataset file not found: {path}. See data/README.md for the "
            "expected layout and download information."
        )
    if not path.is_file():
        raise FileNotFoundError(f"Expected a regular dataset file, got: {path}.")


def _load_jsonl_manifest(
    path: Path,
) -> tuple[tuple[Path, ...], tuple[str, ...], np.ndarray, tuple[str, ...] | None]:
    """Read a raw-image/raw-text manifest with no tokenizer side effects."""

    image_root = path.parent.resolve()
    image_paths: list[Path] = []
    texts: list[str] = []
    label_rows: list[np.ndarray] = []
    split_values: list[str | None] = []

    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DataValidationError(
                        f"Invalid JSON in {path} at line {line_number}: {exc.msg}."
                    ) from exc
                if not isinstance(record, dict):
                    raise DataValidationError(
                        f"{path} line {line_number} must be a JSON object."
                    )

                missing = [key for key in ("image", "text", "labels") if key not in record]
                if missing:
                    raise DataValidationError(
                        f"{path} line {line_number} is missing field(s): "
                        f"{', '.join(missing)}."
                    )

                image_value = record["image"]
                if not isinstance(image_value, str) or not image_value.strip():
                    raise DataValidationError(
                        f"{path} line {line_number}: image must be a non-empty relative path."
                    )
                relative_image = Path(image_value)
                if relative_image.is_absolute():
                    raise DataValidationError(
                        f"{path} line {line_number}: image path must be relative, got "
                        f"{image_value!r}."
                    )
                image_path = (image_root / relative_image).resolve()
                try:
                    image_path.relative_to(image_root)
                except ValueError as exc:
                    raise DataValidationError(
                        f"{path} line {line_number}: image path escapes the manifest "
                        f"directory: {image_value!r}."
                    ) from exc
                if not image_path.is_file():
                    raise FileNotFoundError(
                        f"Image referenced by {path} line {line_number} was not found: "
                        f"{image_path}."
                    )

                text_value = record["text"]
                if not isinstance(text_value, str):
                    raise DataValidationError(
                        f"{path} line {line_number}: text must be a string."
                    )

                try:
                    label_row = np.asarray(record["labels"], dtype=np.float32)
                except (TypeError, ValueError) as exc:
                    raise DataValidationError(
                        f"{path} line {line_number}: labels must be a numeric array."
                    ) from exc
                if label_row.ndim != 1 or label_row.size == 0:
                    raise DataValidationError(
                        f"{path} line {line_number}: labels must be a non-empty 1-D "
                        f"array, got shape {label_row.shape}."
                    )
                if not np.isfinite(label_row).all():
                    raise DataValidationError(
                        f"{path} line {line_number}: labels contain NaN or infinity."
                    )
                if not np.logical_or(label_row == 0, label_row == 1).all():
                    raise DataValidationError(
                        f"{path} line {line_number}: labels must be a binary multi-hot vector."
                    )
                if label_row.sum() <= 0:
                    raise DataValidationError(
                        f"{path} line {line_number}: labels must contain at least one positive class."
                    )
                if label_rows and label_row.shape != label_rows[0].shape:
                    raise DataValidationError(
                        f"{path} line {line_number}: label dimension {label_row.size} "
                        f"does not match the first record ({label_rows[0].size})."
                    )

                split_value = record.get("split")
                if split_value is not None:
                    if not isinstance(split_value, str):
                        raise DataValidationError(
                            f"{path} line {line_number}: split must be a string."
                        )
                    split_value = split_value.strip().lower()
                    if split_value not in {"train", "query", "database"}:
                        raise DataValidationError(
                            f"{path} line {line_number}: split must be 'train', "
                            "'query', or 'database'."
                        )

                image_paths.append(image_path)
                texts.append(text_value)
                label_rows.append(label_row)
                split_values.append(split_value)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise DataValidationError(f"Could not read JSONL manifest {path}: {exc}") from exc

    if not label_rows:
        raise DataValidationError(f"JSONL manifest {path} contains no records.")

    has_split = [value is not None for value in split_values]
    if any(has_split) and not all(has_split):
        raise DataValidationError(
            f"JSONL manifest {path} mixes records with and without split. Either "
            "provide split for every record or omit it from every record."
        )
    manifest_splits = (
        tuple(value for value in split_values if value is not None)
        if all(has_split)
        else None
    )
    if manifest_splits is not None:
        if "train" not in manifest_splits or "query" not in manifest_splits:
            raise DataValidationError(
                f"JSONL manifest {path} with explicit splits requires at least one "
                "train and one query record."
            )

    return (
        tuple(image_paths),
        tuple(texts),
        np.stack(label_rows).astype(np.float32, copy=False),
        manifest_splits,
    )


def _validate_expected_manifest(labels: np.ndarray, spec: DatasetSpec) -> None:
    if spec.expected_samples is not None and labels.shape[0] != spec.expected_samples:
        raise DataValidationError(
            f"{spec.name} sample count mismatch: expected {spec.expected_samples}, "
            f"got {labels.shape[0]}."
        )
    if spec.expected_label_dim is not None and labels.shape[1] != spec.expected_label_dim:
        raise DataValidationError(
            f"{spec.name} label dimension mismatch: expected {spec.expected_label_dim}, "
            f"got {labels.shape[1]}."
        )


def _load_npz(path: Path, spec: DatasetSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            missing = [
                key
                for key in (spec.image_key, spec.text_key, spec.label_key)
                if key not in archive.files
            ]
            if missing:
                raise DataValidationError(
                    f"{path} is missing required key(s): {', '.join(missing)}. "
                    f"Available keys: {', '.join(sorted(archive.files)) or '<none>'}."
                )
            return (
                np.asarray(archive[spec.image_key]),
                np.asarray(archive[spec.text_key]),
                np.asarray(archive[spec.label_key]),
            )
    except (OSError, ValueError) as exc:
        if isinstance(exc, DataValidationError):
            raise
        raise DataValidationError(f"Could not read NumPy archive {path}: {exc}") from exc


def _load_mat_variable(path: Path, key: str) -> np.ndarray:
    """Load one MATLAB variable, including v7.3 files.

    scipy returns MATLAB's logical axis order.  h5py returns v7.3 datasets in
    reversed storage order, so every axis is reversed exactly once here.
    """

    try:
        import h5py

        is_hdf5 = h5py.is_hdf5(path)
    except OSError as exc:
        raise DataValidationError(f"Could not inspect MATLAB file {path}: {exc}") from exc

    if is_hdf5:
        try:
            with h5py.File(path, "r") as handle:
                if key not in handle:
                    available = ", ".join(sorted(handle.keys())) or "<none>"
                    raise DataValidationError(
                        f"{path} is missing required key {key!r}. Available keys: {available}."
                    )
                value = handle[key]
                if not isinstance(value, h5py.Dataset):
                    raise DataValidationError(f"{path}:{key} is not an HDF5 dataset.")
                array = np.asarray(value[()])
        except OSError as exc:
            raise DataValidationError(f"Could not read HDF5 MATLAB file {path}: {exc}") from exc
        if array.ndim > 1:
            array = np.transpose(array, axes=tuple(reversed(range(array.ndim))))
        return array

    try:
        payload = scipy.io.loadmat(path, variable_names=[key])
    except (OSError, ValueError, NotImplementedError) as exc:
        raise DataValidationError(f"Could not read MATLAB file {path}: {exc}") from exc
    if key not in payload:
        available = ", ".join(sorted(k for k in payload if not k.startswith("__"))) or "<none>"
        raise DataValidationError(
            f"{path} is missing required key {key!r}. Available keys: {available}."
        )
    return np.asarray(payload[key])


def _orient_modalities(
    images: np.ndarray,
    text: np.ndarray,
    labels: np.ndarray,
    spec: DatasetSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    for name, array in (("image", images), ("text", text), ("label", labels)):
        if not isinstance(array, np.ndarray):
            raise DataValidationError(f"The {name} value is not a NumPy array.")
        if array.size == 0 or any(size == 0 for size in array.shape):
            raise DataValidationError(f"The {name} array has an empty dimension: {array.shape}.")

    if images.ndim not in {2, 4}:
        raise DataValidationError(
            f"Images must be a feature matrix (2-D) or raw image tensor (4-D); "
            f"got shape {images.shape}."
        )
    if text.ndim != 2:
        raise DataValidationError(f"Text must be 2-D; got shape {text.shape}.")
    if labels.ndim != 2:
        raise DataValidationError(f"Labels must be 2-D; got shape {labels.shape}.")

    layouts: list[tuple[int, int, int, int, int]] = []
    common_sizes = set(images.shape) & set(text.shape) & set(labels.shape)
    for sample_count in common_sizes:
        if sample_count <= 0:
            continue
        for image_axis, text_axis, label_axis in product(
            [i for i, value in enumerate(images.shape) if value == sample_count],
            [i for i, value in enumerate(text.shape) if value == sample_count],
            [i for i, value in enumerate(labels.shape) if value == sample_count],
        ):
            score = _layout_score(
                images,
                text,
                labels,
                sample_count,
                image_axis,
                text_axis,
                label_axis,
                spec,
            )
            if score is not None:
                layouts.append((score, sample_count, image_axis, text_axis, label_axis))

    if not layouts:
        raise DataValidationError(
            "Could not infer a shared sample axis from shapes "
            f"images={images.shape}, text={text.shape}, labels={labels.shape}."
        )

    layouts.sort(reverse=True)
    best = layouts[0]
    if len(layouts) > 1 and layouts[1][0] == best[0] and layouts[1][1:] != best[1:]:
        tied = [layout[1:] for layout in layouts if layout[0] == best[0]]
        raise DataValidationError(
            "Ambiguous sample-axis layout for shapes "
            f"images={images.shape}, text={text.shape}, labels={labels.shape}; "
            f"equally plausible layouts: {tied}. Register a spec with expected dimensions."
        )

    _, _, image_axis, text_axis, label_axis = best
    images = np.moveaxis(images, image_axis, 0)
    text = np.moveaxis(text, text_axis, 0)
    labels = np.moveaxis(labels, label_axis, 0)

    if images.ndim == 4:
        channel_axes = [axis for axis in range(1, 4) if images.shape[axis] in {1, 3, 4}]
        if len(channel_axes) != 1:
            raise DataValidationError(
                "Could not uniquely infer the image channel axis after sample-axis "
                f"correction; got shape {images.shape} and candidates {channel_axes}."
            )
        images = np.moveaxis(images, channel_axes[0], 1)

    return images, text, labels


def _layout_score(
    images: np.ndarray,
    text: np.ndarray,
    labels: np.ndarray,
    sample_count: int,
    image_axis: int,
    text_axis: int,
    label_axis: int,
    spec: DatasetSpec,
) -> int | None:
    image_feature_shape = tuple(
        value for axis, value in enumerate(images.shape) if axis != image_axis
    )
    text_dim = text.shape[1 - text_axis]
    label_dim = labels.shape[1 - label_axis]

    if images.ndim == 4 and sum(value in {1, 3, 4} for value in image_feature_shape) != 1:
        return None

    score = 0
    if image_axis == 0:
        score += 10
    elif image_axis == images.ndim - 1:
        score += 8
    if text_axis == 0:
        score += 8
    if label_axis == 0:
        score += 10
    if text_axis == label_axis:
        score += 2
    if label_dim < sample_count:
        score += 6

    expected_values = (
        (sample_count, spec.expected_samples),
        (text_dim, spec.expected_text_dim),
        (label_dim, spec.expected_label_dim),
    )
    for actual, expected in expected_values:
        if expected is not None:
            score += 100 if actual == expected else -100
    return score


def _validate_arrays(
    images: np.ndarray,
    text: np.ndarray,
    labels: np.ndarray,
    spec: DatasetSpec,
    *,
    validate_expected: bool,
) -> float:
    arrays = (("images", images), ("text", text), ("labels", labels))
    for name, array in arrays:
        if not (np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.bool_)):
            raise DataValidationError(f"{name} must be numeric; got dtype {array.dtype}.")
        _ensure_finite(name, array)

    counts = {images.shape[0], text.shape[0], labels.shape[0]}
    if len(counts) != 1:
        raise DataValidationError(
            "Sample counts do not match after axis correction: "
            f"images={images.shape[0]}, text={text.shape[0]}, labels={labels.shape[0]}."
        )

    if labels.shape[1] < 1 or text.shape[1] < 1:
        raise DataValidationError(
            f"Text and labels require at least one feature: {text.shape}, {labels.shape}."
        )
    if not np.logical_or(labels == 0, labels == 1).all():
        raise DataValidationError("labels must contain only binary 0/1 values.")
    if (labels.sum(axis=1) <= 0).any():
        raise DataValidationError("Every sample must have at least one positive label.")

    if validate_expected:
        expected_checks = (
            ("sample count", labels.shape[0], spec.expected_samples),
            ("text dimension", text.shape[1], spec.expected_text_dim),
            ("label dimension", labels.shape[1], spec.expected_label_dim),
        )
        for description, actual, expected in expected_checks:
            if expected is not None and actual != expected:
                raise DataValidationError(
                    f"{spec.name} {description} mismatch: expected {expected}, got {actual}."
                )

    if images.ndim == 4:
        if images.shape[1] not in {1, 3, 4}:
            raise DataValidationError(
                f"Raw images must be NCHW with 1, 3, or 4 channels; got {images.shape}."
            )
        minimum, maximum = _chunked_min_max(images)
        if minimum < 0 or maximum > 255:
            raise DataValidationError(
                "Raw image values must be in [0, 1] or [0, 255]; "
                f"observed range [{minimum}, {maximum}]."
            )
        image_scale = 1.0 if maximum <= 1.0 else 255.0
    else:
        image_scale = 1.0

    return image_scale


def _ensure_finite(name: str, array: np.ndarray, chunk_size: int = 1_000_000) -> None:
    if not (
        np.issubdtype(array.dtype, np.floating)
        or np.issubdtype(array.dtype, np.complexfloating)
    ):
        return
    flat = np.ravel(array, order="K")
    for start in range(0, flat.size, chunk_size):
        if not np.isfinite(flat[start : start + chunk_size]).all():
            raise DataValidationError(f"{name} contains NaN or infinite values.")


def _chunked_min_max(array: np.ndarray, chunk_size: int = 1_000_000) -> tuple[float, float]:
    flat = np.ravel(array, order="K")
    minimum = float("inf")
    maximum = float("-inf")
    for start in range(0, flat.size, chunk_size):
        chunk = flat[start : start + chunk_size]
        minimum = min(minimum, float(np.min(chunk)))
        maximum = max(maximum, float(np.max(chunk)))
    return minimum, maximum
