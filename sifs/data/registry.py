"""Dataset metadata used by the SIFS data loader.

The registry contains file-layout metadata only and does not download data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class DatasetSpec:
    """Description of an on-disk cross-modal retrieval dataset.

    ``layout`` is ``"jsonl"`` (raw image paths and text), ``"mat_triplet"``
    (one MATLAB file per modality), or ``"npz"`` (all modalities in one NumPy
    archive). Expected dimensions are optional so that small, user-registered
    datasets can use the same loader.
    """

    name: str
    layout: str
    subdirectory: str = ""
    manifest_file: str | None = None
    archive_file: str | None = None
    image_file: str | None = None
    text_file: str | None = None
    label_file: str | None = None
    image_key: str = "images"
    text_key: str = "text"
    label_key: str = "labels"
    query_size: int | None = None
    train_size: int | None = None
    expected_samples: int | None = None
    expected_text_dim: int | None = None
    expected_label_dim: int | None = None
    download_url: str | None = None
    extraction_code: str | None = None
    aliases: tuple[str, ...] = ()
    note: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("DatasetSpec.name cannot be empty.")
        if self.layout not in {"jsonl", "mat_triplet", "npz"}:
            raise ValueError(
                f"Unsupported layout {self.layout!r}; expected 'jsonl', "
                "'mat_triplet', or 'npz'."
            )
        if self.layout == "jsonl" and not self.manifest_file:
            raise ValueError("A jsonl DatasetSpec requires manifest_file.")
        if self.layout == "npz" and not self.archive_file:
            raise ValueError("An npz DatasetSpec requires archive_file.")
        if self.layout == "mat_triplet" and not all(
            (self.image_file, self.text_file, self.label_file)
        ):
            raise ValueError(
                "A mat_triplet DatasetSpec requires image_file, text_file, and "
                "label_file."
            )
        for field_name in (
            "query_size",
            "train_size",
            "expected_samples",
            "expected_text_dim",
            "expected_label_dim",
        ):
            value = getattr(self, field_name)
            if value is not None and value <= 0:
                raise ValueError(f"DatasetSpec.{field_name} must be positive.")

    @property
    def required_files(self) -> tuple[str, ...]:
        """Return relative filenames required by this specification."""

        if self.layout == "jsonl":
            assert self.manifest_file is not None
            return (self.manifest_file,)
        if self.layout == "npz":
            assert self.archive_file is not None
            return (self.archive_file,)
        assert self.image_file and self.text_file and self.label_file
        return (self.image_file, self.text_file, self.label_file)


_SPECS: dict[str, DatasetSpec] = {}
_ALIASES: dict[str, str] = {}


def _normalise_name(name: str) -> str:
    normalised = name.strip().lower().replace("-", "_")
    if not normalised:
        raise ValueError("Dataset name cannot be empty.")
    return normalised


def register_dataset(spec: DatasetSpec, *, replace: bool = False) -> None:
    """Register ``spec``.

    The function is public primarily for custom experiments that use the
    generic loader. Accidental alias collisions are rejected.
    """

    canonical = _normalise_name(spec.name)
    names = (canonical, *(_normalise_name(alias) for alias in spec.aliases))

    if canonical in _SPECS and not replace:
        raise ValueError(f"Dataset {spec.name!r} is already registered.")

    collisions = {
        name: _ALIASES[name]
        for name in names
        if name in _ALIASES and _ALIASES[name] != canonical
    }
    if collisions and not replace:
        details = ", ".join(f"{name!r} -> {owner!r}" for name, owner in collisions.items())
        raise ValueError(f"Dataset alias collision: {details}.")

    if replace and canonical in _SPECS:
        for alias, owner in tuple(_ALIASES.items()):
            if owner == canonical:
                del _ALIASES[alias]

    _SPECS[canonical] = spec
    for name in names:
        _ALIASES[name] = canonical


def get_dataset_spec(name: str) -> DatasetSpec:
    """Return a registered dataset specification by name or alias."""

    normalised = _normalise_name(name)
    try:
        canonical = _ALIASES[normalised]
        return _SPECS[canonical]
    except KeyError as exc:
        available = ", ".join(list_datasets())
        raise KeyError(
            f"Unknown dataset {name!r}. Registered datasets: {available}."
        ) from exc


def list_datasets() -> tuple[str, ...]:
    """Return canonical registered dataset names."""

    return tuple(sorted(_SPECS))


def iter_dataset_specs() -> Iterable[DatasetSpec]:
    """Iterate over specifications in canonical-name order."""

    return (get_dataset_spec(name) for name in list_datasets())


_DOWNLOAD_NOTE = "Dataset files are downloaded separately and are not distributed with SIFS."


register_dataset(
    DatasetSpec(
        name="jsonl_manifest",
        aliases=("manifest", "sifs_jsonl", "raw_text"),
        layout="jsonl",
        manifest_file="manifest.jsonl",
        note=(
            "Primary raw-data path for ResNet/BERT experiments. Images are loaded "
            "lazily and text remains an unmodified string until collation."
        ),
    )
)

register_dataset(
    DatasetSpec(
        name="mirflickr25k",
        aliases=("mirflickr", "flickr25k", "flickr_25k"),
        layout="mat_triplet",
        subdirectory="FLICKR-25K",
        image_file="mirflickr25k-iall.mat",
        text_file="mirflickr25k-yall.mat",
        label_file="mirflickr25k-lall.mat",
        image_key="IAll",
        text_key="YAll",
        label_key="LAll",
        query_size=2_000,
        train_size=5_000,
        expected_samples=20_015,
        expected_text_dim=1_386,
        expected_label_dim=24,
        download_url="https://pan.baidu.com/s/1vgqIfGeD8-KxXNekoQ-6cw",
        extraction_code="ubwu",
        note=f"Legacy prepared BoW data. {_DOWNLOAD_NOTE}",
    )
)

register_dataset(
    DatasetSpec(
        name="nus_wide_tc10",
        aliases=("nuswide_tc10", "nus_wide", "nuswide"),
        layout="mat_triplet",
        subdirectory="NUS-WIDE-TC10",
        image_file="nus-wide-tc10-xall-vgg.mat",
        text_file="nus-wide-tc10-yall.mat",
        label_file="nus-wide-tc10-lall.mat",
        image_key="XAll",
        text_key="YAll",
        label_key="LAll",
        query_size=2_100,
        train_size=10_500,
        expected_text_dim=1_000,
        download_url="https://pan.baidu.com/s/1mlCVxiSsjp7pcQeQQX-yDw",
        extraction_code="ru9j",
        note=f"Legacy prepared feature/BoW data. {_DOWNLOAD_NOTE}",
    )
)

register_dataset(
    DatasetSpec(
        name="generic_npz",
        aliases=("npz",),
        layout="npz",
        archive_file="dataset.npz",
        image_key="images",
        text_key="text",
        label_key="labels",
        note="Local generic archive for compact experiments.",
    )
)
