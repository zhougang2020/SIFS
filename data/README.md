# Datasets

Dataset files are **not distributed with this repository**. Keep them under a
local data root and pass that directory in the configuration/CLI, or set
`SIFS_DATA_ROOT`. The fallback data root is `./data`.

## Primary raw-data format

ResNet-50/BERT experiments use a UTF-8 JSONL manifest so the text branch receives
the original text rather than a precomputed bag-of-words vector. Each non-empty
line is one JSON object:

```json
{"image":"images/000001.jpg","text":"a dog running on grass","labels":[1,0,0],"split":"train"}
```

Required fields:

- `image`: path relative to the manifest directory. Absolute paths and paths
  escaping that directory are rejected.
- `text`: original text string.
- `labels`: non-empty numeric multi-hot/label array with a consistent dimension.
- `split`: optional `train`, `query`, or `database`. Either every record provides
  it or every record omits it.

With explicit splits, `train` records are also included in the retrieval
database, `database` records are database-only, and `query` is disjoint. If
`split` is omitted, provide `query_size` and `train_size` to `SIFSDataset`; the
final `query_size` records form query and the first `train_size` database records
form train.

Recommended layout:

```text
<data-root>/
├── manifest.jsonl
└── images/
    ├── 000001.jpg
    └── ...
```

```python
from torch.utils.data import DataLoader
from sifs.data import BertCollator, SIFSDataset, load_arrays

bundle = load_arrays("jsonl_manifest", data_root="/path/to/data")
train = SIFSDataset(bundle, "train", train_transform=train_transform)
loader = DataLoader(
    train,
    batch_size=32,
    shuffle=True,
    collate_fn=BertCollator("bert-base-uncased", max_length=128),
)
```

Images are opened lazily, converted to RGB CHW `float32` tensors in `[0, 1]`,
then routed through the train transform or the shared query/database evaluation
transform. `BertCollator` lazily loads the tokenizer and returns `input_ids`,
`attention_mask`, and `token_type_ids` while retaining the raw text strings.
ImageNet normalization belongs in the model, not in the dataset.

## Prepared legacy data

The following links and layouts are retained for compatibility with feature/BoW
baselines and loader checks. They are **not the primary SIFS raw-text format**.
In particular, `YAll` is a numeric bag-of-words/tag matrix: it cannot reproduce
the BERT input-embedding perturbation described in the method. Use the JSONL
format above for BERT-based training.

### MIRFlickr-25K

Official raw images and annotations: [MIRFlickr download page](https://press.liacs.nl/mirflickr/mirdownload.html).

```text
<data-root>/FLICKR-25K/
├── mirflickr25k-iall.mat   # HDF5/v7.3, key: IAll
├── mirflickr25k-yall.mat   # key: YAll
└── mirflickr25k-lall.mat   # key: LAll
```

Prepared data: [Baidu Netdisk](https://pan.baidu.com/s/1vgqIfGeD8-KxXNekoQ-6cw)
(extraction code: `ubwu`).

`load_arrays("mirflickr25k", ...)` checks the three files and keys, corrects
MATLAB/HDF5 axis order, and validates the prepared dimensions (`N=20015`, text
dimension 1386, label dimension 24). Raw `IAll` output is `N × C × H × W`.

### NUS-WIDE-TC10

```text
<data-root>/NUS-WIDE-TC10/
├── nus-wide-tc10-xall-vgg.mat  # key: XAll
├── nus-wide-tc10-yall.mat      # key: YAll
└── nus-wide-tc10-lall.mat      # key: LAll
```

Prepared data: [Baidu Netdisk](https://pan.baidu.com/s/1mlCVxiSsjp7pcQeQQX-yDw)
(extraction code: `ru9j`).

Users are responsible for checking dataset licenses and file integrity before use.

## Returned sample contract

Every `SIFSDataset` sample is a dictionary with:

- `anchor_index`: local position in the selected split/cache;
- `global_index`: row in the full manifest/arrays;
- `image`: CHW image tensor or legacy feature tensor;
- `text`: raw string for JSONL, legacy tensor for MAT/NPZ;
- `label`: `float32` label tensor.

Dataset views keep only split indices and references to the shared data bundle;
they do not materialize copied train/query/database modality arrays.

For compact local datasets, `generic_npz` accepts one archive with `images`,
`text`, and `labels` keys:

```python
bundle = load_arrays("generic_npz", "/path/to/data", file_name="my_data.npz")
```
