# SIFS: Semantically Irrelevant Frequency Suppression

PyTorch implementation of **Semantically Irrelevant Frequency Suppression
(SIFS)** for adversarially robust cross-modal hashing. SIFS is a post-hoc
adaptation method: it starts from a pretrained cross-modal hash model, improves
robustness during training, and leaves the inference architecture unchanged.

The reference experiment uses a DAPH-based cross-modal model with a ResNet-50
image encoder, a BERT-base text encoder, and modality-specific hash projection
heads.

![SIFS training overview](assets/sifs_overview.svg)

## Method

SIFS contains four main components:

1. **Text-derived semantic anchors.** Frozen textual hashes are aggregated into
   a sample-specific binary anchor and a relative bit-confidence vector.
2. **Semantic frequency scoring.** A first-order DCT contribution score measures
   how each radial frequency group changes the positive-versus-hardest-negative
   anchor margin under weak augmentations.
3. **Two-sided frequency adaptation.** Semantic frequency groups are hardened by
   anchor-guided PGD, while negatively contributing groups are suppressed with
   representation invariance.
4. **Bimodal adversarial training.** Image perturbations are constrained in the
   pixel-space L-infinity ball; text perturbations are constrained in the BERT
   input-embedding Frobenius ball.

At inference time, only the adapted image and text encoders are used. The anchor
bank, DCT scorer, frequency masks, and PGD procedures are training-only.

## Repository layout

```text
SIFS/
├── assets/                  # Markdown-renderable diagrams
├── configs/                 # Experiment configuration
├── data/README.md           # Dataset formats and download links
├── sifs/
│   ├── anchors.py           # Semantic anchors and exact hard negatives
│   ├── attacks.py           # Frequency-masked image PGD and text PGD
│   ├── daph.py              # Cross-modal DAPH clean objective
│   ├── dct.py               # Differentiable orthonormal DCT-II/IDCT
│   ├── frequency.py         # Radial groups, stable scores, soft gates
│   ├── losses.py            # SIFS training objectives
│   ├── metrics.py           # Hamming distance, MAP, and t-MAP
│   ├── trainer.py           # Complete post-hoc adaptation loop
│   ├── data/                # JSONL/MAT/NPZ loading and validation
│   └── models/              # ResNet-50/BERT and legacy reference model
├── pretrain.py              # Train the no-defense DAPH initializer
├── train.py                 # Run SIFS adaptation
├── evaluate.py              # Evaluate clean cross-modal retrieval
├── tools/validate_manifest.py # Validate data paths, labels, and splits
└── method.md                # Method-section source supplied with the project
```

## Requirements

- Python 3.9 or later
- PyTorch 2.1 or later
- torchvision 0.16 or later
- CUDA is recommended for the paper configuration

Install PyTorch for the appropriate CUDA version, then install the remaining
dependencies:

```bash
pip install -r requirements.txt
```

`bert-base-uncased` tokenizer/model files are obtained through Hugging Face on
first use. For an offline machine, cache them in advance and set
`model.bert_local_files_only: true`.

## Data preparation

Datasets are not stored in this repository. The paper path uses raw RGB images
and raw text through a UTF-8 JSONL manifest:

```json
{"image":"images/000001.jpg","text":"a dog running on grass","labels":[1,0,0],"split":"train"}
```

Each row must contain:

- `image`: path relative to the manifest directory;
- `text`: raw text string passed to the BERT tokenizer;
- `labels`: a consistent multi-hot semantic label vector;
- `split`: `train`, `query`, or `database` (optional only when omitted for every
  row).

Training samples are included in the retrieval database. Query samples are
disjoint. If `split` is omitted, the loader follows the default ordering protocol:
the final `query_size` samples are queries, the preceding samples are the
database, and the first `train_size` database samples form the training set.

Recommended layout:

```text
data/mirflickr25k/
├── manifest.jsonl
└── images/
    ├── 000001.jpg
    └── ...
```

Validate the manifest before training:

```bash
python -m tools.validate_manifest ./data/mirflickr25k/manifest.jsonl
```

If the manifest omits `split`, also pass `--query-size` and `--train-size`.

Available download references:

- [MIRFlickr-25K official download](https://press.liacs.nl/mirflickr/mirdownload.html)
- [Prepared MIRFlickr-25K MAT files](https://pan.baidu.com/s/1vgqIfGeD8-KxXNekoQ-6cw), code `ubwu`
- [Prepared NUS-WIDE files](https://pan.baidu.com/s/1mlCVxiSsjp7pcQeQQX-yDw), code `ru9j`

The prepared MAT packages contain numeric bag-of-words arrays for legacy
feature-based experiments. The BERT configuration requires raw text supplied
through the JSONL format described above. See
[`data/README.md`](data/README.md) for exact file names, keys, validation rules,
and the generic manifest/NPZ interfaces.

## Pretrained no-defense model

SIFS requires a pretrained clean model. To train the included DAPH-based
initializer:

```bash
python pretrain.py \
  --config configs/mirflickr25k.yaml \
  --bit 64 \
  --data-root ./data/mirflickr25k \
  --output-dir ./checkpoints/daph
```

The best checkpoint is written to `checkpoints/daph/64bit/best.pt`. The same
command supports 16- and 32-bit codes through `--bit`.

The included cross-modal DAPH objective maps the asymmetric branches to image
and text, applies the likelihood/quantization/independence/balance terms on each
mini-batch, and updates the dataset-wide binary code memories after every epoch.

## SIFS adaptation

```bash
python train.py \
  --config configs/mirflickr25k.yaml \
  --bit 64 \
  --checkpoint ./checkpoints/daph/64bit/best.pt \
  --output-dir ./outputs/mirflickr25k_64
```

The first run constructs `anchor_bank.pt` from training text only. Subsequent
runs reuse the validated cache. Use `--force-anchors` after changing the base
checkpoint, training split, labels, or hash length.

Resume an interrupted run:

```bash
python train.py \
  --config configs/mirflickr25k.yaml \
  --checkpoint ./checkpoints/daph/64bit/best.pt \
  --resume ./outputs/mirflickr25k_64/latest.pt
```

Training checkpoints embed the metric history, best score, optimizer, DAPH
memories, mask caches, RNG states, and data-loader generator state. Resume also
verifies that the same base checkpoint and critical configuration are used.

Outputs include `best.pt`, `latest.pt`, `anchor_bank.pt`, and `history.json`.

## Evaluation

```bash
python evaluate.py \
  --config configs/mirflickr25k.yaml \
  --bit 64 \
  --checkpoint ./outputs/mirflickr25k_64/best.pt
```

The command reports image-to-text and text-to-image MAP over the full retrieval
database. `sifs.metrics.targeted_mean_average_precision` implements t-MAP by
replacing query labels with attacker-specified target labels.

The paper protocol uses MAP for clean retrieval and non-targeted attacks (higher
is better) and t-MAP for targeted attacks (lower indicates stronger defense).

## Reference experiment settings

The following settings come from the implementation details of the paper:

| Setting | Value |
|---|---:|
| Hash lengths | 16, 32, 64 bits |
| Image encoder | ResNet-50 |
| Text encoder | BERT-base |
| Frequency groups `G` | 16 |
| Weak views `A` | 4 |
| Frequency-mask refresh | every 5 epochs |
| Image budget | `8/255` (L-infinity) |
| Image PGD | 7 steps, step size `2/255` |
| Text budget | `0.05` (per-sample Frobenius norm) |
| Text PGD | 7 steps |
| Optimizer | Adam |
| Batch size | 128 |
| Learning rate | `1e-4` |
| Adaptation length | 30 epochs |

Parameters not fixed by the method text use conservative defaults in
`configs/mirflickr25k.yaml`: text step size `0.0125`, soft-gating
`gamma=0.5`/`tau=0.2`, and loss weights
`lambda_adv = lambda_anc = lambda_freq = lambda_d = 1`, `lambda_q=0.1`. Keep
them fixed across methods or tune them only on
a held-out validation protocol before reporting comparisons.

## Implementation details

- Images remain in `[0, 1]` through the data and attack pipelines; ImageNet
  normalization is applied inside the image encoder.
- DCT uses a differentiable, orthonormal type-II FFT factorization.
- DCT locations are radius-sorted and divided into equal-cardinality groups.
- Anchor construction is blockwise and never materializes an `N x N x K`
  tensor.
- Anchor caches fingerprint the base checkpoint, manifest/raw text, tokenizer
  configuration, training order, and labels; stale caches are rejected instead
  of silently reused.
- The hardest negative is selected exactly in blocks without gradient storage,
  then recomputed once to preserve the correct margin gradient.
- Frequency contributions sum `F * dM/dF` across RGB channels as specified by
  the first-order approximation.
- Frequency scoring and PGD run with BatchNorm/dropout in evaluation mode; the
  outer minimization runs in training mode.
- SIFS adaptation uses a deterministic resize/center crop for the cached base
  view; the four weak random views are generated only by the frequency scorer.
  No-defense pretraining retains the standard random crop/flip transform.
- The irrelevant-frequency objective has zero gradient at an exact zero start.
  Its PGD branch therefore uses a random feasible initialization.
- `sign(0)` is deterministically resolved to `+1`, keeping all anchors in
  `{-1, +1}`.

## Checkpoint compatibility

The loader accepts:

- a plain PyTorch `state_dict`;
- a dictionary containing `model`, `state_dict`, `model_state_dict`, or
  `student`;
- checkpoints written by `pretrain.py` and `train.py`.

Architecture keys must still match. A different DAPH implementation can be
integrated by exposing `forward_img`, `forward_txt`, `word_embeddings`, and
`forward_txt_embeddings` with the same semantics.

When available, the DAPH memory and binary-code state is restored from the base
checkpoint. For a model-only external checkpoint, these buffers are initialized
deterministically from the frozen base model over the complete training set.
