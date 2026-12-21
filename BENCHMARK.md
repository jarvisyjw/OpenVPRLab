# 3D-aware pretraining benchmark

This extension operationalizes the question:

> Does 3D-aware pretraining improve a frozen visual encoder on 2D visual place
> recognition?

It compares encoder representations under the same VPR data, augmentation,
metric-learning loss, image resolution, and probe configuration. The supplied
configs freeze every encoder and train only SALAD by default. `--probe boq` and
`--probe gem` replace the complete probe config with controlled presets.

## Implemented encoders

| Config | Extracted representation | Matched control | Patch / channels |
|---|---|---|---|
| `dinov2.yaml` | DINOv2 ViT-L/14-reg | Pi3, VGGT | 14 / 1024 |
| `depth_anything_v2_vitb14.yaml` | Depth Anything V2-B, relative-depth supervision, final block only | DINOv2-B/14 | 14 / 768 |
| `moge2_vitb14.yaml` | MoGe-2-B-normal, point/depth/normal supervision, final block only | DINOv2-B/14 | 14 / 768 |
| `dinov3.yaml` | DINOv3 ViT-L/16 | VGGT-Omega | 16 / 1024 |
| `pi3.yaml` | `Pi3.encoder` | DINOv2-L/14-reg | 14 / 1024 |
| `vggt.yaml` | `VGGT.aggregator.patch_embed` | DINOv2-L/14 | 14 / 1024 |
| `vggt_omega.yaml` | `VGGTOmega.aggregator.patch_embed` | DINOv3-L/16 | 16 / 1024 |
| `da3.yaml` | `DepthAnything3.model.backbone.pretrained` | DINOv2-L/14 | 14 / 2048 |
| `mast3r.yaml` | MASt3R CroCo ViT encoder | size-matched, not architecture-identical | 16 / 1024 |
| `mast3r_adapter.yaml` | MASt3R + retrieval-only low-rank residual adapter | MASt3R frozen/last-block tuning | 16 / 1024 |
| `mast3r_dual_lora.yaml` | MASt3R dual-path attention LoRA | MASt3R last-four-block tuning | 16 / 1024 |

Every adapter returns a `BackboneOutput` containing `[B,C,H,W]` local features
and an optional `[B,C]` global token. Inputs are raw RGB tensors in `[0,1]`;
each adapter applies its native normalization. The benchmark uses a mean-pooled
global token for SALAD because DA3 and MASt3R do not expose a directly
comparable CLS token.

## Installation

Install the base environment:

```bash
conda env create -f environment.yml
conda activate openvpr
```

DINOv2 and DINOv3 load through their official Torch Hub repositories. For the
3D models, clone the official project and either install it or set
`backbone.params.repo_path` to the checkout:

```bash
git clone --recursive https://github.com/yyfz/Pi3.git external/Pi3
git clone https://github.com/facebookresearch/vggt.git external/vggt
git clone https://github.com/facebookresearch/vggt-omega.git external/vggt-omega
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git external/da3
git clone --recursive https://github.com/naver/mast3r.git external/mast3r
git clone https://github.com/facebookresearch/dinov2.git external/dinov2
git clone https://github.com/facebookresearch/dinov3.git external/dinov3
```

Install each project’s declared runtime dependencies. `repo_path` makes the
source importable but does not install compiled dependencies such as xFormers
or custom RoPE kernels.

The pretrained checkpoints have their own access and license terms:

- Pi3 defaults to `yyfz233/Pi3`.
- VGGT defaults to `facebook/VGGT-1B`.
- DA3 defaults to `depth-anything/DA3-LARGE`.
- MASt3R defaults to
  `naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric`.
- VGGT-Omega access is gated. Download
  `facebook/VGGT-Omega/vggt_omega_1b_512.pt` and set
  `checkpoint_path` in `config/benchmark/vggt_omega.yaml`.

## Train

SALAD on two GPUs:

```bash
python run.py \
  --config config/benchmark/pi3.yaml \
  --probe salad \
  --devices 0,1
```

Run the same backbone with BoQ or GeM:

```bash
python run.py --config config/benchmark/pi3.yaml --probe boq --devices 0,1
python run.py --config config/benchmark/pi3.yaml --probe gem --devices 0,1
```

Run a sequential frozen-versus-fine-tuned matrix (0, 2, 3, and 4 final
unfrozen blocks by default; use a scheduler around this script for parallel jobs):

```bash
python scripts/run_benchmark_matrix.py \
  --backbones dinov2_vitb pi3 vggt \
  --probes salad boq gem \
  --seeds 41 42 43 \
  --devices 0,1
```

Add `--dry-run` to inspect commands before launching expensive experiments. Each
matrix writes a `manifest.jsonl` and isolated TensorBoard/checkpoint directories
under `logs/benchmark_matrix/<run-id>/`. Summarize completed runs with:

```bash
python scripts/summarize_benchmark_matrix.py logs/benchmark_matrix/<run-id>
```

If interrupted, resume the same matrix without repeating completed runs:

```bash
python scripts/run_benchmark_matrix.py --run-id <run-id> --resume --devices 0,1
```

`datamodule.batch_size` is per process. With `cross_device_batch: true`,
descriptors and labels are gathered with gradients before mining, so every rank
uses the global DDP batch. Gradients remain valid through the descriptor
collective.

The default optimizer is AdamW with a base learning rate of `6e-5` and weight
decay `9.5e-9`. A step-based `LinearLR` starts at the full learning rate and
decays to 20% (`1.2e-5`) over 4,000 optimizer steps, then remains constant.
There is no separate warm-up. Set `trainer.lr_sched: multistep` to use the
legacy epoch-based milestones instead; `warmup` and the linear scheduler cannot
be enabled together.

Resume the complete Lightning state, including optimizer, scheduler, epoch, and
step:

```bash
python run.py \
  --config config/benchmark/pi3.yaml \
  --resume logs/pi3_dinov2_vitl14_reg/SALAD/20260804_103045/checkpoints/last.ckpt \
  --devices 0,1
```

Use `checkpoint.weights` or `--weights` instead when initializing a fresh run
from model weights without restoring trainer state.

## Test and descriptor export

Evaluation gathers variable-length outputs from every rank, sorts by dataset
index, and removes duplicates introduced by `DistributedSampler` padding.
Recall is computed once on rank zero and broadcast for consistent Lightning
logging.

Test a checkpoint:

```bash
python run.py \
  --config config/benchmark/pi3.yaml \
  --mode test \
  --weights path/to/model.ckpt \
  --devices 0,1
```

Test and export reference/query descriptors:

```bash
python run.py \
  --config config/benchmark/pi3.yaml \
  --mode export \
  --weights path/to/model.ckpt \
  --output outputs/pi3_salad.npz \
  --devices 0,1
```

For multiple evaluation datasets, the dataset name is appended to the filename,
for example `pi3_salad_msls-val.npz`. Each archive contains:

- `descriptors`: float32 `[N,D]`
- `indices`: int64 dataset indices
- `image_paths`: paths in descriptor order
- `dataset_name`
- `num_references` and `num_queries` for retrieval datasets

## Arbitrary-image inference

`--input` accepts one image, a directory, or a text manifest with one image
path per line. Relative manifest entries are resolved relative to the manifest.

```bash
python run.py \
  --config config/benchmark/pi3.yaml \
  --mode infer \
  --weights path/to/model.ckpt \
  --input path/to/images \
  --output outputs/inference.npz \
  --devices 0
```

Directory discovery is recursive by default. The resulting archive preserves
the deterministic, sorted image order.

## Checkpoint semantics

- `checkpoint.resume` / `--resume`: training only; restores full Lightning
  state.
- `checkpoint.weights` / `--weights` / `--checkpoint`: loads a Lightning or
  plain state dict into the configured architecture.
- `checkpoint.strict`: controls `load_state_dict`; keep it `true` for reported
  experiments.
- Backbone-specific `checkpoint_path`: loads the upstream 3D-pretrained model
  before the VPR model is constructed.

The YAML stored in a VPR checkpoint documents the experiment, but the runner
intentionally reconstructs the architecture from the supplied config before
loading weights. This keeps evaluation explicit and prevents silently changing
the benchmark definition.

## Experimental protocol

For a defensible paper result:

1. Compare each 3D-aware encoder against its architecture-matched vanilla
   control with the same probe and resolution.
2. Run at least three seeds and report mean plus dispersion, not only the best
   checkpoint.
3. Keep upstream checkpoint variants and licenses fixed and record their exact
   revisions.
4. Report both recall and descriptor dimensionality/latency.
5. Treat comparisons across different architectures or pretraining datasets as
   secondary evidence. “3D-aware” is entangled with data scale, objective,
   model implementation, and sometimes architecture.

The main claim should therefore come from within-family pairs (for example
DINOv2-L versus Pi3/VGGT and DINOv3-L versus VGGT-Omega), while the full encoder
set is useful as a broader transfer study.
