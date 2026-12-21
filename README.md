# 3D-aware pretraining benchmark

This extension operationalizes the question:

> Does 3D-aware pretraining improve visual encoder transfer to 2D visual place
> recognition?

It compares encoder representations under the same VPR data, augmentation,
metric-learning loss, image resolution, and probe configuration. The supplied
configs train SALAD by default. The current DINOv2-B baseline fine-tunes its
last four transformer blocks, while the 3D-aware encoder configs remain frozen.
`--probe boq` and `--probe gem` replace the complete probe config with
controlled presets.

## Implemented encoders

| Config | Extracted representation | Matched control | Patch / channels |
|---|---|---|---|
| `dinov2_vitb.yaml` | DINOv2 ViT-B/14 | standalone 2D baseline | 14 / 768 |
| `depth_anything_v2_vitb14.yaml` | Depth Anything V2-B final ViT block | DINOv2-B/14 | 14 / 768 |
| `moge2_vitb14.yaml` | MoGe-2-B-normal final ViT block | DINOv2-B/14 | 14 / 768 |
| `dinov3.yaml` | DINOv3 ViT-L/16 | VGGT-Omega | 16 / 1024 |
| `pi3.yaml` | `Pi3.encoder` | DINOv2-L/14-reg | 14 / 1024 |
| `vggt.yaml` | `VGGT.aggregator.patch_embed` | DINOv2-L/14 | 14 / 1024 |
| `vggt_omega.yaml` | `VGGTOmega.aggregator.patch_embed` | DINOv3-L/16 | 16 / 1024 |
| `da3.yaml` | `DepthAnything3.model.backbone.pretrained` | DINOv2-L/14 | 14 / 2048 |
| `mast3r.yaml` | MASt3R CroCo ViT encoder | size-matched, not architecture-identical | 16 / 1024 |
| `mast3r_adapter.yaml` | MASt3R + retrieval-only low-rank residual adapter | MASt3R frozen/last-block tuning | 16 / 1024 |
| `mast3r_dual_lora.yaml` | MASt3R dual-path attention LoRA | MASt3R last-four-block tuning | 16 / 1024 |

The current DINOv2-B configuration is smaller than the DINOv2-L encoders used
by Pi3 and VGGT, so it is a cross-architecture baseline rather than their
architecture-matched control.

Every adapter returns a `BackboneOutput` containing `[B,C,H,W]` local features
and an optional `[B,C]` global token. Inputs are raw RGB tensors in `[0,1]`;
each adapter applies its native normalization. The benchmark uses a mean-pooled
global token for SALAD because DA3 and MASt3R do not expose a directly
comparable CLS token.

Depth Anything V2-B represents monocular relative-depth supervision. MoGe-2-B
represents monocular point-map, metric-depth, and surface-normal supervision.
Both wrappers expose only normalized final-block ViT tokens: no intermediate
fusion, DPT layer, geometry neck, or depth/point/normal decoder remains in the
benchmark model. CLS is optional and register tokens are never spatial tokens.
At the canonical wrapper-test resolution, `280 x 280` produces `[B,768,20,20]`; rectangular
`280 x 392` produces `[B,768,20,28]`.

## Installation

Install the base environment:

```bash
conda env create -f environment.yml
conda activate openvpr
```

DINOv2 and DINOv3 adapters support official Torch Hub repositories and local
checkouts. The current `dinov2_vitb.yaml` uses `external/dinov2` and a local
`weights_path`. Clone all external repositories and write their absolute paths
to the corresponding files in `config/benchmark/` with:

```bash
python scripts/setup_external_repos.py
```

Existing Git checkouts are preserved. Use `--dry-run` to preview the clone and
configuration actions, or `--external-dir /path/to/checkouts` to choose another
location.

For the two Base depth models, clone the official repositories and download the
official general Depth Anything V2 checkpoint:

```bash
git clone https://github.com/DepthAnything/Depth-Anything-V2.git external/Depth-Anything-V2
git clone https://github.com/microsoft/MoGe.git external/MoGe
# Place depth_anything_v2_vitb.pth (relative depth, not NYUv2/KITTI metric)
# in external/Depth-Anything-V2/checkpoints/.
```

MoGe defaults to `Ruicheng/moge-2-vitb-normal`. It also accepts a local
`model.pt` or directory containing `model.pt`; set `local_files_only: true` for
offline/cache-only use. Depth Anything V2 requires an explicit local checkpoint
and records its SHA-256.

Do not broadly install either upstream requirements file into the OpenVPR
environment or replace PyTorch, Torchvision, CUDA, Lightning, or xFormers. If
editable source installation is necessary, inspect missing imports first and
use `pip install -e external/Depth-Anything-V2 --no-deps` and
`pip install -e external/MoGe --no-deps`, then add only genuinely missing
lightweight dependencies. Imports are lazy, so these projects are not required
to import OpenVPRLab.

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

Frozen and FT4 examples (SALAD can be replaced by `gem` or `boq`):

```bash
python run.py --config config/benchmark/depth_anything_v2_vitb14.yaml --probe salad --num_unfrozen_blocks 0 --devices 0,1
python run.py --config config/benchmark/depth_anything_v2_vitb14.yaml --probe salad --num_unfrozen_blocks 4 --devices 0,1
python run.py --config config/benchmark/moge2_vitb14.yaml --probe salad --num_unfrozen_blocks 0 --devices 0,1
python run.py --config config/benchmark/moge2_vitb14.yaml --probe salad --num_unfrozen_blocks 4 --devices 0,1
```

Each retained ViT-B/14 has 86,580,480 encoder parameters. Frozen runs train 0
encoder parameters; FT4 trains 28,359,168 (last four blocks plus final norm).
The default 768-channel SALAD has 1,411,009 parameters, so the benchmark total
is 87,991,489, with 1,411,009 trainable when frozen or 29,770,177 in FT4.
These encoder-only counts intentionally exclude discarded upstream decoders.

`checkpoint_audit()` records checkpoint identity/path/SHA, incompatible keys,
encoder type/counts, patch/channels, normalization, final-layer policy, and
token shapes. `compare_final_block_weights()` optionally compares a separately
loaded vanilla DINOv2-B final block and reports exact/RMS/maximum differences;
it never downloads or substitutes vanilla weights.

Train the post-encoder MASt3R adapter at rank 32, or compare it with tuning the
last four encoder blocks:

```bash
python run.py --config config/benchmark/mast3r_adapter.yaml --devices 0,1
python run.py --config config/benchmark/mast3r.yaml --num_unfrozen_blocks 4 --devices 0,1
```

The adapter accepts ranks 16, 32, and 64 through `--adapter-rank`. It operates
token-wise on the final MASt3R patch tokens, starts as an exact identity due to
its zero-initialized up projection, and is the only trainable backbone module.
The encoder runs once; unmodified tokens are retained by
`encode_token_branches()` for the geometry decoder while only adapted tokens
are converted to SALAD's spatial feature map. Adapter checkpoint keys use the
distinct `backbone.retrieval_adapter.*` namespace.

Run all three adapter ranks in the controlled matrix with:

```bash
python scripts/run_benchmark_matrix.py \
  --backbones mast3r_adapter \
  --adapter-ranks 16 32 64 \
  --probes salad \
  --devices 0,1
```

The separate dual-path LoRA strategy wraps only `attn.qkv` and `attn.proj` in
the final four MASt3R encoder blocks. It keeps one frozen copy of each base
projection and runs a shared frozen stem followed by an unmodified geometry
tail and a LoRA-enabled retrieval tail. Retrieval training automatically sets
`need_geometry=False`, avoiding the geometry-tail computation; direct backbone
calls default to both paths for invariance checks and geometry integration.

Train the default rank-8, alpha-16 configuration:

```bash
python run.py --config config/benchmark/mast3r_dual_lora.yaml --devices 0,1
```

Run the initial rank sweep (`alpha = 2r`):

```bash
python scripts/run_benchmark_matrix.py \
  --backbones mast3r_dual_lora \
  --lora-ranks 4 8 16 \
  --probes salad \
  --devices 0,1
```

LoRA is never merged into the base weights. Full checkpoints separate its
parameters under keys containing `attn.qkv.lora_*` and `attn.proj.lora_*`;
`lora_state_dict()` exports only those adapter tensors.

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

To resume only a failed DINOv3 SALAD run while leaving every completed
experiment untouched, constrain the matrix selection to that experiment:

```bash
python scripts/run_benchmark_matrix.py \
  --run-id <run-id> \
  --resume \
  --backbones dinov3 \
  --probes salad \
  --unfrozen-blocks 4 \
  --seeds 42 \
  --devices 0,1
```

`config/benchmark/dinov3.yaml` uses two 30-image microbatches per GPU for an
effective batch size of 60 during ViT-L fine-tuning.

### Backbone smoke test

Before running the full matrix, load every configured backbone and execute one
minimal train batch plus one validation batch:

```bash
python scripts/smoke_test_backbones.py --devices 0,1
```

The smoke runner uses two places with two images each per GPU, disables data
loader workers, continues after individual failures, and prints a final
PASS/FAIL summary. This checks repository imports, upstream checkpoint loading,
the backbone/aggregator interface, forward and backward passes, and optimizer
construction without producing a normal training run. Test only selected
backbones or inspect the commands with:

```bash
python scripts/smoke_test_backbones.py \
  --backbones dinov2_vitb pi3 vggt \
  --devices 0 \
  --dry-run
```

Populate each config's `repo_path`, `weights_path`, or `checkpoint_path` before
running it. A nonzero script exit status means at least one backbone failed.

Real-weight tests are opt-in via `DEPTH_ANYTHING_V2_REPO`,
`DEPTH_ANYTHING_V2_CHECKPOINT`, `MOGE_REPO`, and `MOGE_MODEL`:

```bash
pytest -q tests/test_external_depth_backbones.py
python scripts/smoke_test_backbones.py --backbones depth_anything_v2_vitb14 --devices 0,1 --fail-fast
python scripts/smoke_test_backbones.py --backbones moge2_vitb14 --devices 0,1 --fail-fast
```

The latter commands are the documented two-GPU, one-batch DDP checks. Every
rank constructs the same CPU-initialized modules; constructors create no CUDA
tensors. Pre-cache MoGe or use `local_files_only: true` with a shared cache to
avoid concurrent downloads. Missing imports/checkpoints/cache entries and
checkpoints without encoder keys fail loudly; no vanilla/random fallback exists.

The hyperparameters for each experiment are saved as `hparams.yaml`, for
example `logs/dinov2_vitb14/SALAD/20260804_103045/hparams.yaml`. Run directories
use the start time in `YYYYMMDD_HHMMSS` format.

`datamodule.batch_size` is per process. With `cross_device_batch: true`,
descriptors and labels are gathered with gradients before mining, so every rank
uses the global DDP batch. Gradients remain valid through the descriptor
collective.

The default optimizer is AdamW with a base learning rate of `6e-5` and weight
decay `9.5e-9`. A step-based `LinearLR` starts at the full learning rate and
decays to 20% (`1.2e-5`) over 5,590 optimizer steps, then remains constant.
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

Model weights are saved under the corresponding timestamped run directory, for
example `logs/dinov2_vitb14/SALAD/YYYYMMDD_HHMMSS/checkpoints`.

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

The strongest main claim should eventually come from within-family pairs, such
as DINOv2-L versus Pi3/VGGT and DINOv3-L versus VGGT-Omega. The current
DINOv2-B configuration is a smaller cross-architecture baseline and should be
reported as such.
