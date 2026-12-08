# SAMTok-v2: A Flexible-Prompt Object Tokenizer with Dense Grounded Data at Scale

<p align="center">
  <a href="https://samtok-v2.harboryuan.workers.dev/">Project Page</a> •
  <a href="">Paper</a> •
  <a href="https://huggingface.co/collections/MSALabPKU/samtok-v2">Hugging Face Collection</a> •
  <a href="https://huggingface.co/datasets/MSALabPKU/DenseWorld-v2">DenseWorld-v2</a> •
  <a href="https://huggingface.co/datasets/MSALabPKU/Re-RES">Re-RES</a> •
  <a href="https://huggingface.co/datasets/MSALabPKU/DGC-Bench">DGC-Bench</a>
</p>

SAMTok-v2 represents every image region with two discrete tokens (`<|mt_start|><|mt_XXXX|><|mt_YYYY|><|mt_end|>`), enabling an unmodified multimodal large language model (MLLM) to read and write regions through standard next-token prediction. A single checkpoint handles referring segmentation (RES / Re-RES / GRES / MRRS), dense grounded captioning (DGC), flexible-prompt region captioning (REGC), and general VQA.

## Highlights

- **Flexible-prompt object tokenizer (`t2d2k2048`).** Encodes any mask, box, or point prompt with SAM2.1 Hiera-L into a 2-level residual VQ code (2,048 codes/level) and decodes codes back into pixel masks.
- **DenseWorld-v2.** 11.2M SA-1B images with 1.01B object masks and dense phrase-to-mask grounded captions, read via keyed TFRecords (`tfd-utils>=1.3.0`).
- **Task experts & MOPD.** Specialized experts (RES Dr. GRPO, REGC CycleGRPO, DGC Stage-1, VQA base) are consolidated into one unified checkpoint via cold-start SFT and route-normalized multi-teacher on-policy distillation.

## Released Models & Datasets

All weights and datasets are hosted under [MSALabPKU/samtok-v2](https://huggingface.co/collections/MSALabPKU/samtok-v2):

### Models

| Model | Backbone | RES | Re-RES | GRES | MRRS | DGC | REGC | VQA | Hugging Face |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **SAMTok-v2-Tokenizer** | SAM2.1 Hiera-L | — | — | — | — | — | — | — | [MSALabPKU/SAMTok-v2-Tokenizer](https://huggingface.co/MSALabPKU/SAMTok-v2-Tokenizer) |
| **SAMTok-v2-0.8B** | Qwen3.5-0.8B | 75.2 | 82.2 | 74.4 | 78.2 | 59.7 | 59.2 | 63.9 | [MSALabPKU/SAMTok-v2-0.8B](https://huggingface.co/MSALabPKU/SAMTok-v2-0.8B) |
| **SAMTok-v2-2B** | Qwen3.5-2B | 77.1 | 83.9 | 79.3 | 80.4 | 62.2 | 60.8 | 73.0 | [MSALabPKU/SAMTok-v2-2B](https://huggingface.co/MSALabPKU/SAMTok-v2-2B) |
| **SAMTok-v2-4B** | Qwen3.5-4B | 78.4 | 85.0 | 79.5 | 81.7 | 65.5 | 68.6 | 79.1 | [MSALabPKU/SAMTok-v2-4B](https://huggingface.co/MSALabPKU/SAMTok-v2-4B) |
| **SAMTok-v2-9B** | Qwen3.5-9B | 79.2 | 85.8 | 80.5 | 82.3 | 64.8 | 64.9 | 80.7 | [MSALabPKU/SAMTok-v2-9B](https://huggingface.co/MSALabPKU/SAMTok-v2-9B) |
| **SAMTok-v2-27B** | Qwen3.8-27B | 79.7 | 86.2 | 81.6 | 83.1 | 65.6 | 68.3 | 80.4 | [MSALabPKU/SAMTok-v2-27B](https://huggingface.co/MSALabPKU/SAMTok-v2-27B) |

### Datasets & Benchmarks

| Resource | Description | Hugging Face |
|---|---|---|
| **DenseWorld-v2** | 11.2M SA-1B images with 1.01B masks and dense grounded captions | [MSALabPKU/DenseWorld-v2](https://huggingface.co/datasets/MSALabPKU/DenseWorld-v2) |
| **Re-RES** | 21,702 cleaned RefCOCO/+/g validation expressions paired with COCONut masks | [MSALabPKU/Re-RES](https://huggingface.co/datasets/MSALabPKU/Re-RES) |
| **DGC-Bench** | 300 SA-1B + 300 COCO densely annotated images for Grounded Recall evaluation | [MSALabPKU/DGC-Bench](https://huggingface.co/datasets/MSALabPKU/DGC-Bench) |

## Installation

```bash
git clone --recurse-submodules https://github.com/Multimedia-Semantic-Analytics-Lab/SAMTok-v2.git
cd SAMTok-v2
```

- **Tokenizer, SFT & RL (NeMo-RL container):** lightweight venvs layered on `nvcr.io/nvidia/nemo-rl:v0.7.0` with no compilation:
  ```bash
  docker run --gpus all -it nvcr.io/nvidia/nemo-rl:v0.7.0
  python3.13 jobs/env/setup_env.py            # builds /tmp/samtokv2_envs/{tokenizer,sft,rl}
  ```
  Override `SAMTOKV2_ENV_ROOT` to install elsewhere; check with `jobs/env/check_env.py`.
- **MOPD (isolated Python 3.12 / vLLM / verl environment):**
  ```bash
  bash jobs/mopd/setup_env.sh                 # builds /tmp/samtok-mopd-venv, inits submodules, applies verl.patch
  ```
  See [envs/mopd/README.md](envs/mopd/README.md) for details.

## Quick Inference

Generate text with inline mask tokens from any SAMTok-v2 MLLM and decode them with `RegionTokenizer`:

```python
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from datalib.mask_tokens import text_to_codes
from modeling.tokenizer import RegionTokenizer

model_id = "MSALabPKU/SAMTok-v2-4B"
model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto").eval()
processor = AutoProcessor.from_pretrained(model_id)

image = Image.open("example.jpg").convert("RGB")
messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": "Describe this image in detail. For each object you mention, output its segmentation mask inline, right after the phrase that refers to it."},
    ],
}]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
).to(model.device)
output = model.generate(**inputs, max_new_tokens=1024)
text = processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)

# Decode mask tokens back to binary masks at the original image resolution
codec = RegionTokenizer.load("MSALabPKU/SAMTok-v2-Tokenizer").to(model.device).eval()
codes = text_to_codes(text)
if codes:
    pixel_values = torch.from_numpy(np.array(image.resize((1024, 1024)))).permute(2, 0, 1)[None].to(model.device)
    logits = codec.decode(pixel_values, [torch.tensor(codes, dtype=torch.long, device=model.device)])[0]
    masks = F.interpolate(logits[:, None], size=(image.height, image.width), mode="bilinear", align_corners=False)[:, 0] > 0
```

## Data Format

Images and dense annotations use keyed TFRecords read with [tfd-utils](https://github.com/HarborYuan/tfd-utils) (`>=1.3.0`). A TFRecord pool is specified as `'<dir>/*.tfrecord'` or `'<dir>/*.tfrecord::<index>'`; indices built on another mount can be rebased once with `jobs/data/rebase_index.py`. See [docs/conventions.md](docs/conventions.md).

## Training Pipeline

The training pipeline follows the exact multi-stage order in Appendix A of the paper:

```
Stage 0: Object Tokenizer (t2d2k2048, frozen thereafter)
   └─> Stage 1: Mid-Training (DenseWorld-v2 DGC + Honey VQA; also serves as DGC Expert)
          ├──> Stage 2a: Joint SFT (~3.4M multi-task mixture) ──────────────────────┐
          └──> Stage 2a: Expert-SFT ──> RES Expert (Dr. GRPO)                       │
               + REGC Expert (CycleGRPO) + DGC Expert (Stage 1) + VQA Expert (Base) │
                                                    │                               ▼
                                                    └──> Stage 2b: Cold-Start SFT (~80K expert responses)
                                                                        │
                                                                        ▼
                                                         Stage 2b: MOPD (~100K prompts, 4 experts) ──> SAMTok-v2
```

### Stage 0: Object Tokenizer (`t2d2k2048`)

Freezes SAM2.1 Hiera-L image/prompt encoders and trains the region transformer, MLP, mask decoder, and 2x2048 RVQ (6 epochs, lr `8e-5`, global batch 1,024, prompt dropout `0.3` after epoch 1). Frozen for all subsequent stages.

```bash
export SAM2_CKPT_PATH="$PRETRAINED_DIR/sam2.1_hiera_large.pt"
export SA1B_IMAGE_DIR="$DATA_DIR/images"
export DENSE_LABEL_DIR="$DATA_DIR/annotations"

/tmp/samtokv2_envs/tokenizer/bin/python -m torch.distributed.run --nproc-per-node=8 \
    jobs/tokenizer/train.py --config jobs/tokenizer/t2d2k2048.yaml checkpoint.output_dir="$OUT_DIR/tokenizer"
```

### Stage 1: Mid-Training (DGC Expert)

Extends the MLLM vocabulary with 4,098 mask tokens (`jobs/sft/add_mask_tokens.py`), encodes dense grounded captions (`jobs/data/build_dgc.py`) and general VQA (`jobs/data/build_honey.py`, benchmark images in `datalib/exclusions/` filtered out), and runs packed Megatron-Bridge SFT (5,120 seq len, global batch 256, ~23K steps / 1 pass over ~11.2M SA-1B DGC + 106K COCO DGC + 969K VQA, lr `1e-5`, vision frozen). The Stage 1 checkpoint also serves directly as the **DGC Expert**. See [docs/sft.md](docs/sft.md).

```bash
/tmp/samtokv2_envs/tokenizer/bin/python -m torch.distributed.run --nproc-per-node=8 \
    jobs/data/build_dgc.py --tokenizer "$TOKENIZER_DIR" --sam2-checkpoint "$SAM2_CKPT_PATH" \
    --images "$DATA_DIR/images/*.tfrecord" --annotations "$DATA_DIR/annotations/*.tfrecord" --out "$DATA_DIR/dgc"
cat "$DATA_DIR/dgc/parts"/*.jsonl > "$DATA_DIR/stage1.jsonl"

BASE_MODEL="Qwen/Qwen3.5-4B" TRAIN_DATA="$DATA_DIR/stage1.jsonl" \
IMAGE_GLOBS="$DATA_DIR/images/*.tfrecord" OUT="$OUT_DIR/stage1_4b" SIZE="4b" \
    bash jobs/sft/stage1.sh
```

### Stage 2a: Task Experts

Branching from the Stage 1 checkpoint:
- **Joint SFT & Expert-SFT** ([docs/sft.md](docs/sft.md)): Train on the ~3.4M multi-task mixture (LoRA `r=256, alpha=512` + new vocab rows, lr `2e-5`, batch 64, 8K packed, 1 epoch). Joint SFT initializes the Stage 2b student; Expert-SFT initializes the RES Expert RL run:
  ```bash
  STAGE1_MODEL="$OUT_DIR/stage1_4b/checkpoints/iter_23000/hf" \
  TRAIN_DATA="$DATA_DIR/stage2_joint.jsonl" IMAGE_GLOBS="$DATA_DIR/images/*.tfrecord" \
  OUT="$OUT_DIR/stage2a_joint_4b" SIZE="4b" \
      bash jobs/sft/stage2_joint.sh
  ```
- **RES Expert (Dr. GRPO)** ([docs/rl.md](docs/rl.md)): RL on fixed-mix batches of 32 prompts (8 RES + 6 pos GRES + 6 no-target GRES + 12 MRRS), 8 rollouts/prompt, lr `1e-6`, KL `0.005`, clip `[0.2, 0.28]`, 96 steps, scored online by `modeling.rl.codec_server`:
  ```bash
  python jobs/rl/prepare_data.py \
      --res "$DATA_DIR/res.jsonl" --gres-target "$DATA_DIR/gres_pos.jsonl" \
      --gres-notarget "$DATA_DIR/gres_notarget.jsonl" --mrrs "$DATA_DIR/mrrs.jsonl" \
      --image-mode keys --steps 96 --batch 32 --mix 8,6,6,12 --out "$DATA_DIR/rl_res"

  MODEL_PATH="$OUT_DIR/expert_sft_hf" DATA_DIR="$DATA_DIR/rl_res" \
  CKPTS_DIR="$OUT_DIR/res_expert_rl" MOPD_IMAGE_GLOBS='["'"$DATA_DIR"'/images/*.tfrecord"]' \
      bash jobs/rl/grpo_res.sh
  ```
- **REGC Expert (CycleGRPO):** Trained with the external CycleGRPO framework on COCO-DGC and DAM crop examples (6 outer x 8 inner samples, global batch 128, lr `1e-6`, frozen tokenizer).
- **DGC Expert & VQA Expert:** Stage 1 checkpoint and same-size base model (with aligned shared vocabulary), respectively.

### Stage 2b: Cold-Start SFT & Multi-Teacher On-Policy Distillation (MOPD)

1. **Cold-Start SFT** ([docs/sft.md](docs/sft.md)): Fine-tunes the Joint SFT checkpoint on ~80K expert-generated responses (~20K/expert; LoRA `r=128, alpha=256`, lr `1e-5`, batch 64, max length 12K, 1 epoch, merge LoRA before MOPD):
   ```bash
   JOINT_MODEL="$OUT_DIR/stage2a_joint_4b/hf" TRAIN_DATA="$DATA_DIR/coldstart_80k.jsonl" \
   IMAGE_GLOBS="$DATA_DIR/images/*.tfrecord" OUT="$OUT_DIR/stage2b_coldstart_4b" SIZE="4b" \
       bash jobs/sft/stage2_coldstart.sh
   ```
2. **MOPD** ([docs/mopd.md](docs/mopd.md)): Distills all 4 experts on student rollouts over ~100K prompts (15K RES, 24K GRES, 30K MRRS, 16K REGC, 6K VQA, 9K DGC) using the route-normalized PPO clipped reverse-KL objective (batch 128, lr `1e-6`, 1 epoch):
   ```bash
   python jobs/mopd/prepare.py \
       --source res="$DATA_DIR/res.jsonl" --source gres="$DATA_DIR/gres.jsonl" \
       --source mrrs="$DATA_DIR/mrrs.jsonl" --source region_caption="$DATA_DIR/caption.jsonl" \
       --source vqa="$DATA_DIR/vqa.jsonl" --source dgc="$DATA_DIR/dgc.jsonl" \
       --image-mode keys --rows 100000 --out "$DATA_DIR/mopd_100k"

   cp jobs/mopd/env.example.sh jobs/mopd/paths.local.env
   # Edit jobs/mopd/paths.local.env with STUDENT_MODEL, *_TEACHER_MODEL, DATA_DIR, and MOPD_IMAGE_GLOBS
   bash jobs/mopd/train.sh --dry-run          # 4B default (or train_08b.sh / train_2b.sh / train_9b.sh)
   bash jobs/mopd/train.sh --preflight-only
   bash jobs/mopd/train.sh
   bash jobs/mopd/export.sh "$CKPTS_DIR/global_step_100" "$OUT_DIR/samtokv2_4b_hf"
   ```

## Evaluation

Evaluate any Hugging Face checkpoint (`MSALabPKU/SAMTok-v2-{0.8B,2B,4B,9B,27B}`) or local model on the paper's benchmark suite (see [docs/eval.md](docs/eval.md) for all flags, prompt protocols, and optional OpenAI-compatible LLM judge configuration):

```bash
# Re-RES directly from Hugging Face (or local tfd-utils TFRecords)
python jobs/eval/eval_seg.py --task reres --model MSALabPKU/SAMTok-v2-4B \
    --codec MSALabPKU/SAMTok-v2-Tokenizer --data-dir MSALabPKU/Re-RES --out-dir "$OUT_DIR/reres"

# RES / GRES / MRRS
python jobs/eval/eval_seg.py --task res  --model MSALabPKU/SAMTok-v2-4B --data-dir "$EVAL_DATA_ROOT/refcoco"  --image-dir "$COCO_TRAIN_DIR" --out-dir "$OUT_DIR/res"
python jobs/eval/eval_seg.py --task gres --model MSALabPKU/SAMTok-v2-4B --data-dir "$EVAL_DATA_ROOT/grefcoco" --image-dir "$COCO_TRAIN_DIR" --out-dir "$OUT_DIR/gres"
python jobs/eval/eval_seg.py --task mrrs --model MSALabPKU/SAMTok-v2-4B --data-dir "$EVAL_DATA_ROOT/mrrs"     --image-dir "$COCO_TRAIN_DIR" --out-dir "$OUT_DIR/mrrs"

# DGC-Bench (offline lexical/mask metrics + optional LLM judge via OPENAI_API_KEY / OPENAI_BASE_URL)
python jobs/eval/eval_dgc.py --model MSALabPKU/SAMTok-v2-4B --data-dir MSALabPKU/DGC-Bench --out-dir "$OUT_DIR/dgc"

# REGC (DLC-Bench zoom-in crop / full-image)
python jobs/eval/eval_regc.py --model MSALabPKU/SAMTok-v2-4B --data-dir "$EVAL_DATA_ROOT/DLC-Bench" --setting zoom --out-dir "$OUT_DIR/regc"

# Run the full suite across multiple GPUs
MODEL=MSALabPKU/SAMTok-v2-4B EVAL_DATA_ROOT="$EVAL_DATA_ROOT" COCO_TRAIN_DIR="$COCO_TRAIN_DIR" \
OUT_DIR="$OUT_DIR/eval_4b" bash jobs/eval/run_all.sh --dry-run
```

Object tokenizer reconstruction is evaluated with `jobs/tokenizer/eval.py`; general VQA (DocVQA, MMBench, MME, MMMU, RealWorldQA, SEED-Bench) uses [VLMEvalKit](https://github.com/open-compass/VLMEvalKit).

## Repository Structure

```
SAMTok-v2/
├── pyproject.toml           # NeMo-RL layered runtime extras (tokenizer, sft, rl)
├── datalib/                 # tfd-utils TFRecord readers, mask tokens, SFT packing, MOPD/RL image schemes
├── modeling/
│   ├── tokenizer/           # Stage 0: RegionTokenizer (SAM2 region encoder, residual VQ, mask losses)
│   ├── sft.py, data.py, packing.py  # Stage 1 / 2a / 2b: Megatron-Bridge packed SFT
│   ├── rl/                  # Stage 2a: Dr. GRPO reward, GPU codec HTTP server, MRRS slot dataset
│   ├── mopd/                # Stage 2b: MOPD prompt protocol, VQA vocab guards, preflight, resume
│   └── eval/                # Evaluation: RES, Re-RES, GRES, MRRS, DGC-Bench, REGC metrics & runners
├── jobs/
│   ├── env/                 # NeMo-RL environment builder and sanity check
│   ├── tokenizer/           # Stage 0 training and reconstruction eval
│   ├── data/                # DGC / Honey builders, length indexer, TFRecord index rebasing
│   ├── sft/                 # Mask-token init, Stage-1 Mid-Training, Stage-2a/2b SFT launchers
│   ├── rl/                  # Stage 2a RES Expert RL data prep and Dr. GRPO launcher
│   ├── mopd/                # Stage 2b MOPD env, data prep, training recipes, export, inference
│   ├── eval/                # Paper benchmark CLI entrypoints and multi-GPU runner
│   └── board/               # Lightweight SQLite + HTML training monitor
├── envs/mopd/               # Isolated Python 3.12 / vLLM / verl environment manifest
├── docs/                    # conventions.md, sft.md, rl.md, mopd.md, eval.md
├── tests/                   # CPU unit tests (tfd-utils, rl, mopd, eval)
└── third_parts/             # sam2, verl (+ verl.patch)
```

## Citation

```bibtex
@article{samtokv2,
  title   = {{SAMTok-v2}: A Flexible-Prompt Object Tokenizer with Dense Grounded Data at Scale},
  author  = {{SAMTok Team} and Yuan, Haobo and Sun, Yueyi and Wang, Yujing and
             Yang, Ceyuan and Duan, Haodong and Zhang, Xin and Zeng, Ming and
             Chen, Cheng and Mai, Guangcan and Qi, Lu and Tong, Yunhai and
             Zhang, Tao and Zhou, Yikang and Wang, Yuhao and Wang, Haochen and
             Wang, Jiacong and Shi, Qingyu and Gong, Dengxian and Hu, Zhengdong and
             Wu, Yuanzheng and Wang, Zhuochen and Peng, Bingyue and
             Yang, Ming-Hsuan and Li, Xiangtai},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

This project is released under the [Apache License 2.0](LICENSE).

## Acknowledgements

SAMTok-v2 builds on [SAM2](https://github.com/facebookresearch/sam2), [Qwen3.5](https://huggingface.co/Qwen), [tfd-utils](https://github.com/HarborYuan/tfd-utils), [Megatron-LM](https://github.com/NVIDIA/Megatron-LM), [Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge), [NeMo-RL](https://github.com/NVIDIA-NeMo/RL), [verl](https://github.com/verl-project/verl), and [VLMEvalKit](https://github.com/open-compass/VLMEvalKit).
