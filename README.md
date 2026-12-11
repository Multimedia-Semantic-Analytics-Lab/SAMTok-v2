# SAMTok-v2: A Flexible-Prompt Object Tokenizer with Dense Grounded Data at Scale

**SAMTok Team: ByteDance, UC Merced, PKU, WHU**

[🌐 Project Page](https://samtok-v2.harboryuan.workers.dev/) · [📂 GitHub](https://github.com/Multimedia-Semantic-Analytics-Lab/SAMTok-v2) · [📜 Paper](https://arxiv.org/abs/2612.14240) · [🤗 Collection](https://huggingface.co/collections/MSALabPKU/samtok-v2-6b1752ff172c86ff9f674555) · [📓 Demo Notebook](notebooks/demo.ipynb)

![SAMTok-v2 overview](https://samtok-v2.harboryuan.workers.dev/img/teaser.webp)

SAMTok-v2 represents any image region with two discrete tokens (`<|mt_start|><|mt_XXXX|><|mt_YYYY|><|mt_end|>`), enabling unmodified Qwen3.5 and Qwen3.8 MLLMs to handle pixel-level segmentation, region understanding, dense grounded captioning, and general VQA via standard next-token prediction.

## Highlights

- **Flexible-prompt object tokenizer (`t2d2k2048`).** Built on SAM 2.1 Hiera-L with a 2×2,048 residual VQ codebook; encodes point, box, or mask prompts into two tokens and decodes them back into pixel masks.
- **DenseWorld-v2.** 11.2M SA-1B images with 1.01B object masks and dense phrase-to-mask grounded captions for large-scale mid-training.
- **Task experts & MOPD.** Consolidates specialized task experts (RES, REGC, DGC, VQA) into a single unified checkpoint via cold-start SFT and multi-teacher on-policy distillation.
- **Re-RES & DGC-Bench.** Two benchmarks for cleaned referring expression segmentation and dense grounded captioning.

## News

- **December 2026:** Released the paper, code, object tokenizer, and SAMTok-v2 models (0.8B to 27B).

## Installation

Requires Python ≥ 3.10, PyTorch matching your CUDA driver, and `transformers>=5.6`:

```bash
git clone --recurse-submodules https://github.com/Multimedia-Semantic-Analytics-Lab/SAMTok-v2.git
cd SAMTok-v2
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu129  # match your CUDA driver
pip install -e ".[inference]"
pip install flash-linear-attention  # optional fast kernels for Qwen3.5 / Qwen3.8
```

`causal-conv1d` is an optional extra kernel. It has no universal wheel on PyPI and building it from
source needs an `nvcc` whose CUDA version matches the one PyTorch was compiled with, so install the
prebuilt wheel that matches your CUDA, PyTorch and Python from
[its releases](https://github.com/Dao-AILab/causal-conv1d/releases) (wheels cover PyTorch 2.6-2.10):

```bash
pip install https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0+cu12torch2.9cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
```

The object tokenizer loads SAM 2 from the `third_parts/sam2` submodule, so keep `--recurse-submodules`
in the clone above; a plain clone fails later with `ModuleNotFoundError: No module named 'sam2'`.

## Getting Started

The example below runs referring segmentation and region captioning on a COCO image:

```python
import io
import urllib.request

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from modeling.tokenizer import RegionTokenizer, decode_masks, encode_regions

model_id = "MSALabPKU/SAMTok-v2-4B"
model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto").eval()
processor = AutoProcessor.from_pretrained(model_id)
codec = RegionTokenizer.load("MSALabPKU/SAMTok-v2-Tokenizer").to("cuda").eval()


def ask(image, question, max_new_tokens=1024, **template_kwargs):
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": question}]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        **template_kwargs,
    ).to(model.device)
    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    text = processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
    return text.split("<|im_end|>")[0]


url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(io.BytesIO(urllib.request.urlopen(url).read())).convert("RGB")

# Referring segmentation
answer = ask(image, "Segment one COCO instance: the cat on the left")
masks = decode_masks(codec, image, answer)  # (1, H, W) bool
print(masks.shape, int(masks.sum()), "mask pixels")

# Region captioning
region = encode_regions(codec, image, masks=masks)[0]
caption = ask(image, f"Describe the region {region} in detail.", enable_thinking=False, max_new_tokens=512)
print(region)
print(caption.strip())
```

For point or box inputs to the MLLM, first decode to a mask and re-encode it:

```python
mask = decode_masks(codec, image, encode_regions(codec, image, boxes=[[14, 57, 316, 474]])[0])  # or points=[[[x, y]]]
region = encode_regions(codec, image, masks=mask)[0]
print(mask.shape, int(mask.sum()), "mask pixels")
print(region)
```

See the [interactive demo notebook](notebooks/demo.ipynb) (also in [Colab](https://colab.research.google.com/github/Multimedia-Semantic-Analytics-Lab/SAMTok-v2/blob/main/notebooks/demo.ipynb)) for executed visual outputs across RES, GRES, MRRS, DGC, REGC, and VQA, or run the CLI demo:

```bash
python jobs/demo/run.py --model MSALabPKU/SAMTok-v2-4B --out demo_out
```

## Models

Main results across benchmarks (Table 2 of the paper, 0–100 scale; see [docs/eval.md](docs/eval.md) for metric details):

| Model | Base model | RES | Re-RES | GRES | MRRS | DGC | REGC | VQA |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [SAMTok-v2-0.8B](https://huggingface.co/MSALabPKU/SAMTok-v2-0.8B) | [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 75.2 | 82.2 | 74.4 | 78.2 | 59.7 | 59.2 | 63.9 |
| [SAMTok-v2-2B](https://huggingface.co/MSALabPKU/SAMTok-v2-2B) | [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | 77.1 | 83.9 | 79.3 | 80.4 | 62.2 | 60.8 | 73.0 |
| [SAMTok-v2-4B](https://huggingface.co/MSALabPKU/SAMTok-v2-4B) | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 78.4 | 85.0 | 79.5 | 81.7 | 65.5 | 68.6 | 79.1 |
| [SAMTok-v2-9B](https://huggingface.co/MSALabPKU/SAMTok-v2-9B) | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | 79.2 | 85.8 | 80.5 | 82.3 | 64.8 | 64.9 | 80.7 |
| [SAMTok-v2-27B](https://huggingface.co/MSALabPKU/SAMTok-v2-27B) | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 79.7 | 86.2 | 81.6 | 83.1 | 65.6 | 68.3 | 80.4 |

[SAMTok-v2-Tokenizer](https://huggingface.co/MSALabPKU/SAMTok-v2-Tokenizer) mask reconstruction IoU across six prompt types (Table 1 of the paper):

| Tokenizer | Point | Box | Mask | Point + Box | Point + Mask | Box + Mask |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| SAMTok | 5.6 | 12.3 | 22.7 | 14.8 | 40.6 | 71.2 |
| SAMTok-v2 | 62.6 | 67.7 | 70.9 | 69.6 | 71.9 | 71.8 |

## Data and Benchmarks

| Dataset | Content |
|:---|:---|
| [DenseWorld-v2](https://huggingface.co/datasets/MSALabPKU/DenseWorld-v2) | 11.2M SA-1B images with 1.01B masks and dense phrase-to-mask grounded captions |
| [Re-RES](https://huggingface.co/datasets/MSALabPKU/Re-RES) | 21,702 cleaned RefCOCO/+/g validation expressions paired with COCONut masks |
| [DGC-Bench](https://huggingface.co/datasets/MSALabPKU/DGC-Bench) | 300 SA-1B + 300 COCO images with dense reference captions and object pools |

SA-1B images are obtained separately from [Meta AI](https://ai.meta.com/datasets/segment-anything/). Data and TFRecord formats (`tfd-utils`) are documented in [docs/conventions.md](docs/conventions.md).

## Evaluation

Install the evaluation extra and prepare data per [docs/eval.md](docs/eval.md#setup-and-data):

```bash
pip install -e ".[inference,eval]"

# Single benchmark (RES on RefCOCO/+/g)
python jobs/eval/eval_seg.py --task res --model MSALabPKU/SAMTok-v2-4B \
    --data-dir "$EVAL_DATA_ROOT/refcoco" --image-dir "$COCO_TRAIN_DIR" --out-dir out/res

# Full suite (RES, Re-RES, GRES, MRRS, DGC-Bench, REGC) on 8 GPUs
MODEL=MSALabPKU/SAMTok-v2-4B EVAL_DATA_ROOT=/path/to/eval_data COCO_TRAIN_DIR=/path/to/coco2014/train2014 \
RERES_SOURCE=/path/to/Re-RES DGC_SOURCE=/path/to/DGC-Bench \
OUT_DIR=out/samtok_v2_4b bash jobs/eval/run_all.sh
```

See [docs/eval.md](docs/eval.md) for all tasks, LLM judge options, tokenizer evaluation (`jobs/tokenizer/benchmark.py`), and General VQA ([VLMEvalKit](https://github.com/open-compass/VLMEvalKit)). Because models run in `bf16`, scores may vary slightly (<1 point on segmentation) across GPU architectures and batch sizes.

## Training

SFT stages use [ms-swift](https://github.com/modelscope/ms-swift) ([envs/megatron](envs/megatron/README.md) for Stage 1, [envs/swift](envs/swift/README.md) for Stage 2); tokenizer and RL stages layer on the [NeMo-RL](https://github.com/NVIDIA-NeMo/RL) container (`python3.13 jobs/env/setup_env.py`); MOPD uses an isolated `verl` + `vLLM` environment ([envs/mopd](envs/mopd/README.md)).

| Stage | Description | Code | Guide |
|:---|:---|:---|:---|
| 0. Object tokenizer | `t2d2k2048` on SA-1B (frozen afterwards) | `jobs/tokenizer/` | `jobs/tokenizer/t2d2k2048.yaml` |
| 1. Mid-training | DenseWorld-v2 DGC + VQA replay (also serves as DGC Expert) | `jobs/data/`, `jobs/sft/stage1.sh` | [docs/sft.md](docs/sft.md) |
| 2a. Experts | Joint SFT, Expert-SFT, and RES Expert (Dr. GRPO) | `jobs/sft/stage2_joint.sh`, `jobs/rl/` | [docs/sft.md](docs/sft.md), [docs/rl.md](docs/rl.md) |
| 2b. Integration | Cold-start SFT on expert responses, then MOPD | `jobs/sft/stage2_coldstart.sh`, `jobs/mopd/` | [docs/sft.md](docs/sft.md), [docs/mopd.md](docs/mopd.md) |

The REGC Expert (CycleGRPO) is trained externally; the VQA Expert is the same-size base model.

Stage 0 tokenizer example (8 GPUs):

```bash
export SAM2_CKPT_PATH=/path/to/sam2.1_hiera_large.pt
export SA1B_IMAGE_DIR=/path/to/sa1b/images
export DENSE_LABEL_DIR=/path/to/sa1b/annotations
/tmp/samtokv2_envs/tokenizer/bin/python -m torch.distributed.run --nproc-per-node=8 \
    jobs/tokenizer/train.py --config jobs/tokenizer/t2d2k2048.yaml checkpoint.output_dir=out/tokenizer
```

## Repository Structure

```text
SAMTok-v2/
├── modeling/
│   ├── tokenizer/   # object tokenizer (SAM 2 region encoder, residual VQ) and helpers
│   ├── swift/       # ms-swift plugins for Stage 1 & Stage 2 SFT
│   ├── rl/          # Dr. GRPO reward and GPU tokenizer server
│   ├── mopd/        # MOPD prompt protocol, vocabulary guards, preflight checks
│   └── eval/        # benchmark datasets, prompts, metrics, and runner
├── datalib/         # TFRecord readers, mask-token format, MOPD data
├── jobs/            # entry points: demo, tokenizer, data, sft, rl, mopd, eval
├── notebooks/       # interactive demo notebook with executed outputs
├── docs/            # data conventions and per-stage guides
├── envs/            # pinned environments: megatron, swift, mopd
├── assets/          # visual case examples
└── third_parts/     # SAM 2 and verl submodules (+ verl.patch)
```

## License

Released under the [Apache 2.0 License](LICENSE). Built on [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/LICENSE), [Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE), and [SAM 2.1](https://github.com/facebookresearch/sam2/blob/main/LICENSE) (all Apache 2.0).

## Acknowledgements

SAMTok-v2 builds on [SAMTok](https://github.com/bytedance/Sa2VA/tree/main/projects/samtok), [SAM 2](https://github.com/facebookresearch/sam2), [Qwen3.5 / Qwen3.8](https://huggingface.co/Qwen), [DenseWorld-1M](https://arxiv.org/abs/2506.24102), [COCONut](https://github.com/bytedance/coconut_cvpr2024), [Describe Anything](https://github.com/NVlabs/describe-anything), [tfd-utils](https://github.com/HarborYuan/tfd-utils), [ms-swift](https://github.com/modelscope/ms-swift), [Megatron-LM](https://github.com/NVIDIA/Megatron-LM), [NeMo-RL](https://github.com/NVIDIA-NeMo/RL), [verl](https://github.com/verl-project/verl), and [VLMEvalKit](https://github.com/open-compass/VLMEvalKit).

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
  journal = {arXiv preprint arXiv:2612.14240},
  year    = {2026}
}
```
