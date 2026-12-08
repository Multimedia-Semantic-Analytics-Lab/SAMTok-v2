# Benchmark Evaluation Guide

This guide documents the evaluation suite for SAMTok-v2, following Appendix C (*Evaluation Details*) of the paper. Every MLLM benchmark evaluates any released Hugging Face checkpoint (`MSALabPKU/SAMTok-v2-{0.8B,2B,4B,9B,27B}`) or local checkpoint directory paired with the frozen object tokenizer (`MSALabPKU/SAMTok-v2-Tokenizer`).

## Benchmarks at a Glance

| Benchmark | Splits / Data | Primary Metrics | Entrypoint |
|---|---|---|---|
| **Object Tokenizer** | COCO, LVIS, ADE20K, EntitySeg, Cityscapes (1,000 masks each; 5,000 total) | Mask IoU, Boundary-F (6 prompt modes: `p`, `b`, `m`, `pb`, `pm`, `bm`) | `jobs/tokenizer/eval.py` |
| **RES (Official)** | RefCOCO / RefCOCO+ (`val`, `testA`, `testB`) + RefCOCOg (`val`, `test`) — 8 splits | Mean gIoU (8 splits), cIoU, acc50 | `jobs/eval/eval_seg.py --task res` |
| **Re-RES** | `MSALabPKU/Re-RES` (RefCOCO/+/g `val`, repaired expressions + COCONut masks, 21,702 exprs) | Mean gIoU (3 splits), cIoU, acc50 | `jobs/eval/eval_seg.py --task reres` |
| **GRES** | gRefCOCO `val`, `testA`, `testB` (multi-target & no-target) | Mean gIoU (3 splits), cIoU, **N-acc**, **T-acc** | `jobs/eval/eval_seg.py --task gres` |
| **MRRS** | MR-RefCOCO / RefCOCO+ / RefCOCOg × 1–5 history rounds (15 splits) | Mean gIoU (15 splits), cIoU | `jobs/eval/eval_seg.py --task mrrs` |
| **DGC-Bench** | `MSALabPKU/DGC-Bench` (300 SA-1B + 300 COCO images) | Grounded Recall (GR), Precision (P), mIoU, Language Recall; Coverage (Cov) & Correctness (Corr) with LLM judge | `jobs/eval/eval_dgc.py` |
| **REGC (DLC-Bench)** | DLC-Bench (100 objects; zoom-in crop and full-image settings) | Pos, Neg, Avg = (Pos + Neg) / 2 (LLM judge) | `jobs/eval/eval_regc.py` |
| **General VQA** | DocVQA, MMBench (EN dev), MME, MMMU (val), RealWorldQA, SEED-Bench (IMG) | 6-benchmark equal mean (MME scaled by 100 / 2800) | [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) |

All scores are reported on a 0–100 scale. All multi-split summaries use unweighted (equal-weight) means across splits.

---

## Segmentation Prompt Protocols (RES / Re-RES / GRES / MRRS)

Choose `--protocol` to match the training stage of the checkpoint:

| Setting | `--protocol std` (Joint SFT) | `--protocol v2` (Expert-SFT, RES Expert, MOPD — default) |
|---|---|---|
| **RES / Re-RES** | `Please segment {phrase} in this image.` | `Segment one COCO instance: {phrase}` |
| **GRES** | `Please segment: {phrase}` | `Segment all matching COCO instances, or say none: {phrase}` |
| **MRRS first turn** | Original question | Original question + ` Always output a mask.` |
| **MRRS earlier replies** | Original templated reply (`Sure, <obj>.`) | `<obj>.` (comma-separated when multiple) |
| **Thinking (`--seg-think`)** | `off` (default for `std`) | `open` (adaptive `<think>`, default for `v2`) |

Mask tokens are parsed strictly from the post-reasoning answer (after the last `</think>`); unclosed thinking blocks or responses with no valid object token group yield an empty mask. Decoded tokenizer logits are resized with bilinear interpolation to the original annotation resolution and thresholded at `0`.

---

## Running Benchmarks

### 1. Official RES & Re-RES

```bash
# Official RES (8 splits, single GPU)
python jobs/eval/eval_seg.py --task res \
    --model MSALabPKU/SAMTok-v2-4B \
    --codec MSALabPKU/SAMTok-v2-Tokenizer \
    --data-dir "$EVAL_DATA_ROOT/refcoco" \
    --image-dir "$COCO_TRAIN_DIR" \
    --out-dir "$OUT_DIR/res"

# Re-RES directly from Hugging Face (or a directory of tfd-utils TFRecords / JSONL / Parquet)
python jobs/eval/eval_seg.py --task reres \
    --model MSALabPKU/SAMTok-v2-4B \
    --codec MSALabPKU/SAMTok-v2-Tokenizer \
    --data-dir MSALabPKU/Re-RES \
    --out-dir "$OUT_DIR/reres"
```

Re-RES defaults to the paper protocol (`--reres-caption after --reres-mask coconut`, dropping unfixable expressions: 9,037 RefCOCO + 8,904 RefCOCO+ + 3,761 RefCOCOg = 21,702 expressions). When evaluating local `tfd-utils` TFRecords (`<dataset>_val.tfrecord`), pass `--data-dir "$EVAL_DATA_ROOT/rerefer"` (images are read directly from the TFRecord via `datalib.tfrecords`).

### 2. GRES & MRRS

```bash
# GRES (val, testA, testB)
python jobs/eval/eval_seg.py --task gres \
    --model MSALabPKU/SAMTok-v2-4B \
    --data-dir "$EVAL_DATA_ROOT/grefcoco" \
    --image-dir "$COCO_TRAIN_DIR" \
    --out-dir "$OUT_DIR/gres"

# MRRS (15 splits: RefCOCO/+/g x rounds 1..5; history masks re-encoded by --codec)
python jobs/eval/eval_seg.py --task mrrs \
    --model MSALabPKU/SAMTok-v2-4B \
    --data-dir "$EVAL_DATA_ROOT/mrrs" \
    --image-dir "$COCO_TRAIN_DIR" \
    --out-dir "$OUT_DIR/mrrs"
```

Metric notes:
- **GRES**: Predicted masks are unioned and compared against the union of reference targets. Empty GT with empty prediction receives `IoU = 1.0` (`N-acc` credit); a false-positive mask on an empty GT receives `IoU = 0.0` and adds its area to the cumulative union (lowering `cIoU`). `N-acc` and `T-acc` test mask emptiness (`area == 0`) with no IoU threshold.
- **MRRS**: Reference masks from earlier rounds are encoded on the fly using `--codec`, and each target turn is scored independently. The summary score is the equal-weighted mean gIoU across all 15 `(dataset, round)` splits.

### 3. DGC-Bench (Dense Grounded Captioning)

Images are capped at 2,048 visual tokens (`--max-pixels 2097152`, matching the training budget) with greedy decoding and thinking disabled (`--max-new-tokens 512`).

```bash
# Step 1: Inference + offline lexical/mask scoring (no API key needed)
python jobs/eval/eval_dgc.py \
    --model MSALabPKU/SAMTok-v2-4B \
    --codec MSALabPKU/SAMTok-v2-Tokenizer \
    --data-dir MSALabPKU/DGC-Bench \
    --out-dir "$OUT_DIR/dgc"

# Step 2 (optional): Full paper scoring with an OpenAI-compatible LLM judge
# Paper uses Mistral Medium 3.5 at temperature 0 for synonymy, coverage, and correctness.
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"   # or any OpenAI-compatible endpoint
python jobs/eval/eval_dgc.py --mode score \
    --data-dir MSALabPKU/DGC-Bench \
    --out-dir "$OUT_DIR/dgc" \
    --use-judge --judge-model mistral-medium-latest
```

Scoring details (Appendix C.4):
- Predictions are parsed at `<p>phrase</p>` boundaries, pairing each phrase with the immediately following object token groups and merging multi-object masks into one union mask on a 384 px longest-side grid (nearest-neighbor resize).
- Reference associations with identical object-ID sets are deduplicated into a single reference item carrying all collapsed phrase alternatives (3,701 items on SA-1B, 2,549 on COCO).
- Greedy one-to-one matching runs in generated order with `IoU >= 0.5`, repeated-mask suppression at `IoU >= 0.9`, lexical pre-filtering, and optional LLM synonym verification.
- Precision (`P`) validates every decodable prediction that either matches a reference item or reaches `IoU >= 0.5` with a phrase-compatible object in the full annotated pool.
- Summary DGC score is the unweighted mean of SA-1B and COCO grounded recall (`GR`).

### 4. REGC (DLC-Bench Region Captioning)

```bash
# Zoom-in crop setting (paper delivered-model default: crops every target object)
python jobs/eval/eval_regc.py --mode infer --setting zoom \
    --model MSALabPKU/SAMTok-v2-4B \
    --codec MSALabPKU/SAMTok-v2-Tokenizer \
    --data-dir "$EVAL_DATA_ROOT/DLC-Bench" \
    --out-dir "$OUT_DIR/regc_zoom"

# Full-image setting
python jobs/eval/eval_regc.py --mode infer --setting full \
    --model MSALabPKU/SAMTok-v2-4B \
    --data-dir "$EVAL_DATA_ROOT/DLC-Bench" \
    --out-dir "$OUT_DIR/regc_full"

# Score with an OpenAI-compatible LLM judge (paper uses Llama-3.1-8B-Instruct at temp=0)
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="http://localhost:8000/v1"    # e.g. local vLLM / OpenAI-compatible server
python jobs/eval/eval_regc.py --mode score \
    --data-dir "$EVAL_DATA_ROOT/DLC-Bench" \
    --out-dir "$OUT_DIR/regc_zoom" \
    --judge-model meta-llama/Llama-3.1-8B-Instruct
```

Zoom-in crop construction follows Appendix C.3: tight target bounding box expanded 1.5× around its center, aspect ratio capped at 4:1, minimum side 112 px, clamped to image bounds, downscaled to 1,024 px longest side (Lanczos for image, nearest-neighbor for mask).

### 5. Multi-GPU Execution

Every script supports crash-safe sharded inference (`--shard i/N --mode infer`) followed by a single `--mode score` pass. Use `jobs/eval/run_all.sh` to run the suite across GPUs:

```bash
MODEL=MSALabPKU/SAMTok-v2-4B \
EVAL_DATA_ROOT=/path/to/eval_data \
COCO_TRAIN_DIR=/path/to/coco2014/train2014 \
OUT_DIR=./eval_out/samtok_v2_4b \
GPUS=0,1,2,3,4,5,6,7 \
bash jobs/eval/run_all.sh
```

Preview commands without launching GPUs via `bash jobs/eval/run_all.sh --dry-run` (or pass `--dry-run` to any individual script). For 27B checkpoints that span multiple GPUs, pass `--device-map auto`.

### 6. General VQA (VLMEvalKit)

General VQA evaluation uses [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) with greedy decoding, thinking disabled, and `max_new_tokens=2048` on `DocVQA_VAL`, `MMBench_DEV_EN`, `MME`, `MMMU_DEV_VAL`, `RealWorldQA`, and `SEEDBench_IMG`. The six-benchmark average weights each dataset equally after scaling the MME total (max 2,800) by `100 / 2800`.
