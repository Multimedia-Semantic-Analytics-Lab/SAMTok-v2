# Benchmark Evaluation

All scripts in `jobs/eval/` evaluate any `MSALabPKU/SAMTok-v2-*` Hub checkpoint or local directory with the frozen tokenizer (`--codec`, default `MSALabPKU/SAMTok-v2-Tokenizer`). Scores are on a 0–100 scale with equal-weight means across splits; see Appendix C of the paper for full metric definitions.

## Benchmarks

| Benchmark | Splits / Data | Primary Metrics | Entrypoint |
|---|---|---|---|
| **Object Tokenizer** | COCO, LVIS, ADE20K, EntitySeg, Cityscapes (6 prompt types) | Mask IoU, Boundary-F | `jobs/tokenizer/benchmark.py` |
| **RES** | RefCOCO / RefCOCO+ (`val`, `testA`, `testB`), RefCOCOg (`val`, `test`) | Mean gIoU (8 splits), cIoU, acc50 | `jobs/eval/eval_seg.py --task res` |
| **Re-RES** | `MSALabPKU/Re-RES` → `$EVAL_DATA_ROOT/rerefer` (RefCOCO/+/g `val`, 21,702 exprs) | Mean gIoU (3 splits), cIoU, acc50 | `jobs/eval/eval_seg.py --task reres` |
| **GRES** | gRefCOCO (`val`, `testA`, `testB`) | Mean gIoU (3 splits), cIoU, N-acc, T-acc | `jobs/eval/eval_seg.py --task gres` |
| **MRRS** | MR-RefCOCO / RefCOCO+ / RefCOCOg × rounds 1–5 (15 splits) | Mean gIoU (15 splits), cIoU | `jobs/eval/eval_seg.py --task mrrs` |
| **DGC-Bench** | `MSALabPKU/DGC-Bench` → `$EVAL_DATA_ROOT/dgc` (300 SA-1B + 300 COCO images) | Grounded Recall (GR), Precision, mIoU | `jobs/eval/eval_dgc.py` |
| **REGC (DLC-Bench)** | `nvidia/DLC-Bench` (zoom-in crop & full-image settings) | Pos, Neg, Avg (LLM judge) | `jobs/eval/eval_regc.py` |
| **General VQA** | DocVQA, MMBench, MME, MMMU, RealWorldQA, SEED-Bench | 6-benchmark mean (MME × 100/2800) | [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) |

## Setup and Data

```bash
pip install -e ".[inference,eval]"
```

Expected layout under `$EVAL_DATA_ROOT` (RES, GRES, and MRRS share COCO `train2014` images in `$COCO_TRAIN_DIR`):

```text
$EVAL_DATA_ROOT/
├── refcoco/     refcoco{,+,g}_{val,testA,testB,test}.json
├── rerefer/     refcoco{,+,g}_val.tfrecord          (MSALabPKU/Re-RES)
├── dgc/         {sa1b,coco}.tfrecord                (MSALabPKU/DGC-Bench)
├── grefcoco/    grefcoco_{val,testA,testB}.json
├── mrrs/        mr_refcoco{,+,g}_rounds_slots.json
└── DLC-Bench/   annotations.json, class_names.json, qa.json, images/
```

```bash
# RES
hf download PaDT-MLLM/RefCOCO --repo-type dataset --local-dir "$EVAL_DATA_ROOT/refcoco" \
    --include "refcoco*_val.json" "refcoco*_test*.json"

# Re-RES and DGC-Bench (keyed tfd-utils TFRecords; each record carries its own image)
hf download MSALabPKU/Re-RES --repo-type dataset --local-dir "$EVAL_DATA_ROOT/rerefer"
hf download MSALabPKU/DGC-Bench --repo-type dataset --local-dir "$EVAL_DATA_ROOT/dgc"

# GRES
hf download FudanCVL/gRefCOCO --repo-type dataset --local-dir "$EVAL_DATA_ROOT/raw/grefcoco"
python jobs/data/build_grefcoco.py --raw-dir "$EVAL_DATA_ROOT/raw/grefcoco" --out-dir "$EVAL_DATA_ROOT/grefcoco"

# MRRS
hf download Marlo-Z/SegLLM_dataset --repo-type dataset --local-dir "$EVAL_DATA_ROOT/raw/segllm" \
    --include "conversations_folder/all_data_mix_val/mr_refcoco*_val.json"
python jobs/data/build_mrrs.py --segllm-dir "$EVAL_DATA_ROOT/raw/segllm/conversations_folder/all_data_mix_val" \
    --instances "$EVAL_DATA_ROOT/raw/grefcoco/instances.json" --out-dir "$EVAL_DATA_ROOT/mrrs"

# REGC
hf download nvidia/DLC-Bench --repo-type dataset --local-dir "$EVAL_DATA_ROOT/DLC-Bench"
```

Re-RES and DGC-Bench are distributed as keyed `tfd-utils` TFRecords, so download them to a local directory first (above) and point `--data-dir` at that directory; the images travel inside the records, so no `--image-dir` is needed. No TFRecord index ships with either dataset — `tfd-utils` builds one next to each file on first use. If reusing an index built on another machine, rewrite its paths once with `jobs/data/rebase_index.py`.

## Segmentation Prompt Protocols

Pass `--protocol` to match the checkpoint's training stage (`v2` is the default for released models):

| Setting | `--protocol std` (Joint SFT) | `--protocol v2` (Expert-SFT, RES Expert, MOPD) |
|---|---|---|
| RES / Re-RES | `Please segment {phrase} in this image.` | `Segment one COCO instance: {phrase}` |
| GRES | `Please segment: {phrase}` | `Segment all matching COCO instances, or say none: {phrase}` |
| MRRS first turn | Original question | Original question + ` Always output a mask.` |
| Thinking (`--seg-think`) | `off` | `open` (adaptive `<think>`) |

Mask tokens are parsed after the last `</think>`; unclosed thinking blocks or missing token groups yield an empty mask.

## Running Benchmarks

### Segmentation (RES, Re-RES, GRES, MRRS)

```bash
python jobs/eval/eval_seg.py --task res   --model MSALabPKU/SAMTok-v2-4B --data-dir "$EVAL_DATA_ROOT/refcoco"  --image-dir "$COCO_TRAIN_DIR" --out-dir "$OUT_DIR/res"
python jobs/eval/eval_seg.py --task reres --model MSALabPKU/SAMTok-v2-4B --data-dir "$EVAL_DATA_ROOT/rerefer"           --out-dir "$OUT_DIR/reres"
python jobs/eval/eval_seg.py --task gres  --model MSALabPKU/SAMTok-v2-4B --data-dir "$EVAL_DATA_ROOT/grefcoco" --image-dir "$COCO_TRAIN_DIR" --out-dir "$OUT_DIR/gres"
python jobs/eval/eval_seg.py --task mrrs  --model MSALabPKU/SAMTok-v2-4B --data-dir "$EVAL_DATA_ROOT/mrrs"     --image-dir "$COCO_TRAIN_DIR" --out-dir "$OUT_DIR/mrrs"
```

### DGC-Bench

```bash
# Inference + offline lexical/mask scoring (no API key needed)
python jobs/eval/eval_dgc.py --model MSALabPKU/SAMTok-v2-4B --data-dir "$EVAL_DATA_ROOT/dgc" --out-dir "$OUT_DIR/dgc"

# Full paper scoring with an OpenAI-compatible LLM judge (paper: Mistral Medium 3.5, temp=0)
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"
python jobs/eval/eval_dgc.py --mode score --data-dir "$EVAL_DATA_ROOT/dgc" --out-dir "$OUT_DIR/dgc" \
    --use-judge --judge-model mistral-medium-latest
```

### REGC (DLC-Bench)

```bash
# Inference: --setting zoom (paper default) or full
python jobs/eval/eval_regc.py --mode infer --setting zoom --model MSALabPKU/SAMTok-v2-4B \
    --data-dir "$EVAL_DATA_ROOT/DLC-Bench" --out-dir "$OUT_DIR/regc_zoom"

# Score with an OpenAI-compatible LLM judge (paper: Llama-3.1-8B-Instruct, temp=0)
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="http://localhost:8000/v1"
python jobs/eval/eval_regc.py --mode score --data-dir "$EVAL_DATA_ROOT/DLC-Bench" \
    --out-dir "$OUT_DIR/regc_zoom" --judge-model meta-llama/Llama-3.1-8B-Instruct
```

### Multi-GPU Suite & General VQA

Every script supports `--shard i/N --mode infer` followed by `--mode score`, and `--device-map auto` for 27B. To run all segmentation, DGC, and REGC benchmarks across GPUs:

```bash
MODEL=MSALabPKU/SAMTok-v2-4B EVAL_DATA_ROOT=/path/to/eval_data COCO_TRAIN_DIR=/path/to/coco2014/train2014 \
OUT_DIR=./eval_out/samtok_v2_4b GPUS=0,1,2,3,4,5,6,7 bash jobs/eval/run_all.sh
```

General VQA is evaluated with [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) (greedy decoding, thinking disabled, `max_new_tokens=2048`) on `DocVQA_VAL`, `MMBench_DEV_EN`, `MME`, `MMMU_DEV_VAL`, `RealWorldQA`, and `SEEDBench_IMG`.
