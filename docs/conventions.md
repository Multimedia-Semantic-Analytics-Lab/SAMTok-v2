# Data, Checkpoint, and Artifact Conventions

Every stage reads and writes the formats below; a stage's output is the next stage's input without ad-hoc conversion.

```
images + dense annotations (TFRecord) ──> Stage 0: tokenizer training ──> tokenizer checkpoint (frozen)
                         │                                                         │
                         └──────────────> jobs/data/build_dgc.py <─────────────────┘
                                                    │
                                      SFT JSONL (+ .index.npz) ──> Stage 1: Mid-Training (modeling/sft.py) ──> HF checkpoint (DGC Expert)
                                                                                   │
                                                 ┌─────────────────────────────────┴─────────────────────────────────┐
                                                 ▼                                                                   ▼
                                    Stage 2a: Joint SFT                                                Stage 2a: Expert-SFT ──> RES Expert (Dr. GRPO)
                                                 │                                                     (+ REGC CycleGRPO, DGC, VQA Experts)
                                                 ▼                                                                   │
                                    Stage 2b: Cold-Start SFT (~80K expert responses) <───────────────────────────────┘
                                                 │                                                                   │
                                                 ▼                                                                   ▼
                                    Stage 2b: MOPD (~100K prompts, 4 experts) ──> Unified SAMTok-v2 ──> Evaluation (jobs/eval/)

every run directory (metrics.jsonl, eval.jsonl, tensorboard/) ──> jobs/board ──> SQLite ──> index.html
```

## Images

Keyed TFRecords, one `tf.train.Example` per image, read with [tfd-utils](https://github.com/HarborYuan/tfd-utils):

| Feature | Type | Content |
|---|---|---|
| `key` | bytes | unique image key, e.g. `sa_1` (SA-1B) or `coco_000000000139` |
| `jpg` (or `image`) | bytes | the encoded image, original bytes |

Several image sets can be used together; their keys must be disjoint. Each TFRecord has a tfd-utils index (`<file>.index`, or one shared `<first file>_unified_tot<N>.index` for a glob). Indexes store absolute file paths, so build them where the files will be read from.

## Dense annotations

Keyed TFRecords whose `key` matches the image key:

| Feature | Content |
|---|---|
| `objects_json` | JSON list of objects: `object_id`, `bbox` `[x1, y1, x2, y2]` in pixels, `segmentation` as COCO RLE (`size` = `[height, width]`, `counts` as string or list) |
| `caption` | dense caption (for grounded captions) |
| `associations_json` | JSON list of `{"phrase": str, "obj_ids": [object_id, ...]}` linking caption phrases to objects |

Tokenizer training needs only `objects_json`; grounded caption data also needs `caption` and `associations_json`.

## Mask tokens

A mask is written as its `codebook_depth` codes, code `c` at depth `d` becoming token `<|mt_{d * codebook_size + c:04d}|>`:

```
<|mt_start|><|mt_0011|><|mt_2059|><|mt_end|>      # codes (11, 11) with codebook_size 2048, depth 2
```

The released tokenizer (codebook 2048, depth 2) uses 4,098 tokens: `<|mt_start|>`, `<|mt_0000|>` ... `<|mt_4095|>`, `<|mt_end|>`, added as regular (non-special) tokens in this order (`datalib/mask_tokens.py`). In grounded captions the phrase that grounds a mask is wrapped as `<p>phrase</p>` and immediately followed by the mask tokens.

## Tokenizer checkpoints

A directory written by `save_pretrained`:

| File | Content |
|---|---|
| `config.json` | `RegionTokenizerConfig` (`model_type: region_tokenizer`), including the SAM2 config |
| `model.safetensors` | all weights, including SAM2 and the codebooks (EMA buffers) |
| `training_state.pt` | optimizer, scheduler, step and epoch (training checkpoints only; not needed for inference) |

`RegionTokenizer.load(dir, sam2_checkpoint)` loads one; `encode(images, masks)` returns `(N, depth)` codes, `decode(images, codes)` mask logits. Images are uint8 `(3, 1024, 1024)` (the original image resized to 1024x1024), masks are at the original image resolution.

Training writes `<output_dir>/step_<N>/` every `checkpoint.save_steps` steps, keeps the last `save_total_limit`, and resumes from the latest one automatically.

## Evaluation-image exclusions

`datalib/exclusions/*.txt` list the images of the evaluation benchmarks (GranD-f validation/test on SA-1B and COCO,
RefCOCO/+/g validation/test), one SA-1B key or 12-digit COCO id per line. `jobs/data/build_dgc.py` leaves them out
by default, matching each annotation key, image key and the key's last `_`-separated part; training data from
other sources must be filtered against the same lists.

## SFT data

JSONL, one conversation per line:

```json
{"messages": [{"role": "user", "content": "<image>\nDescribe ..."},
              {"role": "assistant", "content": "A man riding <p>a horse</p><|mt_start|>...<|mt_end|> on a beach."}],
 "images": ["sa_1"],
 "image_sizes": [[1500, 2060]]}
```

* `images`: image keys (or file paths), one per `<image>` marker, in order.
* `image_sizes` (optional): `[width, height]` of each image, so lengths can be measured without reading images.
* Only assistant turns are trained, each including its closing `<|im_end|>`.

`jobs/data/measure_lengths.py` writes `<file>.jsonl.index.npz` next to it: `offsets` (byte offset of each record) and `lengths` (token count of the chat-templated record, images at the training budget of at most 2,048 visual tokens). Training requires this index; re-measure whenever the JSONL, the chat template, or the image budget changes. Several sources are combined by concatenating their JSONL files (repeat a file to upsample it) and measuring the result.

## SFT checkpoints

`modeling/sft.py --out <dir>` writes:

| Path | Content |
|---|---|
| `<dir>/checkpoints/iter_<N>/` | Megatron distributed checkpoint (weights, and optimizer states unless `--no-save-optim`); training resumes from the latest one |
| `<dir>/checkpoints/iter_<N>/hf/` | the same weights as a Hugging Face checkpoint (config, safetensors, tokenizer, processor), ready for inference or as the next stage's `--hf-path` |
| `<dir>/checkpoints/latest_checkpointed_iteration.txt` | latest iteration |
| `<dir>/tensorboard/` | training metrics |

Starting points are always Hugging Face checkpoints; conversion to Megatron happens on load.

## Run directories

Each run writes everything under its own output directory and nothing elsewhere; a run is identified by that directory's name.

| File | Writer | Content |
|---|---|---|
| `metrics.jsonl` | `jobs/tokenizer/train.py` | one line per logged step: `step`, `epoch`, `loss`, `loss_mask`, `loss_quant`, `grad_norm`, `lr`, `codebook_use` (fraction of codes in use), `sec_per_step`, `time` (Unix seconds) |
| `eval.jsonl` | `jobs/tokenizer/eval.py --watch` / `--out` | one line per evaluated checkpoint: `step`, `checkpoint`, `iou_<prompts>` for each prompt combination (`m`, `b`, `p`, `mb`, `mp`, ...) |
| `tensorboard/` | `modeling/sft.py` | Megatron scalars (`lm loss`, `learning-rate`, `grad-norm`, ...) by iteration |

Lines are only appended; a resumed run may log a step again, and the later value wins.

## Training board

`jobs/board/board.py` keeps every run's metrics in one SQLite file and renders them as one HTML page.

* Runs: every directory matched by `--runs` that holds `metrics.jsonl`, `eval.jsonl`, or `tensorboard/events.*`; the run name is the directory name.
* Metrics: every numeric field of the JSONL files (except `step`, `epoch`, `time`) and every TensorBoard scalar tag, keyed by `step`. Runs that report the same metric name are drawn in the same chart, so comparable runs must use the same names.
* Reference curves: `import-csv --run reference/<name> --csv <file>` with a `step` column and one column per metric, named like the run metrics they are compared with (e.g. `lm loss`, `iou_m`).
* Database: `runs(name, kind, path, updated)` and `metrics(run, step, key, value)` with primary key `(run, step, key)`; collecting is an upsert, so it can be repeated at any time.
* Output: `<out>/index.html`, self-contained (inline styles and SVG, no external requests), replaced atomically on each render; `serve` collects and renders every `--interval` seconds.
