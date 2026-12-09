# Data and Mask-Token Conventions

All training and data-preparation scripts share the formats below.

## Keyed TFRecords

Images and dense annotations are stored as keyed TFRecords read with [tfd-utils](https://github.com/HarborYuan/tfd-utils) (`tf.train.Example` per record):

- **Images**: `key` (bytes, e.g. `sa_1` or `coco_000000000139`) and `jpg` (or `image`, raw encoded image bytes). When combining multiple image pools, keys must be disjoint.
- **Dense annotations** (same `key`):
  - `objects_json`: JSON list of `{"object_id", "bbox": [x1, y1, x2, y2], "segmentation": <COCO RLE>}`.
  - `caption` and `associations_json`: dense caption and `[{"phrase": str, "obj_ids": [...]}]` links (used for grounded captions; tokenizer training needs only `objects_json`).

Each TFRecord (or glob) uses a `tfd-utils` index storing absolute paths; rewrite moved indexes with `jobs/data/rebase_index.py`.

## Mask Tokens

With codebook size 2,048 and depth 2 (`t2d2k2048`), a code `(c_0, c_1)` is formatted as `<|mt_{d * 2048 + c_d:04d}|>`:

```text
<|mt_start|><|mt_0011|><|mt_2059|><|mt_end|>      # codes (11, 11)
```

The 4,098 tokens (`<|mt_start|>`, `<|mt_0000|>` ... `<|mt_4095|>`, `<|mt_end|>`) are appended to the base Qwen vocabulary as regular tokens (`datalib/mask_tokens.py`). In dense grounded captions, each grounded phrase is wrapped as `<p>phrase</p>` immediately followed by its mask token group(s).

## SFT JSONL

One conversation per line, with one image key (or file path) in `images` per `<image>` marker:

```json
{"messages": [{"role": "user", "content": "<image>\nDescribe ..."},
              {"role": "assistant", "content": "A man riding <p>a horse</p><|mt_start|>...<|mt_end|> on a beach."}],
 "images": ["sa_1"]}
```

## Evaluation-Image Exclusions

`datalib/exclusions/` lists evaluation image IDs for GranD-f (SA-1B, COCO) and RefCOCO/+/g (`val`/`test`). `jobs/data/build_dgc.py` and `jobs/rl/prepare_data.py` exclude them by default.
