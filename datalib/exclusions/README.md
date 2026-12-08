# Evaluation-image exclusions

Images used by evaluation benchmarks, left out of the training data built by `jobs/data/build_dgc.py` (by
default; `--no-default-exclusions` disables this, `--exclude-keys <file>` adds more lists). One entry per line,
matched against the annotation key, the image key, and the key's last `_`-separated part.

| File | Entries | Content |
|---|---:|---|
| `grandf_sa1b.txt` | 1,000 | SA-1B images (`sa_<n>`) of the GranD-f validation and test sets (grounded caption evaluation) |
| `grandf_coco.txt` | 8,070 | COCO image ids (12 digits) of the GranD-f validation and test sets |
| `refcoco_eval_coco.txt` | 6,549 | COCO image ids of the RefCOCO, RefCOCO+ and RefCOCOg validation and test images |

COCO ids are shared by the 2014 and 2017 releases, so the lists hold the bare 12-digit id.
