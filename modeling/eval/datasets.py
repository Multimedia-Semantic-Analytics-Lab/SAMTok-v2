# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Benchmark data loaders and sharded JSONL resume utilities for SAMTok-v2 evaluation.

Supports local JSON/JSONL, Parquet, keyed ``tfd-utils`` TFRecords (via :mod:`datalib.tfrecords`),
and Hugging Face Hub dataset IDs (e.g. ``MSALabPKU/Re-RES``, ``MSALabPKU/DGC-Bench``).
"""

from __future__ import annotations

import ast
import glob
import io
import json
import os
from pathlib import Path
from typing import Any, Callable, Sequence, TextIO

from PIL import Image

from modeling.eval.prompts import format_gres_prompt, format_mrrs_turns, format_res_prompt

RES_SPLITS: tuple[tuple[str, str], ...] = (
    ("refcoco", "val"),
    ("refcoco", "testA"),
    ("refcoco", "testB"),
    ("refcoco+", "val"),
    ("refcoco+", "testA"),
    ("refcoco+", "testB"),
    ("refcocog", "val"),
    ("refcocog", "test"),
)
RERES_DATASETS: tuple[str, ...] = ("refcoco", "refcoco+", "refcocog")
GRES_SPLITS: tuple[str, ...] = ("val", "testA", "testB")
MRRS_SPLITS: tuple[str, ...] = tuple(
    f"{ds}_r{r}" for ds in ("refcoco", "refcoco+", "refcocog") for r in range(1, 6)
)
DGC_SUBSETS: tuple[str, ...] = ("sa1b", "coco")


# --------------------------------------------------------------------------- sharding & JSONL I/O


def parse_shard(spec: str) -> tuple[int, int]:
    """Parse ``"i/n"`` shard specification into ``(shard_index, num_shards)``."""
    parts = spec.split("/")
    if len(parts) != 2:
        raise ValueError(f"Expected shard spec 'i/n', got {spec!r}")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or not (0 <= idx < total):
        raise ValueError(f"Invalid shard spec {spec!r}")
    return idx, total


def shard_items(items: Sequence[Any], shard: str, limit: int = 0) -> list[Any]:
    idx, total = parse_shard(shard)
    sliced = list(items[idx::total])
    return sliced[:limit] if limit > 0 else sliced


def shard_path(out_dir: str | Path, shard_index: int) -> Path:
    return Path(out_dir) / f"preds.shard{shard_index}.jsonl"


def read_done_ids(path: Path, id_field: str = "id") -> set[str]:
    done: set[str] = set()
    if not path.is_file():
        return done
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if id_field in rec:
                done.add(str(rec[id_field]))
    return done


def open_shard_writer(
    out_dir: str | Path,
    shard: str,
    *,
    id_field: str = "id",
) -> tuple[TextIO, set[str], Path]:
    """Open ``preds.shard<i>.jsonl`` in append mode and return ``(handle, done_ids, path)``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    idx, _ = parse_shard(shard)
    path = shard_path(out, idx)
    done = read_done_ids(path, id_field=id_field)
    return path.open("a", encoding="utf-8"), done, path


def load_jsonl_records(path_or_dir: str | Path, *, id_field: str = "id") -> list[dict[str, Any]]:
    """Load deduplicated records from a JSONL file, glob pattern, or directory of shard JSONLs."""
    target = str(path_or_dir)
    if os.path.isdir(target):
        files = sorted(glob.glob(os.path.join(target, "preds.shard*.jsonl")))
        if not files and os.path.isfile(os.path.join(target, "preds.jsonl")):
            files = [os.path.join(target, "preds.jsonl")]
    elif os.path.isfile(target):
        files = [target]
    else:
        files = sorted(glob.glob(target))

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for fp in files:
        with open(fp, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = str(rec.get(id_field, ""))
                if key and key in seen:
                    continue
                if key:
                    seen.add(key)
                records.append(rec)
    return records


def write_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def _resolve_image_path(image_ref: str, image_dir: str | Path | None) -> str:
    if os.path.isabs(image_ref) or image_dir is None:
        return image_ref
    return os.path.join(str(image_dir), image_ref)


def _read_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        return list(data)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        return pq.read_table(path).to_pylist()
    except ImportError:
        import pandas as pd  # type: ignore[import-not-found]

        return pd.read_parquet(path).to_dict(orient="records")


def _looks_like_hf_repo(source: str) -> bool:
    return (
        "/" in source
        and not os.path.exists(source)
        and not any(ch in source for ch in "*?[]")
        and "::" not in source
    )


def _decode_embedded_image(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value)).convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if value.get("path"):
            return Image.open(value["path"]).convert("RGB")
    if isinstance(value, str):
        return Image.open(value).convert("RGB")
    raise TypeError(f"Unsupported image field type: {type(value).__name__}")


def _extract_tfd_bytes(record: Any, *feature_names: str) -> bytes:
    features = record.features.feature
    for name in feature_names:
        if name in features and features[name].bytes_list.value:
            return bytes(features[name].bytes_list.value[0])
    raise KeyError(f"None of features {feature_names} found in TFRecord example")


# --------------------------------------------------------------------------- Official RES


def load_res_samples(
    data_dir: str | Path,
    dataset: str,
    split: str,
    *,
    image_dir: str | Path | None = None,
    protocol: str = "v2",
) -> list[dict[str, Any]]:
    """Load official RefCOCO/+/g RES samples from ``<data_dir>/<dataset>_<split>.json[l]``."""
    base = Path(data_dir)
    candidates = [base / f"{dataset}_{split}.json", base / f"{dataset}_{split}.jsonl"]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"RES annotation file not found: {candidates[0]}")

    rows = _read_json_or_jsonl(path)
    samples: list[dict[str, Any]] = []
    for idx, item in enumerate(rows):
        if "objects" in item and item["objects"]:
            obj = item["objects"][0]
            phrase = str(obj["label"])
            rle = obj.get("rle", obj.get("segmentation"))
        else:
            phrase = str(item["phrase"])
            rle = item.get("rle", item.get("segmentation"))
        samples.append(
            {
                "id": str(item.get("uid", idx)),
                "image": _resolve_image_path(str(item["image"]), image_dir),
                "image_id": item.get("image_id", item.get("id", idx)),
                "phrase": phrase,
                "question": format_res_prompt(phrase, protocol=protocol),
                "rle": rle,
            }
        )
    return samples


# --------------------------------------------------------------------------- Re-RES (TFRecord / JSONL / Parquet / HF)


class ReResImageStore:
    """Memoized RGB image resolver for Re-RES (TFRecord keys, local paths, or embedded images)."""

    def __init__(
        self,
        tfrecord_spec: str | None = None,
        *,
        image_dir: str | Path | None = None,
        embedded: dict[str, Any] | None = None,
    ):
        self._reader = None
        if tfrecord_spec:
            from datalib.tfrecords import open_tfrecords

            self._reader = open_tfrecords(tfrecord_spec, key_feature_name="key")
        self._image_dir = str(image_dir) if image_dir is not None else None
        self._embedded = embedded or {}
        self._cache: dict[str, Image.Image] = {}

    def get(self, key: str) -> Image.Image:
        img = self._cache.get(key)
        if img is not None:
            return img
        if key in self._embedded:
            img = _decode_embedded_image(self._embedded[key])
        elif self._reader is not None:
            rec = self._reader.get_record(key)
            if rec is None:
                raise KeyError(f"Re-RES TFRecord key not found: {key}")
            raw = _extract_tfd_bytes(rec, "image", "jpg")
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        else:
            path = _resolve_image_path(key, self._image_dir)
            img = Image.open(path).convert("RGB")
        self._cache[key] = img
        return img


def _extract_rerefer_mask(entry: dict[str, Any], mask_source: str) -> Any:
    key = f"mask_{mask_source}"
    if key in entry:
        val = entry[key]
        if isinstance(val, dict) and "rle" in val:
            return val["rle"]
        return val
    if mask_source == "coconut":
        for alt in ("rle_coconut", "rle", "segmentation"):
            if entry.get(alt) is not None:
                return entry[alt]
    if mask_source == "sam2":
        for alt in ("rle_sam2", "rle", "segmentation"):
            if entry.get(alt) is not None:
                return entry[alt]
    return entry.get("rle", entry.get("segmentation"))


def _flatten_reres_record(
    ann: dict[str, Any],
    *,
    key: str,
    caption: str,
    mask_source: str,
    drop_unfixable: bool,
    protocol: str,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cap_key = f"caption_{caption}"
    if "expressions" in ann:
        for expr in ann["expressions"]:
            if drop_unfixable and expr.get("caption_fixable") == "unfixable":
                continue
            rle = _extract_rerefer_mask(expr, mask_source)
            if rle is None:
                continue
            phrase = str(expr.get(cap_key, expr.get("phrase", expr.get("expression", ""))))
            out.append(
                {
                    "id": str(expr["uid"]),
                    "key": key,
                    "image_id": ann.get("image_id", key),
                    "phrase": phrase,
                    "question": format_res_prompt(phrase, protocol=protocol),
                    "rle": rle,
                }
            )
    else:
        if drop_unfixable and ann.get("caption_fixable") == "unfixable":
            return out
        rle = _extract_rerefer_mask(ann, mask_source)
        if rle is None:
            return out
        phrase = str(ann.get(cap_key, ann.get("phrase", ann.get("expression", ""))))
        out.append(
            {
                "id": str(ann.get("uid", ann.get("id", key))),
                "key": key,
                "image_id": ann.get("image_id", key),
                "phrase": phrase,
                "question": format_res_prompt(phrase, protocol=protocol),
                "rle": rle,
            }
        )
    return out


def _find_reres_local_source(data_dir: Path, dataset: str) -> tuple[str, Path]:
    """Return ``(kind, path)`` for a local Re-RES dataset directory or explicit file."""
    if data_dir.is_file():
        suf = data_dir.suffix.lower()
        if suf == ".tfrecord":
            return "tfrecord", data_dir
        if suf == ".parquet":
            return "parquet", data_dir
        return "jsonl", data_dir
    for name, kind in (
        (f"{dataset}_val.tfrecord", "tfrecord"),
        (f"{dataset}.tfrecord", "tfrecord"),
        (f"{dataset}_val.parquet", "parquet"),
        (f"{dataset}.parquet", "parquet"),
        (f"{dataset}_val.jsonl", "jsonl"),
        (f"{dataset}_val.json", "jsonl"),
        (f"{dataset}.jsonl", "jsonl"),
    ):
        cand = data_dir / name
        if cand.is_file():
            return kind, cand
    raise FileNotFoundError(
        f"Could not find Re-RES {dataset} TFRecord/parquet/JSONL under {data_dir}"
    )


def load_reres_samples(
    source: str | Path,
    dataset: str,
    *,
    image_dir: str | Path | None = None,
    caption: str = "after",
    mask_source: str = "coconut",
    drop_unfixable: bool = True,
    protocol: str = "v2",
) -> tuple[list[dict[str, Any]], ReResImageStore]:
    """Load Re-RES samples and their image store from TFRecord, JSONL/parquet, or HF Hub.

    Defaults match Appendix C.2 of the paper: ``caption="after"``, ``mask_source="coconut"``,
    ``drop_unfixable=True`` (21,702 expressions across RefCOCO / RefCOCO+ / RefCOCOg val).
    """
    src_str = str(source)
    if "::" in src_str or any(ch in src_str for ch in "*?[]"):
        from datalib.tfrecords import open_tfrecords

        reader = open_tfrecords(src_str, key_feature_name="key")
        samples: list[dict[str, Any]] = []
        for key in reader.index.keys():
            rec = reader.get_record(key)
            ann = json.loads(_extract_tfd_bytes(rec, "json").decode("utf-8"))
            samples.extend(
                _flatten_reres_record(
                    ann,
                    key=key,
                    caption=caption,
                    mask_source=mask_source,
                    drop_unfixable=drop_unfixable,
                    protocol=protocol,
                )
            )
        return samples, ReResImageStore(tfrecord_spec=src_str)

    if _looks_like_hf_repo(src_str):
        from datasets import load_dataset  # type: ignore[import-not-found]

        split_name = dataset.replace("+", "plus")
        try:
            ds = load_dataset(src_str, split=split_name)
        except Exception:
            ds = load_dataset(src_str, name=dataset, split="validation")
        samples = []
        embedded: dict[str, Any] = {}
        for idx, row in enumerate(ds):
            row_dict = dict(row)
            key = str(row_dict.get("key", row_dict.get("image_id", idx)))
            image = row_dict.get("image")
            if isinstance(image, str):  # a COCO file name, resolved against --image-dir
                embedded[key] = _resolve_image_path(image, image_dir)
            elif image is not None:
                embedded[key] = image
            samples.extend(
                _flatten_reres_record(
                    row_dict,
                    key=key,
                    caption=caption,
                    mask_source=mask_source,
                    drop_unfixable=drop_unfixable,
                    protocol=protocol,
                )
            )
        return samples, ReResImageStore(image_dir=image_dir, embedded=embedded)

    kind, path = _find_reres_local_source(Path(src_str), dataset)
    if kind == "tfrecord":
        from datalib.tfrecords import open_tfrecords

        spec = str(path)
        reader = open_tfrecords(spec, key_feature_name="key")
        samples = []
        for key in reader.index.keys():
            rec = reader.get_record(key)
            ann = json.loads(_extract_tfd_bytes(rec, "json").decode("utf-8"))
            samples.extend(
                _flatten_reres_record(
                    ann,
                    key=key,
                    caption=caption,
                    mask_source=mask_source,
                    drop_unfixable=drop_unfixable,
                    protocol=protocol,
                )
            )
        return samples, ReResImageStore(tfrecord_spec=spec)

    rows = _read_parquet_rows(path) if kind == "parquet" else _read_json_or_jsonl(path)
    samples = []
    embedded = {}
    for idx, row in enumerate(rows):
        key = str(row.get("key", row.get("image_path", row.get("image", idx))))
        if isinstance(row.get("image"), (bytes, bytearray, dict, Image.Image)):
            embedded[key] = row["image"]
        elif row.get("image_bytes") is not None:
            embedded[key] = row["image_bytes"]
        samples.extend(
            _flatten_reres_record(
                row,
                key=key,
                caption=caption,
                mask_source=mask_source,
                drop_unfixable=drop_unfixable,
                protocol=protocol,
            )
        )
    return samples, ReResImageStore(image_dir=image_dir, embedded=embedded)


# --------------------------------------------------------------------------- GRES


def load_gres_samples(
    data_dir: str | Path,
    split: str,
    *,
    image_dir: str | Path | None = None,
    protocol: str = "v2",
) -> list[dict[str, Any]]:
    """Load gRefCOCO GRES samples from ``<data_dir>/grefcoco_<split>.json[l]``."""
    base = Path(data_dir)
    candidates = [base / f"grefcoco_{split}.json", base / f"grefcoco_{split}.jsonl"]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"GRES annotation file not found: {candidates[0]}")

    rows = _read_json_or_jsonl(path)
    samples: list[dict[str, Any]] = []
    for idx, item in enumerate(rows):
        gt = item["segmentation"]
        if isinstance(gt, str):
            gt = ast.literal_eval(gt)
        phrase = str(item["phrase"])
        samples.append(
            {
                "id": str(item.get("id", idx)),
                "image": _resolve_image_path(str(item["image"]), image_dir),
                "phrase": phrase,
                "question": format_gres_prompt(phrase, protocol=protocol),
                "gt": gt,
            }
        )
    return samples


# --------------------------------------------------------------------------- MRRS


def load_mrrs_samples(
    data_dir: str | Path,
    split: str,
    *,
    image_dir: str | Path | None = None,
    protocol: str = "v2",
    anchor: bool = False,
) -> list[dict[str, Any]]:
    """Load MRRS samples for ``<dataset>_r<k>`` (``k`` in 1..5 preceding rounds)."""
    dataset, _, round_tag = split.rpartition("_")
    round_num = str(int(round_tag.lstrip("r")))
    suffix = "_anchor" if anchor else ""
    path = Path(data_dir) / f"mr_{dataset}_rounds_slots{suffix}.json"
    if not path.is_file():
        raise FileNotFoundError(f"MRRS file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get(round_num, [])
    samples: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        case_id = item.get("case_id", idx)
        samples.append(
            {
                "id": f"{round_tag}_{case_id}",
                "image": _resolve_image_path(str(item["image"]), image_dir),
                "turns": format_mrrs_turns(item["turns"], protocol=protocol),
                "masks": item.get("masks", {}),
                "target_masks": item["target_masks"],
            }
        )
    return samples


# --------------------------------------------------------------------------- DGC-Bench


def _find_dgc_local_file(data_dir: Path, subset: str) -> Path:
    if data_dir.is_file():
        return data_dir
    candidates = [
        data_dir / subset / ("aligned.jsonl" if subset == "sa1b" else "aligned_coco.jsonl"),
        data_dir / subset / "aligned.jsonl",
        data_dir / f"{subset}.jsonl",
        data_dir / f"{subset}.parquet",
        data_dir / f"aligned_{subset}.jsonl",
    ]
    found = next((p for p in candidates if p.is_file()), None)
    if found is None:
        raise FileNotFoundError(f"DGC-Bench {subset} annotations not found under {data_dir}")
    return found


def load_dgc_references(
    source: str | Path,
    subset: str,
    *,
    image_dir: str | Path | None = None,
    image_tfrecord: str | None = None,
) -> tuple[dict[str, dict[str, Any]], Callable[[str], Image.Image]]:
    """Load DGC-Bench references and an image loader for ``subset`` (``sa1b`` or ``coco``)."""
    src_str = str(source)
    embedded: dict[str, Any] = {}
    rows: list[dict[str, Any]]

    if _looks_like_hf_repo(src_str):
        from datasets import load_dataset  # type: ignore[import-not-found]

        ds = load_dataset(src_str, split=subset)
        rows = [dict(r) for r in ds]
    else:
        path = _find_dgc_local_file(Path(src_str), subset)
        rows = _read_parquet_rows(path) if path.suffix.lower() == ".parquet" else _read_json_or_jsonl(path)

    refs: dict[str, dict[str, Any]] = {}
    for row in rows:
        iid = str(row["image_id"])
        if isinstance(row.get("image"), (bytes, bytearray, dict, Image.Image)):
            embedded[iid] = row["image"]
        refs[iid] = row

    pool = None
    if image_tfrecord:
        from datalib.image_pool import KeyedImagePool

        pool = KeyedImagePool([image_tfrecord], image_folder=str(image_dir) if image_dir else None)

    def load_image(iid: str) -> Image.Image:
        if iid in embedded:
            return _decode_embedded_image(embedded[iid])
        row = refs[iid]
        if row.get("image_path") and os.path.isfile(str(row["image_path"])):
            return Image.open(str(row["image_path"])).convert("RGB")
        if pool is not None:
            return pool.load(iid)
        if image_dir is not None:
            for ext in ("", ".jpg", ".jpeg", ".png"):
                cand = Path(image_dir) / f"{iid}{ext}"
                if cand.is_file():
                    return Image.open(cand).convert("RGB")
        raise FileNotFoundError(
            f"Cannot locate image for DGC-Bench id={iid!r}; pass --image-dir or --image-tfrecord"
        )

    return refs, load_image


# --------------------------------------------------------------------------- REGC / DLC-Bench


def load_dlc_samples(data_dir: str | Path) -> list[dict[str, Any]]:
    """Load the 100 DLC-Bench region captioning examples from ``<data_dir>``."""
    root = Path(data_dir)
    ann = json.loads((root / "annotations.json").read_text(encoding="utf-8"))
    class_path = root / "class_names.json"
    class_names = json.loads(class_path.read_text(encoding="utf-8")) if class_path.is_file() else {}
    id2img = {im["id"]: im for im in ann["images"]}
    samples: list[dict[str, Any]] = []
    for obj in ann["annotations"]:
        im = id2img[obj["image_id"]]
        oid = str(obj["id"])
        samples.append(
            {
                "id": oid,
                "image": str(root / "images" / im["file_name"]),
                "image_name": im["file_name"],
                "segmentation": obj["segmentation"],
                "class_name": class_names.get(oid),
            }
        )
    return samples


def load_dlc_qa(data_dir: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Load DLC-Bench positive/negative QA pairs from ``<data_dir>/qa.json``."""
    return json.loads((Path(data_dir) / "qa.json").read_text(encoding="utf-8"))
