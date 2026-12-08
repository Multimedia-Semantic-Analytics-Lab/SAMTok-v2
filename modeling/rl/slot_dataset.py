# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""verl dataset that fills codec-agnostic ``{MASK<k>}`` slots in MRRS prompts via the codec server.

Rows whose ``extra_info.mask_slots`` is a non-empty JSON object ``{"0": <COCO RLE>, ...}`` are encoded
through ``POST /encode`` on the codec server before verl's overlong-prompt filter runs, replacing every
``{MASK<k>}`` placeholder with the active tokenizer's ``<|mt_start|>...<|mt_end|>`` string. Rows without
slots (RES / GRES) pass through unchanged.

Usage: ``data.custom_cls.path=pkg://modeling.rl.slot_dataset data.custom_cls.name=SlotRLHFDataset``
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.request

try:  # Helpers below remain importable without verl for CPU unit tests.
    from verl.utils.dataset.rl_dataset import RLHFDataset
except ImportError:  # pragma: no cover
    RLHFDataset = object

SLOT_RE = re.compile(r"\{MASK(\d+)\}")
TOKEN_RE = re.compile(r"^<\|mt_start\|>(?:<\|mt_\d+\|>)+<\|mt_end\|>$")


def encode_url() -> str:
    return os.environ.get("SAMTOK_CODEC_URL", "http://127.0.0.1:18777/score").rsplit("/", 1)[0] + "/encode"


def _post_encode(url: str, items: list[dict]) -> list[list[str]]:
    body = json.dumps({"items": items}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                out = json.loads(resp.read())
            if "tokens" not in out:
                raise RuntimeError(out)
            return out["tokens"]
        except Exception:  # noqa: BLE001
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def fill_messages(messages: list[dict], tokens_by_slot: dict[str, str]) -> list[dict]:
    """Replace every ``{MASK<k>}`` in ``messages`` using ``tokens_by_slot``."""
    out = []
    for msg in messages:
        content = msg["content"]
        if not isinstance(content, str):
            raise TypeError(f"Expected str content, got {type(content)}")
        replaced = SLOT_RE.sub(lambda m: tokens_by_slot[m.group(1)], content)
        if "{MASK" in replaced:
            raise ValueError(f"Unresolved mask slot in message: {replaced[:120]}")
        out.append({**msg, "content": replaced})
    return out


def resolve_rows(prompts, extra_infos, images, encode_fn, batch: int = 32):
    """Fill ``{MASK<k>}`` slots across rows using ``encode_fn(items) -> [[token_str, ...]]``."""
    todo = []
    for i, (prompt, ei) in enumerate(zip(prompts, extra_infos)):
        mask_slots_raw = (ei or {}).get("mask_slots") or ""
        if not mask_slots_raw:
            if any(SLOT_RE.search(m["content"]) for m in prompt if isinstance(m.get("content"), str)):
                raise ValueError(f"Row {i} has {{MASK...}} slots but no extra_info.mask_slots")
            continue
        slots = json.loads(mask_slots_raw)
        used = {k for m in prompt for k in SLOT_RE.findall(m["content"])}
        if not used <= set(slots):
            raise ValueError(f"Row {i} references undefined mask slots: {sorted(used - set(slots))}")
        keys = sorted(slots, key=int)
        todo.append((i, keys, {"image": images[i][0]["image"], "rles": [slots[k] for k in keys]}))

    filled: list[list[dict] | None] = [None] * len(prompts)
    for start in range(0, len(todo), batch):
        chunk = todo[start : start + batch]
        encoded = encode_fn([x[2] for x in chunk])
        if len(encoded) != len(chunk):
            raise RuntimeError(f"Expected {len(chunk)} encoded rows, got {len(encoded)}")
        for (i, keys, _), toks in zip(chunk, encoded):
            if len(toks) != len(keys) or not all(TOKEN_RE.match(t) for t in toks):
                raise ValueError(f"Invalid mask token output for row {i}: {toks[:2]}")
            filled[i] = fill_messages(prompts[i], dict(zip(keys, toks)))
    return filled, len(todo)


class SlotRLHFDataset(RLHFDataset):
    """RLHFDataset subclass that resolves codec-agnostic ``{MASK<k>}`` placeholders at load time."""

    def maybe_filter_out_long_prompts(self, dataframe=None):
        if RLHFDataset is object:
            raise ImportError("verl must be installed to instantiate SlotRLHFDataset")
        dataframe = self._fill_slots(dataframe)
        return super().maybe_filter_out_long_prompts(dataframe)

    def _fill_slots(self, dataframe):
        if "extra_info" not in dataframe.column_names:
            return dataframe
        key = self.prompt_key
        prompts = dataframe[key]
        url = encode_url()
        batch_size = int(os.environ.get("SAMTOK_ENCODE_BATCH", "32"))
        filled, n_filled = resolve_rows(
            prompts,
            dataframe["extra_info"],
            dataframe[self.image_key],
            lambda items: _post_encode(url, items),
            batch=batch_size,
        )
        if not n_filled:
            return dataframe
        print(f"[slot_dataset] filled mask slots for {n_filled}/{len(prompts)} rows via {url}", flush=True)

        def _replace(row, idx):
            if filled[idx] is not None:
                row[key] = filled[idx]
            return row

        return dataframe.map(_replace, with_indices=True, desc="fill mask slots")
