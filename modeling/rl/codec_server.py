# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""SAMTok-v2 codec HTTP server for Dr. GRPO mask decoding (``/score``) and MRRS slot encoding (``/encode``).

Runs alongside a ``verl`` Dr. GRPO job on a dedicated or shared GPU:

    python -m modeling.rl.codec_server \
        --codec MSALabPKU/SAMTok-v2-Tokenizer \
        --rows "$DATA_DIR/rows.jsonl" \
        --image-tfrecord-glob "$DATA_DIR/images/*.tfrecord" \
        --port 18777

``rows.jsonl`` holds one JSON object per training prompt: ``uid``, ``image`` (a ``samtok-key://`` URI,
a ``samtok-file://`` URI, or a file path), ``H``, ``W``, ``rle`` (COCO RLE dict of the GT mask, or ``null``
for no-target GRES), and optional ``kind`` (``"res"`` default | ``"gres"`` | ``"mr"``).

Endpoints:
  * ``GET  /health`` -> ``{"ok": true, "served": N, "encoded": M}``
  * ``POST /score``  ``{"items": [{"uid", "text"}, ...]}`` -> ``{"results": [{"iou", "parsed", "n_blocks", ...}]}``
  * ``POST /encode`` ``{"items": [{"image", "rles"}, ...]}`` -> ``{"tokens": [["<|mt_start|>...<|mt_end|>", ...]]}``
"""

from __future__ import annotations

import argparse
import io
import json
import os
import queue
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from PIL import Image

from datalib.mask_tokens import codes_to_text, text_to_codes

BLOCK_RE = re.compile(r"<\|mt_start\|>(?:<\|mt_\d+\|>)*<\|mt_end\|>")
_END_TOKENS = ("<|im_end|>", "<|endoftext|>")
GPU_LOCK = threading.Lock()


def answer_body(text: str, *, think: bool = False) -> str:
    """Extract the answer body after optional thinking tags; unclosed thinking yields empty string when ``think=True``."""
    for end in _END_TOKENS:
        text = text.split(end, 1)[0]
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1]
    if think:
        return ""
    return text


def parse_single_mask(
    text: str, *, codebook_size: int = 2048, codebook_depth: int = 2, think: bool = False
) -> tuple[Optional[tuple[int, ...]], int]:
    """Parse the first well-formed mask code tuple from ``text`` and count ``<|mt_start|>...<|mt_end|>`` blocks."""
    body = answer_body(text, think=think)
    n_blocks = len(BLOCK_RE.findall(body))
    masks = text_to_codes(body, codebook_size=codebook_size, codebook_depth=codebook_depth)
    if not masks:
        return None, n_blocks
    return tuple(masks[0]), n_blocks


def parse_multi_masks(
    text: str, *, codebook_size: int = 2048, codebook_depth: int = 2, think: bool = False
) -> tuple[tuple[tuple[int, ...], ...], int]:
    """Parse all well-formed mask code tuples from ``text`` (for multi-target GRES)."""
    body = answer_body(text, think=think)
    n_blocks = len(BLOCK_RE.findall(body))
    masks = text_to_codes(body, codebook_size=codebook_size, codebook_depth=codebook_depth)
    return tuple(tuple(c) for c in masks), n_blocks


class _LRU(OrderedDict):
    def __init__(self, cap: int):
        super().__init__()
        self.cap = cap

    def get_or(self, key, fn):
        if key in self:
            self.move_to_end(key)
            return self[key]
        val = fn()
        self[key] = val
        if len(self) > self.cap:
            self.popitem(last=False)
        return val


def _decode_rle(rle: dict) -> np.ndarray:
    from pycocotools import mask as mask_utils

    obj = dict(rle)
    if isinstance(obj["counts"], list):
        obj = mask_utils.frPyObjects(obj, *obj["size"])
    elif isinstance(obj["counts"], str):
        obj["counts"] = obj["counts"].encode("ascii")
    return mask_utils.decode(obj).astype(bool)


class CodecService:
    """Micro-batched RegionTokenizer scorer and encoder backed by ``tfd-utils`` image pools."""

    def __init__(
        self,
        rows_path: str,
        codec_path: str,
        *,
        sam2_checkpoint: Optional[str] = None,
        image_tfrecord_globs: Sequence[str] = (),
        image_root: Optional[str] = None,
        device: str = "cuda",
        chunk_size: int = 16,
        think: bool = False,
    ):
        import torch

        from datalib.image_pool import KeyedImagePool
        from modeling.tokenizer import RegionTokenizer

        self.torch = torch
        self.device = device
        self.chunk_size = chunk_size
        self.think = think
        self.image_root = image_root
        self.image_pool = KeyedImagePool(list(image_tfrecord_globs), image_folder=image_root).preload() if image_tfrecord_globs else None

        self.rows: dict[str, dict] = {}
        with open(rows_path) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    self.rows[row["uid"]] = row

        self.tok = RegionTokenizer.load(codec_path, sam2_checkpoint).to(device).eval()
        self.codebook_size = self.tok.config.codebook_size
        self.codebook_depth = self.tok.config.codebook_depth
        self.images = _LRU(256)
        self.gts = _LRU(4096)
        self.results = _LRU(200_000)
        self.served = 0
        self.encoded = 0
        print(
            f"[codec_server] {len(self.rows)} rows, codec={codec_path} "
            f"(K={self.codebook_size}, D={self.codebook_depth})",
            flush=True,
        )

    def _open_image_ref(self, ref: str) -> Image.Image:
        if ref.startswith("samtok-key://"):
            key = ref.removeprefix("samtok-key://")
            if self.image_pool is None:
                raise ValueError("Pass --image-tfrecord-glob (or set MOPD_IMAGE_GLOBS) to resolve samtok-key://")
            data = self.image_pool.read_bytes(key)
            if data is None:
                raise KeyError(f"Image key not found in TFRecord pool: {key}")
            with Image.open(io.BytesIO(data)) as im:
                return im.convert("RGB")
        if ref.startswith("samtok-file://"):
            rel = Path(ref.removeprefix("samtok-file://"))
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Invalid relative path in URI: {ref}")
            if not self.image_root:
                raise ValueError("Pass --image-root (or set MOPD_IMAGE_ROOT) to resolve samtok-file://")
            with Image.open(Path(self.image_root) / rel) as im:
                return im.convert("RGB")
        if self.image_pool is not None:
            data = self.image_pool.read_bytes(ref)
            if data is not None:
                with Image.open(io.BytesIO(data)) as im:
                    return im.convert("RGB")
        path = Path(ref) if os.path.isabs(ref) or not self.image_root else Path(self.image_root) / ref
        with Image.open(path) as im:
            return im.convert("RGB")

    def _image_tensor(self, uid: str):
        row = self.rows[uid]

        def load():
            im = self._open_image_ref(row["image"])
            if im.size != (row["W"], row["H"]):
                raise ValueError(f"{uid}: image size {im.size} != expected {(row['W'], row['H'])}")
            arr = np.array(im.resize((1024, 1024)))
            return self.torch.from_numpy(arr).permute(2, 0, 1).contiguous()

        return self.images.get_or(row["image"], load)

    def _gt_mask(self, uid: str) -> np.ndarray:
        row = self.rows[uid]
        if not row.get("rle"):
            return self.gts.get_or(uid, lambda: np.zeros((row["H"], row["W"]), dtype=bool))
        return self.gts.get_or(uid, lambda: _decode_rle(row["rle"]))

    def encode(self, items: list[dict]) -> list[list[str]]:
        """Encode COCO RLE masks into ``<|mt_start|>...<|mt_end|>`` strings for MRRS prompt slots."""
        torch = self.torch
        out: list[list[str]] = []
        with torch.no_grad():
            for item in items:
                im = self._open_image_ref(item["image"])
                w, h = im.size
                pv = torch.from_numpy(np.array(im.resize((1024, 1024)))).permute(2, 0, 1)[None].to(self.device)
                masks = []
                for rle in item["rles"]:
                    m = _decode_rle(rle)
                    if m.shape != (h, w):
                        raise ValueError(f"{item['image']}: mask shape {m.shape} != {(h, w)}")
                    masks.append(m)
                mask_tensor = torch.from_numpy(np.stack(masks)).bool().to(self.device)
                codes = self.tok.encode(pv, [mask_tensor]).tolist()
                out.append([codes_to_text(c, self.codebook_size) for c in codes])
        self.encoded += sum(len(x["rles"]) for x in items)
        if self.device != "cpu":
            torch.cuda.empty_cache()
        return out

    def decode(self, uid: str, codes_list: list[tuple[int, ...]]) -> list[np.ndarray]:
        """Decode unique code tuples for a single image into boolean masks at ``(H, W)``."""
        torch = self.torch
        import torch.nn.functional as F

        row = self.rows[uid]
        pv = self._image_tensor(uid)[None].to(self.device)
        cc = torch.tensor([list(c) for c in codes_list], dtype=torch.long, device=self.device)
        chunks = []
        with torch.no_grad():
            for start in range(0, cc.shape[0], self.chunk_size):
                logits = self.tok.decode(pv, [cc[start : start + self.chunk_size]])[0]
                chunks.append(logits.float())
            logits = F.interpolate(
                torch.cat(chunks, dim=0).unsqueeze(1), size=(row["H"], row["W"]), mode="bilinear", align_corners=False
            ).squeeze(1)
        return list((logits > 0).cpu().numpy())

    def score_batch(self, items: list[tuple[str, str]]) -> list[dict]:
        """Score a batch of ``(uid, response_text)`` pairs."""
        results: list[Optional[dict]] = [None] * len(items)
        todo: dict[str, dict[tuple[int, ...], list[tuple[int, int]]]] = {}
        seg_todo: dict[str, dict[tuple[tuple[int, ...], ...], list[tuple[int, int]]]] = {}

        for i, (uid, text) in enumerate(items):
            if uid not in self.rows:
                results[i] = {"iou": 0.0, "parsed": False, "n_blocks": 0, "area_pred": 0, "area_gt": 0, "error": "unknown uid"}
                continue
            gt = self._gt_mask(uid)
            if self.rows[uid].get("kind", "res") == "gres":
                groups, n_blocks = parse_multi_masks(
                    text, codebook_size=self.codebook_size, codebook_depth=self.codebook_depth, think=self.think
                )
                if not groups:
                    results[i] = {
                        "iou": 0.0 if gt.any() else 1.0,
                        "parsed": False,
                        "n_blocks": n_blocks,
                        "n_groups": 0,
                        "pred_empty": True,
                        "area_pred": 0,
                        "area_gt": int(gt.sum()),
                    }
                    continue
                cached = self.results.get((uid, "seg", groups))
                if cached is not None:
                    results[i] = dict(cached, n_blocks=n_blocks)
                    continue
                seg_todo.setdefault(uid, {}).setdefault(groups, []).append((i, n_blocks))
                continue

            codes, n_blocks = parse_single_mask(
                text, codebook_size=self.codebook_size, codebook_depth=self.codebook_depth, think=self.think
            )
            if codes is None:
                results[i] = {"iou": 0.0, "parsed": False, "n_blocks": n_blocks, "area_pred": 0, "area_gt": int(gt.sum())}
                continue
            cached = self.results.get((uid, codes))
            if cached is not None:
                results[i] = dict(cached, n_blocks=n_blocks)
                continue
            todo.setdefault(uid, {}).setdefault(codes, []).append((i, n_blocks))

        for uid in set(todo) | set(seg_todo):
            gt = self._gt_mask(uid)
            need = list(
                dict.fromkeys(
                    list(todo.get(uid, {})) + [c for groups in seg_todo.get(uid, {}) for c in groups]
                )
            )
            masks = dict(zip(need, self.decode(uid, need)))
            for codes, consumers in todo.get(uid, {}).items():
                pred = masks[codes]
                union = np.logical_or(pred, gt).sum()
                base = {
                    "iou": float(np.logical_and(pred, gt).sum() / union) if union else 1.0,
                    "parsed": True,
                    "area_pred": int(pred.sum()),
                    "area_gt": int(gt.sum()),
                }
                self.results[(uid, codes)] = base
                for idx, n_blocks in consumers:
                    results[idx] = dict(base, n_blocks=n_blocks)
            for groups, consumers in seg_todo.get(uid, {}).items():
                pred = np.zeros_like(gt)
                for c in groups:
                    pred |= masks[c]
                empty = not pred.any()
                if gt.any():
                    union = np.logical_or(pred, gt).sum()
                    iou = float(np.logical_and(pred, gt).sum() / union)
                else:
                    iou = 1.0 if empty else 0.0
                base = {
                    "iou": iou,
                    "parsed": True,
                    "n_groups": len(groups),
                    "pred_empty": empty,
                    "area_pred": int(pred.sum()),
                    "area_gt": int(gt.sum()),
                }
                self.results[(uid, "seg", groups)] = base
                for idx, n_blocks in consumers:
                    results[idx] = dict(base, n_blocks=n_blocks)

        self.served += len(items)
        if self.device != "cpu":
            self.torch.cuda.empty_cache()
        return [r for r in results if r is not None]


_SCORE_QUEUE: queue.Queue = queue.Queue()


def _gpu_batch_loop(codec: CodecService, max_batch: int = 1024, wait_s: float = 0.02) -> None:
    while True:
        first = _SCORE_QUEUE.get()
        batch = [first]
        t0 = time.time()
        while len(batch) < max_batch:
            rem = wait_s - (time.time() - t0)
            if rem <= 0:
                break
            try:
                batch.append(_SCORE_QUEUE.get(timeout=rem))
            except queue.Empty:
                break
        items = [it for batch_items, _ in batch for it in batch_items]
        try:
            with GPU_LOCK:
                out = codec.score_batch(items)
            offset = 0
            for batch_items, fut in batch:
                fut.set_result(out[offset : offset + len(batch_items)])
                offset += len(batch_items)
        except Exception as exc:  # noqa: BLE001
            for _, fut in batch:
                fut.set_exception(exc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", required=True, help="JSONL of {uid, image, H, W, rle, kind}")
    parser.add_argument("--codec", default=os.environ.get("SAMTOK_CODEC", "MSALabPKU/SAMTok-v2-Tokenizer"),
                        help="Tokenizer HF repo id or local checkpoint directory")
    parser.add_argument("--sam2-checkpoint", default=os.environ.get("SAM2_CKPT_PATH") or None)
    parser.add_argument("--image-tfrecord-glob", action="append", default=[],
                        help="Keyed image TFRecord glob (repeatable; defaults to MOPD_IMAGE_GLOBS env if unset)")
    parser.add_argument("--image-root", default=os.environ.get("MOPD_IMAGE_ROOT"))
    parser.add_argument("--port", type=int, default=18777)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-size", type=int, default=int(os.environ.get("SAMTOK_CODEC_CHUNK", "16")))
    parser.add_argument("--think", action="store_true", default=os.environ.get("SAMTOK_REWARD_THINK", "0") == "1",
                        help="Require closed </think> block before parsing masks")
    args = parser.parse_args()

    globs = list(args.image_tfrecord_glob)
    if not globs and os.environ.get("MOPD_IMAGE_GLOBS"):
        globs = json.loads(os.environ["MOPD_IMAGE_GLOBS"])

    codec = CodecService(
        args.rows,
        args.codec,
        sam2_checkpoint=args.sam2_checkpoint,
        image_tfrecord_globs=globs,
        image_root=args.image_root,
        device=args.device,
        chunk_size=args.chunk_size,
        think=args.think,
    )
    threading.Thread(target=_gpu_batch_loop, args=(codec,), daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, obj: dict, code: int = 200) -> None:
            payload = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            self._send({"ok": True, "served": codec.served, "encoded": codec.encoded})

        def do_POST(self) -> None:
            try:
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.rstrip("/") == "/encode":
                    with GPU_LOCK:
                        tokens = codec.encode(req["items"])
                    self._send({"tokens": tokens})
                    return
                fut: Future = Future()
                _SCORE_QUEUE.put(([(x["uid"], x["text"]) for x in req["items"]], fut))
                self._send({"results": fut.result(timeout=600)})
            except Exception as exc:  # noqa: BLE001
                self._send({"error": repr(exc)}, 500)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.daemon_threads = True
    print(f"[codec_server] listening on 127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
