# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Resolve portable image URIs (``samtok-key://`` via tfd-utils and ``samtok-file://``) for verl and MOPD.

Keyed images are read from TFRecord pools via :class:`datalib.image_pool.KeyedImagePool` (configured by
``MOPD_IMAGE_GLOBS``, a JSON list of ``"<glob>"`` or ``"<glob>::<index>"`` specs). When
``SAMTOK_LOCAL_IMAGE_CACHE`` is set, original encoded image bytes are cached on local disk without
resizing or re-encoding.
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import time
import uuid
from functools import lru_cache
from pathlib import Path

from PIL import Image

from datalib.image_pool import KeyedImagePool

_CACHE_COUNTS = {
    "local_hits": 0,
    "prior_hits": 0,
    "remote_reads": 0,
    "invalid_cache": 0,
    "remote_bytes": 0,
}
_LAST_METRIC_WRITE = 0.0


def key_from_uri(uri: str) -> str:
    return uri.removeprefix("samtok-key://")


@lru_cache(maxsize=4)
def _cached_pool(globs_json: str) -> KeyedImagePool:
    globs = json.loads(globs_json)
    if not isinstance(globs, list) or not all(isinstance(g, str) for g in globs):
        raise ValueError("MOPD_IMAGE_GLOBS must be a JSON array of TFRecord globs")
    if not globs:
        raise ValueError("Set MOPD_IMAGE_GLOBS to a non-empty JSON array of TFRecord globs to resolve samtok-key://")
    return KeyedImagePool(globs)


def image_pool() -> KeyedImagePool:
    return _cached_pool(os.environ.get("MOPD_IMAGE_GLOBS", "[]"))


def read_keyed_bytes(key: str) -> bytes:
    """Read raw encoded image bytes for ``key`` from the configured tfd-utils image pool."""
    data = image_pool().read_bytes(key)
    if data is None:
        raise KeyError(f"image key not found in MOPD_IMAGE_GLOBS: {key}")
    return data


def _record_cache_metrics(cache_dir: Path) -> None:
    global _LAST_METRIC_WRITE
    now = time.monotonic()
    if now - _LAST_METRIC_WRITE < 5.0:
        return
    _LAST_METRIC_WRITE = now
    metrics_dir = cache_dir / ".metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    path = metrics_dir / f"{os.getpid()}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"pid": os.getpid(), "updated": time.time(), **_CACHE_COUNTS}) + "\n")
    tmp.replace(path)


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def open_cached_keyed_image(uri: str) -> Image.Image:
    """Resolve ``samtok-key://`` through a byte-preserving local disk cache backed by tfd-utils."""
    cache_root = os.environ.get("SAMTOK_LOCAL_IMAGE_CACHE")
    if not cache_root:
        raise ValueError("Set SAMTOK_LOCAL_IMAGE_CACHE to enable local byte caching")
    cache_dir = Path(cache_root)
    prior_dirs = tuple(Path(p) for p in os.environ.get("SAMTOK_PRIOR_IMAGE_CACHES", "").split(":") if p)

    key = key_from_uri(uri)
    name = hashlib.sha256(key.encode()).hexdigest() + ".img"
    for root, label in ((cache_dir, "local_hits"), *((p, "prior_hits") for p in prior_dirs)):
        path = root / name
        if not path.exists():
            continue
        try:
            image = _load_rgb(path)
            _CACHE_COUNTS[label] += 1
            _record_cache_metrics(cache_dir)
            return image
        except OSError:
            _CACHE_COUNTS["invalid_cache"] += 1

    cache_dir.mkdir(parents=True, exist_ok=True)
    locks_dir = cache_dir / ".locks"
    locks_dir.mkdir(exist_ok=True)
    target = cache_dir / name
    with (locks_dir / name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            try:
                image = _load_rgb(target)
                _CACHE_COUNTS["local_hits"] += 1
                _record_cache_metrics(cache_dir)
                return image
            except OSError:
                _CACHE_COUNTS["invalid_cache"] += 1
        data = read_keyed_bytes(key)
        with Image.open(io.BytesIO(data)) as original:
            image = original.convert("RGB")
        tmp = target.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
        tmp.write_bytes(data)
        tmp.replace(target)
        _CACHE_COUNTS["remote_reads"] += 1
        _CACHE_COUNTS["remote_bytes"] += len(data)
        _record_cache_metrics(cache_dir)
        return image


def open_image(uri: str) -> Image.Image:
    """Open a ``samtok-key://`` (tfd-utils TFRecord) or ``samtok-file://`` (local root) image URI."""
    if uri.startswith("samtok-key://"):
        if os.environ.get("SAMTOK_LOCAL_IMAGE_CACHE"):
            return open_cached_keyed_image(uri)
        data = read_keyed_bytes(key_from_uri(uri))
        with Image.open(io.BytesIO(data)) as image:
            return image.convert("RGB")
    if uri.startswith("samtok-file://"):
        root = os.environ.get("MOPD_IMAGE_ROOT")
        if not root:
            raise ValueError("Set MOPD_IMAGE_ROOT to resolve samtok-file:// images")
        rel = Path(uri.removeprefix("samtok-file://"))
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Invalid relative path in samtok-file:// URI: {uri}")
        return _load_rgb(Path(root) / rel)
    raise ValueError(f"Unsupported image URI: {uri}")


def register_verl_schemes() -> None:
    try:
        from verl.utils.dataset.image_scheme import register_image_scheme
    except ImportError:
        return
    register_image_scheme("samtok-key", open_image)
    register_image_scheme("samtok-file", open_image)


register_verl_schemes()
