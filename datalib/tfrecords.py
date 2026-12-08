# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Keyed TFRecord readers (tfd-utils).

A TFRecord set is given as ``"<glob>"`` or ``"<glob>::<index file>"``. Without an index file, tfd-utils looks for
its index next to the shards and builds (and writes) one there if it is missing. An index stores absolute shard
paths, so an index built elsewhere (another mount point or region) is rebased to the local shards once with
``jobs/data/rebase_index.py`` and passed explicitly.
"""

from __future__ import annotations

import glob
import os
import pickle

from tfd_utils import TFRecordRandomAccess
from tfd_utils.random_access import FileContextPool


def split_spec(spec: str) -> tuple[str, str | None]:
    pattern, _, index = spec.partition("::")
    return pattern, index or None


def open_tfrecords(spec: str, key_feature_name: str = "key") -> TFRecordRandomAccess:
    """Reader over every shard of ``spec``; all shards may stay open, so random reads never re-open files."""
    pattern, index = split_spec(spec)
    shards = sorted(glob.glob(pattern))
    if not shards:
        raise FileNotFoundError(f"no TFRecord files match {pattern}")
    return TFRecordRandomAccess(shards, key_feature_name=key_feature_name, index_file=index,
                                file_pool_size=len(shards) + 16)


class ForkSafeReader:
    """A reader whose (large) index is loaded once and shared with forked dataloader workers; each process
    opens its own file handles, so workers never share file offsets."""

    def __init__(self, spec: str, key_feature_name: str = "key"):
        self.reader = open_tfrecords(spec, key_feature_name)
        self.index = self.reader.index
        self._pid = os.getpid()

    def get_record(self, key: str):
        if self._pid != os.getpid():
            self.reader.file_pool = FileContextPool(max_size=self.reader.file_pool.max_size)
            self._pid = os.getpid()
        return self.reader.get_record(key)

    def keys_by_file(self) -> dict[str, list[str]]:
        """Keys grouped by the shard that holds them, in shard order."""
        out: dict[str, list[str]] = {}
        for key, info in self.index.items():
            out.setdefault(info["file"], []).append(key)
        return dict(sorted(out.items()))


def rebase_index(src: str, pattern: str, dst: str) -> int:
    """Rewrite the shard paths of index ``src`` to the shards matching ``pattern`` (by file name) into ``dst``."""
    by_name = {os.path.basename(p): p for p in glob.glob(pattern)}
    with open(src, "rb") as f:
        index = pickle.load(f)
    missing = set()
    for info in index.values():
        name = os.path.basename(info["file"])
        if name in by_name:
            info["file"] = by_name[name]
        else:
            missing.add(name)
    if missing:
        raise FileNotFoundError(f"{len(missing)} indexed shards not found under {pattern}, e.g. {sorted(missing)[:3]}")
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    with open(dst + ".tmp", "wb") as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(dst + ".tmp", dst)
    return len(index)
