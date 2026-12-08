# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Images addressed by key in keyed TFRecords (feature ``jpg`` or ``image``), read with `tfd-utils`.

Each TFRecord set is ``"<glob>"`` or ``"<glob>::<index file>"`` (see datalib/tfrecords.py).
"""

from __future__ import annotations

import io
import logging
import os
import time
from typing import Optional, Sequence

from PIL import Image
from tfd_utils import TFRecordRandomAccess
from tfd_utils.random_access import FileContextPool

from datalib.tfrecords import open_tfrecords

logger = logging.getLogger(__name__)


class KeyedImagePool:
    """Union of keyed image TFRecords. A reference that is not a known key is opened as a file path.

    Call :meth:`preload` in the main process before the dataloader forks: the (large) indexes are then loaded
    once and shared by all workers, and each worker only opens its own file handles.
    """

    def __init__(self, tfrecord_globs: Sequence[str] = (), image_folder: Optional[str] = None, retries: int = 3):
        self.globs = list(tfrecord_globs)
        self.image_folder = image_folder
        self.retries = retries
        self._readers: Optional[list[TFRecordRandomAccess]] = None
        self._pid: Optional[int] = None

    def preload(self) -> "KeyedImagePool":
        self._open()
        for reader in self._readers:
            _ = reader.index
        return self

    def _open(self) -> list[TFRecordRandomAccess]:
        if self._readers is None:
            self._readers = [open_tfrecords(g) for g in self.globs]
        elif self._pid != os.getpid():  # forked: keep the shared index, never share file offsets
            for reader in self._readers:
                reader.file_pool = FileContextPool(max_size=reader.file_pool.max_size)
        self._pid = os.getpid()
        return self._readers

    def read_bytes(self, key: str) -> Optional[bytes]:
        """Return the raw encoded image bytes for ``key`` from the keyed TFRecords, or ``None``."""
        for reader in self._open():
            record = reader.get_record(key)
            if record is None:
                continue
            features = record.features.feature
            for name in ("jpg", "image"):
                if name in features and features[name].bytes_list.value:
                    return features[name].bytes_list.value[0]
        return None

    def load(self, ref: str) -> Image.Image:
        """RGB image for a TFRecord key or a file path (relative to ``image_folder``)."""
        for attempt in range(self.retries):
            try:
                data = self.read_bytes(ref) if self.globs else None
                if data is not None:
                    return Image.open(io.BytesIO(data)).convert("RGB")
                path = ref if self.image_folder is None or os.path.isabs(ref) else os.path.join(self.image_folder, ref)
                return Image.open(path).convert("RGB")
            except Exception as e:  # noqa: BLE001 - transient storage errors: reopen the files and retry
                if attempt + 1 == self.retries:
                    raise
                logger.warning("retrying image %s after %s", ref, e)
                self._pid = None
                time.sleep(1 + attempt)
        raise AssertionError("unreachable")
